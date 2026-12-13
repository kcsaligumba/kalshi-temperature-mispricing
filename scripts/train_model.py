"""Fit the proposed model (P1 LightGBM error model, P2 truncation, P3 market stacking)
on TRAIN, compare variants on VALIDATION, and freeze the chosen configuration.

    python scripts/train_model.py

The test window is not touched (it is scored once, by evaluate_test.py). Choices, in order:
  1. LightGBM hyper-parameters: smallest out-of-fold Gaussian NLL on train (validation not used).
  2. Distribution (Normal or Student-t df 4/6/8) and floor margin: validation Brier, 10:00 snapshot.
  3. Final variant: validation Brier at 10:00 (the pre-registered primary metric and snapshot).
Writes results/{lgbm_grid,dist_margin_val,model_variants_val,feature_importance}.csv, results/figures/reliability_model_val.png,
data/processed/preds_model_val.parquet and results/final_config.yaml.
"""

import itertools
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import path  # noqa: E402
from src.evaluation.metrics import brier, reliability, score_table  # noqa: E402
from src.models.error_model import ErrorModel, attach_dist, bracket_model_probs  # noqa: E402
from src.models.proposed import fit_stacker  # noqa: E402

GRID = {"num_leaves": [15, 31], "learning_rate": [0.03, 0.1], "min_child_samples": [20, 50]}
DISTS = [("normal", None), ("t", 4.0), ("t", 6.0), ("t", 8.0)]
MARGINS = [0.0, 0.5, 1.0, 2.0]
PRIMARY = "10:00"


def val_brier_10(b, col):
    return brier(b[b["snapshot"] == PRIMARY], col)


def main():
    p, res = path("processed"), path("results")
    day = pd.read_parquet(p / "day_table.parquet")
    br = pd.read_parquet(p / "bracket_table.parquet")
    day, br = day[day["model_ok"]], br[br["model_ok"]]
    d_tr, d_va = day[day["split"] == "train"], day[day["split"] == "val"]
    b_tr, b_va = br[br["split"] == "train"].copy(), br[br["split"] == "val"].copy()

    # 1. hyper-parameters by out-of-fold NLL on train
    rows = []
    for nl, lr, mcs in itertools.product(*GRID.values()):
        prm = {"num_leaves": nl, "learning_rate": lr, "min_child_samples": mcs}
        m = ErrorModel(params=prm).fit(d_tr)
        rows.append({**prm, "oof_nll": m.oof_nll, "trees_mean": m.n_trees_mean, "trees_scale": m.n_trees_scale})
        print(rows[-1])
    grid = pd.DataFrame(rows).sort_values("oof_nll")
    grid.to_csv(res / "lgbm_grid.csv", index=False)
    best_params = {k: (int(v) if k != "learning_rate" else float(v))
                   for k, v in grid.iloc[0][list(GRID)].items()}
    print("chosen LightGBM params:", best_params)

    # feature-set variants, all with the chosen params
    fits = {
        "obs": ErrorModel(params=best_params, use_obs=True, use_market=False).fit(d_tr),
        "obs+mkt": ErrorModel(params=best_params, use_obs=True, use_market=True).fit(d_tr),
        "fc only": ErrorModel(params=best_params, use_obs=False, use_market=False).fit(d_tr),
    }
    vb = {name: attach_dist(b_va, m.predict_dist(d_va), d_va) for name, m in fits.items()}

    # 2a. distribution shape on the main variant (P1, no floor)
    dist_rows = []
    for dist, df in DISTS:
        col = vb["obs"].assign(p=bracket_model_probs(vb["obs"], dist, df or 6.0))
        dist_rows.append({"dist": dist, "df": df, "val_brier_10": val_brier_10(col, "p")})
    dist_tab = pd.DataFrame(dist_rows)
    best_dist = dist_tab.sort_values("val_brier_10").iloc[0]
    dist, df = best_dist["dist"], (float(best_dist["df"]) if best_dist["dist"] == "t" else 6.0)
    print(dist_tab.round(5).to_string(index=False))

    # 2b. floor margin for P2
    marg_rows = []
    for mg in MARGINS:
        col = vb["obs"].assign(p=bracket_model_probs(vb["obs"], dist, df, floor_margin=mg))
        marg_rows.append({"floor_margin": mg, "val_brier_10": val_brier_10(col, "p"),
                          "val_brier_13": brier(col[col["snapshot"] == "13:00"], "p")})
    marg_tab = pd.DataFrame(marg_rows)
    margin = float(marg_tab.sort_values("val_brier_10").iloc[0]["floor_margin"])
    print(marg_tab.round(5).to_string(index=False))
    pd.concat([dist_tab.assign(step="distribution"), marg_tab.assign(step="floor margin")]).to_csv(
        res / "dist_margin_val.csv", index=False)

    # validation probabilities for every variant
    out = vb["obs"].copy()
    out["p_P1_normal"] = bracket_model_probs(vb["obs"], "normal")
    out["p_P1"] = bracket_model_probs(vb["obs"], dist, df)
    out["p_P2"] = bracket_model_probs(vb["obs"], dist, df, floor_margin=margin)
    out["p_P2_mkt"] = bracket_model_probs(vb["obs+mkt"], dist, df, floor_margin=margin)
    out["p_P2_fconly"] = bracket_model_probs(vb["fc only"], dist, df)      # no obs, so no floor
    out["p_market"] = out["market_prob"]

    # 3. P3: stacker fitted on train brackets with out-of-fold P2 probabilities
    m = fits["obs"]
    stack = fit_stacker(m, d_tr, b_tr, dist, df, margin)
    out["p_P3"] = stack.predict(out)
    print("P3 stacker weights:", stack.weights())

    # baselines on the same rows for reference
    s7 = pd.read_parquet(p / "preds_baselines_val.parquet")[["ticker", "snapshot", "p_naive", "p_logit"]]
    out = out.merge(s7, on=["ticker", "snapshot"], how="left", validate="1:1")

    models = {"M market": "p_market", "B1 naive forecast": "p_naive", "B2 logistic": "p_logit",
              f"P1 normal": "p_P1_normal", f"P1 {dist}{'' if dist == 'normal' else int(df)}": "p_P1",
              "P2 truncated": "p_P2", "P2 + market features": "p_P2_mkt",
              "P2 forecast only (no obs)": "p_P2_fconly", "P3 market stack": "p_P3"}
    val = score_table(out, models, by=["snapshot"])
    print("\nVALIDATION scores (lower is better):")
    print(val.round(4).to_string(index=False))
    val.to_csv(res / "model_variants_val.csv", index=False)

    imp = pd.concat([f.importance().assign(variant=name) for name, f in fits.items()])
    imp.to_csv(res / "feature_importance.csv", index=False)
    print("\nTop features (obs variant, mean model gain):")
    print(fits["obs"].importance().head(10).to_string(index=False))

    # final choice among the proposed variants
    cand = {"P1": "p_P1", "P2": "p_P2", "P2_mkt": "p_P2_mkt", "P2_fconly": "p_P2_fconly", "P3": "p_P3"}
    scores = {k: val_brier_10(out, c) for k, c in cand.items()}
    chosen = min(scores, key=scores.get)
    print("\nvalidation Brier at 10:00:", {k: round(v, 5) for k, v in scores.items()}, "-> chosen", chosen)

    final = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "note": "Chosen on train/validation only. Do not change after the test set is scored.",
        "chosen_variant": chosen,
        "lightgbm_params": best_params,
        "k_folds": m.k_folds,
        "min_sigma": m.min_sigma,
        "distribution": {"dist": dist, "df": df if dist == "t" else None},
        "floor_margin": margin if chosen in ("P2", "P2_mkt", "P3") else None,
        "use_obs": chosen != "P2_fconly",
        "use_market_features": chosen == "P2_mkt",
        "stacker": stack.weights() if chosen == "P3" else None,
        "val_brier_10": {k: round(v, 5) for k, v in scores.items()},
        "val_brier_10_market": round(val_brier_10(out, "p_market"), 5),
    }
    with open(res / "final_config.yaml", "w") as fh:
        yaml.safe_dump(final, fh, sort_keys=False)

    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    g = out[out["snapshot"] == PRIMARY]
    for name, col in [("market", "p_market"), (chosen, cand[chosen])]:
        r = reliability(g, col)
        ax.plot(r["mean_pred"], r["freq_yes"], "o-", label=name)
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set(xlabel="predicted probability", ylabel="observed frequency",
           title=f"Calibration, validation {PRIMARY}")
    ax.legend()
    fig.tight_layout()
    (res / "figures").mkdir(exist_ok=True)
    fig.savefig(res / "figures" / "reliability_model_val.png", dpi=150)

    keep = ["city", "date", "snapshot", "event_ticker", "ticker", "lo", "hi", "y", "ask", "bid",
            "loc", "sigma"] + list(models.values())
    out[keep].to_parquet(p / "preds_model_val.parquet", index=False)
    print(f"\nWrote results/{lgbm_grid,dist_margin_val,model_variants_val,feature_importance}.csv, results/final_config.yaml, {p / 'preds_model_val.parquet'}")


if __name__ == "__main__":
    main()
