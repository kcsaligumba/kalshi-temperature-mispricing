"""The one-time evaluation on the TEST window (Nov 16 - Dec 9, 2026).

    python scripts/evaluate_test.py

Everything here was fixed before the test set was opened:
  - model settings come from results/final_config.yaml (train_model.py) and the logistic C chosen in train_baselines.py;
  - the betting threshold tau is chosen per model on VALIDATION (models fitted on train);
  - the models are then refitted on train + validation with those frozen settings and scored once
    on test. A P3 fitted on train only is reported as a robustness row.
Writes results/{tau_val,scores_test,bootstrap_test,betting_test,bets_test}.csv, results/figures/{reliability_test,pnl_test}.png and
data/processed/preds_test.parquet.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import path  # noqa: E402
from src.evaluation.betting import favourite_bets, longshot_no_bets, simulate, summarise  # noqa: E402
from src.evaluation.bootstrap import paired_diff  # noqa: E402
from src.evaluation.metrics import reliability, score_table  # noqa: E402
from src.models.baselines import LogisticBaseline, NaiveForecast  # noqa: E402
from src.models.proposed import FrozenModel  # noqa: E402

PRIMARY = "10:00"
TAUS = [0.0, 0.01, 0.02, 0.03, 0.05, 0.08, 0.10]
N_BOOT, SEED = 5000, 441
BET_MODELS = {"P3 market stack": "p_P3", "P2 truncated": "p_P2", "B2 logistic": "p_logit",
              "M market (sanity: should not bet)": "p_market"}


def choose_taus(val: pd.DataFrame) -> pd.DataFrame:
    """P&L on validation for each model and tau at the primary snapshot; best tau per model."""
    v = val[val["snapshot"] == PRIMARY]
    rows = []
    for name, col in BET_MODELS.items():
        for tau in TAUS:
            s = summarise(simulate(v, col, tau), n_boot=200, seed=SEED)
            rows.append({"model": name, "tau": tau, "n_bets": s["n_bets"], "val_pnl": s["pnl"]})
    return pd.DataFrame(rows)


def main():
    p, res = path("processed"), path("results")
    cfg = yaml.safe_load((res / "final_config.yaml").read_text())
    tune = pd.read_csv(res / "logistic_tuning.csv")
    C = float(tune.sort_values("val_brier").iloc[0]["C"])

    day = pd.read_parquet(p / "day_table.parquet")
    br = pd.read_parquet(p / "bracket_table.parquet")
    day, br = day[day["model_ok"]], br[br["model_ok"]]
    fit_mask_d, fit_mask_b = day["split"].isin(["train", "val"]), br["split"].isin(["train", "val"])
    d_fit, b_fit = day[fit_mask_d], br[fit_mask_b]
    d_te, b_te = day[day["split"] == "test"], br[br["split"] == "test"]

    # 1. betting threshold per model, on validation predictions from models fitted on train (train_baselines.py, train_model.py)
    val = pd.read_parquet(p / "preds_model_val.parquet")
    tau_tab = choose_taus(val)
    taus = tau_tab.loc[tau_tab.groupby("model")["val_pnl"].idxmax()].set_index("model")["tau"].to_dict()
    tau_tab.to_csv(res / "tau_val.csv", index=False)
    print("tau chosen on validation:", taus)

    # 2. refit with frozen settings on train + validation, predict test
    naive = NaiveForecast().fit(d_fit)
    logit = LogisticBaseline(C=C).fit(b_fit)
    prop = FrozenModel(cfg).fit(d_fit, b_fit)
    prop_tr = FrozenModel(cfg).fit(day[day["split"] == "train"], br[br["split"] == "train"])
    te = prop.predict(d_te, b_te)
    te["p_market"] = te["market_prob"]
    te["p_naive"] = naive.predict(te)
    te["p_logit"] = logit.predict(te)
    te["p_P3_trainonly"] = prop_tr.predict(d_te, b_te)["p_P3"].to_numpy()
    print("P3 stacker weights (train+val):", prop.stacker.weights())

    models = {"M market": "p_market", "B1 naive forecast": "p_naive", "B2 logistic": "p_logit",
              "P1 error model": "p_P1", "P2 truncated": "p_P2", "P3 market stack (chosen)": "p_P3",
              "P3 fitted on train only": "p_P3_trainonly"}
    scores = score_table(te, models, by=["snapshot"])
    print("\nTEST scores (lower is better):")
    print(scores.round(4).to_string(index=False))
    scores.to_csv(res / "scores_test.csv", index=False)

    # 3. paired cluster bootstrap
    pairs = [("p_P3", "p_market"), ("p_P2", "p_market"), ("p_logit", "p_market"), ("p_naive", "p_market"),
             ("p_P3", "p_logit"), ("p_P3", "p_naive")]
    rows = []
    for snap in ["10:00", "13:00"]:
        t = te[te["snapshot"] == snap]
        for a, b in pairs:
            for cl in [("city", "date"), ("date",)]:
                rows.append({"snapshot": snap, **paired_diff(t, a, b, "brier", cl, N_BOOT, SEED)})
        rows.append({"snapshot": snap, **paired_diff(t, "p_P3", "p_market", "log_loss", ("city", "date"), N_BOOT, SEED)})
    boot = pd.DataFrame(rows)
    print("\nPaired bootstrap, (model - comparison), 95% CI:")
    print(boot[["snapshot", "model", "vs", "loss", "cluster", "diff", "ci_low", "ci_high", "rel_diff_pct",
                "significant"]].round(5).to_string(index=False))
    boot.to_csv(res / "bootstrap_test.csv", index=False)

    # 4. betting simulation on test, primary snapshot, frozen tau
    t10 = te[te["snapshot"] == PRIMARY]
    bet_rows, all_bets = [], {}
    for name, col in BET_MODELS.items():
        bets = simulate(t10, col, taus[name])
        all_bets[name] = bets
        vp = tau_tab[(tau_tab["model"] == name) & (tau_tab["tau"] == taus[name])]["val_pnl"].iloc[0]
        bet_rows.append({"strategy": name, "tau": taus[name], **summarise(bets, N_BOOT, SEED),
                         "n_yes": int((bets["side"] == "YES").sum()) if len(bets) else 0, "val_pnl": vp})
    fav = favourite_bets(t10)
    all_bets["Always buy the favourite"] = fav
    bet_rows.append({"strategy": "Always buy the favourite (sanity)", "tau": None,
                     **summarise(fav, N_BOOT, SEED), "n_yes": len(fav)})
    # transparency: the same models with no threshold (tau = 0), not chosen on validation
    for name in ["P3 market stack", "B2 logistic"]:
        bets = simulate(t10, BET_MODELS[name], 0.0)
        bet_rows.append({"strategy": f"{name}, tau = 0 (not the frozen rule)", "tau": 0.0,
                         **summarise(bets, N_BOOT, SEED), "n_yes": int((bets["side"] == "YES").sum())})
    # market-bias strategy suggested by the market's validation calibration (train_baselines.py); its validation P&L is shown too
    ls_val = summarise(longshot_no_bets(val[val["snapshot"] == PRIMARY].assign(market_prob=val["p_market"])),
                       n_boot=200, seed=SEED)
    print(f"Longshot-NO on validation: {ls_val['n_bets']} bets, P&L {ls_val['pnl']:.2f}")
    ls = longshot_no_bets(t10)
    all_bets["Buy NO on brackets priced < 5%"] = ls
    bet_rows.append({"strategy": "Buy NO on brackets priced < 5% (market bias)", "tau": None,
                     **summarise(ls, N_BOOT, SEED), "n_yes": 0, "val_pnl": ls_val["pnl"]})
    bt = pd.DataFrame(bet_rows)
    print(f"\nBetting simulation, test, {PRIMARY} snapshot, 1 contract per bet ($):")
    print(bt.round(3).to_string(index=False))
    bt.to_csv(res / "betting_test.csv", index=False)
    pd.concat([b.assign(strategy=k) for k, b in all_bets.items()]).to_csv(res / "bets_test.csv", index=False)

    # 5. figures
    fig_dir = res / "figures"
    fig_dir.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    for name, col in [("market", "p_market"), ("P3 market stack", "p_P3"), ("P2 truncated", "p_P2")]:
        r = reliability(t10, col, bins=(0, .05, .2, .4, .6, .8, 1.0001))
        ax.plot(r["mean_pred"], r["freq_yes"], "o-", label=name)
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set(xlabel="predicted probability", ylabel="observed frequency", title=f"Calibration, test {PRIMARY}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "reliability_test.png", dpi=150)

    fig, ax = plt.subplots(figsize=(6, 3.5))
    for name, b in all_bets.items():
        if len(b) and not name.startswith("M market"):
            c = b.groupby(pd.to_datetime(b["date"]))["profit"].sum().cumsum()
            ax.step(c.index, c.values, where="post", label=f"{name} ({len(b)} bets)")
    ax.axhline(0, color="k", lw=0.8)
    ax.set(ylabel="cumulative P&L ($, 1 contract per bet)", title=f"Betting simulation, test {PRIMARY}")
    ax.legend(fontsize=7)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(fig_dir / "pnl_test.png", dpi=150)

    keep = ["city", "date", "snapshot", "event_ticker", "ticker", "lo", "hi", "y", "bid", "ask", "loc", "sigma",
            "obs_max_so_far"] + list(models.values())
    te[keep].to_parquet(p / "preds_test.parquet", index=False)
    print("\nWrote results/{tau_val,scores_test,bootstrap_test,betting_test,bets_test}.csv, results/figures/{reliability_test,pnl_test}.png, preds_test.parquet")


if __name__ == "__main__":
    main()
