"""Fit and score the baselines on TRAIN and VALIDATION only.

    python scripts/train_baselines.py

The test window is not touched here (it is scored once, by evaluate_test.py). Writes
results/baselines_val.csv, results/logistic_tuning.csv,
results/figures/reliability_market_val.png, and validation predictions to
data/processed/preds_baselines_val.parquet.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import path  # noqa: E402
from src.evaluation.metrics import reliability, score_table  # noqa: E402
from src.models.baselines import NaiveForecast, predict_market, tune_logistic  # noqa: E402


def main():
    p = path("processed")
    day = pd.read_parquet(p / "day_table.parquet")
    br = pd.read_parquet(p / "bracket_table.parquet")
    day = day[day["model_ok"]]
    br = br[br["model_ok"]]
    d_tr = day[day["split"] == "train"]
    b_tr, b_va = br[br["split"] == "train"].copy(), br[br["split"] == "val"].copy()

    naive = NaiveForecast().fit(d_tr)
    logit, tuning = tune_logistic(b_tr, b_va)
    print("Logistic regression, validation Brier by C:")
    print(tuning.to_string(index=False))
    print(f"chosen C = {logit.C}")

    for b in (b_tr, b_va):
        b["p_market"] = predict_market(b)
        b["p_naive"] = naive.predict(b)
        b["p_logit"] = logit.predict(b)
    models = {"M market": "p_market", "B1 naive forecast": "p_naive", "B2 logistic": "p_logit"}

    res = path("results")
    val = score_table(b_va, models, by=["snapshot"])
    train = score_table(b_tr, models, by=["snapshot"])
    print("\nTRAIN scores (in-sample for B1/B2):")
    print(train.round(4).to_string(index=False))
    print("\nVALIDATION scores (lower is better):")
    print(val.round(4).to_string(index=False))
    val.to_csv(res / "baselines_val.csv", index=False)
    tuning.to_csv(res / "logistic_tuning.csv", index=False)
    print("\nNaive forecast per-city bias / sigma (°F):")
    print(pd.DataFrame({"bias": naive.bias, "sigma": naive.sigma}).round(2).to_string())

    # calibration of the market on validation (10:00)
    rel = reliability(b_va[b_va["snapshot"] == "10:00"], "p_market")
    print("\nMarket calibration on validation, 10:00 snapshot:")
    print(rel.round(3).to_string(index=False))
    fig_dir = res / "figures"
    fig_dir.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    for snap, g in b_va.groupby("snapshot"):
        r = reliability(g, "p_market")
        ax.plot(r["mean_pred"], r["freq_yes"], "o-", label=f"market {snap}")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set(xlabel="predicted probability", ylabel="observed frequency",
           title="Market calibration (validation)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "reliability_market_val.png", dpi=150)

    keep = ["city", "date", "snapshot", "event_ticker", "ticker", "lo", "hi", "y", "ask", "bid",
            "p_market", "p_naive", "p_logit"]
    b_va[keep].to_parquet(p / "preds_baselines_val.parquet", index=False)
    print(f"\nWrote results/{baselines_val,logistic_tuning}.csv, results/figures/reliability_market_val.png, {p / 'preds_baselines_val.parquet'}")


if __name__ == "__main__":
    main()
