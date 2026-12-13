"""Assemble the modelling tables.

    python scripts/build_dataset.py

Reads the labels, snapshots, forecasts and observations and writes data/processed/day_table.parquet,
data/processed/bracket_table.parquet and results/split_summary.csv.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.columns import PRIMARY_FC  # noqa: E402
from src.config import path  # noqa: E402
from src.features.dataset import build_bracket_table, build_day_table, split_summary  # noqa: E402


def main():
    p = path("processed")
    labels = pd.read_parquet(p / "labels.parquet")
    forecasts = pd.read_parquet(p / "forecasts.parquet")
    observations = pd.read_parquet(p / "observations.parquet")
    snapshots = pd.read_parquet(p / "snapshots.parquet")

    day = build_day_table(labels, forecasts, observations, snapshots)
    br = build_bracket_table(snapshots, day)
    day.to_parquet(p / "day_table.parquet", index=False)
    br.to_parquet(p / "bracket_table.parquet", index=False)

    summary = split_summary(day)
    summary.to_csv(path("results") / "split_summary.csv")

    print(f"day_table: {len(day)} rows ({day['model_ok'].sum()} model_ok); "
          f"bracket_table: {len(br)} rows ({br['model_ok'].sum()} model_ok)")
    print("\nWhy rows are not model_ok (day_table, can overlap):")
    reasons = {
        "not clean / unusable label": ~(day["clean"].fillna(False) & day["usable"].fillna(False)),
        "incomplete market": day["mkt_mean"].isna(),
        "no NBM forecast": day[PRIMARY_FC].isna(),
        "no observation": day["obs_max_so_far"].isna(),
        "label conflict": day["label_conflict"],
    }
    for k, v in reasons.items():
        print(f"  {k}: {int(v.sum())}")
    print("\nMarket-days per split and city (10:00 snapshot, model_ok):")
    print(summary.to_string())
    ok = day[day["model_ok"]]
    print("\nTarget error (official high - NBM forecast) by split: mean / std")
    print(ok.groupby("split")["target_error"].agg(["mean", "std"]).round(2).reindex(["train", "val", "test"]).to_string())
    print("\nBracket outcomes: share YES by split (should be about 1/6)")
    print(br[br["model_ok"]].groupby("split")["y"].mean().round(3).to_string())
    print(f"\nWrote {p / 'day_table.parquet'}, {p / 'bracket_table.parquet'}, "
          f"{path('results') / 'split_summary.csv'}")


if __name__ == "__main__":
    main()
