"""Build the temperature labels and cross-check them against Kalshi's settlement.

    python scripts/build_labels.py            # uses cached IEM responses if present
    python scripts/build_labels.py --refresh  # re-downloads the current year

Reads data/processed/events.parquet (from build_catalogue.py), writes data/processed/labels.parquet.
"""

import argparse
import sys
from datetime import date
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config, path  # noqa: E402
from src.sources.iem import cli_range  # noqa: E402
from src.features.labels import build_labels, parse_cli  # noqa: E402

SWITCH = date(2026, 8, 15)  # first event date settled via The Weather Company (per Kalshi's settlement records)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    start = date.fromisoformat(cfg["splits"]["train_start"])
    end = date.fromisoformat(cfg["splits"]["test_end"])
    events = pd.read_parquet(path("processed") / "events.parquet")

    cli = pd.concat([parse_cli(cli_range(c["station"], start, end, args.refresh), city)
                     for city, c in cfg["cities"].items()], ignore_index=True)
    labels = build_labels(events, cli)
    labels.to_parquet(path("processed") / "labels.parquet", index=False)

    # ---- summary
    era = labels["date"].map(lambda d: "TWC" if d >= SWITCH else "NWS")
    checked = labels[labels["cli_agrees"].notna()]
    print(f"{len(labels)} market-days; usable labels: {labels['usable'].sum()} "
          f"({labels['usable'].mean():.2%})")
    print("\nLabel source:", labels["label_source"].value_counts().to_dict())
    print("\nCLI high inside Kalshi's YES bracket (agree / checked), by city and settlement era:")
    tab = checked.assign(era=era).groupby(["city", "era"])["cli_agrees"].agg(["sum", "count"])
    print(tab.unstack("era").to_string())
    print(f"Overall agreement: {checked['cli_agrees'].mean():.2%}")

    missing = labels[labels["cli_high"].isna() & labels["clean"]]
    print(f"\nClean days with no CLI high: {len(missing)}")
    if len(missing):
        print(missing[["city", "date", "settled_high", "label_source"]].to_string(index=False))

    dis = labels[labels["cli_agrees"] == False]  # noqa: E712
    if len(dis):
        print("\nDisagreements (CLI vs Kalshi):")
        cols = ["city", "date", "cli_high", "settled_high", "yes_lo", "yes_hi",
                "cli_issue_lag_hours", "label_source"]
        print(dis[cols].to_string(index=False))
    late = labels[labels["cli_late"] == True]  # noqa: E712
    print(f"\nCLI reports kept by IEM that were issued after noon UTC the next day (updates): {len(late)}")
    if len(late):
        print(late.assign(agrees=late["cli_agrees"])[["city", "date", "cli_high", "settled_high",
                                                       "cli_issue_lag_hours", "agrees"]].to_string(index=False))
    print(f"\nWrote {path('processed') / 'labels.parquet'}")


if __name__ == "__main__":
    main()
