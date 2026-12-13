"""Build the market catalogue.

    python scripts/build_catalogue.py            # uses cached API responses if present
    python scripts/build_catalogue.py --refresh  # re-downloads from Kalshi

Writes data/processed/brackets.parquet and data/processed/events.parquet, and prints a summary.
Only market-days from splits.train_start to splits.test_end are kept.
"""

import argparse
import sys
from datetime import date
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.features.catalogue import build_brackets, build_events  # noqa: E402
from src.config import load_config, path  # noqa: E402
from src.sources.kalshi import settled_markets  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="re-download instead of using the cache")
    args = ap.parse_args()

    cfg = load_config()
    start = date.fromisoformat(cfg["splits"]["train_start"])
    end = date.fromisoformat(cfg["splits"]["test_end"])

    frames = []
    for city, c in cfg["cities"].items():
        cached = (path("raw") / "kalshi" / f"markets_{c['series']}.json").exists() and not args.refresh
        markets = settled_markets(c["series"], refresh=args.refresh)
        b = build_brackets(markets, city, start, end)
        source = "from cache" if cached else "downloaded"
        print(f"{city}: {len(markets):>6} markets {source}, {len(b):>5} brackets in {start}..{end}")
        frames.append(b)
    brackets = pd.concat(frames, ignore_index=True)
    events = build_events(brackets)

    out = path("processed")
    brackets.to_parquet(out / "brackets.parquet", index=False)
    events.to_parquet(out / "events.parquet", index=False)

    # ---- summary
    print(f"\n{len(brackets)} brackets, {len(events)} market-days, "
          f"{events['clean'].sum()} clean ({events['clean'].mean():.2%})")
    print("\nMarket-days per city (clean / total):")
    print(events.groupby("city")["clean"].agg(["sum", "count"]).to_string())
    bad = events[~events["clean"]]
    if len(bad):
        print("\nExcluded market-days:")
        print(bad[["city", "date", "event_ticker", "n_brackets", "n_yes", "problem"]].to_string(index=False))
    print(f"\nWrote {out / 'brackets.parquet'} and {out / 'events.parquet'}")


if __name__ == "__main__":
    main()
