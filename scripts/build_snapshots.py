"""Build point-in-time market snapshots from the cached candles.

    python scripts/build_snapshots.py

Writes data/processed/snapshots.parquet: one row per (city, date, snapshot, bracket).
"""

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.sources.kalshi import event_cache  # noqa: E402
from src.columns import EVENT_KEY  # noqa: E402
from src.config import load_config, path  # noqa: E402
from src.features.snapshots import add_market_prob, event_snapshot_rows  # noqa: E402


def main():
    cfg = load_config()
    b = pd.read_parquet(path("processed") / "brackets.parquet")
    rows, missing = [], []
    for (city, d, ev), g in b.groupby(["city", "date", "event_ticker"]):
        f = event_cache(ev)
        if not f.exists():
            missing.append(ev)
            continue
        rows += event_snapshot_rows(city, d, ev, g, json.loads(f.read_text()), cfg["snapshots_lst"])
    snap = add_market_prob(pd.DataFrame(rows))
    snap["lo"] = snap["lo"].astype("Int64")
    snap["hi"] = snap["hi"].astype("Int64")
    snap.to_parquet(path("processed") / "snapshots.parquet", index=False)

    # ---- summary
    ev = snap.groupby(EVENT_KEY).agg(
        city=("city", "first"), complete=("complete", "first"), mid_sum=("mid_sum", "first"),
        spread=("spread", "mean"), stale=("staleness_min", "max"), vol=("volume_to_snapshot", "sum"))
    print(f"{len(snap)} bracket-snapshots, {len(ev)} event-snapshots; "
          f"{len(missing)} events have no cached candles")
    print("\nPer snapshot: share complete, median sum of mids, median mean spread, median volume so far")
    print(ev.groupby("snapshot").agg(complete=("complete", "mean"), mid_sum=("mid_sum", "median"),
                                     spread=("spread", "median"), volume=("vol", "median")).to_string())
    print("\nShare of complete event-snapshots by city:")
    print(ev.groupby(["city", "snapshot"])["complete"].mean().unstack().round(4).to_string())
    print("\nSum of mids (complete events), quantiles:")
    print(ev.loc[ev["complete"], "mid_sum"].quantile([0.01, 0.05, 0.5, 0.95, 0.99]).round(3).to_string())
    print(f"\nMax staleness (minutes since the candle closed): {snap['staleness_min'].max()}")
    print(f"\nWrote {path('processed') / 'snapshots.parquet'}")


if __name__ == "__main__":
    main()
