"""Download hourly candlesticks for every bracket in the catalogue (long-running, resumable).

    python scripts/fetch_prices.py              # about 2 hours the first time (Kalshi is slow)
    python scripts/fetch_prices.py --rate 8     # slower, if Kalshi returns many 429s

Re-running only downloads events that are not cached yet in data/raw/kalshi/candles/.
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.sources.kalshi import fetch_all, request_window  # noqa: E402
from src.config import load_config, path  # noqa: E402
from src.timeutil import cli_day_window, snapshot_utc  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rate", type=float, default=12.0, help="requests per second")
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()

    cfg = load_config()
    last_snap = max(cfg["snapshots_lst"])
    b = pd.read_parquet(path("processed") / "brackets.parquet")
    jobs = []
    for (city, d, ev), g in b.groupby(["city", "date", "event_ticker"]):
        start, _ = cli_day_window(city, d)
        w0, w1 = request_window(start, snapshot_utc(city, d, last_snap))
        jobs.append({"event_ticker": ev, "start": w0, "end": w1,
                     "markets": [{"ticker": t, "close_time": c} for t, c in zip(g["ticker"], g["close_time"])]})

    failed = fetch_all(jobs, rate=args.rate, workers=args.workers)
    log = path("raw") / "kalshi" / "candles_failed.json"
    log.write_text(json.dumps(failed, indent=1))
    print(f"\nDone. {len(failed)} events failed (listed in {log}); re-run to retry them.")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
