"""The app, from the command line.

    python scripts/run_app.py --city CHI --date 2026-12-01               # 10:00 snapshot, P3 model
    python scripts/run_app.py --city CHI --date 2026-12-01 --snapshot 13:00 --tau 0
    python scripts/run_app.py --list test --city CHI                      # days you can ask about
    python scripts/run_app.py --scan test --tau 0                         # every flag in a window

The first call fits the frozen model on train + validation (about 10 s) and caches it in
data/models/; later calls are instant. --refit rebuilds the cache.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.app import App, render  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Kalshi temperature markets: model vs market, flagged brackets")
    ap.add_argument("--city", help="NYC, CHI, MIA, AUS, DEN, PHL or LAX")
    ap.add_argument("--date", help="YYYY-MM-DD")
    ap.add_argument("--snapshot", default="10:00", choices=["10:00", "13:00"])
    ap.add_argument("--model", default="P3", choices=["P3", "P2"], help="P3 market stack (frozen choice) or P2 forecast-only")
    ap.add_argument("--tau", type=float, help="flag threshold in $ per contract (default: chosen on validation)")
    ap.add_argument("--list", metavar="SPLIT", help="list available days in train, val or test")
    ap.add_argument("--scan", metavar="SPLIT", help="list every flagged bracket in train, val or test")
    ap.add_argument("--refit", action="store_true", help="refit the cached model")
    a = ap.parse_args()

    app = App.load(refit=a.refit)
    if a.list:
        days = app.available(a.city, a.list)
        days = days[days["snapshot"] == a.snapshot]
        print(days.groupby("city")["date"].agg(["min", "max", "count"]).to_string())
        return
    if a.scan:
        f = app.scan(a.scan, a.snapshot, a.model, a.tau)
        if f.empty:
            print(f"No flags in {a.scan} at {a.snapshot} with this threshold (try a lower --tau).")
            return
        pd.set_option("display.width", 160)
        print(f.round(3).to_string(index=False))
        print(f"\n{len(f)} flags, {int((f['profit'] > 0).sum())} profitable, total P&L ${f['profit'].sum():.2f}")
        return
    if not (a.city and a.date):
        ap.error("give --city and --date (or --list / --scan)")
    out, s = app.table(a.city, a.date, a.snapshot, a.model, a.tau)
    print(render(out, s))


if __name__ == "__main__":
    main()
