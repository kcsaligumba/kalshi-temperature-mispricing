"""The market's view at each snapshot time.

For every (city, date, snapshot, bracket) we take the LAST hourly candle whose period ends at or
before the snapshot. Its closing bid/ask is the order book at the end of that hour, so nothing
from after the snapshot is used.

Columns: bid, ask, mid, spread, candle_end_utc, staleness_min, volume_to_snapshot, open_interest
Market-implied probability: the mids of an event's brackets rescaled to sum to 1 ("de-vigged").
"""

from datetime import datetime, timezone

import pandas as pd

from ..columns import EVENT_KEY
from ..timeutil import snapshot_utc


def _f(x):
    return None if x in (None, "") else float(x)


def normalize_candle(c: dict) -> dict:
    """One candle in a common format. Live candles use '*_dollars' / '*_fp' field names,
    archive candles use plain names."""
    bid, ask = c.get("yes_bid") or {}, c.get("yes_ask") or {}
    return {
        "end_ts": int(c["end_period_ts"]),
        "bid": _f(bid.get("close_dollars", bid.get("close"))),
        "ask": _f(ask.get("close_dollars", ask.get("close"))),
        "volume": _f(c.get("volume_fp", c.get("volume"))) or 0.0,
        "open_interest": _f(c.get("open_interest_fp", c.get("open_interest"))),
    }


def quote_at(candles: list[dict], snap_ts: int) -> dict | None:
    """The quote from the last candle ending at or before snap_ts (None if there is none),
    plus the volume traded up to the snapshot."""
    past = [c for c in candles if c["end_ts"] <= snap_ts]
    if not past:
        return None
    last = max(past, key=lambda c: c["end_ts"])
    return {**last, "volume_to_snapshot": sum(c["volume"] for c in past)}


def mid_price(bid, ask):
    """Midpoint of the best bid and ask. A missing bid counts as 0 (nobody bidding);
    a missing ask counts as 1 (nobody selling)."""
    if bid is None and ask is None:
        return None
    return ((bid or 0.0) + (1.0 if ask is None else ask)) / 2


def event_snapshot_rows(city, d, event_ticker, brackets: pd.DataFrame,
                        candles_by_ticker: dict, snapshots: list[str]) -> list[dict]:
    rows = []
    for hhmm in snapshots:
        snap = snapshot_utc(city, d, hhmm)
        ts = int(snap.timestamp())
        for _, b in brackets.iterrows():
            q = quote_at([normalize_candle(c) for c in candles_by_ticker.get(b["ticker"], [])], ts)
            row = {"city": city, "date": d, "event_ticker": event_ticker, "snapshot": hhmm,
                   "snapshot_utc": snap, "ticker": b["ticker"], "lo": b["lo"], "hi": b["hi"],
                   "result": b["result"]}
            if q is None:
                row.update(bid=None, ask=None, candle_end_utc=None, staleness_min=None,
                           volume_to_snapshot=0.0, open_interest=None)
            else:
                row.update(bid=q["bid"], ask=q["ask"],
                           candle_end_utc=datetime.fromtimestamp(q["end_ts"], timezone.utc),
                           staleness_min=(ts - q["end_ts"]) / 60,
                           volume_to_snapshot=q["volume_to_snapshot"],
                           open_interest=q["open_interest"])
            row["mid"] = mid_price(row["bid"], row["ask"])
            row["spread"] = (None if row["bid"] is None or row["ask"] is None
                             else row["ask"] - row["bid"])
            rows.append(row)
    return rows


def add_market_prob(snap: pd.DataFrame) -> pd.DataFrame:
    """De-vig: within each (event, snapshot), rescale mids to sum to 1.
    `complete` is False when any bracket in the event had no quote."""
    g = snap.groupby(EVENT_KEY)
    snap["mid_sum"] = g["mid"].transform("sum")
    snap["complete"] = g["mid"].transform(lambda s: s.notna().all())
    snap["market_prob"] = (snap["mid"] / snap["mid_sum"]).where(snap["complete"])
    return snap
