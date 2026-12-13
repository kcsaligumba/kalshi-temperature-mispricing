"""The market catalogue.

Turns raw Kalshi market records into two tables:
    brackets:   one row per (city, date, bracket)
                city, date, event_ticker, ticker, lo, hi, result, yes_payout, expiration_value
    events:     one row per (city, date)
                n_brackets, n_yes, settled_high, yes_lo, yes_hi, tiles, clean, problem

Bracket bounds are INCLUSIVE INTEGER °F, with None meaning open-ended:
  "45° to 46°"   -> lo=45,  hi=46     (strike_type "between": floor_strike=45, cap_strike=46)
  "49° or above" -> lo=49,  hi=None   (strike_type "greater": floor_strike=48, i.e. strictly > 48)
  "40° or below" -> lo=None, hi=40    (strike_type "less":    cap_strike=41,   i.e. strictly < 41)
The CLI report gives whole degrees, so a bracket [lo, hi] is YES iff lo <= high <= hi.
"""

import re
from datetime import date, datetime

import pandas as pd

# yes_sub_title formats seen in the data: "45° to 46°", "49° or above", "59.0° or higher",
# "40° or below", "50.0° or lower".
_BETWEEN = re.compile(r"^\s*(-?\d+)(?:\.0)?°\s*to\s*(-?\d+)(?:\.0)?°\s*$")
_ABOVE = re.compile(r"^\s*(-?\d+)(?:\.0)?°\s*or\s*(?:above|higher)\s*$")
_BELOW = re.compile(r"^\s*(-?\d+)(?:\.0)?°\s*or\s*(?:below|lower)\s*$")


def event_date(event_ticker: str) -> date:
    """'KXHIGHNY-26DEC09' -> date(2026, 12, 9). The date is the CLI day the market is about."""
    return datetime.strptime(event_ticker.split("-")[-1], "%y%b%d").date()  # also handles "HIGHCHI-2-24FEB28"


def bounds_from_subtitle(sub: str) -> tuple[int | None, int | None]:
    """Parse inclusive bounds from the human-readable subtitle (used when strike_type is null)."""
    if m := _BETWEEN.match(sub):
        return int(m[1]), int(m[2])
    if m := _ABOVE.match(sub):
        return int(m[1]), None
    if m := _BELOW.match(sub):
        return None, int(m[1])
    raise ValueError(f"unrecognised bracket subtitle: {sub!r}")


def bounds_from_strikes(m: dict) -> tuple[int | None, int | None]:
    """Inclusive bounds from Kalshi's structured strike fields."""
    st = m.get("strike_type")
    if st == "between":
        return int(m["floor_strike"]), int(m["cap_strike"])
    if st == "greater":  # YES iff high > floor_strike
        return int(m["floor_strike"]) + 1, None
    if st == "less":  # YES iff high < cap_strike
        return None, int(m["cap_strike"]) - 1
    raise ValueError(f"unsupported strike_type {st!r} for {m.get('ticker')}")


def bracket_bounds(m: dict) -> tuple[int | None, int | None]:
    """Bounds for one market. Prefer structured strikes; fall back to the subtitle (pre-Mar-2025 nulls)."""
    if m.get("strike_type"):
        return bounds_from_strikes(m)
    return bounds_from_subtitle(m["yes_sub_title"])


def parse_expiration_value(v) -> float | None:
    """Kalshi's settled temperature. Can be '51.00', '88', '', 'No', or text like '70° to 71°'."""
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def in_bracket(x: float, lo, hi) -> bool:
    return (lo is None or x >= lo) and (hi is None or x <= hi)


def tiles(bounds: list[tuple]) -> bool:
    """True if the brackets, sorted, cover every integer exactly once: open low end, open high end,
    and each bracket starts one degree after the previous one ends."""
    b = sorted(bounds, key=lambda t: float("-inf") if t[0] is None else t[0])
    if b[0][0] is not None or b[-1][1] is not None:
        return False
    for (_, hi), (lo, _) in zip(b, b[1:]):
        if hi is None or lo is None or lo != hi + 1:
            return False
    return True


def build_brackets(markets: list[dict], city: str, start: date, end: date) -> pd.DataFrame:
    """Bracket table for one city, keeping only market-days in [start, end].
    Filtering happens before parsing because pre-2023 markets use an older threshold format."""
    rows = []
    for m in markets:
        if not start <= event_date(m["event_ticker"]) <= end:
            continue
        lo, hi = bracket_bounds(m)
        rows.append({
            "city": city,
            "date": event_date(m["event_ticker"]),
            "event_ticker": m["event_ticker"],
            "ticker": m["ticker"],
            "lo": lo,
            "hi": hi,
            "subtitle": m.get("yes_sub_title"),
            "result": m.get("result"),  # "yes" / "no" / "scalar" (disputed)
            "yes_payout": float(m.get("settlement_value_dollars") or 0.0),
            "expiration_value": parse_expiration_value(m.get("expiration_value")),
            "open_time": m.get("open_time"),
            "close_time": m.get("close_time"),
        })
    df = pd.DataFrame(rows)
    df["lo"] = df["lo"].astype("Int64")  # nullable int: <NA> = open-ended
    df["hi"] = df["hi"].astype("Int64")
    return df.sort_values(["date", "lo"], na_position="first").reset_index(drop=True)


def _na(x):
    return None if pd.isna(x) else int(x)


def summarise_event(g: pd.DataFrame) -> dict:
    bounds = [(_na(lo), _na(hi)) for lo, hi in zip(g["lo"], g["hi"])]
    yes = g[g["result"] == "yes"]
    values = g["expiration_value"].dropna()
    settled = float(values.iloc[0]) if len(values) else None
    ok_tiles = tiles(bounds)

    problem = None
    if not set(g["result"]) <= {"yes", "no"}:
        problem = "non-binary result (disputed/scalar settlement)"
    elif len(yes) != 1:
        problem = f"{len(yes)} YES brackets"
    elif not ok_tiles:
        problem = "brackets do not tile"
    elif settled is not None and not in_bracket(settled, _na(yes["lo"].iloc[0]), _na(yes["hi"].iloc[0])):
        problem = "expiration_value outside YES bracket"

    return {
        "n_brackets": len(g),
        "n_yes": len(yes),
        "settled_high": settled,
        "yes_lo": _na(yes["lo"].iloc[0]) if len(yes) == 1 else None,
        "yes_hi": _na(yes["hi"].iloc[0]) if len(yes) == 1 else None,
        "tiles": ok_tiles,
        "clean": problem is None,
        "problem": problem,
    }


def build_events(brackets: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (city, d, ev), g in brackets.groupby(["city", "date", "event_ticker"], sort=True):
        rows.append({"city": city, "date": d, "event_ticker": ev, **summarise_event(g)})
    ev = pd.DataFrame(rows)
    ev["yes_lo"] = ev["yes_lo"].astype("Int64")
    ev["yes_hi"] = ev["yes_hi"].astype("Int64")
    return ev
