"""Market snapshot tests.

    python -m pytest tests/test_snapshots.py -v
"""

from datetime import date, datetime, timezone

import pandas as pd
import pytest

from src.config import path
from src.features.snapshots import add_market_prob, mid_price, normalize_candle, quote_at
from src.timeutil import cli_day_window, snapshot_utc

UTC = timezone.utc

# ---------------------------------------------------------------- CLI day window


def test_cli_day_is_standard_time_all_year():
    # Chicago is UTC-6 in standard time. In July (CDT, UTC-5) the CLI day must still start at
    # 06:00 UTC, i.e. 1am on the local clock.
    for d in [date(2026, 1, 15), date(2026, 7, 15)]:
        start, end = cli_day_window("CHI", d)
        assert start == datetime(d.year, d.month, d.day, 6, tzinfo=UTC)
        assert (end - start).total_seconds() == 24 * 3600


def test_snapshot_times():
    assert snapshot_utc("CHI", date(2026, 7, 15), "10:00") == datetime(2026, 7, 15, 16, tzinfo=UTC)
    assert snapshot_utc("NYC", date(2026, 12, 1), "13:00") == datetime(2026, 12, 1, 18, tzinfo=UTC)
    assert snapshot_utc("LAX", date(2026, 12, 1), "10:00") == datetime(2026, 12, 1, 18, tzinfo=UTC)


# ---------------------------------------------------------------- candles

LIVE = {"end_period_ts": 1796796000, "open_interest_fp": "2132.91", "volume_fp": "5.00",
        "yes_ask": {"close_dollars": "0.0100"}, "yes_bid": {"close_dollars": "0.0000"}}
ARCHIVE = {"end_period_ts": 1791522000, "open_interest": "808.64", "volume": "1.00",
           "yes_ask": {"close": "0.3100"}, "yes_bid": {"close": "0.2700"}}


def test_normalize_both_schemas():
    a, b = normalize_candle(LIVE), normalize_candle(ARCHIVE)
    assert (a["bid"], a["ask"], a["volume"], a["open_interest"]) == (0.0, 0.01, 5.0, 2132.91)
    assert (b["bid"], b["ask"], b["volume"]) == (0.27, 0.31, 1.0)


def test_quote_never_looks_ahead():
    candles = [{"end_ts": t, "bid": t / 100, "ask": None, "volume": 1.0, "open_interest": None}
               for t in (3600, 7200, 10800)]
    assert quote_at(candles, 7200)["end_ts"] == 7200          # a candle ending exactly at the snapshot is fine
    assert quote_at(candles, 10799)["end_ts"] == 7200         # one second before: the later candle is excluded
    assert quote_at(candles, 10799)["volume_to_snapshot"] == 2.0
    assert quote_at(candles, 100) is None


def test_mid_price():
    assert mid_price(0.26, 0.30) == pytest.approx(0.28)
    assert mid_price(None, 0.02) == pytest.approx(0.01)       # nobody bidding
    assert mid_price(0.97, None) == pytest.approx(0.985)      # nobody selling
    assert mid_price(None, None) is None


def test_market_prob_sums_to_one():
    df = pd.DataFrame({"event_ticker": ["E"] * 3 + ["F"] * 2, "snapshot": ["10:00"] * 5,
                       "mid": [0.2, 0.5, 0.4, 0.5, None]})
    out = add_market_prob(df)
    e = out[out["event_ticker"] == "E"]
    assert e["market_prob"].sum() == pytest.approx(1.0)
    assert out.loc[out["event_ticker"] == "F", "market_prob"].isna().all()   # incomplete -> no prob


# ---------------------------------------------------------------- data tests

SNAP = path("processed") / "snapshots.parquet"
needs_data = pytest.mark.skipif(not SNAP.exists(), reason="run scripts/build_snapshots.py first")


@pytest.fixture(scope="module")
def snap():
    return pd.read_parquet(SNAP)


@needs_data
def test_no_candle_after_snapshot(snap):
    s = snap.dropna(subset=["candle_end_utc"])
    assert (pd.to_datetime(s["candle_end_utc"]) <= pd.to_datetime(s["snapshot_utc"])).all()


@needs_data
def test_coverage(snap):
    events = pd.read_parquet(path("processed") / "events.parquet")
    clean = set(events.loc[events["clean"], "event_ticker"])
    ev = snap[snap["event_ticker"].isin(clean)].groupby(["event_ticker", "snapshot"])["complete"].first()
    assert ev.mean() >= 0.97
    assert snap["event_ticker"].nunique() >= 0.99 * len(events)


@needs_data
def test_probabilities(snap):
    c = snap[snap["complete"]]
    sums = c.groupby(["event_ticker", "snapshot"])["market_prob"].sum()
    assert ((sums - 1).abs() < 1e-9).all()
    assert c["market_prob"].between(0, 1).all()
    mid_sums = c.groupby(["event_ticker", "snapshot"])["mid_sum"].first()
    assert mid_sums.between(0.85, 1.3).mean() >= 0.95       # raw mids roughly a probability distribution


@needs_data
def test_quotes_are_fresh(snap):
    """Kalshi only prints a candle in an hour when the book changes. Dead tail brackets
    (priced near 0, rarely quoted) can go many hours without one, which is harmless: their quote
    simply hasn't moved. Brackets that carry real probability should have a recent candle."""
    live = snap[snap["mid"] >= 0.02]
    assert (live["staleness_min"].dropna() <= 120).mean() >= 0.99


@needs_data
def test_volume_never_decreases(snap):
    w = snap.pivot_table(index="ticker", columns="snapshot", values="volume_to_snapshot")
    first, last = sorted(w.columns)[0], sorted(w.columns)[-1]
    assert (w[last] >= w[first]).all()
