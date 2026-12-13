"""Market catalogue tests.

Part 1 (unit): bracket parsing on hand-written examples taken from real market records.
Part 2 (data): checks on the built catalogue. Skipped until scripts/build_catalogue.py has run.

    python -m pytest tests/test_catalogue.py -v
"""

from datetime import date, timedelta

import pandas as pd
import pytest

from src.features.catalogue import (bounds_from_subtitle, bracket_bounds, event_date, in_bracket,
                           parse_expiration_value, tiles)
from src.config import load_config, path

# ---------------------------------------------------------------- Part 1: unit tests


def test_event_date():
    assert event_date("KXHIGHNY-26DEC09") == date(2026, 12, 9)
    assert event_date("HIGHCHI-24AUG25") == date(2024, 8, 25)


@pytest.mark.parametrize("market, expected", [
    # structured strikes (from KXHIGHNY-26DEC09-B48.5, KXHIGHCHI-24DEC31-T44, -T37)
    ({"strike_type": "between", "floor_strike": 48, "cap_strike": 49}, (48, 49)),
    ({"strike_type": "greater", "floor_strike": 44, "cap_strike": None}, (45, None)),
    ({"strike_type": "less", "floor_strike": None, "cap_strike": 37}, (None, 36)),
    # strike_type null in Jan-Mar 2025: fall back to the subtitle
    ({"strike_type": None, "yes_sub_title": "30° to 31°"}, (30, 31)),
    ({"strike_type": None, "yes_sub_title": "43° or above"}, (43, None)),
    ({"strike_type": None, "yes_sub_title": "65° or below"}, (None, 65)),
])
def test_bracket_bounds(market, expected):
    assert bracket_bounds(market) == expected


@pytest.mark.parametrize("market, subtitle", [
    # the structured fields and the subtitle must agree
    ({"strike_type": "greater", "floor_strike": 44}, "45° or above"),
    ({"strike_type": "less", "cap_strike": 37}, "36° or below"),
    ({"strike_type": "between", "floor_strike": 48, "cap_strike": 49}, "48° to 49°"),
])
def test_strikes_agree_with_subtitle(market, subtitle):
    assert bracket_bounds(market) == bounds_from_subtitle(subtitle)


def test_older_subtitle_formats():
    assert bounds_from_subtitle("59.0° or higher") == (59, None)
    assert bounds_from_subtitle("50.0° or lower") == (None, 50)
    with pytest.raises(ValueError):
        bounds_from_subtitle("over 86")


def test_parse_expiration_value():
    assert parse_expiration_value("51.00") == 51.0
    assert parse_expiration_value("88") == 88.0
    for bad in ["", "No", "70° to 71°", None]:          # LAX sometimes stores text
        assert parse_expiration_value(bad) is None


def test_tiles():
    good = [(None, 40), (41, 42), (43, 44), (45, 46), (47, 48), (49, None)]
    assert tiles(good)
    assert tiles(list(reversed(good)))                   # order does not matter
    assert not tiles([(None, 40), (42, 43), (44, None)])  # gap at 41
    assert not tiles([(None, 41), (41, 42), (43, None)])  # overlap at 41
    assert not tiles([(41, 42), (43, None)])             # no open low end


def test_in_bracket():
    assert in_bracket(45, 45, 46) and in_bracket(46, 45, 46)
    assert not in_bracket(47, 45, 46)
    assert in_bracket(-5, None, 40) and in_bracket(99, 49, None)


# ---------------------------------------------------------------- Part 2: data tests

PROCESSED = path("processed")
built = (PROCESSED / "events.parquet").exists()
needs_data = pytest.mark.skipif(not built, reason="run scripts/build_catalogue.py first")


@pytest.fixture(scope="module")
def events():
    return pd.read_parquet(PROCESSED / "events.parquet")


@pytest.fixture(scope="module")
def brackets():
    return pd.read_parquet(PROCESSED / "brackets.parquet")


@needs_data
def test_one_event_per_city_day(events):
    assert not events.duplicated(["city", "date"]).any()


@needs_data
def test_no_missing_days(events):
    """Every city has a market for every day in the project window."""
    s = load_config()["splits"]
    start, end = date.fromisoformat(s["train_start"]), date.fromisoformat(s["test_end"])
    all_days = {start + timedelta(d) for d in range((end - start).days + 1)}
    for city, g in events.groupby("city"):
        missing = sorted(all_days - set(pd.to_datetime(g["date"]).dt.date))
        assert not missing, f"{city} missing {len(missing)} days, e.g. {missing[:5]}"


@needs_data
def test_almost_all_clean(events):
    """Clean = binary results, exactly one YES, brackets tile, settled value inside the YES bracket."""
    assert events["clean"].mean() >= 0.99, events.loc[~events["clean"], ["city", "date", "problem"]]


@needs_data
def test_clean_events_have_one_yes_and_tile(events):
    clean = events[events["clean"]]
    assert (clean["n_yes"] == 1).all()
    assert clean["tiles"].all()


@needs_data
def test_settled_value_inside_yes_bracket(events):
    e = events[events["clean"] & events["settled_high"].notna()]
    inside = [in_bracket(v, None if pd.isna(lo) else lo, None if pd.isna(hi) else hi)
              for v, lo, hi in zip(e["settled_high"], e["yes_lo"], e["yes_hi"])]
    assert all(inside)


@needs_data
def test_brackets_unique_and_reasonable(brackets):
    assert not brackets["ticker"].duplicated().any()
    finite = pd.concat([brackets["lo"], brackets["hi"]]).dropna()
    assert finite.between(-30, 125).all()              # plausible °F for these cities
    assert brackets["result"].isin(["yes", "no", "scalar"]).all()


@needs_data
def test_bounds_match_subtitles(brackets):
    """Independent check: the parsed bounds agree with the human-readable subtitle on every bracket."""
    for lo, hi, sub in zip(brackets["lo"], brackets["hi"], brackets["subtitle"]):
        parsed = (None if pd.isna(lo) else int(lo), None if pd.isna(hi) else int(hi))
        assert parsed == bounds_from_subtitle(sub), sub
