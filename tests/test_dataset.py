"""Dataset tests.

    python -m pytest tests/test_dataset.py -v
"""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.config import load_config, path
from src.features.dataset import assign_split, bracket_centre, market_summary

# ---------------------------------------------------------------- unit tests


def test_assign_split_boundaries():
    s = assign_split(pd.Series([date(2026, 9, 30), date(2026, 10, 1), date(2026, 11, 15),
                                date(2026, 11, 16), date(2026, 12, 9), date(2026, 12, 10)]))
    assert list(s.iloc[:5]) == ["train", "val", "val", "test", "test"]
    assert pd.isna(s.iloc[5])


def test_bracket_centre():
    c = bracket_centre(pd.Series([None, 45, 49], dtype="Int64"), pd.Series([44, 46, None], dtype="Int64"))
    assert list(c) == [43.0, 45.5, 50.0]


def test_market_summary_mean():
    snap = pd.DataFrame({
        "city": ["X"] * 3, "date": [date(2026, 1, 1)] * 3, "snapshot": ["10:00"] * 3,
        "lo": pd.array([None, 45, 47], dtype="Int64"), "hi": pd.array([44, 46, None], dtype="Int64"),
        "market_prob": [0.25, 0.5, 0.25], "mid_sum": [1.02] * 3, "spread": [0.01] * 3,
        "volume_to_snapshot": [1.0] * 3, "complete": [True] * 3})
    m = market_summary(snap).iloc[0]
    assert m["mkt_mean"] == pytest.approx(0.25 * 43 + 0.5 * 45.5 + 0.25 * 48)
    assert m["mkt_max_prob"] == 0.5 and m["mkt_sd"] > 0


# ---------------------------------------------------------------- data tests

DAY = path("processed") / "day_table.parquet"
needs_data = pytest.mark.skipif(not DAY.exists(), reason="run scripts/build_dataset.py first")


@pytest.fixture(scope="module")
def day():
    return pd.read_parquet(DAY)


@pytest.fixture(scope="module")
def br():
    return pd.read_parquet(path("processed") / "bracket_table.parquet")


@needs_data
def test_keys_unique(day, br):
    assert not day.duplicated(["city", "date", "snapshot"]).any()
    assert not br.duplicated(["ticker", "snapshot"]).any()


@needs_data
def test_splits_are_disjoint_and_ordered(day):
    s = load_config()["splits"]
    for name in ("train", "val", "test"):
        d = pd.to_datetime(day.loc[day["split"] == name, "date"])
        assert d.min() >= pd.Timestamp(s[f"{name}_start"]) and d.max() <= pd.Timestamp(s[f"{name}_end"])
    by_split = day.groupby("split")["date"].agg(["min", "max"])
    assert by_split.loc["train", "max"] < by_split.loc["val", "min"]
    assert by_split.loc["val", "max"] < by_split.loc["test", "min"]


@needs_data
def test_no_input_from_after_the_snapshot(day):
    ok = day[day["model_ok"]]
    assert (pd.to_datetime(ok["obs_last_utc"]) <= pd.to_datetime(ok["snapshot_utc"])).all()
    snap = pd.read_parquet(path("processed") / "snapshots.parquet").dropna(subset=["candle_end_utc"])
    assert (pd.to_datetime(snap["candle_end_utc"]) <= pd.to_datetime(snap["snapshot_utc"])).all()


@needs_data
def test_model_rows_are_complete(day, br):
    ok = day[day["model_ok"]]
    cols = ["high", "target_error", "fc_ncep_nbm_conus", "obs_max_so_far", "mkt_mean", "split"]
    assert ok[cols].notna().all().all()
    assert len(ok) >= 0.98 * len(day)
    b = br[br["model_ok"]]
    assert b.groupby(["event_ticker", "snapshot"]).size().eq(6).all()       # whole events only
    assert b.groupby(["event_ticker", "snapshot"])["y"].sum().eq(1).all()   # exactly one winner


@needs_data
def test_target_is_consistent(day):
    ok = day[day["model_ok"]]
    assert np.allclose(ok["target_error"], ok["high"].astype(float) - ok["fc_ncep_nbm_conus"])
    assert ok["target_error"].abs().max() < 30


@needs_data
def test_ruled_out_brackets_never_win(br):
    b = br[br["model_ok"]]
    assert (b.loc[b["ruled_out"], "y"] == 0).all()
