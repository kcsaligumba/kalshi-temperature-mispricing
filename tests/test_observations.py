"""Observation tests.

    python -m pytest tests/test_observations.py -v
"""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.sources.iem import parse_asos
from src.config import path
from src.features.observations import city_observation_features

SAMPLE = """station,valid,tmpf
MDW,2026-12-01 05:53,30.00
MDW,2026-12-01 06:53,31.00
MDW,2026-12-01 12:53,38.00
MDW,2026-12-01 15:53,41.00
MDW,2026-12-01 16:00,M
MDW,2026-12-01 16:53,45.00
MDW,2026-12-01 18:53,47.00
"""


def test_parse_asos_drops_missing():
    obs = parse_asos(SAMPLE)
    assert len(obs) == 6 and str(obs["time_utc"].dt.tz) == "UTC"


def test_window_and_no_lookahead():
    # Chicago CLI day Dec 1 starts 06:00 UTC; snapshots 10:00 CST = 16:00 UTC, 13:00 CST = 19:00 UTC.
    f = city_observation_features(parse_asos(SAMPLE), "CHI", [date(2026, 12, 1)], ["10:00", "13:00"])
    a, b = f.iloc[0], f.iloc[1]
    assert a["n_obs"] == 3                      # 06:53, 12:53, 15:53 (05:53 is the previous CLI day)
    assert a["obs_max_so_far"] == 41            # the 16:53 report (45) is after the snapshot
    assert a["obs_last"] == 41 and a["obs_last_age_min"] == 7
    assert a["hours_left"] == 14
    assert b["obs_max_so_far"] == 47 and b["n_obs"] == 5


def test_no_reports_gives_nan():
    f = city_observation_features(parse_asos(SAMPLE), "CHI", [date(2026, 12, 5)], ["10:00"])
    assert f.iloc[0]["n_obs"] == 0 and np.isnan(f.iloc[0]["obs_max_so_far"])


# ---------------------------------------------------------------- data tests

OBS = path("processed") / "observations.parquet"
needs_data = pytest.mark.skipif(not OBS.exists(), reason="run scripts/build_observations.py first")


@pytest.fixture(scope="module")
def ob():
    return pd.read_parquet(OBS)


@needs_data
def test_one_row_per_city_day_snapshot(ob):
    events = pd.read_parquet(path("processed") / "events.parquet")
    assert not ob.duplicated(["city", "date", "snapshot"]).any()
    assert len(ob) == 2 * len(events)


@needs_data
def test_no_report_after_snapshot(ob):
    s = ob.dropna(subset=["obs_last_utc"])
    assert (pd.to_datetime(s["obs_last_utc"]) <= pd.to_datetime(s["snapshot_utc"])).all()


@needs_data
def test_coverage_and_freshness(ob):
    assert ob["obs_max_so_far"].notna().mean() >= 0.99
    assert (ob["obs_last_age_min"].dropna() <= 90).mean() >= 0.98


@needs_data
def test_max_so_far_below_official_high(ob):
    labels = pd.read_parquet(path("processed") / "labels.parquet")
    j = ob.merge(labels[labels["usable"]][["city", "date", "high"]], on=["city", "date"])
    # The METAR max can't exceed the official continuous max, apart from rounding (allow 1 °F).
    assert ((j["obs_max_so_far"] <= j["high"] + 1) | j["obs_max_so_far"].isna()).mean() >= 0.99


@needs_data
def test_max_never_decreases_during_day(ob):
    w = ob.pivot_table(index=["city", "date"], columns="snapshot", values="obs_max_so_far").dropna()
    assert (w["13:00"] >= w["10:00"]).all()
