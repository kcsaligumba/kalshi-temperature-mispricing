"""Forecast feature tests.

    python -m pytest tests/test_forecasts.py -v
"""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.config import load_config, path
from src.features.forecasts import combine, daily_max, hourly_frame, model_features
from src.sources.openmeteo import quarters


def _response(day: str, day1, day2=None):
    times = [f"{day}T{h:02d}:00" for h in range(24)]
    return {"hourly": {"time": times, "temperature_2m_previous_day1": day1,
                       "temperature_2m_previous_day2": day2 or day1}}


def test_quarters_cover_range_without_gaps():
    q = quarters(date(2025, 1, 6), date(2026, 12, 9))
    assert q[0] == (date(2025, 1, 6), date(2025, 3, 31))
    assert q[-1] == (date(2026, 10, 1), date(2026, 12, 9))
    assert all((b[0] - a[1]).days == 1 for a, b in zip(q, q[1:]))


def test_daily_max_uses_only_that_cli_day():
    # Two days; the second day's 00:00 value (99) must not leak into the first day's max.
    h = hourly_frame([_response("2026-12-01", list(range(40, 64))),
                      _response("2026-12-02", [99] + [30] * 23)])
    m = daily_max(h, "day1")
    assert m[date(2026, 12, 1)] == 63 and m[date(2026, 12, 2)] == 99


def test_missing_hours_give_nan():
    h = hourly_frame([_response("2026-12-01", [50] * 10 + [None] * 14)])
    assert np.isnan(daily_max(h, "day1")[date(2026, 12, 1)])


def test_rest_of_day_max():
    vals = [40] * 24
    vals[9], vals[15] = 70, 55              # warmest at 09:00, then 55 at 15:00
    h = hourly_frame([_response("2026-12-01", vals)])
    f = model_features(h, "m", ["10:00", "13:00"], primary=True)
    assert f.loc[date(2026, 12, 1), "fc_m"] == 70
    assert f.loc[date(2026, 12, 1), "fc_rest_1000"] == 55   # 09:00 is already in the past at 10:00


def test_combine_spread_and_trend():
    d = date(2026, 12, 1)
    a = pd.DataFrame({"fc_a": [46.0], "fc_a_d2": [45.0]}, index=[d])
    b = pd.DataFrame({"fc_b": [48.0], "fc_b_d2": [47.0]}, index=[d])
    out = combine({"a": a, "b": b}, "CHI").iloc[0]
    assert (out["fc_mean"], out["fc_spread"], out["fc_trend"], out["n_models"]) == (47.0, 2.0, 1.0, 2)


# ---------------------------------------------------------------- data tests

FC = path("processed") / "forecasts.parquet"
needs_data = pytest.mark.skipif(not FC.exists(), reason="run scripts/build_forecasts.py first")


@pytest.fixture(scope="module")
def fc():
    return pd.read_parquet(FC)


@needs_data
def test_one_row_per_city_day(fc):
    events = pd.read_parquet(path("processed") / "events.parquet")
    assert not fc.duplicated(["city", "date"]).any()
    assert len(fc) == len(events)


@needs_data
def test_coverage(fc):
    for m in load_config()["forecast"]["models"]:
        assert fc[f"fc_{m}"].notna().mean() >= 0.95, m
    assert (fc["n_models"] >= 1).mean() >= 0.995


@needs_data
def test_forecast_error_is_plausible(fc):
    labels = pd.read_parquet(path("processed") / "labels.parquet")
    j = labels[labels["usable"]].merge(fc, on=["city", "date"])
    mae = (j["high"] - j["fc_mean"]).abs().groupby(j["city"]).mean()
    # A day-ahead forecast of the daily high is typically off by 1.5-4 °F. Much lower would
    # suggest leakage (forecasts that already saw the answer); much higher, a wrong location/timezone.
    assert mae.between(0.8, 5.0).all(), mae


@needs_data
def test_internal_consistency(fc):
    assert (fc["fc_spread"].dropna() >= 0).all()
    primary = load_config()["forecast"]["models"][0]
    rest = fc[["fc_rest_1000", f"fc_{primary}"]].dropna()
    assert (rest["fc_rest_1000"] <= rest[f"fc_{primary}"] + 1e-9).all()
    assert fc["fc_mean"].dropna().between(-30, 125).all()
