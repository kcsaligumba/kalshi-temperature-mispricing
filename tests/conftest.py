"""Shared test helpers: small synthetic day and bracket tables for the model and evaluation tests.

Use the `make_day` and `make_brackets` fixtures; they return the builder functions below.
"""

import numpy as np
import pandas as pd
import pytest


def synthetic_day(n_days=120, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-06", periods=n_days).date
    rows = []
    for city in ["NYC", "CHI"]:
        for d in dates:
            fc = rng.normal(50, 10)
            high = fc + 1.5 + rng.normal(0, 2)
            for snap, h in [("10:00", 10), ("13:00", 13)]:
                obs = high - rng.uniform(0, 6 if h == 10 else 2)
                rows.append(dict(
                    city=city, date=d, snapshot=snap, event_ticker=f"{city}-{d}", snapshot_hour=h,
                    fc_ncep_nbm_conus=fc, fc_ncep_nbm_conus_d2=fc + rng.normal(0, 1),
                    fc_gfs_seamless=fc + rng.normal(0, 2), fc_gfs_seamless_d2=fc + rng.normal(0, 2),
                    fc_ecmwf_ifs025=fc + rng.normal(0, 2), fc_ecmwf_ifs025_d2=fc + rng.normal(0, 2),
                    fc_spread=2.0, fc_trend=0.0, n_models=3, month=d.month,
                    doy_sin=0.0, doy_cos=1.0, obs_minus_fc=obs - fc, obs_last=obs - 1,
                    fc_rest_minus_obs=fc - obs, hours_left=24 - h, obs_last_age_min=30.0, n_obs=h,
                    obs_max_so_far=obs, mkt_minus_fc=1.5, mkt_sd=2.0, mkt_max_prob=0.4,
                    high=round(high), target_error=round(high) - fc))
    return pd.DataFrame(rows)


def synthetic_brackets(day):
    rows = []
    for _, r in day.iterrows():
        c = int(round(r["fc_ncep_nbm_conus"]))
        bounds = [(np.nan, c - 4), (c - 3, c - 2), (c - 1, c), (c + 1, c + 2), (c + 3, c + 4), (c + 5, np.nan)]
        for lo, hi in bounds:
            y = int((np.isnan(lo) or r["high"] >= lo) and (np.isnan(hi) or r["high"] <= hi))
            rows.append(dict(city=r["city"], date=r["date"], snapshot=r["snapshot"],
                             event_ticker=r["event_ticker"], lo=lo, hi=hi, y=y,
                             obs_max_so_far=r["obs_max_so_far"], market_prob=1 / 6))
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def make_day():
    return synthetic_day


@pytest.fixture(scope="session")
def make_brackets():
    return synthetic_brackets
