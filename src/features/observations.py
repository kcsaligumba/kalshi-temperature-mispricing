"""What had been observed by each snapshot, one row per (city, date, snapshot).

  obs_max_so_far    highest temperature reported from the start of the CLI day up to the snapshot
  obs_last          the most recent reported temperature at the snapshot
  obs_last_age_min  minutes between that report and the snapshot
  n_obs             number of reports in the window
  hours_left        hours remaining in the CLI day after the snapshot

Only reports with time <= snapshot are used (tested). The METAR max is a lower bound on the
official CLI high, which is a continuous maximum; usually it is within 1 °F.
"""

import numpy as np
import pandas as pd

from ..timeutil import cli_day_window, snapshot_utc


def _naive_utc(ts) -> np.datetime64:
    return np.datetime64(pd.Timestamp(ts).tz_convert("UTC").tz_localize(None), "ns")


def snapshot_features(times: np.ndarray, temps: np.ndarray, city: str, d, hhmm: str) -> dict:
    """times: sorted naive-UTC datetime64[ns] array of one station's reports; temps: matching °F."""
    start, end = cli_day_window(city, d)
    snap = snapshot_utc(city, d, hhmm)
    lo = np.searchsorted(times, _naive_utc(start), side="left")
    hi = np.searchsorted(times, _naive_utc(snap), side="right")     # a report exactly at the snapshot counts
    row = {"city": city, "date": d, "snapshot": hhmm, "snapshot_utc": snap,
           "n_obs": int(hi - lo), "hours_left": (end - snap).total_seconds() / 3600,
           "obs_max_so_far": np.nan, "obs_last": np.nan, "obs_last_age_min": np.nan, "obs_last_utc": pd.NaT}
    if hi > lo:
        last = pd.Timestamp(times[hi - 1]).tz_localize("UTC")
        row.update(obs_max_so_far=float(temps[lo:hi].max()), obs_last=float(temps[hi - 1]),
                   obs_last_age_min=(snap - last).total_seconds() / 60, obs_last_utc=last)
    return row


def city_observation_features(obs: pd.DataFrame, city: str, dates, snapshots: list[str]) -> pd.DataFrame:
    """obs: columns time_utc (tz-aware UTC) and tmpf for the city's station."""
    obs = obs.sort_values("time_utc")
    times = obs["time_utc"].dt.tz_convert("UTC").dt.tz_localize(None).to_numpy(dtype="datetime64[ns]")
    temps = obs["tmpf"].to_numpy(dtype=float)
    return pd.DataFrame([snapshot_features(times, temps, city, d, h) for d in dates for h in snapshots])
