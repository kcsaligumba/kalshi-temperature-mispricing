"""Point-in-time forecast features, one row per (city, date).

For each model m in config.forecast.models:
  fc_<m>     max of the hourly `previous_day1` forecast over the CLI day (00-23 h local standard time)
  fc_<m>_d2  the same from `previous_day2` (the forecast one day earlier)
Across models:
  fc_mean    mean of the fc_<m> values that exist
  fc_spread  max - min of the fc_<m> values (model disagreement)
  fc_trend   mean(day1) - mean(day2): how the forecast moved over the last day
For the primary model (the first in the list, NBM):
  fc_rest_<HHMM>  max of its day1 forecast over the hours from that snapshot to the end of the day
                  (what is still expected to come, used with the observed max so far)

Why there is no leakage: a day1 value for hour H was issued at least ~24 h before H. The latest hour
of a CLI day is 23:00, so every value used was issued before ~23:00 the previous day, well before the
10:00 and 13:00 snapshots. (Open-Meteo's Historical Forecast API would leak; it is not used.)
"""

import pandas as pd

from ..config import load_config

MIN_HOURS = 20       # a model-day with fewer valid hours than this is treated as missing


def hourly_frame(responses: list[dict]) -> pd.DataFrame:
    """Stack quarterly responses into one hourly table: time (local standard), day1, day2."""
    frames = []
    for r in responses:
        h = r.get("hourly", {})
        if not h.get("time"):
            continue
        frames.append(pd.DataFrame({
            "time": pd.to_datetime(h["time"]),
            "day1": pd.to_numeric(pd.Series(h.get("temperature_2m_previous_day1")), errors="coerce"),
            "day2": pd.to_numeric(pd.Series(h.get("temperature_2m_previous_day2")), errors="coerce"),
        }))
    if not frames:
        return pd.DataFrame(columns=["time", "day1", "day2"])
    return pd.concat(frames).drop_duplicates("time").sort_values("time").reset_index(drop=True)


def daily_max(hourly: pd.DataFrame, col: str, from_hour: int = 0) -> pd.Series:
    """Max of `col` per CLI day over hours >= from_hour; NaN where too few hours are valid."""
    h = hourly[hourly["time"].dt.hour >= from_hour]
    g = h.groupby(h["time"].dt.date)[col]
    needed = min(MIN_HOURS, 24 - from_hour)
    return g.max().where(g.count() >= needed)


def model_features(hourly: pd.DataFrame, model: str, snapshots: list[str], primary: bool) -> pd.DataFrame:
    out = pd.DataFrame({f"fc_{model}": daily_max(hourly, "day1"),
                        f"fc_{model}_d2": daily_max(hourly, "day2")})
    if primary:
        for hhmm in snapshots:
            out[f"fc_rest_{hhmm.replace(':', '')}"] = daily_max(hourly, "day1", int(hhmm[:2]))
    return out


def combine(per_model: dict[str, pd.DataFrame], city: str) -> pd.DataFrame:
    df = pd.concat(per_model.values(), axis=1)
    d1 = df[[f"fc_{m}" for m in per_model]]
    d2 = df[[f"fc_{m}_d2" for m in per_model]]
    df["fc_mean"] = d1.mean(axis=1)
    df["fc_spread"] = d1.max(axis=1) - d1.min(axis=1)
    df["fc_trend"] = d1.mean(axis=1) - d2.mean(axis=1)
    df["n_models"] = d1.notna().sum(axis=1)
    df.index.name = "date"
    return df.reset_index().assign(city=city)


def city_features(city: str, responses_by_model: dict[str, list[dict]]) -> pd.DataFrame:
    cfg = load_config()
    models = cfg["forecast"]["models"]
    per_model = {m: model_features(hourly_frame(responses_by_model[m]), m, cfg["snapshots_lst"],
                                   primary=(m == models[0]))
                 for m in models}
    return combine(per_model, city)
