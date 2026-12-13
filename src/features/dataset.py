"""Assemble the modelling tables and the time-based splits.

day_table      one row per (city, date, snapshot). Inputs for the error model:
               forecasts, observations so far, a summary of the market, calendar features;
               target `target_error` = official high - NBM forecast.
bracket_table  one row per (city, date, snapshot, bracket). Inputs for the bracket-level models
               (logistic baseline, evaluation): bracket bounds relative to the forecast, market
               price, and the outcome `y` (1 if the bracket settled YES).

Splits are by date only (config.splits), so every model is trained on the past and judged on
later days, as it would be used in practice. `split` is NaN for dates outside all three ranges.

A row is `model_ok` when every input it needs exists and its label can be trusted:
clean market-day, usable label, complete market snapshot, an NBM forecast, at least one observation,
and no label conflict (observed max so far more than 1 °F above the label).
"""

from datetime import date

import numpy as np
import pandas as pd

from ..columns import PRIMARY_FC
from ..config import load_config



def assign_split(dates: pd.Series) -> pd.Series:
    s = load_config()["splits"]
    d = pd.to_datetime(dates)
    out = pd.Series(np.nan, index=dates.index, dtype="object")
    for name in ("train", "val", "test"):
        lo, hi = pd.Timestamp(s[f"{name}_start"]), pd.Timestamp(s[f"{name}_end"])
        out[(d >= lo) & (d <= hi)] = name
    return out


def bracket_centre(lo, hi):
    """Centre of a bracket in °F on the continuous scale. A two-degree bracket [45, 46] covers
    44.5-46.5, centre 45.5. Open tails get a centre one degree beyond their edge."""
    lo = pd.to_numeric(lo, errors="coerce")
    hi = pd.to_numeric(hi, errors="coerce")
    return np.where(lo.isna(), hi - 1.0, np.where(hi.isna(), lo + 1.0, (lo + hi) / 2))


def market_summary(snap: pd.DataFrame) -> pd.DataFrame:
    """Per (city, date, snapshot): the market's implied mean and spread of the high,
    from the de-vigged bracket probabilities, plus liquidity measures."""
    s = snap[snap["complete"]].copy()
    s["centre"] = bracket_centre(s["lo"], s["hi"])
    s["pc"] = s["market_prob"] * s["centre"]
    g = s.groupby(["city", "date", "snapshot"])
    out = g.agg(mkt_mean=("pc", "sum"), mkt_mid_sum=("mid_sum", "first"),
                mkt_spread_mean=("spread", "mean"), mkt_volume=("volume_to_snapshot", "sum"))
    s = s.join(out["mkt_mean"], on=["city", "date", "snapshot"])
    s["dev2"] = s["market_prob"] * (s["centre"] - s["mkt_mean"]) ** 2
    out["mkt_sd"] = s.groupby(["city", "date", "snapshot"])["dev2"].sum() ** 0.5
    out["mkt_max_prob"] = g["market_prob"].max()
    return out.reset_index()


def build_day_table(labels, forecasts, observations, snapshots) -> pd.DataFrame:
    keep = ["city", "date", "event_ticker", "clean", "usable", "high", "label_source"]
    df = observations.merge(labels[keep], on=["city", "date"], how="left")
    df = df.merge(forecasts, on=["city", "date"], how="left")
    df = df.merge(market_summary(snapshots), on=["city", "date", "snapshot"], how="left")

    # the forecast for the rest of the day, for this row's snapshot
    df["fc_rest"] = np.select([df["snapshot"] == "10:00", df["snapshot"] == "13:00"],
                              [df["fc_rest_1000"], df["fc_rest_1300"]], np.nan)
    df["snapshot_hour"] = df["snapshot"].str[:2].astype(int)
    d = pd.to_datetime(df["date"])
    df["month"] = d.dt.month
    df["doy_sin"] = np.sin(2 * np.pi * d.dt.dayofyear / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * d.dt.dayofyear / 365.25)
    df["obs_minus_fc"] = df["obs_max_so_far"] - df[PRIMARY_FC]
    df["fc_rest_minus_obs"] = df["fc_rest"] - df["obs_max_so_far"]
    df["mkt_minus_fc"] = df["mkt_mean"] - df[PRIMARY_FC]
    df["target_error"] = df["high"].astype(float) - df[PRIMARY_FC]

    df["label_conflict"] = df["obs_max_so_far"] > df["high"].astype(float) + 1
    df["model_ok"] = (df["clean"].fillna(False) & df["usable"].fillna(False) & df["mkt_mean"].notna()
                      & df[PRIMARY_FC].notna() & df["obs_max_so_far"].notna() & ~df["label_conflict"])
    # a label conflict on one snapshot discredits the whole day
    bad_days = df.loc[df["label_conflict"], ["city", "date"]].drop_duplicates()
    bad = df.set_index(["city", "date"]).index.isin(pd.MultiIndex.from_frame(bad_days))
    df.loc[bad, "model_ok"] = False

    df["split"] = assign_split(df["date"])
    return df.sort_values(["date", "city", "snapshot"]).reset_index(drop=True)


def build_bracket_table(snapshots, day_table) -> pd.DataFrame:
    feats = ["city", "date", "snapshot", "split", "model_ok", "high", PRIMARY_FC, "fc_mean",
             "fc_spread", "fc_rest", "obs_max_so_far", "hours_left", "month", "mkt_mean", "mkt_sd"]
    b = snapshots.merge(day_table[feats], on=["city", "date", "snapshot"], how="left")
    lo = pd.to_numeric(b["lo"], errors="coerce")
    hi = pd.to_numeric(b["hi"], errors="coerce")
    fc = b[PRIMARY_FC]
    b["centre"] = bracket_centre(b["lo"], b["hi"])
    b["is_low_tail"] = lo.isna()
    b["is_high_tail"] = hi.isna()
    # continuous edges of the bracket relative to the forecast (±inf for open tails)
    b["edge_lo_minus_fc"] = (lo - 0.5).fillna(-np.inf) - fc
    b["edge_hi_minus_fc"] = (hi + 0.5).fillna(np.inf) - fc
    b["centre_minus_fc"] = b["centre"] - fc
    # The bracket is (almost surely) already impossible if the observed max is more than 1 °F
    # above its top. The 1 °F margin covers METAR-vs-CLI rounding (e.g. PHL 2026-01-18: METAR
    # max 35.6 °F, CLI high 35 °F, so the 34-35 bracket still won).
    b["ruled_out"] = (b["obs_max_so_far"] > hi + 1).fillna(False)
    b["y"] = (b["result"] == "yes").astype(int)
    b["model_ok"] = b["model_ok"].fillna(False) & b["complete"]
    return b.sort_values(["date", "city", "snapshot", "centre"]).reset_index(drop=True)


def split_summary(day_table: pd.DataFrame) -> pd.DataFrame:
    """Market-days (primary snapshot, model_ok) per split and city, with date ranges."""
    primary = load_config()["primary_snapshot"]
    d = day_table[(day_table["snapshot"] == primary) & day_table["model_ok"]]
    t = d.pivot_table(index="split", columns="city", values="date", aggfunc="count").reindex(["train", "val", "test"])
    t["total"] = t.sum(axis=1)
    rng = d.groupby("split")["date"].agg(["min", "max"])
    return t.join(rng)
