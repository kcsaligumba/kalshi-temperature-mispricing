"""Download airport observations and build "observed so far" features.

    python scripts/build_observations.py

Writes data/processed/observations.parquet (one row per city, date, snapshot).
"""

import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.sources.iem import asos_range  # noqa: E402
from src.config import load_config, path  # noqa: E402
from src.features.observations import city_observation_features  # noqa: E402


def main():
    cfg = load_config()
    start = date.fromisoformat(cfg["splits"]["train_start"])
    end = date.fromisoformat(cfg["splits"]["test_end"])
    dates = [start + timedelta(days=i) for i in range((end - start).days + 1)]

    frames = []
    for city, c in cfg["cities"].items():
        obs = asos_range(c["cli_id"], start - timedelta(days=1), end + timedelta(days=1))
        print(f"{city}: {len(obs)} reports", flush=True)
        frames.append(city_observation_features(obs, city, dates, cfg["snapshots_lst"]))
    ob = pd.concat(frames, ignore_index=True)
    ob.to_parquet(path("processed") / "observations.parquet", index=False)

    # ---- summary
    print(f"\n{len(ob)} city-day-snapshots")
    print("\nMedian reports so far / share with no report / median age of last report (min):")
    print(ob.groupby("snapshot").agg(n_obs=("n_obs", "median"),
                                     no_obs=("obs_max_so_far", lambda s: s.isna().mean()),
                                     age=("obs_last_age_min", "median")).to_string())
    labels = pd.read_parquet(path("processed") / "labels.parquet")
    j = ob.merge(labels[labels["usable"]][["city", "date", "high"]], on=["city", "date"])
    j["gap"] = j["high"] - j["obs_max_so_far"]
    print("\nOfficial high minus max observed so far (°F): quantiles by snapshot")
    print(j.groupby("snapshot")["gap"].quantile([0.01, 0.1, 0.5, 0.9]).unstack().round(1).to_string())
    print("\nShare of days where the high was already reached (gap <= 0):")
    print((j["gap"] <= 0).groupby([j["city"], j["snapshot"]]).mean().unstack().round(3).to_string())
    bad = j[j["gap"] < -1]
    print(f"\nRows where the observed max exceeds the official high by more than 1 °F: {len(bad)}")
    if len(bad):
        print(bad[["city", "date", "snapshot", "obs_max_so_far", "high"]].head(20).to_string(index=False))
    print(f"\nWrote {path('processed') / 'observations.parquet'}")


if __name__ == "__main__":
    main()
