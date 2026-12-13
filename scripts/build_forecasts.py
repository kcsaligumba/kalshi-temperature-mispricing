"""Download forecasts and build daily forecast features.

    python scripts/build_forecasts.py

Writes data/processed/forecasts.parquet (one row per city and date) and prints coverage and
forecast accuracy against the labels.
"""

import sys
from datetime import date
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config, path  # noqa: E402
from src.features.forecasts import city_features  # noqa: E402
from src.sources.openmeteo import hourly_forecasts  # noqa: E402


def main():
    cfg = load_config()
    start = date.fromisoformat(cfg["splits"]["train_start"])
    end = date.fromisoformat(cfg["splits"]["test_end"])
    models = cfg["forecast"]["models"]

    frames = []
    for city in cfg["cities"]:
        print(f"{city}: downloading/reading {len(models)} models", flush=True)
        responses = {m: hourly_forecasts(city, m, start, end) for m in models}
        f = city_features(city, responses)
        frames.append(f[(f["date"] >= start) & (f["date"] <= end)])
    fc = pd.concat(frames, ignore_index=True)
    fc.to_parquet(path("processed") / "forecasts.parquet", index=False)

    # ---- summary
    print(f"\n{len(fc)} city-days")
    print("\nShare of city-days with a forecast, by model:")
    print(fc[[f"fc_{m}" for m in models]].notna().groupby(fc["city"]).mean().round(3).to_string())
    labels = pd.read_parquet(path("processed") / "labels.parquet")
    j = labels[labels["usable"]].merge(fc, on=["city", "date"])
    print("\nMean absolute error vs the official high (°F), by city and model:")
    mae = {m: (j["high"] - j[f"fc_{m}"]).abs().groupby(j["city"]).mean() for m in models}
    mae["fc_mean"] = (j["high"] - j["fc_mean"]).abs().groupby(j["city"]).mean()
    print(pd.DataFrame(mae).round(2).to_string())
    print("\nMean error (official high - forecast), i.e. bias:")
    print(pd.DataFrame({m: (j["high"] - j[f"fc_{m}"]).groupby(j["city"]).mean() for m in models}).round(2).to_string())
    print(f"\nWrote {path('processed') / 'forecasts.parquet'}")


if __name__ == "__main__":
    main()
