# Forecast-driven mispricing detection in Kalshi daily temperature markets

For each Kalshi "highest temperature today" market,
the model estimates the probability of each temperature bracket from weather forecasts and what has
been observed so far, compares it with the market price, and flags brackets where the gap is large
enough to be worth betting on after fees.

- `DATA_CARD.md`: the data sources, their terms, splits and known issues. The data itself is not published (Kalshi's API terms do not allow sharing it), but `scripts/run_pipeline.py` rebuilds it from the public sources.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/smoke_test.py  # optional: checks every data source is reachable
```

## Building the data

```bash
python scripts/run_pipeline.py                   # every data and modelling step (never the test evaluation)
python scripts/run_pipeline.py --from forecasts  # resume from a step
python scripts/run_pipeline.py --only dataset    # one step
python scripts/run_pipeline.py --only test       # the one-time test evaluation, only on its own
python -m pytest                                 # checks for every step
```

Every download is cached under `data/raw/`, so re-running rebuilds the processed tables in about a
minute without downloading again. The first full run takes 2-3 hours, almost all of it the Kalshi price
download (Kalshi answers only a few requests per second).

| Step | Script | Output (`data/processed/`) |
|---|---|---|
| catalogue | `build_catalogue.py` | `brackets.parquet`, `events.parquet`: every market-day and its 6 brackets |
| labels | `build_labels.py` | `labels.parquet`: official daily high (NWS CLI) per city-day |
| prices | `fetch_prices.py` | hourly Kalshi prices, cached in `data/raw/kalshi/candles/` |
| snapshots | `build_snapshots.py` | `snapshots.parquet`: bid/ask/mid and market probability at 10:00 and 13:00 |
| forecasts | `build_forecasts.py` | `forecasts.parquet`: NBM / GFS / ECMWF day-ahead forecast features |
| observations | `build_observations.py` | `observations.parquet`: max temperature observed so far |
| dataset | `build_dataset.py` | `day_table.parquet`, `bracket_table.parquet`, train/val/test splits |

## Modelling

```bash
python scripts/train_baselines.py   # baselines, scored on validation only
python scripts/train_model.py       # proposed model variants on validation; freezes results/final_config.yaml
python scripts/evaluate_test.py     # ONE-TIME test evaluation: scores, paired bootstrap, betting sim
```

| Step | Script | Output |
|---|---|---|
| baselines | `train_baselines.py` | `results/baselines_val.csv`: market, naive forecast and logistic baselines on validation |
| model | `train_model.py` | `results/model_variants_val.csv`, `results/final_config.yaml`: LightGBM error model (P1), truncation (P2), market stack (P3) |
| test | `evaluate_test.py` | `results/scores_test.csv`, `bootstrap_test.csv`, `betting_test.csv`, `figures/{reliability_test,pnl_test}.png` |

## Report assets

```bash
python scripts/make_report_assets.py   # results/report/tables.md and fig1-fig6 PNGs
```

## The app

```bash
python scripts/run_app.py --city CHI --date 2026-12-01               # one market-day, 10:00 snapshot
python scripts/run_app.py --city CHI --date 2026-12-01 --snapshot 13:00 --tau 0
python scripts/run_app.py --list test                                 # days available
python scripts/run_app.py --scan test --tau 0                         # every flag in the test window
```

For each bracket it shows bid/ask, the market probability, the model probability (P3, with the forecast-only P2 alongside), the edge after fees for YES and NO, a BUY flag when the edge beats the threshold chosen on validation, and which bracket won. The first run fits the frozen model and caches it in `data/models/`. `notebooks/demo.ipynb` is the same thing with charts, for the demo.

## Layout

```
config.yaml          cities, stations, snapshot times, date splits, endpoints
scripts/             one script per pipeline step + run_pipeline.py
notebooks/           demo.ipynb (the app with charts)
src/
  config.py          loads config.yaml, project paths
  columns.py         shared column names and keys (primary forecast, event/day keys)
  app.py             the app: bracket table, edge after fees, flags
  timeutil.py        the CLI day (local standard time) and snapshot times
  sources/           API clients with caching: http.py (shared retries), kalshi, iem, openmeteo
  features/          raw data -> processed tables, one module per step
  models/            baselines, the proposed model, and its frozen rebuild (proposed.py)
  evaluation/        metrics, bootstrap, betting simulation
tests/               pytest checks, one file per step; conftest.py has shared synthetic data
data/                raw/ caches and processed/ tables (not in git)
results/             tables and figures for the report
```
