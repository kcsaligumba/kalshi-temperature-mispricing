# Data card: Kalshi daily high-temperature markets, forecasts and observations

This card describes the data used in the project. The data itself is **not published**, because Kalshi's API terms do not allow sharing its market data with third parties. Every table can be rebuilt from the original public sources with the code in this repository (`python scripts/run_pipeline.py`).

## Summary

| | |
|---|---|
| Unit | one city, one day (a "market-day"), at a snapshot time of 10:00 or 13:00 local standard time |
| Cities (settlement station) | New York (KNYC), Chicago (KMDW), Miami (KMIA), Austin (KAUS), Denver (KDEN), Philadelphia (KPHL), Los Angeles (KLAX) |
| Period | 2025-01-06 to 2026-12-09 (703 days per city) |
| Size | 4,921 market-days, 29,526 brackets; 9,842 day-snapshot rows, 59,052 bracket-snapshot rows |
| Label | which of the day's 6 brackets contains the official NWS Daily Climate Report (CLI) high |
| Collected | December 2026, by the author, from public APIs. Snapshots were reconstructed point in time from archives (no live collection). |

## Sources

| Source | What it gives | Terms | Shareable? |
|---|---|---|---|
| [Kalshi Trade API](https://docs.kalshi.com) (`KXHIGH*` series) | bracket bounds, settlement result, hourly bid/ask candles | [Developer Agreement](https://kalshi-public-docs.s3.amazonaws.com/Kalshi-Developer-Agreement.pdf): API data may not be shared with third parties without Kalshi's written permission | **No** |
| [Open-Meteo Previous Runs API](https://open-meteo.com/en/docs/previous-runs-api) | NBM, GFS and ECMWF forecasts of hourly temperature made about 24 h and 48 h ahead | [CC BY 4.0](https://open-meteo.com/en/licence), attribution required | Yes, with attribution |
| [Iowa Environmental Mesonet](https://mesonet.agron.iastate.edu/) (NWS CLI reports, ASOS observations) | official daily high (label), hourly airport observations | US government (NWS/FAA) data, redistributed by IEM; [disclaimer](https://mesonet.agron.iastate.edu/disclaimer.php) | Yes |

## Splits (by date, no overlap)

| Split | Dates | Market-days (10:00 snapshot) |
|---|---|---|
| Train | 2025-01-06 to 2026-09-30 | 4,429 |
| Validation | 2026-10-01 to 2026-11-15 | 322 |
| Test | 2026-11-16 to 2026-12-09 | 168 (24 per city) |

## Processing

1. **Catalogue:** every settled market-day and its 6 brackets.
2. **Labels:** CLI daily high from IEM, cross-checked against Kalshi's settled value (agree about 99.8% of the time).
3. **Prices:** the last hourly candle at or before each snapshot; mids are normalised to sum to 1 to give the market probability.
4. **Forecasts:** forecast highs over the CLI day (fixed-offset local standard time), using only runs issued before the snapshot.
5. **Observations:** highest observed temperature so far, latest reading, hours left.
6. **Dataset:** joins the above into `day_table` and `bracket_table`.

## Exclusions and known issues

- MIA 2026-04-11 dropped: disputed settlement, no bracket resolved YES, CLI high missing.
- NYC 2025-06-02 dropped: observed temperature by 13:00 exceeded the label.
- About 1.9% of bracket-snapshots have no candle in the 2 hours before the snapshot (Kalshi prints only when the book changes); almost all are tail brackets priced near 0¢.
- Since August 2026 Kalshi settles via The Weather Company while its rules still name the CLI station; labels use the CLI, which matches Kalshi's settled value about 99.8% of the time.
- The test set is small (168 market-days), so confidence intervals are wide.

## Intended use

Research on probability calibration and market efficiency. Not investment advice.

## How to rebuild

```bash
pip install -r requirements.txt
python scripts/run_pipeline.py      # downloads and caches raw data, builds data/processed/ (first run 2-3 hours)
```
