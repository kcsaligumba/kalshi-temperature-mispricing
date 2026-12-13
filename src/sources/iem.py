"""Iowa Environmental Mesonet (IEM), cached under data/raw/iem/.

CLI  = the NWS Daily Climate Report: the official daily high that Kalshi's rules name.
       IEM keeps one record per station per day (the latest report issued for that day).
ASOS = the airport's routine (hourly) and special METAR reports, used for "observed so far".
"""

import io
import json
import time
from datetime import date

import pandas as pd

from ..config import load_config, path
from .http import get


# ---------------------------------------------------------------- CLI (daily climate report)

def cli_year(station: str, year: int, refresh: bool = False) -> list[dict]:
    """All CLI records for one station (ICAO, e.g. KMDW) and calendar year,
    cached at data/raw/iem/cli_<station>_<year>.json."""
    cache = path("raw") / "iem" / f"cli_{station}_{year}.json"
    if cache.exists() and not refresh:
        data = json.loads(cache.read_text())
    else:
        data = get(load_config()["api"]["iem_cli"], {"station": station, "year": year})
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(data))
    return data.get("results", []) if isinstance(data, dict) else data


def cli_range(station: str, start: date, end: date, refresh: bool = False) -> list[dict]:
    """CLI records for a station between two dates (inclusive).
    refresh=True re-downloads only the current year, since new days keep arriving."""
    rows = []
    for year in range(start.year, end.year + 1):
        rows += cli_year(station, year, refresh=refresh and year == date.today().year)
    return [r for r in rows if start.isoformat() <= r["valid"] <= end.isoformat()]


# ---------------------------------------------------------------- ASOS (airport observations)

def parse_asos(text: str) -> pd.DataFrame:
    """IEM 'onlycomma' CSV -> columns time_utc (tz-aware UTC) and tmpf, missing values dropped."""
    df = pd.read_csv(io.StringIO(text), na_values=["M"])
    df = df.rename(columns={"valid": "time_utc"})
    df["time_utc"] = pd.to_datetime(df["time_utc"]).dt.tz_localize("UTC")
    df["tmpf"] = pd.to_numeric(df["tmpf"], errors="coerce")
    return df.dropna(subset=["tmpf"])[["time_utc", "tmpf"]].sort_values("time_utc").reset_index(drop=True)


def asos_year(station3: str, year: int) -> pd.DataFrame:
    """Observations for one station (3-letter id, e.g. MDW) and year.
    report_type 3 = routine hourly METAR, 4 = specials. Cached at data/raw/iem/asos_<station>_<year>.csv
    (delete the file to re-download)."""
    cache = path("raw") / "iem" / f"asos_{station3}_{year}.csv"
    if not cache.exists():
        text = get(load_config()["api"]["iem_asos"], {
            "station": station3, "data": "tmpf", "tz": "Etc/UTC", "format": "onlycomma",
            "latlon": "no", "missing": "M", "report_type": [3, 4],
            "year1": year, "month1": 1, "day1": 1, "year2": year + 1, "month2": 1, "day2": 1,
        }, as_json=False, timeout=300)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(text)
        time.sleep(1.0)
    return parse_asos(cache.read_text())


def asos_range(station3: str, start: date, end: date) -> pd.DataFrame:
    years = [asos_year(station3, y) for y in range(start.year, end.year + 1)]
    return pd.concat(years, ignore_index=True).drop_duplicates("time_utc").reset_index(drop=True)
