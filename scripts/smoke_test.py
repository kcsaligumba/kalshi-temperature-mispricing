"""Smoke tests: check every data source the project depends on before we build on it.

Run from the project folder:
    python scripts/smoke_test.py

What it checks (one section per data source):
  1. Kalshi    - historical cutoff; each series' settlement source names the station in config.yaml;
                 settled-market history per city (count, earliest/latest date, strike types);
                 one candlestick request.
  2. NWS       - station coordinates match config.yaml (within 2 km).
  3. IEM CLI   - daily climate report highs exist for each station.
  4. IEM ASOS  - hourly observations exist for each station.
  5. Open-Meteo Previous Runs - forecasts at fixed lead times for each model; earliest date with data.

Every raw response is saved to data/raw/smoke/ so you can inspect it.
A summary is written to data/raw/smoke/summary.json. Exit code is 1 if any check failed.
"""

import json
import math
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import requests
import yaml

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "config.yaml").read_text())
API = CFG["api"]
OUT = ROOT / CFG["paths"]["raw"] / "smoke"
OUT.mkdir(parents=True, exist_ok=True)

SESSION = requests.Session()
SESSION.headers["User-Agent"] = API["user_agent"]

results = {}   # check name -> {"ok": bool, ...details}


# ---------------------------------------------------------------- helpers
def get(url, params=None, as_json=True, retries=3):
    """GET with simple retry/backoff on 429 and 5xx."""
    for attempt in range(retries):
        r = SESSION.get(url, params=params, timeout=60)
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(2 ** attempt)
            continue
        r.raise_for_status()
        return r.json() if as_json else r.text
    r.raise_for_status()


def save(name, obj):
    path = OUT / name
    if isinstance(obj, str):
        path.write_text(obj)
    else:
        path.write_text(json.dumps(obj, indent=2, default=str))


def record(check, ok, **details):
    results[check] = {"ok": bool(ok), **details}
    flag = "PASS" if ok else "FAIL"
    extra = "  ".join(f"{k}={v}" for k, v in details.items())
    print(f"[{flag}] {check}  {extra}")


def run(check, fn):
    """Run one check; an exception counts as a failure instead of stopping the script."""
    try:
        fn()
    except Exception as e:  # noqa: BLE001 - we want every check to run
        record(check, False, error=f"{type(e).__name__}: {e}")


def km_between(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi, dlmb = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    return 6371 * 2 * math.asin(math.sqrt(a))


def kalshi_pages(path, params):
    """Yield every item from a cursor-paginated Kalshi list endpoint."""
    key = path.rstrip("/").split("/")[-1]  # e.g. ".../historical/markets" -> "markets"
    cursor = ""
    while True:
        page = get(f"{API['kalshi']}{path}", {**params, "cursor": cursor})
        yield from page.get(key, [])
        cursor = page.get("cursor") or ""
        if not cursor:
            return


# ---------------------------------------------------------------- 1. Kalshi
def kalshi_cutoff():
    cut = get(f"{API['kalshi']}/historical/cutoff")
    save("kalshi_cutoff.json", cut)
    record("kalshi.cutoff", bool(cut), cutoff=cut)


def kalshi_series(city, c):
    s = get(f"{API['kalshi']}/series/{c['series']}")
    save(f"kalshi_series_{city}.json", s)
    series = s.get("series", s)
    sources = series.get("settlement_sources", [])
    text = json.dumps(sources).upper()
    # Markets closing up to Aug 14, 2026 listed an NWS CLI link like ...product=CLI&issuedby=MDW.
    # Since the Aug 15, 2026 closes Kalshi settles via The Weather Company, but each market's
    # rules_primary still names the NWS CLI station (e.g. "(CLIMDW)"), so we accept either.
    names_station = f"ISSUEDBY={c['cli_id']}" in text or c["station"] in text
    latest = get(f"{API['kalshi']}/markets",
                 {"series_ticker": c["series"], "status": "settled", "limit": 20}).get("markets", [])
    rules = max(latest, key=lambda m: m["close_time"]).get("rules_primary", "") if latest else ""
    cli_in_rules = f"CLI{c['cli_id']}".upper() in rules.upper()
    record(f"kalshi.series.{city}", names_station or cli_in_rules,
           title=series.get("title"), settlement_sources=sources, cli_in_rules=cli_in_rules)


def kalshi_history(city, c):
    """All settled markets for the series (historical tier + live tier after the cutoff)."""
    markets = list(kalshi_pages("/historical/markets", {"series_ticker": c["series"], "limit": 1000}))
    markets += list(kalshi_pages("/markets", {"series_ticker": c["series"], "status": "settled", "limit": 1000}))
    save(f"kalshi_markets_{city}.json", markets)
    closes = sorted(m["close_time"][:10] for m in markets if m.get("close_time"))
    events = {m["event_ticker"] for m in markets}
    record(f"kalshi.history.{city}", len(markets) > 0,
           n_markets=len(markets), n_events=len(events),
           first_close=closes[0] if closes else None, last_close=closes[-1] if closes else None,
           strike_types=sorted({str(m.get("strike_type")) for m in markets}))  # older markets have strike_type=None
    return markets


def kalshi_candles(city, markets):
    """One candlestick request for the most recently settled market of the first city."""
    cutoff = results.get("kalshi.cutoff", {}).get("cutoff", {}) or {}
    m = max(markets, key=lambda m: m["close_time"])
    close = datetime.fromisoformat(m["close_time"].replace("Z", "+00:00"))
    params = {"start_ts": int((close - timedelta(days=1)).timestamp()),
              "end_ts": int(close.timestamp()), "period_interval": 60}
    cut_ts = cutoff.get("market_settled_ts")
    historical = cut_ts is not None and close < datetime.fromisoformat(str(cut_ts).replace("Z", "+00:00"))
    url = (f"{API['kalshi']}/historical/markets/{m['ticker']}/candlesticks" if historical else
           f"{API['kalshi']}/series/{m['ticker'].split('-')[0]}/markets/{m['ticker']}/candlesticks")
    data = get(url, params)
    save(f"kalshi_candles_{m['ticker']}.json", data)
    candles = data.get("candlesticks", [])
    record(f"kalshi.candles.{city}", len(candles) > 0, ticker=m["ticker"],
           endpoint="historical" if historical else "live", n_candles=len(candles),
           sample=candles[-1] if candles else None)


def kalshi_candles_historical(city, markets):
    """One /historical candlestick request for the latest market that settled before the cutoff."""
    cut_ts = (results.get("kalshi.cutoff", {}).get("cutoff", {}) or {}).get("market_settled_ts")
    cut = datetime.fromisoformat(str(cut_ts).replace("Z", "+00:00"))
    old = [m for m in markets
           if datetime.fromisoformat(m["close_time"].replace("Z", "+00:00")) < cut]
    m = max(old, key=lambda m: m["close_time"])
    close = datetime.fromisoformat(m["close_time"].replace("Z", "+00:00"))
    params = {"start_ts": int((close - timedelta(days=1)).timestamp()),
              "end_ts": int(close.timestamp()), "period_interval": 60}
    data = get(f"{API['kalshi']}/historical/markets/{m['ticker']}/candlesticks", params)
    save(f"kalshi_candles_{m['ticker']}.json", data)
    candles = data.get("candlesticks", [])
    record(f"kalshi.candles_historical.{city}", len(candles) > 0, ticker=m["ticker"],
           n_candles=len(candles), sample=candles[-1] if candles else None)


# ---------------------------------------------------------------- 2. NWS station coordinates
def nws_station(city, c):
    st = get(f"{API['nws_stations']}/{c['station']}")
    lon, lat = st["geometry"]["coordinates"][:2]
    d = km_between(c["lat"], c["lon"], lat, lon)
    record(f"nws.coords.{city}", d < 2.0, nws_lat=round(lat, 4), nws_lon=round(lon, 4), km_off=round(d, 2))


# ---------------------------------------------------------------- 3. IEM CLI (labels)
def iem_cli(city, c):
    data = get(API["iem_cli"], {"station": c["station"], "year": date.today().year})
    save(f"iem_cli_{city}.json", data)
    rows = data.get("results", data) if isinstance(data, dict) else data
    highs = [r for r in rows if isinstance(r.get("high"), (int, float))]
    record(f"iem.cli.{city}", len(highs) > 0, n_days_with_high=len(highs),
           last=(highs[-1]["valid"], highs[-1]["high"]) if highs else None)


# ---------------------------------------------------------------- 4. IEM ASOS (observations so far)
def iem_asos(city, c):
    d = date.today() - timedelta(days=2)  # one full UTC day, two days ago
    e = d + timedelta(days=1)
    text = get(API["iem_asos"], {
        "station": c["cli_id"], "data": "tmpf", "tz": "Etc/UTC", "format": "onlycomma",
        "latlon": "no", "missing": "M", "report_type": [3, 4],   # 3 = routine METAR, 4 = special
        "year1": d.year, "month1": d.month, "day1": d.day,
        "year2": e.year, "month2": e.month, "day2": e.day,
    }, as_json=False)
    save(f"iem_asos_{city}.csv", text)
    lines = [ln for ln in text.splitlines()[1:] if ln and not ln.endswith(",M")]
    record(f"iem.asos.{city}", len(lines) > 10, n_obs=len(lines), first=lines[0] if lines else None)


# ---------------------------------------------------------------- 5. Open-Meteo Previous Runs (forecasts)
def om_request(c, model, start, end):
    return get(API["open_meteo_previous_runs"], {
        "latitude": c["lat"], "longitude": c["lon"], "models": model,
        "hourly": ",".join(CFG["forecast"]["variables"]),
        "temperature_unit": CFG["forecast"]["temperature_unit"],
        "timezone": c["std_tz"], "start_date": start, "end_date": end,
    })


def has_values(data, var="temperature_2m_previous_day1"):
    vals = data.get("hourly", {}).get(var, [])
    return sum(v is not None for v in vals)


def open_meteo(city, c):
    end = date.today() - timedelta(days=1)
    start = end - timedelta(days=6)
    for model in CFG["forecast"]["models"]:
        data = om_request(c, model, start.isoformat(), end.isoformat())
        save(f"om_{city}_{model}.json", data)
        n = has_values(data)
        record(f"openmeteo.{city}.{model}", n > 100, non_null_hours=n,
               timezone=data.get("timezone"), utc_offset_s=data.get("utc_offset_seconds"))


def open_meteo_earliest(c):
    """For each model, the earliest of a few probe dates that has previous_day1 data (first city only)."""
    probes = ["2024-01-15", "2024-07-01", "2025-01-01", "2025-07-01", "2026-01-01"]
    for model in CFG["forecast"]["models"]:
        found = None
        for p in probes:
            try:
                if has_values(om_request(c, model, p, p)) > 0:
                    found = p
                    break
            except requests.HTTPError:
                continue
        record(f"openmeteo.earliest.{model}", found is not None, earliest_probe_with_data=found)


# ---------------------------------------------------------------- main
def main():
    print(f"Smoke tests  {datetime.now(timezone.utc).isoformat(timespec='seconds')}\n")
    run("kalshi.cutoff", kalshi_cutoff)

    first_city_markets = None
    for city, c in CFG["cities"].items():
        run(f"kalshi.series.{city}", lambda: kalshi_series(city, c))
        holder = {}
        run(f"kalshi.history.{city}", lambda: holder.setdefault("m", kalshi_history(city, c)))
        if first_city_markets is None and holder.get("m"):
            first_city_markets = (city, holder["m"])
        run(f"nws.coords.{city}", lambda: nws_station(city, c))
        run(f"iem.cli.{city}", lambda: iem_cli(city, c))
        run(f"iem.asos.{city}", lambda: iem_asos(city, c))
        run(f"openmeteo.{city}", lambda: open_meteo(city, c))
        time.sleep(0.5)

    if first_city_markets:
        city, markets = first_city_markets
        run(f"kalshi.candles.{city}", lambda: kalshi_candles(city, markets))
        run(f"kalshi.candles_historical.{city}", lambda: kalshi_candles_historical(city, markets))
    first = next(iter(CFG["cities"].values()))
    run("openmeteo.earliest", lambda: open_meteo_earliest(first))

    save("summary.json", results)
    failed = [k for k, v in results.items() if not v["ok"]]
    print(f"\n{len(results) - len(failed)} passed, {len(failed)} failed")
    for k in failed:
        print("  FAILED:", k)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
