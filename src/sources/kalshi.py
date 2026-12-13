"""Kalshi: settled markets and hourly candlesticks, cached under data/raw/kalshi/.

Settled markets live in two tiers: the archive (`/historical/...`) for markets settled
before the cutoff, and the live tier after it. We read both and de-duplicate by ticker.

Candles are cached per event (city-day) as data/raw/kalshi/candles/<event_ticker>.json =
{ticker: [candles]}, so an interrupted download resumes where it stopped. Kalshi answers slowly
(about 2-4 requests/s in practice), so many requests run in parallel under a shared rate limit.
"""

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path

from ..config import load_config, path
from .http import RateLimiter, get


def _base() -> str:
    return load_config()["api"]["kalshi"]


# ---------------------------------------------------------------- settled markets

def _paginate(endpoint: str, params: dict) -> list[dict]:
    """Collect every item from a cursor-paginated list endpoint such as /markets."""
    key = endpoint.rstrip("/").split("/")[-1]          # "/historical/markets" -> "markets"
    items, cursor = [], ""
    while True:
        page = get(f"{_base()}{endpoint}", {**params, "cursor": cursor}, timeout=60)
        items.extend(page.get(key, []))
        cursor = page.get("cursor") or ""
        if not cursor:
            return items


def dedupe_by_ticker(markets: list[dict]) -> list[dict]:
    """Keep one record per ticker: the most recently updated one."""
    best: dict[str, dict] = {}
    for m in markets:
        prev = best.get(m["ticker"])
        if prev is None or (m.get("updated_time") or "") >= (prev.get("updated_time") or ""):
            best[m["ticker"]] = m
    return list(best.values())


def settled_markets(series: str, refresh: bool = False) -> list[dict]:
    """All settled markets for a series, cached at data/raw/kalshi/markets_<series>.json."""
    cache: Path = path("raw") / "kalshi" / f"markets_{series}.json"
    if cache.exists() and not refresh:
        return dedupe_by_ticker(json.loads(cache.read_text()))
    markets = _paginate("/historical/markets", {"series_ticker": series, "limit": 1000})
    markets += _paginate("/markets", {"series_ticker": series, "status": "settled", "limit": 1000})
    markets = dedupe_by_ticker(markets)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(markets))
    return markets


# ---------------------------------------------------------------- candlesticks

def cutoff_ts(refresh: bool = False) -> datetime:
    """Kalshi's market_settled_ts: markets settled before it live in the archive tier."""
    cache = path("raw") / "kalshi" / "cutoff.json"
    if refresh or not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(get(f"{_base()}/historical/cutoff", timeout=60)))
    return datetime.fromisoformat(json.loads(cache.read_text())["market_settled_ts"].replace("Z", "+00:00"))


def candle_url(ticker: str, close_time: datetime, cutoff: datetime) -> str:
    if close_time < cutoff:
        return f"{_base()}/historical/markets/{ticker}/candlesticks"
    series = ticker.split("-")[0]
    return f"{_base()}/series/{series}/markets/{ticker}/candlesticks"


def event_cache(event_ticker: str) -> Path:
    return path("raw") / "kalshi" / "candles" / f"{event_ticker}.json"


def request_window(day_start: datetime, last_snapshot: datetime) -> tuple[datetime, datetime]:
    """Candles from 36 h before the CLI day starts (markets open the day before) to the last snapshot."""
    return day_start - timedelta(hours=36), last_snapshot


def fetch_event(event_ticker: str, markets: list[dict], start: datetime, end: datetime,
                cutoff: datetime, limiter: RateLimiter) -> str:
    """Download hourly candles in [start, end] for all brackets of one event; cache them."""
    out = {}
    for m in markets:
        close = datetime.fromisoformat(m["close_time"].replace("Z", "+00:00"))
        data = get(candle_url(m["ticker"], close, cutoff),
                   {"start_ts": int(start.timestamp()), "end_ts": int(end.timestamp()),
                    "period_interval": 60}, timeout=60, limiter=limiter, max_backoff=30)
        out[m["ticker"]] = data.get("candlesticks", [])
    f = event_cache(event_ticker)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(out))
    tmp.replace(f)                       # atomic: never leaves a half-written cache file
    return event_ticker


def fetch_all(jobs: list[dict], rate: float = 12.0, workers: int = 24, log_every: int = 200):
    """jobs: [{event_ticker, markets, start, end}]. Skips events already cached.
    Returns [(event_ticker, error)] for events that failed; re-running retries only those."""
    cutoff = cutoff_ts()
    todo = [j for j in jobs if not event_cache(j["event_ticker"]).exists()]
    print(f"{len(jobs) - len(todo)} events cached, {len(todo)} to download", flush=True)
    limiter, failed, done, t0 = RateLimiter(rate), [], 0, time.time()
    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(fetch_event, j["event_ticker"], j["markets"], j["start"], j["end"],
                               cutoff, limiter): j["event_ticker"] for j in todo}
        for fut in as_completed(futures):
            try:
                fut.result()
            except Exception as e:  # noqa: BLE001 - record and keep going; a re-run retries it
                failed.append((futures[fut], f"{type(e).__name__}: {e}"))
            done += 1
            if done % log_every == 0:
                print(f"  {done}/{len(todo)} events  ({time.time() - t0:.0f}s)", flush=True)
    return failed
