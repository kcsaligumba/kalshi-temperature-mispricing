"""Open-Meteo Previous Runs API: hourly forecasts at fixed lead times, cached on disk.

`temperature_2m_previous_day1` at hour H is the value forecast about 24 h before H (day2: 48 h).
Requests use the station's coordinates and the city's fixed standard-time zone, so the returned
hourly timestamps are already on the CLI-day clock. Requests are split into calendar quarters
to keep each response small; each quarter is cached separately.
"""

import json
import time
from datetime import date, timedelta

from ..config import load_config, path
from .http import get


def quarters(start: date, end: date) -> list[tuple[date, date]]:
    """Split [start, end] into calendar-quarter chunks."""
    out, s = [], start
    while s <= end:
        q_end_month = ((s.month - 1) // 3 + 1) * 3
        nxt = date(s.year + (q_end_month == 12), q_end_month % 12 + 1, 1)
        e = min(end, nxt - timedelta(days=1))
        out.append((s, e))
        s = e + timedelta(days=1)
    return out


def hourly_forecasts(city: str, model: str, start: date, end: date) -> list[dict]:
    """Raw API responses (one per quarter) for one city and model, from cache when possible."""
    cfg = load_config()
    c = cfg["cities"][city]
    responses = []
    for s, e in quarters(start, end):
        cache = path("raw") / "openmeteo" / f"{city}_{model}_{s}_{e}.json"
        if not cache.exists():
            data = get(cfg["api"]["open_meteo_previous_runs"], {
                "latitude": c["lat"], "longitude": c["lon"], "models": model,
                "hourly": ",".join(cfg["forecast"]["variables"]),
                "temperature_unit": cfg["forecast"]["temperature_unit"],
                "timezone": c["std_tz"], "start_date": s.isoformat(), "end_date": e.isoformat(),
            }, max_backoff=60)
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(data))
            time.sleep(1.0)                      # stay well inside the free-tier limits
        responses.append(json.loads(cache.read_text()))
    return responses
