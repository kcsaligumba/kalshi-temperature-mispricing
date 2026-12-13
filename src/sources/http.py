"""One HTTP helper for every data source: retries with exponential backoff on rate limits (429),
server errors (5xx) and dropped connections, plus an optional shared rate limiter."""

import threading
import time

import requests

from ..config import load_config

_local = threading.local()


class RateLimiter:
    """At most `rate` requests per second across all threads."""

    def __init__(self, rate: float):
        self.interval = 1.0 / rate
        self.lock = threading.Lock()
        self.next_time = time.monotonic()

    def wait(self):
        with self.lock:
            now = time.monotonic()
            t = max(now, self.next_time)
            self.next_time = t + self.interval
        time.sleep(max(0.0, t - now))


def _session() -> requests.Session:
    """One session per thread (requests.Session is not thread-safe)."""
    if not hasattr(_local, "s"):
        _local.s = requests.Session()
        _local.s.headers["User-Agent"] = load_config()["api"]["user_agent"]
    return _local.s


def get(url: str, params: dict | None = None, *, as_json: bool = True, retries: int = 6,
        timeout: float = 120, limiter: RateLimiter | None = None, max_backoff: float = 60):
    """GET a URL and return parsed JSON (or text). Raises RuntimeError after `retries` failures."""
    for attempt in range(retries):
        if limiter is not None:
            limiter.wait()
        try:
            r = _session().get(url, params=params, timeout=timeout)
        except requests.RequestException:
            time.sleep(min(max_backoff, 2 ** attempt))
            continue
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(min(max_backoff, 2 ** attempt))
            continue
        r.raise_for_status()                       # other 4xx errors are bugs: fail loudly
        return r.json() if as_json else r.text
    raise RuntimeError(f"GET failed after {retries} attempts: {url}")
