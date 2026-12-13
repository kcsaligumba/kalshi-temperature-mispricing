"""Time helpers. The ONE place that defines the CLI day and the snapshot times.

The NWS CLI day runs midnight to midnight local STANDARD time all year, so during daylight saving
time it covers 1am-1am on the clock. Each city's `std_tz` in config.yaml is a fixed-offset zone
(e.g. Etc/GMT+6 = UTC-6 for Chicago) that never shifts for DST, so plain arithmetic in that zone
gives the right window in every season.
"""

from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

from .config import load_config


def std_zone(city: str) -> ZoneInfo:
    return ZoneInfo(load_config()["cities"][city]["std_tz"])


def cli_day_window(city: str, d: date) -> tuple[datetime, datetime]:
    """(start, end) of the CLI day in UTC: [00:00, 24:00) local standard time."""
    start = datetime.combine(d, time(0, 0), tzinfo=std_zone(city))
    return start.astimezone(timezone.utc), (start + timedelta(days=1)).astimezone(timezone.utc)


def snapshot_utc(city: str, d: date, hhmm: str) -> datetime:
    """A snapshot time given as local standard time on the CLI day, e.g. "10:00", in UTC."""
    h, m = map(int, hhmm.split(":"))
    return datetime.combine(d, time(h, m), tzinfo=std_zone(city)).astimezone(timezone.utc)
