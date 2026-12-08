"""Time conventions of the dashboard: the only conversions it makes (m6_plan.md §1).

* The API's times are ISO 8601 in UTC. They are parsed with an offset and sent as ``…Z``.
* NEM time is a fixed UTC+10 all year. Local Victorian time (Australia/Melbourne, with
  daylight saving) is shown only where labelled.
* Grids (5-minute intervals, 30-minute issue times) are anchored at the Unix epoch. NEM time
  is a whole number of half-hours from UTC, so the grids are the same in NEM time.
"""

from __future__ import annotations

import datetime as dt
from zoneinfo import ZoneInfo

UTC = dt.UTC
NEM = dt.timezone(dt.timedelta(hours=10), name="NEM")
LOCAL = ZoneInfo("Australia/Melbourne")
EPOCH = dt.datetime(1970, 1, 1, tzinfo=UTC)
DAY = dt.timedelta(days=1)


def _aware(t: dt.datetime, what: str = "time") -> dt.datetime:
    if t.tzinfo is None or t.utcoffset() is None:
        raise ValueError(f"{what} must carry a UTC offset, got {t.isoformat()}")
    return t


def parse_utc(text: str) -> dt.datetime:
    """An API timestamp (ISO 8601 with an offset, e.g. ``…Z``) as an aware UTC datetime."""
    return _aware(dt.datetime.fromisoformat(text), f"timestamp {text!r}").astimezone(UTC)


def iso_utc(t: dt.datetime) -> str:
    """How the dashboard sends a time: UTC, ``YYYY-MM-DDTHH:MM:SSZ``."""
    return _aware(t).astimezone(UTC).isoformat().replace("+00:00", "Z")


def to_nem(t: dt.datetime) -> dt.datetime:
    return _aware(t).astimezone(NEM)


def to_local(t: dt.datetime) -> dt.datetime:
    return _aware(t).astimezone(LOCAL)


def nem_date(t: dt.datetime) -> dt.date:
    return to_nem(t).date()


def from_nem(day: dt.date, clock: dt.time = dt.time()) -> dt.datetime:
    """A NEM date and wall-clock time as an aware UTC datetime."""
    if clock.tzinfo is not None:
        raise ValueError("the clock time is read as NEM time; pass it without a zone")
    return dt.datetime.combine(day, clock, NEM).astimezone(UTC)


def nem_day_window(day: dt.date) -> tuple[dt.datetime, dt.datetime]:
    """``(start, end)`` in UTC of NEM day ``day``: its 5-minute intervals start at or after
    ``start`` and end at or before ``end`` (288 intervals)."""
    start = from_nem(day)
    return start, start + DAY


def floor_to(t: dt.datetime, step: dt.timedelta) -> dt.datetime:
    """The latest grid point (epoch-anchored, ``step`` apart) at or before ``t``."""
    return EPOCH + ((_aware(t) - EPOCH) // step) * step


def ceil_to(t: dt.datetime, step: dt.timedelta) -> dt.datetime:
    """The earliest grid point at or after ``t``."""
    f = floor_to(t, step)
    return f if f == t else f + step


def on_grid(t: dt.datetime, step: dt.timedelta) -> bool:
    return floor_to(t, step) == t
