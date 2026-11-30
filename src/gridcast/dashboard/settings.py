"""The dashboard's settings, from environment variables (m6_plan.md §2.4).

* ``GRIDCAST_DASHBOARD_SOURCE``: ``api`` (the local stack) or ``snapshot`` (the public app;
  the default).
* ``GRIDCAST_DASHBOARD_API_URL``: the M5 API, default ``http://127.0.0.1:8000`` (in Compose,
  ``http://api:8000``).
* ``GRIDCAST_DASHBOARD_API_TIMEOUT_S``: per request, default 30.
* ``GRIDCAST_DASHBOARD_SNAPSHOT_RECORD``: the committed record of the public snapshot (its
  URL and SHA-256), default ``dashboard/snapshot.json`` in the checkout.
* ``GRIDCAST_DASHBOARD_SNAPSHOT``: a local snapshot file to read instead of downloading the
  recorded one; it is refused unless its SHA-256 is the recorded one.
* ``GRIDCAST_DASHBOARD_SNAPSHOT_CACHE``: where the download is kept, default
  ``gridcast-dashboard`` in the system's temporary directory.
* ``GRIDCAST_DASHBOARD_CACHE_MB``: the response cache, in raw response bytes, default 64.

The default source is the snapshot, so the public app needs no configuration; the local
Compose service and Make targets set ``api``.

:data:`MERGE_GAP` is the one constant the API does not serve: an anomaly event closes after
this many quiet minutes (``anomalies.events.merge_gap_minutes`` in ``configs/base.yaml``; a
unit test ties the two). Everything else the replay needs comes from ``/v1/meta``.
"""

from __future__ import annotations

import datetime as dt
import os
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

MERGE_GAP = dt.timedelta(minutes=30)

SOURCES = ("api", "snapshot")
PREFIX = "GRIDCAST_DASHBOARD_"
# src/gridcast/dashboard/settings.py → the checkout (or the public app's clone)
RECORD = Path(__file__).resolve().parents[3] / "dashboard" / "snapshot.json"


@dataclass(frozen=True)
class Settings:
    source: Literal["api", "snapshot"]
    api_url: str
    api_timeout_s: float
    snapshot_file: Path | None
    snapshot_record: Path
    snapshot_cache: Path
    cache_mb: int


def _number(
    env: Mapping[str, str], name: str, default: str, kind: type[float] | type[int]
) -> float:
    text = env.get(PREFIX + name, default)
    try:
        value = kind(text)
    except ValueError:
        raise ValueError(f"{PREFIX}{name} must be a positive number, got {text!r}") from None
    if not value > 0:
        raise ValueError(f"{PREFIX}{name} must be a positive number, got {text!r}")
    return value


def load(env: Mapping[str, str] | None = None) -> Settings:
    """The settings from ``env`` (default: the process environment); a bad value raises
    :class:`ValueError` naming the variable."""
    env = os.environ if env is None else env
    source = env.get(PREFIX + "SOURCE", "snapshot")
    if source not in SOURCES:
        raise ValueError(f"{PREFIX}SOURCE must be one of {list(SOURCES)}, got {source!r}")
    url = env.get(PREFIX + "API_URL", "http://127.0.0.1:8000").rstrip("/")
    if not url.startswith(("http://", "https://")):
        raise ValueError(f"{PREFIX}API_URL must start with http:// or https://, got {url!r}")
    snapshot = env.get(PREFIX + "SNAPSHOT")
    return Settings(
        source=source,  # type: ignore[arg-type]
        api_url=url,
        api_timeout_s=_number(env, "API_TIMEOUT_S", "30", float),
        snapshot_file=Path(snapshot) if snapshot else None,
        snapshot_record=Path(env.get(PREFIX + "SNAPSHOT_RECORD") or RECORD),
        snapshot_cache=Path(
            env.get(PREFIX + "SNAPSHOT_CACHE") or Path(tempfile.gettempdir()) / "gridcast-dashboard"
        ),
        cache_mb=int(_number(env, "CACHE_MB", "64", int)),
    )
