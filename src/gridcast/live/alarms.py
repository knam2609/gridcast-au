"""The alarms' store (M7 step 5b; m7_plan.md §2.5, migration 0013).

A check says whether a kind (and subject) fires *now*; :func:`settle` turns that into
``monitor_alarms`` rows. An alarm opens when its check starts to fire and closes when it
stops. A check that cannot tell (``firing`` None) changes nothing. The host watcher
(:mod:`gridcast.live.notify`) sends the notifications and records when.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
from sqlalchemy import Engine, text

# Kinds in the plan's order. The watcher raises worker_silent; the worker raises the rest.
FEED_KINDS = ("dispatch_stale", "weather_stale", "weather_revised")
PIPELINE_KINDS = ("issue_late", "cycle_failed", "retrain_overdue", "retrain_failed", "disk_low")
WATCHER_KINDS = ("worker_silent",)
DAILY_KINDS = ("accuracy", "coverage", "alert_rate", "drift")
KINDS = (*FEED_KINDS, *PIPELINE_KINDS, *WATCHER_KINDS, *DAILY_KINDS)
SILENT_KINDS = frozenset({"drift"})  # shown, never notified

TEXTS: Mapping[str, str] = {
    "dispatch_stale": "No new dispatch data",
    "weather_stale": "No new GFS run",
    "weather_revised": "A stored GFS run was revised",
    "issue_late": "A forecast is late",
    "cycle_failed": "A forecast cycle failed",
    "retrain_overdue": "A retrain is overdue",
    "retrain_failed": "A retrain failed",
    "disk_low": "Low disk space",
    "worker_silent": "The live worker is silent",
    "accuracy": "Forecast error is high",
    "coverage": "Interval coverage is off",
    "alert_rate": "Too many anomaly alerts",
    "drift": "Inputs have drifted",
}


@dataclass(frozen=True, slots=True)
class Check:
    kind: str
    firing: bool | None  # None: cannot tell now, so the alarm keeps its state
    detail: dict[str, Any] = field(default_factory=dict)
    subject: str = ""

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"unknown alarm kind {self.kind!r}")

    @property
    def label(self) -> str:
        return f"{self.kind}:{self.subject}" if self.subject else self.kind


def _json(value: dict[str, Any]) -> str:
    return json.dumps(value, allow_nan=False, default=str)


def settle(
    engine: Engine, region: str, checks: Sequence[Check], now: pd.Timestamp
) -> dict[str, list[str]]:
    """Open and close alarms by ``checks``; returns the labels opened, closed and open."""
    keys = [(c.kind, c.subject) for c in checks]
    if len(set(keys)) != len(keys):
        raise ValueError("one check per kind and subject")
    opened, closed = [], []
    at = now.to_pydatetime()
    with engine.begin() as conn:
        rows = conn.execute(
            text(
                "SELECT alarm_id, kind, subject FROM monitor_alarms "
                "WHERE region_id = :r AND closed_at IS NULL ORDER BY alarm_id FOR UPDATE"
            ),
            {"r": region},
        ).all()
        held = {(r.kind, r.subject): int(r.alarm_id) for r in rows}
        for c in checks:
            key = (c.kind, c.subject)
            if c.firing is True and key not in held:
                conn.execute(
                    text(
                        "INSERT INTO monitor_alarms (region_id, kind, subject, opened_at, "
                        "detail, notify) VALUES (:r, :k, :s, :at, CAST(:d AS jsonb), :n)"
                    ),
                    {
                        "r": region,
                        "k": c.kind,
                        "s": c.subject,
                        "at": at,
                        "d": _json(c.detail),
                        "n": c.kind not in SILENT_KINDS,
                    },
                )
                opened.append(c.label)
            elif c.firing is False and key in held:
                conn.execute(
                    text(
                        "UPDATE monitor_alarms SET closed_at = greatest(:at, opened_at), "
                        "closing = CAST(:d AS jsonb) WHERE alarm_id = :id"
                    ),
                    {"at": at, "d": _json(c.detail), "id": held.pop(key)},
                )
                closed.append(c.label)
    still = [f"{k}:{s}" if s else k for k, s in held]
    return {"opened": opened, "closed": closed, "open": sorted([*still, *opened])}


COLUMNS = (
    "alarm_id, region_id, kind, subject, opened_at, closed_at, detail, closing, notify, "
    "notified_open_at, notified_closed_at"
)


def open_alarms(engine: Engine, region: str) -> list[dict[str, Any]]:
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                f"SELECT {COLUMNS} FROM monitor_alarms "
                "WHERE region_id = :r AND closed_at IS NULL ORDER BY opened_at, alarm_id"
            ),
            {"r": region},
        ).mappings()
        return [dict(r) for r in rows]
