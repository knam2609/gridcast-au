"""Synthetic API responses and a fake source for the dashboard tests (m6_plan.md §4, steps 1-2).

The bodies have the shapes of the M5 API's responses (``gridcast.api.models``) with made-up
values; nothing here reads the database or the data root.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable, Mapping
from typing import Any

from gridcast.dashboard.source import Reply, Request
from gridcast.dashboard.times import UTC, iso_utc

FIRST_ISSUE = dt.datetime(2023, 7, 31, 14, 0, tzinfo=UTC)
HOLDOUT_START = dt.datetime(2025, 9, 30, 14, 0, tzinfo=UTC)
LAST_ISSUE = dt.datetime(2026, 9, 30, 13, 30, tzinfo=UTC)
HOLDOUT_END = LAST_ISSUE + dt.timedelta(minutes=30)


def fake_meta(
    first_event: dt.datetime | None = dt.datetime(2022, 5, 1, 23, 30, tzinfo=UTC),
    last_event: dt.datetime | None = dt.datetime(2026, 9, 21, 16, 45, tzinfo=UTC),
) -> dict[str, Any]:
    """``/v1/meta`` with the published ranges of the real archive (only the fields the
    dashboard reads so far)."""

    def split(name: str, first: dt.datetime, last: dt.datetime) -> dict[str, Any]:
        return {"split": name, "first_issue": iso_utc(first), "last_issue": iso_utc(last)}

    return {
        "api_version": "1",
        "region": "VIC1",
        "leads": 288,
        "lead_minutes": 5,
        "issue_every_minutes": 30,
        "interval_levels": [50, 80, 95],
        "splits": {
            "dev": [iso_utc(FIRST_ISSUE), iso_utc(HOLDOUT_START)],
            "holdout": [iso_utc(HOLDOUT_START), iso_utc(HOLDOUT_END)],
        },
        "products": [
            {
                "product": "demand_point",
                "splits": [
                    split("dev", FIRST_ISSUE, HOLDOUT_START - dt.timedelta(minutes=30)),
                    split("holdout", HOLDOUT_START, LAST_ISSUE),
                ],
            }
        ],
        "anomalies": [
            {
                "split": "dev",
                "first_event": None if first_event is None else iso_utc(first_event),
                "last_event": iso_utc(dt.datetime(2025, 9, 25, 3, 15, tzinfo=UTC)),
            },
            {
                "split": "holdout",
                "first_event": iso_utc(dt.datetime(2025, 9, 30, 17, 20, tzinfo=UTC)),
                "last_event": None if last_event is None else iso_utc(last_event),
            },
        ],
        "disclosures": [],
        "licences": [],
    }


def fake_event(
    event_id: int,
    first: dt.datetime,
    last: dt.datetime | None = None,
    tier: str = "notable",
    detectors: tuple[str, ...] = ("price_line_300",),
    categories: tuple[str, ...] = ("high price",),
) -> dict[str, Any]:
    """An ``AnomalySummary``: the peak is the first interval."""
    last = first if last is None else last
    return {
        "event_id": event_id,
        "run_id": 106,
        "split": "dev",
        "first_interval_end": iso_utc(first),
        "last_interval_end": iso_utc(last),
        "peak_interval_end": iso_utc(first),
        "tier": tier,
        "detectors": list(detectors),
        "categories": list(categories),
        "min_p": None,
        "lines_only": True,
        "summary": f"Event {event_id}.",
    }


def fake_evidence() -> dict[str, Any]:
    """Evidence shaped like the API's: groups of items, each labelled or unavailable."""
    src = "market_intervals.rrp_aud_mwh (DISPATCHPRICE.RRP)"
    return {
        "version": 1,
        "event": {
            "tier": {"unit": None, "known": "known at the time", "value": "severe", "source": src},
        },
        "values": {
            "price": {
                "unit": "$/MWh",
                "known": "known at the time",
                "value": 16600.0,
                "source": src,
            },
        },
        "weather": {
            "era5_temp": {"unit": "°C", "known": "retrospective", "value": 35.9, "source": "era5"},
            "gfs_temp_latest": {
                "unit": "°C",
                "known": "known at the time",
                "value": 33.6,
                "source": "gfs",
            },
        },
        "forecasts": {
            "aemo_p5min_latest": {"unavailable": "loaded from runs of 1 Sep 2024"},
            "aemo_predispatch_latest": {
                "unit": "MW",
                "known": "retrospective",
                "value": {"forecast": 7000.0},
                "source": "predispatch",
            },
        },
    }


class FakeSource:
    """Answers from a table of request key → reply, or from ``handler`` for other requests;
    records every request it is asked (``calls``)."""

    def __init__(
        self,
        replies: Mapping[str, Reply] | None = None,
        handler: Callable[[Request], Reply] | None = None,
        name: str = "the fake API",
    ) -> None:
        self.replies = dict(replies or {})
        self.handler = handler
        self.calls: list[str] = []
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def add(self, request: Request, status: int, body: Any) -> None:
        self.replies[request.key] = Reply.of(status, body)

    def fetch(self, request: Request) -> Reply:
        self.calls.append(request.key)
        if request.key in self.replies:
            return self.replies[request.key]
        if self.handler is not None:
            return self.handler(request)
        return Reply.of(404, {"detail": f"nothing at {request.key}"})
