"""Synthetic API responses and a fake source for the dashboard tests (m6_plan.md §4, steps 1-2).

The bodies have the shapes of the M5 API's responses (``gridcast.api.models``) with made-up
values; nothing here reads the database or the data root.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Callable, Mapping
from typing import Any

from gridcast.dashboard.source import Reply, Request
from gridcast.dashboard.times import UTC, from_nem, iso_utc, parse_utc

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


# --------------------------------------------------------------------------- a synthetic API

PRICE_LAST = dt.datetime(2026, 9, 29, 14, 0, tzinfo=UTC)
ACTUALS_FIRST = dt.datetime(2021, 9, 30, 14, 5, tzinfo=UTC)
ACTUALS_LAST = dt.datetime(2026, 10, 1, 14, 0, tzinfo=UTC)
NULL_LEADS = (5, 200)
STEP = dt.timedelta(minutes=5)
HALF_HOUR = dt.timedelta(minutes=30)
EPOCH = dt.datetime(1970, 1, 1, tzinfo=UTC)
T_DEV = dt.datetime(2024, 2, 13, 3, 47, tzinfo=UTC)  # 13:47 NEM, off the issue grid
T_HOLD = dt.datetime(2026, 1, 20, 5, 31, tzinfo=UTC)

DISCLOSURE_TEXTS = {
    "intervals_rearranged": "The served intervals are the rearranged CQR row (synthetic).",
    "dev_forecasts_looked_at_twice": "Development forecasts were looked at twice (synthetic).",
    "anomaly_v2_post_hoc": "Anomaly recipe v2 is post hoc on development (synthetic).",
    "price_baselines": "Price forecasts are baselines; $300 and $5,000 are lines (synthetic).",
    "archive_not_live": "This is an archive, not a live service (see `splits`; synthetic).",
}


def _point(issue: dt.datetime, lead: int) -> float:
    k = (issue - EPOCH) // HALF_HOUR
    return 5000.0 + 1000.0 * math.sin((6 * k + lead) / 40.0) + lead / 3.0


def _bounds(p: float) -> dict[str, float]:
    return {
        "lo95_mw": p - 900.25,
        "lo80_mw": p - 500.5,
        "lo50_mw": p - 200.1,
        "hi50_mw": p + 180.3,
        "hi80_mw": p + 470.7,
        "hi95_mw": p + 880.9,
    }


def _null_bounds() -> dict[str, None]:
    return dict.fromkeys(("lo95_mw", "lo80_mw", "lo50_mw", "hi50_mw", "hi80_mw", "hi95_mw"))


def _split(t: dt.datetime) -> str:
    return "dev" if t < HOLDOUT_START else "holdout"


def synthetic_events() -> list[dict[str, Any]]:
    """Events around T_DEV and T_HOLD: closed, open, not yet started, outside the window."""
    m = dt.timedelta(minutes=1)
    rows = [
        (1, dt.datetime(2023, 12, 1, 0, 0, tzinfo=UTC), 0, "notable", ("price_line_300",)),
        (2, dt.datetime(2024, 2, 10, 1, 0, tzinfo=UTC), 6, "severe", ("price_level",)),
        (3, dt.datetime(2024, 2, 12, 6, 35, tzinfo=UTC), 0, "notable", ("price_line_300",)),
        (4, dt.datetime(2024, 2, 13, 2, 5, tzinfo=UTC), 38, "severe", ("demand_level",)),
        (5, dt.datetime(2024, 2, 13, 6, 0, tzinfo=UTC), 2, "notable", ("price_line_300",)),
        (6, dt.datetime(2026, 1, 19, 1, 0, tzinfo=UTC), 2, "notable", ("demand_level",)),
        (7, T_HOLD - 11 * m, 1, "severe", ("robust_distance",)),
    ]
    cats = {
        "price_line_300": "high price",
        "price_level": "high price",
        "demand_level": "unusual demand",
        "robust_distance": "multivariate",
    }
    out = []
    for i, first, steps, tier, dets in rows:
        ev = fake_event(i, first, first + steps * STEP, tier, dets, tuple(cats[d] for d in dets))
        ev["split"] = _split(first)
        out.append(ev)
    return out


# The monitoring endpoints (M7 step 4d): the worker now, fixed.
MONITOR_NOW = dt.datetime(2026, 12, 22, 3, 7, tzinfo=UTC)


def _monitor_tick(at: str, ok: bool) -> dict[str, Any]:
    steps = [{"name": "market", "ok": True, "seconds": 1.2, "error": None, "detail": {}}]
    if not ok:
        steps.append(
            {
                "name": "cycle",
                "ok": False,
                "seconds": 0.4,
                "error": "RuntimeError: gap",
                "detail": {},
            }
        )
    return {
        "tick_id": 1,
        "mode": "full",
        "git_sha": "abc",
        "started_at": at,
        "seconds": 3.0,
        "ok": ok,
        "steps": steps,
    }


MONITOR_STATUS = {
    "region": "VIC1",
    "now": iso_utc(MONITOR_NOW),
    "live_start": "2026-09-30T14:00:00Z",
    "worker": {
        "last_tick": _monitor_tick("2026-12-22T03:05:00Z", True),
        "ticks_24h": 288,
        "failed_ticks_24h": 1,
        "steps": [
            {
                "name": "cycle",
                "last_at": "2026-12-22T03:05:00Z",
                "last_ok": True,
                "last_error": None,
                "last_ok_at": "2026-12-22T03:05:00Z",
                "runs_24h": 288,
                "failures_24h": 1,
            },
        ],
    },
    "feeds": {
        "market_last": "2026-12-22T03:05:00Z",
        "generation_last": "2026-12-22T03:05:00Z",
        "official_last": "2026-12-21T14:00:00Z",
        "gfs_last_run": "2026-12-21T18:00:00Z",
        "gfs_available_at": "2026-12-22T00:41:00Z",
        "era5_last": None,
    },
    "cycles": {
        "published": 3900,
        "backfill": 3896,
        "live": 4,
        "first_issue": "2026-09-30T14:00:00Z",
        "last_issue": "2026-12-22T03:00:00Z",
        "last_finished_at": "2026-12-22T03:05:41Z",
        "next_issue": "2026-12-22T03:30:00Z",
        "events": 52,
        "open_events": 1,
        "open_events_at": "2026-12-22T03:00:00Z",
    },
    "retrains": {
        "stored": [
            {
                "label": "2026-08-01",
                "models": [
                    {"model_name": "lgbm_C", "run_id": 111, "status": "success"},
                    {"model_name": "qr_lgbm_C", "run_id": 112, "status": "success"},
                ],
            },
            {
                "label": "2026-11-01",
                "models": [
                    {"model_name": "lgbm_C", "run_id": 115, "status": "success"},
                    {"model_name": "qr_lgbm_C", "run_id": 116, "status": "success"},
                ],
            },
        ],
        "serving": "2026-11-01",
        "next_scheduled": "2027-02-01",
        "due": None,
    },
    "open_alarms": [],
}


def monitor_alarm(kind: str, title: str, subject: str = "", **over: Any) -> dict[str, Any]:
    return {
        "alarm_id": 1,
        "kind": kind,
        "subject": subject,
        "title": title,
        "opened_at": "2026-12-22T02:40:00Z",
        "closed_at": None,
        "detail": {"free_gb": 9.5, "least_gb": 15.0, "error": None},
        "closing": None,
        "notify": kind != "drift",
        "notified_open_at": None,
        "notified_closed_at": None,
        **over,
    }


def _monitor_days() -> list[dict[str, Any]]:
    """Three days: accuracy leaves its limit on the last, coverage stays inside."""
    out = []
    for k, day in enumerate((dt.date(2026, 12, 19), dt.date(2026, 12, 20), dt.date(2026, 12, 21))):
        for metric, subject, value, lower, upper in (
            ("accuracy", "", 380.0 + 20 * k, None, 407.7),
            ("alert_rate", "price_level", 0.012, None, 0.0565),
            ("coverage", "", 0.8, 0.6431, 0.9038),
            ("drift", "demand", 0.6, None, 0.514),
        ):
            out.append(
                {
                    "day": day.isoformat(),
                    "day_start": iso_utc(from_nem(day)),
                    "metric": metric,
                    "subject": subject,
                    "value": value,
                    "n": 1000,
                    "lower_limit": lower,
                    "upper_limit": upper,
                    "breached": value > upper,
                    "computed_at": "2026-12-22T00:00:00Z",
                }
            )
    return out


def _monitor_cycle(issue: str, kind: str, saved: bool) -> dict[str, Any]:
    return {
        "issue_time": issue,
        "kind": kind,
        "retrain": "2026-11-01",
        "market_last": issue,
        "started_at": issue,
        "finished_at": issue,
        "seconds": 9.2 if saved else 1.9,
        "demand_rows": 288,
        "state_saved": saved,
        "v2_intervals": 6,
        "v2_events": 0,
        "git_sha": "abc",
    }


class SyntheticApi:
    """Answers every request the dashboard makes with deterministic synthetic bodies shaped
    like the M5 API's, over the real archive's published ranges. ``faults`` maps a request
    path (exact, or a prefix ending in ``*``) to the (status, body) to answer instead."""

    def __init__(self, faults: Mapping[str, tuple[int, Any]] | None = None) -> None:
        self.faults = dict(faults or {})
        self.events = synthetic_events()
        self.alarms: list[dict[str, Any]] = []
        self.calls: list[str] = []

    @property
    def name(self) -> str:
        return "the synthetic API"

    def fetch(self, request: Request) -> Reply:
        self.calls.append(request.key)
        for path, (status, body) in self.faults.items():
            if path == request.path or (path.endswith("*") and request.path.startswith(path[:-1])):
                return Reply.of(status, body)
        params = dict(request.params)
        path = request.path
        if path == "/v1/meta":
            return Reply.of(200, self.meta())
        if path == "/health":
            return Reply.of(200, {"status": "ok", "checks": {}})
        if path == "/v1/forecasts/demand":
            return self._issue(params, self.demand)
        if path == "/v1/forecasts/price":
            return self._issue(params, self.price, last=PRICE_LAST)
        if path == "/v1/forecasts/demand/explain":
            return self._issue(params, self.explain)
        if path == "/v1/forecasts/demand/evolution":
            return self.evolution(parse_utc(params["target_end"]))
        if path == "/v1/actuals":
            return self.actuals(parse_utc(params["start"]), parse_utc(params["end"]))
        if path == "/v1/anomalies":
            return self.anomalies(params)
        if path.startswith("/v1/anomalies/"):
            return self.event(int(path.rsplit("/", 1)[1]))
        if path == "/v1/monitor/status":
            open_now = [a for a in self.alarms if a["closed_at"] is None]
            return Reply.of(200, {**MONITOR_STATUS, "open_alarms": open_now})
        if path == "/v1/monitor/cycles":
            cycles = [
                _monitor_cycle("2026-12-22T02:00:00Z", "backfill", True),
                _monitor_cycle("2026-12-22T02:30:00Z", "live", False),
                _monitor_cycle("2026-12-22T03:00:00Z", "live", False),
            ]
            return Reply.of(200, {"region": "VIC1", "start": "", "end": "", "cycles": cycles})
        if path == "/v1/monitor/ticks":
            ticks = [
                _monitor_tick("2026-12-21T20:00:00Z", False),
                _monitor_tick("2026-12-22T03:05:00Z", True),
            ]
            return Reply.of(200, {"start": "", "end": "", "ticks": ticks})
        if path == "/v1/monitor/alarms":
            body = {"region": "VIC1", "start": "", "end": "", "alarms": self.alarms}
            return Reply.of(200, body)
        if path == "/v1/monitor/days":
            body = {"region": "VIC1", "start": "", "end": "", "days": _monitor_days()}
            return Reply.of(200, body)
        return Reply.of(404, {"detail": f"no route {path}"})

    def meta(self) -> dict[str, Any]:
        meta = fake_meta()
        metrics = {
            "source": "forecast_metrics: synthetic",
            "n": 1000,
            "values": {"mae": 263.5600829437499, "bias": -5.207035280611127},
        }
        meta["products"][0].update(label="LightGBM C demand forecast (synthetic)", unit="MW")
        for s in meta["products"][0]["splits"]:
            s["metrics"] = metrics
        meta["products"].append(
            {
                "product": "price_persistence",
                "label": "Price persistence (synthetic)",
                "unit": "AUD/MWh",
                "splits": [
                    {
                        "split": "dev",
                        "first_issue": iso_utc(FIRST_ISSUE),
                        "last_issue": iso_utc(HOLDOUT_START - HALF_HOUR),
                        "metrics": {**metrics, "n": 7},
                    },
                    {
                        "split": "holdout",
                        "first_issue": iso_utc(HOLDOUT_START),
                        "last_issue": iso_utc(PRICE_LAST),
                    },
                ],
            }
        )
        meta["disclosures"] = [
            {"key": k, "text": v, "sources": []} for k, v in DISCLOSURE_TEXTS.items()
        ]
        meta["licences"] = [
            {"data": "Market data", "licence": "AEMO permissions", "attribution": "AEMO"},
            {"data": "Weather", "licence": "CC BY 4.0", "attribution": "Open-Meteo.com"},
        ]
        return meta

    def _issue(self, params: Mapping[str, str], make: Any, last: dt.datetime = LAST_ISSUE) -> Reply:
        t = parse_utc(params["issue_time"])
        if not FIRST_ISSUE <= t <= last:
            return Reply.of(404, {"detail": f"nothing issued at {iso_utc(t)}"})
        return Reply.of(200, make(t))

    def demand(self, t: dt.datetime) -> dict[str, Any]:
        leads = []
        for h in range(1, 289):
            p = None if h in NULL_LEADS else _point(t, h)
            leads.append(
                {
                    "lead": h,
                    "lead_minutes": 5 * h,
                    "target_end": iso_utc(t + h * STEP),
                    "point_mw": p,
                    **(_null_bounds() if p is None else _bounds(p)),
                }
            )
        return {
            "region": "VIC1",
            "issue_time": iso_utc(t),
            "split": _split(t),
            "unit": "MW",
            "point_run_id": 39,
            "interval_run_id": 109,
            "interval_method": "CQR around quantile LightGBM C, rearranged (synthetic)",
            "leads": leads,
        }

    def price(self, t: dt.datetime) -> dict[str, Any]:
        leads = [
            {
                "lead": h,
                "lead_minutes": 5 * h,
                "target_end": iso_utc(t + h * STEP),
                "persistence_aud_mwh": 80.0 + math.cos(h / 9.0) / 3.0,
                "median_profile_aud_mwh": 95.0 + math.sin(h / 7.0) / 7.0,
            }
            for h in range(1, 289)
        ]
        return {
            "region": "VIC1",
            "issue_time": iso_utc(t),
            "split": _split(t),
            "unit": "AUD/MWh",
            "baselines": True,
            "label": "Baselines, not a model (synthetic)",
            "persistence_run_id": 11,
            "median_profile_run_id": 14,
            "leads": leads,
        }

    def explain(self, t: dt.datetime) -> dict[str, Any]:
        leads = []
        for h in range(1, 289):
            if h in NULL_LEADS:
                continue
            p = _point(t, h)
            fams = [
                ("lead", "Lead time", -12.111645770934995 + h / 1000.0),
                ("calendar", "Calendar at the target", 40.5 + math.sin(h) / 3.0),
                ("weather", "Weather at the target", -3.25 * math.cos(h / 5.0)),
            ]
            leads.append(
                {
                    "lead": h,
                    "lead_minutes": 5 * h,
                    "target_end": iso_utc(t + h * STEP),
                    "fit": 0,
                    "target_form": "latest",
                    "forecast_mw": p,
                    "forecast_float64_mw": p + 1e-5,
                    "anchor": {"mw": 4900.5, "terms": ["dem_now"]},
                    "base_value_mw": 3.4992457965189283,
                    "families": [
                        {"family": f, "title": title, "contribution_mw": c} for f, title, c in fams
                    ],
                    "features": [
                        {"name": f"{f}_x", "family": f, "value": h / 7.0, "contribution_mw": c}
                        for f, _, c in fams
                    ],
                }
            )
        return {
            "region": "VIC1",
            "issue_time": iso_utc(t),
            "split": _split(t),
            "unit": "MW",
            "point_run_id": 39,
            "method": "TreeSHAP (synthetic): forecast = anchor + base value + contributions.",
            "gate": {
                "n": len(leads),
                "forecast_mismatches": 0,
                "max_forecast_diff_mw": 8.8e-05,
                "sum_failures": 0,
                "max_sum_error": 1.9e-13,
                "tolerance": 1e-06,
                "passed": True,
            },
            "leads_without_forecast": list(NULL_LEADS),
            "fits": [],
            "leads": leads,
        }

    def evolution(self, target: dt.datetime) -> Reply:
        items = []
        it = target - 288 * STEP
        it = EPOCH + -((EPOCH - it) // HALF_HOUR) * HALF_HOUR  # ceil to the issue grid
        while it < target:
            if FIRST_ISSUE <= it <= LAST_ISSUE:
                lead = (target - it) // STEP
                p = None if lead in NULL_LEADS else _point(it, lead)
                items.append(
                    {
                        "issue_time": iso_utc(it),
                        "split": _split(it),
                        "point_run_id": 39,
                        "interval_run_id": 109,
                        "lead": lead,
                        "lead_minutes": 5 * lead,
                        "point_mw": p,
                        **(_null_bounds() if p is None else _bounds(p)),
                    }
                )
            it += HALF_HOUR
        if not items:
            return Reply.of(404, {"detail": f"no published forecast targets {iso_utc(target)}"})
        return Reply.of(
            200, {"region": "VIC1", "target_end": iso_utc(target), "unit": "MW", "items": items}
        )

    def actuals(self, start: dt.datetime, end: dt.datetime) -> Reply:
        rows = []
        e = start + STEP
        while e <= end:
            if ACTUALS_FIRST <= e <= ACTUALS_LAST:
                k = (e - EPOCH) // STEP
                rows.append(
                    {
                        "interval_start": iso_utc(e - STEP),
                        "interval_end": iso_utc(e),
                        "demand_mw": 5100.0 + 800.0 * math.sin(k / 50.0) + 1 / 7,
                        "price_aud_mwh": 90.0 + 30.0 * math.cos(k / 20.0),
                        "price_status": "FIRM",
                        "apc_flag_bits": 0,
                        "administered_price_binding": False,
                        "market_cap_floor_binding": False,
                        "price_manually_overwritten": False,
                        "market_suspended": False,
                    }
                )
            e += STEP
        if not rows:
            return Reply.of(404, {"detail": "no interval lies inside the window"})
        return Reply.of(
            200, {"region": "VIC1", "start": iso_utc(start), "end": iso_utc(end), "intervals": rows}
        )

    def anomalies(self, params: Mapping[str, str]) -> Reply:
        lo, hi = parse_utc(params["start"]), parse_utc(params["end"])
        limit = int(params.get("limit", "100"))
        after = int(params.get("after", "0"))
        chosen = [e for e in self.events if lo <= parse_utc(e["first_interval_end"]) < hi]
        page = chosen[after : after + limit]
        nxt = str(after + limit) if after + limit < len(chosen) else None
        return Reply.of(
            200,
            {
                "region": "VIC1",
                "start": iso_utc(lo),
                "end": iso_utc(hi),
                "limit": limit,
                "events": page,
                "next": nxt,
            },
        )

    def event(self, event_id: int) -> Reply:
        for ev in self.events:
            if ev["event_id"] == event_id:
                return Reply.of(200, {**ev, "evidence": fake_evidence()})
        return Reply.of(404, {"detail": f"no served anomaly event {event_id}"})
