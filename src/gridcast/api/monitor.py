"""What the live worker has stored, served read-only (M7 step 4d; m7_plan.md §2.4).

The worker's ticks and their steps (``live_ticks``), the published cycles (``live_cycles``),
the feeds' newest rows, the live retrains (``model_runs``) and, from step 5, the alarms
(``monitor_alarms``) and the daily metrics with the limits they were held against
(``monitor_days``: rolling accuracy and coverage, alert rate, drift).

Nothing here is cached: each request reads the tables. A database before migration 0011,
0012 or 0013 has no ticks, cycles or alarms, and those parts are empty.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd
from sqlalchemy import Connection, Engine, text

from gridcast.api import models as m
from gridcast.config import AppConfig
from gridcast.forecasting.origins import nem_midnight_utc
from gridcast.live.alarms import COLUMNS as ALARM_COLUMNS
from gridcast.live.alarms import TEXTS
from gridcast.live.continuation import live_batches, retrain_label, scheduled_retrains
from gridcast.live.forecast import stored_retrains
from gridcast.live.retrains import due_retrain

CYCLES_MAX_SPAN = pd.Timedelta(days=7)
TICKS_MAX_SPAN = pd.Timedelta(days=2)
DAILY_MAX_SPAN = pd.Timedelta(days=92)  # alarms and daily metrics
DEFAULT_SPAN = pd.Timedelta(hours=24)
ALARMS_SPAN = pd.Timedelta(days=7)
DAYS_SPAN = pd.Timedelta(days=28)
RECENT = pd.Timedelta(hours=24)
STEP_HISTORY = pd.Timedelta(days=7)
ISSUE_STEP = pd.Timedelta(minutes=30)


def now() -> pd.Timestamp:
    """The server's clock (tests replace it)."""
    return pd.Timestamp.now(tz="UTC")


def _ts(value: Any) -> pd.Timestamp | None:
    return None if value is None else pd.Timestamp(value).tz_convert("UTC")


def _dt(value: Any) -> Any:
    t = _ts(value)
    return None if t is None else t.to_pydatetime()


def _has(conn: Connection, table: str) -> bool:
    return conn.execute(text("SELECT to_regclass(:t)"), {"t": table}).scalar() is not None


def _tick(r: Any) -> m.Tick:
    return m.Tick(
        tick_id=int(r.tick_id),
        mode=r.mode,
        git_sha=r.git_sha,
        started_at=_dt(r.started_at),
        seconds=(r.finished_at - r.started_at).total_seconds(),
        ok=bool(r.ok),
        steps=[
            m.TickStep(
                name=str(s["name"]),
                ok=bool(s["ok"]),
                seconds=float(s["seconds"]),
                error=s.get("error"),
                detail=dict(s.get("detail") or {}),
            )
            for s in r.steps
        ],
    )


TICK_COLUMNS = "tick_id, mode, git_sha, started_at, finished_at, ok, steps"


def ticks(engine: Engine, lo: pd.Timestamp, hi: pd.Timestamp) -> list[m.Tick]:
    """Ticks started in [lo, hi), oldest first."""
    with engine.connect() as conn:
        if not _has(conn, "live_ticks"):
            return []
        rows = conn.execute(
            text(
                f"SELECT {TICK_COLUMNS} FROM live_ticks "
                "WHERE started_at >= :lo AND started_at < :hi ORDER BY started_at, tick_id"
            ),
            {"lo": lo.to_pydatetime(), "hi": hi.to_pydatetime()},
        ).all()
    return [_tick(r) for r in rows]


def _worker(conn: Connection, now: pd.Timestamp) -> m.WorkerStatus:
    if not _has(conn, "live_ticks"):
        return m.WorkerStatus(last_tick=None, ticks_24h=0, failed_ticks_24h=0, steps=[])
    last = conn.execute(
        text(
            f"SELECT {TICK_COLUMNS} FROM live_ticks ORDER BY started_at DESC, tick_id DESC LIMIT 1"
        )
    ).first()
    recent = conn.execute(
        text(
            "SELECT count(*) AS n, count(*) FILTER (WHERE NOT ok) AS failed FROM live_ticks "
            "WHERE started_at >= :since"
        ),
        {"since": (now - RECENT).to_pydatetime()},
    ).one()
    steps = conn.execute(
        text(
            """
            WITH s AS (
                SELECT t.started_at, t.tick_id, e ->> 'name' AS name,
                       (e ->> 'ok')::boolean AS ok, e ->> 'error' AS error
                FROM live_ticks t, jsonb_array_elements(t.steps) e
                WHERE t.started_at >= :history
            )
            SELECT DISTINCT ON (name) name, started_at AS last_at, ok AS last_ok,
                   error AS last_error,
                   max(started_at) FILTER (WHERE ok) OVER (PARTITION BY name) AS last_ok_at,
                   count(*) FILTER (WHERE started_at >= :since) OVER (PARTITION BY name) AS runs,
                   count(*) FILTER (WHERE started_at >= :since AND NOT ok)
                       OVER (PARTITION BY name) AS failures
            FROM s ORDER BY name, started_at DESC, tick_id DESC
            """
        ),
        {
            "history": (now - STEP_HISTORY).to_pydatetime(),
            "since": (now - RECENT).to_pydatetime(),
        },
    ).all()
    return m.WorkerStatus(
        last_tick=None if last is None else _tick(last),
        ticks_24h=int(recent.n),
        failed_ticks_24h=int(recent.failed),
        steps=[
            m.StepStatus(
                name=r.name,
                last_at=_dt(r.last_at),
                last_ok=bool(r.last_ok),
                last_error=r.last_error,
                last_ok_at=_dt(r.last_ok_at),
                runs_24h=int(r.runs),
                failures_24h=int(r.failures),
            )
            for r in steps
        ],
    )


def _feeds(conn: Connection, cfg: AppConfig, region: str) -> m.FeedStatus:
    def newest(table: str) -> Any:
        if not _has(conn, table):
            return None
        return conn.execute(
            text(f"SELECT max(interval_end) FROM {table} WHERE region_id = :r"), {"r": region}
        ).scalar()

    gfs = conn.execute(
        text(
            "SELECT run_init, max(available_at) AS available_at FROM weather_forecasts "
            "WHERE model = :model AND run_init = "
            "(SELECT max(run_init) FROM weather_forecasts WHERE model = :model) GROUP BY run_init"
        ),
        {"model": cfg.weather.forecasts.model},
    ).first()
    era5 = conn.execute(
        text(
            "SELECT site_id, max(valid_time) AS latest FROM weather_observations "
            "WHERE model = :model GROUP BY site_id"
        ),
        {"model": cfg.weather.observations.model},
    ).all()
    latest = {r.site_id: _ts(r.latest) for r in era5}
    sites = [latest.get(s) for s in cfg.weather.sites]
    have = [s for s in sites if s is not None]
    return m.FeedStatus(
        market_last=_dt(newest("market_intervals")),
        generation_last=_dt(newest("generation_intervals")),
        official_last=_dt(newest("market_official")),
        gfs_last_run=None if gfs is None else _dt(gfs.run_init),
        gfs_available_at=None if gfs is None else _dt(gfs.available_at),
        era5_last=min(have).to_pydatetime() if have and len(have) == len(sites) else None,
    )


def _cycles(conn: Connection, region: str, live_start: pd.Timestamp) -> m.CycleStatus:
    if not _has(conn, "live_cycles"):
        return m.CycleStatus(
            published=0,
            backfill=0,
            live=0,
            first_issue=None,
            last_issue=None,
            last_finished_at=None,
            next_issue=live_start.to_pydatetime(),
            events=0,
            open_events=None,
            open_events_at=None,
        )
    r = conn.execute(
        text(
            """
            SELECT count(*) AS n, count(*) FILTER (WHERE kind = 'backfill') AS backfill,
                   count(*) FILTER (WHERE kind = 'live') AS live,
                   min(issue_time) AS first, max(issue_time) AS last, max(finished_at) AS at,
                   coalesce(sum(jsonb_array_length(anomalies -> 'events')), 0) AS events
            FROM live_cycles WHERE region_id = :r
            """
        ),
        {"r": region},
    ).one()
    run = conn.execute(
        text(
            "SELECT anomalies -> 'run' AS run FROM live_cycles WHERE region_id = :r "
            "ORDER BY issue_time DESC LIMIT 1"
        ),
        {"r": region},
    ).scalar()
    last = _ts(r.last)
    return m.CycleStatus(
        published=int(r.n),
        backfill=int(r.backfill),
        live=int(r.live),
        first_issue=_dt(r.first),
        last_issue=_dt(r.last),
        last_finished_at=_dt(r.at),
        next_issue=(live_start if last is None else last + ISSUE_STEP).to_pydatetime(),
        events=int(r.events),
        open_events=None if not run else int(run["open_events"]),
        open_events_at=None if not run else _dt(run["until"]),
    )


def _retrains(engine: Engine, cfg: AppConfig, region: str, now: pd.Timestamp) -> m.RetrainStatus:
    by: dict[str, list[m.RetrainModel]] = {}
    for row in live_batches(engine, region):
        label = row["config"].get("retrain")
        if label is None:
            continue
        by.setdefault(str(label), []).append(
            m.RetrainModel(
                model_name=row["model_name"], run_id=int(row["run_id"]), status=row["status"]
            )
        )
    serving = stored_retrains(engine, region)
    ahead = now + pd.DateOffset(months=cfg.ml.retrain_every_months + 1)
    upcoming = [t for t in scheduled_retrains(cfg, ahead) if t > now]
    return m.RetrainStatus(
        stored=[m.Retrain(label=k, models=v) for k, v in sorted(by.items())],
        serving=str(serving[-1][0]["config"]["retrain"]) if serving else None,
        next_scheduled=retrain_label(upcoming[0]),
        due=due_retrain(engine, cfg, region, now),
    )


def _alarms(conn: Connection, region: str, where: str, params: dict[str, Any]) -> list[m.Alarm]:
    if not _has(conn, "monitor_alarms"):
        return []
    rows = conn.execute(
        text(
            f"SELECT {ALARM_COLUMNS} FROM monitor_alarms WHERE region_id = :r AND {where} "
            "ORDER BY opened_at, alarm_id"
        ),
        {"r": region, **params},
    ).all()
    return [
        m.Alarm(
            alarm_id=int(r.alarm_id),
            kind=r.kind,
            subject=r.subject,
            title=TEXTS[r.kind],
            opened_at=_dt(r.opened_at),
            closed_at=_dt(r.closed_at),
            detail=dict(r.detail),
            closing=None if r.closing is None else dict(r.closing),
            notify=bool(r.notify),
            notified_open_at=_dt(r.notified_open_at),
            notified_closed_at=_dt(r.notified_closed_at),
        )
        for r in rows
    ]


def alarms(engine: Engine, region: str, lo: pd.Timestamp, hi: pd.Timestamp) -> list[m.Alarm]:
    """The alarms open at some time in [lo, hi), oldest first."""
    with engine.connect() as conn:
        return _alarms(
            conn,
            region,
            "opened_at < :hi AND (closed_at IS NULL OR closed_at >= :lo)",
            {"lo": lo.to_pydatetime(), "hi": hi.to_pydatetime()},
        )


def days(engine: Engine, region: str, lo: pd.Timestamp, hi: pd.Timestamp) -> list[m.MetricDay]:
    """The daily metrics of the NEM days that start in [lo, hi)."""
    with engine.connect() as conn:
        if not _has(conn, "monitor_days"):
            return []
        rows = conn.execute(
            text(
                """
                SELECT * FROM (
                    SELECT day, day::timestamp AT TIME ZONE 'Etc/GMT-10' AS day_start, metric,
                           subject, value, n, lower_limit, upper_limit, breached, computed_at
                    FROM monitor_days WHERE region_id = :r
                ) d WHERE day_start >= :lo AND day_start < :hi
                ORDER BY day, metric, subject
                """
            ),
            {"r": region, "lo": lo.to_pydatetime(), "hi": hi.to_pydatetime()},
        ).all()
    return [
        m.MetricDay(
            day=r.day,
            day_start=_dt(r.day_start),
            metric=r.metric,
            subject=r.subject,
            value=float(r.value),
            n=None if r.n is None else int(r.n),
            lower_limit=r.lower_limit,
            upper_limit=float(r.upper_limit),
            breached=bool(r.breached),
            computed_at=_dt(r.computed_at),
        )
        for r in rows
    ]


def status(engine: Engine, cfg: AppConfig, region: str, now: pd.Timestamp) -> m.MonitorStatus:
    live_start = nem_midnight_utc(str(cfg.live.start))
    with engine.connect() as conn:
        worker = _worker(conn, now)
        feeds = _feeds(conn, cfg, region)
        cycles = _cycles(conn, region, live_start)
        alarms = _alarms(conn, region, "closed_at IS NULL", {})
    return m.MonitorStatus(
        region=region,
        now=now.to_pydatetime(),
        live_start=live_start.to_pydatetime(),
        worker=worker,
        feeds=feeds,
        cycles=cycles,
        retrains=_retrains(engine, cfg, region, now),
        open_alarms=alarms,
    )


def _count(value: Mapping[str, Any] | None, key: str) -> int:
    if not value or key not in value:
        return 0
    return int(value[key]["rows"]) if isinstance(value[key], Mapping) else int(value[key])


def cycles(engine: Engine, region: str, lo: pd.Timestamp, hi: pd.Timestamp) -> list[m.CycleRecord]:
    """The cycles of issue times in [lo, hi), oldest first."""
    with engine.connect() as conn:
        if not _has(conn, "live_cycles"):
            return []
        rows = conn.execute(
            text(
                """
                SELECT issue_time, kind, retrain, market_last, started_at, finished_at, rows,
                       cqr, anomalies, git_sha
                FROM live_cycles
                WHERE region_id = :r AND issue_time >= :lo AND issue_time < :hi
                ORDER BY issue_time
                """
            ),
            {"r": region, "lo": lo.to_pydatetime(), "hi": hi.to_pydatetime()},
        ).all()
    return [
        m.CycleRecord(
            issue_time=_dt(r.issue_time),
            kind=r.kind,
            retrain=str(r.retrain),
            market_last=_dt(r.market_last),
            started_at=_dt(r.started_at),
            finished_at=_dt(r.finished_at),
            seconds=(r.finished_at - r.started_at).total_seconds(),
            demand_rows=_count(r.rows, "demand_point"),
            state_saved=bool(r.cqr.get("state_saved")),
            v2_intervals=int(r.anomalies.get("intervals", 0)),
            v2_events=len(r.anomalies.get("events", [])),
            git_sha=r.git_sha,
        )
        for r in rows
    ]
