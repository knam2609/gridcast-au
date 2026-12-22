"""The live worker (M7 plan §2.1; §1, "Decided in step 3" and "in step 4").

A plain loop on the host, under launchd, from a git worktree: one tick every
``live.worker.tick_minutes``, on the grid, ``tick_offset_seconds`` after each boundary. Until
go-live it runs the **feeds** only and publishes nothing (step 4's question round):

* **dispatch:** the current reports at every tick; the daily archive, for gaps older than the
  current reports hold, every ``archive_every_minutes``;
* **GFS:** both domains' metadata at every tick, then the runs the live rule allows; the
  backfill's runs up to the handover once they are a day old; each run stored under the live
  rule fetched again ``refetch_after_hours`` later, into the fetch log;
* **ERA5:** the new complete hours, every ``era5_every_minutes``.

In mode ``full`` the cycles and the retrains follow. The alarms come last in every tick
(step 5, :mod:`gridcast.live.monitor`).

Each step is isolated: a failure is recorded in the tick, and the other steps still run. Each
tick is recorded in ``live_ticks`` (insert-only), the worker's heartbeat. One worker runs at a
time: the loop holds a Postgres advisory lock for its lifetime.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Literal, Protocol

import pandas as pd
from sqlalchemy import Connection, Engine, text

from gridcast.config import AppConfig
from gridcast.ingestion.nemweb import NemwebClient
from gridcast.ingestion.open_meteo import OpenMeteoClient
from gridcast.live import dispatch, weather
from gridcast.live.layers import split_run_init
from gridcast.logs import get_logger

log = get_logger(__name__)

Mode = Literal["feeds", "full"]
LOCK_KEY = 0x67726964_6C697665  # "gridlive": one worker per database
Clock = Callable[[], pd.Timestamp]


def _now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


@dataclass(frozen=True, slots=True)
class StepOutcome:
    """One step of a tick: what it did, or the error that stopped it."""

    name: str
    ok: bool
    seconds: float
    detail: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "ok": self.ok,
            "seconds": round(self.seconds, 3),
            "detail": self.detail,
        }
        if self.error is not None:
            out["error"] = self.error
        return out


@dataclass(frozen=True, slots=True)
class Tick:
    mode: Mode
    started_at: pd.Timestamp
    finished_at: pd.Timestamp
    steps: tuple[StepOutcome, ...]

    @property
    def ok(self) -> bool:
        return all(s.ok for s in self.steps)


def run_step(name: str, fn: Callable[[], dict[str, Any]]) -> StepOutcome:
    """Run one step; an exception becomes a failed outcome (logged with its traceback)."""
    t0 = time.perf_counter()
    try:
        detail = fn()
    except Exception as exc:  # isolated: the other steps of the tick still run
        log.exception("live.step_failed", step=name)
        error = f"{type(exc).__name__}: {exc}"
        return StepOutcome(name, False, time.perf_counter() - t0, {}, error)
    return StepOutcome(name, True, time.perf_counter() - t0, detail)


def _stamp(ts: pd.Timestamp) -> str:
    return ts.tz_convert("UTC").isoformat()


def _batches(batches: Sequence[dispatch.StoredBatch]) -> dict[str, Any]:
    inserted: dict[str, int] = {}
    for b in batches:
        inserted[b.dataset] = inserted.get(b.dataset, 0) + b.inserted
    return {"loads": len(batches), "inserted": inserted}


def _load(load: weather.WeatherLoad | None) -> dict[str, Any]:
    if load is None:
        return {"runs": [], "inserted": 0}
    out: dict[str, Any] = {"runs": [_stamp(r) for r in load.runs], "inserted": load.inserted}
    if load.differing is not None:
        out["differing"] = load.differing
    return out


class Feeds:
    """The feed steps of a tick. Steps due less often than every tick remember, in memory,
    when they last succeeded: a restarted worker runs them at its first tick."""

    def __init__(
        self,
        engine: Engine,
        cfg: AppConfig,
        regions: Sequence[str],
        nemweb: NemwebClient,
        om: OpenMeteoClient,
        clock: Clock = _now,
    ) -> None:
        self.engine, self.cfg, self.regions = engine, cfg, list(regions)
        self.nemweb, self.om, self.clock = nemweb, om, clock
        self._last_ok: dict[str, pd.Timestamp] = {}

    def _due(self, name: str, now: pd.Timestamp, minutes: int) -> bool:
        last = self._last_ok.get(name)
        # a little slack, so an hourly step does not slip a tick at a time
        return last is None or now - last >= pd.Timedelta(minutes=minutes) - pd.Timedelta(
            seconds=self.cfg.live.worker.tick_minutes * 30
        )

    def _periodic(
        self, name: str, now: pd.Timestamp, minutes: int, fn: Callable[[], dict[str, Any]]
    ) -> StepOutcome | None:
        if not self._due(name, now, minutes):
            return None
        out = run_step(name, fn)
        if out.ok:
            self._last_ok[name] = now
        return out

    def run(self) -> list[StepOutcome]:
        e, c, wk = self.engine, self.cfg, self.cfg.live.worker
        steps = [
            run_step(
                "dispatch_current",
                lambda: _batches(dispatch.ingest_current(e, c, self.regions, self.nemweb)),
            )
        ]
        archive = self._periodic(
            "dispatch_archive",
            self.clock(),
            wk.archive_every_minutes,
            lambda: _batches(dispatch.ingest_archive_gaps(e, c, self.regions, self.nemweb)),
        )
        steps += [archive] if archive is not None else []

        def listings() -> dict[str, Any]:
            latest = weather.record_listings(e, c, self.om, now=self.clock())
            return {"latest": {d: _stamp(r) for d, r in latest.items()}}

        def backfill() -> dict[str, Any]:
            loads = weather.backfill_gfs(e, c, self.om, now=self.clock())
            runs = [_stamp(r) for x in loads for r in x.runs]
            return {"runs": runs, "inserted": sum(x.inserted for x in loads)}

        def live() -> dict[str, Any]:
            now = self.clock()  # the check: available_at of what it stores
            due = weather.due_live_runs(e, c, now)
            return _load(weather.store_live_runs(e, c, self.om, now, due))

        def refetch() -> dict[str, Any]:
            due = weather.due_refetches(e, c, self.clock())
            if not due:
                return _load(None)
            return _load(weather.refetch_gfs(e, c, self.om, due, "refetch", weather.SOURCE_LIVE))

        steps += [
            run_step("gfs_listings", listings),
            run_step("gfs_backfill", backfill),
            run_step("gfs_live", live),
            run_step("gfs_refetch", refetch),
        ]
        era5 = self._periodic(
            "era5",
            self.clock(),
            wk.era5_every_minutes,
            lambda: _load(
                weather.ingest_era5(
                    e, c, self.om, today=self.clock().date(), source=weather.SOURCE_LIVE
                )
            ),
        )
        steps += [era5] if era5 is not None else []
        return steps


def record_tick(engine: Engine, tick: Tick, sha: str | None) -> int:
    with engine.begin() as conn:
        tick_id = conn.execute(
            text(
                """
                INSERT INTO live_ticks (mode, git_sha, started_at, finished_at, ok, steps)
                VALUES (:mode, :sha, :started, :finished, :ok, CAST(:steps AS jsonb))
                RETURNING tick_id
                """
            ),
            {
                "mode": tick.mode,
                "sha": sha,
                "started": tick.started_at.to_pydatetime(),
                "finished": tick.finished_at.to_pydatetime(),
                "ok": tick.ok,
                "steps": json.dumps([s.as_dict() for s in tick.steps], allow_nan=False),
            },
        ).scalar_one()
    return int(tick_id)


def next_tick(cfg: AppConfig, now: pd.Timestamp) -> pd.Timestamp:
    """The first tick time strictly after ``now``: a grid boundary plus the offset."""
    wk = cfg.live.worker
    period = pd.Timedelta(minutes=wk.tick_minutes)
    offset = pd.Timedelta(seconds=wk.tick_offset_seconds)
    return (now - offset).floor(period) + period + offset


class WorkerLock:
    """A session advisory lock on a dedicated connection: one worker per database."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        self.conn: Connection | None = None

    def acquire(self) -> bool:
        conn = self.engine.connect()
        got = bool(conn.execute(text("SELECT pg_try_advisory_lock(:k)"), {"k": LOCK_KEY}).scalar())
        conn.commit()
        if not got:
            conn.close()
            return False
        self.conn = conn
        return True

    def release(self) -> None:
        if self.conn is None:
            return
        try:
            self.conn.execute(text("SELECT pg_advisory_unlock(:k)"), {"k": LOCK_KEY})
            self.conn.commit()
        finally:
            self.conn.close()
            self.conn = None


class CycleStep(Protocol):
    """A step after the feeds (mode full): a region's cycles, its retrains."""

    name: str

    def run(self) -> dict[str, Any]: ...


class MonitorStep(Protocol):
    """The last step of a tick (step 5): the alarms, given how the tick's other steps went."""

    name: str

    def run(self, mode: Mode, steps: Sequence[StepOutcome]) -> dict[str, Any]: ...


def run_tick(
    feeds: Feeds,
    mode: Mode,
    clock: Clock = _now,
    cycles: Sequence[CycleStep] = (),
    monitors: Sequence[MonitorStep] = (),
) -> Tick:
    """The feed steps, then (mode ``full``) the cycle steps in order (each region's cycles,
    then its retrains), after the feeds so a cycle reads the newest rows; then the monitors."""
    if mode == "full" and not cycles:
        raise ValueError("mode full needs a cycle step")
    started = clock()
    steps = feeds.run()
    if mode == "full":
        names = [c.name for c in cycles]
        if len(set(names)) != len(names):
            raise ValueError(f"cycle steps need distinct names, not {names}")
        steps += [run_step(c.name, c.run) for c in cycles]
    done = tuple(steps)
    steps += [run_step(m.name, partial(m.run, mode, done)) for m in monitors]
    return Tick(mode, started, clock(), tuple(steps))


def run_worker(
    engine: Engine,
    cfg: AppConfig,
    feeds: Feeds,
    mode: Mode,
    sha: str | None,
    *,
    max_ticks: int | None = None,
    clock: Clock = _now,
    sleep: Callable[[float], None] = time.sleep,
    stop: Callable[[], bool] = lambda: False,
    cycles: Sequence[CycleStep] = (),
    monitors: Sequence[MonitorStep] = (),
) -> int:
    """Tick until ``stop()`` (checked every second while waiting) or ``max_ticks``; returns
    the number of ticks run. A tick that cannot be recorded (the database is down) is
    logged, and the loop goes on."""
    ticks = 0
    while not stop():
        tick = run_tick(feeds, mode, clock, cycles, monitors)
        ticks += 1
        try:
            tick_id: int | None = record_tick(engine, tick, sha)
        except Exception:
            log.exception("live.tick_not_recorded")
            tick_id = None
        failed = [s.name for s in tick.steps if not s.ok]
        log.info(
            "live.tick",
            tick_id=tick_id,
            mode=mode,
            seconds=round((tick.finished_at - tick.started_at).total_seconds(), 1),
            failed=failed or None,
        )
        if max_ticks is not None and ticks >= max_ticks:
            break
        wake = next_tick(cfg, clock())
        while not stop():
            left = (wake - clock()).total_seconds()
            if left <= 0:
                break
            sleep(min(left, 1.0))
    return ticks


def recent_ticks(engine: Engine, limit: int = 12) -> list[dict[str, Any]]:
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT tick_id, mode, git_sha, started_at, finished_at, ok, steps "
                "FROM live_ticks ORDER BY tick_id DESC LIMIT :n"
            ),
            {"n": limit},
        ).mappings()
        return [dict(r) for r in rows]


def feed_ages(engine: Engine, cfg: AppConfig, now: pd.Timestamp) -> dict[str, Any]:
    """The newest stored row of each feed, the handover and the live rule's runs."""
    start = weather.feeds_start(engine)
    with engine.connect() as conn:
        market = conn.execute(text("SELECT max(interval_end) FROM market_intervals")).scalar()
        rules = conn.execute(
            text(
                "SELECT availability_rule, count(DISTINCT run_init) AS runs, max(run_init) AS "
                "newest FROM weather_forecasts WHERE run_init >= :split GROUP BY 1 ORDER BY 1"
            ),
            {"split": split_run_init(cfg).to_pydatetime()},
        ).all()
        era5 = conn.execute(text("SELECT max(valid_time) FROM weather_observations")).scalar()
        revised = conn.execute(
            text(
                "SELECT count(DISTINCT run_init) FROM weather_forecast_fetches "
                "WHERE purpose = 'refetch'"
            )
        ).scalar()

    def age(t: Any) -> str | None:
        if t is None:
            return None
        return f"{(now - pd.Timestamp(t)).total_seconds() / 3600:.1f} h"

    handover = weather.handover_run(cfg, start)
    return {
        "dispatch_newest_interval": None if market is None else _stamp(pd.Timestamp(market)),
        "dispatch_age": age(market),
        "gfs_by_rule": {
            r.availability_rule: {"runs": r.runs, "newest": _stamp(pd.Timestamp(r.newest))}
            for r in rules
        },
        "gfs_runs_refetched": revised,
        "era5_newest_hour": None if era5 is None else _stamp(pd.Timestamp(era5)),
        "era5_age": age(era5),
        "feeds_start": None if start is None else _stamp(start),
        "handover_run": None if handover is None else _stamp(handover),
    }
