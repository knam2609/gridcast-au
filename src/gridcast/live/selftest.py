"""The alarms' self-test, criterion O5 (M7 step 5e; m7_plan.md §3): ``gridcast
monitor-selftest``.

"Each alarm of §2.5 fires on its injected fault within its stated delay; the feed and pipeline
alarms stay silent on a clean replay; a test alarm reaches the watcher's notification command."

Everything runs on databases this module creates and drops (``<prefix>``, then one copy of it
per scenario), filled by the synthetic world on a simulated clock: no real data is read, and
none of the project's databases is touched. The monitor step, the alarm store and the watcher
are the real ones.

* **The clean replay** is 72 hours of ticks, so that each of the 12 GFS delays timed in step 1
  occurs, with a watcher pass every minute, in three parts of 24 hours that run at once (the
  world at a part's start is what the part before would have left). It passes if no alarm of
  any kind opens and nothing is sent.
* **Each fault** has a time ``due`` from which its rule holds, worked out here without the
  monitor's code (the daily metrics are recomputed pair by pair in pandas). It passes if its
  alarm was closed at the last check up to ``due`` and opens at the first one after it: within
  5 minutes for the worker's checks, within 1 for the watcher's. Where the fault can end, the
  alarm must close too.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import URL, Engine, create_engine, text

from gridcast.config import AppConfig
from gridcast.live.alarms import KINDS, Check, settle
from gridcast.live.metrics import DAY, day_start
from gridcast.live.notify import DOWN_TITLE, Send, notify_pass, osascript
from gridcast.live.synthetic import FIVE, HALF_HOUR, World
from gridcast.timeutils import NEM_TZ

BASE = pd.Timestamp("2026-11-20 03:00", tz="UTC")  # 13:00 NEM, 50 days into P
HISTORY = "2025-10-01"
RETRAIN = "2027-02-01"  # the next scheduled retrain
MINUTE = pd.Timedelta(minutes=1)
OFFSET = pd.Timedelta(seconds=20)
CLEAN_PARTS = 3  # of 24 hours each
WORKERS = 6


@dataclass(frozen=True)
class Outcome:
    scenario: str
    alarm: str  # kind or kind:subject; '' for the clean replay
    passed: bool
    due: str | None = None  # from when the rule holds
    opened: str | None = None
    delay_seconds: float | None = None
    limit_seconds: float | None = None
    closed: str | None = None
    note: str = ""


class Recorder:
    """Stands in for the notification command and keeps what it was given."""

    def __init__(self) -> None:
        self.titles: list[str] = []

    def __call__(self, title: str, _message: str) -> None:
        self.titles.append(title)


def _judge(
    scenario: str,
    alarm: str,
    due: pd.Timestamp,
    opened: pd.Timestamp | None,
    limit: pd.Timedelta,
    closed: pd.Timestamp | None,
    must_close: bool = True,
    note: str = "",
) -> Outcome:
    delay = None if opened is None else (opened - due).total_seconds()
    on_time = delay is not None and 0 <= delay <= limit.total_seconds()
    return Outcome(
        scenario,
        alarm,
        on_time and (closed is not None or not must_close),
        str(due),
        None if opened is None else str(opened),
        delay,
        limit.total_seconds(),
        None if closed is None else str(closed),
        note,
    )


def _fault(
    w: World,
    scenario: str,
    alarm: str,
    due: pd.Timestamp,
    within: pd.Timedelta,
    heal: Callable[[], None] | None,
    heals_within: pd.Timedelta = pd.Timedelta(hours=1),  # noqa: B008
    note: str = "",
) -> Outcome:
    """Tick until ``alarm`` opens (a fault is already on), then heal it and tick until it
    closes."""
    opened = w.until(lambda a: alarm in a, within)
    closed = None
    if opened is not None and heal is not None:
        heal()
        closed = w.until(lambda a: alarm not in a, heals_within)
    return _judge(scenario, alarm, due, opened, FIVE, closed, heal is not None, note)


# --------------------------------------------------------------------------- the scenarios


def clean(w: World, part: int) -> list[Outcome]:
    w.advance(w.now + part * DAY)
    sent, end, ticks, passes = Recorder(), w.now + DAY, 0, 0
    with TemporaryDirectory() as tmp:
        silent = w.cfg.live.monitor.worker_silent_minutes
        while w.now < end:
            w.tick()
            ticks += 1
            for k in range(1, 5):
                at = w.now + k * MINUTE
                notify_pass(w.engine, w.region, silent, Path(tmp) / "s.json", at, sent)
                passes += 1
    with w.engine.connect() as conn:
        opened = [
            f"{r.kind}:{r.subject} at {r.opened_at}"
            for r in conn.execute(text("SELECT kind, subject, opened_at FROM monitor_alarms"))
        ]
    note = f"{ticks} ticks, {passes} watcher passes; alarms opened: {opened or 'none'}"
    name = f"clean replay, hours {24 * part} to {24 * part + 24}"
    return [Outcome(name, "", not opened and not sent.titles, note=note)]


def dispatch_stops(w: World) -> list[Outcome]:
    w.tick()
    newest = w.now.floor(FIVE)
    w.dispatch = False
    due = newest + w.cfg.live.monitor.dispatch_stale_minutes * MINUTE

    def heal() -> None:
        w.dispatch = True

    return [_fault(w, "dispatch reports stop", "dispatch_stale", due, HALF_HOUR * 2, heal)]


def gfs_stops(w: World) -> list[Outcome]:
    w.tick()
    usable = [r + pd.Timedelta(hours=d) for r, d in w._gfs_runs(w.now - DAY, w.now)]
    w.gfs = False
    due = max(usable) + pd.Timedelta(hours=w.cfg.live.monitor.weather_stale_hours)

    def heal() -> None:
        w.gfs = True

    within = pd.Timedelta(hours=14)
    return [_fault(w, "GFS runs stop", "weather_stale", due, within, heal, HALF_HOUR * 20)]


def gfs_revised(w: World) -> list[Outcome]:
    w.tick()
    after = pd.Timedelta(hours=w.cfg.live.gfs_meta.refetch_after_hours)
    coming = [r + pd.Timedelta(hours=d) + after for r, d in w._gfs_runs(w.now - after, w.now)]
    w.revise = 0.5

    def heal() -> None:
        w.revise = 0.0

    out = _fault(
        w, "a refetched GFS run differs", "weather_revised", min(coming), pd.Timedelta(hours=9),
        heal, pd.Timedelta(hours=30), "closes 24 h after the last differing refetch",
    )  # fmt: skip
    return [out]


def cycles_stop(w: World) -> list[Outcome]:
    w.tick()
    issue = w.now.floor(HALF_HOUR) + HALF_HOUR
    w.cycles = False
    due = issue + w.cfg.live.monitor.issue_late_minutes * MINUTE

    def heal() -> None:
        w.cycles = True

    return [_fault(w, "issue times stop being published", "issue_late", due, HALF_HOUR * 3, heal)]


def cycle_raises(w: World) -> list[Outcome]:
    w.tick()
    w.cycle_error = "RuntimeError: injected"

    def heal() -> None:
        w.cycle_error = None

    return [_fault(w, "the cycle step raises", "cycle_failed", w.now, HALF_HOUR, heal)]


def disks_fill(w: World) -> list[Outcome]:
    w.tick()
    home, ample = Path.home(), w.free_bytes
    out = []
    for subject, full in (("system", True), ("data", False)):
        w.free_bytes = lambda p, full=full: 10**9 if (p == home) == full else ample(p)  # type: ignore[misc]

        def heal() -> None:
            w.free_bytes = ample

        name = f"the {subject} disk has 1 GB left"
        out.append(_fault(w, name, f"disk_low:{subject}", w.now, HALF_HOUR, heal))
    return out


def retrain_late(w: World) -> list[Outcome]:
    date = day_start(pd.Timestamp(RETRAIN))
    rule = w.cfg.live.monitor.retrain_overdue
    due = date + pd.Timedelta(days=5) + pd.Timedelta(hours=rule.hours_after_era5)
    w.advance(due - HALF_HOUR)
    return [
        _fault(
            w, "a retrain is not stored once ERA5 covers it", "retrain_overdue", due,
            HALF_HOUR * 3, lambda: w.store_retrain(RETRAIN), note="ERA5 five days late",
        )
    ]  # fmt: skip


def retrain_without_era5(w: World) -> list[Outcome]:
    w.era5 = False
    date = day_start(pd.Timestamp(RETRAIN))
    due = date + pd.Timedelta(days=w.cfg.live.monitor.retrain_overdue.days_after_date)
    w.advance(due - HALF_HOUR)
    return [
        _fault(
            w, "a retrain waits for an ERA5 that never comes", "retrain_overdue", due,
            HALF_HOUR * 3, lambda: w.store_retrain(RETRAIN),
        )
    ]  # fmt: skip


def retrain_dies(w: World) -> list[Outcome]:
    w.advance(day_start(pd.Timestamp(RETRAIN)) + pd.Timedelta(hours=1))
    w.tick()
    w.retrain_error = "RuntimeError: the retrain exited with 1 without storing it"

    def heal() -> None:
        w.retrain_error = None
        w.store_retrain(RETRAIN)

    return [_fault(w, "the retrain's process dies", "retrain_failed", w.now, HALF_HOUR, heal)]


def retrain_check_fails(w: World) -> list[Outcome]:
    w.advance(day_start(pd.Timestamp(RETRAIN)) + pd.Timedelta(hours=1))
    w.tick()
    w.store_retrain(RETRAIN, "failed")
    note = "stays open: a stored retrain that failed its check is not served or replaced"
    name = "a retrain is stored with a failed check"
    return [_fault(w, name, "retrain_failed", w.now, HALF_HOUR, None, note=note)]


def worker_stops(w: World) -> list[Outcome]:
    w.tick()
    sent, silent = Recorder(), w.cfg.live.monitor.worker_silent_minutes
    due, opened, closed = w.now + silent * MINUTE, None, None
    with TemporaryDirectory() as tmp:
        state = Path(tmp) / "s.json"
        at = w.now
        while opened is None and at < due + 5 * MINUTE:
            at += MINUTE
            notify_pass(w.engine, w.region, silent, state, at, sent)
            opened = at if "worker_silent" in w.open() else None
        w.tick(at + MINUTE)
        notify_pass(w.engine, w.region, silent, state, w.now + MINUTE, sent)
        closed = w.now + MINUTE if "worker_silent" not in w.open() else None
        notified = len(sent.titles) == 2
        # The database itself is gone: the next pass says so.
        gone = create_engine(w.engine.url.set(port=1), connect_args={"connect_timeout": 2})
        lost = Recorder()
        t0 = w.now + 2 * MINUTE
        notify_pass(gone, w.region, silent, state, t0, lost)
        gone.dispose()
    first = _judge(
        "the worker stops", "worker_silent", due, opened, MINUTE, closed,
        note=f"sent: {sent.titles}",
    )  # fmt: skip
    if not notified:
        first = Outcome(**{**asdict(first), "passed": False})
    second = Outcome(
        "the database is unreachable", "worker_silent", lost.titles == [DOWN_TITLE],
        str(t0 - MINUTE), str(t0) if lost.titles else None, 60.0, 60.0, None,
        f"the next pass sends: {lost.titles}",
    )  # fmt: skip
    return [first, second]


def test_alarm(w: World, send: Send) -> list[Outcome]:
    """One real pass with the real notification command."""
    w.tick()
    settle(w.engine, w.region, [Check("disk_low", True, {"free_gb": 0}, "self-test")], w.now)
    with TemporaryDirectory() as tmp:
        silent = w.cfg.live.monitor.worker_silent_minutes
        got = notify_pass(w.engine, w.region, silent, Path(tmp) / "s.json", w.now + MINUTE, send)
    note = "osascript exited 0" if got.sent == 1 else f"sent {got.sent}, failed {got.failed}"
    return [
        Outcome("a test alarm", "disk_low:self-test", got.sent == 1 and not got.failed, note=note)
    ]


# --------------------------------------------------------------------------- the daily alarms


def _pairs(w: World) -> pd.DataFrame:
    """Every published pair with its actual, one row each, read plainly."""
    sql = """
        SELECT f.target_end, f.point, i.lo80, i.hi80
        FROM forecasts f JOIN forecast_intervals i USING (region_id, issue_time, target_end)
        WHERE f.run_id = :point AND i.run_id = :interval
    """
    with w.engine.connect() as conn:
        params = {"point": w.runs["demand_point"], "interval": w.runs["demand_interval"]}
        pairs = pd.read_sql(text(sql), conn, params=params)
        market = pd.read_sql(
            text("SELECT interval_end AS target_end, total_demand_mw AS y FROM market_intervals"),
            conn,
        )
    return pairs.merge(market, on="target_end", how="inner")


def _nem_dates(ends: pd.Series) -> pd.Series:
    return (pd.to_datetime(ends, utc=True) - FIVE).dt.tz_convert(NEM_TZ).dt.date


def _first_breach(w: World, metric: str, subject: str, start: pd.Timestamp) -> pd.Timestamp | None:
    """The first NEM day from ``start`` whose window breaks the limit, from the raw rows."""
    mon = w.cfg.live.monitor
    limits = getattr(mon, metric)
    if metric == "alert_rate":
        with w.engine.connect() as conn:
            rows = pd.read_sql(
                text(
                    "SELECT interval_end AS target_end, p FROM post_anomaly_intervals "
                    "WHERE detector = :d"
                ),
                conn,
                params={"d": subject},
            )
        hit, upper, lower = (rows["p"] <= limits.p).astype(float), limits.upper[subject], None
    else:
        rows = _pairs(w)
        if metric == "accuracy":
            hit, upper, lower = (rows["point"] - rows["y"]).abs(), limits.upper, None
        else:
            hit = ((rows["y"] >= rows["lo80"]) & (rows["y"] <= rows["hi80"])).astype(float)
            upper, lower = limits.upper, limits.lower
    dates = _nem_dates(rows["target_end"])
    day = start
    last = pd.Timestamp(dates.max())
    while day <= last:
        window = (dates > (day - limits.window_days * DAY).date()) & (dates <= day.date())
        value = float(hit[window].mean())
        if value > upper or (lower is not None and value < lower):
            return day
        day += DAY
    return None


def _daily(
    w: World, scenario: str, metric: str, subjects: Sequence[str], days: int
) -> list[Outcome]:
    """A fault that is already on: one tick before and one after each NEM midnight, for
    ``days`` days, so each alarm must open at the first tick after its day is complete."""
    start = pd.Timestamp(w.now.tz_convert(NEM_TZ).date())
    labels = {s: f"{metric}:{s}" if s else metric for s in subjects}
    opened: dict[str, pd.Timestamp] = {}
    for k in range(1, days + 1):
        midnight = day_start(start + k * DAY)
        for at in (midnight - FIVE + OFFSET, midnight + OFFSET):
            now_open = w.tick(at)
            for s, label in labels.items():
                if label in now_open:
                    opened.setdefault(s, at)
        if len(opened) == len(labels):
            break
    out = []
    for s, label in labels.items():
        if metric == "drift":
            due_day = _first_drift(w, s, start)
        else:
            due_day = _first_breach(w, metric, s, start)
        if due_day is None:
            out.append(Outcome(scenario, label, False, note="the fault never breaks the limit"))
            continue
        out.append(
            _judge(
                scenario, label, day_start(due_day + DAY), opened.get(s), FIVE, None, False,
                f"first day over the limit: {due_day.date()}",
            )
        )  # fmt: skip
    return out


def _first_drift(w: World, name: str, start: pd.Timestamp) -> pd.Timestamp | None:
    """As :func:`_first_breach`, for the PSI: plain counts over the reference's deciles."""
    d = w.cfg.live.monitor.drift
    if name == "demand":
        sql = "SELECT interval_end AS t, total_demand_mw AS v FROM market_intervals"
    else:  # every site has the same synthetic temperature
        sql = "SELECT DISTINCT valid_time AS t, temperature_2m AS v FROM weather_forecasts"
    with w.engine.connect() as conn:
        rows = pd.read_sql(text(sql), conn).sort_values("t")
    shift = FIVE if name == "demand" else pd.Timedelta(0)
    dates = (pd.to_datetime(rows["t"], utc=True) - shift).dt.tz_convert(NEM_TZ).dt.tz_localize(None)
    rows["day"] = dates.dt.normalize()
    retrain = pd.Timestamp("2026-11-01")
    last_complete = pd.Timestamp(w.now.tz_convert(NEM_TZ).date()) - DAY
    day = start
    while day <= last_complete:
        first = day - (d.window_days - 1) * DAY
        centre = (first + (d.window_days // 2) * DAY).day_of_year
        gap = (rows["day"].dt.day_of_year - centre).abs()
        season = np.minimum(gap, 365 - gap) <= d.season_days
        ref = rows.loc[(rows["day"] < retrain) & season, "v"]
        cur = rows.loc[(rows["day"] >= first) & (rows["day"] <= day), "v"]
        cuts = [-np.inf, *ref.quantile([k / d.bins for k in range(1, d.bins)]), np.inf]
        a = np.maximum(pd.cut(ref, cuts).value_counts(sort=False) / len(ref), 1e-4)
        b = np.maximum(pd.cut(cur, cuts).value_counts(sort=False) / len(cur), 1e-4)
        if float(((b - a) * np.log(b / a)).sum()) > d.upper[name]:
            return day
        day += DAY
    return None


def errors_grow(w: World) -> list[Outcome]:
    w.error_mw = 600.0
    return _daily(w, "C's error grows from 250 to 600 MW", "accuracy", [""], 8)


def coverage_falls(w: World) -> list[Outcome]:
    w.covered_tenths = 4
    return _daily(w, "the 80% interval holds 40%", "coverage", [""], 8)


def coverage_rises(w: World) -> list[Outcome]:
    w.covered_tenths = 10
    return _daily(w, "the 80% interval holds everything", "coverage", [""], 8)


def alerts_flood(w: World) -> list[Outcome]:
    w.small_p_every = 4
    detectors = list(w.cfg.live.monitor.alert_rate.upper)
    return _daily(w, "a quarter of the p-values are below 0.01", "alert_rate", detectors, 12)


def inputs_shift(w: World) -> list[Outcome]:
    w.demand_shift, w.temperature_shift = 1500.0, 15.0
    inputs = list(w.cfg.live.monitor.drift.upper)
    return _daily(w, "demand +1,500 MW and temperature +15 °C", "drift", inputs, 28)


Scenario = Callable[[World], list[Outcome]]
SCENARIOS: tuple[Scenario, ...] = (
    *(partial(clean, part=k) for k in range(CLEAN_PARTS)),
    dispatch_stops,
    gfs_stops,
    gfs_revised,
    cycles_stop,
    cycle_raises,
    disks_fill,
    retrain_late,
    retrain_without_era5,
    retrain_dies,
    retrain_check_fails,
    worker_stops,
    errors_grow,
    coverage_falls,
    coverage_rises,
    alerts_flood,
    inputs_shift,
)


# --------------------------------------------------------------------------- the databases


def _engine(url: URL) -> Engine:
    return create_engine(url, connect_args={"options": "-c timezone=UTC"})


@contextmanager
def _databases(server: URL, prefix: str, n: int) -> Iterator[tuple[URL, Callable[[], list[URL]]]]:
    """An empty base database and, once it is filled, ``n`` copies; all dropped at the end.
    Only databases named after ``prefix``, which must say what they are, are ever dropped."""
    if "selftest" not in prefix:
        raise ValueError("the self-test's databases must have 'selftest' in their name")
    names = [prefix, *(f"{prefix}_{k}" for k in range(n))]
    admin = create_engine(server.set(database="postgres"), isolation_level="AUTOCOMMIT")

    def drop() -> None:
        with admin.connect() as conn:
            for name in names:
                conn.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))

    def copies() -> list[URL]:
        with admin.connect() as conn:
            for name in names[1:]:
                conn.execute(text(f'CREATE DATABASE "{name}" TEMPLATE "{prefix}"'))
        return [server.set(database=name) for name in names[1:]]

    try:
        drop()
        with admin.connect() as conn:
            conn.execute(text(f'CREATE DATABASE "{prefix}"'))
        yield server.set(database=prefix), copies
    finally:
        drop()
        admin.dispose()


def run_selftest(
    cfg: AppConfig,
    server: URL,
    migrate: Callable[[URL], None],
    prefix: str = "gridcast_selftest",
    send: Send = osascript,
    scenarios: Sequence[Scenario] = SCENARIOS,
) -> dict[str, Any]:
    """Run every scenario; the result says whether O5 passes. (Tests run some ``scenarios``
    alone; O5 then cannot pass, because kinds are left without a fault.)"""
    t0 = time.perf_counter()
    jobs: list[Scenario] = [*scenarios, partial(test_alarm, send=send)]
    with _databases(server, prefix, len(jobs)) as (base, copies):
        migrate(base)
        engine = _engine(base)
        World(engine, cfg).build(HISTORY, BASE)
        engine.dispose()  # a template must have no connection

        def job(fn: Scenario, url: URL) -> list[Outcome]:
            own = _engine(url)
            try:
                return fn(World(own, cfg).attach(BASE))
            finally:
                own.dispose()

        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            futures = [pool.submit(job, fn, url) for fn, url in zip(jobs, copies(), strict=True)]
            outcomes = [o for f in futures for o in f.result()]
    fired = {o.alarm.split(":")[0] for o in outcomes if o.scenario != "a test alarm"}
    missing = sorted(set(KINDS) - fired)
    return {
        "criterion": "O5",
        "passed": all(o.passed for o in outcomes) and not missing,
        "kinds_without_a_fault": missing,
        "outcomes": [asdict(o) for o in outcomes],
        "seconds": round(time.perf_counter() - t0, 1),
    }
