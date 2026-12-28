"""The worker's ``monitor`` step (M7 step 5b; m7_plan.md §2.5).

Last in every tick, for each region: the checks of the feeds (both modes), then in mode
``full`` those of the pipeline and the daily metrics. Each check reads the database at the
tick's time ``now``; :func:`gridcast.live.alarms.settle` opens and closes the alarms.

A check that raises does not stop the others: they are settled, and the step then fails with
the names of those that raised (the watcher counts a tick without a working monitor step as
silence). The daily alarms follow the newest complete NEM day; the days before it are stored
for the page and open nothing.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import Engine, text

from gridcast.config import WEATHER_VARIABLES, AppConfig
from gridcast.forecasting.origins import nem_midnight_utc
from gridcast.live import metrics as mx
from gridcast.live.alarms import Check, settle
from gridcast.live.continuation import live_batches
from gridcast.live.cycle import ISSUE_MINUTES, find_post_runs, last_published
from gridcast.live.forecast import stored_retrains
from gridcast.live.retrains import due_retrain
from gridcast.live.weather import LIVE_RULES, _values_differ
from gridcast.live.worker import Mode, StepOutcome
from gridcast.logs import get_logger

log = get_logger(__name__)

ISSUE_STEP = pd.Timedelta(minutes=ISSUE_MINUTES)
REVISED_FOR = pd.Timedelta(hours=24)  # weather_revised stays open this long after the refetch
Clock = Callable[[], pd.Timestamp]
FreeSpace = Callable[[Path], int]


def _now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


def _free(path: Path) -> int:
    return shutil.disk_usage(path).free


def _utc(value: Any) -> pd.Timestamp | None:
    return None if value is None else pd.Timestamp(value).tz_convert("UTC")


# --------------------------------------------------------------------------- the feeds


def dispatch_stale(engine: Engine, cfg: AppConfig, region: str, now: pd.Timestamp) -> Check:
    with engine.connect() as conn:
        newest = _utc(
            conn.execute(
                text("SELECT max(interval_end) FROM market_intervals WHERE region_id = :r"),
                {"r": region},
            ).scalar()
        )
    limit = pd.Timedelta(minutes=cfg.live.monitor.dispatch_stale_minutes)
    firing = newest is None or now - newest > limit
    return Check("dispatch_stale", firing, {"newest_interval": newest})


def weather_stale(engine: Engine, cfg: AppConfig, now: pd.Timestamp) -> Check:
    with engine.connect() as conn:
        row = conn.execute(
            text(
                "SELECT run_init, available_at FROM weather_forecasts "
                "WHERE model = :m AND available_at <= :now "
                "AND run_init >= :since ORDER BY available_at DESC, run_init DESC LIMIT 1"
            ),
            {
                "m": cfg.weather.forecasts.model,
                "now": now.to_pydatetime(),
                "since": (now - pd.Timedelta(days=14)).to_pydatetime(),
            },
        ).first()
    if row is None:
        return Check("weather_stale", True, {"newest_run": None, "usable_since": None})
    usable = _utc(row.available_at)
    assert usable is not None
    firing = now - usable > pd.Timedelta(hours=cfg.live.monitor.weather_stale_hours)
    return Check(
        "weather_stale", firing, {"newest_run": _utc(row.run_init), "usable_since": usable}
    )


def weather_revised(engine: Engine, now: pd.Timestamp) -> Check:
    """Runs stored under a live rule whose refetch in the last 24 h differs from them."""
    has_value = " OR ".join(f"f.{v} IS NOT NULL" for v in WEATHER_VARIABLES)
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                f"""
                SELECT f.run_init, count(*) AS keys
                FROM weather_forecast_fetches f
                LEFT JOIN weather_forecasts t USING (model, site_id, offset_days, valid_time)
                WHERE f.purpose = 'refetch' AND f.fetched_at > :since AND f.fetched_at <= :now
                  AND EXISTS (SELECT 1 FROM weather_forecasts s WHERE s.model = f.model
                              AND s.run_init = f.run_init
                              AND s.availability_rule = ANY(:rules))
                  AND ((t.valid_time IS NULL AND ({has_value}))
                       OR (t.valid_time IS NOT NULL AND ({_values_differ("f", "t")})))
                GROUP BY f.run_init ORDER BY f.run_init
                """
            ),
            {
                "since": (now - REVISED_FOR).to_pydatetime(),
                "now": now.to_pydatetime(),
                "rules": list(LIVE_RULES),
            },
        ).all()
    detail = {"runs": {str(_utc(r.run_init)): int(r.keys) for r in rows}}
    return Check("weather_revised", bool(rows), detail)


def disk_low(cfg: AppConfig, free: FreeSpace = _free) -> list[Check]:
    limits = cfg.live.monitor.disk_free_gb
    out = []
    for subject, path_of, least in (
        ("system", Path.home, limits.system),
        ("data", cfg.data_root, limits.data),
    ):
        try:
            gb = free(path_of()) / 1e9
        except OSError as exc:  # the drive is not mounted: worse than full
            out.append(Check("disk_low", True, {"error": str(exc)}, subject))
            continue
        detail = {"free_gb": round(gb, 1), "least_gb": least}
        out.append(Check("disk_low", gb < least, detail, subject))
    return out


# --------------------------------------------------------------------------- the pipeline


def issue_late(engine: Engine, cfg: AppConfig, region: str, now: pd.Timestamp) -> Check:
    """The oldest unpublished issue time is past its limit, or the newest live one was
    published past it."""
    limit = pd.Timedelta(minutes=cfg.live.monitor.issue_late_minutes)
    last = last_published(engine, region)
    if last is None:
        return Check("issue_late", None)
    oldest = last + ISSUE_STEP
    if now > oldest + limit:
        waiting = int((now - limit - oldest) // ISSUE_STEP) + 1
        return Check("issue_late", True, {"unpublished_since": oldest, "issue_times": waiting})
    with engine.connect() as conn:
        row = conn.execute(
            text(
                "SELECT issue_time, kind, finished_at FROM live_cycles "
                "WHERE region_id = :r AND issue_time = :t"
            ),
            {"r": region, "t": last.to_pydatetime()},
        ).one()
    done = _utc(row.finished_at)
    assert done is not None
    late = row.kind == "live" and done > last + limit
    return Check("issue_late", late, {"last_published": last, "finished_at": done})


def cycle_failed(steps: Sequence[StepOutcome]) -> Check:
    ran = [s for s in steps if s.name.startswith("cycle")]
    failed = {s.name: s.error for s in ran if not s.ok}
    return Check("cycle_failed", bool(failed) if ran else None, {"errors": failed})


def era5_covered_at(engine: Engine, cfg: AppConfig, cutoff: pd.Timestamp) -> pd.Timestamp | None:
    """When the stored ERA5 first reached ``cutoff`` at every weather site (None: not yet)."""
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT site_id, min(loaded_at) AS at FROM weather_observations "
                "WHERE model = :m AND valid_time >= :t GROUP BY site_id"
            ),
            {"m": cfg.weather.observations.model, "t": cutoff.ceil("h").to_pydatetime()},
        ).all()
    at = {r.site_id: _utc(r.at) for r in rows}
    times = [at.get(s) for s in cfg.weather.sites]
    have = [t for t in times if t is not None]
    return max(have) if have and len(have) == len(times) else None


def retrain_checks(
    engine: Engine,
    cfg: AppConfig,
    region: str,
    now: pd.Timestamp,
    steps: Sequence[StepOutcome] = (),
) -> list[Check]:
    due = due_retrain(engine, cfg, region, now)
    rule = cfg.live.monitor.retrain_overdue
    if due is None:
        overdue = Check("retrain_overdue", False, {"due": None})
    else:
        date = nem_midnight_utc(due)
        covered = era5_covered_at(engine, cfg, date)
        limits = [date + pd.Timedelta(days=rule.days_after_date)]
        if covered is not None:
            limits.append(max(covered, date) + pd.Timedelta(hours=rule.hours_after_era5))
        overdue = Check(
            "retrain_overdue",
            now > min(limits),
            {"due": due, "era5_covered_at": covered, "limit": min(limits)},
        )
    # Failed: a retrain newer than the serving one was stored with a failed check, or the due
    # one's child ended without storing it.
    serving = stored_retrains(engine, region)
    newest = str(serving[-1][0]["config"]["retrain"]) if serving else ""
    failed = sorted(
        {
            str(r["config"]["retrain"])
            for r in live_batches(engine, region)
            if r["status"] == "failed" and str(r["config"].get("retrain") or "") > newest
        }
    )
    errors = [str(s.error) for s in steps if s.name.startswith("retrain") and not s.ok]
    if due is not None and not errors:
        with engine.connect() as conn:
            error = conn.execute(
                text(
                    "SELECT e ->> 'error' FROM live_ticks t, jsonb_array_elements(t.steps) e "
                    "WHERE t.started_at >= :since AND t.started_at <= :now AND NOT t.ok "
                    "AND e ->> 'name' LIKE 'retrain%' AND NOT (e ->> 'ok')::boolean "
                    "ORDER BY t.started_at DESC LIMIT 1"
                ),
                {
                    "since": nem_midnight_utc(due).to_pydatetime(),
                    "now": now.to_pydatetime(),
                },
            ).scalar()
        errors = [str(error)] if error is not None else []
    detail: dict[str, Any] = {"stored_failed": failed, "errors": errors}
    return [overdue, Check("retrain_failed", bool(failed or errors), detail)]


# --------------------------------------------------------------------------- the daily metrics


def complete_day(engine: Engine, region: str) -> pd.Timestamp | None:
    """The newest NEM day whose intervals and issue times are all behind us: the market is
    stored, and the issue times published, through its end."""
    with engine.connect() as conn:
        newest = _utc(
            conn.execute(
                text("SELECT max(interval_end) FROM market_intervals WHERE region_id = :r"),
                {"r": region},
            ).scalar()
        )
    last = last_published(engine, region)
    if newest is None or last is None:
        return None
    return mx.nem_day(pd.DatetimeIndex([min(newest, last) + mx.INTERVAL]))[0] - mx.DAY


def _alert_days(
    engine: Engine, region: str, run: int, first: pd.Timestamp, last: pd.Timestamp, p: float
) -> dict[str, pd.DataFrame]:
    """Per calibrated detector, the scored intervals of P's days and those with p <= ``p``."""
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                """
                SELECT detector,
                       ((interval_end - INTERVAL '5 minutes') AT TIME ZONE :tz)::date AS day,
                       count(*) FILTER (WHERE p <= :p) AS num, count(*) AS n
                FROM post_anomaly_intervals
                WHERE run_id = :run AND region_id = :r AND p <> 'NaN'::float8
                  AND interval_end > :lo AND interval_end <= :hi
                GROUP BY 1, 2
                """
            ),
            {
                "tz": mx.NEM_SQL,
                "p": p,
                "run": run,
                "r": region,
                "lo": mx.day_start(first).to_pydatetime(),
                "hi": mx.day_start(last + mx.DAY).to_pydatetime(),
            },
        ).all()
    by: dict[str, list[Any]] = {}
    for r in rows:
        by.setdefault(r.detector, []).append(r)
    return {k: mx._frame(v) for k, v in by.items()}


def _same(frame: pd.DataFrame, _first: pd.Timestamp) -> pd.DataFrame:
    return frame


def _serving(engine: Engine, region: str, day: pd.Timestamp) -> pd.Timestamp | None:
    """The date of the retrain that served ``day``'s last issue time."""
    with engine.connect() as conn:
        value = conn.execute(
            text("SELECT retrain FROM live_cycles WHERE region_id = :r AND issue_time = :t"),
            {"r": region, "t": (mx.day_start(day + mx.DAY) - ISSUE_STEP).to_pydatetime()},
        ).scalar()
    return None if value is None else pd.Timestamp(value)


def store_days(
    engine: Engine, cfg: AppConfig, region: str, sha: str, now: pd.Timestamp
) -> dict[str, int]:
    """Compute and store every daily metric not stored yet, through the newest complete day.
    Every day of a window must be in P, so the first values come ``window_days`` after it."""
    last = complete_day(engine, region)
    runs = find_post_runs(engine, region)
    if last is None or not runs:
        return {}
    mon, start = cfg.live.monitor, pd.Timestamp(cfg.live.start)
    alert, drift = mon.alert_rate, mon.drift
    with engine.connect() as conn:
        stored = {
            (r.metric, r.subject): pd.Timestamp(r.day)
            for r in conn.execute(
                text(
                    "SELECT metric, subject, max(day) AS day FROM monitor_days "
                    "WHERE region_id = :r GROUP BY 1, 2"
                ),
                {"r": region},
            )
        }

    def todo(metric: str, subject: str, window: int) -> pd.DatetimeIndex:
        first = start + (window - 1) * mx.DAY
        done = stored.get((metric, subject))
        return pd.date_range(first if done is None else done + mx.DAY, last, freq="D")

    rows: list[dict[str, Any]] = []

    def add(
        metric: str,
        subject: str,
        day: pd.Timestamp,
        value: float,
        n: int | None,
        lower: float | None,
        upper: float,
    ) -> None:
        breached = value > upper or (lower is not None and value < lower)
        rows.append(
            {"r": region, "day": day.date(), "m": metric, "s": subject, "v": value, "n": n,
             "lo": lower, "hi": upper, "b": breached, "sha": sha, "at": now.to_pydatetime()}
        )  # fmt: skip

    def ratios(
        metric: str,
        subject: str,
        window: int,
        sums: Callable[[pd.Timestamp], pd.DataFrame],
        lower: float | None,
        upper: float,
    ) -> None:
        days = todo(metric, subject, window)
        if not len(days):
            return
        per_day = sums(days[0] - (window - 1) * mx.DAY)
        for day, value in mx.rolling_ratio(per_day, window).items():
            assert isinstance(day, pd.Timestamp)
            if day in days:
                n = int(per_day["n"].loc[day - (window - 1) * mx.DAY : day].sum())
                add(metric, subject, day, float(value), n, lower, upper)

    def pairs(query: str, product: str) -> Callable[[pd.Timestamp], pd.DataFrame]:
        return lambda first: mx.pair_days(engine, cfg, region, query, [runs[product]], first, last)

    acc, cov = mon.accuracy, mon.coverage
    ratios("accuracy", "", acc.window_days, pairs(mx.ACCURACY_SQL, "demand_point"), None, acc.upper)
    ratios(
        "coverage", "", cov.window_days, pairs(mx.COVERAGE_SQL, "demand_interval"), cov.lower,
        cov.upper,
    )  # fmt: skip
    missing = [len(todo("alert_rate", d, alert.window_days)) for d in alert.upper]
    if any(missing):
        first = last - (max(missing) + alert.window_days - 2) * mx.DAY
        by = _alert_days(engine, region, runs["anomalies"], first, last, alert.p)
        for d, upper in alert.upper.items():
            frame = by.get(d)
            if frame is not None:
                ratios("alert_rate", d, alert.window_days, partial(_same, frame), None, upper)
    want = {k: todo("drift", k, drift.window_days) for k in drift.upper}
    if any(len(days) for days in want.values()):
        values = mx.drift_inputs(engine, cfg, region)
        for k, days in want.items():
            for day in days:
                retrain = _serving(engine, region, day)
                v = None if retrain is None else mx.drift_value(values[k], day, retrain, cfg)
                if v is None:
                    break  # stored in order: later days wait for this one
                add("drift", k, day, max(v, 0.0), None, None, drift.upper[k])
    if rows:
        with engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO monitor_days (region_id, day, metric, subject, value, n, "
                    "lower_limit, upper_limit, breached, git_sha, computed_at) VALUES "
                    "(:r, :day, :m, :s, :v, :n, :lo, :hi, :b, :sha, :at)"
                ),
                rows,
            )
    out: dict[str, int] = {}
    for row in rows:
        out[row["m"]] = out.get(row["m"], 0) + 1
    return out


def daily_checks(engine: Engine, cfg: AppConfig, region: str) -> list[Check]:
    """Each daily metric's newest stored value against its limits."""
    mon = cfg.live.monitor
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT DISTINCT ON (metric, subject) metric, subject, day, value, lower_limit, "
                "upper_limit, breached FROM monitor_days WHERE region_id = :r "
                "ORDER BY metric, subject, day DESC"
            ),
            {"r": region},
        ).all()
    newest = {(r.metric, r.subject): r for r in rows}
    wanted = [
        ("accuracy", ""),
        ("coverage", ""),
        *(("alert_rate", d) for d in mon.alert_rate.upper),
        *(("drift", k) for k in mon.drift.upper),
    ]
    out = []
    for metric, subject in wanted:
        r = newest.get((metric, subject))
        if r is None:
            out.append(Check(metric, None, subject=subject))
            continue
        detail = {"day": r.day, "value": r.value, "lower": r.lower_limit, "upper": r.upper_limit}
        out.append(Check(metric, bool(r.breached), detail, subject))
    return out


# --------------------------------------------------------------------------- the step


class Monitor:
    """The monitor step of one region."""

    def __init__(
        self,
        engine: Engine,
        cfg: AppConfig,
        region: str,
        sha: str,
        clock: Clock = _now,
        name: str = "monitor",
        free: FreeSpace = _free,
    ) -> None:
        self.engine, self.cfg, self.region, self.sha = engine, cfg, region, sha
        self.clock, self.name, self.free = clock, name, free

    def run(self, mode: Mode, steps: Sequence[StepOutcome]) -> dict[str, Any]:
        e, c, r, now = self.engine, self.cfg, self.region, self.clock()
        groups: dict[str, Callable[[], Check | list[Check]]] = {
            "dispatch_stale": lambda: dispatch_stale(e, c, r, now),
            "weather_stale": lambda: weather_stale(e, c, now),
            "weather_revised": lambda: weather_revised(e, now),
            "disk_low": lambda: disk_low(c, self.free),
        }
        days: dict[str, int] = {}
        if mode == "full":

            def daily() -> list[Check]:
                days.update(store_days(e, c, r, self.sha, now))
                return daily_checks(e, c, r)

            groups |= {
                "issue_late": lambda: issue_late(e, c, r, now),
                "cycle_failed": lambda: cycle_failed(steps),
                "retrains": lambda: retrain_checks(e, c, r, now, steps),
                "daily": daily,
            }
        checks: list[Check] = []
        errors: dict[str, str] = {}
        for name, fn in groups.items():
            try:
                got = fn()
            except Exception as exc:  # isolated: the other checks still count
                log.exception("live.check_failed", check=name)
                errors[name] = f"{type(exc).__name__}: {exc}"
                continue
            checks += got if isinstance(got, list) else [got]
        result = settle(e, r, checks, now)
        if result["opened"] or result["closed"]:
            log.warning("live.alarms", **result)
        if errors:
            raise RuntimeError(f"checks failed: {errors}; settled the others: {result}")
        return {**result, "days_stored": days}
