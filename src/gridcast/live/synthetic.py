"""A synthetic live system on a simulated clock (M7 step 5: the alarms' tests and O5).

:class:`World` fills an empty, migrated database the way the worker does: dispatch rows every
five minutes, GFS runs when they become usable (after the delays step 1 timed), ERA5 five days
late, a published cycle every half hour (six leads stand for the 288) and v2's rows, all from
fixed formulas, no random draw. The faults are its attributes: a feed switched off, a larger
forecast error, too many small p-values. The monitor under test is the real one; only its
inputs and its clock are made up, so nothing here says anything about the real data.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from sqlalchemy import Connection, Engine, text

from gridcast.anomalies.recipe import recipe_for
from gridcast.config import AppConfig
from gridcast.database.load import ensure_regions, ensure_weather_sites, start_ingestion_run
from gridcast.live.alarms import open_alarms
from gridcast.live.continuation import LIVE_SET
from gridcast.live.cycle import create_post_runs
from gridcast.live.forecast import POINT, QR
from gridcast.live.layers import split_run_init
from gridcast.live.metrics import day_start
from gridcast.live.monitor import Monitor
from gridcast.live.weather import RULE_LIVE
from gridcast.live.worker import StepOutcome, Tick, record_tick

FIVE = pd.Timedelta(minutes=5)
HALF_HOUR = pd.Timedelta(minutes=30)
HOUR = pd.Timedelta(hours=1)
RUN_EVERY = pd.Timedelta(hours=6)
ERA5_LAG = pd.Timedelta(days=5)
LEADS = (1, 12, 72, 144, 216, 288)
SHA = "synthetic"
# Hours from initialisation to storage under the live rule (both domains' metadata, then 30
# minutes) of the 12 runs step 1 timed (docs/m7_spike.md §2.1), used in turn, and never less
# than the configured minimum.
GFS_DELAYS = (8.50, 8.50, 8.00, 7.50, 7.34, 6.68, 8.68, 8.01, 8.84, 6.51, 7.34, 6.84)

_HOURS = "(extract(epoch FROM {t}) / 3600.0)"
# Demand: a day's wave and a year's (its cosine peaks on 1 January), about 4,000 to 6,000 MW.
DEMAND = (
    f"(5000 + 700 * sin(2 * pi() * {_HOURS} / 24) + 300 * cos(2 * pi() * {_HOURS} / 8766))::float8"
)
TEMPERATURE = (
    f"(15 + 5 * sin(2 * pi() * {_HOURS} / 24) + 6 * cos(2 * pi() * {_HOURS} / 8766))::float8"
)


@dataclass
class World:
    engine: Engine
    cfg: AppConfig
    region: str = "VIC1"
    # Faults (the healthy values first).
    dispatch: bool = True
    gfs: bool = True
    era5: bool = True
    cycles: bool = True
    cycle_error: str | None = None
    retrain_error: str | None = None
    publish_after: pd.Timedelta = field(
        default=pd.Timedelta(seconds=10)
    )  # before the tick's monitor
    error_mw: float = 250.0  # C's absolute error on every pair
    covered_tenths: int = 8  # of ten pairs, how many the 80% interval holds
    small_p_every: int = 100  # one p-value in this many is below 0.01
    demand_shift: float = 0.0
    temperature_shift: float = 0.0
    revise: float = 0.0  # added to a run's temperature when it is refetched
    free_bytes: Callable[[Path], int] = lambda _path: 500 * 10**9
    now: pd.Timestamp = field(init=False)
    runs: dict[str, int] = field(init=False)
    monitor: Monitor = field(init=False)

    # ------------------------------------------------------------------ building

    def build(self, history_from: str, now: pd.Timestamp) -> World:
        """Everything a healthy system holds at ``now``, with market and weather history from
        the NEM day ``history_from`` (the drift reference)."""
        self.now = day_start(pd.Timestamp(history_from))
        with self.engine.begin() as conn:
            ensure_regions(conn, self.cfg)
            ensure_weather_sites(conn, self.cfg)
            self.ingestion = start_ingestion_run(
                conn, "synthetic", "weather_forecast_fetches", now.date().replace(day=1)
            )
            conn.execute(text("UPDATE ingestion_runs SET status = 'success'"))
        self.runs = create_post_runs(self.engine, self.cfg, self.region, SHA, {})
        for label in ("2026-08-01", "2026-11-01"):
            self.store_retrain(label)
        self._attach()
        self.advance(now)
        return self

    def attach(self, now: pd.Timestamp) -> World:
        """This world on a copy of an already built database."""
        from gridcast.live.cycle import find_post_runs

        self.now, self.runs = now, find_post_runs(self.engine, self.region)
        with self.engine.connect() as conn:
            self.ingestion = int(
                conn.execute(text("SELECT max(run_id) FROM ingestion_runs")).scalar_one()
            )
        self._attach()
        return self

    def _attach(self) -> None:
        self.monitor = Monitor(
            self.engine,
            self.cfg,
            self.region,
            SHA,
            clock=lambda: self.now,
            free=lambda p: self.free_bytes(p),
        )

    def store_retrain(self, label: str, status: str = "success") -> None:
        with self.engine.begin() as conn:
            for name, kind in ((POINT, "ml"), (QR, "ml")):
                conn.execute(
                    text(
                        "INSERT INTO model_runs (batch_id, model_name, model_kind, target, "
                        "region_id, config, git_sha, status) VALUES (:b, :n, :k, 'demand', :r, "
                        "CAST(:c AS jsonb), :s, :st)"
                    ),
                    {
                        "b": uuid.uuid4(),
                        "n": name,
                        "k": kind,
                        "r": self.region,
                        "c": json.dumps({"evaluation_set": LIVE_SET, "retrain": label}),
                        "s": SHA,
                        "st": status,
                    },
                )

    # ------------------------------------------------------------------ the feeds and cycles

    def advance(self, to: pd.Timestamp) -> None:
        """What a running system stores in (now, to], less what is switched off."""
        if to < self.now:
            raise ValueError("the clock only goes forward")
        with self.engine.begin() as conn:
            if self.dispatch:
                self._market(conn, self.now, to)
            if self.gfs:
                self._weather(conn, self.now, to)
                self._refetch(conn, self.now, to)
            if self.era5:
                self._era5(conn, self.now, to)
            if self.cycles:
                self._cycles(conn, self.now, to)
        self.now = to

    def _market(self, conn: Connection, lo: pd.Timestamp, hi: pd.Timestamp) -> None:
        conn.execute(
            text(
                f"""
                INSERT INTO market_intervals (region_id, interval_start, interval_end,
                                              total_demand_mw, rrp_aud_mwh)
                SELECT :r, t - INTERVAL '5 minutes', t, {DEMAND.format(t="t")} + :shift, 80
                FROM generate_series(CAST(:a AS timestamptz), :hi, INTERVAL '5 minutes') t
                """
            ),
            {
                "r": self.region,
                "a": (lo.floor(FIVE) + FIVE).to_pydatetime(),
                "hi": hi.to_pydatetime(),
                "shift": self.demand_shift,
            },
        )

    def _gfs_runs(self, lo: pd.Timestamp, hi: pd.Timestamp) -> list[tuple[pd.Timestamp, float]]:
        """The runs that become usable in (lo, hi], with their delays."""
        longest = max(*GFS_DELAYS, self.cfg.live.gfs_meta.min_delay_hours)
        first = (lo - pd.Timedelta(hours=longest)).floor(RUN_EVERY)
        out = []
        for run in pd.date_range(first, hi, freq=RUN_EVERY):
            k = int((run - pd.Timestamp(0, tz="UTC")) // RUN_EVERY)
            delay = 6.0
            if run >= split_run_init(self.cfg):
                delay = max(GFS_DELAYS[k % len(GFS_DELAYS)], self.cfg.live.gfs_meta.min_delay_hours)
            if lo < run + pd.Timedelta(hours=delay) <= hi:
                out.append((run, delay))
        return out

    def _weather(self, conn: Connection, lo: pd.Timestamp, hi: pd.Timestamp) -> None:
        rows = [
            {
                "m": self.cfg.weather.forecasts.model,
                "run": run.to_pydatetime(),
                "at": (run + pd.Timedelta(hours=delay)).to_pydatetime(),
                "rule": RULE_LIVE if run >= split_run_init(self.cfg) else "fixed_6h",
                "shift": self.temperature_shift,
            }
            for run, delay in self._gfs_runs(lo, hi)
        ]
        if rows:
            conn.execute(
                text(
                    f"""
                    INSERT INTO weather_forecasts (model, site_id, offset_days, valid_time,
                        run_init, available_at, temperature_2m, availability_rule)
                    SELECT :m, s.site_id, 1, t, :run, :at, {TEMPERATURE.format(t="t")} + :shift,
                           :rule
                    FROM weather_sites s, generate_series(
                        CAST(:run AS timestamptz) + INTERVAL '24 hours',
                        CAST(:run AS timestamptz) + INTERVAL '29 hours', INTERVAL '1 hour') t
                    """
                ),
                rows,
            )

    def _refetch(self, conn: Connection, lo: pd.Timestamp, hi: pd.Timestamp) -> None:
        """Runs stored under the live rule six hours before, fetched again."""
        after = pd.Timedelta(hours=self.cfg.live.gfs_meta.refetch_after_hours)
        conn.execute(
            text(
                """
                INSERT INTO weather_forecast_fetches (model, site_id, offset_days, valid_time,
                    run_init, purpose, temperature_2m, ingestion_run_id, fetched_at)
                SELECT model, site_id, offset_days, valid_time, run_init, 'refetch',
                       temperature_2m + :revise, :ing, available_at + CAST(:after AS interval)
                FROM weather_forecasts
                WHERE availability_rule = :rule AND available_at > :lo AND available_at <= :hi
                """
            ),
            {
                "revise": self.revise,
                "ing": self.ingestion,
                "after": after.to_pytimedelta(),
                "rule": RULE_LIVE,
                "lo": (lo - after).to_pydatetime(),
                "hi": (hi - after).to_pydatetime(),
            },
        )

    def _era5(self, conn: Connection, lo: pd.Timestamp, hi: pd.Timestamp) -> None:
        conn.execute(
            text(
                f"""
                INSERT INTO weather_observations (model, site_id, valid_time, temperature_2m,
                                                  loaded_at)
                SELECT :m, s.site_id, t, {TEMPERATURE.format(t="t")},
                       greatest(t + CAST(:lag AS interval), CAST(:lo AS timestamptz))
                FROM weather_sites s, generate_series(
                    CAST(:a AS timestamptz), :b, INTERVAL '1 hour') t
                ON CONFLICT DO NOTHING
                """
            ),
            {
                "m": self.cfg.weather.observations.model,
                "lag": ERA5_LAG.to_pytimedelta(),
                "lo": lo.to_pydatetime(),
                "a": (lo - ERA5_LAG).ceil(HOUR).to_pydatetime(),
                "b": (hi - ERA5_LAG).to_pydatetime(),
            },
        )

    def _cycles(self, conn: Connection, lo: pd.Timestamp, hi: pd.Timestamp) -> None:
        """Every issue time due by ``hi`` and not published yet. One due in (lo, hi] finishes
        ``publish_after`` after it; an older one, held up, now."""
        last = conn.execute(
            text("SELECT max(issue_time) FROM live_cycles WHERE region_id = :r"),
            {"r": self.region},
        ).scalar()
        start = day_start(self.cfg.live.start)
        first = start if last is None else pd.Timestamp(last).tz_convert("UTC") + HALF_HOUR
        end = hi.floor(HALF_HOUR)
        if first > end:
            return
        p = {
            "r": self.region,
            "a": first.to_pydatetime(),
            "b": end.to_pydatetime(),
            "lo": lo.to_pydatetime(),
            "hi": hi.to_pydatetime(),
            "after": self.publish_after.to_pytimedelta(),
            "sha": SHA,
            "leads": list(LEADS),
        }
        series = "generate_series(CAST(:a AS timestamptz), :b, INTERVAL '30 minutes') t"
        # In UTC: retrains take over at 00:00 NEM of their date.
        conn.execute(
            text(
                f"""
                INSERT INTO live_cycles (region_id, issue_time, kind, retrain, market_last,
                    inputs, rows, cqr, anomalies, checks, git_sha, started_at, finished_at)
                SELECT :r, t, 'live',
                       (SELECT max(CAST(m.config ->> 'retrain' AS date)) FROM model_runs m
                        WHERE m.config ->> 'evaluation_set' = '{LIVE_SET}'
                          AND m.status = 'success'
                          AND CAST(m.config ->> 'retrain' AS date)
                              <= (t AT TIME ZONE 'Etc/GMT-10')::date),
                       t, '{{}}', '{{}}', '{{}}', '{{}}', '{{}}', :sha, f.at, f.at
                FROM {series}, LATERAL (
                    SELECT CASE WHEN t > CAST(:lo AS timestamptz)
                                THEN t + CAST(:after AS interval)
                                ELSE CAST(:hi AS timestamptz) END AS at) f
                """
            ),
            p,
        )
        target = "t + h * INTERVAL '5 minutes'"
        conn.execute(
            text(
                f"""
                INSERT INTO forecasts (run_id, region_id, issue_time, target_end, horizon, point)
                SELECT :run, :r, t, {target}, h,
                       {DEMAND.format(t=f"({target})")} + :shift + :err
                FROM {series}, unnest(CAST(:leads AS int[])) h
                """
            ),
            {
                **p,
                "run": self.runs["demand_point"],
                "err": self.error_mw,
                "shift": self.demand_shift,
            },
        )
        conn.execute(
            text(
                f"""
                INSERT INTO forecast_intervals (run_id, region_id, issue_time, target_end,
                    horizon, lo95, lo80, lo50, hi50, hi80, hi95)
                SELECT :run, :r, t, {target}, h, c - 300, c - 200, c - 100, c + 100, c + 200,
                       c + 300
                FROM {series}, unnest(CAST(:leads AS int[])) WITH ORDINALITY l (h, k),
                     LATERAL (SELECT {DEMAND.format(t=f"({target})")} + :shift + CASE WHEN
                         mod((extract(epoch FROM t) / 1800)::bigint * 6 + k, 10) < :covered
                         THEN 0 ELSE 250 END AS c) x
                """
            ),
            {
                **p,
                "run": self.runs["demand_interval"],
                "covered": self.covered_tenths,
                "shift": self.demand_shift,
            },
        )
        conn.execute(
            text(
                f"""
                INSERT INTO post_anomaly_intervals (run_id, region_id, issue_time, interval_end,
                    detector, score, p, n_window, tier)
                SELECT :run, :r, t, e, d, 1,
                       CASE WHEN mod((extract(epoch FROM e) / 300)::bigint, :every) = 0
                            THEN 0.005 ELSE 0.5 END, 8064, 0
                FROM {series}, LATERAL generate_series(
                         t - INTERVAL '25 minutes', t, INTERVAL '5 minutes') e,
                     unnest(CAST(:detectors AS text[])) d
                """
            ),
            {
                **p,
                "run": self.runs["anomalies"],
                "every": self.small_p_every,
                "detectors": list(recipe_for(self.cfg, 2).detectors),
            },
        )

    # ------------------------------------------------------------------ the ticks

    def tick(self, at: pd.Timestamp | None = None) -> list[str]:
        """One worker tick at ``at`` (default: the next boundary plus the offset): what
        arrived by then, then the real monitor step. Returns the open alarms' labels."""
        if at is None:
            offset = pd.Timedelta(seconds=self.cfg.live.worker.tick_offset_seconds)
            at = (self.now - offset).floor(FIVE) + FIVE + offset
        self.advance(at)
        steps = [
            StepOutcome("cycle", self.cycle_error is None, 0.0, {}, self.cycle_error),
            StepOutcome("retrain", self.retrain_error is None, 0.0, {}, self.retrain_error),
        ]
        detail = self.monitor.run("full", tuple(steps))
        steps.append(StepOutcome("monitor", True, 0.0, detail))
        record_tick(self.engine, Tick("full", at, at, tuple(steps)), SHA)
        return self.open()

    def open(self) -> list[str]:
        rows = open_alarms(self.engine, self.region)
        return [f"{a['kind']}:{a['subject']}" if a["subject"] else a["kind"] for a in rows]

    def until(
        self, stop: Callable[[Sequence[str]], bool], limit: pd.Timedelta
    ) -> pd.Timestamp | None:
        """Tick until ``stop(open alarms)``; the tick's time, or None after ``limit``."""
        end = self.now + limit
        while self.now < end:
            if stop(self.tick()):
                return self.now
        return None
