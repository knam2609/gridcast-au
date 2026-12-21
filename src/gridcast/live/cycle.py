"""The live cycle: publish issue times, in order, to the post runs (M7 plan §2.1; step 4c).

Each issue time is published once, in order, never skipping one (the CQR drivers require it):

1. the forecasts of :mod:`gridcast.live.forecast`;
2. each CQR level's driver stepped once with the cycle's quantiles, served mask and known
   actuals; the three levels' bounds rearranged across levels, as M5 serves them;
3. one transaction: C and the price baselines into ``forecasts``, the bounds into
   ``forecast_intervals``, the sorted quantiles into ``post_quantiles`` (each under its post
   run) and the cycle's ``live_cycles`` row; a stored row is never changed (migration 0012);
4. every row read back and compared bit for bit (a mismatch raises: nothing later is
   published);
5. the drivers' states saved (atomically, after the commit): every cycle live, every
   ``save_every`` cycles in the backfill (a save takes about 10 s). A restart whose states are
   behind the last published issue time catches up (:func:`catch_up`): it steps the drivers
   through the published issue times again, recomputed, and requires every row (the bounds
   included) to equal the published one bit for bit.
"""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import psycopg
from psycopg import sql
from sqlalchemy import Connection, Engine, text

from gridcast.config import AppConfig
from gridcast.intervals.quantile import interval_quantiles
from gridcast.intervals.scores import rearrange_bounds
from gridcast.live.continuation import jsonable
from gridcast.live.cqr import CqrDriver, StepInput, WindowOrderStats
from gridcast.live.forecast import (
    PRICE_PRODUCTS,
    CycleForecasts,
)
from gridcast.live.streams import cqr_setup
from gridcast.logs import get_logger
from gridcast.serving.pgcopy import RowLayout, copy_in, copy_out
from gridcast.serving.sources import INTERVAL_COLUMNS, POINT_COLUMNS

log = get_logger(__name__)

POST = "post"
STAGE = "live_stage"
STEP_MINUTES = 5
QUANTILE_COLUMNS = ("q025", "q100", "q250", "q750", "q900", "q975")
ISSUE_MINUTES = 30
SQL_TYPE = {
    "timestamptz": "timestamptz",
    "smallint": "smallint",
    "real": "real",
    "double": "double precision",
    "boolean": "boolean",
}


class CycleRefused(RuntimeError):
    """A cycle cannot publish (out of order, states that do not match, a read-back that
    differs)."""


# --------------------------------------------------------------------------- post runs


@dataclass(frozen=True, slots=True)
class PostTable:
    """One published product of the post split: its run, table and value columns (name,
    COPY kind)."""

    product: str
    model_name: str
    model_kind: str
    target: str
    table: str
    columns: tuple[tuple[str, str], ...]

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(name for name, _ in self.columns)


def _cols(names: tuple[str, ...], kind: str) -> tuple[tuple[str, str], ...]:
    return tuple((n, kind) for n in names)


POINTS = _cols(POINT_COLUMNS, "double")
POST_TABLES: tuple[PostTable, ...] = (
    PostTable("demand_point", "lgbm_C", "ml", "demand", "forecasts", POINTS),
    PostTable(
        "demand_interval",
        "cqr_lgbm_C_rearranged",
        "interval",
        "demand",
        "forecast_intervals",
        _cols(INTERVAL_COLUMNS, "real"),
    ),
    PostTable(
        "demand_quantiles",
        "qr_lgbm_C",
        "interval",
        "demand",
        "post_quantiles",
        (*_cols(QUANTILE_COLUMNS, "real"), ("served", "boolean")),
    ),
    PostTable("price_persistence", "persistence", "baseline", "price", "forecasts", POINTS),
    PostTable("price_median_profile", "median_profile", "baseline", "price", "forecasts", POINTS),
)


def find_post_runs(engine: Engine, region_id: str) -> dict[str, int]:
    """``product -> run_id`` of the post runs (empty before the backfill made them)."""
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                """
                SELECT config ->> 'product' AS product, run_id FROM model_runs
                WHERE region_id = :r AND config ->> 'evaluation_set' = :post
                ORDER BY run_id
                """
            ),
            {"r": region_id, "post": POST},
        ).all()
    out = {str(p): int(r) for p, r in rows}
    if len(out) != len(rows):
        raise CycleRefused("more than one post run of a product")
    if out and set(out) != {t.product for t in POST_TABLES}:
        raise CycleRefused(f"post runs of {sorted(out)}, expected every product")
    return out


def create_post_runs(
    engine: Engine, cfg: AppConfig, region_id: str, sha: str, extra: Mapping[str, Any]
) -> dict[str, int]:
    """The post runs, one batch (``gridcast live-backfill`` makes them once)."""
    if find_post_runs(engine, region_id):
        raise CycleRefused("the post runs exist already")
    batch = uuid.uuid4()
    out = {}
    with engine.begin() as conn:
        for t in POST_TABLES:
            config = {
                "evaluation_set": POST,
                "product": t.product,
                "start": str(cfg.live.start),
                **extra,
            }
            out[t.product] = int(
                conn.execute(
                    text(
                        """
                        INSERT INTO model_runs (batch_id, model_name, model_kind, target,
                                                region_id, config, git_sha, status)
                        VALUES (:b, :n, :k, :t, :r, CAST(:c AS jsonb), :s, 'running')
                        RETURNING run_id
                        """
                    ),
                    {
                        "b": batch,
                        "n": t.model_name,
                        "k": t.model_kind,
                        "t": t.target,
                        "r": region_id,
                        "c": json.dumps(config, default=str),
                        "s": sha,
                    },
                ).scalar_one()
            )
    return out


# --------------------------------------------------------------------------- CQR states


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class StateStore:
    """The CQR drivers' states of the post stream, one file per level."""

    def __init__(self, directory: Path, levels: Sequence[int]) -> None:
        self.directory = directory
        self.levels = [int(lv) for lv in levels]

    def path(self, level: int) -> Path:
        return self.directory / f"state_{level}.npz"

    def next_path(self, level: int) -> Path:
        return self.directory / f"state_{level}.next.npz"

    def seed(self, sources: Mapping[int, Path]) -> None:
        """Copy the starting states (step 3's replay) in; refused if any state exists."""
        self.directory.mkdir(parents=True, exist_ok=True)
        if any(self.path(lv).exists() or self.next_path(lv).exists() for lv in self.levels):
            raise CycleRefused(f"{self.directory} holds states already")
        for lv in self.levels:
            data = sources[lv].read_bytes()
            tmp = self.directory / f"state_{lv}.seed.tmp"
            tmp.write_bytes(data)
            tmp.replace(self.path(lv))

    def load(self, cfg: AppConfig, region_id: str) -> dict[int, CqrDriver]:
        out = {}
        for lv in self.levels:
            d = CqrDriver.load(self.path(lv), cqr_setup(cfg, region_id, lv))
            d.use(WindowOrderStats(d))
            out[lv] = d
        return out

    def save(self, drivers: Mapping[int, CqrDriver]) -> dict[str, str]:
        """Each driver's state, replacing the previous one atomically; level -> state time."""
        out = {}
        for lv, d in drivers.items():
            tmp = self.directory / f"state_{lv}.tmp.npz"
            d.save(tmp)
            tmp.replace(self.path(lv))
            out[str(lv)] = str(d.time)
        return out

    def state_time(self) -> pd.Timestamp:
        """The issue time every saved state is at (refused if they differ)."""
        times = set()
        for lv in self.levels:
            with np.load(self.path(lv)) as z:
                times.add(int(z["first_minute"]) + int(z["i"]) * int(ISSUE_MINUTES))
        if len(times) != 1:
            raise CycleRefused(f"the CQR states in {self.directory} are at different times")
        return pd.Timestamp(times.pop(), unit="m", tz="UTC")


# --------------------------------------------------------------------------- one cycle


@dataclass(slots=True)
class CycleRows:
    """One issue time's published values, (H,) per column; NaN pairs are not published."""

    issue_time: pd.Timestamp
    by_product: dict[str, dict[str, np.ndarray]]
    selections: list[dict[str, Any]] = field(default_factory=list)


def step_drivers(
    drivers: Mapping[int, CqrDriver], fc: CycleForecasts, k: int
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], list[dict[str, Any]]]:
    """Step every level once at ``fc.times[k]``; the raw bounds and any new selection."""
    t = fc.times[k]
    lower, upper, selected = {}, {}, []
    for lv, d in drivers.items():
        if d.i >= 0 and d.time + pd.Timedelta(minutes=30) != t:
            raise CycleRefused(f"level {lv}: the state is at {d.time}, the next issue is {t}")
        before = len(d.selections)
        lo_key, hi_key = interval_quantiles(lv)
        out = d.step(
            StepInput(
                t,
                fc.quantiles[lo_key][k].astype(np.float64),
                fc.quantiles[hi_key][k].astype(np.float64),
                fc.served[k],
                fc.known_y[k],
            )
        )
        if out is None:
            raise CycleRefused(f"level {lv}: no bounds at {t} (before the first selection)")
        lower[lv], upper[lv] = out
        selected += [{"level": lv, **jsonable(asdict(s))} for s in d.selections[before:]]
    return lower, upper, selected


def cycle_rows(
    fc: CycleForecasts,
    k: int,
    lower: Mapping[int, np.ndarray],
    upper: Mapping[int, np.ndarray],
) -> CycleRows:
    """The published values of issue ``k``: C, the rearranged bounds, the sorted quantiles and
    the price baselines."""
    lo, hi = rearrange_bounds(dict(lower), dict(upper))
    bounds = {f"lo{lv}": lo[lv] for lv in lo} | {f"hi{lv}": hi[lv] for lv in hi}
    by: dict[str, dict[str, np.ndarray]] = {
        "demand_point": {"point": fc.point[k]},
        "demand_interval": {c: np.asarray(bounds[c], np.float32) for c in INTERVAL_COLUMNS},
        "demand_quantiles": {c: fc.quantiles[c][k] for c in QUANTILE_COLUMNS}
        | {"served": fc.served[k]},
    }
    for product in PRICE_PRODUCTS:
        by[product] = {"point": fc.price[product][k]}
    return CycleRows(fc.times[k], by)


def _present(values: Mapping[str, np.ndarray]) -> np.ndarray:
    """Leads with every column finite (a pair with any missing value is not published)."""
    ok = np.ones(len(next(iter(values.values()))), dtype=bool)
    for v in values.values():
        if v.dtype.kind == "f":
            ok &= np.isfinite(v)
    return ok


def _layout(t: PostTable, with_target: bool) -> RowLayout:
    head: tuple[tuple[str, str], ...] = (("issue_time", "timestamptz"),)
    if with_target:
        head += (("target_end", "timestamptz"),)
    return RowLayout((*head, ("horizon", "smallint"), *t.columns))


def _stage_rows(issue: pd.Timestamp, values: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    ok = _present(values)
    h = np.flatnonzero(ok)
    issue_us = int(pd.DatetimeIndex([issue]).as_unit("us").asi8[0])  # (Timestamp.value is ns)
    out: dict[str, np.ndarray] = {
        "issue_time": np.full(len(h), issue_us, np.int64),
        "horizon": (h + 1).astype(np.int16),
    }
    for c, v in values.items():
        out[c] = v[h]
    return out


def _driver(conn: Connection) -> psycopg.Connection[Any]:
    return cast(psycopg.Connection[Any], conn.connection.driver_connection)


def insert_cycle(
    conn: Connection, runs: Mapping[str, int], region_id: str, rows: CycleRows
) -> dict[str, dict[str, int]]:
    """Every product's rows of one issue time, inside the caller's transaction."""
    out = {}
    cur = _driver(conn).cursor()
    for t in POST_TABLES:
        stage = _stage_rows(rows.issue_time, rows.by_product[t.product])
        layout = _layout(t, with_target=False)
        cur.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(sql.Identifier(STAGE)))
        cur.execute(
            sql.SQL("CREATE TEMP TABLE {} ({}) ON COMMIT DROP").format(
                sql.Identifier(STAGE),
                sql.SQL(", ").join(
                    sql.SQL("{} {} NOT NULL").format(sql.Identifier(n), sql.SQL(SQL_TYPE[k]))
                    for n, k in layout.columns
                ),
            )
        )
        copy_in(cur, STAGE, layout, stage)
        cols = sql.SQL(", ").join(sql.Identifier(c) for c in t.names)
        cur.execute(
            sql.SQL(
                """
                INSERT INTO {table} (run_id, region_id, issue_time, target_end, horizon, {cols})
                SELECT %(run)s, %(region)s, issue_time,
                       issue_time + make_interval(mins => horizon::integer * %(step)s::integer),
                       horizon, {cols}
                FROM {stage}
                """
            ).format(table=sql.Identifier(t.table), cols=cols, stage=sql.Identifier(STAGE)),
            {"run": runs[t.product], "region": region_id, "step": STEP_MINUTES},
        )
        out[t.product] = {"run_id": runs[t.product], "rows": int(cur.rowcount)}
        if cur.rowcount != len(stage["horizon"]):
            raise CycleRefused(
                f"{t.product}: {cur.rowcount} rows inserted, not {len(stage['horizon'])}"
            )
    return out


def _bits(values: np.ndarray, kind: str) -> np.ndarray:
    if kind == "boolean":
        return np.asarray(values, bool)
    if kind == "double":
        return np.asarray(values, np.float64).view(np.uint64)
    return np.asarray(values, np.float32).view(np.uint32)


def read_back(
    engine: Engine, runs: Mapping[str, int], rows: CycleRows
) -> dict[str, dict[str, int]]:
    """Every product's stored rows of the issue time against what was inserted, bit for bit
    (values, leads and target ends); raises on any difference."""
    out = {}
    issue = rows.issue_time
    with engine.connect() as conn:
        cur = _driver(conn).cursor()
        for t in POST_TABLES:
            layout = _layout(t, with_target=True)
            query = sql.SQL(
                "SELECT {cols} FROM {table} WHERE run_id = {run} AND issue_time = {at} "
                "ORDER BY target_end"
            ).format(
                cols=sql.SQL(", ").join(sql.Identifier(n) for n in layout.names),
                table=sql.Identifier(t.table),
                run=sql.Literal(runs[t.product]),
                at=sql.Literal(issue.to_pydatetime()),
            )
            stored = copy_out(cur, query, layout)
            want = _stage_rows(issue, rows.by_product[t.product])
            same = np.array_equal(stored["horizon"], want["horizon"])
            step_us = STEP_MINUTES * 60_000_000
            same &= bool(
                np.array_equal(
                    stored["target_end"],
                    want["issue_time"] + want["horizon"].astype(np.int64) * step_us,
                )
            )
            for c, kind in t.columns:
                same &= bool(np.array_equal(_bits(stored[c], kind), _bits(want[c], kind)))
            if not same:
                raise CycleRefused(f"{t.product} at {issue}: the stored rows differ")
            out[t.product] = {"rows": len(want["horizon"])}
    return out


# --------------------------------------------------------------------------- the loop


@dataclass(slots=True)
class CycleRecord:
    issue_time: pd.Timestamp
    rows: dict[str, dict[str, int]]
    seconds: float


def last_published(engine: Engine, region_id: str) -> pd.Timestamp | None:
    """The newest published issue time."""
    with engine.connect() as conn:
        value = conn.execute(
            text("SELECT max(issue_time) FROM live_cycles WHERE region_id = :r"), {"r": region_id}
        ).scalar_one()
    return None if value is None else pd.Timestamp(value).tz_convert("UTC")


def publish(
    engine: Engine,
    region_id: str,
    runs: Mapping[str, int],
    store: StateStore,
    drivers: Mapping[int, CqrDriver],
    fc: CycleForecasts,
    *,
    kind: str,
    sha: str,
    market_last: pd.Timestamp,
    inputs: Sequence[Mapping[str, Any]],
    save_every: int = 1,
) -> list[CycleRecord]:
    """Publish ``fc.times`` in order (each its own transaction), the drivers stepped as they go;
    their states are saved after every ``save_every``-th cycle and after the last.

    If it raises, the drivers in memory may be ahead of what was published: the caller loads
    them again from ``store`` and catches up (:func:`catch_up`) before the next attempt.
    """
    if len(inputs) != len(fc.times):
        raise ValueError("one inputs record per issue time")
    out = []
    last = last_published(engine, region_id)
    n = len(fc.times)
    for k, t in enumerate(fc.times):
        t0 = time.perf_counter()
        started = pd.Timestamp.now(tz="UTC")
        if last is not None and t != last + pd.Timedelta(minutes=ISSUE_MINUTES):
            raise CycleRefused(f"{t} does not follow the last published issue time {last}")
        lower, upper, selected = step_drivers(drivers, fc, k)
        rows = cycle_rows(fc, k, lower, upper)
        save = (k + 1) % save_every == 0 or k == n - 1
        with engine.begin() as conn:
            inserted = insert_cycle(conn, runs, region_id, rows)
            conn.execute(
                text(
                    """
                    INSERT INTO live_cycles (region_id, issue_time, kind, retrain, market_last,
                        inputs, rows, cqr, checks, git_sha, started_at, finished_at)
                    VALUES (:r, :t, :kind, :retrain, :m, CAST(:inputs AS jsonb),
                            CAST(:rows AS jsonb), CAST(:cqr AS jsonb), CAST(:checks AS jsonb),
                            :sha, :start, :end)
                    """
                ),
                {
                    "r": region_id,
                    "t": t.to_pydatetime(),
                    "kind": kind,
                    "retrain": fc.retrains[k],
                    "m": market_last.to_pydatetime(),
                    "inputs": json.dumps(dict(inputs[k]), default=str),
                    "rows": json.dumps(inserted),
                    "cqr": json.dumps({"selections": selected, "state_saved": save}),
                    "checks": json.dumps({"read_back": "after commit"}),
                    "sha": sha,
                    "start": started.to_pydatetime(),
                    "end": pd.Timestamp.now(tz="UTC").to_pydatetime(),
                },
            )
        read_back(engine, runs, rows)
        if save:
            store.save(drivers)
        last = t
        secs = round(time.perf_counter() - t0, 2)
        out.append(CycleRecord(t, inserted, secs))
        log.info("live.cycle.published", issue=str(t), kind=kind, seconds=secs, saved=save)
    return out


def catch_up(
    engine: Engine,
    region_id: str,
    runs: Mapping[str, int],
    store: StateStore,
    drivers: Mapping[int, CqrDriver],
    fc: CycleForecasts,
) -> int:
    """Step the drivers through already-published issue times ``fc.times`` (recomputed): every
    row, the bounds included, must equal the published one bit for bit; the states are then
    saved. Returns the issue times stepped."""
    last = last_published(engine, region_id)
    for k, t in enumerate(fc.times):
        if last is None or t > last:
            raise CycleRefused(f"{t} is not published: nothing to catch up with")
        lower, upper, _ = step_drivers(drivers, fc, k)
        read_back(engine, runs, cycle_rows(fc, k, lower, upper))
    store.save(drivers)
    log.info("live.cycle.caught_up", issue_times=len(fc.times))
    return len(fc.times)
