"""``gridcast live-backfill``: the post split from ``live.start`` up to the newest stored
interval, published once at go-live (M7 plan §1, step 4's question round; §4, step 6).

1. Refused if the post runs exist and the backfill is complete; resumed if they exist and it
   is not (the CQR drivers loaded from their saved states and caught up first).
2. The forecasts of every issue time from one read of the database (:mod:`gridcast.live.forecast`).
   The frozen features read nothing after an issue time, so these equal what a cycle at each
   issue time would have computed; ``sample`` issue times, drawn with a fixed seed, are
   recomputed with the market cut at the issue time and must equal them bit for bit before
   anything is written.
3. The post runs made (their config records the end, the seed states and the sample check),
   the CQR states seeded from step 3's replay (run 113: the drivers at the issue time before
   ``live.start``), and every issue time published in order (:func:`gridcast.live.cycle.publish`).
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import Engine, text

from gridcast.config import AppConfig
from gridcast.database.queries import load_market_frame
from gridcast.forecasting.origins import nem_midnight_utc
from gridcast.live.anomalies import sample_check_v2, sample_times, v2_for
from gridcast.live.continuation import LIVE_SET, live_batches
from gridcast.live.cycle import (
    ISSUE_MINUTES,
    CycleRefused,
    StateStore,
    catch_up,
    create_post_runs,
    file_sha256,
    find_post_runs,
    last_published,
    publish,
    published_retrains,
)
from gridcast.live.forecast import (
    CycleForecasts,
    ModelStore,
    cycle_data,
    forecast,
    stored_retrains,
)
from gridcast.live.streams import CQR_NAME
from gridcast.logs import get_logger

log = get_logger(__name__)

SAMPLE = 20
SAMPLE_SEED = 704  # M7 step 4
V2_SAMPLE = 10  # v2 cut runs (about 52 s each), the first of each NEM month among them
SAVE_EVERY = 48  # the backfill saves the CQR states once a day of issue times (and at its end)
HORIZON = pd.Timedelta(hours=24)


# --------------------------------------------------------------------------- inputs


def seed_states(engine: Engine, cfg: AppConfig, region_id: str) -> dict[int, Path]:
    """Step 3's CQR states (run 113), checked to stand at the issue time before ``live.start``."""
    rows = [
        r
        for r in live_batches(engine, region_id)
        if r["model_name"] == CQR_NAME
        and r["status"] == "success"
        and r["config"].get("evaluation_set") == LIVE_SET
    ]
    if len(rows) != 1:
        raise CycleRefused(f"{len(rows)} stored CQR continuity runs, expected one")
    row = rows[0]
    start = nem_midnight_utc(str(cfg.live.start))
    at = pd.Timestamp(row["config"]["state_time"])
    if at != start - pd.Timedelta(minutes=ISSUE_MINUTES):
        raise CycleRefused(f"the CQR states stand at {at}, not at the issue time before {start}")
    directory = cfg.data_root() / str(row["artifact_path"])
    out = {int(lv): directory / name for lv, name in row["config"]["states"].items()}
    if sorted(out) != sorted(int(lv) for lv in cfg.intervals.levels):
        raise CycleRefused("the stored CQR states are not of the interval levels")
    return out


def gfs_inputs(engine: Engine, cfg: AppConfig, times: pd.DatetimeIndex) -> list[dict[str, Any]]:
    """Per issue time, the newest GFS run the features could use (``available_at`` at or before
    it) and its availability rule."""
    model = cfg.weather.forecasts.model
    with engine.connect() as conn:
        runs = pd.DataFrame(
            conn.execute(
                text(
                    """
                    SELECT run_init, max(available_at) AS available_at,
                           min(availability_rule) AS rule
                    FROM weather_forecasts
                    WHERE model = :m AND run_init >= :lo AND run_init <= :hi
                    GROUP BY run_init
                    """
                ),
                {
                    "m": model,
                    "lo": (times[0] - pd.Timedelta(days=2)).to_pydatetime(),
                    "hi": times[-1].to_pydatetime(),
                },
            ).all(),
            columns=["run_init", "available_at", "rule"],
        )
    if runs.empty:
        return [{"gfs_run": None} for _ in times]
    runs["run_init"] = pd.to_datetime(runs["run_init"], utc=True)
    runs["available_at"] = pd.to_datetime(runs["available_at"], utc=True)
    runs = runs.sort_values("available_at").reset_index(drop=True)
    newest = runs["run_init"].cummax()
    pos = runs["available_at"].searchsorted(times, side="right") - 1
    out: list[dict[str, Any]] = []
    for p in pos:
        if p < 0:
            out.append({"gfs_run": None})
            continue
        k = int(runs.index[runs["run_init"] == newest[p]][0])
        out.append(
            {
                "gfs_run": str(newest[p]),
                "gfs_rule": str(runs.loc[k, "rule"]),
                "gfs_available_at": str(runs.loc[k, "available_at"]),
            }
        )
    return out


def issue_times(
    cfg: AppConfig, market_last: pd.Timestamp, until: pd.Timestamp | None
) -> pd.DatetimeIndex:
    """From ``live.start`` to the newest issue time a cycle could have published (the market
    has an interval at or after it), or ``until`` if earlier."""
    start = nem_midnight_utc(str(cfg.live.start))
    end = market_last.floor(f"{ISSUE_MINUTES}min")
    if until is not None:
        end = min(end, until)
    if end < start:
        raise CycleRefused(f"nothing to backfill: the market ends at {market_last}")
    return pd.date_range(start, end, freq=f"{ISSUE_MINUTES}min")


# --------------------------------------------------------------------------- the check


def _same(a: np.ndarray, b: np.ndarray) -> int:
    """How many values differ (NaN equals NaN)."""
    a, b = np.asarray(a), np.asarray(b)
    same = a == b
    if a.dtype.kind == "f":
        same |= np.isnan(a) & np.isnan(b)
    return int((~same).sum())


def sample_check(
    engine: Engine,
    cfg: AppConfig,
    region_id: str,
    market: pd.DataFrame,
    fc: CycleForecasts,
    store: ModelStore,
    retrain_rows: Sequence[tuple[dict[str, Any], dict[str, Any]]],
    n: int,
    seed: int,
) -> dict[str, Any]:
    """``n`` issue times recomputed with the market cut at each: every array bit for bit."""
    rng = np.random.default_rng(seed)
    picks = np.sort(rng.choice(len(fc.times), size=min(n, len(fc.times)), replace=False))
    values = differ = 0
    for k in picks:
        t = fc.times[k]
        one = pd.DatetimeIndex([t])
        data = cycle_data(engine, cfg, region_id, market[market["interval_end"] <= t], t + HORIZON)
        got = forecast(cfg, data, store.serving(retrain_rows, one), one)
        pairs = [(got.point[0], fc.point[k]), (got.served[0], fc.served[k])]
        pairs += [(got.known_y[0], fc.known_y[k])]
        pairs += [(got.quantiles[q][0], fc.quantiles[q][k]) for q in fc.quantiles]
        pairs += [(got.price[p][0], fc.price[p][k]) for p in fc.price]
        for a, b in pairs:
            values += int(np.asarray(a).size)
            differ += _same(a, b)
    return {
        "issue_times": [str(fc.times[k]) for k in picks],
        "seed": seed,
        "values": values,
        "differ": differ,
        "passed": differ == 0,
    }


# --------------------------------------------------------------------------- the run


@dataclass(slots=True)
class BackfillOutcome:
    runs: dict[str, int]
    first: pd.Timestamp
    last: pd.Timestamp
    published: int
    caught_up: int
    retrains: list[str]
    sample: dict[str, Any] | None
    v2_sample: dict[str, Any] | None
    events: int  # v2 events published
    open_events: int  # not closed at the backfill's end (published by the worker)
    seconds: dict[str, float]


def post_config(engine: Engine, run_id: int) -> dict[str, Any]:
    with engine.connect() as conn:
        return dict(
            conn.execute(
                text("SELECT config FROM model_runs WHERE run_id = :r"), {"r": run_id}
            ).scalar_one()
        )


def post_batch(engine: Engine, run_id: int) -> str:
    with engine.connect() as conn:
        return str(
            conn.execute(
                text("SELECT batch_id FROM model_runs WHERE run_id = :r"), {"r": run_id}
            ).scalar_one()
        )


def state_store(cfg: AppConfig, batch: str) -> StateStore:
    return StateStore(cfg.data_root() / "live" / "cqr" / batch, cfg.intervals.levels)


def run_backfill(
    engine: Engine,
    cfg: AppConfig,
    region_id: str,
    sha: str,
    *,
    until: pd.Timestamp | None = None,
    sample: int = SAMPLE,
    v2_sample: int = V2_SAMPLE,
    seed: int = SAMPLE_SEED,
    save_every: int = SAVE_EVERY,
) -> BackfillOutcome:
    secs: dict[str, float] = {}
    t0 = time.perf_counter()
    runs = find_post_runs(engine, region_id)
    last = last_published(engine, region_id)
    resume = bool(runs)
    if resume:
        cfg_run = post_config(engine, runs["demand_point"])
        end = pd.Timestamp(cfg_run["backfill"]["end"])
        if last is not None and last >= end:
            raise CycleRefused(f"the backfill is complete (to {end}); the worker publishes on")
        until = end
    market = load_market_frame(engine, region_id)
    market_last = pd.Timestamp(market["interval_end"].max())
    times = issue_times(cfg, market_last, until)
    if resume and times[-1] != until:
        raise CycleRefused(f"the market no longer reaches the backfill's end {until}")
    retrain_rows = stored_retrains(engine, region_id)
    models = ModelStore(cfg)
    data = cycle_data(engine, cfg, region_id, market, times[-1] + HORIZON)
    serving = models.serving(retrain_rows, times)
    if resume and last is not None:  # published issue times: the retrain each recorded
        k_pub = int((times <= last).sum())
        serving[:k_pub] = models.by_label(
            retrain_rows, published_retrains(engine, region_id, times[:k_pub])
        )
    fc = forecast(cfg, data, serving, times)
    secs["forecasts"] = round(time.perf_counter() - t0, 1)

    check = v2_check = None
    once = None
    if not resume:
        t1 = time.perf_counter()
        check = sample_check(engine, cfg, region_id, market, fc, models, retrain_rows, sample, seed)
        secs["sample_check"] = round(time.perf_counter() - t1, 1)
        if not check["passed"]:
            raise CycleRefused(
                f"the sample check failed: {check['differ']} of {check['values']} values differ"
            )
        t1 = time.perf_counter()
        once, band = v2_for(engine, cfg, region_id, None, fc)
        secs["v2"] = once.seconds
        v2_times = sample_times(fc.times, v2_sample, seed)
        v2_check = sample_check_v2(engine, cfg, region_id, band, once, v2_times)
        secs["v2_sample_check"] = round(time.perf_counter() - t1 - once.seconds, 1)
        del band
        if not v2_check["passed"]:
            raise CycleRefused(
                f"v2's sample check failed: {v2_check['differ']} of {v2_check['compared']} values "
                f"and {v2_check['events_differ']} events differ"
            )
        seeds = seed_states(engine, cfg, region_id)
        runs = create_post_runs(
            engine,
            cfg,
            region_id,
            sha,
            {
                "backfill": {"end": str(times[-1]), "save_every": save_every},
                "cqr_seed": {
                    str(lv): {"path": str(p.relative_to(cfg.data_root())), "sha256": file_sha256(p)}
                    for lv, p in seeds.items()
                },
                "sample_check": check,
                "v2_sample_check": v2_check,
            },
        )
        store = state_store(cfg, post_batch(engine, runs["demand_point"]))
        store.seed(seeds)
    else:
        store = state_store(cfg, post_batch(engine, runs["demand_point"]))
        if last is None:
            recorded = post_config(engine, runs["demand_point"])["cqr_seed"]
            store.resume(
                seed_states(engine, cfg, region_id),
                {lv: str(r["sha256"]) for lv, r in recorded.items()},
            )
    drivers = store.load(cfg, region_id)

    caught = 0
    state_at = store.state_time()
    k0 = int(times.searchsorted(state_at + pd.Timedelta(minutes=ISSUE_MINUTES)))
    if last is not None and state_at < last:
        t1 = time.perf_counter()
        k1 = int(times.searchsorted(last)) + 1
        caught = catch_up(engine, region_id, runs, store, drivers, _slice(fc, k0, k1))
        secs["catch_up"] = round(time.perf_counter() - t1, 1)
        k0 = k1
    rest = _slice(fc, k0, len(times))
    if once is None:  # resumed: v2 for the rest, after the published post band
        once, _ = v2_for(engine, cfg, region_id, runs["demand_quantiles"], rest)
        secs["v2"] = once.seconds
    t1 = time.perf_counter()
    records = publish(
        engine,
        region_id,
        runs,
        store,
        drivers,
        rest,
        kind="backfill",
        sha=sha,
        market_last=market_last,
        inputs=gfs_inputs(engine, cfg, rest.times),
        v2=once.by_issue,
        v2_run=once.record(),
        save_every=save_every,
    )
    secs["publish"] = round(time.perf_counter() - t1, 1)
    secs["total"] = round(time.perf_counter() - t0, 1)
    log.info("live.backfill.done", published=len(records), seconds=secs["total"])
    return BackfillOutcome(
        dict(runs),
        times[0],
        times[-1],
        len(records),
        caught,
        sorted(set(fc.retrains)),
        check,
        v2_check,
        sum(len(r.events) for r in once.by_issue.values()),
        once.open_events,
        secs,
    )


def _slice(fc: CycleForecasts, a: int, b: int) -> CycleForecasts:
    return CycleForecasts(
        fc.times[a:b],
        fc.retrains[a:b],
        fc.point[a:b],
        {k: v[a:b] for k, v in fc.quantiles.items()},
        fc.served[a:b],
        {k: v[a:b] for k, v in fc.price.items()},
        fc.known_y[a:b],
    )


__all__ = ["BackfillOutcome", "run_backfill"]
