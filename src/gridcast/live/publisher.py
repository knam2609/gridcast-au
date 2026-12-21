"""The worker's cycle step (``gridcast live-worker --mode full``; M7 plan §2.1, step 4c).

Each tick, after the feeds: every issue time that has become due since the last published one
(the market has an interval at or after it) is published, in order, from one read of the
database. Nothing runs before the backfill is complete. The CQR drivers stay in memory between
ticks; after a failure they are loaded again from their saved states and caught up
(:func:`gridcast.live.cycle.catch_up`) at the next tick. The newest stored live retrain at or
before each issue time serves it, so a retrain takes over from the first cycle after it is
stored.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from sqlalchemy import Engine, text

from gridcast.config import AppConfig
from gridcast.database.queries import load_market_frame
from gridcast.live.anomalies import v2_for
from gridcast.live.backfill import (
    HORIZON,
    SAVE_EVERY,
    _slice,
    gfs_inputs,
    post_batch,
    post_config,
    state_store,
)
from gridcast.live.cqr import CqrDriver
from gridcast.live.cycle import (
    ISSUE_MINUTES,
    CycleRefused,
    catch_up,
    find_post_runs,
    last_published,
    publish,
    published_retrains,
)
from gridcast.live.forecast import ModelStore, cycle_data, forecast, stored_retrains

STEP = pd.Timedelta(minutes=ISSUE_MINUTES)


def market_last(engine: Engine, region_id: str) -> pd.Timestamp | None:
    with engine.connect() as conn:
        value = conn.execute(
            text("SELECT max(interval_end) FROM market_intervals WHERE region_id = :r"),
            {"r": region_id},
        ).scalar_one()
    return None if value is None else pd.Timestamp(value).tz_convert("UTC")


class Publisher:
    """Publishes the due issue times of one region."""

    def __init__(
        self, engine: Engine, cfg: AppConfig, region_id: str, sha: str, name: str = "cycle"
    ) -> None:
        self.engine, self.cfg, self.region_id, self.sha = engine, cfg, region_id, sha
        self.name = name
        self.models = ModelStore(cfg)
        self.drivers: dict[int, CqrDriver] | None = None

    def run(self) -> dict[str, Any]:
        engine, cfg, region = self.engine, self.cfg, self.region_id
        runs = find_post_runs(engine, region)
        if not runs:
            raise CycleRefused("no post runs: run `gridcast live-backfill` first")
        end = pd.Timestamp(post_config(engine, runs["demand_point"])["backfill"]["end"])
        last = last_published(engine, region)
        if last is None or last < end:
            raise CycleRefused(f"the backfill is not complete (to {end}): resume it first")
        newest = market_last(engine, region)
        due_end = newest.floor(STEP) if newest is not None else last
        store = state_store(cfg, post_batch(engine, runs["demand_point"]))
        if self.drivers is None:
            self.drivers = store.load(cfg, region)
        state_at = next(iter(self.drivers.values())).time
        if state_at == last and due_end <= last:
            return {"due": 0, "last_published": str(last)}
        times = pd.date_range(state_at + STEP, max(due_end, last), freq=STEP)
        try:
            market = load_market_frame(engine, region)
            data = cycle_data(engine, cfg, region, market, times[-1] + HORIZON)
            k1 = int((times <= last).sum())
            stored = stored_retrains(engine, region)
            models = self.models.serving(stored, times)
            if k1:  # catch-up: each published issue time with the retrain it recorded
                models[:k1] = self.models.by_label(
                    stored, published_retrains(engine, region, times[:k1])
                )
            fc = forecast(cfg, data, models, times)
            caught = 0
            if k1:
                caught = catch_up(engine, region, runs, store, self.drivers, _slice(fc, 0, k1))
            rest = _slice(fc, k1, len(times))
            records, once = [], None
            if len(rest.times):
                once, _ = v2_for(engine, cfg, region, runs["demand_quantiles"], rest)
                records = publish(
                    engine,
                    region,
                    runs,
                    store,
                    self.drivers,
                    rest,
                    kind="live",
                    sha=self.sha,
                    market_last=pd.Timestamp(market["interval_end"].max()),
                    inputs=gfs_inputs(engine, cfg, rest.times),
                    v2=once.by_issue,
                    v2_run=once.record(),
                    save_every=SAVE_EVERY,
                )
        except Exception:
            self.drivers = None  # loaded again (and caught up) at the next tick
            raise
        return {
            "due": len(records),
            "caught_up": caught,
            "first": str(rest.times[0]) if len(rest.times) else None,
            "last_published": str(rest.times[-1]) if len(rest.times) else str(last),
            "retrains": sorted(set(rest.retrains)),
            "v2": once.record() if once is not None else None,
            "events": sum(len(r.events) for r in once.by_issue.values()) if once else 0,
            "inserted": {
                p: sum(r.rows[p]["rows"] for r in records)
                for p in (records[0].rows if records else {})
            },
        }
