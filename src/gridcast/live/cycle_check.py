"""The cycle's host check (M7 plan §4, step 4b): the live forecast code reproduces the holdout's
last day before anything is published.

For each of the last ``n_issue`` issue times of the holdout, the market series is cut at the
issue time (the rows a cycle could have read) and :func:`gridcast.live.forecast.forecast` runs
with the live retrain that serves it (the 2026-08-01 refit). Compared bit for bit with the
stored runs:

* C against ``holdout_main`` (the M5 ``demand_point`` holdout source);
* the six sorted QR quantiles against run 92 (as M3's holdout CQR read them);
* the served mask (C and M2's three demand baselines) and each lead's newly known actual
  against ``holdout_main``'s batch;
* the two price baselines against M1's batch (M5's price sources);
* the CQR bounds of each level against run 97: the driver is replayed over the stored inputs to
  the issue time before the day (the frozen order statistics, then the window provider, as O2),
  saved, loaded, and stepped through the day with the cycle's inputs.

Read only: nothing is written to the database. The result is returned (and saved as JSON by
the CLI).
"""

from __future__ import annotations

import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import Engine

from gridcast.config import AppConfig
from gridcast.database.queries import load_market_frame
from gridcast.evaluation.holdout import same_instants
from gridcast.features.calendar import load_calendar_days
from gridcast.forecasting.origins import ForecastSetup, build_context
from gridcast.intervals.holdout import joined_batch, joined_quantiles
from gridcast.intervals.holdout_report import find_holdout_runs
from gridcast.intervals.inputs import read_stored_batch, read_wide
from gridcast.intervals.quantile import interval_quantiles
from gridcast.live.cqr import CqrDriver, StepInput, WindowOrderStats
from gridcast.live.forecast import (
    DEMAND_BASELINES,
    POINT,
    PRICE_COLUMN,
    PRICE_PRODUCTS,
    ModelStore,
    cycle_data,
    forecast,
    padded_market,
    price_baselines,
    stored_retrains,
)
from gridcast.live.streams import (
    CQR_NAME,
    CqrInputs,
    cqr_inputs,
    cqr_setup,
    holdout_sources,
    live_selection_retrains,
    replay,
)
from gridcast.logs import get_logger

log = get_logger(__name__)


@dataclass(slots=True)
class Comparison:
    name: str
    compared: int = 0
    differ: int = 0
    notes: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.differ == 0 and not self.notes

    def add(self, got: np.ndarray, ref: np.ndarray) -> None:
        got, ref = np.asarray(got), np.asarray(ref)
        if got.shape != ref.shape:
            self.notes.append(f"shape {got.shape} != {ref.shape}")
            return
        same = (
            (got == ref) | (np.isnan(got) & np.isnan(ref)) if got.dtype.kind == "f" else got == ref
        )
        self.compared += int(got.size)
        self.differ += int((~same).sum())


@dataclass(slots=True)
class CycleCheck:
    issue_times: list[str]
    price_issue_times: list[str]
    retrains: list[str]
    comparisons: dict[str, Comparison]
    seconds: dict[str, float]

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.comparisons.values())

    def as_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "issue_times": self.issue_times,
            "price_issue_times": self.price_issue_times,
            "retrains": sorted(set(self.retrains)),
            "comparisons": {
                k: asdict(c) | {"passed": c.passed} for k, c in self.comparisons.items()
            },
            "seconds": self.seconds,
        }


def _truncated(inputs: CqrInputs, n: int) -> CqrInputs:
    return CqrInputs(
        inputs.times[:n],
        inputs.actual[:n],
        inputs.lo[:n],
        inputs.hi[:n],
        inputs.served[:n],
        {g: (labels[:n], count) for g, (labels, count) in inputs.groups.items()},
        inputs.mask_equals_common,
    )


def run_cycle_check(
    engine: Engine, cfg: AppConfig, region_id: str, n_issue: int = 48
) -> CycleCheck:
    t_start = time.perf_counter()
    secs: dict[str, float] = {}
    src = holdout_sources(engine, cfg, region_id)
    batch = joined_batch(src)
    levels = [int(lv) for lv in cfg.intervals.levels]
    keys = sorted({key for lv in levels for key in interval_quantiles(lv)})
    stored_q = joined_quantiles(src, keys, batch.origin_times)
    n = len(batch.origin_times)
    rows = np.arange(n - n_issue, n)
    times = batch.origin_times[rows]
    comps = {
        name: Comparison(name)
        for name in (POINT, "qr", "served", "known_y", *PRICE_PRODUCTS, "cqr")
    }

    # M1's price batch (the serving config's holdout source of each price product).
    price_ref: dict[str, tuple[pd.DatetimeIndex, np.ndarray]] = {}
    for product, model in PRICE_PRODUCTS.items():
        source = cfg.serving.sources[product]["holdout"]
        pb = read_stored_batch(cfg.data_path(cfg.paths.backtest_dir), source.batch_id, "price")
        price_ref[product] = (pb.origin_times, pb.forecasts[model])

    market = load_market_frame(engine, region_id)
    retrain_rows = stored_retrains(engine, region_id)
    store = ModelStore(cfg)
    H = batch.n_leads
    horizon = pd.Timedelta(minutes=5 * H)
    served_ref = np.isfinite(batch.forecasts[POINT])
    for name in DEMAND_BASELINES:
        served_ref &= np.isfinite(batch.forecasts[name])

    cycle_q = {k: np.full((n_issue, H), np.nan) for k in keys}
    cycle_served = np.zeros((n_issue, H), dtype=bool)
    cycle_known = np.full((n_issue, H), np.nan)
    retrains: list[str] = []
    t0 = time.perf_counter()
    for k, (i, t) in enumerate(zip(rows, times, strict=True)):
        cut = market[market["interval_end"] <= t]
        data = cycle_data(engine, cfg, region_id, cut, t + horizon)
        one = pd.DatetimeIndex([t])
        fc = forecast(cfg, data, store.serving(retrain_rows, one), one)
        retrains += fc.retrains
        comps[POINT].add(fc.point[0].astype(np.float64), batch.forecasts[POINT][i])
        for key in keys:
            comps["qr"].add(fc.quantiles[key][0].astype(np.float64), stored_q[key][i])
            cycle_q[key][k] = fc.quantiles[key][0].astype(np.float64)
        comps["served"].add(fc.served[0], served_ref[i])
        cycle_served[k] = fc.served[0]
        cycle_known[k] = fc.known_y[0]
        log.info("live.cycle_check.issue", issue=str(t), k=k + 1, of=n_issue)
    secs["forecasts"] = round(time.perf_counter() - t0, 1)

    # The price baselines over M1's last issue times (its batch ends a day before the holdout).
    t0 = time.perf_counter()
    region = cfg.region(region_id)
    with engine.connect() as conn:
        calendar = load_calendar_days(conn, region.holiday_subdiv)
    price_setup = ForecastSetup.from_config(cfg)
    ref_times = price_ref[next(iter(PRICE_PRODUCTS))][0]
    for product in PRICE_PRODUCTS:
        if not price_ref[product][0].equals(ref_times):
            comps[product].notes.append("M1's price batches differ in issue times")
    price_times = ref_times[-n_issue:]
    for t in price_times:
        cut = padded_market(market[market["interval_end"] <= t], t + horizon)
        ctx = build_context(cut, PRICE_COLUMN, region.local_tz, calendar)
        prices = price_baselines(cfg, ctx, price_setup, pd.DatetimeIndex([t]))
        k = int(ref_times.get_indexer(pd.DatetimeIndex([t]))[0])
        for product in PRICE_PRODUCTS:
            comps[product].add(prices[product][0].astype(np.float64), price_ref[product][1][k])
    secs["price"] = round(time.perf_counter() - t0, 1)

    # The known actuals, as the replay forms them from the stored batch.
    setup0 = cqr_setup(cfg, region_id, levels[0])
    lag = setup0.lag()
    cols = np.arange(H)
    j = rows[:, None] - lag[None, :]
    ref_known = np.where(j >= 0, batch.actual[np.maximum(j, 0), cols[None, :]], np.nan)
    comps["known_y"].add(cycle_known, ref_known)

    # CQR: replay the stored inputs to the issue time before the day, then step the day.
    hold_run = find_holdout_runs(engine, cfg, region_id).five[CQR_NAME]
    directory = cfg.data_root() / hold_run.directory
    t0 = time.perf_counter()
    # The replayed states go under the data root (the system disk may be small).
    scratch = cfg.data_root() / "live" / "tmp"
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        for level in levels:
            inputs = cqr_inputs(src, level)
            if not same_instants(inputs.times[n - n_issue :], times):
                comps["cqr"].notes.append(f"level {level}: the CQR inputs' issue times differ")
                continue
            setup = cqr_setup(cfg, region_id, level)
            state = Path(tmp) / f"state_{level}.npz"
            replay(_truncated(inputs, n - n_issue), setup, live_selection_retrains(cfg), state)
            driver = CqrDriver.load(state, setup)
            driver.use(WindowOrderStats(driver))
            lo_key, hi_key = interval_quantiles(level)
            lower, upper = [], []
            for k, t in enumerate(times):
                inp = StepInput(
                    t, cycle_q[lo_key][k], cycle_q[hi_key][k], cycle_served[k], cycle_known[k]
                )
                out = driver.step(inp)
                if out is None:
                    comps["cqr"].notes.append(f"level {level}: no bounds at {t}")
                    break
                lower.append(out[0])
                upper.append(out[1])
            else:
                for side, got in (("lo", lower), ("hi", upper)):
                    ref_t, ref_v = read_wide(directory / f"{CQR_NAME}__{side}{level}.parquet")
                    pos = ref_t.get_indexer(times)
                    if (pos < 0).any():
                        comps["cqr"].notes.append(f"level {level}: run 97 lacks issue times")
                        continue
                    comps["cqr"].add(np.stack(got).astype(np.float64), ref_v[pos])
            log.info("live.cycle_check.cqr", level=level)
    secs["cqr"] = round(time.perf_counter() - t0, 1)
    secs["total"] = round(time.perf_counter() - t_start, 1)
    return CycleCheck([str(t) for t in times], [str(t) for t in price_times], retrains, comps, secs)
