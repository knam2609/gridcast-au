"""The continuous CQR and v2 runs and their O2 checks (M7 plan §2.3).

O2's second half: "the continuous CQR and v2 runs equal the stored holdout outputs up to 30 Sep
2026 exactly". Both runs here are the ones the live worker continues, through the entry points
it uses, over the stored inputs up to the holdout's end:

* **CQR** (:func:`replay_cqr`): the incremental driver (:mod:`gridcast.live.cqr`), one level at
  a time, from the first CQR issue time (2022-10-31 14:00 UTC) over the joined inputs the
  frozen holdout run read (run 2's then ``holdout_main``'s point batch; step 2's then step
  6a's QR quantiles). The valid pairs are the actual and the *served* forecasts (LightGBM C
  and the three baselines), as live; the frozen run's nine-model mask is compared with it.
  The frozen order statistics serve the replay and the window provider the last
  ``handover`` issue times, after the state has been saved and loaded, as it will be live.
  The selection schedule runs through P (to ``live.period_end``), so outcomes after
  2026-08-01 count towards 2026-11-01 as they will live; a later retrain changes nothing
  before it. Each level's state at 30 Sep 2026 13:30 UTC is saved for the worker.
  Checked against run 86 (development bounds and selections, M3's fields) and run 97 (the
  holdout's bounds, and every selection with each candidate's score bit for bit).
* **v2** (:func:`run_v2`): the frozen detectors (recipe v2) over the market series to the
  holdout's end with the holdout's QR band, under the live split (every detector from the
  holdout's first day, no end). Checked against run 106 (M4's development part: intervals,
  month models, events) and run 108 (every interval's scores, p-values, window sizes, tiers
  and flags; the month models; the events, without M4's evidence, which the run does not
  compute).
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import Engine, text

from gridcast.anomalies.dev import forest_frame, interval_frame
from gridcast.anomalies.holdout import DEV_EVENT_COLUMNS, development_part
from gridcast.anomalies.inputs import check_band_actuals, load_market_series, split_band
from gridcast.anomalies.recipe import dev_split, recipe_for
from gridcast.anomalies.report import load_run
from gridcast.anomalies.reproduce import Check, frame_check, same_value
from gridcast.anomalies.run import Detection, Split, detect
from gridcast.anomalies.series import MarketSeries
from gridcast.config import AppConfig
from gridcast.evaluation.holdout import holdout_window, same_instants
from gridcast.forecasting.origins import ForecastSetup, nem_midnight_utc
from gridcast.intervals.batch import candidate_grid, interval_groups, selection_retrains
from gridcast.intervals.conformal import Selection, quantile_problem
from gridcast.intervals.cqr_batch import check_qr_batch
from gridcast.intervals.holdout import (
    SELECTION_FIELDS,
    Sources,
    joined_batch,
    joined_quantiles,
    qr_holdout_batch,
)
from gridcast.intervals.holdout_report import find_holdout_runs
from gridcast.intervals.inputs import StoredBatch, read_wide
from gridcast.intervals.qr_holdout import holdout_point_batch
from gridcast.intervals.quantile import interval_quantiles
from gridcast.intervals.report import HEADLINE, find_runs
from gridcast.live.continuation import LIVE_SET, ContinuationRefused, jsonable, live_batches
from gridcast.live.cqr import CqrDriver, CqrSetup, FrozenOrderStats, StepInput, WindowOrderStats
from gridcast.logs import get_logger

log = get_logger(__name__)

CQR_NAME = HEADLINE  # "cqr_lgbm_C": the served interval method
V2_NAME = "anomalies_v2"
SERVED = ("lgbm_C", "persistence", "daily_naive", "weekly_naive")
HANDOVER = 96  # issue times stepped with the window provider at the end of the replay


# --------------------------------------------------------------------------- CQR


def cqr_setup(cfg: AppConfig, region_id: str, level: int) -> CqrSetup:
    """One level's stream settings, from the frozen interval config."""
    setup = ForecastSetup.from_config(cfg)
    return CqrSetup(
        level=level,
        grid=candidate_grid(cfg),
        bands=tuple((int(b[0]), int(b[1])) for b in cfg.ml.lead_bands),
        selection_weeks=float(cfg.intervals.selection_weeks),
        issue_every_steps=setup.issue_every_steps,
        latency_steps=setup.latency_steps,
        n_leads=setup.horizon_steps,
        tz=cfg.region(region_id).local_tz,
        tod_block_starts=tuple(int(b) for b in cfg.intervals.tod_block_starts),
    )


def live_selection_retrains(cfg: AppConfig) -> list[pd.Timestamp]:
    """The frozen selection schedule (from ``intervals.first_issue``) continued through P."""
    return selection_retrains(cfg, nem_midnight_utc(str(cfg.live.period_end)))


def served_mask(batch: StoredBatch) -> np.ndarray:
    """``(n, H)``: the pairs whose served forecasts (C and the three baselines) exist."""
    out = np.ones(batch.actual.shape, dtype=bool)
    for model in SERVED:
        out &= np.isfinite(batch.forecasts[model])
    return out


def holdout_sources(engine: Engine, cfg: AppConfig, region_id: str) -> Sources:
    """The stored inputs of M3's holdout CQR run (step 6b)."""
    window = holdout_window(cfg)
    point = holdout_point_batch(engine, region_id, str(cfg.backtest.frozen_ml_config_hash))
    return Sources(
        cfg,
        region_id,
        cfg.data_path(cfg.paths.backtest_dir),
        cfg.intervals.source_batch,
        point.batch_id,
        window.holdout_start,
        window.holdout_end,
        check_qr_batch(engine, cfg).directory,
        qr_holdout_batch(engine, cfg, region_id, point.batch_id).directory,
    )


@dataclass(slots=True)
class CqrReplay:
    level: int
    times: pd.DatetimeIndex  # issue times with bounds (from the first selection)
    lower: np.ndarray  # (n, H) float32
    upper: np.ndarray
    selections: list[Selection]
    first_window_step: pd.Timestamp  # the first issue time the window provider served
    mask_equals_common: bool  # the served mask equals the frozen nine-model mask
    seconds: float


@dataclass(slots=True)
class CqrInputs:
    """One level's stream inputs: what the frozen run read, and the live valid pairs."""

    times: pd.DatetimeIndex
    actual: np.ndarray  # (n, H) float64: the actual of each pair (NaN: missing)
    lo: np.ndarray  # (n, H) the level's lower quantile forecasts, as stored
    hi: np.ndarray
    served: np.ndarray  # (n, H) bool: the served forecasts exist
    groups: dict[str, tuple[np.ndarray, int]]  # the frozen group labels per grouping
    mask_equals_common: bool  # actual & served == the frozen nine-model mask


def cqr_inputs(src: Sources, level: int) -> CqrInputs:
    """The joined inputs of M3's holdout CQR run (step 6b) for one level."""
    batch = joined_batch(src)
    lo_key, hi_key = interval_quantiles(level)
    q = joined_quantiles(src, [lo_key, hi_key], batch.origin_times)
    served = served_mask(batch)
    common = bool(np.array_equal(np.isfinite(batch.actual) & served, batch.common_mask()))
    return CqrInputs(
        batch.origin_times,
        batch.actual,
        q[lo_key],
        q[hi_key],
        served,
        interval_groups(src.cfg, src.region_id, batch),
        common,
    )


def replay(
    inputs: CqrInputs,
    setup: CqrSetup,
    retrains: list[pd.Timestamp],
    state_path: Path,
    handover: int = HANDOVER,
) -> CqrReplay:
    """The driver over ``inputs``: the frozen order statistics until the last ``handover``
    issue times, then (after a save and a load) the window provider; the state is saved at
    the end."""
    t0 = time.perf_counter()
    times, actual, lo, hi, served = (
        inputs.times,
        inputs.actual,
        inputs.lo,
        inputs.hi,
        inputs.served,
    )
    n, H = actual.shape
    if not 0 < handover < n:
        raise ValueError("the handover must leave issue times on both sides")
    problem = quantile_problem(
        times,
        setup.issue_every_steps,
        setup.latency_steps,
        actual,
        {setup.level: (lo, hi)},
        np.isfinite(actual) & served,
        inputs.groups,
    )
    lag = setup.lag()
    cols = np.arange(H)
    driver = CqrDriver(setup, times[0], retrains)
    driver.use(FrozenOrderStats(problem, setup))
    lower: list[np.ndarray] = []
    upper: list[np.ndarray] = []
    first_out: int | None = None
    switch = n - handover
    log.info("live.cqr.replay.start", level=setup.level, issue_times=n, handover=str(times[switch]))
    for i in range(n):
        if i == switch:
            del problem
            driver.save(state_path)
            selections = driver.selections
            driver = CqrDriver.load(state_path, setup)
            driver.selections = selections
            driver.use(WindowOrderStats(driver))
        j = i - lag
        known = np.where(j >= 0, actual[np.maximum(j, 0), cols], np.nan)
        out = driver.step(StepInput(times[i], lo[i], hi[i], served[i], known))
        if out is not None:
            if first_out is None:
                first_out = i
            lower.append(out[0])
            upper.append(out[1])
    driver.save(state_path)
    if first_out is None or len(lower) != n - first_out:
        raise ValueError("the replay's bounds do not run from its first selection to its end")
    seconds = round(time.perf_counter() - t0, 1)
    log.info("live.cqr.replay.done", level=setup.level, seconds=seconds)
    return CqrReplay(
        level=setup.level,
        times=times[first_out:],
        lower=np.stack(lower),
        upper=np.stack(upper),
        selections=list(driver.selections),
        first_window_step=times[switch],
        mask_equals_common=inputs.mask_equals_common,
        seconds=seconds,
    )


def replay_cqr(src: Sources, level: int, state_path: Path, handover: int = HANDOVER) -> CqrReplay:
    """One level's continuous CQR over M3's holdout inputs, through the driver."""
    cfg = src.cfg
    return replay(
        cqr_inputs(src, level),
        cqr_setup(cfg, src.region_id, level),
        live_selection_retrains(cfg),
        state_path,
        handover,
    )


@dataclass(slots=True)
class StreamCheck:
    """One reference run against the continuous run's part (O2)."""

    name: str
    reference_run: int
    reference_batch: str
    items: dict[str, int] = field(default_factory=dict)
    mismatches: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.mismatches

    def as_dict(self) -> dict[str, Any]:
        return asdict(self) | {"passed": self.passed}


def _bounds(
    check: StreamCheck,
    directory: Path,
    replay: CqrReplay,
    rows: np.ndarray,
) -> None:
    times = replay.times[rows]
    for side, values in (("lo", replay.lower), ("hi", replay.upper)):
        name = f"{CQR_NAME}__{side}{replay.level}.parquet"
        t, stored = read_wide(directory / name)
        new = values[rows].astype(np.float64)
        if not same_instants(t, times):
            check.mismatches.append(f"{name}: the issue times differ")
        elif not np.array_equal(stored, new, equal_nan=True):
            same = (stored == new) | (np.isnan(stored) & np.isnan(new))
            check.mismatches.append(f"{name}: {int((~same).sum()):,} bounds differ")
        check.items["bounds"] = check.items.get("bounds", 0) + int(new.size)


def _selection_key(s: Mapping[str, Any]) -> tuple[Any, ...]:
    return tuple(s[f] for f in SELECTION_FIELDS)


def check_cqr_development(
    replays: list[CqrReplay],
    run_id: int,
    batch: str,
    directory: Path,
    config: Mapping[str, Any],
    holdout_start: pd.Timestamp,
) -> StreamCheck:
    """The development part against run 86: bounds and selections (M3's fields)."""
    check = StreamCheck("cqr development", run_id, batch)
    for r in replays:
        _bounds(check, directory, r, np.asarray(r.times < holdout_start))
    stored = [_selection_key(s) for s in config.get("selections", [])]
    new = [
        _selection_key(asdict(s))
        for r in replays
        for s in r.selections
        if pd.Timestamp(s.retrain) < holdout_start
    ]
    order = {lv: k for k, lv in enumerate(sorted(r.level for r in replays))}
    new_sorted = sorted(new, key=lambda s: (pd.Timestamp(s[0]), order[s[1]], s[2]))
    stored_sorted = sorted(stored, key=lambda s: (pd.Timestamp(s[0]), order[s[1]], s[2]))
    check.items["selections"] = len(new)
    if new_sorted != stored_sorted:
        check.mismatches.append(f"selections differ ({len(stored)} stored, {len(new)} new)")
    return check


def check_cqr_holdout(
    replays: list[CqrReplay],
    run_id: int,
    batch: str,
    directory: Path,
    config: Mapping[str, Any],
    holdout_start: pd.Timestamp,
    holdout_end: pd.Timestamp,
) -> StreamCheck:
    """The holdout part against run 97: bounds, selections and every candidate's score."""
    check = StreamCheck("cqr holdout", run_id, batch)
    for r in replays:
        _bounds(check, directory, r, np.asarray(r.times >= holdout_start))
    stored = {
        (pd.Timestamp(s["retrain"]), int(s["level"]), s["band"]): s
        for s in config.get("selections", [])
    }
    new = {
        (pd.Timestamp(s.retrain), s.level, s.band): asdict(s)
        for r in replays
        for s in r.selections
        if pd.Timestamp(s.retrain) < holdout_end
    }
    check.items["selections"] = len(new)
    if stored.keys() != new.keys():
        check.mismatches.append(f"{len(stored)} stored selections, {len(new)} new")
        return check
    n_scores = differ = 0
    for key, s in stored.items():
        got = new[key]
        if _selection_key(s) != _selection_key(got):
            check.mismatches.append(f"selection {key}: {_selection_key(got)} != stored")
        if s["scores"].keys() != got["scores"].keys():
            check.mismatches.append(f"selection {key}: other candidates")
            continue
        for k, v in s["scores"].items():
            w = got["scores"][k]
            n_scores += 1
            # A score stored as null (NaN: the candidate was not eligible) must be NaN.
            v = np.nan if v is None else v
            differ += not (v == w or (np.isnan(v) and np.isnan(w)))
    check.items["selection scores"] = n_scores
    if differ:
        check.mismatches.append(f"{differ} of {n_scores} selection scores differ")
    return check


# --------------------------------------------------------------------------- v2


def live_split(cfg: AppConfig) -> Split:
    """Every detector from the holdout's first day, with no end (the live worker's split)."""
    start = cfg.backtest.holdout_start
    return Split("live", start, start, None)


@dataclass(slots=True)
class V2Run:
    detection: Detection
    series: MarketSeries
    seconds: float


def run_v2(engine: Engine, cfg: AppConfig, region_id: str, until: pd.Timestamp) -> V2Run:
    """The frozen v2 detectors over the market series to ``until`` (an interval end) with the
    QR band issued up to it, under :func:`live_split`."""
    t0 = time.perf_counter()
    series = load_market_series(engine, cfg, region_id, last_end=until)
    if series.ends[-1] != until:
        raise ValueError(f"the market series ends at {series.ends[-1]}, not at {until}")
    band, actual = split_band(cfg, "holdout")
    band = band.issued_until(until)
    check_band_actuals(band, actual[: len(band.issue_times)], series)
    det = detect(series, band, live_split(cfg), cfg.anomalies, recipe=recipe_for(cfg, 2))
    return V2Run(det, series, round(time.perf_counter() - t0, 1))


def _event_rows(det: Detection, ends: pd.DatetimeIndex) -> pd.DataFrame:
    rows = [
        {
            "first_interval_end": ends[e.first],
            "last_interval_end": ends[e.last],
            "peak_interval_end": ends[e.peak],
            "tier": e.tier,
            "detectors": list(e.detectors),
            "min_p": e.min_p,
            "categories": list(e.categories),
            "lines_only": e.lines_only,
        }
        for e in det.events
    ]
    return pd.DataFrame(rows, columns=list(DEV_EVENT_COLUMNS))


def _add(check: StreamCheck, c: Check) -> None:
    check.items[c.name] = c.items
    check.mismatches += [f"{c.name}: {d}" for d in c.differences]


def check_v2(engine: Engine, cfg: AppConfig, region_id: str, run: V2Run) -> list[StreamCheck]:
    """The run against run 106 (M4's development part) and run 108 (the holdout run)."""
    dev = load_run(engine, cfg, region_id, 2)
    dev_check = StreamCheck("v2 development", dev.run_id, dev.batch_id)
    for c in development_part(run.detection, run.series, dev_split(cfg), dev, cfg):
        _add(dev_check, c)

    hold = load_run(engine, cfg, region_id, 2, split="holdout")
    hold_check = StreamCheck("v2 holdout", hold.run_id, hold.batch_id)
    got = interval_frame(run.detection, live_split(cfg)).reset_index(drop=True)
    months = forest_frame(run.detection).reset_index(drop=True)
    _add(hold_check, frame_check("intervals", got, hold.intervals))
    _add(hold_check, frame_check("month models", months, hold.forests))
    _add(hold_check, core_events_check(_event_rows(run.detection, run.series.ends), hold.events))
    return [dev_check, hold_check]


def core_events_check(got: pd.DataFrame, stored: pd.DataFrame) -> Check:
    """M4's event comparison on the detector's own columns (not the explainer's evidence)."""
    columns = list(DEV_EVENT_COLUMNS)
    stored = stored[columns].reset_index(drop=True)
    if len(got) != len(stored):
        return Check("events", len(stored), (f"{len(got)} events != stored {len(stored)}",))
    diffs = []
    for c in columns:
        bad = [
            i
            for i, (a, b) in enumerate(zip(got[c], stored[c], strict=True))
            if not same_value(a, b)
        ]
        if bad:
            diffs.append(f"{c}: {len(bad)} events differ (first at event {bad[0]})")
    return Check("events", len(stored), tuple(diffs))


# --------------------------------------------------------------------------- the run


@dataclass(slots=True)
class StreamsOutcome:
    batch_id: str
    run_ids: list[int]
    checks: dict[str, dict[str, Any]]
    seconds: dict[str, float]
    label: str = "streams"

    @property
    def passed(self) -> bool:
        return all(c["passed"] for c in self.checks.values())


def _insert(
    engine: Engine,
    batch_id: str,
    name: str,
    kind: str,
    target: str,
    region_id: str,
    cfg: AppConfig,
    config: Mapping[str, Any],
    sha: str | None,
    artifact: str | None,
    passed: bool,
) -> int:
    window = holdout_window(cfg)
    with engine.begin() as conn:
        run_id = conn.execute(
            text(
                """
                INSERT INTO model_runs
                    (batch_id, model_name, model_kind, target, region_id, eval_start, eval_end,
                     holdout_start, config, git_sha, artifact_path, status, finished_at)
                VALUES (:batch, :name, :kind, :target, :region, NULL, :end, :holdout,
                        CAST(:config AS jsonb), :sha, :artifact, :status, now())
                RETURNING run_id
                """
            ),
            {
                "batch": batch_id,
                "name": name,
                "kind": kind,
                "target": target,
                "region": region_id,
                "end": window.holdout_end.to_pydatetime(),
                "holdout": window.holdout_start.to_pydatetime(),
                "config": json.dumps(jsonable(config), default=str, allow_nan=False),
                "sha": sha,
                "artifact": artifact,
                "status": "success" if passed else "failed",
            },
        ).scalar_one()
    return int(run_id)


def _jsonable_selection(s: Selection) -> dict[str, Any]:
    d = asdict(s)
    d["scores"] = {k: (v if np.isfinite(v) else None) for k, v in s.scores.items()}
    return d


def run_stream_continuity(
    engine: Engine, cfg: AppConfig, region_id: str, sha: str | None
) -> StreamsOutcome:
    """O2's stream half: CQR (each level in turn) and v2; stored in the live model batch."""
    rows = live_batches(engine, region_id)
    batches = {r["batch"] for r in rows}
    if len(batches) != 1:
        raise ContinuationRefused(
            "run `gridcast live-continuity` first: the stream checks join its live model batch"
        )
    if any(r["model_name"] in (CQR_NAME, V2_NAME) for r in rows):
        raise ContinuationRefused("the stream continuity is already stored")
    batch_id = batches.pop()
    window = holdout_window(cfg)
    src = holdout_sources(engine, cfg, region_id)
    state_dir = cfg.data_path(cfg.ml.model_dir) / batch_id / CQR_NAME
    state_dir.mkdir(parents=True, exist_ok=True)
    secs: dict[str, float] = {}

    replays = []
    for level in cfg.intervals.levels:
        r = replay_cqr(src, int(level), state_dir / f"state_{level}.npz")
        secs[f"cqr level {level}"] = r.seconds
        replays.append(r)
    dev_run = find_runs(engine, cfg, region_id)[CQR_NAME]
    hold_run = find_holdout_runs(engine, cfg, region_id).five[CQR_NAME]
    checks = {
        "cqr_development": check_cqr_development(
            replays,
            dev_run.run_id,
            dev_run.batch_id,
            cfg.data_root() / dev_run.directory,
            dev_run.config,
            window.holdout_start,
        ),
        "cqr_holdout": check_cqr_holdout(
            replays,
            hold_run.run_id,
            hold_run.batch_id,
            cfg.data_root() / hold_run.directory,
            hold_run.config,
            window.holdout_start,
            window.holdout_end,
        ),
    }
    masks = {r.level: r.mask_equals_common for r in replays}
    cqr_config = {
        "evaluation_set": LIVE_SET,
        "role": "continuity",
        "method": "cqr",
        "point_model": "lgbm_C",
        "levels": [r.level for r in replays],
        "served_models": list(SERVED),
        "served_mask_equals_common_mask": masks,
        "selection_retrains": [str(t) for t in live_selection_retrains(cfg)],
        "handover_issue_times": HANDOVER,
        "first_window_step": str(replays[0].first_window_step),
        "state_time": str(replays[0].times[-1]),
        "states": {r.level: f"state_{r.level}.npz" for r in replays},
        "selections": [_jsonable_selection(s) for r in replays for s in r.selections],
        "interval_config_hash": cfg.intervals.frozen_config_hash,
        "qr_config_hash": cfg.intervals.frozen_qr_config_hash,
        "frozen_commit": cfg.intervals.frozen_commit,
        "checks": {k: c.as_dict() for k, c in checks.items()},
    }
    cqr_ok = all(c.passed for c in checks.values())
    run_ids = [
        _insert(
            engine,
            batch_id,
            CQR_NAME,
            "interval",
            "demand",
            region_id,
            cfg,
            cqr_config,
            sha,
            str(state_dir.relative_to(cfg.data_root())),
            cqr_ok,
        )
    ]
    del replays

    v2 = run_v2(engine, cfg, region_id, window.holdout_end)
    secs["v2"] = v2.seconds
    v2_checks = check_v2(engine, cfg, region_id, v2)
    v2_config = {
        "evaluation_set": LIVE_SET,
        "role": "continuity",
        "recipe_version": 2,
        "split": "live",
        "frozen_anomaly_config_hash": cfg.anomalies_v2.frozen_config_hash,
        "until": str(window.holdout_end),
        "checks": {c.name.replace(" ", "_"): c.as_dict() for c in v2_checks},
    }
    run_ids.append(
        _insert(
            engine,
            batch_id,
            V2_NAME,
            "anomaly",
            "market",
            region_id,
            cfg,
            v2_config,
            sha,
            None,
            all(c.passed for c in v2_checks),
        )
    )
    all_checks = {k: c.as_dict() for k, c in checks.items()} | {
        c.name.replace(" ", "_"): c.as_dict() for c in v2_checks
    }
    return StreamsOutcome(batch_id, run_ids, all_checks, secs)
