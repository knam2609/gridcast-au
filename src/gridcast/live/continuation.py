"""The continuation of the point and QR models after the holdout (M7 plan §2.3; criterion O2).

The holdout's last retrain is 2026-08-01, so its models serve P's first month (October 2026);
the frozen quarterly schedule then retrains at 2026-11-01 and 2027-02-01. Before any of it is
published:

1. :func:`run_continuity` refits the 2026-08-01 retrain with the frozen recipe, LightGBM C
   first and then the six QR quantiles, and compares it with the stored holdout outputs: C's
   fit records and Aug–Sep 2026 forecasts with ``holdout_main``'s, the QR fit records and
   forecasts with run 92's, exactly (O2's first half). The model files are also compared
   byte for byte with the stored ones (reported only). If C does not reproduce, QR is not
   fitted.
2. :func:`run_retrain` fits a later retrain (2026-11-01 here, later ones by the worker) on the
   as-received layer, once the 2026-08-01 refit has passed, and once ERA5 covers its cutoff.

Both store into one live model batch: per retrain, a ``model_runs`` row for C (kind ``ml``)
and one for QR (kind ``interval``), with the fit records, the training rows the frozen mask
left (``rows_shared``) beside those C alone could use (``rows_variant``), and the model files
under ``models/<batch>/``. Rows are only ever added: a retrain is never refitted in place.

C is fitted as :func:`~gridcast.forecasting.walkforward.run_walk_forward` fits it at one
retrain, with the frozen functions in the same order, on the rows every variant of M2's main
set (A, C, D) can use; the other specs of the main set (A, D, ridge) are not fitted, since
nothing post-holdout serves them. QR is the frozen
:func:`~gridcast.intervals.quantile.run_qr_walk_forward`, with C's new records as its point
fits and C's forecasts as its fold reference.
"""

from __future__ import annotations

import gzip
import json
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import Engine, text

from gridcast.config import AppConfig
from gridcast.evaluation.holdout import (
    _holdout_origins,
    _normalise,
    holdout_window,
)
from gridcast.features.builder import FeatureBuilder
from gridcast.forecasting.ml_backtest import MAIN_VARIANTS, grid_specs, ml_config_hash
from gridcast.forecasting.origins import nem_midnight_utc, origin_positions
from gridcast.forecasting.walkforward import (
    BandedModel,
    ModelSpec,
    RetrainRecord,
    band_key,
    fit_key,
    fit_rows,
    grid_position,
    predict_origins,
    retrain_schedule,
    select_and_refit,
    shared_usable,
    train_origins,
    training_sample,
)
from gridcast.intervals.holdout import qr_holdout_batch
from gridcast.intervals.inputs import read_stored_model, read_wide
from gridcast.intervals.qr_batch import POINT_MODEL, RUN_NAME, VARIANT, qr_config_hash
from gridcast.intervals.qr_batch import sorted_by_key as sorted_quantiles
from gridcast.intervals.qr_holdout import CROSSED, _fit_view, holdout_point_batch
from gridcast.intervals.qr_holdout import _normalise as _normalise_qr
from gridcast.intervals.quantile import (
    QrResult,
    ReproductionError,
    crossed_pairs,
    point_fits,
    quantile_grid,
    quantile_levels,
    run_qr_walk_forward,
)
from gridcast.live.weather import latest_era5
from gridcast.logs import get_logger
from gridcast.models.baselines import DAY_STEPS
from gridcast.timeutils import NEM_TZ

log = get_logger(__name__)

LIVE_SET = "live_models"  # config->>'evaluation_set' of the live model batch's rows
TARGET = "demand"
CONTINUITY = "2026-08-01"  # the holdout's last retrain, refitted for O2


class ContinuationRefused(RuntimeError):
    """A precondition does not hold; nothing was fitted or stored."""


# --------------------------------------------------------------------------- fitting


@dataclass(slots=True)
class PointRetrain:
    """LightGBM C at one retrain: four lead bands, fitted as the frozen walk-forward fits them."""

    label: str  # NEM date
    retrain: pd.Timestamp  # UTC
    cutoff: pd.Timestamp  # UTC: the last known target
    records: list[RetrainRecord]
    model: BandedModel
    sample_rows: int  # rows of C's training sample (issue times x leads, subsampled)
    rows_variant: int  # rows C alone could use
    rows_shared: int  # rows every variant of the main set can use: the frozen mask
    seconds: float


def point_spec(cfg: AppConfig) -> ModelSpec:
    """The frozen grid's LightGBM C spec (M2's ``lgbm_C``)."""
    spec = next(
        s for s in grid_specs(MAIN_VARIANTS, cfg) if s.variant == VARIANT and s.family == "lightgbm"
    )
    if spec.name != POINT_MODEL:
        raise ValueError(f"the frozen C spec is named {spec.name}, not {POINT_MODEL}")
    return spec


def retrain_label(retrain: pd.Timestamp) -> str:
    return retrain.tz_convert(NEM_TZ).strftime("%Y-%m-%d")


def fit_point(
    builder: FeatureBuilder,
    cfg: AppConfig,
    retrain: pd.Timestamp,
    model_dir: Path | None = None,
    data_root: Path | None = None,
) -> PointRetrain:
    """LightGBM C at ``retrain``: :func:`run_walk_forward`'s fit, for this spec and retrain."""
    t0 = time.perf_counter()
    ctx, setup, ml = builder.ctx, builder.setup, cfg.ml
    spec = point_spec(cfg)
    cutoff = grid_position(builder, retrain) - setup.latency_steps
    es_steps = ml.early_stopping_weeks * 7 * DAY_STEPS
    origins = train_origins(builder, cutoff)
    samples = {
        v: training_sample(builder, v, origins, ml.sample_every_steps) for v in MAIN_VARIANTS
    }
    usable = shared_usable(list(samples.values()))
    sample = samples[VARIANT]
    del samples
    label = retrain_label(retrain)
    rows, es_train, es_valid = fit_rows(sample, usable, cutoff, es_steps)
    horizons = sample.horizons[rows]
    fitted = BandedModel()
    records: list[RetrainRecord] = []
    for band in ml.lead_bands:
        bkey = band_key(band)
        in_band = (horizons >= band[0]) & (horizons <= band[1])
        X, actual = sample.X[rows[in_band]], sample.actual[rows[in_band]]
        model, record = select_and_refit(
            spec,
            sample.columns,
            X,
            actual,
            es_train[in_band],
            es_valid[in_band],
            fit_key(label, bkey),
            ml,
        )
        record.retrain, record.band = label, bkey
        record.cutoff = str(ctx.times[cutoff])
        if model_dir is not None:
            written = model.save(model_dir / spec.name / f"{label}_{bkey}")
            record.path = str(written.relative_to(data_root) if data_root else written)
        records.append(record)
        fitted.bands[band] = model
        log.info("live.fit_point", retrain=label, band=bkey, chosen=record.chosen)
        del X, actual
    return PointRetrain(
        label=label,
        retrain=retrain,
        cutoff=pd.Timestamp(ctx.times[cutoff]),
        records=records,
        model=fitted,
        sample_rows=len(sample.X),
        rows_variant=int(sample.usable.sum()),
        rows_shared=int(usable.sum()),
        seconds=round(time.perf_counter() - t0, 1),
    )


def forecast_fold(builder: FeatureBuilder, point: PointRetrain, fold: np.ndarray) -> np.ndarray:
    """C's ``(len(fold), H)`` float32 forecasts of the issue times at ``fold``."""
    return predict_origins(builder, VARIANT, fold, {POINT_MODEL: point.model})[POINT_MODEL]


def fit_qr(
    builder: FeatureBuilder,
    cfg: AppConfig,
    point: PointRetrain,
    fold: np.ndarray,
    reference: np.ndarray,
    model_dir: Path | None = None,
    data_root: Path | None = None,
) -> QrResult:
    """The frozen QR walk-forward at ``point``'s retrain; its point refit must equal C's
    forecasts of ``fold`` (``reference``), or it raises :class:`ReproductionError`."""
    return run_qr_walk_forward(
        builder,
        fold,
        [point.retrain],
        cfg.ml,
        point_fits([asdict(r) for r in point.records]),
        quantile_levels(cfg.intervals.levels),
        quantile_grid(cfg.ml),
        variant=VARIANT,
        group=MAIN_VARIANTS,
        reference=reference,
        model_dir=model_dir / RUN_NAME if model_dir is not None else None,
        data_root=data_root,
    )


# --------------------------------------------------------------------------- O2 checks


@dataclass(slots=True)
class ContinuityCheck:
    """One model's 2026-08-01 refit against the stored holdout outputs (O2)."""

    model: str
    reference_batch: str
    retrain: str
    issue_times: int
    n_values: int  # forecast values compared (NaN included)
    fits: int  # band records compared
    model_files: int  # files compared byte for byte (reported only)
    model_files_differing: list[str] = field(default_factory=list)
    mismatches: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.mismatches

    def as_dict(self) -> dict[str, Any]:
        return asdict(self) | {"passed": self.passed}


def _same(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a == b) | (np.isnan(a) & np.isnan(b))


def _compare_values(
    check: ContinuityCheck,
    name: str,
    stored_times: pd.DatetimeIndex,
    stored: np.ndarray,
    times: pd.DatetimeIndex,
    new: np.ndarray,
) -> None:
    sel = np.asarray((stored_times >= times[0]) & (stored_times <= times[-1]))
    if int(sel.sum()) != len(times) or not bool((stored_times[sel] == times).all()):
        check.mismatches.append(f"{name}: the stored issue times differ from the fold's")
        return
    old = stored[sel].astype(np.float64)
    got = new.astype(np.float64)
    check.n_values += int(got.size)
    same = _same(old, got)
    if not same.all():
        gap = np.nanmax(np.abs(old - got))
        check.mismatches.append(
            f"{name}: {int((~same).sum()):,} of {same.size:,} values differ (max |diff| {gap:.6g})"
        )


def _compare_files(
    check: ContinuityCheck, data_root: Path, pairs: Sequence[tuple[str | None, str | None]]
) -> None:
    for stored, new in pairs:
        if stored is None or new is None:
            check.model_files_differing.append(f"{stored or new}: no file to compare")
            continue
        check.model_files += 1
        a, b = data_root / stored, data_root / new
        with gzip.open(a, "rb") as fa, gzip.open(b, "rb") as fb:
            if fa.read() != fb.read():
                check.model_files_differing.append(Path(stored).name)


def check_point(
    point: PointRetrain,
    times: pd.DatetimeIndex,
    forecasts: np.ndarray,
    holdout_batch: str,
    stored_records: Sequence[Mapping[str, Any]],
    backtest_dir: Path,
    data_root: Path,
) -> ContinuityCheck:
    """C's refit against ``holdout_main``: fit records (M2's fields) and fold forecasts."""
    check = ContinuityCheck(POINT_MODEL, holdout_batch, point.label, len(times), 0, 0, 0)
    old = [r for r in stored_records if r["retrain"] == point.label]
    new = [asdict(r) for r in point.records]
    check.fits = len(new)
    if [_normalise(r) for r in old] != [_normalise(r) for r in new]:
        bands = [
            n["band"] for o, n in zip(old, new, strict=False) if _normalise(o) != _normalise(n)
        ]
        check.mismatches.append(
            f"fit records differ ({len(old)} stored, {len(new)} new; bands {bands})"
        )
    stored_times, stored = read_stored_model(backtest_dir, holdout_batch, POINT_MODEL)
    _compare_values(check, POINT_MODEL, stored_times, stored, times, forecasts)
    by_band = {r["band"]: r.get("path") for r in old}
    _compare_files(check, data_root, [(by_band.get(r.band), r.path) for r in point.records])
    return check


def check_qr(
    result: QrResult,
    label: str,
    times: pd.DatetimeIndex,
    qr_batch: str,
    qr_config: Mapping[str, Any],
    qr_directory: Path,
    data_root: Path,
) -> ContinuityCheck:
    """QR's refit against run 92: fit records (M3's fields), sorted quantiles, crossings."""
    check = ContinuityCheck(RUN_NAME, qr_batch, label, len(times), 0, 0, 0)
    old = [f for f in qr_config.get("fits", []) if f.get("retrain") == label]
    new = [asdict(f) for f in result.fits]
    check.fits = len(new)
    if len(old) != len(new):
        check.mismatches.append(f"{len(new)} band records; run 92 stored {len(old)}")
    for want, got in zip(old, new, strict=False):
        if _normalise_qr(_fit_view(want)) != _normalise_qr(_fit_view(got)):
            check.mismatches.append(f"fit record {got['band']} differs")
    for key, values in sorted_quantiles(result).items():
        t, stored = read_wide(qr_directory / f"{RUN_NAME}__{key}.parquet")
        _compare_values(check, key, t, stored, times, values)
    _, crossed = crossed_pairs(result.quantiles)
    t, stored = read_wide(qr_directory / f"{RUN_NAME}__{CROSSED}.parquet")
    _compare_values(check, CROSSED, t, stored, times, crossed.astype(np.float64))
    files = []
    for want, got in zip(old, new, strict=False):
        for qw, qg in zip(want["quantiles"], got["quantiles"], strict=False):
            files.append((qw.get("path"), qg.get("path")))
    _compare_files(check, data_root, files)
    return check


# --------------------------------------------------------------------------- storage


def live_batches(engine: Engine, region_id: str) -> list[dict[str, Any]]:
    """Every row of the live model batch, oldest first."""
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                """
                SELECT run_id, batch_id::text AS batch, model_name, model_kind, status, config,
                       artifact_path
                FROM model_runs
                WHERE region_id = :r AND config->>'evaluation_set' = :es
                ORDER BY run_id
                """
            ),
            {"r": region_id, "es": LIVE_SET},
        ).all()
    return [dict(r._mapping) for r in rows]


def jsonable(value: Any) -> Any:
    """``value`` with NaN and infinite floats as None (``jsonb`` has no NaN)."""
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, Mapping):
        return {k: jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [jsonable(v) for v in value]
    return value


def _insert(
    engine: Engine,
    batch_id: str,
    name: str,
    kind: str,
    region_id: str,
    holdout_start: pd.Timestamp,
    retrain: pd.Timestamp,
    config: Mapping[str, Any],
    sha: str | None,
    artifact: str | None,
    passed: bool,
) -> int:
    with engine.begin() as conn:
        run_id = conn.execute(
            text(
                """
                INSERT INTO model_runs
                    (batch_id, model_name, model_kind, target, region_id, eval_start, eval_end,
                     holdout_start, config, git_sha, artifact_path, status, finished_at)
                VALUES (:batch, :name, :kind, :target, :region, :start, NULL, :holdout,
                        CAST(:config AS jsonb), :sha, :artifact, :status, now())
                RETURNING run_id
                """
            ),
            {
                "batch": batch_id,
                "name": name,
                "kind": kind,
                "target": TARGET,
                "region": region_id,
                "start": retrain.to_pydatetime(),
                "holdout": holdout_start.to_pydatetime(),
                "config": json.dumps(jsonable(config), default=str, allow_nan=False),
                "sha": sha,
                "artifact": artifact,
                "status": "success" if passed else "failed",
            },
        ).scalar_one()
    return int(run_id)


def _common_config(cfg: AppConfig, point: PointRetrain, role: str) -> dict[str, Any]:
    return {
        "evaluation_set": LIVE_SET,
        "role": role,
        "retrain": point.label,
        "cutoff": str(point.cutoff),
        "variant": VARIANT,
        "training_group": list(MAIN_VARIANTS),
        "ml_config_hash": ml_config_hash(cfg),
        "frozen_ml_config_hash": cfg.backtest.frozen_ml_config_hash,
        "qr_config_hash": qr_config_hash(cfg),
        "frozen_qr_config_hash": cfg.intervals.frozen_qr_config_hash,
        "frozen_commit": cfg.intervals.frozen_commit,
        "sample_rows": point.sample_rows,
        "rows_variant": point.rows_variant,
        "rows_shared": point.rows_shared,
    }


def store_retrain(
    engine: Engine,
    cfg: AppConfig,
    region_id: str,
    batch_id: str,
    point: PointRetrain,
    qr: QrResult | None,
    role: str,
    checks: Mapping[str, ContinuityCheck | Mapping[str, Any]],
    extra: Mapping[str, Any],
    sha: str | None,
) -> list[int]:
    """One row for C and, if fitted, one for QR. Each row holds every check; its status is
    ``failed`` if a check of its own model (key prefix ``point`` or ``qr``) failed."""
    holdout_start = nem_midnight_utc(str(cfg.backtest.holdout_start))
    models = cfg.ml.model_dir
    base = _common_config(cfg, point, role) | dict(extra)

    def as_dict(c: ContinuityCheck | Mapping[str, Any]) -> dict[str, Any]:
        return c.as_dict() if isinstance(c, ContinuityCheck) else dict(c)

    def passed(c: ContinuityCheck | Mapping[str, Any]) -> bool:
        return bool(as_dict(c)["passed"])

    every = {k: as_dict(c) for k, c in checks.items()}
    out = []
    out.append(
        _insert(
            engine,
            batch_id,
            POINT_MODEL,
            "ml",
            region_id,
            holdout_start,
            point.retrain,
            base
            | {
                "model_params": {"retrains": [asdict(r) for r in point.records]},
                "fit_seconds": point.seconds,
                "checks": every,
            },
            sha,
            f"{models}/{batch_id}/{POINT_MODEL}",
            all(passed(c) for k, c in every.items() if k.startswith("point")),
        )
    )
    if qr is not None:
        out.append(
            _insert(
                engine,
                batch_id,
                RUN_NAME,
                "interval",
                region_id,
                holdout_start,
                point.retrain,
                base
                | {
                    "point_model": POINT_MODEL,
                    "taus": list(qr.taus),
                    "fits": [asdict(f) for f in qr.fits],
                    "checks": every,
                },
                sha,
                f"{models}/{batch_id}/{RUN_NAME}",
                all(passed(c) for k, c in every.items() if k.startswith("qr")),
            )
        )
    return out


# --------------------------------------------------------------------------- the runs


@dataclass(slots=True)
class RetrainOutcome:
    batch_id: str
    label: str
    run_ids: list[int]
    checks: dict[str, dict[str, Any]]
    seconds: dict[str, float]

    @property
    def passed(self) -> bool:
        return all(c["passed"] for c in self.checks.values())


def run_continuity(
    engine: Engine,
    cfg: AppConfig,
    region_id: str,
    builder: FeatureBuilder,
    sha: str | None,
) -> RetrainOutcome:
    """O2's model half: refit 2026-08-01 (C, then QR if C reproduces), check, store."""
    if live_batches(engine, region_id):
        raise ContinuationRefused(
            "a live model batch is already stored: the 2026-08-01 refit runs once"
        )
    window = holdout_window(cfg)
    if retrain_label(window.retrains[-1]) != CONTINUITY:
        raise ContinuationRefused(
            f"the holdout's last retrain is {retrain_label(window.retrains[-1])}, not {CONTINUITY}"
        )
    holdout_point = holdout_point_batch(engine, region_id, str(cfg.backtest.frozen_ml_config_hash))
    qr_hold = qr_holdout_batch(engine, cfg, region_id, holdout_point.batch_id)
    retrain = window.retrains[-1]
    origins = _holdout_origins(builder, window)
    times = pd.DatetimeIndex(builder.ctx.times[origins])
    fold = origins[np.asarray(times >= retrain)]
    fold_times = pd.DatetimeIndex(builder.ctx.times[fold])
    batch_id = str(uuid.uuid4())
    data_root = cfg.data_root()
    model_dir = cfg.data_path(cfg.ml.model_dir) / batch_id
    secs: dict[str, float] = {}
    log.info("live.continuity.start", batch=batch_id, issue_times=len(fold))

    point = fit_point(builder, cfg, retrain, model_dir, data_root)
    secs["point fit"] = point.seconds
    for rec in point.records:
        rec.fold_origins = len(fold)  # as run_walk_forward records it (not compared)
    t = time.perf_counter()
    forecasts = forecast_fold(builder, point, fold)
    secs["point forecast"] = round(time.perf_counter() - t, 1)
    c_check = check_point(
        point,
        fold_times,
        forecasts,
        holdout_point.batch_id,
        holdout_point.records,
        cfg.data_path(cfg.paths.backtest_dir),
        data_root,
    )
    log.info("live.continuity.point", passed=c_check.passed, mismatches=c_check.mismatches)
    checks: dict[str, ContinuityCheck | Mapping[str, Any]] = {"point_o2": c_check}
    qr: QrResult | None = None
    if c_check.passed:
        t = time.perf_counter()
        try:
            qr = fit_qr(builder, cfg, point, fold, forecasts, model_dir, data_root)
        except ReproductionError as exc:
            checks["qr_o2"] = {"passed": False, "mismatches": [str(exc)]}
        secs["qr fit"] = round(time.perf_counter() - t, 1)
        if qr is not None:
            q_check = check_qr(
                qr,
                point.label,
                fold_times,
                qr_hold.batch_id,
                qr_hold.config,
                qr_hold.directory,
                data_root,
            )
            checks["qr_o2"] = q_check
            log.info("live.continuity.qr", passed=q_check.passed, mismatches=q_check.mismatches)
    else:
        checks["qr_o2"] = {"passed": False, "mismatches": ["not fitted: C did not reproduce"]}
    extra = {
        "holdout_point_batch": holdout_point.batch_id,
        "qr_holdout_batch": qr_hold.batch_id,
        "fold_issue_times": len(fold),
        "fold_first": str(fold_times[0]),
        "fold_last": str(fold_times[-1]),
    }
    run_ids = store_retrain(
        engine, cfg, region_id, batch_id, point, qr, "continuity", checks, extra, sha
    )
    return RetrainOutcome(
        batch_id,
        point.label,
        run_ids,
        {
            k: (c.as_dict() if isinstance(c, ContinuityCheck) else dict(c))
            for k, c in checks.items()
        },
        secs,
    )


def continuity_batch(engine: Engine, region_id: str) -> tuple[str, list[dict[str, Any]]]:
    """The live model batch, refused unless its 2026-08-01 refit passed for C and QR."""
    rows = live_batches(engine, region_id)
    if not rows:
        raise ContinuationRefused("no live model batch: run `gridcast live-continuity` first")
    batches = {r["batch"] for r in rows}
    if len(batches) != 1:
        raise ContinuationRefused(f"{len(batches)} live model batches are stored")
    models = (POINT_MODEL, RUN_NAME)
    first = [
        r for r in rows if r["config"].get("role") == "continuity" and r["model_name"] in models
    ]
    names = {r["model_name"] for r in first}
    if names != {POINT_MODEL, RUN_NAME} or any(r["status"] != "success" for r in first):
        raise ContinuationRefused("the 2026-08-01 refit did not pass O2 for C and QR")
    return batches.pop(), rows


def era5_coverage(engine: Engine, cfg: AppConfig, until: pd.Timestamp) -> dict[str, Any]:
    """Whether ERA5 covers ``until`` (rounded up to the hour) at every weather site."""
    latest = latest_era5(engine, cfg)
    need = until.ceil("h")
    short = sorted(s for s, t in latest.items() if t is None or t < need)
    present = [t for t in latest.values() if t is not None]
    return {
        "needed": str(need),
        "earliest_latest": str(min(present)) if present else None,
        "sites_short": short,
        "passed": not short,
    }


def scheduled_retrains(cfg: AppConfig, end: pd.Timestamp) -> list[pd.Timestamp]:
    """The frozen quarterly schedule, from ``ml.first_issue``, strictly before ``end``."""
    return retrain_schedule(cfg.ml.first_issue, end, cfg.ml.retrain_every_months)


def run_retrain(
    engine: Engine,
    cfg: AppConfig,
    region_id: str,
    builder: FeatureBuilder,
    day: str,
    sha: str | None,
    check_days: int = 1,
) -> RetrainOutcome:
    """Fit the scheduled retrain of NEM day ``day`` (C, then QR) and add it to the batch.

    QR's point refit is checked, as the frozen walk-forward checks it, against C's
    forecasts of the retrain's first ``check_days`` NEM days of issue times; those
    forecasts are compared, not stored.
    """
    batch_id, rows = continuity_batch(engine, region_id)
    retrain = nem_midnight_utc(day)
    if retrain not in scheduled_retrains(cfg, retrain + pd.Timedelta(days=1)):
        raise ContinuationRefused(f"{day} is not on the frozen retrain schedule")
    if retrain <= holdout_window(cfg).retrains[-1]:
        raise ContinuationRefused(f"{day} is not after the holdout's last retrain")
    if any(r["config"].get("retrain") == day for r in rows):
        raise ContinuationRefused(f"the {day} retrain is already stored")
    previous = retrain_label(scheduled_retrains(cfg, retrain)[-1])
    stored_previous = {
        r["model_name"]
        for r in rows
        if r["config"].get("retrain") == previous and r["status"] == "success"
    }
    if stored_previous != {POINT_MODEL, RUN_NAME}:
        raise ContinuationRefused(f"the previous retrain, {previous}, is not stored for C and QR")
    cutoff = pd.Timestamp(
        builder.ctx.times[grid_position(builder, retrain) - builder.setup.latency_steps]
    )
    era5 = era5_coverage(engine, cfg, cutoff)
    if not era5["passed"]:
        raise ContinuationRefused(
            f"ERA5 does not cover the cutoff {cutoff} (needs {era5['needed']}; "
            f"short at {', '.join(era5['sites_short'])})"
        )
    end = retrain + pd.Timedelta(days=check_days)
    fold = origin_positions(builder.ctx, builder.setup, retrain)
    fold = fold[np.asarray(builder.ctx.times[fold] < end)]
    expected = check_days * DAY_STEPS // builder.setup.issue_every_steps
    if len(fold) != expected:
        raise ContinuationRefused(
            f"{len(fold)} of {expected} issue times of the check days have a full horizon"
        )
    data_root = cfg.data_root()
    model_dir = cfg.data_path(cfg.ml.model_dir) / batch_id
    secs: dict[str, float] = {}
    log.info("live.retrain.start", batch=batch_id, retrain=day, cutoff=str(cutoff))

    point = fit_point(builder, cfg, retrain, model_dir, data_root)
    secs["point fit"] = point.seconds
    forecasts = forecast_fold(builder, point, fold)
    checks: dict[str, ContinuityCheck | Mapping[str, Any]] = {}
    qr: QrResult | None = None
    t = time.perf_counter()
    try:
        qr = fit_qr(builder, cfg, point, fold, forecasts, model_dir, data_root)
        checks["qr_point_refit"] = {"issue_times": len(fold), "passed": True}
    except ReproductionError as exc:
        checks["qr_point_refit"] = {"issue_times": len(fold), "passed": False, "detail": str(exc)}
    secs["qr fit"] = round(time.perf_counter() - t, 1)
    extra = {"era5": era5, "check_issue_times": len(fold)}
    run_ids = store_retrain(
        engine, cfg, region_id, batch_id, point, qr, "scheduled", checks, extra, sha
    )
    return RetrainOutcome(
        batch_id,
        point.label,
        run_ids,
        {
            k: (c.as_dict() if isinstance(c, ContinuityCheck) else dict(c))
            for k, c in checks.items()
        },
        secs,
    )
