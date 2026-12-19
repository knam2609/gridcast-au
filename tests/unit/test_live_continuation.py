"""The continuation of the point and QR models (M7 plan §2.3; criterion O2).

On M2's synthetic walk-forward data: the live C fit equals the frozen walk-forward's C fit on
the main set's shared rows (records and forecasts, bit for bit); the QR fit reproduces that
point fit and writes its files where the batch keeps them; the O2 comparisons pass on the
stored values and fail on one changed bit, a moved NaN, other issue times, a changed record or
a changed model file; and the ERA5 gate refuses a cutoff it does not cover.
"""

from __future__ import annotations

import copy
import dataclasses
import gzip
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gridcast.config import AppConfig, GridConfig, load_config
from gridcast.evaluation.holdout import _normalise
from gridcast.forecasting import walkforward as wf
from gridcast.forecasting.ml_backtest import MAIN_VARIANTS
from gridcast.forecasting.origins import origin_positions
from gridcast.intervals.batch import wide
from gridcast.live import continuation as cont
from tests.unit.test_walkforward import SETUP, _builder, _nem_day, small_ml_config

RETRAIN = "2024-04-15"
FOLD_END = "2024-04-22"


def _cfg() -> AppConfig:
    grid = GridConfig(
        target_forms=["residual", "latest"],
        lightgbm_objective=["l2"],
        lightgbm_num_leaves=[7],
        ridge_alpha=[1.0],
    )
    return load_config().model_copy(
        update={"ml": small_ml_config().model_copy(update={"grid": grid})}
    )


def _fold() -> np.ndarray:
    builder = _builder()
    origins = origin_positions(builder.ctx, SETUP, _nem_day(RETRAIN))
    return origins[builder.ctx.times[origins] < _nem_day(FOLD_END)]


@cache
def _frozen() -> wf.WalkForwardResult:
    """M2's harness with A, C and D searched together, as the main set fitted them."""
    cfg = _cfg()
    spec = cont.point_spec(cfg)
    specs = [
        wf.ModelSpec(f"lgbm_{v}", v, "lightgbm", candidates=spec.candidates) for v in MAIN_VARIANTS
    ]
    return wf.run_walk_forward(_builder(), specs, _fold(), [_nem_day(RETRAIN)], cfg.ml)


@cache
def _live(model_root: Path | None = None) -> tuple[cont.PointRetrain, np.ndarray]:
    builder = _builder()
    point = cont.fit_point(
        builder,
        _cfg(),
        _nem_day(RETRAIN),
        model_root / "batch" if model_root else None,
        model_root,
    )
    for rec in point.records:
        rec.fold_origins = len(_fold())
    return point, cont.forecast_fold(builder, point, _fold())


def test_point_spec_is_the_frozen_grids_lgbm_c() -> None:
    cfg = _cfg()
    spec = cont.point_spec(cfg)
    assert (spec.name, spec.variant, spec.family) == ("lgbm_C", "C", "lightgbm")
    assert [c["target_form"] for c in spec.candidates] == ["residual", "latest"]


def test_live_point_fit_equals_the_frozen_walk_forward() -> None:
    frozen = _frozen()
    point, forecasts = _live()
    old = [_normalise(dataclasses.asdict(r)) for r in frozen.retrains["lgbm_C"]]
    new = [_normalise(dataclasses.asdict(r)) for r in point.records]
    assert new == old
    assert [r.fold_origins for r in point.records] == [
        r.fold_origins for r in frozen.retrains["lgbm_C"]
    ]
    got, want = forecasts, frozen.predictions["lgbm_C"]
    assert got.dtype == want.dtype == np.float32
    assert np.array_equal(got, want, equal_nan=True)
    assert np.isfinite(got).any()
    # The frozen mask: the rows A, C and D can all use, which here (D's weather is the
    # same as C's) are all of C's.
    assert point.rows_shared == frozen.usable_rows
    assert point.rows_variant >= point.rows_shared
    assert point.sample_rows == frozen.train_rows["C"]


def test_qr_reproduces_the_live_point_fit_and_keeps_its_files(tmp_path: Path) -> None:
    builder = _builder()
    cfg = _cfg()
    point, forecasts = _live()
    model_dir = tmp_path / "models" / "batch"
    qr = cont.fit_qr(builder, cfg, point, _fold(), forecasts, model_dir, tmp_path)
    assert qr.folds == [RETRAIN]
    assert np.array_equal(qr.point, forecasts, equal_nan=True)
    assert [f.point_chosen for f in qr.fits] == [r.chosen for r in point.records]
    assert [f.point_n_trees for f in qr.fits] == [r.params["n_trees"] for r in point.records]
    paths = [q.path for f in qr.fits for q in f.quantiles]
    assert len(paths) == len(cfg.ml.lead_bands) * len(qr.taus)
    assert all(p is not None and (tmp_path / p).is_file() for p in paths)
    assert all(p.startswith("models/batch/qr_lgbm_C/") for p in paths if p)

    # A reference that differs in one pair is the frozen loop's ReproductionError.
    bad = forecasts.copy()
    k = np.flatnonzero(np.isfinite(bad))[0]
    bad.flat[k] += 1.0
    with pytest.raises(cont.ReproductionError, match="differ"):
        cont.fit_qr(builder, cfg, point, _fold(), bad)


# --------------------------------------------------------------------------- O2 checks


def _times(n: int) -> pd.DatetimeIndex:
    return pd.date_range("2026-08-01 14:00", periods=n, freq="30min", tz="UTC")


def _stored(tmp_path: Path, values: np.ndarray, times: pd.DatetimeIndex) -> Path:
    directory = tmp_path / "backtests"
    directory.mkdir(exist_ok=True)
    wide(times, values).to_parquet(directory / "demand__lgbm_C__ref.parquet", index=False)
    return directory


def _model_files(tmp_path: Path, point: cont.PointRetrain, tag: str) -> list[dict]:
    """``point``'s records with a model file each (``tag`` in the content)."""
    out = []
    for rec in point.records:
        path = Path("models") / tag / f"{rec.retrain}_{rec.band}.txt.gz"
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(tmp_path / path, "wt") as fh:
            fh.write(f"tree {rec.band}")
        out.append(dataclasses.asdict(rec) | {"path": str(path)})
    return out


def test_point_check_passes_on_the_stored_outputs_and_names_each_difference(
    tmp_path: Path,
) -> None:
    point, forecasts = _live()
    point = copy.deepcopy(point)  # the paths are changed below
    times = _times(len(forecasts))
    stored_records = _model_files(tmp_path, point, "stored")
    new_paths = _model_files(tmp_path, point, "new")
    for rec, new in zip(point.records, new_paths, strict=True):
        rec.path = new["path"]
    # The stored batch also holds issue times outside the fold.
    before = np.full((3, forecasts.shape[1]), 7.0, np.float32)
    directory = _stored(
        tmp_path,
        np.concatenate([before, forecasts]),
        _times(len(forecasts) + 3).shift(-3),
    )
    check = cont.check_point(point, times, forecasts, "ref", stored_records, directory, tmp_path)
    assert check.passed, check.mismatches
    assert (check.fits, check.n_values) == (len(point.records), forecasts.size)
    assert (check.model_files, check.model_files_differing) == (len(point.records), [])

    one_bit = forecasts.copy()
    k = np.flatnonzero(np.isfinite(one_bit))[0]
    one_bit.flat[k] = np.nextafter(one_bit.flat[k], np.float32(np.inf))
    nan_moved = forecasts.copy()
    nan_moved.flat[k] = np.nan
    for new in (one_bit, nan_moved):
        check = cont.check_point(point, times, new, "ref", stored_records, directory, tmp_path)
        assert not check.passed and "1 of" in check.mismatches[0]

    check = cont.check_point(
        point, times.shift(1), forecasts, "ref", stored_records, directory, tmp_path
    )
    assert any("issue times" in m for m in check.mismatches)

    changed = [dict(r) for r in stored_records]
    changed[1]["candidates"] = [
        c | {"mae": c["mae"] * (1 + 1e-15)} for c in changed[1]["candidates"]
    ]
    check = cont.check_point(point, times, forecasts, "ref", changed, directory, tmp_path)
    assert check.mismatches == [
        f"fit records differ (4 stored, 4 new; bands ['{point.records[1].band}'])"
    ]

    with gzip.open(tmp_path / new_paths[2]["path"], "wt") as fh:
        fh.write("another tree")
    check = cont.check_point(point, times, forecasts, "ref", stored_records, directory, tmp_path)
    assert check.passed  # files are reported, not judged
    assert check.model_files_differing == [Path(stored_records[2]["path"]).name]


def test_check_dicts_carry_the_verdict() -> None:
    check = cont.ContinuityCheck("lgbm_C", "ref", "2026-08-01", 2, 4, 1, 0)
    assert check.as_dict()["passed"] is True
    check.mismatches.append("x")
    assert check.as_dict()["passed"] is False


# --------------------------------------------------------------------------- ERA5


def test_era5_gate_needs_every_site_past_the_cutoffs_hour(monkeypatch: pytest.MonkeyPatch) -> None:
    cutoff = pd.Timestamp("2026-10-31 13:55", tz="UTC")
    latest = {
        "a": pd.Timestamp("2026-10-31 14:00", tz="UTC"),
        "b": pd.Timestamp("2026-11-02 00:00", tz="UTC"),
    }
    monkeypatch.setattr(cont, "latest_era5", lambda engine, cfg: dict(latest))
    ok = cont.era5_coverage(None, None, cutoff)  # type: ignore[arg-type]
    assert ok["passed"] and ok["needed"] == "2026-10-31 14:00:00+00:00"
    latest["a"] = pd.Timestamp("2026-10-31 13:00", tz="UTC")
    short = cont.era5_coverage(None, None, cutoff)  # type: ignore[arg-type]
    assert not short["passed"] and short["sites_short"] == ["a"]
    latest["a"] = None  # type: ignore[assignment]
    assert cont.era5_coverage(None, None, cutoff)["sites_short"] == ["a"]  # type: ignore[arg-type]


def test_the_schedule_continues_quarterly_past_the_holdout() -> None:
    cfg = load_config()
    end = pd.Timestamp("2027-03-01", tz="UTC")
    labels = [cont.retrain_label(r) for r in cont.scheduled_retrains(cfg, end)]
    assert labels[-3:] == ["2026-08-01", "2026-11-01", "2027-02-01"]
