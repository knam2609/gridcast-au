"""The incremental CQR driver equals the frozen run, bit for bit (M7 plan §2.1; O1, O2)."""

from __future__ import annotations

from dataclasses import asdict
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gridcast.intervals.conformal import (
    CandidateGrid,
    ConformalProblem,
    ConformalResult,
    known_lag,
    quantile_problem,
    run_conformal,
)
from gridcast.live.cqr import CqrDriver, CqrSetup, FrozenOrderStats, StepInput, WindowOrderStats
from tests.interval_fixtures import MEL, _groups, synthetic_point, synthetic_quantiles

GRID = CandidateGrid((0.25, 0.5), ("lead", "lead_tod"), (0.0, 0.05))
BANDS = ((1, 4), (5, 12))
BLOCKS = (0, 8, 16)
WEEKS = 0.25


@cache
def _data(level: int) -> tuple[pd.DatetimeIndex, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    times, y, point = synthetic_point(n_days=10, n_leads=12, seed=1)
    lo, hi = synthetic_quantiles(point)[level]
    rng = np.random.default_rng(7)
    # Served forecasts missing here and there (a model gap), besides the missing actuals.
    served = np.isfinite(point) & (rng.random(point.shape) > 0.02)
    lo = np.where(served, lo, np.nan)
    hi = np.where(served, hi, np.nan)
    return times, y, lo, hi, served


def _retrains(times: pd.DatetimeIndex) -> list[pd.Timestamp]:
    return [times[0] + pd.Timedelta(days=d) for d in (6, 8)]


def _problem(level: int) -> ConformalProblem:
    times, y, lo, hi, served = _data(level)
    valid = served & np.isfinite(y)
    return quantile_problem(
        times, 6, 0, y, {level: (lo, hi)}, valid, _groups(times, y.shape, BLOCKS)
    )


def _setup(level: int) -> CqrSetup:
    return CqrSetup(level, GRID, BANDS, WEEKS, 6, 0, 12, MEL, BLOCKS)


@cache
def _frozen(level: int) -> ConformalResult:
    times = _data(level)[0]
    return run_conformal(_problem(level), GRID, [level], _retrains(times), list(BANDS), WEEKS)


def _input(level: int, i: int) -> StepInput:
    times, y, lo, hi, served = _data(level)
    lag = known_lag(np.arange(1, 13), 6)
    j = i - lag
    known = np.where(j >= 0, y[np.maximum(j, 0), np.arange(12)], np.nan)
    return StepInput(times[i], lo[i], hi[i], served[i], known)


def _drive(
    level: int,
    provider: str,
    handover: int | None = None,
    tmp: Path | None = None,
    extra_retrain: bool = False,
) -> tuple[np.ndarray, np.ndarray, CqrDriver]:
    times = _data(level)[0]
    retrains = _retrains(times)
    if extra_retrain:
        retrains = [*retrains, times[-1] + pd.Timedelta(days=1)]  # its slice holds the last day
    d = CqrDriver(_setup(level), times[0], retrains)
    if provider == "frozen":
        d.use(FrozenOrderStats(_problem(level), _setup(level)))
    lower, upper = [], []
    for i in range(len(times)):
        if handover is not None and i == handover:
            assert tmp is not None
            d.save(tmp / "state.npz")
            selections = d.selections
            d = CqrDriver.load(tmp / "state.npz", _setup(level))
            d.selections = selections
            d.use(WindowOrderStats(d))
        out = d.step(_input(level, i))
        if out is not None:
            lower.append(out[0])
            upper.append(out[1])
    return np.array(lower), np.array(upper), d


def _same_selections(d: CqrDriver, res: ConformalResult) -> None:
    got = [asdict(s) for s in d.selections]
    want = [asdict(s) for s in res.selections]
    assert len(got) == len(want)
    for a, b in zip(got, want, strict=True):
        assert {k: a[k] for k in a if k != "scores"} == {k: b[k] for k in b if k != "scores"}
        assert a["scores"].keys() == b["scores"].keys()
        for k in a["scores"]:
            x, z = a["scores"][k], b["scores"][k]
            assert (np.isnan(x) and np.isnan(z)) or x == z


@pytest.mark.parametrize("level", [50, 95])
@pytest.mark.parametrize("provider", ["window", "frozen"])
def test_driver_equals_frozen_run(level: int, provider: str) -> None:
    res = _frozen(level)
    lower, upper, d = _drive(level, provider)
    np.testing.assert_array_equal(lower, res.lower[level])
    np.testing.assert_array_equal(upper, res.upper[level])
    assert d.crossed == res.crossed[level]
    _same_selections(d, res)


def test_handover_from_a_saved_replay_to_live_steps(tmp_path: Path) -> None:
    level = 80
    res = _frozen(level)
    n = len(_data(level)[0])
    lower, upper, d = _drive(level, "frozen", handover=n - 100, tmp=tmp_path)
    np.testing.assert_array_equal(lower, res.lower[level])
    np.testing.assert_array_equal(upper, res.upper[level])
    _same_selections(d, res)


def test_a_later_retrain_changes_nothing_before_it() -> None:
    level = 80
    res = _frozen(level)
    lower, upper, d = _drive(level, "window", extra_retrain=True)
    np.testing.assert_array_equal(lower, res.lower[level])
    np.testing.assert_array_equal(upper, res.upper[level])
    _same_selections(d, res)
    assert d.acc_cnt[-len(BANDS) :].sum() > 0  # outcomes already count towards it


def test_providers_agree_on_counts_and_ranks() -> None:
    level = 50
    times = _data(level)[0]
    d = CqrDriver(_setup(level), times[0], _retrains(times))
    frozen = FrozenOrderStats(_problem(level), _setup(level))
    window = WindowOrderStats(d)
    d.use(frozen)
    rng = np.random.default_rng(0)
    for i in range(len(times)):
        d.step(_input(level, i))
        if i % 37:
            continue
        for gi in range(2):
            labels = d.history.groups[gi, i % d.history.rows]
            for si in range(2):
                c_f = frozen.counts(si, gi, labels)
                np.testing.assert_array_equal(window.counts(si, gi, labels), c_f)
                k = rng.integers(0, 200, (len(d.windows), 3, 12))
                np.testing.assert_array_equal(
                    window.kth(si, gi, k, labels), frozen.kth(si, gi, k, labels)
                )


def test_refuses_an_out_of_order_issue_time() -> None:
    level = 50
    times = _data(level)[0]
    d = CqrDriver(_setup(level), times[0], _retrains(times))
    d.step(_input(level, 0))
    with pytest.raises(ValueError, match="expects issue time"):
        d.step(_input(level, 2))
