"""M7 step 5: the daily monitoring metrics (gridcast.live.metrics) and the monitor config."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from gridcast.anomalies.recipe import recipe_for
from gridcast.config import AppConfig, load_config
from gridcast.live import metrics as mx


def _day(s: str) -> pd.Timestamp:
    return pd.Timestamp(s)


def test_an_interval_belongs_to_the_nem_day_that_holds_it() -> None:
    ends = pd.DatetimeIndex(
        ["2026-10-01 14:00", "2026-10-01 14:05", "2026-10-02 13:55"], tz="UTC"
    )  # 00:00, 00:05 and 23:55 NEM
    assert list(mx.nem_day(ends)) == [_day("2026-10-01"), _day("2026-10-02"), _day("2026-10-02")]
    assert mx.day_start(_day("2026-10-02")) == pd.Timestamp("2026-10-01 14:00", tz="UTC")


def test_rolling_ratio_pools_days_and_needs_every_day() -> None:
    days = pd.DataFrame(
        {"num": [1.0, 3.0, 2.0, 8.0], "n": [1, 3, 4, 4]},
        index=pd.DatetimeIndex(["2026-10-01", "2026-10-02", "2026-10-03", "2026-10-05"]),
    )
    got = mx.rolling_ratio(days, 2)
    assert got.to_dict() == {_day("2026-10-02"): 1.0, _day("2026-10-03"): 5.0 / 7.0}
    assert mx.rolling_ratio(days.iloc[:0], 2).empty


def test_alert_days_count_scored_intervals_only() -> None:
    ends = pd.date_range("2026-09-30 14:05", periods=4, freq="5min", tz="UTC")
    got = mx.alert_days(ends, np.array([0.01, 0.010001, np.nan, 0.002]), 0.01)
    assert got.to_dict("index") == {_day("2026-10-01"): {"num": 2.0, "n": 3}}


def test_psi() -> None:
    ref = np.arange(1000.0)
    assert mx.psi(ref, ref, 10) == pytest.approx(0.0, abs=1e-3)
    # everything in the top bin: (1 - 0.1) ln(1 / 0.1) + nine empty bins at the floor
    want = 0.9 * np.log(10) + 9 * (mx.PSI_FLOOR - 0.1) * np.log(mx.PSI_FLOOR / 0.1)
    assert mx.psi(ref, np.full(50, 999.0), 10) == pytest.approx(want)
    with pytest.raises(ValueError, match="both sides"):
        mx.psi(ref, ref[:0], 10)


def test_the_season_wraps_around_the_year() -> None:
    days = np.array(["2024-12-20", "2025-01-10", "2025-02-20", "2025-07-01"], "datetime64[D]")
    assert mx.in_season(days, _day("2026-01-01"), 30).tolist() == [True, True, False, False]


def _values(first: str, n: int, value: float = 0.0) -> mx.DayValues:
    days = pd.date_range(first, periods=n, freq="D").repeat(24)
    wave = np.tile(np.arange(24.0), n)
    return mx.DayValues.of(pd.DatetimeIndex(days), wave + value)


def test_drift_compares_with_the_same_season_before_the_retrain() -> None:
    cfg = load_config()
    v = _values("2024-01-01", 800)
    day, retrain = _day("2026-02-20"), _day("2026-02-01")
    same = mx.drift_value(v, day, retrain, cfg)
    assert same is not None and same == pytest.approx(0.0, abs=1e-3)
    moved = v.value.copy()
    moved[v.day > np.datetime64("2026-01-23")] += 100  # the whole 28-day window
    drifted = mx.drift_value(mx.DayValues(v.day, moved), day, retrain, cfg)
    assert drifted is not None and drifted > max(cfg.live.monitor.drift.upper.values())
    # values after the retrain and outside the window never enter the reference
    late = v.value.copy()
    late[v.day > np.datetime64("2026-02-20")] = 1e9
    assert mx.drift_value(mx.DayValues(v.day, late), day, retrain, cfg) == same


def test_drift_needs_every_day_of_its_window() -> None:
    cfg = load_config()
    v = _values("2024-01-01", 800)
    gap = v.day != np.datetime64("2026-02-10")
    holed = mx.DayValues(v.day[gap], v.value[gap])
    assert mx.drift_value(holed, _day("2026-02-20"), _day("2026-02-01"), cfg) is None
    with pytest.raises(ValueError, match="time order"):
        mx.DayValues.of(pd.DatetimeIndex(["2026-01-02", "2026-01-01"]), np.zeros(2))


def test_the_config_has_a_limit_for_every_metric() -> None:
    cfg = load_config()
    mon = cfg.live.monitor
    assert set(mon.alert_rate.upper) == set(recipe_for(cfg, 2).detectors)
    assert set(mon.drift.upper) == set(mx.DRIFT_INPUTS)
    assert mon.issue_late_minutes == 10  # O4's budget
    assert mx.configured_limits(cfg)["accuracy"] == {"upper": mon.accuracy.upper}


def test_coverage_limits_must_be_ordered() -> None:
    data = load_config().model_dump()
    data["live"]["monitor"]["coverage"]["lower"] = 0.95
    with pytest.raises(ValidationError, match="must be ordered"):
        AppConfig.model_validate(data)
