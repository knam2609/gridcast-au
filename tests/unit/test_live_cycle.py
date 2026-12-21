"""The live cycle's rows and CQR state files (M7 step 4c): no database."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gridcast.live.cycle import (
    POST_TABLES,
    CycleRefused,
    StateStore,
    _stage_rows,
    cycle_rows,
    step_drivers,
)
from gridcast.serving.sources import INTERVAL_COLUMNS
from tests.live_cycle_fixtures import FakeDriver, H, forecasts

LEVELS = (50, 80, 95)


def _drivers(at: str) -> dict[int, FakeDriver]:
    return {lv: FakeDriver(lv, pd.Timestamp(at, tz="UTC")) for lv in LEVELS}


def test_rows_hold_every_product_and_nested_bounds() -> None:
    fc = forecasts("2026-10-01 00:00", 2, missing=(1, 3))
    drivers = _drivers("2026-09-30 23:30")
    lower, upper, _ = step_drivers(drivers, fc, 0)
    rows = cycle_rows(fc, 0, lower, upper)
    assert set(rows.by_product) == {t.product for t in POST_TABLES}
    b = rows.by_product["demand_interval"]
    stacked = np.stack([b[c] for c in INTERVAL_COLUMNS])
    assert (np.diff(stacked, axis=0) >= 0).all()  # lo95 <= … <= hi95
    assert all(b[c].dtype == np.float32 for c in INTERVAL_COLUMNS)
    # A pair without C (so not served) is missing from the point and interval rows.
    lower, upper, _ = step_drivers(drivers, fc, 1)
    rows = cycle_rows(fc, 1, lower, upper)
    point = _stage_rows(rows.issue_time, rows.by_product["demand_point"])
    bounds = _stage_rows(rows.issue_time, rows.by_product["demand_interval"])
    quants = _stage_rows(rows.issue_time, rows.by_product["demand_quantiles"])
    assert list(point["horizon"]) == [1, 2, 3, 5, 6]
    assert list(bounds["horizon"]) == [1, 2, 3, 5, 6]
    assert len(quants["horizon"]) == H  # the quantiles do not depend on C


def test_drivers_are_stepped_only_at_the_next_issue_time() -> None:
    fc = forecasts("2026-10-01 01:00", 1)
    with pytest.raises(CycleRefused, match="the next issue"):
        step_drivers(_drivers("2026-09-30 23:30"), fc, 0)


def test_states_are_seeded_once_and_replaced_whole(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "cqr", LEVELS)
    seeds = {}
    for lv in LEVELS:
        seeds[lv] = tmp_path / f"seed_{lv}.npz"
        seeds[lv].write_bytes(b"seed")
    store.seed(seeds)
    with pytest.raises(CycleRefused, match="holds states"):
        store.seed(seeds)
    saved = store.save(_drivers("2026-10-01 00:00"))
    assert saved == {str(lv): "2026-10-01 00:00:00+00:00" for lv in LEVELS}
    assert all(store.path(lv).read_bytes().startswith(b"level") for lv in LEVELS)
    assert sorted(p.name for p in store.directory.iterdir()) == [f"state_{lv}.npz" for lv in LEVELS]
