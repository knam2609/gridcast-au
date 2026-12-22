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
    file_sha256,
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
    assert [p.name for p in store.directory.iterdir()] == ["gen_000001"]


def test_an_interrupted_save_leaves_every_level_at_the_previous_time(tmp_path: Path) -> None:
    """The levels are saved as one: mixed issue times would refuse every later cycle."""

    class Dies(FakeDriver):
        def save(self, path: Path) -> None:
            path.write_bytes(b"half of a sta")
            raise OSError("No space left on device")

    store = StateStore(tmp_path / "cqr", LEVELS)
    seeds = {lv: tmp_path / f"seed_{lv}.npz" for lv in LEVELS}
    for path in seeds.values():
        path.write_bytes(b"seed")
    store.seed(seeds)
    store.save(_drivers("2026-10-01 00:00"))

    def held() -> set[str]:
        return {store.path(lv).read_bytes().decode().partition(" at ")[2] for lv in LEVELS}

    broken = _drivers("2026-10-01 00:30")
    broken[80] = Dies(80, pd.Timestamp("2026-10-01 00:30", tz="UTC"))
    with pytest.raises(OSError, match="No space left"):
        store.save(broken)
    assert held() == {"2026-10-01 00:00:00+00:00"}
    # The next save is whole again, and nothing of the interrupted one stays.
    store.save(_drivers("2026-10-01 01:00"))
    assert held() == {"2026-10-01 01:00:00+00:00"}
    files = [p for p in store.directory.rglob("*") if p.is_file()]
    assert sorted(files) == sorted(store.path(lv) for lv in LEVELS)


def test_a_backfill_stopped_before_its_seed_is_seeded_on_resume(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "cqr", LEVELS)
    with pytest.raises(CycleRefused, match="holds no states"):
        store.path(50)
    seeds = {lv: tmp_path / f"seed_{lv}.npz" for lv in LEVELS}
    for lv, path in seeds.items():
        path.write_bytes(b"seed %d" % lv)
    recorded = {str(lv): file_sha256(p) for lv, p in seeds.items()}
    with pytest.raises(CycleRefused, match="not the ones the post runs recorded"):
        store.resume(seeds, recorded | {"80": "0" * 64})
    assert not store.exists()
    assert store.resume(seeds, recorded) is True
    assert store.path(80).read_bytes() == b"seed 80"
    assert store.resume(seeds, recorded) is False  # nothing to do once it holds states
