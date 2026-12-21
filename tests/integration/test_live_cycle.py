"""The live cycle's publishing (M7 step 4c) with stand-in drivers on the test database."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from sqlalchemy import Engine, text

from gridcast.config import load_config
from gridcast.database.load import ensure_regions
from gridcast.live import cycle as cycle_mod
from gridcast.live.cycle import (
    CycleRefused,
    StateStore,
    catch_up,
    create_post_runs,
    find_post_runs,
    last_published,
    publish,
)
from tests.live_cycle_fixtures import FakeDriver, H, forecasts

pytestmark = pytest.mark.integration

LEVELS = (50, 80, 95)


@pytest.fixture
def runs(db: Engine) -> dict[str, int]:
    cfg = load_config()
    with db.begin() as conn:
        ensure_regions(conn, cfg)
    return create_post_runs(db, cfg, "VIC1", "abc1234", {"live_batch": "test"})


def _store(tmp_path: Path) -> StateStore:
    """A seeded store (the backfill seeds it from step 3's replay states)."""
    store = StateStore(tmp_path / "cqr", LEVELS)
    seeds = {}
    for lv in LEVELS:
        seeds[lv] = tmp_path / f"seed_{lv}.npz"
        seeds[lv].write_bytes(b"seed")
    store.seed(seeds)
    return store


def _publish(db: Engine, runs: dict[str, int], store: StateStore, drivers, fc):  # type: ignore[no-untyped-def]
    return publish(
        db,
        "VIC1",
        runs,
        store,
        drivers,
        fc,
        kind="backfill",
        sha="abc1234",
        market_last=fc.times[-1],
        inputs=[{"gfs": "test"}] * len(fc.times),
        save_every=2,
    )


def test_issue_times_are_published_in_order_and_read_back(
    db: Engine, runs: dict[str, int], tmp_path: Path
) -> None:
    assert find_post_runs(db, "VIC1") == runs
    with pytest.raises(CycleRefused, match="exist already"):
        create_post_runs(db, load_config(), "VIC1", "abc1234", {})
    store = _store(tmp_path)
    drivers = {lv: FakeDriver(lv, pd.Timestamp("2026-09-30 13:30", tz="UTC")) for lv in LEVELS}
    fc = forecasts("2026-09-30 14:00", 3, missing=(1, 3))
    records = _publish(db, runs, store, drivers, fc)
    assert [r.issue_time for r in records] == list(fc.times)
    with db.connect() as conn:
        counts = dict(
            conn.execute(
                text(
                    """
                    SELECT 'forecasts:' || run_id, count(*) FROM forecasts GROUP BY run_id
                    UNION ALL SELECT 'intervals', count(*) FROM forecast_intervals
                    UNION ALL SELECT 'quantiles', count(*) FROM post_quantiles
                    UNION ALL SELECT 'cycles', count(*) FROM live_cycles
                    """
                )
            ).all()
        )
    assert counts[f"forecasts:{runs['demand_point']}"] == 3 * H - 1  # one pair has no C
    assert counts[f"forecasts:{runs['price_persistence']}"] == 3 * H
    assert counts["intervals"] == 3 * H - 1
    assert counts["quantiles"] == 3 * H
    with db.connect() as conn:
        unserved = conn.execute(
            text("SELECT issue_time, horizon FROM post_quantiles WHERE NOT served")
        ).all()
    assert [(pd.Timestamp(i), h) for i, h in unserved] == [(fc.times[1], 4)]  # no C there
    assert counts["cycles"] == 3
    with db.connect() as conn:
        span = conn.execute(
            text(
                "SELECT min(issue_time), max(issue_time), min(target_end), max(target_end) "
                "FROM post_quantiles"
            )
        ).one()
    assert [pd.Timestamp(v) for v in span] == [
        fc.times[0],
        fc.times[-1],
        fc.times[0] + pd.Timedelta(minutes=5),
        fc.times[-1] + pd.Timedelta(minutes=5 * H),
    ]
    assert last_published(db, "VIC1") == fc.times[-1]
    # The states were saved after the last cycle only (save_every = 2: after the second too).
    assert store.path(50).read_bytes() == b"level 50 at 2026-09-30 15:00:00+00:00"
    with db.connect() as conn:
        saved = (
            conn.execute(text("SELECT cqr ->> 'state_saved' FROM live_cycles ORDER BY issue_time"))
            .scalars()
            .all()
        )
    assert saved == ["false", "true", "true"]
    # The same issue times again, or a gap, are refused before anything is stepped.
    with pytest.raises(CycleRefused, match="does not follow"):
        _publish(db, runs, store, drivers, fc)
    with pytest.raises(CycleRefused, match="does not follow"):
        _publish(db, runs, store, drivers, forecasts("2026-09-30 16:00", 1))


def test_a_failed_cycle_stores_nothing_and_leaves_the_states(
    db: Engine, runs: dict[str, int], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _store(tmp_path)
    drivers = {lv: FakeDriver(lv, pd.Timestamp("2026-09-30 13:30", tz="UTC")) for lv in LEVELS}
    _publish(db, runs, store, drivers, forecasts("2026-09-30 14:00", 1))
    before = {lv: store.path(lv).read_bytes() for lv in LEVELS}

    real = cycle_mod.insert_cycle

    def failing(conn, runs, region_id, rows):  # type: ignore[no-untyped-def]
        real(conn, runs, region_id, rows)  # every product's rows are inserted, then …
        raise RuntimeError("disk full")

    monkeypatch.setattr(cycle_mod, "insert_cycle", failing)
    with pytest.raises(RuntimeError, match="disk full"):
        _publish(db, runs, store, drivers, forecasts("2026-09-30 14:30", 1))
    with db.connect() as conn:
        n = conn.execute(
            text("SELECT count(*) FROM forecasts WHERE issue_time > '2026-09-30 14:00+00'")
        ).scalar_one()
        cycles = conn.execute(text("SELECT count(*) FROM live_cycles")).scalar_one()
    assert (n, cycles) == (0, 1)
    assert {lv: store.path(lv).read_bytes() for lv in LEVELS} == before


def test_catching_up_requires_every_published_row_again(
    db: Engine, runs: dict[str, int], tmp_path: Path
) -> None:
    store = _store(tmp_path)
    start = pd.Timestamp("2026-09-30 13:30", tz="UTC")
    fc = forecasts("2026-09-30 14:00", 3, missing=(1, 3))
    _publish(db, runs, store, {lv: FakeDriver(lv, start) for lv in LEVELS}, fc)
    # States behind the published issue times (a restart after a crash): re-stepped and
    # checked row by row, then saved.
    behind = {lv: FakeDriver(lv, start) for lv in LEVELS}
    assert catch_up(db, "VIC1", runs, store, behind, fc) == 3
    assert store.path(95).read_bytes() == b"level 95 at 2026-09-30 15:00:00+00:00"
    # Inputs that would not reproduce the published rows are refused.
    other = forecasts("2026-09-30 14:00", 3, missing=(1, 3))
    other.quantiles["q975"][2, 0] += 1
    with pytest.raises(CycleRefused, match="the stored rows differ"):
        catch_up(db, "VIC1", runs, store, {lv: FakeDriver(lv, start) for lv in LEVELS}, other)
    # Nothing published beyond the last cycle can be caught up with.
    with pytest.raises(CycleRefused, match="is not published"):
        catch_up(
            db,
            "VIC1",
            runs,
            store,
            {lv: FakeDriver(lv, fc.times[-1]) for lv in LEVELS},
            forecasts("2026-09-30 15:30", 1),
        )
