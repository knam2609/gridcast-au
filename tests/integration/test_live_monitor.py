"""M7 step 5b: migration 0013, the alarm store and the worker's monitor step, on the synthetic
world (gridcast.live.synthetic)."""

from __future__ import annotations

from typing import Any

import pandas as pd
import pytest
from sqlalchemy import Engine, text
from sqlalchemy.exc import DBAPIError, IntegrityError

from gridcast.config import load_config
from gridcast.database.load import ensure_regions
from gridcast.live import alarms, monitor
from gridcast.live import metrics as mx
from gridcast.live.alarms import Check, settle
from gridcast.live.synthetic import LEADS, World

pytestmark = pytest.mark.integration

NOW = pd.Timestamp("2026-11-20 03:00", tz="UTC")
MIN = pd.Timedelta(minutes=1)


def _rows(db: Engine, sql: str, **params: Any) -> list[Any]:
    with db.connect() as conn:
        return list(conn.execute(text(sql), params).all())


@pytest.fixture
def region(db: Engine) -> Engine:
    with db.begin() as conn:
        ensure_regions(conn, load_config())
    return db


@pytest.fixture
def world(db: Engine) -> World:
    return World(db, load_config()).build("2025-10-01", NOW)


def test_settle_opens_once_and_closes_once(region: Engine) -> None:
    t = NOW
    firing = [Check("issue_late", True, {"a": 1}), Check("drift", True, subject="demand")]
    got = settle(region, "VIC1", firing, t)
    assert got["opened"] == ["issue_late", "drift:demand"] and got["closed"] == []
    assert settle(region, "VIC1", firing, t + 5 * MIN)["opened"] == []  # still the same alarm
    unknown = [Check("issue_late", None), Check("drift", None, subject="demand")]
    assert settle(region, "VIC1", unknown, t + 10 * MIN)["open"] == ["drift:demand", "issue_late"]
    done = [Check("issue_late", False, {"b": 2}), Check("disk_low", False, subject="data")]
    assert settle(region, "VIC1", done, t + 15 * MIN) == {
        "opened": [], "closed": ["issue_late"], "open": ["drift:demand"],
    }  # fmt: skip
    assert settle(region, "VIC1", firing[:1], t + 20 * MIN)["opened"] == ["issue_late"]
    rows = _rows(
        region, "SELECT kind, notify, detail, closing, closed_at FROM monitor_alarms ORDER BY 1, 5"
    )
    assert [(r.kind, r.notify) for r in rows] == [
        ("drift", False), ("issue_late", True), ("issue_late", True),
    ]  # fmt: skip
    assert rows[1].detail == {"a": 1} and rows[1].closing == {"b": 2}
    assert pd.Timestamp(rows[1].closed_at) == t + 15 * MIN
    with pytest.raises(ValueError, match="one check per"):
        settle(region, "VIC1", [firing[0], firing[0]], t)


def test_a_recorded_alarm_is_never_rewritten(region: Engine) -> None:
    settle(region, "VIC1", [Check("issue_late", True), Check("drift", True)], NOW)
    fill = "UPDATE monitor_alarms SET notified_open_at = '2026-11-20 03:01+00' WHERE kind = "
    with region.begin() as conn:
        conn.execute(text(fill + "'issue_late'"))
    settle(region, "VIC1", [Check("issue_late", False)], NOW + 5 * MIN)
    for sql in (
        "DELETE FROM monitor_alarms",
        "UPDATE monitor_alarms SET opened_at = opened_at - INTERVAL '1 hour'",
        "UPDATE monitor_alarms SET detail = '{\"x\": 1}'",
        "UPDATE monitor_alarms SET closed_at = NULL, closing = NULL WHERE kind = 'issue_late'",
        "UPDATE monitor_alarms SET notified_open_at = now() WHERE kind = 'issue_late'",
    ):
        with pytest.raises(DBAPIError, match="never rewritten"), region.begin() as conn:
            conn.execute(text(sql))
    with pytest.raises(IntegrityError, match="notified_chk"), region.begin() as conn:
        conn.execute(text(fill + "'drift'"))  # drift is never notified
    insert = (
        "INSERT INTO monitor_alarms (region_id, kind, opened_at, detail, notify) "
        "VALUES ('VIC1', :k, now(), '{}', false)"
    )
    with pytest.raises(IntegrityError, match="monitor_alarms_open_idx"), region.begin() as conn:
        conn.execute(text(insert), {"k": "drift"})  # already open
    with pytest.raises(IntegrityError, match="kind_check"), region.begin() as conn:
        conn.execute(text(insert), {"k": "other"})


def test_the_check_and_the_table_know_the_same_kinds(region: Engine) -> None:
    (row,) = _rows(
        region,
        "SELECT pg_get_constraintdef(oid) AS d FROM pg_constraint "
        "WHERE conname = 'monitor_alarms_kind_check'",
    )
    assert {k for k in alarms.KINDS if f"'{k}'" in row.d} == set(alarms.KINDS)
    assert row.d.count("::text") - 1 <= len(alarms.KINDS) + 1
    with pytest.raises(ValueError, match="unknown alarm kind"):
        Check("other", True)


def test_a_healthy_system_opens_nothing_and_its_days_are_stored(world: World) -> None:
    for _ in range(12):
        assert world.tick() == []
    assert _rows(world.engine, "SELECT 1 FROM monitor_alarms") == []
    rows = _rows(world.engine, "SELECT * FROM monitor_days ORDER BY metric, subject, day")
    by: dict[tuple[str, str], list[Any]] = {}
    for r in rows:
        by.setdefault((r.metric, r.subject), []).append(r)
    mon = world.cfg.live.monitor
    assert set(by) == {
        ("accuracy", ""), ("coverage", ""), *(("alert_rate", d) for d in mon.alert_rate.upper),
        *(("drift", k) for k in mon.drift.upper),
    }  # fmt: skip
    last = pd.Timestamp("2026-11-19").date()  # 20 Nov 13:00 NEM: the 19th is complete
    for (metric, _), got in by.items():
        window = getattr(mon, metric).window_days
        first = pd.Timestamp("2026-10-01") + pd.Timedelta(days=window - 1)
        assert [r.day for r in got] == [d.date() for d in pd.date_range(first, last)]
        assert not any(r.breached for r in got)
    acc = by["accuracy", ""][-1]
    assert acc.value == pytest.approx(world.error_mw)
    assert acc.n == 7 * 48 * len(LEADS) and acc.upper_limit == mon.accuracy.upper
    assert by["coverage", ""][-1].value == pytest.approx(0.8, abs=0.01)
    alert = by["alert_rate", "price_level"][-1]
    assert alert.value == pytest.approx(0.01, abs=1e-4) and alert.n == 28 * 288
    # Stored once: a second pass finds nothing to do, and a stored day cannot change.
    assert monitor.store_days(world.engine, world.cfg, "VIC1", "x", world.now) == {}
    with pytest.raises(DBAPIError, match="never changed"), world.engine.begin() as conn:
        conn.execute(text("UPDATE monitor_days SET value = 0"))


def test_a_day_is_complete_once_its_last_interval_is_scored(world: World) -> None:
    midnight = mx.day_start(pd.Timestamp("2026-11-21"))  # the end of 20 Nov NEM
    world.tick(midnight - 5 * MIN)
    assert monitor.complete_day(world.engine, "VIC1") == pd.Timestamp("2026-11-19")
    world.cycles = False  # the interval is stored, its issue time not published
    world.tick(midnight + pd.Timedelta(seconds=20))
    assert monitor.complete_day(world.engine, "VIC1") == pd.Timestamp("2026-11-19")
    world.cycles = True
    world.tick()
    assert monitor.complete_day(world.engine, "VIC1") == pd.Timestamp("2026-11-20")


def test_a_stall_is_one_alarm_until_an_issue_time_is_on_time(world: World) -> None:
    world.cycles, world.cycle_error = False, "RuntimeError: broken"
    issue = pd.Timestamp("2026-11-20 03:30", tz="UTC")
    assert world.until(lambda a: "cycle_failed" in a, 10 * MIN) is not None
    opened = world.until(lambda a: "issue_late" in a, pd.Timedelta(hours=1))
    assert opened is not None and issue + 10 * MIN < opened <= issue + 15 * MIN
    world.tick(issue + 100 * MIN)  # 05:10: the 05:00 issue time is already 10 min old
    world.cycles, world.cycle_error = True, None
    # All held-up issue times are published now, late: the alarm stays …
    assert world.tick() == ["issue_late"]
    # … until the next issue time is published in time.
    closed = world.until(lambda a: not a, pd.Timedelta(hours=1))
    assert closed is not None and closed < issue + 125 * MIN
    rows = _rows(world.engine, "SELECT kind, detail, closing FROM monitor_alarms ORDER BY kind")
    assert [r.kind for r in rows] == ["cycle_failed", "issue_late"]
    assert rows[0].detail == {"errors": {"cycle": "RuntimeError: broken"}}
    assert rows[1].detail["issue_times"] == 1


def test_a_failing_check_does_not_stop_the_others(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_: object) -> Check:
        raise RuntimeError("no such column")

    monkeypatch.setattr(monitor, "weather_stale", broken)
    world.dispatch, world.cycles = False, False
    world.advance(NOW + 30 * MIN)
    with pytest.raises(RuntimeError, match=r"weather_stale.*no such column"):
        world.monitor.run("full", ())
    assert world.open() == ["dispatch_stale"]


def test_feeds_mode_checks_the_feeds_and_disks_only(world: World) -> None:
    world.dispatch = world.cycles = False
    world.free_bytes = lambda _p: 10**9
    world.advance(NOW + 60 * MIN)
    got = world.monitor.run("feeds", ())
    assert got["open"] == ["disk_low:data", "disk_low:system", "dispatch_stale"]
    assert got["days_stored"] == {} and _rows(world.engine, "SELECT 1 FROM monitor_days") == []


def test_an_unreadable_data_drive_is_low_on_space() -> None:
    def gone(_path: object) -> int:
        raise FileNotFoundError("not mounted")

    system, data = monitor.disk_low(load_config(), gone)
    assert system.firing is True and data.detail == {"error": "not mounted"}
