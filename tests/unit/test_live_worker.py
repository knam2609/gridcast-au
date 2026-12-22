"""M7 step 4a: the live worker's loop, its step isolation and the GFS handover."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pandas as pd
import pytest

from gridcast.config import load_config
from gridcast.live import dispatch, weather, worker

UTC = "UTC"
CFG = load_config()


def _t(s: str) -> pd.Timestamp:
    return pd.Timestamp(s, tz=UTC)


@pytest.mark.parametrize(
    ("now", "expected"),
    [
        ("2026-12-21 10:02:00", "2026-12-21 10:05:20"),
        ("2026-12-21 10:05:10", "2026-12-21 10:05:20"),
        ("2026-12-21 10:05:20", "2026-12-21 10:10:20"),  # strictly after
        ("2026-12-21 23:59:59", "2026-12-22 00:00:20"),
    ],
)
def test_ticks_are_on_the_five_minute_grid_plus_the_offset(now: str, expected: str) -> None:
    assert worker.next_tick(CFG, _t(now)) == _t(expected)


def test_handover_keeps_runs_usable_under_8_hours_by_the_first_read() -> None:
    assert weather.handover_run(CFG, None) is None
    # 03:47 - 8 h = 19:47 the day before -> the 18Z run is the backfill's last
    assert weather.handover_run(CFG, _t("2026-12-21 03:47")) == _t("2026-12-20 18:00")
    # exactly 8 h after a run: that run is usable, so it stays the backfill's
    assert weather.handover_run(CFG, _t("2026-12-21 08:00")) == _t("2026-12-21 00:00")


def test_backfill_runs_stop_at_the_handover() -> None:
    now = _t("2026-10-05 13:00")
    unbounded = weather.backfill_runs(CFG, now)
    assert unbounded[0] == _t("2026-09-30 12:00")
    assert unbounded[-1] == _t("2026-10-04 12:00")  # a day old
    bounded = weather.backfill_runs(CFG, now, last=_t("2026-10-03 00:00"))
    assert bounded[-1] == _t("2026-10-03 00:00")
    assert weather.backfill_runs(CFG, now, last=_t("2026-09-30 06:00")) == []


def test_a_failing_step_is_recorded_and_isolated() -> None:
    ok = worker.run_step("fine", lambda: {"inserted": 3})
    assert (ok.ok, ok.detail, ok.error) == (True, {"inserted": 3}, None)

    def boom() -> dict[str, Any]:
        raise RuntimeError("NEMWeb is down")

    bad = worker.run_step("broken", boom)
    assert (bad.ok, bad.error) == (False, "RuntimeError: NEMWeb is down")
    assert "error" in bad.as_dict() and "error" not in ok.as_dict()


class _Calls:
    def __init__(self) -> None:
        self.names: list[str] = []
        self.fail: set[str] = set()

    def stub(self, name: str, result: Any) -> Any:
        def fn(*_a: Any, **_k: Any) -> Any:
            self.names.append(name)
            if name in self.fail:
                raise RuntimeError(name)
            return result

        return fn


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> _Calls:
    c = _Calls()
    monkeypatch.setattr(dispatch, "ingest_current", c.stub("current", []))
    monkeypatch.setattr(dispatch, "ingest_archive_gaps", c.stub("archive", []))
    monkeypatch.setattr(weather, "record_listings", c.stub("listings", {}))
    monkeypatch.setattr(weather, "backfill_gfs", c.stub("backfill", []))
    monkeypatch.setattr(weather, "due_live_runs", c.stub("due", []))
    monkeypatch.setattr(weather, "store_live_runs", c.stub("store", None))
    monkeypatch.setattr(weather, "due_refetches", c.stub("due_refetch", []))
    monkeypatch.setattr(weather, "ingest_era5", c.stub("era5", None))
    return c


class _Clock:
    def __init__(self, start: str) -> None:
        self.t = _t(start)

    def __call__(self) -> pd.Timestamp:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.t += pd.Timedelta(seconds=seconds)


def test_hourly_steps_run_at_the_first_tick_then_hourly(calls: _Calls) -> None:
    clock = _Clock("2026-12-21 10:00:20")
    feeds = worker.Feeds(None, CFG, ["VIC1"], None, None, clock=clock)  # type: ignore[arg-type]
    names = []
    for _ in range(14):  # 10:00:20 .. 11:05:20, every 5 minutes
        names.append([s.name for s in feeds.run()])
        clock.t += pd.Timedelta(minutes=5)
    every = ["dispatch_current", "gfs_listings", "gfs_backfill", "gfs_live", "gfs_refetch"]
    hourly = [i for i, n in enumerate(names) if "dispatch_archive" in n]
    assert hourly == [0, 12]
    assert [i for i, n in enumerate(names) if "era5" in n] == [0, 12]
    assert all(set(every) <= set(n) for n in names)


def test_a_failed_hourly_step_is_retried_at_the_next_tick(calls: _Calls) -> None:
    clock = _Clock("2026-12-21 10:00:20")
    feeds = worker.Feeds(None, CFG, ["VIC1"], None, None, clock=clock)  # type: ignore[arg-type]
    calls.fail = {"era5", "current"}
    first = {s.name: s for s in feeds.run()}
    assert not first["era5"].ok and not first["dispatch_current"].ok
    assert first["gfs_live"].ok  # the other steps ran
    calls.fail = set()
    clock.t += pd.Timedelta(minutes=5)
    second = {s.name: s for s in feeds.run()}
    assert second["era5"].ok and "dispatch_archive" not in second


def test_the_loop_ticks_on_the_grid_until_stopped(
    calls: _Calls, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = _Clock("2026-12-21 10:02:00")
    feeds = worker.Feeds(None, CFG, ["VIC1"], None, None, clock=clock)  # type: ignore[arg-type]
    recorded: list[worker.Tick] = []

    def record(_engine: Any, tick: worker.Tick, sha: str | None) -> int:
        recorded.append(tick)
        if len(recorded) == 2:
            raise ConnectionError("database down")  # logged; the loop goes on
        return len(recorded)

    monkeypatch.setattr(worker, "record_tick", record)
    n = worker.run_worker(
        None,  # type: ignore[arg-type]
        CFG,
        feeds,
        "feeds",
        "abc1234",
        max_ticks=3,
        clock=clock,
        sleep=clock.sleep,
    )
    assert n == 3
    assert [t.started_at for t in recorded] == [
        _t("2026-12-21 10:02:00"),
        _t("2026-12-21 10:05:20"),
        _t("2026-12-21 10:10:20"),
    ]
    stopped = worker.run_worker(
        None,  # type: ignore[arg-type]
        CFG,
        feeds,
        "feeds",
        None,
        clock=clock,
        sleep=clock.sleep,
        stop=lambda: True,
    )
    assert stopped == 0


class _Cycle:
    name = "cycle"

    def __init__(self, fail: bool = False) -> None:
        self.fail, self.calls = fail, 0

    def run(self) -> dict[str, object]:
        self.calls += 1
        if self.fail:
            raise RuntimeError("the backfill is not complete")
        return {"due": 1}


def test_mode_full_runs_the_cycle_after_the_feeds(calls: _Calls) -> None:
    clock = _Clock("2026-12-21 10:00:20")
    feeds = worker.Feeds(None, CFG, ["VIC1"], None, None, clock=clock)  # type: ignore[arg-type]
    cycle = _Cycle()
    tick = worker.run_tick(feeds, "full", clock, [cycle])
    assert tick.steps[-1].name == "cycle" and tick.steps[-1].ok
    assert tick.steps[-1].detail == {"due": 1}
    assert "dispatch_current" in [s.name for s in tick.steps[:-1]]  # the feeds ran first
    # A failing cycle is recorded as a failed step; the feeds still ran.
    failing = worker.run_tick(feeds, "full", clock, [_Cycle(fail=True)])
    assert not failing.ok and failing.steps[-1].name == "cycle"
    assert "not complete" in (failing.steps[-1].error or "")
    assert all(s.ok for s in failing.steps[:-1])
    # The feeds mode never runs a cycle; mode full needs one.
    assert all(s.name != "cycle" for s in worker.run_tick(feeds, "feeds", clock, [cycle]).steps)
    with pytest.raises(ValueError, match="needs a cycle"):
        worker.run_tick(feeds, "full", clock)


class _Monitor:
    name = "monitor"

    def __init__(self) -> None:
        self.seen: list[tuple[str, dict[str, bool]]] = []

    def run(self, mode: worker.Mode, steps: Sequence[worker.StepOutcome]) -> dict[str, Any]:
        self.seen.append((mode, {s.name: s.ok for s in steps}))
        return {"open": []}


def test_the_monitor_runs_last_and_sees_how_the_other_steps_went(calls: _Calls) -> None:
    clock = _Clock("2026-12-21 10:00:20")
    feeds = worker.Feeds(None, CFG, ["VIC1"], None, None, clock=clock)  # type: ignore[arg-type]
    monitor = _Monitor()
    tick = worker.run_tick(feeds, "full", clock, [_Cycle(fail=True)], [monitor])
    assert tick.steps[-1].name == "monitor" and tick.steps[-1].detail == {"open": []}
    mode, steps = monitor.seen[0]
    assert mode == "full" and steps["cycle"] is False and steps["dispatch_current"] is True
    assert "monitor" not in steps
    worker.run_tick(feeds, "feeds", clock, monitors=[monitor])  # the feeds are watched too
    assert monitor.seen[1][0] == "feeds" and "cycle" not in monitor.seen[1][1]
