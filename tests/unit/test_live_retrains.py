"""The worker's retrain step (M7 step 4c): when a retrain is due, the child process."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from gridcast.config import load_config
from gridcast.live import retrains

CFG = load_config()


def ts(s: str) -> pd.Timestamp:
    return pd.Timestamp(s, tz="UTC")


@pytest.fixture
def stored(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    labels = ["2026-08-01", "2026-11-01"]
    monkeypatch.setattr(
        retrains,
        "live_batches",
        lambda engine, region: [{"config": {"retrain": lb}} for lb in labels],
    )
    return labels


def test_a_retrain_is_due_from_its_nem_midnight_until_stored(stored: list[str]) -> None:
    # NEM midnight of 1 Feb 2027 is 31 Jan 14:00 UTC.
    assert retrains.due_retrain(None, CFG, "VIC1", ts("2027-01-31 13:59")) is None  # type: ignore[arg-type]
    assert retrains.due_retrain(None, CFG, "VIC1", ts("2027-01-31 14:00")) == "2027-02-01"  # type: ignore[arg-type]
    stored.append("2027-02-01")  # stored, whatever its checks gave
    assert retrains.due_retrain(None, CFG, "VIC1", ts("2027-02-10 00:00")) is None  # type: ignore[arg-type]


class _Child:
    def __init__(self) -> None:
        self.pid, self.code = 4242, None

    def poll(self) -> int | None:
        return self.code


class _Clock:
    def __init__(self, t: str) -> None:
        self.t = ts(t)

    def __call__(self) -> pd.Timestamp:
        return self.t


def test_the_child_starts_once_era5_covers_the_date_and_is_retried_later(
    stored: list[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    era5 = {"passed": False, "needed": "2027-01-31 14:00:00+00:00"}
    monkeypatch.setattr(retrains, "era5_coverage", lambda engine, cfg, until: dict(era5))
    spawned: list[tuple[list[str], _Child]] = []

    def spawn(argv: list[str], out: Any) -> _Child:
        child = _Child()
        spawned.append((argv, child))
        return child

    clock = _Clock("2027-02-03 00:00")
    step = retrains.Retrainer(None, CFG, "VIC1", clock=clock, spawn=spawn)  # type: ignore[arg-type]
    monkeypatch.setattr(step, "log_path", lambda day: tmp_path / f"retrain_{day}.log")

    assert step.run()["waiting_for_era5"]["passed"] is False and not spawned
    era5["passed"] = True
    started = step.run()
    assert started["started"] == "2027-02-01" and len(spawned) == 1
    assert spawned[0][0][-4:] == ["live-retrain", "2027-02-01", "--region", "VIC1"]
    assert step.run() == {"running": "2027-02-01", "pid": 4242, "since": str(clock.t)}

    # Killed before storing: the step fails, then waits RETRY before starting it again.
    spawned[0][1].code = -9
    with pytest.raises(RuntimeError, match="without storing it"):
        step.run()
    clock.t += pd.Timedelta(hours=1)
    assert "retry_after" in step.run() and len(spawned) == 1
    clock.t += retrains.RETRY
    assert step.run()["started"] == "2027-02-01" and len(spawned) == 2

    # Stored: nothing is due any more.
    spawned[1][1].code = 0
    stored.append("2027-02-01")
    assert step.run() == {"ended": "2027-02-01", "exit": 0, "stored": True}
    assert step.run() == {"due": None}
