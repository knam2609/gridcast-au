"""M7 step 5c: the host watcher's pass over recorded ticks and alarms."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pandas as pd
import pytest
from sqlalchemy import Engine, create_engine, text

from gridcast.config import load_config
from gridcast.database.load import ensure_regions
from gridcast.live.alarms import Check, settle
from gridcast.live.notify import DOWN_TITLE, MAX_AT_ONCE, UP_TITLE, Pass, notify_pass
from gridcast.live.worker import StepOutcome, Tick, record_tick

pytestmark = pytest.mark.integration

T0 = pd.Timestamp("2026-11-20 03:00:20", tz="UTC")
MIN = pd.Timedelta(minutes=1)


class Sent:
    def __init__(self) -> None:
        self.texts: list[tuple[str, str]] = []
        self.broken = False

    def __call__(self, title: str, message: str) -> None:
        if self.broken:
            raise subprocess.CalledProcessError(1, "osascript")
        self.texts.append((title, message))


@pytest.fixture
def sent() -> Sent:
    return Sent()


@pytest.fixture
def region(db: Engine) -> Engine:
    with db.begin() as conn:
        ensure_regions(conn, load_config())
    return db


def _tick(db: Engine, at: pd.Timestamp, monitor_ok: bool = True) -> None:
    steps = (StepOutcome("dispatch_current", True, 0.1), StepOutcome("monitor", monitor_ok, 0.1))
    record_tick(db, Tick("full", at, at, steps), "abc1234")


def _pass(db: Engine, tmp_path: Path, sent: Sent, now: pd.Timestamp) -> Pass:
    return notify_pass(db, "VIC1", 15, tmp_path / "state" / "notify.json", now, sent)


def test_each_alarm_is_notified_once_when_it_opens_and_once_when_it_closes(
    region: Engine, tmp_path: Path, sent: Sent
) -> None:
    _tick(region, T0)
    late = {"unpublished_since": "2026-11-20 02:30:00+00:00", "issue_times": 1}
    settle(region, "VIC1", [Check("issue_late", True, late), Check("drift", True)], T0)
    assert _pass(region, tmp_path, sent, T0 + MIN) == Pass(True, 1, 0)  # drift is not sent
    assert sent.texts == [
        (
            "GridCast alarm: A forecast is late",
            "Since Fri 20 Nov 13:00 NEM; waiting since Fri 20 Nov 12:30 NEM",
        )
    ]
    assert _pass(region, tmp_path, sent, T0 + 2 * MIN).sent == 0
    settle(region, "VIC1", [Check("issue_late", False), Check("drift", False)], T0 + 5 * MIN)
    assert _pass(region, tmp_path, sent, T0 + 6 * MIN).sent == 1
    assert sent.texts[-1] == (
        "GridCast, resolved: A forecast is late",
        "Open from Fri 20 Nov 13:00 NEM to Fri 20 Nov 13:05 NEM",
    )
    assert _pass(region, tmp_path, sent, T0 + 7 * MIN).sent == 0


def test_a_failed_notification_is_tried_again(region: Engine, tmp_path: Path, sent: Sent) -> None:
    _tick(region, T0)
    settle(region, "VIC1", [Check("disk_low", True, {"free_gb": 9.5}, "system")], T0)
    sent.broken = True
    assert _pass(region, tmp_path, sent, T0 + MIN) == Pass(True, 0, 1)
    sent.broken = False
    assert _pass(region, tmp_path, sent, T0 + 2 * MIN) == Pass(True, 1, 0)
    assert sent.texts[0][0] == "GridCast alarm: Low disk space (system)"
    assert "9.5 GB free" in sent.texts[0][1]


def test_a_silent_worker_is_an_alarm_until_it_ticks_again(
    region: Engine, tmp_path: Path, sent: Sent
) -> None:
    _tick(region, T0)
    assert _pass(region, tmp_path, sent, T0 + 15 * MIN).sent == 0
    assert _pass(region, tmp_path, sent, T0 + 16 * MIN).sent == 1
    assert sent.texts[0] == (
        "GridCast alarm: The live worker is silent",
        "Since Fri 20 Nov 13:16 NEM; last tick: Fri 20 Nov 13:00 NEM",
    )
    # A worker that ticks without a working monitor step stays silent.
    _tick(region, T0 + 20 * MIN, monitor_ok=False)
    assert _pass(region, tmp_path, sent, T0 + 21 * MIN).sent == 0
    _tick(region, T0 + 25 * MIN)
    assert _pass(region, tmp_path, sent, T0 + 26 * MIN).sent == 1
    assert sent.texts[-1][0] == "GridCast, resolved: The live worker is silent"


def test_a_worker_that_never_ticked_is_silent(region: Engine, tmp_path: Path, sent: Sent) -> None:
    assert _pass(region, tmp_path, sent, T0).sent == 1
    assert "last tick: none stored" in sent.texts[0][1]


def test_an_unreachable_database_is_said_once_and_its_return_too(
    region: Engine, tmp_path: Path, sent: Sent
) -> None:
    down = create_engine(region.url.set(port=1), connect_args={"connect_timeout": 2})
    _tick(region, T0)
    assert _pass(down, tmp_path, sent, T0 + MIN) == Pass(False, 1, 0)
    assert _pass(down, tmp_path, sent, T0 + 2 * MIN) == Pass(False, 0, 0)
    assert [t for t, _ in sent.texts] == [DOWN_TITLE]
    assert _pass(region, tmp_path, sent, T0 + 3 * MIN) == Pass(True, 1, 0)
    assert sent.texts[-1] == (UP_TITLE, "Unreachable since Fri 20 Nov 13:01 NEM")
    assert _pass(region, tmp_path, sent, T0 + 4 * MIN).sent == 0


def test_many_waiting_alarms_become_one_summary(region: Engine, tmp_path: Path, sent: Sent) -> None:
    _tick(region, T0)
    names = list(load_config().live.monitor.alert_rate.upper)
    assert len(names) > MAX_AT_ONCE
    value = {"value": 0.123456, "upper": 0.05}
    settle(region, "VIC1", [Check("alert_rate", True, value, n) for n in names], T0)
    assert _pass(region, tmp_path, sent, T0 + MIN).sent == 1
    assert sent.texts == [(f"GridCast: {len(names)} alarms opened, 0 resolved", "alert_rate")]
    assert _pass(region, tmp_path, sent, T0 + 2 * MIN).sent == 0
    with region.connect() as conn:
        left = conn.execute(
            text("SELECT count(*) FROM monitor_alarms WHERE notified_open_at IS NULL")
        ).scalar_one()
    assert left == 0
