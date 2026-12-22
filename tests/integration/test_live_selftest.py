"""M7 step 5e: the alarms' self-test (O5) passes, and fails when an alarm does."""

from __future__ import annotations

import os
from functools import partial
from typing import Any

import pandas as pd
import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import URL, Engine, text

from gridcast.config import PROJECT_ROOT, load_config
from gridcast.live import monitor, selftest
from gridcast.live.alarms import KINDS, Check
from gridcast.live.selftest import Recorder, Scenario, run_selftest

pytestmark = pytest.mark.integration


@pytest.fixture
def run(engine: Engine, monkeypatch: pytest.MonkeyPatch) -> Any:
    """The self-test on databases named after this run's test database."""

    def migrate(url: URL) -> None:
        with monkeypatch.context() as m:
            m.setenv("GRIDCAST_DATABASE_URL", url.render_as_string(hide_password=False))
            command.upgrade(Config(str(PROJECT_ROOT / "alembic.ini")), "head")

    def go(scenarios: tuple[Scenario, ...] = selftest.SCENARIOS) -> tuple[dict[str, Any], Recorder]:
        sent = Recorder()
        prefix = f"{engine.url.database}_selftest"
        got = run_selftest(load_config(), engine.url, migrate, prefix, sent, scenarios)
        with engine.connect() as conn:
            left = conn.execute(
                text("SELECT count(*) FROM pg_database WHERE starts_with(datname, :p)"),
                {"p": prefix},
            ).scalar_one()
        assert left == 0  # it cleans up after itself
        return got, sent

    return go


def test_every_alarm_fires_on_its_fault_and_a_clean_replay_is_silent(run: Any) -> None:
    before = os.environ.get("GRIDCAST_DATABASE_URL")
    got, sent = run()
    failed = [o for o in got["outcomes"] if not o["passed"]]
    assert failed == [] and got["passed"] is True
    assert got["kinds_without_a_fault"] == []
    assert {o["alarm"].split(":")[0] for o in got["outcomes"]} >= set(KINDS)
    assert sent.titles == ["GridCast alarm: Low disk space (self-test)"]
    assert os.environ.get("GRIDCAST_DATABASE_URL") == before


def test_it_fails_when_an_alarm_does(run: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    def never(*_: object) -> Check:
        return Check("dispatch_stale", False)

    def planned(engine: Engine, cfg: Any, now: pd.Timestamp) -> Check:
        """The rule as first planned: the newest usable run's age since its initialisation."""
        with engine.connect() as conn:
            newest = conn.execute(
                text("SELECT max(run_init) FROM weather_forecasts WHERE available_at <= :now"),
                {"now": now.to_pydatetime()},
            ).scalar_one()
        return Check("weather_stale", now - pd.Timestamp(newest) > pd.Timedelta(hours=12))

    monkeypatch.setattr(monitor, "dispatch_stale", never)
    monkeypatch.setattr(monitor, "weather_stale", planned)
    got, _ = run((partial(selftest.clean, part=0), selftest.dispatch_stops, selftest.gfs_stops))
    by = {o["scenario"]: o for o in got["outcomes"]}
    assert got["passed"] is False
    clean = by["clean replay, hours 0 to 24"]
    assert not clean["passed"] and "weather_stale" in clean["note"]  # it fires on a healthy feed
    stops = by["dispatch reports stop"]
    assert not stops["passed"] and stops["opened"] is None
    assert not by["GFS runs stop"]["passed"]  # it opened before its time
    assert by["a test alarm"]["passed"]
    assert "accuracy" in got["kinds_without_a_fault"]


def test_it_only_drops_databases_named_after_itself(engine: Engine) -> None:
    with pytest.raises(ValueError, match="'selftest' in their name"):
        run_selftest(load_config(), engine.url, lambda _u: None, "gridcast")
