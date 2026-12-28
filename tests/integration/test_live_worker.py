"""M7 step 4a: the live worker's feeds tick, its records and its lock."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import httpx
import pandas as pd
import pytest
from sqlalchemy import Engine, text
from sqlalchemy.exc import DBAPIError

from gridcast.ingestion.open_meteo import OpenMeteoClient
from gridcast.live import worker
from gridcast.live.weather import RULE_BACKFILL, RULE_LIVE, SOURCE_LIVE
from tests.integration.test_live_dispatch import _setup as nemweb_setup
from tests.integration.test_live_weather import Fake
from tests.open_meteo_fixtures import om_config

pytestmark = pytest.mark.integration

UTC = "UTC"
OCT1 = dt.date(2026, 10, 1)


class Clock:
    def __init__(self, t: str) -> None:
        self.t = pd.Timestamp(t, tz=UTC)

    def __call__(self) -> pd.Timestamp:
        return self.t


def _scalar(db: Engine, sql: str) -> object:
    with db.connect() as conn:
        return conn.execute(text(sql)).scalar_one()


def test_feeds_ticks_store_every_feed_and_are_recorded(db: Engine, tmp_path: Path) -> None:
    cfg, nfake, nemweb = nemweb_setup(tmp_path)
    nfake.add_day(OCT1)  # the daily archive holds 1 Oct; the current reports, 2 Oct's first
    for k in range(3):
        nfake.add_current(dt.datetime(2026, 10, 2, 0, 5) + dt.timedelta(minutes=5 * k))
    ofake = Fake()
    ofake.null_after = pd.Timestamp("2026-10-02 00:00", tz=UTC)  # ERA5 not out after this
    ofake.meta = {d: pd.Timestamp("2026-10-03 06:00", tz=UTC) for d in cfg.live.gfs_meta.domains}
    om = OpenMeteoClient(om_config(), tmp_path / "om", transport=httpx.MockTransport(ofake))
    clock = Clock("2026-10-03 13:00:20")
    feeds = worker.Feeds(db, cfg, ["VIC1"], nemweb, om, clock=clock)

    first = worker.run_tick(feeds, "feeds", clock)
    assert first.ok, [s.error for s in first.steps if not s.ok]
    steps = {s.name: s.detail for s in first.steps}
    assert steps["dispatch_archive"]["inserted"] == {
        "market_intervals": 288,
        "generation_intervals": 288 * 4,
    }
    assert steps["dispatch_current"]["inserted"]["market_intervals"] == 3
    # First read 13:00:20: the handover is 3 Oct 00Z; runs a day old (to 2 Oct 12Z) are stored
    assert len(steps["gfs_backfill"]["runs"]) == 9
    assert steps["gfs_live"]["runs"] == []  # listed just now
    assert steps["era5"]["inserted"] == 5 * 34  # 30 Sep 14:00 -> 1 Oct 23:00 UTC
    tick_id = worker.record_tick(db, first, "abc1234")

    clock.t += pd.Timedelta(minutes=35)  # 13:35:20: the 06Z run has been listed 35 minutes
    second = worker.run_tick(feeds, "feeds", clock)
    steps2 = {s.name: s.detail for s in second.steps}
    assert "dispatch_archive" not in steps2 and "era5" not in steps2  # hourly
    assert steps2["gfs_live"]["runs"] == []  # under 9 h after its initialisation
    worker.record_tick(db, second, "abc1234")

    clock.t = pd.Timestamp("2026-10-03 15:00:20", tz=UTC)
    nine = {s.name: s.detail for s in worker.run_tick(feeds, "feeds", clock).steps}
    assert nine["gfs_live"] == {"runs": ["2026-10-03T06:00:00+00:00"], "inserted": 60}

    clock.t = pd.Timestamp("2026-10-04 01:00:20", tz=UTC)
    third = {s.name: s.detail for s in worker.run_tick(feeds, "feeds", clock).steps}
    assert third["gfs_backfill"]["runs"] == [
        "2026-10-02T18:00:00+00:00",
        "2026-10-03T00:00:00+00:00",
    ]
    assert third["gfs_refetch"] == {
        "runs": ["2026-10-03T06:00:00+00:00"],
        "inserted": 60,
        "differing": 0,
    }

    rules = _scalar(
        db,
        "SELECT string_agg(DISTINCT availability_rule || ':' || run_init::text, ',' "
        "ORDER BY availability_rule || ':' || run_init::text) FROM weather_forecasts "
        "WHERE run_init >= '2026-10-02 18:00+00'",
    )
    assert rules == (
        f"{RULE_BACKFILL}:2026-10-02 18:00:00+00,{RULE_BACKFILL}:2026-10-03 00:00:00+00,"
        f"{RULE_LIVE}:2026-10-03 06:00:00+00"
    )
    assert _scalar(db, "SELECT count(*) FROM ingestion_runs WHERE status <> 'success'") == 0
    assert _scalar(
        db, f"SELECT count(*) FROM ingestion_runs WHERE source = '{SOURCE_LIVE}' "
        "AND dataset = 'weather_observations'"
    ) == 1  # fmt: skip

    ticks = worker.recent_ticks(db)
    assert [t["tick_id"] for t in ticks] == [tick_id + 1, tick_id]
    assert ticks[0]["git_sha"] == "abc1234" and ticks[0]["ok"] is True
    assert {s["name"] for s in ticks[1]["steps"]} >= {"dispatch_archive", "era5"}
    with pytest.raises(DBAPIError, match="UPDATE on live_ticks refused"), db.begin() as conn:
        conn.execute(text("UPDATE live_ticks SET ok = false"))

    ages = worker.feed_ages(db, cfg, clock())
    assert ages["feeds_start"] == "2026-10-03T13:00:20+00:00"
    assert ages["handover_run"] == "2026-10-03T00:00:00+00:00"
    assert ages["gfs_by_rule"][RULE_LIVE] == {"runs": 1, "newest": "2026-10-03T06:00:00+00:00"}
    assert ages["gfs_runs_refetched"] == 1


def test_one_worker_per_database(db: Engine) -> None:
    a, b = worker.WorkerLock(db), worker.WorkerLock(db)
    assert a.acquire()
    try:
        assert not b.acquire()
    finally:
        a.release()
    assert b.acquire()
    b.release()


def test_ingest_received_refuses_while_a_worker_holds_the_database(
    db: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    import gridcast.cli as cli_mod
    import gridcast.database.engine as engine_mod
    from gridcast.cli import app

    monkeypatch.setattr(engine_mod, "get_engine", lambda: db)
    # The CLI configures logging to the stderr of the moment: here CliRunner's, closed after
    # the call, which would break every later test's logging (structlog caches loggers).
    monkeypatch.setattr(cli_mod, "configure_logging", lambda *a, **k: None)
    held = worker.WorkerLock(db)
    assert held.acquire()
    try:
        result = CliRunner().invoke(app, ["ingest-received", "--skip-weather"])
    finally:
        held.release()
    assert result.exit_code == 1
    assert "a live worker holds this database" in result.output
