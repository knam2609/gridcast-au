"""M7 step 2: the weather layer (GFS backfill and live rule, refetches, ERA5)."""

from __future__ import annotations

import datetime as dt
from typing import Any

import httpx
import pandas as pd
import pytest
from sqlalchemy import Engine, text

from gridcast.config import AppConfig, load_config
from gridcast.ingestion.open_meteo import OpenMeteoClient
from gridcast.live.weather import (
    RULE_BACKFILL,
    RULE_LIVE,
    SOURCE_BACKFILL,
    SOURCE_LIVE,
    backfill_gfs,
    due_live_runs,
    due_refetches,
    ingest_era5,
    record_listings,
    refetch_era5,
    refetch_gfs,
    store_live_runs,
)
from tests.open_meteo_fixtures import FakeOpenMeteo, om_config

pytestmark = pytest.mark.integration

UTC = "UTC"
H = pd.Timedelta(hours=1)
MIN = pd.Timedelta(minutes=1)
SPLIT = pd.Timestamp("2026-09-30 12:00", tz=UTC)


class Fake:
    """Open-Meteo with GFS metadata; ``bump`` shifts every temperature (a revision)."""

    def __init__(self) -> None:
        self.meta: dict[str, pd.Timestamp] = {}
        self.bump = 0.0
        self.null_after: pd.Timestamp | None = None  # ERA5 hours from here are not out yet
        self.hole: str | None = None  # a day-1 forecast hour (UTC) the API has no value for
        self.inner = FakeOpenMeteo(self._mutate)

    def _mutate(self, request: httpx.Request, payload: dict[str, Any]) -> dict[str, Any]:
        hourly = payload["hourly"]
        for col, values in hourly.items():
            if col.startswith("temperature_2m"):
                hourly[col] = [v + self.bump for v in values]
        if self.hole is not None and self.hole in hourly["time"]:
            for col in hourly:
                if col.endswith("_previous_day1"):
                    hourly[col][hourly["time"].index(self.hole)] = None
        if self.null_after is not None and "archive" in str(request.url):
            cut = self.null_after.strftime("%Y-%m-%dT%H:%M")
            for i, t in enumerate(hourly["time"]):
                if t >= cut:
                    for col in hourly:
                        if col != "time":
                            hourly[col][i] = None
        return payload

    def __call__(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("/static/meta.json"):
            domain = url.split("/data/")[1].split("/")[0]
            run = self.meta[domain]
            return httpx.Response(
                200,
                json={
                    "last_run_initialisation_time": int(run.timestamp()),
                    "last_run_availability_time": int((run + 5 * H).timestamp()),
                },
            )
        return self.inner(request)


@pytest.fixture
def setup(db: Engine, tmp_path: Any) -> tuple[AppConfig, Fake, OpenMeteoClient]:
    cfg = load_config()
    fake = Fake()
    client = OpenMeteoClient(om_config(), tmp_path / "raw", transport=httpx.MockTransport(fake))
    return cfg, fake, client


def _rows(db: Engine, sql: str, **params: object) -> list[Any]:
    with db.connect() as conn:
        return list(conn.execute(text(sql), params).all())


def test_backfill_stores_day_old_runs_at_8_hours(
    db: Engine, setup: tuple[AppConfig, Fake, OpenMeteoClient]
) -> None:
    cfg, _, client = setup
    now = pd.Timestamp("2026-10-05 13:00", tz=UTC)
    loads = backfill_gfs(db, cfg, client, now=now, max_runs=10)
    runs = pd.date_range(SPLIT, pd.Timestamp("2026-10-04 12:00", tz=UTC), freq="6h")
    assert [len(x.runs) for x in loads] == [10, 7]
    assert sum(x.inserted for x in loads) == len(runs) * 60
    got = _rows(
        db,
        "SELECT availability_rule, bool_and(available_at = run_init + interval '8 h') AS ok, "
        "min(run_init) AS lo, max(run_init) AS hi, count(DISTINCT ingestion_run_id) AS n "
        "FROM weather_forecasts GROUP BY 1",
    )
    assert [(r.availability_rule, r.ok, r.n) for r in got] == [(RULE_BACKFILL, True, 2)]
    assert (pd.Timestamp(got[0].lo), pd.Timestamp(got[0].hi)) == (runs[0], runs[-1])
    sources = _rows(db, "SELECT DISTINCT source FROM ingestion_runs")
    assert [r.source for r in sources] == [SOURCE_BACKFILL]
    assert backfill_gfs(db, cfg, client, now=now) == []  # nothing left


def _rules(db: Engine) -> dict[pd.Timestamp, tuple[str, pd.Timestamp]]:
    rows = _rows(
        db,
        "SELECT DISTINCT run_init, availability_rule, available_at FROM weather_forecasts",
    )
    return {
        pd.Timestamp(r.run_init): (r.availability_rule, pd.Timestamp(r.available_at)) for r in rows
    }


def test_live_rule_waits_for_both_domains_after_the_handover(
    db: Engine, setup: tuple[AppConfig, Fake, OpenMeteoClient]
) -> None:
    cfg, fake, client = setup
    d = "2026-10-04"
    t0 = pd.Timestamp(f"{d} 12:40", tz=UTC)  # the poller's first metadata read
    backfill_gfs(db, cfg, client, now=t0 - MIN)  # no listing yet: runs a day old, to 3 Oct 12Z
    assert max(_rules(db)) == pd.Timestamp("2026-10-03 12:00", tz=UTC)
    fake.meta = {
        "ncep_gfs013": pd.Timestamp(f"{d} 06:00", tz=UTC),
        "ncep_gfs025": pd.Timestamp(f"{d} 00:00", tz=UTC),
    }
    record_listings(db, cfg, client, now=t0)
    # The handover: runs usable under 8 h by t0 (to 4 Oct 00Z) stay the backfill's, so the
    # 00Z run both domains list is not the live rule's, and the 06Z waits for gfs025.
    assert due_live_runs(db, cfg, t0 + 30 * MIN) == []
    fake.meta["ncep_gfs025"] = pd.Timestamp(f"{d} 06:00", tz=UTC)
    t3 = pd.Timestamp(f"{d} 13:30", tz=UTC)
    record_listings(db, cfg, client, now=t3)
    assert due_live_runs(db, cfg, t3 + 29 * MIN) == []  # listed less than 30 minutes ago
    assert due_live_runs(db, cfg, t3 + 30 * MIN) == []  # under 9 h after its initialisation
    t4 = pd.Timestamp(f"{d} 15:00", tz=UTC)
    assert due_live_runs(db, cfg, t4 - MIN) == []
    due = due_live_runs(db, cfg, t4)
    assert due == [pd.Timestamp(f"{d} 06:00", tz=UTC)]
    load = store_live_runs(db, cfg, client, t4, due)
    assert load is not None and load.inserted == 60
    assert _rows(db, "SELECT DISTINCT source FROM ingestion_runs WHERE source = :s", s=SOURCE_LIVE)

    # A day later the backfill stores the handover's runs at 8 h, and none after them.
    t5 = pd.Timestamp("2026-10-05 03:00", tz=UTC)
    loads = backfill_gfs(db, cfg, client, now=t5)
    assert [r for x in loads for r in x.runs] == [
        pd.Timestamp("2026-10-03 18:00", tz=UTC),
        pd.Timestamp(f"{d} 00:00", tz=UTC),
    ]
    assert backfill_gfs(db, cfg, client, now=t5 + 24 * H) == []

    # Runs whose own listing was missed (the worker was down) are due once a later run is
    # listed, and stored late.
    fake.meta = {k: pd.Timestamp(f"{d} 18:00", tz=UTC) for k in fake.meta}
    record_listings(db, cfg, client, now=t5)
    assert due_live_runs(db, cfg, t5 + 29 * MIN) == []  # past 9 h, listed under 30 min ago
    due = due_live_runs(db, cfg, t5 + 30 * MIN)
    assert due == [pd.Timestamp(f"{d} 12:00", tz=UTC), pd.Timestamp(f"{d} 18:00", tz=UTC)]
    store_live_runs(db, cfg, client, t5 + 30 * MIN, due)
    rules = _rules(db)
    assert {r: rules[r][0] for r in rules if r >= pd.Timestamp("2026-10-03 12:00", tz=UTC)} == {
        pd.Timestamp("2026-10-03 12:00", tz=UTC): RULE_BACKFILL,
        pd.Timestamp("2026-10-03 18:00", tz=UTC): RULE_BACKFILL,
        pd.Timestamp(f"{d} 00:00", tz=UTC): RULE_BACKFILL,
        pd.Timestamp(f"{d} 06:00", tz=UTC): RULE_LIVE,
        pd.Timestamp(f"{d} 12:00", tz=UTC): RULE_LIVE,
        pd.Timestamp(f"{d} 18:00", tz=UTC): RULE_LIVE,
    }
    assert rules[pd.Timestamp(f"{d} 06:00", tz=UTC)][1] == t4
    assert rules[pd.Timestamp(f"{d} 18:00", tz=UTC)][1] == t5 + 30 * MIN
    listings = _rows(db, "SELECT count(*) AS n FROM gfs_run_listings")
    assert listings[0].n == 5
    with pytest.raises(ValueError, match="cannot be stored before"):
        store_live_runs(db, cfg, client, t5, [pd.Timestamp("2026-10-05 00:00", tz=UTC)])

    # Each live run is fetched again 6 h after it was stored, once.
    assert due_refetches(db, cfg, t4 + 6 * H - MIN) == []
    assert due_refetches(db, cfg, t4 + 6 * H) == [pd.Timestamp(f"{d} 06:00", tz=UTC)]
    check = refetch_gfs(db, cfg, client, [pd.Timestamp(f"{d} 06:00", tz=UTC)], "refetch",
                        SOURCE_LIVE)  # fmt: skip
    assert (check.inserted, check.differing) == (60, 0)
    assert due_refetches(db, cfg, t5 + 6 * H) == []
    assert len(due_refetches(db, cfg, t5 + 30 * MIN + 6 * H)) == 2


def test_a_partly_stored_run_is_completed_and_never_blocks_later_runs(
    db: Engine, setup: tuple[AppConfig, Fake, OpenMeteoClient]
) -> None:
    cfg, fake, client = setup
    r1, r2 = pd.Timestamp("2026-10-04 06:00", tz=UTC), pd.Timestamp("2026-10-04 12:00", tz=UTC)

    def tick(now: pd.Timestamp, run: pd.Timestamp) -> tuple[list[pd.Timestamp], int]:
        fake.meta = dict.fromkeys(cfg.live.gfs_meta.domains, run)
        record_listings(db, cfg, client, now=now)
        due = due_live_runs(db, cfg, now)
        load = store_live_runs(db, cfg, client, now, due)
        return due, 0 if load is None else load.inserted

    def times(run: pd.Timestamp) -> dict[pd.Timestamp, int]:
        rows = _rows(db, "SELECT available_at, count(*) AS n FROM weather_forecasts "
                         "WHERE run_init = :r GROUP BY 1", r=run.to_pydatetime())  # fmt: skip
        return {pd.Timestamp(x.available_at): x.n for x in rows}

    assert tick(pd.Timestamp("2026-10-04 10:40", tz=UTC), r1)[1] == 0  # sets the handover
    t1 = pd.Timestamp("2026-10-04 15:00", tz=UTC)
    fake.hole = "2026-10-05T08:00"  # one hour of r1, missing at the five sites
    assert tick(t1, r1) == ([r1], 55)
    # Still missing five minutes later, the other values revised: the stored rows stay.
    fake.bump = 0.5
    assert tick(t1 + 5 * MIN, r1) == ([r1], 0)
    assert times(r1) == {t1: 55}
    # The next run, listed 30 minutes before its 9-hour mark, is stored at it although the
    # first still has its hole.
    t2 = pd.Timestamp("2026-10-04 21:00", tz=UTC)
    assert tick(t2 - 30 * MIN, r2) == ([r1], 0)
    assert tick(t2, r2) == ([r1, r2], 60)
    assert times(r2) == {t2: 60}
    # The hole is filled: its rows are usable from that check, the others keep their time.
    fake.hole = None
    t3 = t2 + 5 * MIN
    assert tick(t3, r2) == ([r1], 5)
    assert times(r1) == {t1: 55, t3: 5}
    assert tick(t3 + 5 * MIN, r2) == ([], 0)


def test_a_run_with_a_lasting_hole_is_let_go_once_it_holds_no_future_hour(
    db: Engine, setup: tuple[AppConfig, Fake, OpenMeteoClient]
) -> None:
    cfg, fake, client = setup
    run = pd.Timestamp("2026-10-04 06:00", tz=UTC)
    fake.meta = dict.fromkeys(cfg.live.gfs_meta.domains, run)
    record_listings(db, cfg, client, now=pd.Timestamp("2026-10-04 10:40", tz=UTC))
    t1 = pd.Timestamp("2026-10-04 15:00", tz=UTC)
    fake.hole = "2026-10-05T08:00"
    store_live_runs(db, cfg, client, t1, [run])
    last = pd.Timedelta(days=max(cfg.weather.forecasts.offsets_days)) + 5 * H  # its last hour
    assert due_live_runs(db, cfg, run + last - MIN) == [run]
    assert due_live_runs(db, cfg, run + last) == []


def test_refetch_logs_every_value_and_counts_revisions(
    db: Engine, setup: tuple[AppConfig, Fake, OpenMeteoClient]
) -> None:
    cfg, fake, client = setup
    backfill_gfs(db, cfg, client, now=pd.Timestamp("2026-10-03 01:00", tz=UTC))
    runs = [SPLIT, SPLIT + 6 * H]
    same = refetch_gfs(db, cfg, client, runs, "refetch", SOURCE_LIVE)
    assert (same.inserted, same.differing) == (120, 0)
    fake.bump = 0.1
    revised = refetch_gfs(db, cfg, client, runs, "refetch", SOURCE_LIVE)
    assert (revised.inserted, revised.differing) == (120, 120)
    stored = _rows(db, "SELECT count(*) AS n FROM weather_forecasts WHERE run_init = ANY(:r)",
                   r=[r.to_pydatetime() for r in runs])  # fmt: skip
    assert stored[0].n == 120
    log = _rows(
        db,
        "SELECT purpose, count(*) AS n FROM weather_forecast_fetches GROUP BY purpose",
    )
    assert [(r.purpose, r.n) for r in log] == [("refetch", 240)]


def test_era5_stores_complete_hours_in_order(
    db: Engine, setup: tuple[AppConfig, Fake, OpenMeteoClient]
) -> None:
    cfg, fake, client = setup
    fake.null_after = pd.Timestamp("2026-10-02 05:00", tz=UTC)
    load = ingest_era5(db, cfg, client, today=dt.date(2026, 10, 3))
    first = pd.Timestamp("2026-09-30 14:00", tz=UTC)
    n_hours = int((fake.null_after - first) / H)
    assert load is not None and load.inserted == 5 * n_hours
    span = _rows(
        db, "SELECT min(valid_time) AS lo, max(valid_time) AS hi FROM weather_observations"
    )
    assert (pd.Timestamp(span[0].lo), pd.Timestamp(span[0].hi)) == (first, fake.null_after - H)

    fake.null_after = None
    fake.bump = 0.5  # the stored hours were revised meanwhile; new hours just appear
    more = ingest_era5(db, cfg, client, today=dt.date(2026, 10, 3))
    assert more is not None and more.inserted == 5 * 43  # 2 Oct 05:00 -> 3 Oct 23:00
    check = refetch_era5(db, cfg, client, first, first + 2 * H, "refetch", SOURCE_BACKFILL)
    assert (check.inserted, check.differing) == (15, 15)
