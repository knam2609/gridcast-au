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
        self.inner = FakeOpenMeteo(self._mutate)

    def _mutate(self, request: httpx.Request, payload: dict[str, Any]) -> dict[str, Any]:
        hourly = payload["hourly"]
        for col, values in hourly.items():
            if col.startswith("temperature_2m"):
                hourly[col] = [v + self.bump for v in values]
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


def test_live_rule_waits_for_both_domains(
    db: Engine, setup: tuple[AppConfig, Fake, OpenMeteoClient]
) -> None:
    cfg, fake, client = setup
    backfill_gfs(db, cfg, client, now=pd.Timestamp("2026-10-05 13:00", tz=UTC))  # to 4 Oct 12Z
    t1 = pd.Timestamp("2026-10-05 12:40", tz=UTC)
    fake.meta = {
        "ncep_gfs013": pd.Timestamp("2026-10-05 06:00", tz=UTC),
        "ncep_gfs025": pd.Timestamp("2026-10-05 00:00", tz=UTC),
    }
    record_listings(db, cfg, client, now=t1)
    assert due_live_runs(db, cfg, t1 + 29 * MIN) == []  # listed less than 30 minutes ago
    t2 = t1 + 30 * MIN
    due = due_live_runs(db, cfg, t2)
    # 4 Oct 18Z was never listed (missed): due too, since a later run is listed
    assert due == [
        pd.Timestamp("2026-10-04 18:00", tz=UTC),
        pd.Timestamp("2026-10-05 00:00", tz=UTC),
    ]
    load = store_live_runs(db, cfg, client, t2, due)
    assert load is not None and load.inserted == 120
    rows = _rows(
        db,
        "SELECT DISTINCT availability_rule, available_at FROM weather_forecasts "
        "WHERE run_init >= '2026-10-04 18:00+00'",
    )
    assert [(r.availability_rule, pd.Timestamp(r.available_at)) for r in rows] == [(RULE_LIVE, t2)]
    assert _rows(db, "SELECT DISTINCT source FROM ingestion_runs WHERE source = :s", s=SOURCE_LIVE)
    # the newer run of one domain waits for the other's listing
    fake.meta["ncep_gfs025"] = pd.Timestamp("2026-10-05 06:00", tz=UTC)
    t3 = pd.Timestamp("2026-10-05 13:30", tz=UTC)
    record_listings(db, cfg, client, now=t3)
    assert due_live_runs(db, cfg, t3 + 10 * MIN) == []
    assert due_live_runs(db, cfg, t3 + 30 * MIN) == [pd.Timestamp("2026-10-05 06:00", tz=UTC)]
    listings = _rows(db, "SELECT count(*) AS n FROM gfs_run_listings")
    assert listings[0].n == 3
    with pytest.raises(ValueError, match="cannot be stored before"):
        store_live_runs(db, cfg, client, t3, [pd.Timestamp("2026-10-05 12:00", tz=UTC)])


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
