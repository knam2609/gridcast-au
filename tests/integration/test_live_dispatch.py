"""M7 step 2: as-received market and generation rows (daily archive and current reports)."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import httpx
import pytest
from sqlalchemy import Engine, text

from gridcast.config import AppConfig, DailyReportsConfig, load_config
from gridcast.database.load import StoredRowConflict
from gridcast.ingestion.nemweb import NemwebClient
from gridcast.live.dispatch import (
    MARKET,
    SOURCE_CURRENT,
    SOURCE_DAILY,
    ingest_current,
    ingest_daily_archive,
    stored_days,
)
from tests.mms_fixtures import (
    GENERATION_V9_COLS,
    PRICE_COLS,
    REGIONSUM_COLS,
    generation_rows,
    price_rows,
    regionsum_rows,
    report_lines,
    write_daily_archive,
    write_zip,
)

pytestmark = pytest.mark.integration

DAILY_URL = "https://nemweb.test/Reports/Archive/DispatchIS_Reports/"
CURRENT_URL = "https://nemweb.test/Reports/Current/DispatchIS_Reports/"
REGIONS = ("VIC1",)
COLS = [*REGIONSUM_COLS, *(c for c in GENERATION_V9_COLS if c not in REGIONSUM_COLS)]
OCT1 = dt.date(2026, 10, 1)


def _rows(first_end: dt.datetime, n: int, demand: float = 4000) -> tuple[list, list]:  # type: ignore[type-arg]
    rs = regionsum_rows(first_end, n, REGIONS, base=demand)
    gen = generation_rows(first_end, n, REGIONS)
    merged = [{**g, **r} for r, g in zip(rs, gen, strict=True)]
    return merged, price_rows(first_end, n, REGIONS)


def _day_start(day: dt.date) -> dt.datetime:
    return dt.datetime.combine(day, dt.time(0, 5))


class FakeNemweb:
    def __init__(self, tmp_path: Path) -> None:
        self.tmp = tmp_path
        self.daily: dict[str, bytes] = {}
        self.current: dict[str, bytes] = {}

    def add_day(self, day: dt.date, demand: float = 4000) -> None:
        rs, pr = _rows(_day_start(day), 288, demand)
        name = f"PUBLIC_DISPATCHIS_{day:%Y%m%d}.zip"
        path = write_daily_archive(self.tmp / "src" / name, rs, pr, regionsum_cols=COLS)
        self.daily[name] = path.read_bytes()

    def add_current(self, end: dt.datetime) -> None:
        rs, pr = _rows(end, 1)
        stamp = f"{end:%Y%m%d%H%M}"
        name = f"PUBLIC_DISPATCHIS_{stamp}_0000000500{len(self.current):06d}.zip"
        lines = report_lines(
            [("DISPATCH", "PRICE", "5", PRICE_COLS, pr), ("DISPATCH", "REGIONSUM", "9", COLS, rs)]
        )
        path = write_zip(self.tmp / "src" / name, name.replace(".zip", ".CSV"), lines)
        self.current[name] = path.read_bytes()

    def handler(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == DAILY_URL:
            return httpx.Response(200, text=_listing("ARCHIVE", self.daily))
        if url == CURRENT_URL:
            return httpx.Response(200, text=_listing("CURRENT", self.current))
        name = url.rsplit("/", 1)[-1]
        blob = self.daily.get(name) or self.current.get(name)
        return httpx.Response(200, content=blob) if blob else httpx.Response(404)


def _listing(folder: str, files: dict[str, bytes]) -> str:
    return "".join(f'<A HREF="/Reports/{folder}/DispatchIS_Reports/{n}">{n}</A><br>' for n in files)


def _setup(tmp_path: Path) -> tuple[AppConfig, FakeNemweb, NemwebClient]:
    cfg = load_config()
    cfg.sources.nemweb_daily = DailyReportsConfig(listing_url=DAILY_URL)
    cfg.live = cfg.live.model_copy(update={"current_reports_url": CURRENT_URL})
    fake = FakeNemweb(tmp_path)
    src = cfg.sources.mmsdm.model_copy(update={"request_delay_seconds": 0.0})
    client = NemwebClient(src, tmp_path / "raw", transport=httpx.MockTransport(fake.handler))
    return cfg, fake, client


def _scalar(db: Engine, sql: str) -> object:
    with db.connect() as conn:
        return conn.execute(text(sql)).scalar_one()


def test_daily_archive_then_current_reports(db: Engine, tmp_path: Path) -> None:
    cfg, fake, client = _setup(tmp_path)
    days = [OCT1, OCT1 + dt.timedelta(days=1)]
    for day in days:
        fake.add_day(day)
    batches = ingest_daily_archive(db, cfg, days, list(REGIONS), client)
    assert [(b.source, b.dataset, b.inserted, b.already_stored) for b in batches] == [
        (SOURCE_DAILY, MARKET, 576, 0),
        (SOURCE_DAILY, "generation_intervals", 576 * 4, 0),
    ]
    assert {b.period_month for b in batches} == {OCT1}
    assert stored_days(db, list(REGIONS), OCT1, days[-1] + dt.timedelta(days=1)) == set(days)

    # The current reports list the archive's last interval (stored) and three new ones.
    last = _day_start(days[-1]) + dt.timedelta(minutes=5 * 287)
    for k in range(4):
        fake.add_current(last + dt.timedelta(minutes=5 * k))
    batches = ingest_current(db, cfg, list(REGIONS), client)
    assert [(b.source, b.dataset, b.inserted) for b in batches] == [
        (SOURCE_CURRENT, MARKET, 3),
        (SOURCE_CURRENT, "generation_intervals", 12),
    ]
    assert ingest_current(db, cfg, list(REGIONS), client) == []
    assert _scalar(db, "SELECT count(*) FROM market_intervals") == 579
    assert _scalar(db, "SELECT max(loaded_at) > min(loaded_at) FROM market_intervals") is True

    # Loading a stored day again changes nothing.
    again = ingest_daily_archive(db, cfg, [OCT1], list(REGIONS), client)
    assert [(b.inserted, b.already_stored) for b in again] == [(0, 288), (0, 288 * 4)]
    assert _scalar(db, "SELECT count(*) FROM ingestion_runs WHERE status <> 'success'") == 0


def test_a_differing_row_is_refused_and_nothing_stored(db: Engine, tmp_path: Path) -> None:
    cfg, fake, client = _setup(tmp_path)
    fake.add_day(OCT1)
    ingest_daily_archive(db, cfg, [OCT1], list(REGIONS), client)

    cfg2, fake2, client2 = _setup(tmp_path / "second")
    fake2.add_day(OCT1, demand=4001)  # a revised day
    fake2.add_day(OCT1 + dt.timedelta(days=1))
    with pytest.raises(StoredRowConflict, match="288 row"):
        ingest_daily_archive(db, cfg2, [OCT1, OCT1 + dt.timedelta(days=1)], list(REGIONS), client2)
    assert _scalar(db, "SELECT count(*) FROM market_intervals") == 288
    assert _scalar(db, "SELECT count(*) FROM generation_intervals") == 288 * 4
    failed = _scalar(db, "SELECT count(*) FROM ingestion_runs WHERE status = 'failed'")
    assert failed == 2


def test_days_before_the_layer_are_refused(db: Engine, tmp_path: Path) -> None:
    cfg, fake, client = _setup(tmp_path)
    sep30 = OCT1 - dt.timedelta(days=1)
    fake.add_day(sep30)
    with pytest.raises(ValueError, match="not part of the as-received layer"):
        ingest_daily_archive(db, cfg, [sep30], list(REGIONS), client)
    assert _scalar(db, "SELECT count(*) FROM market_intervals") == 0
