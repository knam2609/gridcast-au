"""M7 step 2: the official layer (MMSDM months after the holdout) and the layer's checks."""

from __future__ import annotations

import datetime as dt
import io
import zipfile
from pathlib import Path

import httpx
import pandas as pd
import pytest
from sqlalchemy import Engine

from gridcast.config import AppConfig, load_config, load_market_limits
from gridcast.database.load import StoredRowConflict
from gridcast.ingestion.nemweb import NemwebClient, month_dir_url
from gridcast.ingestion.open_meteo import OpenMeteoClient
from gridcast.live.dispatch import ingest_daily_archive
from gridcast.live.official import ingest_official_month
from gridcast.live.weather import backfill_gfs, ingest_era5, refetch_gfs
from gridcast.validation.checks import (
    ALL_CHECKS,
    RECEIVED_CHECKS,
    check_params,
    run_check,
    run_received_checks,
)
from tests.integration.test_live_dispatch import COLS, REGIONS, _day_start, _rows, _setup
from tests.integration.test_live_weather import Fake
from tests.mms_fixtures import PRICE_COLS, mms_lines
from tests.open_meteo_fixtures import om_config

pytestmark = pytest.mark.integration

BASE = "https://nemweb.test/Data_Archive/Wholesale_Electricity/MMSDM/"
OCT = dt.date(2026, 10, 1)
N_OCT = 31 * 288


def _month_client(
    tmp_path: Path, days: int = 31, changed: int | None = None
) -> tuple[AppConfig, NemwebClient]:
    """A fake MMSDM serving October 2026 for VIC1 (DISPATCHREGIONSUM with supply columns)."""
    merged, prices = [], []
    for k in range(days):  # the same rows as the daily archives of tests/.../test_live_dispatch
        rs, pr = _rows(_day_start(OCT + dt.timedelta(days=k)), 288)
        merged += rs
        prices += pr
    if changed is not None:  # MMSDM revised one interval's demand
        merged[changed]["TOTALDEMAND"] = "1234.50"
    files = {
        "PUBLIC_ARCHIVE#DISPATCHREGIONSUM#FILE01#202610010000.zip": mms_lines(
            "DISPATCH", "REGIONSUM", "9", COLS, merged
        ),
        "PUBLIC_ARCHIVE#DISPATCHPRICE#FILE01#202610010000.zip": mms_lines(
            "DISPATCH", "PRICE", "5", PRICE_COLS, prices
        ),
    }
    blobs = {}
    for name, lines in files.items():
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr(name.split("#")[1] + ".CSV", "\r\n".join(lines) + "\r\n")
        blobs[name] = buf.getvalue()
    page = month_dir_url(BASE, 2026, 10)
    path = httpx.URL(page).path
    listing = "".join(f'<A HREF="{path}{n.replace("#", "%23")}">{n}</A>' for n in blobs)

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == page:
            return httpx.Response(200, text=listing)
        for name, blob in blobs.items():
            if url.endswith(name.replace("#", "%23")) or url.endswith(name):
                return httpx.Response(200, content=blob)
        return httpx.Response(404)

    cfg = load_config()
    src = cfg.sources.mmsdm.model_copy(update={"base_url": BASE, "request_delay_seconds": 0.0})
    return cfg, NemwebClient(src, tmp_path / "raw", transport=httpx.MockTransport(handler))


def test_official_month_loads_once(db: Engine, tmp_path: Path) -> None:
    cfg, client = _month_client(tmp_path)
    out = ingest_official_month(db, cfg, client, OCT, list(REGIONS))
    assert [(m.table, m.inserted, m.already_stored) for m in out] == [
        ("market_official", N_OCT, 0),
        ("generation_official", N_OCT * 4, 0),
    ]
    again = ingest_official_month(db, cfg, client, OCT, list(REGIONS))
    assert [(m.inserted, m.already_stored) for m in again] == [(0, N_OCT), (0, N_OCT * 4)]

    cfg2, revised = _month_client(tmp_path / "revised", changed=5)
    with pytest.raises(StoredRowConflict):
        ingest_official_month(db, cfg2, revised, OCT, list(REGIONS))


def test_official_refuses_holdout_months_and_partial_months(db: Engine, tmp_path: Path) -> None:
    cfg, client = _month_client(tmp_path, days=30)
    with pytest.raises(ValueError, match="before the post-holdout period"):
        ingest_official_month(db, cfg, client, dt.date(2026, 9, 1), list(REGIONS))
    with pytest.raises(ValueError, match="expected the 8928 of the month"):
        ingest_official_month(db, cfg, client, OCT, list(REGIONS))


def _results(db: Engine, cfg: AppConfig) -> dict[str, int]:
    out = run_received_checks(
        db, cfg, load_market_limits(cfg), list(REGIONS), dt.date(2026, 10, 3), persist=False
    )
    assert {r.check_name for r in out} == {c.name for c in RECEIVED_CHECKS}
    return {r.check_name: r.n_violations for r in out}


def test_layer_checks(db: Engine, tmp_path: Path) -> None:
    cfg, fake_nemweb, nemweb = _setup(tmp_path)
    for k in (0, 1, 3):  # 4 Oct missing
        fake_nemweb.add_day(OCT + dt.timedelta(days=k))
    ingest_daily_archive(db, cfg, [OCT, OCT + dt.timedelta(days=1)], list(REGIONS), nemweb)
    fake_om = Fake()
    om = OpenMeteoClient(om_config(), tmp_path / "om", transport=httpx.MockTransport(fake_om))
    backfill_gfs(db, cfg, om, now=pd.Timestamp("2026-10-03 13:00", tz="UTC"))
    ingest_era5(db, cfg, om, today=dt.date(2026, 10, 2))

    clean = _results(db, cfg)
    failing = {name for name, n in clean.items() if n}
    assert failing == set(), {k: clean[k] for k in failing}

    # milestone 1's run over its own window leaves the layer's rows alone
    sep = dt.date(2026, 9, 1)
    params = check_params(cfg, load_market_limits(cfg), "VIC1", sep, sep)
    for name in ("implausible_timestamps", "daily_report_days", "weather_stale"):
        check = next(c for c in ALL_CHECKS if c.name == name)
        assert run_check(db, check, params).n_violations == 0, name

    # a missing day, a revised GFS run and a revised official interval are all found
    ingest_daily_archive(db, cfg, [OCT + dt.timedelta(days=3)], list(REGIONS), nemweb)
    fake_om.bump = 0.2
    refetch_gfs(db, cfg, om, [pd.Timestamp("2026-09-30 12:00", tz="UTC")], "refetch", "test")
    cfg_m, month = _month_client(tmp_path / "mmsdm", changed=3)
    ingest_official_month(db, cfg_m, month, OCT, list(REGIONS))
    found = _results(db, cfg)
    assert found["received_market_gaps"] == 288 * 4
    assert found["weather_fetch_revisions"] == 60
    # 1 interval's demand differs; the official month has 28 days the layer lacks
    assert found["received_revisions"] == 1 + 28 * 288 + 28 * 288 * 4
    assert found["weather_run_timing"] == 0
