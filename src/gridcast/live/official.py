"""The official layer: MMSDM's months after the holdout (M7 plan §2.2).

``market_official`` and ``generation_official`` hold AEMO's monthly MMSDM archive for the
post-holdout months, parsed by the frozen milestone 1 (market) and milestone 4 (supply) code.
They give the actuals at the judgment and the revision report (as received against
official). A month is loaded once its archive is published; its rows are never changed, so
loading it again stores nothing unless it differs, which fails the load.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd
from sqlalchemy import Engine

from gridcast.config import AppConfig
from gridcast.database.load import (
    GENERATION_COLUMNS,
    MARKET_COLUMNS,
    ensure_regions,
    finish_ingestion_run,
    insert_new,
    start_ingestion_run,
)
from gridcast.ingestion import generation
from gridcast.ingestion.dispatch import DISPATCHPRICE, DISPATCHREGIONSUM
from gridcast.ingestion.nemweb import DownloadedFile, NemwebClient
from gridcast.ingestion.pipeline import _file_records, transform_month
from gridcast.live.layers import month_last_day
from gridcast.logs import get_logger
from gridcast.timeutils import INTERVAL, NEM_TZ

log = get_logger(__name__)

SOURCE = "mmsdm"
TABLES = {"market_intervals": "market_official", "generation_intervals": "generation_official"}


@dataclass(frozen=True, slots=True)
class OfficialMonth:
    period: dt.date
    table: str
    run_id: int
    rows: int
    inserted: int
    already_stored: int


def month_ends(period: dt.date) -> pd.DatetimeIndex:
    """UTC ends of every interval of a NEM month (00:05 on the 1st → 24:00 on its last day)."""
    start = pd.Timestamp(dt.datetime.combine(period, dt.time(), tzinfo=NEM_TZ)).tz_convert("UTC")
    end = pd.Timestamp(
        dt.datetime.combine(month_last_day(period) + dt.timedelta(days=1), dt.time(), tzinfo=NEM_TZ)
    ).tz_convert("UTC")
    return pd.date_range(start + INTERVAL, end, freq=INTERVAL)


def check_complete(
    market: pd.DataFrame, gen: pd.DataFrame, period: dt.date, regions: Sequence[str]
) -> None:
    """Every region has every interval of the month, in the market rows and in each
    required supply kind."""
    expected = month_ends(period)
    for region in regions:
        series = {"market": market.loc[market["region_id"] == region, "interval_end"]}
        for kind in generation.REQUIRED_KINDS:
            mask = (gen["region_id"] == region) & (gen["kind"] == kind)
            series[kind] = gen.loc[mask, "interval_end"]
        for what, ends in series.items():
            got = pd.DatetimeIndex(ends).sort_values()
            if not got.equals(expected):
                raise ValueError(
                    f"{period:%Y-%m} {region} {what}: {len(got)} intervals, expected the "
                    f"{len(expected)} of the month"
                )


def ingest_official_month(
    engine: Engine,
    cfg: AppConfig,
    client: NemwebClient,
    period: dt.date,
    regions: Sequence[str],
) -> list[OfficialMonth]:
    """Load one post-holdout MMSDM month into the official tables (both or neither)."""
    period = period.replace(day=1)
    if period < cfg.live.start.replace(day=1):
        raise ValueError(
            f"{period:%Y-%m} is before the post-holdout period; milestone 1's months load "
            "with `gridcast ingest`"
        )
    demand_files = client.fetch_month(DISPATCHREGIONSUM.name, period.year, period.month)
    price_files = client.fetch_month(DISPATCHPRICE.name, period.year, period.month)
    downloads: list[DownloadedFile] = [*demand_files, *price_files]
    market, demand, price = transform_month(
        [d.path for d in demand_files], [d.path for d in price_files], regions
    )
    gen = generation.extract_generation([d.path for d in demand_files], regions)
    check_complete(market, gen.frame, period, regions)
    parts = [
        ("market_intervals", market, MARKET_COLUMNS, ("region_id", "interval_end"),
         demand.rows_parsed + price.rows_parsed),
        ("generation_intervals", gen.frame, GENERATION_COLUMNS,
         ("region_id", "interval_end", "kind"), gen.rows_parsed),
    ]  # fmt: skip
    with engine.begin() as conn:
        ensure_regions(conn, cfg)
        run_ids = [start_ingestion_run(conn, SOURCE, TABLES[p[0]], period) for p in parts]
    records = _file_records(downloads)
    out: list[OfficialMonth] = []
    try:
        with engine.begin() as conn:
            for (dataset, frame, columns, key, n_parsed), run_id in zip(
                parts, run_ids, strict=True
            ):
                table = TABLES[dataset]
                inserted, same = insert_new(conn, table, frame, columns, key, run_id)
                finish_ingestion_run(
                    conn,
                    run_id,
                    status="success",
                    files=records,
                    rows_parsed=n_parsed,
                    duplicates_dropped=None,
                    rows_loaded=inserted,
                )
                out.append(OfficialMonth(period, table, run_id, len(frame), inserted, same))
    except Exception as exc:
        with engine.begin() as conn:
            for run_id in run_ids:
                finish_ingestion_run(
                    conn,
                    run_id,
                    status="failed",
                    files=records,
                    error=f"{type(exc).__name__}: {exc}"[:4000],
                )
        raise
    for m in out:
        log.info("official.stored", month=f"{period:%Y-%m}", table=m.table, inserted=m.inserted)
    return out
