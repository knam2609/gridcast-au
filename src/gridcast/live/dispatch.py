"""As-received market and generation rows from NEMWeb's dispatch reports (M7 plan §2.2).

The same five-minute dispatch reports come from two places (step 1: the inner files are
byte-identical):

* the **daily archive** (source ``nemweb_daily``): one zip per NEM day, published at about
  01:00 NEM two days after the day. The backfill reads it.
* the **current reports** (source ``nemweb_current``): one zip per interval, about two days
  listed. The live worker reads them, and the backfill reads the days the archive lacks yet.

Both are parsed by the frozen milestone 1 (``DISPATCH.REGIONSUM``, ``DISPATCH.PRICE``) and
milestone 4 (supply) code. Rows are inserted once and never changed: an interval already
stored must equal the new one in every column, otherwise the load fails and stores nothing.
Each load is recorded in ``ingestion_runs``, one row per dataset and NEM month.
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urljoin

import pandas as pd
from sqlalchemy import Engine, text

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
from gridcast.ingestion.daily import day_interval_ends
from gridcast.ingestion.daily import transform_day as market_day
from gridcast.ingestion.nemweb import ArchiveFile, DownloadedFile, NemwebClient
from gridcast.ingestion.pipeline import _file_records, transform_month
from gridcast.live.layers import first_interval_end
from gridcast.logs import get_logger
from gridcast.timeutils import INTERVAL, NEM_TZ

log = get_logger(__name__)

SOURCE_DAILY = "nemweb_daily"
SOURCE_CURRENT = "nemweb_current"
MARKET = "market_intervals"
GENERATION = "generation_intervals"
CURRENT_DIR = "nemweb_current"
_CURRENT_RE = re.compile(r"^PUBLIC_DISPATCHIS_(?P<stamp>\d{12})_(?P<seq>\d+)\.zip$", re.I)
_HREF_RE = re.compile(r'href="([^"]+)"', re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class Parsed:
    """Validated rows of some dispatch report files."""

    market: pd.DataFrame
    generation: pd.DataFrame
    rows_parsed: dict[str, int]  # dataset -> source rows parsed


@dataclass(frozen=True, slots=True)
class StoredBatch:
    """One ingestion run: a dataset's rows of one NEM month from one load."""

    source: str
    dataset: str
    period_month: dt.date
    run_id: int
    rows: int
    inserted: int
    already_stored: int


def nem_day(interval_end: pd.Series | pd.DatetimeIndex) -> pd.Series:
    """NEM-time day of each interval (the day ending 24:00 holds the interval ending then)."""
    ends = pd.Series(pd.DatetimeIndex(interval_end))
    return (ends - INTERVAL).dt.tz_convert(NEM_TZ).dt.date


def parse_daily(path: Path, day: dt.date, regions: Sequence[str]) -> Parsed:
    """One daily archive: every region's 288 market intervals and required supply kinds."""
    market, n_market = market_day(path, day, regions)
    gen, n_gen = generation.transform_day(path, day, regions)
    return Parsed(market, gen, {MARKET: n_market, GENERATION: n_gen})


def parse_current(paths: Sequence[Path], regions: Sequence[str]) -> Parsed:
    """Current five-minute report files (any number of intervals)."""
    market, demand, price = transform_month(paths, paths, regions)
    gen = generation.extract_generation(paths, regions)
    return Parsed(
        market,
        gen.frame,
        {MARKET: demand.rows_parsed + price.rows_parsed, GENERATION: gen.rows_parsed},
    )


def _month(day: dt.date) -> dt.date:
    return day.replace(day=1)


def store(
    engine: Engine,
    cfg: AppConfig,
    source: str,
    parsed: Parsed,
    downloads: Sequence[DownloadedFile],
) -> list[StoredBatch]:
    """Insert the parsed rows (one transaction for both datasets and every month).

    Refuses any interval before the layer. Ingestion runs are opened first and marked
    failed, with the error, if the load fails.
    """
    first = first_interval_end(cfg)
    frames = {MARKET: parsed.market, GENERATION: parsed.generation}
    for dataset, frame in frames.items():
        if not frame.empty and frame["interval_end"].min() < first:
            raise ValueError(
                f"{dataset}: intervals before {first} are not part of the as-received layer"
            )
    parts: list[tuple[str, dt.date, pd.DataFrame]] = []
    for dataset, frame in frames.items():
        if frame.empty:
            continue
        months = nem_day(frame["interval_end"]).map(_month).to_numpy()
        for month in sorted(set(months)):
            parts.append((dataset, month, frame[months == month]))
    if not parts:
        return []
    with engine.begin() as conn:
        ensure_regions(conn, cfg)
        run_ids = [start_ingestion_run(conn, source, d, m) for d, m, _ in parts]
    records = _file_records(downloads)
    batches: list[StoredBatch] = []
    try:
        with engine.begin() as conn:
            for (dataset, month, frame), run_id in zip(parts, run_ids, strict=True):
                columns = MARKET_COLUMNS if dataset == MARKET else GENERATION_COLUMNS
                key = (
                    ("region_id", "interval_end")
                    if dataset == MARKET
                    else ("region_id", "interval_end", "kind")
                )
                inserted, same = insert_new(conn, dataset, frame, columns, key, run_id)
                finish_ingestion_run(
                    conn,
                    run_id,
                    status="success",
                    files=records,
                    rows_parsed=parsed.rows_parsed[dataset],
                    duplicates_dropped=None,
                    rows_loaded=inserted,
                )
                batches.append(
                    StoredBatch(source, dataset, month, run_id, len(frame), inserted, same)
                )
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
    for b in batches:
        log.info(
            "received.stored",
            source=b.source,
            dataset=b.dataset,
            month=f"{b.period_month:%Y-%m}",
            inserted=b.inserted,
            already_stored=b.already_stored,
        )
    return batches


# --- The daily archive (the backfill) ------------------------------------------------------


def stored_days(
    engine: Engine, regions: Sequence[str], first: dt.date, last: dt.date
) -> set[dt.date]:
    """NEM days in ``[first, last]`` whose market and supply rows are complete for every
    region (288 intervals each), so the backfill can skip them."""
    lo = day_interval_ends(first)[0]
    hi = day_interval_ends(last)[-1]
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                """
                WITH m AS (
                    SELECT region_id, ((interval_end - interval '5 minutes')
                                       AT TIME ZONE 'UTC' + interval '10 hours')::date AS day,
                           count(*) AS n
                    FROM market_intervals
                    WHERE region_id = ANY(:regions) AND interval_end BETWEEN :lo AND :hi
                    GROUP BY 1, 2
                ), g AS (
                    SELECT region_id, ((interval_end - interval '5 minutes')
                                       AT TIME ZONE 'UTC' + interval '10 hours')::date AS day,
                           count(DISTINCT interval_end) AS n
                    FROM generation_intervals
                    WHERE region_id = ANY(:regions) AND interval_end BETWEEN :lo AND :hi
                    GROUP BY 1, 2
                )
                SELECT m.day
                FROM m JOIN g USING (region_id, day)
                WHERE m.n = 288 AND g.n = 288
                GROUP BY m.day
                HAVING count(*) = :n_regions
                """
            ),
            {
                "regions": list(regions),
                "lo": lo.to_pydatetime(),
                "hi": hi.to_pydatetime(),
                "n_regions": len(regions),
            },
        ).all()
    return {r.day for r in rows}


def ingest_daily_archive(
    engine: Engine,
    cfg: AppConfig,
    days: Sequence[dt.date],
    regions: Sequence[str],
    client: NemwebClient,
) -> list[StoredBatch]:
    """Store the given NEM days from the daily archive (one load for all of them)."""
    if cfg.sources.nemweb_daily is None:
        raise ValueError("sources.nemweb_daily is not configured")
    if not days:
        return []
    files = client.fetch_daily_reports(cfg.sources.nemweb_daily.listing_url, sorted(days))
    parsed = [parse_daily(files[d].path, d, regions) for d in sorted(days)]
    merged = Parsed(
        pd.concat([p.market for p in parsed], ignore_index=True),
        pd.concat([p.generation for p in parsed], ignore_index=True),
        {ds: sum(p.rows_parsed[ds] for p in parsed) for ds in (MARKET, GENERATION)},
    )
    return store(engine, cfg, SOURCE_DAILY, merged, [files[d] for d in sorted(days)])


def archive_days(client: NemwebClient, cfg: AppConfig) -> list[dt.date]:
    """The days NEMWeb's daily archive lists now."""
    from gridcast.ingestion.nemweb import parse_daily_listing

    if cfg.sources.nemweb_daily is None:
        raise ValueError("sources.nemweb_daily is not configured")
    url = cfg.sources.nemweb_daily.listing_url
    return sorted(parse_daily_listing(client.get_text(url), url))


def ingest_archive_gaps(
    engine: Engine,
    cfg: AppConfig,
    regions: Sequence[str],
    client: NemwebClient,
    days_per_load: int = 7,
) -> list[StoredBatch]:
    """Store every day the daily archive lists, from the layer's first day, whose rows are
    not complete yet (a week of archives per load). Intervals already stored must equal the
    archive's, so a day the current reports half filled is completed, never changed."""
    days = [d for d in archive_days(client, cfg) if d >= cfg.live.start]
    if not days:
        return []
    done = stored_days(engine, regions, days[0], days[-1])
    todo = [d for d in days if d not in done]
    batches: list[StoredBatch] = []
    for i in range(0, len(todo), days_per_load):
        batches += ingest_daily_archive(engine, cfg, todo[i : i + days_per_load], regions, client)
    return batches


# --- The current reports (live, and the backfill's last days) --------------------------------


@dataclass(frozen=True, slots=True)
class CurrentFile:
    interval_end: pd.Timestamp  # UTC
    filename: str
    url: str

    def archive_file(self) -> ArchiveFile:
        nem = self.interval_end.tz_convert(NEM_TZ)
        return ArchiveFile(
            table="DISPATCHIS",
            year=nem.year,
            month=nem.month,
            part=0,
            filename=self.filename,
            url=self.url,
            folder="DispatchIS_Reports",
            source_dir=CURRENT_DIR,
        )


def parse_current_listing(html: str, page_url: str) -> list[CurrentFile]:
    """Five-minute report files listed on the current-reports page, by interval end."""
    found: dict[str, CurrentFile] = {}
    for href in _HREF_RE.findall(html):
        filename = unquote(href.rsplit("/", 1)[-1])
        m = _CURRENT_RE.match(filename)
        if not m:
            continue
        stamp = dt.datetime.strptime(m.group("stamp"), "%Y%m%d%H%M").replace(tzinfo=NEM_TZ)
        end = pd.Timestamp(stamp).tz_convert("UTC")
        found[filename] = CurrentFile(end, filename, urljoin(page_url, href))
    return sorted(found.values(), key=lambda f: (f.interval_end, f.filename))


def stored_interval_ends(
    engine: Engine, regions: Sequence[str], ends: Sequence[pd.Timestamp]
) -> set[pd.Timestamp]:
    """Of ``ends``, the intervals whose market row is stored for every region."""
    if not ends:
        return set()
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                """
                SELECT interval_end FROM market_intervals
                WHERE region_id = ANY(:regions) AND interval_end = ANY(:ends)
                GROUP BY interval_end HAVING count(*) = :n
                """
            ),
            {
                "regions": list(regions),
                "ends": [e.to_pydatetime() for e in ends],
                "n": len(regions),
            },
        ).all()
    return {pd.Timestamp(r.interval_end).tz_convert("UTC") for r in rows}


def ingest_current(
    engine: Engine,
    cfg: AppConfig,
    regions: Sequence[str],
    client: NemwebClient,
    after: pd.Timestamp | None = None,
) -> list[StoredBatch]:
    """Store every listed current report not stored yet, from the layer's first interval
    (or after ``after``, UTC) on."""
    url = cfg.live.current_reports_url
    listed = parse_current_listing(client.get_text(url), url)
    lo = first_interval_end(cfg)
    if after is not None:
        lo = max(lo, after + INTERVAL)
    wanted = [f for f in listed if f.interval_end >= lo]
    have = stored_interval_ends(engine, regions, sorted({f.interval_end for f in wanted}))
    todo = [f for f in wanted if f.interval_end not in have]
    if not todo:
        return []
    downloads = [client.download(f.archive_file()) for f in todo]
    parsed = parse_current([d.path for d in downloads], regions)
    check_intervals(parsed, regions, pd.DatetimeIndex(sorted({f.interval_end for f in todo})))
    return store(engine, cfg, SOURCE_CURRENT, parsed, downloads)


def check_intervals(parsed: Parsed, regions: Sequence[str], expected: pd.DatetimeIndex) -> None:
    """Every region has exactly the expected intervals, in the market rows and in each
    required supply kind (as the daily transforms require of a whole day)."""
    m, g = parsed.market, parsed.generation
    for region in regions:
        series = {"market": m.loc[m["region_id"] == region, "interval_end"]}
        for kind in generation.REQUIRED_KINDS:
            mask = (g["region_id"] == region) & (g["kind"] == kind)
            series[kind] = g.loc[mask, "interval_end"]
        for what, ends in series.items():
            got = pd.DatetimeIndex(ends).sort_values()
            if not got.equals(expected):
                raise ValueError(
                    f"{region} {what}: the files hold {len(got)} intervals, expected the "
                    f"{len(expected)} listed"
                )
