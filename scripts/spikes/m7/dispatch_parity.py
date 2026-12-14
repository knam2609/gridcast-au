"""M7 step 1: NEMWeb's current dispatch reports against its daily archive (plan §4 step 1).

usage:
  uv run python scripts/spikes/m7/dispatch_parity.py download         # cache every listed file
  uv run python scripts/spikes/m7/dispatch_parity.py compare YYYY-MM-DD

The live worker will read the five-minute files of ``Reports/Current/DispatchIS_Reports/``
(about two days are listed); the backfill reads the daily archive of the same reports
(``Reports/Archive/DispatchIS_Reports/``, one zip per NEM day, published the day after).
The as-received layer wants one source for the whole period, so the two must agree.

``download`` saves the listing (file names, sizes and listed times) under
``<data root>/interim/m7_spike/dispatch/listing_<stamp>.json`` and caches every listed file
not cached yet under ``<data root>/raw/nemweb_current/DISPATCHIS/<YYYYMM>/``. It prints how
long before or after its interval's end each file was listed.

``compare`` parses the day's daily archive and the cached current files of the same NEM day
with the frozen M1/M4 parsers (``market_intervals`` and ``generation_intervals`` rows) and
compares every column at every interval present in both. Only counts are printed.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
from pathlib import Path
from urllib.parse import unquote, urljoin

import pandas as pd

from gridcast.config import load_config
from gridcast.ingestion import generation
from gridcast.ingestion.daily import compare_frames, day_interval_ends, transform_day
from gridcast.ingestion.nemweb import ArchiveFile, NemwebClient
from gridcast.ingestion.pipeline import transform_month
from gridcast.timeutils import NEM_TZ

CURRENT_URL = "https://nemweb.com.au/Reports/Current/DispatchIS_Reports/"
LINE_RE = re.compile(
    r"(?P<listed>\w+, \w+ \d{1,2}, \d{4} \d{1,2}:\d{2} [AP]M)\s+(?P<size>\d+)\s+"
    r'<a href="(?P<href>[^"]*PUBLIC_DISPATCHIS_(?P<stamp>\d{12})_\d+\.zip)"',
    re.IGNORECASE,
)
REGIONS = ["VIC1"]


def spike_dir() -> Path:
    cfg = load_config()
    return cfg.data_path(cfg.paths.interim_dir) / "m7_spike" / "dispatch"


def current_file(filename: str, url: str, stamp: str) -> ArchiveFile:
    return ArchiveFile(
        table="DISPATCHIS",
        year=int(stamp[:4]),
        month=int(stamp[4:6]),
        part=0,
        filename=filename,
        url=url,
        folder="DispatchIS_Reports",
        source_dir="nemweb_current",
    )


def parse_current_listing(html: str) -> list[dict[str, object]]:
    rows = []
    for m in LINE_RE.finditer(html):
        listed = dt.datetime.strptime(m.group("listed"), "%A, %B %d, %Y %I:%M %p")  # noqa: DTZ007
        end = dt.datetime.strptime(m.group("stamp"), "%Y%m%d%H%M")  # noqa: DTZ007
        rows.append(
            {
                "filename": unquote(m.group("href").rsplit("/", 1)[-1]),
                "url": urljoin(CURRENT_URL, m.group("href")),
                "stamp": m.group("stamp"),
                "bytes": int(m.group("size")),
                # NEMWeb lists times in NEM time (AEST), to the minute
                "listed_nem": listed.replace(tzinfo=NEM_TZ).isoformat(),
                "interval_end_nem": end.replace(tzinfo=NEM_TZ).isoformat(),
            }
        )
    return rows


def download() -> int:
    cfg = load_config()
    client = NemwebClient(cfg.sources.mmsdm, cfg.data_path(cfg.paths.raw_dir))
    try:
        html = client._get(CURRENT_URL).text
        rows = parse_current_listing(html)
        stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
        out = spike_dir()
        out.mkdir(parents=True, exist_ok=True)
        (out / f"listing_{stamp}.json").write_text(json.dumps(rows, indent=1))
        print(f"listed {len(rows)} files: {rows[0]['stamp']} → {rows[-1]['stamp']}")
        lag = pd.Series(
            [
                (pd.Timestamp(r["listed_nem"]) - pd.Timestamp(r["interval_end_nem"]))
                / pd.Timedelta(minutes=1)
                for r in rows
            ]
        )
        print("listed time minus interval end (minutes, listing is to the minute):")
        print(lag.value_counts().sort_index().to_string())
        fresh = 0
        for r in rows:
            f = current_file(str(r["filename"]), str(r["url"]), str(r["stamp"]))
            got = client.download(f)
            fresh += not got.from_cache
        print(f"downloaded {fresh} new files; cache {client.cache_path(f).parent.parent}")
    finally:
        client.close()
    return 0


def cached_current(day: dt.date) -> list[Path]:
    cfg = load_config()
    ends = day_interval_ends(day).tz_convert(NEM_TZ)
    stamps = {f"{t:%Y%m%d%H%M}" for t in ends}
    base = cfg.data_path(cfg.paths.raw_dir) / "nemweb_current" / "DISPATCHIS"
    found: dict[str, Path] = {}
    for month_dir in sorted(p for p in base.iterdir() if p.is_dir()):
        for p in month_dir.iterdir():
            m = re.match(r"^PUBLIC_DISPATCHIS_(\d{12})_\d+\.zip$", p.name)
            if m and m.group(1) in stamps:
                if m.group(1) in found:
                    raise ValueError(f"two current files for {m.group(1)}")
                found[m.group(1)] = p
    return [found[s] for s in sorted(found)]


def compare(day: dt.date) -> int:
    cfg = load_config()
    paths = cached_current(day)
    print(f"{day}: {len(paths)} current files cached (of 288)")
    if not paths:
        return 1
    client = NemwebClient(cfg.sources.mmsdm, cfg.data_path(cfg.paths.raw_dir))
    try:
        daily_path = client.fetch_daily_reports(cfg.sources.nemweb_daily.listing_url, [day])[
            day
        ].path
    finally:
        client.close()
    daily_market, _ = transform_day(daily_path, day, REGIONS)
    current_market, _, _ = transform_month(paths, paths, REGIONS)
    columns, only_daily, only_current = compare_frames(current_market, daily_market)
    shared = columns[0].compared
    print(
        f"\nmarket_intervals: {shared} intervals in both; only current {only_daily}, "
        f"only daily {only_current} (expected {288 - len(paths)})"
    )
    for c in columns:
        print(f"  {c.column:<28} differing {c.differing}")

    daily_gen, _ = generation.transform_day(daily_path, day, REGIONS)
    current_gen = generation.extract_generation(paths, REGIONS).frame
    shared, only_c, only_d, differing = generation.compare_generation(current_gen, daily_gen)
    print(
        f"\ngeneration_intervals: {shared} rows in both; only current {only_c}, only daily {only_d}"
    )
    for col, n in differing.items():
        print(f"  {col:<28} differing {n}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("download")
    c = sub.add_parser("compare")
    c.add_argument("day", type=dt.date.fromisoformat)
    args = parser.parse_args()
    if args.mode == "download":
        return download()
    return compare(args.day)


if __name__ == "__main__":
    sys.exit(main())
