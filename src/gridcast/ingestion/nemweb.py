"""Polite, cached downloader for AEMO's MMSDM monthly archive on NEMWeb.

Files are discovered from the month's directory listing (not guessed), because AEMO's
file naming changed over time:

* ``PUBLIC_DVD_DISPATCHREGIONSUM_202110010000.zip``            (older)
* ``PUBLIC_ARCHIVE#DISPATCHREGIONSUM#FILE01#202501010000.zip`` (newer, may have FILE02…)

Tables live in the month's ``DATA/`` folder, except the "all runs" forecast archives (M2's AEMO
benchmark), which have their own folders and an ``#ALL#`` name segment, e.g.
``PREDISP_ALL_DATA/PUBLIC_ARCHIVE#PREDISPATCHREGIONSUM#ALL#FILE01#202501010000.zip``.

The same client also fetches NEMWeb's daily archive of the five-minute dispatch reports
(``Reports/Archive/DispatchIS_Reports/PUBLIC_DISPATCHIS_YYYYMMDD.zip``, a rolling window of
about a year), used only for days the monthly archive does not have yet (M2 step 6).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from types import TracebackType
from typing import Self
from urllib.parse import unquote, urljoin

import httpx
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from gridcast.config import MmsdmSourceConfig
from gridcast.logs import get_logger

log = get_logger(__name__)

_HREF_RE = re.compile(r'href="([^"]+)"', re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class ArchiveFile:
    """One downloadable MMSDM table file for one month."""

    table: str
    year: int
    month: int
    part: int
    filename: str  # decoded, e.g. PUBLIC_ARCHIVE#DISPATCHPRICE#FILE01#202501010000.zip
    url: str
    folder: str = "DATA"
    all_runs: bool = False  # an "#ALL#" archive (every forecast run), not the DATA/ table
    source_dir: str = "mmsdm"  # top-level cache directory under raw/

    @property
    def dataset(self) -> str:
        """Cache directory name: the "all runs" archive is kept apart from the DATA/ table."""
        return f"{self.table}_ALL" if self.all_runs else self.table


@dataclass(frozen=True, slots=True)
class DownloadedFile:
    file: ArchiveFile
    path: Path
    sha256: str
    n_bytes: int
    from_cache: bool


def month_dir_url(base_url: str, year: int, month: int, folder: str = "DATA") -> str:
    return (
        f"{base_url.rstrip('/')}/{year:04d}/MMSDM_{year:04d}_{month:02d}/"
        f"MMSDM_Historical_Data_SQLLoader/{folder}/"
    )


def table_file_pattern(table: str, all_runs: bool = False) -> re.Pattern[str]:
    """Anchored pattern matching only ``table`` (never e.g. ``PRE<table>`` or ``<table>_D``).

    ``all_runs`` matches the ``PUBLIC_ARCHIVE#<table>#ALL#FILEnn#…`` archives only (the old
    ``PUBLIC_DVD`` naming predates the months these are used for).
    """
    t = re.escape(table)
    if all_runs:
        return re.compile(
            rf"^PUBLIC_ARCHIVE#{t}#ALL#FILE(?P<part_arc>\d{{2}})#(?P<stamp_arc>\d{{12}})\.zip$"
        )
    return re.compile(
        rf"^PUBLIC_(?:"
        rf"DVD_{t}(?:_FILE(?P<part_dvd>\d{{2}}))?_(?P<stamp_dvd>\d{{12}})"
        rf"|ARCHIVE#{t}#FILE(?P<part_arc>\d{{2}})#(?P<stamp_arc>\d{{12}})"
        rf")\.zip$"
    )


def parse_listing(
    html: str,
    table: str,
    year: int,
    month: int,
    page_url: str,
    folder: str = "DATA",
    all_runs: bool = False,
) -> list[ArchiveFile]:
    """Extract the archive files for ``table`` from a NEMWeb directory-listing page."""
    pattern = table_file_pattern(table, all_runs)
    expected_stamp = f"{year:04d}{month:02d}010000"
    found: dict[str, ArchiveFile] = {}
    for href in _HREF_RE.findall(html):
        filename = unquote(href.rsplit("/", 1)[-1])
        m = pattern.match(filename)
        if not m:
            continue
        stamp = m.groupdict().get("stamp_dvd") or m.group("stamp_arc")
        if stamp != expected_stamp:
            log.warning("mmsdm.unexpected_stamp", file=filename, expected=expected_stamp)
            continue
        part = int(m.groupdict().get("part_dvd") or m.group("part_arc") or 1)
        found[filename] = ArchiveFile(
            table=table,
            year=year,
            month=month,
            part=part,
            filename=filename,
            url=urljoin(page_url, href),
            folder=folder,
            all_runs=all_runs,
        )
    return sorted(found.values(), key=lambda f: f.part)


DAILY_TABLE = "DISPATCHIS"
DAILY_SOURCE_DIR = "nemweb_daily"
_DAILY_RE = re.compile(r"^PUBLIC_DISPATCHIS_(?P<day>\d{8})\.zip$")


def daily_filename(day: dt.date) -> str:
    return f"PUBLIC_DISPATCHIS_{day:%Y%m%d}.zip"


def daily_archive_file(day: dt.date, url: str) -> ArchiveFile:
    """The daily dispatch-report archive of NEM-time ``day`` (intervals ending 00:05 → 24:00)."""
    return ArchiveFile(
        table=DAILY_TABLE,
        year=day.year,
        month=day.month,
        part=day.day,
        filename=daily_filename(day),
        url=url,
        folder="DispatchIS_Reports",
        source_dir=DAILY_SOURCE_DIR,
    )


def parse_daily_listing(html: str, page_url: str) -> dict[dt.date, ArchiveFile]:
    """Daily dispatch-report archives listed on NEMWeb's ``DispatchIS_Reports`` page, by day."""
    found: dict[dt.date, ArchiveFile] = {}
    for href in _HREF_RE.findall(html):
        filename = unquote(href.rsplit("/", 1)[-1])
        m = _DAILY_RE.match(filename)
        if m:
            day = dt.datetime.strptime(m.group("day"), "%Y%m%d").date()  # noqa: DTZ007
            found[day] = daily_archive_file(day, urljoin(page_url, href))
    return found


def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, httpx.TransportError):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code == 429 or exc.response.status_code >= 500
    return False


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


class NemwebClient:
    """HTTP client for NEMWeb with retries, rate limiting and a local file cache."""

    def __init__(
        self,
        cfg: MmsdmSourceConfig,
        raw_dir: Path,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.cfg = cfg
        self.raw_dir = raw_dir
        self._http = httpx.Client(
            headers={"User-Agent": cfg.user_agent},
            timeout=cfg.timeout_seconds,
            follow_redirects=True,
            transport=transport,
        )
        self._last_request: float | None = None
        self._get = retry(
            retry=retry_if_exception(_is_retryable),
            stop=stop_after_attempt(cfg.max_retries),
            wait=wait_exponential(multiplier=max(cfg.request_delay_seconds, 0.01), max=60),
            reraise=True,
        )(self._get_once)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self._http.close()

    def _throttle(self) -> None:
        if self._last_request is not None:
            wait = self.cfg.request_delay_seconds - (time.monotonic() - self._last_request)
            if wait > 0:
                time.sleep(wait)
        self._last_request = time.monotonic()

    def _get_once(self, url: str) -> httpx.Response:
        self._throttle()
        response = self._http.get(url)
        response.raise_for_status()
        return response

    def get_text(self, url: str) -> str:
        """A page's text (e.g. a directory listing), with the client's throttle and retries."""
        return str(self._get(url).text)

    def list_month(
        self, table: str, year: int, month: int, folder: str = "DATA", all_runs: bool = False
    ) -> list[ArchiveFile]:
        page_url = month_dir_url(self.cfg.base_url, year, month, folder)
        html = self._get(page_url).text
        files = parse_listing(html, table, year, month, page_url, folder, all_runs)
        if not files:
            raise FileNotFoundError(f"No {table} file listed for {year}-{month:02d} at {page_url}")
        return files

    def cache_path(self, f: ArchiveFile) -> Path:
        return self.raw_dir / f.source_dir / f.dataset / f"{f.year:04d}{f.month:02d}" / f.filename

    def download(self, f: ArchiveFile) -> DownloadedFile:
        """Download ``f`` into the cache unless an intact cached copy already exists."""
        path = self.cache_path(f)
        meta_path = path.with_name(path.name + ".meta.json")
        if path.exists() and meta_path.exists():
            meta = json.loads(meta_path.read_text())
            digest = sha256_file(path)
            if digest == meta.get("sha256"):
                return DownloadedFile(f, path, digest, path.stat().st_size, from_cache=True)
            log.warning("mmsdm.cache_corrupt", file=str(path))

        path.parent.mkdir(parents=True, exist_ok=True)
        response = self._get(f.url)
        tmp = path.with_name(path.name + ".part")
        tmp.write_bytes(response.content)
        digest = hashlib.sha256(response.content).hexdigest()
        tmp.replace(path)
        meta_path.write_text(
            json.dumps(
                {
                    "url": f.url,
                    "sha256": digest,
                    "bytes": len(response.content),
                    "downloaded_at": dt.datetime.now(dt.UTC).isoformat(),
                },
                indent=2,
            )
        )
        log.info("mmsdm.downloaded", file=f.filename, bytes=len(response.content))
        return DownloadedFile(f, path, digest, len(response.content), from_cache=False)

    def month_files(
        self, table: str, year: int, month: int, folder: str = "DATA", all_runs: bool = False
    ) -> list[ArchiveFile]:
        """Files for ``table``/month, from a cached listing if available, else NEMWeb.

        The listing itself is cached so that multi-part months can never be partially
        reused from cache (every listed part is always downloaded or hash-verified).
        """
        dataset = f"{table}_ALL" if all_runs else table
        listing_path = self.raw_dir / "mmsdm" / dataset / f"{year:04d}{month:02d}" / "listing.json"
        if listing_path.exists():
            return [ArchiveFile(**item) for item in json.loads(listing_path.read_text())]
        files = self.list_month(table, year, month, folder, all_runs)
        listing_path.parent.mkdir(parents=True, exist_ok=True)
        listing_path.write_text(json.dumps([asdict(f) for f in files], indent=2))
        return files

    def fetch_month(
        self, table: str, year: int, month: int, folder: str = "DATA", all_runs: bool = False
    ) -> list[DownloadedFile]:
        """Download (or reuse from cache) every part of ``table`` for one month."""
        return [self.download(f) for f in self.month_files(table, year, month, folder, all_runs)]

    def fetch_daily_reports(
        self, listing_url: str, days: Sequence[dt.date]
    ) -> dict[dt.date, DownloadedFile]:
        """Download (or reuse from cache) the daily dispatch-report archive of each day.

        The listing is read only if some day is not cached yet, so cached days stay usable
        after they leave NEMWeb's rolling window.
        """
        files: dict[dt.date, ArchiveFile] = {}
        for day in days:
            f = daily_archive_file(day, url="")
            meta = self.cache_path(f).with_name(f.filename + ".meta.json")
            if self.cache_path(f).exists() and meta.exists():
                files[day] = daily_archive_file(day, json.loads(meta.read_text())["url"])
        todo = [d for d in days if d not in files]
        if todo:
            listed = parse_daily_listing(self._get(listing_url).text, listing_url)
            missing = [d for d in todo if d not in listed]
            if missing:
                raise FileNotFoundError(
                    f"no daily dispatch report listed for {[str(d) for d in missing]} "
                    f"at {listing_url}"
                )
            files |= {d: listed[d] for d in todo}
        return {day: self.download(files[day]) for day in days}
