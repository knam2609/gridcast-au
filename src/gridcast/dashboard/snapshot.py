"""The public snapshot (m6_plan.md §1, §2.6; step 4): its windows, the requests a moment in
them makes, and how the public app gets the file.

* A :class:`Window` is the replay of one NEM day *D*: the 96 issue times from *D*−1 00:00 to
  *D* 23:30 NEM. The rule that picks the 8 windows lives in ``gridcast.showcase.windows``
  (it reads the database); the windows travel in the snapshot's ``info``.
* :func:`issue_requests` lists every request the four views can make at a moment whose
  forecast was issued at a given time, whatever is chosen on the page (every lead is in one
  explanation request; every offered evolution target). The pages build the same requests
  with the same functions, so the exporter records exactly what they ask for. Event lists
  and details are not per moment: the exporter records the whole list and every event.
* :class:`SnapshotRecord` is ``dashboard/snapshot.json``, committed with the release asset's
  URL, size and SHA-256. :func:`open_snapshot` refuses a file whose SHA-256 differs from it
  (V5), downloaded or local; a download is kept in a cache directory under its hash.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from gridcast.dashboard.asof import Grid, actual_days, forecast_span, targets_of
from gridcast.dashboard.source import (
    Request,
    SnapshotSource,
    SourceError,
    actuals_request,
    demand_request,
    evolution_request,
    explain_request,
    price_request,
    sha256_file,
    target_actuals_request,
)
from gridcast.dashboard.text import SPLIT_NAMES
from gridcast.dashboard.times import DAY, from_nem

SHORT_SPLITS = {"dev": "dev", "holdout": "holdout"}
SHORT_LABELS = {
    "highest-error day": "highest error",
    "median-error day": "median day",
    "largest severe event": "largest event",
    "highest-price day": "highest price",
}
SHA256 = re.compile(r"^[0-9a-f]{64}$")
CHUNK = 1 << 20


# --------------------------------------------------------------------------- windows


@dataclass(frozen=True)
class Window:
    """One snapshot window: the replay of NEM day ``day`` (*D*), picked by rule ``rule``
    (m6_plan.md §2.6), which ``label`` names (e.g. 'median-error day')."""

    rule: int
    split: str
    day: dt.date
    label: str

    @property
    def first_issue(self) -> dt.datetime:
        """*D*−1 00:00 NEM, when the first 24-hour forecasts of *D* are issued."""
        return from_nem(self.day - DAY)

    def last_issue(self, issue_every: dt.timedelta) -> dt.datetime:
        """*D* 23:30 NEM on the 30-minute grid."""
        return from_nem(self.day + DAY) - issue_every

    @property
    def opening(self) -> dt.datetime:
        """00:00 NEM of *D*: where the app opens the window (question round, 2026-12-01)."""
        return from_nem(self.day)

    def grid(self, full: Grid) -> Grid:
        """The archive's grid narrowed to this window's issue times."""
        return dataclasses.replace(
            full, first_issue=self.first_issue, last_issue=self.last_issue(full.issue_every)
        )

    def issue_times(self, issue_every: dt.timedelta) -> list[dt.datetime]:
        out, t, last = [], self.first_issue, self.last_issue(issue_every)
        while t <= last:
            out.append(t)
            t += issue_every
        return out

    def overlaps(self, other: Window) -> bool:
        """Whether the two windows share an issue time (their days are at most a day apart)."""
        return abs((self.day - other.day).days) <= 1

    @property
    def option(self) -> str:
        """The picker's short text, date first (the sidebar is narrow), e.g. '11 Apr 2026 ·
        holdout median day'."""
        what = SHORT_LABELS.get(self.label, self.label)
        return f"{self.day:%-d %b %Y} · {SHORT_SPLITS[self.split]} {what}"

    @property
    def title(self) -> str:
        """e.g. 'Holdout · median-error day · Sat 14 Mar 2026'."""
        return f"{SPLIT_NAMES[self.split].capitalize()} · {self.label} · {self.day:%a %-d %b %Y}"

    def as_info(self) -> dict[str, Any]:
        return {
            "rule": self.rule,
            "split": self.split,
            "day": self.day.isoformat(),
            "label": self.label,
        }

    @classmethod
    def from_info(cls, item: Mapping[str, Any]) -> Window:
        return cls(
            rule=int(item["rule"]),
            split=str(item["split"]),
            day=dt.date.fromisoformat(str(item["day"])),
            label=str(item["label"]),
        )


def windows_of(info: Mapping[str, Any] | None) -> list[Window]:
    """The windows a snapshot's ``info`` lists, in rule order (none: not a windowed snapshot)."""
    if not info or not info.get("windows"):
        return []
    return sorted((Window.from_info(w) for w in info["windows"]), key=lambda w: w.rule)


def opening_window(windows: Sequence[Window], info: Mapping[str, Any]) -> int:
    """The index of the window the app opens on: the snapshot's ``opening_rule``."""
    rule = int(info["opening_rule"])
    for i, w in enumerate(windows):
        if w.rule == rule:
            return i
    raise SourceError(f"The snapshot opens on window {rule}, which it does not hold.")


def window_at(windows: Sequence[Window], t: dt.datetime, full: Grid) -> int | None:
    """The index of the window whose moments include ``t``, if any."""
    for i, w in enumerate(windows):
        if w.grid(full).contains(t):
            return i
    return None


# --------------------------------------------------------------------------- the requests


def issue_requests(issue_time: dt.datetime, grid: Grid) -> list[Request]:
    """Every request the views can make at a moment showing the forecast issued at
    ``issue_time``: the forecast explorer's actuals, demand and price; the explanation (every
    lead); each offered evolution target with the actuals of its NEM day. In page order,
    without repeats."""
    lo, hi = forecast_span(issue_time, grid)
    out = [actuals_request(day) for day in actual_days(lo, hi, grid.step)]
    out += [demand_request(issue_time), price_request(issue_time), explain_request(issue_time)]
    for target in targets_of(issue_time, grid):
        out += [evolution_request(target), target_actuals_request(target, grid.step)]
    return list({r.key: r for r in out}.values())


# --------------------------------------------------------------------------- the committed record


@dataclass(frozen=True)
class SnapshotRecord:
    """``dashboard/snapshot.json``: where the public app downloads the snapshot and the
    SHA-256 it must have (the rest describes the export)."""

    url: str
    sha256: str
    bytes: int
    exported_at: str
    api_build: str
    requests: int

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> SnapshotRecord:
        sha = str(data["sha256"])
        if not SHA256.match(sha):
            raise ValueError(f"sha256 must be 64 lower-case hex digits, got {sha!r}")
        url = str(data["url"])
        if not url.startswith("https://"):
            raise ValueError(f"url must start with https://, got {url!r}")
        size = int(data["bytes"])
        if size <= 0:
            raise ValueError("bytes must be positive")
        return cls(
            url=url,
            sha256=sha,
            bytes=size,
            exported_at=str(data["exported_at"]),
            api_build=str(data["api_build"]),
            requests=int(data["requests"]),
        )

    @classmethod
    def load(cls, path: Path) -> SnapshotRecord:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise SourceError(
                f"No public snapshot is recorded yet ({path.name} is missing)."
            ) from None
        except (OSError, ValueError):
            raise SourceError(f"{path.name} is not a readable snapshot record.") from None
        try:
            return cls.from_json(data)
        except (KeyError, TypeError, ValueError):
            raise SourceError(f"{path.name} is not a valid snapshot record.") from None

    def as_json(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def check_file(path: Path, record: SnapshotRecord) -> None:
    """Refuse ``path`` (:class:`SourceError`) unless its SHA-256 is the recorded one."""
    got = sha256_file(path)
    if got != record.sha256:
        raise SourceError(
            f"{path.name} is not the recorded public snapshot (SHA-256 {got[:12]}…, recorded "
            f"{record.sha256[:12]}…): refused."
        )


def download(
    record: SnapshotRecord,
    cache_dir: Path,
    transport: httpx.BaseTransport | None = None,
    timeout_s: float = 60.0,
) -> Path:
    """The recorded snapshot in ``cache_dir`` (named by its hash), downloaded unless a copy
    with the right hash is there. A download whose hash differs is deleted and refused."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / f"snapshot-{record.sha256}.zip"
    if target.exists():
        if sha256_file(target) == record.sha256:
            return target
        target.unlink()  # a damaged copy is never used
    host = urlsplit(record.url).netloc
    partial = target.with_name(target.name + ".partial")
    digest = hashlib.sha256()
    try:
        with (
            httpx.Client(transport=transport, timeout=timeout_s, follow_redirects=True) as client,
            client.stream("GET", record.url) as r,
        ):
            if r.status_code != 200:
                raise SourceError(
                    f"The public snapshot could not be downloaded from {host} "
                    f"(HTTP {r.status_code})."
                )
            with partial.open("wb") as f:
                for chunk in r.iter_bytes(CHUNK):
                    digest.update(chunk)
                    f.write(chunk)
        if digest.hexdigest() != record.sha256:
            raise SourceError(
                f"The snapshot downloaded from {host} is not the recorded one (SHA-256 "
                f"{digest.hexdigest()[:12]}…, recorded {record.sha256[:12]}…): refused."
            )
        partial.replace(target)
    except httpx.TimeoutException:
        raise SourceError(f"The public snapshot download from {host} timed out.") from None
    except httpx.TransportError:
        raise SourceError(f"The public snapshot could not be downloaded from {host}.") from None
    finally:
        partial.unlink(missing_ok=True)
    return target


def open_snapshot(
    record_path: Path,
    local_file: Path | None,
    cache_dir: Path,
    transport: httpx.BaseTransport | None = None,
) -> SnapshotSource:
    """The snapshot the app reads: ``local_file`` if given, else the recorded download, in
    both cases refused unless its SHA-256 is the one ``record_path`` records."""
    record = SnapshotRecord.load(record_path)
    if local_file is None:
        path = download(record, cache_dir, transport)
    else:
        if not local_file.is_file():
            raise SourceError(f"The snapshot file {local_file.name} does not exist.")
        check_file(local_file, record)
        path = local_file
    return SnapshotSource(path)
