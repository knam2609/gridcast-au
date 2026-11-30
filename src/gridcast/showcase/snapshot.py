"""The export of the public snapshot (m6_plan.md §1, §2.6; step 4): ``gridcast
dashboard-snapshot``.

It records, through the dashboard's own request code (:mod:`gridcast.dashboard.source`,
:func:`gridcast.dashboard.snapshot.issue_requests`), every response the pages can ask for at
the moments of the 8 windows: ``/v1/meta``, the whole v2 event list and every event's detail,
and per issue time the forecast explorer's, the explanation's and the evolution's requests.

It refuses to start (:class:`ExportRefused`, nothing written) unless:

* the API is the container image of the checkout's HEAD, both clean, and ``/health`` is ok
  (M5's rule, so V2 can later compare against the same code);
* the windows doc is tracked by git and equal to what the rule gives now: the windows
  exported are the committed ones.

The file goes to ``<data root>/dashboard/gridcast-snapshot-<sha256[:12]>.zip``, and
``dashboard/snapshot.json`` records its release URL, size and SHA-256. Replies of 500 or
above are refused (:func:`~gridcast.dashboard.source.write_snapshot`); a 404 is recorded,
as the page would show it (e.g. a price baseline after the last one).
"""

from __future__ import annotations

import datetime as dt
import json
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from gridcast.api.verify import build_problems
from gridcast.config import PROJECT_ROOT, AppConfig
from gridcast.dashboard.asof import Grid
from gridcast.dashboard.snapshot import SnapshotRecord, Window, issue_requests
from gridcast.dashboard.source import (
    Archive,
    RecordingSource,
    Request,
    Source,
    event_request,
    meta_request,
    sha256_file,
    write_snapshot,
)


class ExportRefused(Exception):
    """The export may not start; nothing was written."""


@dataclass(frozen=True)
class ExportResult:
    path: Path
    record: SnapshotRecord
    record_path: Path
    requests: int
    statuses: dict[int, int]  # status → replies
    raw_bytes: int
    events: int
    seconds: float


def _now() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def tracked(path: Path) -> bool:
    try:
        subprocess.run(
            ["git", "ls-files", "--error-unmatch", str(path)],
            cwd=PROJECT_ROOT,
            capture_output=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return False
    return True


def preflight(
    health: Any,
    checkout: str | None,
    doc: Path,
    rendered: str,
    is_tracked: Callable[[Path], bool] = tracked,
) -> list[str]:
    """Why the export may not start (empty: it may)."""
    problems = build_problems(health, checkout)
    if not doc.is_file():
        problems.append(f"{doc.name} does not exist: run gridcast dashboard-windows and commit it")
    else:
        if doc.read_text(encoding="utf-8") != rendered:
            problems.append(f"{doc.name} is not what the rule gives now: regenerate and commit it")
        if not is_tracked(doc):
            problems.append(f"{doc.name} is not committed")
    return problems


def release_url(cfg: AppConfig, asset: str) -> str:
    snap = cfg.dashboard.snapshot
    return f"https://github.com/{snap.release_repo}/releases/download/{snap.release_tag}/{asset}"


def record_requests(
    source: Source,
    windows: Sequence[Window],
    progress: Callable[[str], None] = lambda _: None,
) -> tuple[RecordingSource, dict[str, Any], int]:
    """Every request of the snapshot, through ``source``: ``(recorder, meta, events)``."""
    rec = RecordingSource(source)
    archive = Archive(rec)
    meta = archive.meta()
    grid = Grid.from_meta(meta)
    listing = archive.events(meta)
    for ev in listing.events:
        rec.fetch(event_request(int(ev["event_id"])))
    progress(f"meta, {len(listing.requests)} event-list pages, {len(listing.events)} events")
    for w in windows:
        t0 = time.perf_counter()
        wanted: dict[str, Request] = {}
        for issue in w.issue_times(grid.issue_every):
            if not grid.contains(issue):
                raise ExportRefused(f"window {w.rule} ({w.day}) is outside the archive's moments")
            for r in issue_requests(issue, grid):
                wanted.setdefault(r.key, r)
        for key, r in wanted.items():
            if key not in rec.replies:
                rec.fetch(r)
        progress(
            f"window {w.rule} ({w.title}): {len(wanted)} requests, {time.perf_counter() - t0:.1f} s"
        )
    assert meta_request().key in rec.replies
    return rec, meta, len(listing.events)


def export(
    source: Source,
    health: dict[str, Any],
    windows: Sequence[Window],
    cfg: AppConfig,
    out_dir: Path,
    record_path: Path,
    checkout: str,
    progress: Callable[[str], None] = lambda _: None,
) -> ExportResult:
    """Record the snapshot through ``source`` and write the file and its record (the checks
    of :func:`preflight` are the caller's)."""
    t0 = time.perf_counter()
    started = _now()
    rec, meta, events = record_requests(source, windows, progress)
    info = {
        "exported_at": started,
        "api": {"build": health["build"], "api_version": meta["api_version"]},
        "checkout": checkout,
        "windows": [w.as_info() for w in windows],
        "windows_doc": str(cfg.dashboard.snapshot.windows_doc),
        "opening_rule": cfg.dashboard.snapshot.opening_rule,
        "events": events,
        "requests": len(rec.replies),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    partial = out_dir / "gridcast-snapshot.zip.writing"
    write_snapshot(partial, rec.replies, info)
    sha = sha256_file(partial)
    asset = f"gridcast-snapshot-{sha[:12]}.zip"
    path = out_dir / asset
    partial.replace(path)
    record = SnapshotRecord(
        url=release_url(cfg, asset),
        sha256=sha,
        bytes=path.stat().st_size,
        exported_at=started,
        api_build=str(health["build"]["git_sha"]),
        requests=len(rec.replies),
    )
    record_path.write_text(json.dumps(record.as_json(), indent=2) + "\n", encoding="utf-8")
    statuses: dict[int, int] = {}
    for reply in rec.replies.values():
        statuses[reply.status] = statuses.get(reply.status, 0) + 1
    return ExportResult(
        path=path,
        record=record,
        record_path=record_path,
        requests=len(rec.replies),
        statuses=dict(sorted(statuses.items())),
        raw_bytes=sum(len(r.raw) for r in rec.replies.values()),
        events=events,
        seconds=time.perf_counter() - t0,
    )
