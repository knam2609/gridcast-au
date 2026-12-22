"""A smoke check of the running dashboard (m6_plan.md §4, step 3). Informal: it judges no
value, and V1–V5 are step 5's.

``make dashboard-smoke`` runs it inside the dashboard container
(``python -m gridcast.dashboard.smoke``), so it uses the image's packages (only
``dashboard/requirements.txt``) and the container's settings (the API over the Compose
network). With ``AppTest`` it draws:

* the entry point (``dashboard/streamlit_app.py``, the navigation and the default page at the
  opening moment);
* each of the four pages at four moments taken from ``/v1/meta``: a development moment off
  the issue grid, the last development minute, the first holdout issue time and the end of
  the replay (plus any ``--at``).

A run fails if it raises, shows an error (the fixed failure message of ``app.guarded`` is
one), or draws no chart. Its warnings (e.g. a product not published at that moment) are
printed as notes and fail nothing. The API's ``/health`` is reported first; a degraded API
fails the explanation page, whose warning gives the API's reason.
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from gridcast.dashboard import app, settings, text
from gridcast.dashboard.asof import Grid
from gridcast.dashboard.source import ApiSource, Archive, SnapshotSource, Source, snapshot_info
from gridcast.dashboard.times import iso_utc, parse_utc

ENTRY_POINT = Path(__file__).resolve().parents[3] / "dashboard" / "streamlit_app.py"
TIMEOUT_S = 60.0


@dataclass
class PageCheck:
    view: str  # a page name, or "entry point"
    t: dt.datetime | None  # None: the app's opening moment
    seconds: float
    charts: int
    problems: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)  # the page's warnings

    @property
    def ok(self) -> bool:
        return not self.problems


def moments(meta: Mapping[str, Any]) -> dict[str, dt.datetime]:
    """The moments the pages are drawn at, from ``/v1/meta``."""
    grid = Grid.from_meta(meta)
    demand = next(p for p in meta["products"] if p["product"] == "demand_point")
    holdout = parse_utc(next(s for s in demand["splits"] if s["split"] == "holdout")["first_issue"])
    minute = dt.timedelta(minutes=1)
    out = {
        "development, off the grid": grid.first_issue + dt.timedelta(days=1, minutes=7),
        "last development minute": holdout - minute,
        "first holdout issue time": holdout,
        "end of the replay": grid.last_moment,
    }
    post = meta["splits"].get("post")
    if post is not None:
        out["first live (post) issue time"] = parse_utc(post[0])
    return out


def _script(view: str) -> None:
    from gridcast.dashboard import app

    app.run_page(view)


def _judge(at: Any, view: str, t: dt.datetime | None, seconds: float) -> PageCheck:
    charts = len(at.get("plotly_chart"))
    problems = [f"raised: {e.value}" for e in at.exception]
    problems += [f"error: {e.value}" for e in at.error]  # the fixed failure message is one
    infos = [str(e.value) for e in at.info]
    # Explanations are not served for post issue times; Monitoring draws a chart only when
    # cycles were published in the last 24 hours.
    chartless = (view == text.EXPLAIN and text.NOTE_EXPLAIN_POST in infos) or (
        view == text.MONITORING
    )
    if charts == 0 and not chartless:
        problems.append("drew no chart")
    notes = [f"warning: {e.value}" for e in at.warning]
    notes += [f"info: {v}" for v in infos if v == text.NOTE_EXPLAIN_POST]
    return PageCheck(view, t, seconds, charts, problems, notes)


def check_page(view: str, t: dt.datetime) -> PageCheck:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_function(_script, args=(view,), default_timeout=TIMEOUT_S)
    at.query_params["t"] = iso_utc(t)
    start = time.perf_counter()
    at.run()
    return _judge(at, view, t, time.perf_counter() - start)


def check_entry_point(path: Path = ENTRY_POINT) -> PageCheck:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(path), default_timeout=TIMEOUT_S)
    start = time.perf_counter()
    at.run()
    return _judge(at, "entry point", None, time.perf_counter() - start)


def health_line(archive: Archive) -> tuple[bool, str]:
    reply = archive.health()
    body = reply.body if isinstance(reply.body, dict) else {}
    status = body.get("status", "?")
    build = body.get("build") or {}
    sha = (build.get("git_sha") or "unknown")[:12]
    failing = [k for k, v in (body.get("checks") or {}).items() if not v.get("ok")]
    line = f"API /health: HTTP {reply.status}, {status}, build {sha} (dirty: {build.get('dirty')})"
    if failing:
        line += f"; failing: {', '.join(failing)}"
    return reply.status == 200 and status == "ok", line


def run(
    archive: Archive,
    extra: Sequence[dt.datetime] = (),
    entry_point: Path | None = ENTRY_POINT,
    out: Callable[[str], None] = print,
) -> list[PageCheck]:
    """Draw the pages, printing one line per run, and return the checks. ``archive`` gives
    ``/health`` and ``/v1/meta``; the pages use the app's own (configured) archive."""
    healthy, line = health_line(archive)
    out(line)
    if not healthy:
        out("  (not ok: the explanation page is expected to fail)")
    meta = archive.meta()
    named = moments(meta)
    named.update({f"--at, number {i}": t for i, t in enumerate(extra, 1)})
    checks: list[PageCheck] = []

    def report(check: PageCheck, label: str) -> None:
        checks.append(check)
        verdict = "ok  " if check.ok else "FAIL"
        out(
            f"{verdict} {check.view:<10} {label:<34} {check.charts} chart(s), "
            f"{check.seconds:5.2f} s"
            + "".join(f"\n       {p}" for p in [*check.problems, *check.notes])
        )

    if entry_point is not None:
        report(check_entry_point(entry_point), "opening moment")
    for label, t in named.items():
        for view in app.PAGES:
            report(check_page(view, t), f"{label} ({iso_utc(t)})")
    if snapshot_info(archive.source) is None:  # the live API: the Monitoring page too
        t = Grid.from_meta(meta).last_moment
        report(check_page(text.MONITORING, t), "now (the moment does not apply)")
    failed = [c for c in checks if not c.ok]
    out(f"{len(checks) - len(failed)}/{len(checks)} page runs ok, {len(failed)} failed")
    return checks


def _archive(cfg: settings.Settings) -> Archive:
    source: Source
    if cfg.source == "api":
        source = ApiSource(cfg.api_url, cfg.api_timeout_s)
    elif cfg.snapshot_file is not None:
        source = SnapshotSource(cfg.snapshot_file)
    else:
        raise SystemExit("no snapshot file is configured (GRIDCAST_DASHBOARD_SNAPSHOT)")
    return Archive(source)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m gridcast.dashboard.smoke", description=__doc__)
    parser.add_argument(
        "--at", action="append", default=[], help="another moment (ISO 8601 with an offset)"
    )
    args = parser.parse_args(argv)
    # AppTest warns "missing ScriptRunContext" on every run, outside a browser session.
    logging.getLogger("streamlit.runtime.scriptrunner_utils.script_run_context").disabled = True
    cfg = settings.load()
    archive = _archive(cfg)
    print(f"Dashboard smoke check: {archive.source.name}")
    checks = run(archive, [parse_utc(s) for s in args.at])
    return 0 if all(c.ok for c in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
