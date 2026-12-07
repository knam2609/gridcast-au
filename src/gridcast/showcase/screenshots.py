"""The README's screenshots of the public app (m6_plan.md §4, step 6; question rounds
2026-12-07): ``gridcast dashboard-screenshots`` / ``make dashboard-screenshots``.

The app is served by Streamlit from the repository root (so ``.streamlit/config.toml``
applies, as on Community Cloud) and reads the snapshot file, checked against
``dashboard/snapshot.json``. Playwright drives the installed Google Chrome, headless, at a
fixed viewport, waits for the charts to draw, and writes ``reports/figures/m6_*.png`` with
a manifest (``m6_screenshots.json``) of what each image shows.

One screenshot per view, at moments the window rule (§2.6) sets, never chosen by eye:

* the forecast explorer and the evolution on window 2 (the holdout's highest-error day) at
  00:00 NEM of its day, with hindsight on, so the day's miss shows;
* the anomaly browser and the explanation on window 6 (the holdout's largest severe event)
  at the window's last issue time, so the event has closed and its detail opens.

Two choices on a page are made by rule too:

* **the event** of the anomaly browser's detail is the window's own: the top of rule 6's
  ranking (most detectors, longest, earliest) among the severe events of the window's split
  whose first interval starts on its day (:func:`window_event`);
* **the evolution's target** is the one, among the 48 the page offers, where the forecast
  shown at *t* is furthest from the actual (:func:`largest_miss`). That difference is
  computed only to choose the target; nothing new is drawn.

The images are checked by eye (§3.2). A page that shows an error, a warning or an exception
stops the run.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from gridcast.dashboard import text
from gridcast.dashboard.asof import Grid, issue_time_at, targets_of
from gridcast.dashboard.snapshot import Window, windows_of
from gridcast.dashboard.source import Archive, demand_request, target_actuals_request
from gridcast.dashboard.times import iso_utc, nem_date, parse_utc
from gridcast.showcase.windows import SevereEvent

WIDTH = 1440  # CSS pixels
SCALE = 2  # device pixels per CSS pixel (sharp on high-density screens)
OPENING, LAST = "opening", "last"
EVENT, MISS = "window_event", "largest_miss"
ENTRY_POINT = "dashboard/streamlit_app.py"
MANIFEST = "m6_screenshots.json"
PROBLEMS = (
    '[data-testid="stException"]',
    '[data-testid="stAlertContentError"]',
    '[data-testid="stAlertContentWarning"]',
)
RUNNING = '[data-testid="stStatusWidgetRunningIcon"]'
CHART = '[data-testid="stPlotlyChart"] .main-svg'
SETTLE_MS = 1500  # Plotly's drawing after the elements arrive
PARK = (WIDTH * 3 // 5, 40)  # the mouse rests in the empty header, over nothing


@dataclass(frozen=True)
class Shot:
    """One screenshot: ``view`` on window ``rule`` at its opening (00:00 NEM of *D*) or last
    issue time (*D* 23:30 NEM), at a viewport ``height`` CSS pixels tall."""

    name: str
    view: str
    rule: int
    at: str
    height: int
    choose: str | None = None
    collapse: tuple[str, ...] = ()
    why: str = ""


SHOTS: tuple[Shot, ...] = (
    Shot(
        "m6_forecast",
        text.FORECAST,
        2,
        OPENING,
        1450,
        why="the holdout's highest-error day, from 00:00 NEM, with the hindsight actuals",
    ),
    Shot(
        "m6_anomalies",
        text.ANOMALIES,
        6,
        LAST,
        1500,
        choose=EVENT,
        collapse=("Table: the events known at t",),
        why="the holdout's largest severe event, closed by the window's last issue time",
    ),
    Shot(
        "m6_explain",
        text.EXPLAIN,
        6,
        LAST,
        1000,
        why="the forecast shown at the event window's last issue time, at its default lead",
    ),
    Shot(
        "m6_evolution",
        text.EVOLUTION,
        2,
        OPENING,
        1100,
        choose=MISS,
        why="the holdout's highest-error day: the target the forecast shown at t missed most",
    ),
)


@dataclass(frozen=True)
class Planned:
    """A shot with its moment and, where the page offers a choice, what is chosen (the
    option's text, which is typed into the page's select box)."""

    shot: Shot
    window: Window
    t: dt.datetime
    choice: Mapping[str, Any] = field(default_factory=dict)
    select_label: str | None = None
    select_text: str | None = None

    def url(self, base: str) -> str:
        return page_url(base, self.shot.view, self.t)


def page_url(base: str, view: str, t: dt.datetime) -> str:
    """The page of ``view`` at ``t``: the default page (the forecast explorer) is served at
    ``/``, the others at ``/<view>``."""
    path = "" if view == text.FORECAST else view
    return f"{base.rstrip('/')}/{path}?t={iso_utc(t)}"


def shot_moment(shot: Shot, window: Window, grid: Grid) -> dt.datetime:
    if shot.at == OPENING:
        return window.opening
    if shot.at == LAST:
        return window.last_issue(grid.issue_every)
    raise ValueError(f"unknown moment {shot.at!r}")


def window_event(events: Sequence[Mapping[str, Any]], window: Window, step: dt.timedelta) -> int:
    """The window's event: the top of rule 6's ranking (``gridcast.showcase.windows``) among
    the severe events of the window's split whose first interval starts on its day."""
    candidates = [
        SevereEvent(
            event_id=int(e["event_id"]),
            split=str(e["split"]),
            first_interval_end=parse_utc(e["first_interval_end"]),
            last_interval_end=parse_utc(e["last_interval_end"]),
            detectors=tuple(e["detectors"]),
        )
        for e in events
        if e["tier"] == "severe" and e["split"] == window.split
    ]
    on_day = [e for e in candidates if nem_date(e.first_interval_end - step) == window.day]
    if not on_day:
        raise ValueError(f"no severe {window.split} event starts on {window.day}")
    ranked = sorted(
        on_day,
        key=lambda e: (-len(e.detectors), -e.duration, e.first_interval_end, e.event_id),
    )
    return ranked[0].event_id


def largest_miss(
    forecast: Mapping[str, Any],
    actuals: Mapping[dt.datetime, float | None],
    targets: Sequence[dt.datetime],
) -> tuple[dt.datetime, float]:
    """Among ``targets``, the one where the forecast's point is furthest from the actual
    (``actuals`` by interval end), with that distance in MW; ties go to the earlier target.
    Targets without a point or an actual are skipped."""
    points = {parse_utc(lead["target_end"]): lead["point_mw"] for lead in forecast["leads"]}
    best: tuple[dt.datetime, float] | None = None
    for target in sorted(targets):
        point, actual = points.get(target), actuals.get(target)
        if point is None or actual is None:
            continue
        miss = abs(float(point) - float(actual))
        if best is None or miss > best[1]:
            best = (target, miss)
    if best is None:
        raise ValueError("no target has both a point forecast and an actual")
    return best


def _actuals(archive: Archive, targets: Sequence[dt.datetime], grid: Grid) -> dict[Any, Any]:
    out: dict[dt.datetime, float | None] = {}
    for request in {target_actuals_request(t, grid.step) for t in targets}:
        for item in archive.get(request)["intervals"]:
            out[parse_utc(item["interval_end"])] = item["demand_mw"]
    return out


def plan(archive: Archive, info: Mapping[str, Any], shots: Sequence[Shot] = SHOTS) -> list[Planned]:
    """Each shot's moment and choice, from the snapshot's windows and responses."""
    meta = archive.meta()
    grid = Grid.from_meta(meta)
    windows = {w.rule: w for w in windows_of(info)}
    out = []
    for shot in shots:
        window = windows[shot.rule]
        t = shot_moment(shot, window, grid)
        if shot.choose == EVENT:
            event_id = window_event(archive.events(meta).events, window, grid.step)
            out.append(
                Planned(
                    shot,
                    window,
                    t,
                    {"event_id": event_id},
                    "Closed event (latest first)",
                    f"Event {event_id} ·",
                )
            )
        elif shot.choose == MISS:
            issue = issue_time_at(t, grid)
            targets = targets_of(issue, grid)
            forecast = archive.get(demand_request(issue))
            target, miss = largest_miss(forecast, _actuals(archive, targets, grid), targets)
            out.append(
                Planned(
                    shot,
                    window,
                    t,
                    {"target_end": iso_utc(target), "miss_mw": miss},
                    "Target: the 5 minutes ending at",
                    text.nem_text(target),
                )
            )
        elif shot.choose is None:
            out.append(Planned(shot, window, t))
        else:
            raise ValueError(f"unknown choice {shot.choose!r}")
    return out


# --------------------------------------------------------------------------- the run


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def streamlit_command(port: int) -> list[str]:
    return [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        ENTRY_POINT,
        "--server.port",
        str(port),
        "--server.address",
        "127.0.0.1",
        "--server.headless",
        "true",
        "--browser.gatherUsageStats",
        "false",
    ]


def streamlit_env(snapshot: Path, base: Mapping[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ if base is None else base)
    env.update(
        GRIDCAST_DASHBOARD_SOURCE="snapshot",
        GRIDCAST_DASHBOARD_SNAPSHOT=str(snapshot),
    )
    return env


def _wait_healthy(base: str, proc: subprocess.Popen[bytes], timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Streamlit exited with code {proc.returncode}")
        try:
            if httpx.get(f"{base}/_stcore/health", timeout=2).status_code == 200:
                return
        except httpx.TransportError:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"Streamlit did not answer at {base} within {timeout_s:.0f} s")


def _settle(page: Any) -> None:
    page.wait_for_timeout(300)
    page.wait_for_selector(RUNNING, state="detached", timeout=120_000)
    page.wait_for_selector(CHART, timeout=120_000)
    page.wait_for_timeout(SETTLE_MS)


def _problems(page: Any) -> list[str]:
    return [
        page.locator(sel).first.inner_text() for sel in PROBLEMS if page.locator(sel).count() > 0
    ]


def shoot(p: Planned, browser: Any, base: str, out_dir: Path) -> Path:
    """One screenshot: the page at ``p.t``, sections collapsed, the choice made."""
    page = browser.new_page(
        viewport={"width": WIDTH, "height": p.shot.height},
        device_scale_factor=SCALE,
        color_scheme="light",
    )
    try:
        page.goto(p.url(base))
        _settle(page)
        for label in p.shot.collapse:
            page.get_by_text(label, exact=True).click()
            _settle(page)
        if p.select_label is not None and p.select_text is not None:
            # Streamlit's select box is a combobox: the chosen option is the input's value,
            # and typing filters the options.
            box = page.locator('[data-testid="stSelectbox"]').filter(has_text=p.select_label)
            field_ = box.locator("input")
            if not field_.input_value().startswith(p.select_text):
                field_.click()
                field_.fill(p.select_text)
                option = page.locator('[role="option"]').filter(has_text=p.select_text)
                option.first.click()
                _settle(page)
            if not field_.input_value().startswith(p.select_text):
                raise RuntimeError(f"{p.shot.name}: could not choose {p.select_text!r}")
            field_.blur()
        page.mouse.move(*PARK)  # no hover state, tooltip or sidebar arrow in the image
        page.wait_for_timeout(300)
        found = _problems(page)
        if found:
            raise RuntimeError(f"{p.shot.name}: the page shows {found}")
        path = out_dir / f"{p.shot.name}.png"
        page.screenshot(path=str(path))
        return path
    finally:
        page.close()


def manifest(
    planned: Sequence[Planned], record: Mapping[str, Any], code: str | None
) -> dict[str, Any]:
    """What each image shows; ``code`` is the checkout's commit when the script ran
    (``<sha>-dirty`` if a tracked file differed)."""
    return {
        "generated_by": "gridcast dashboard-screenshots",
        "code": code,
        "snapshot": {"sha256": record["sha256"], "api_build": record["api_build"]},
        "viewport": {"width": WIDTH, "scale": SCALE, "color_scheme": "light"},
        "shots": [
            {
                "file": f"{p.shot.name}.png",
                "view": p.shot.view,
                "window": p.window.rule,
                "window_title": p.window.title,
                "t": iso_utc(p.t),
                "t_nem": text.nem_text(p.t),
                "height": p.shot.height,
                "why": p.shot.why,
                "choice": dict(p.choice),
                "collapsed": list(p.shot.collapse),
            }
            for p in planned
        ],
    }


def run(
    planned: Sequence[Planned],
    snapshot: Path,
    record: Mapping[str, Any],
    root: Path,
    out_dir: Path,
    code: str | None,
    progress: Callable[[str], None] = print,
    startup_timeout_s: float = 120.0,
) -> list[Path]:
    """Serve the app from ``root`` on the snapshot file, take every planned screenshot into
    ``out_dir``, and write the manifest. Needs Google Chrome (Playwright's ``chrome``
    channel)."""
    from playwright.sync_api import sync_playwright

    port = free_port()
    base = f"http://127.0.0.1:{port}"
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryFile() as log:
        proc = subprocess.Popen(
            streamlit_command(port),
            cwd=root,
            env=streamlit_env(snapshot),
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            _wait_healthy(base, proc, startup_timeout_s)
            progress(f"Streamlit at {base} (the snapshot file {snapshot.name})")
            paths = []
            with sync_playwright() as pw:
                browser = pw.chromium.launch(channel="chrome", headless=True)
                try:
                    for p in planned:
                        path = shoot(p, browser, base, out_dir)
                        progress(f"{path.name}: {p.url(base)} {dict(p.choice) or ''}".rstrip())
                        paths.append(path)
                finally:
                    browser.close()
        except Exception:
            log.seek(0)
            tail = log.read().decode("utf-8", "replace").splitlines()[-20:]
            progress("Streamlit's last output:\n" + "\n".join(tail))
            raise
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
    path = out_dir / MANIFEST
    path.write_text(json.dumps(manifest(planned, record, code), indent=2) + "\n", encoding="utf-8")
    return [*paths, path]
