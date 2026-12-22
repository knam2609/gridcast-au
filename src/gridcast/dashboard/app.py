"""The Streamlit app (m6_plan.md §2): the shared sidebar, the four pages, and the guard that
keeps a failing request or a bug from showing a traceback (V5).

* :func:`main` is the entry point (``dashboard/streamlit_app.py``): ``st.navigation`` over the
  four pages, and from the live API also the Monitoring page (M7, :data:`LIVE_PAGES`).
* :func:`run_page` draws one page with the same sidebar, for ``AppTest`` (the tests and
  step 5's verification), without the navigation.

The moment *t* lives in ``st.session_state["t"]`` (UTC). It starts from the ``t`` query
parameter when one is given (any ISO 8601 time with an offset, moved into the replay
range), and the query parameter follows it, so a moment can be linked to. The sidebar's
date and time are NEM time. Without a link, the live app opens at the last issue time where
every product is published.

From a snapshot that lists windows (the public app), the sidebar offers those windows and
keeps *t* inside the chosen one, so every reachable moment is in the snapshot. It opens on
the snapshot's opening window at 00:00 NEM of its day; a link to a moment in a window opens
that window.

Tests replace the archive with :func:`use_archive` (``AppTest`` runs the script in this
process); otherwise it is built once from :mod:`gridcast.dashboard.settings`.
"""

from __future__ import annotations

import datetime as dt
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import streamlit as st

from gridcast.dashboard import settings, text
from gridcast.dashboard.asof import Grid, issue_time_at, opening_issue, step_days, step_issues
from gridcast.dashboard.pages import anomalies, evolution, explain, forecast, monitoring
from gridcast.dashboard.pages.common import Context
from gridcast.dashboard.palette import for_mode
from gridcast.dashboard.snapshot import (
    Window,
    open_snapshot,
    opening_window,
    window_at,
    windows_of,
)
from gridcast.dashboard.source import (
    ApiSource,
    Archive,
    CachingSource,
    Source,
    SourceError,
    settled,
    snapshot_info,
)
from gridcast.dashboard.times import from_nem, iso_utc, nem_date, parse_utc, to_nem

log = logging.getLogger("gridcast.dashboard")

TITLE = "GridCast-AU"
PAGES: dict[str, tuple[str, Callable[[Context], None]]] = {
    text.FORECAST: ("Forecast explorer", forecast.render),
    text.ANOMALIES: ("Anomaly browser", anomalies.render),
    text.EXPLAIN: ("Forecast explanation", explain.render),
    text.EVOLUTION: ("Evolution and scorecard", evolution.render),
}
# Pages of the live API only (M7): not replay views, never exported to a snapshot.
LIVE_PAGES: dict[str, tuple[str, Callable[[Context], None]]] = {
    text.MONITORING: ("Live monitoring", monitoring.render),
}

_override: Archive | None = None


def use_archive(archive: Archive | None) -> None:
    """Tests: draw every page from ``archive`` (``None`` restores the configured one)."""
    global _override
    _override = archive


@st.cache_resource(show_spinner="Loading the archive (the public snapshot downloads once)…")
def _configured_archive() -> Archive:
    cfg = settings.load()
    source: Source
    size = cfg.cache_mb * 1024 * 1024
    if cfg.source == "api":
        source = ApiSource(cfg.api_url, cfg.api_timeout_s)
        return Archive(CachingSource(source, size, keep=settled))
    source = open_snapshot(cfg.snapshot_record, cfg.snapshot_file, cfg.snapshot_cache)
    return Archive(CachingSource(source, size))


def _archive() -> Archive:
    return _override if _override is not None else _configured_archive()


# --------------------------------------------------------------------------- the moment


def _sync_widgets(t: dt.datetime) -> None:
    nem = to_nem(t)
    st.session_state["w_date"] = nem.date()
    st.session_state["w_time"] = nem.time().replace(tzinfo=None)


def _set_moment(t: dt.datetime) -> None:
    st.session_state["t"] = t
    _sync_widgets(t)


def _from_widgets(grid: Grid) -> None:
    day, clock = st.session_state["w_date"], st.session_state["w_time"]
    if day is None or clock is None:
        _sync_widgets(st.session_state["t"])
        return
    _set_moment(grid.clamp(from_nem(day, clock)))


def _step(grid: Grid, unit: str, n: int) -> None:
    t = st.session_state["t"]
    _set_moment(step_issues(t, n, grid) if unit == "issue" else step_days(t, n, grid))


@dataclass(frozen=True)
class Replay:
    """Which moments can be chosen: the whole archive (``windows`` empty), or a snapshot's
    windows, opening on ``windows[opening_window]``."""

    grid: Grid
    meta: Mapping[str, Any]
    windows: list[Window]
    opening_window: int | None

    @property
    def opening(self) -> dt.datetime:
        if self.opening_window is None:
            return opening_issue(self.meta, self.grid)
        return self.windows[self.opening_window].opening

    def grid_of(self, window: int | None) -> Grid:
        return self.grid if window is None else self.windows[window].grid(self.grid)


def _initial_moment(replay: Replay) -> tuple[dt.datetime, int | None, str | None]:
    """``(t, window, note)`` for a new session, from the ``t`` link if there is one."""
    start, window = replay.opening, replay.opening_window
    raw = st.query_params.get("t")
    if not raw:
        return start, window, None
    try:
        t = parse_utc(raw)
    except ValueError:
        return start, window, f"The link's t={raw!r} is not a time with an offset; ignored."
    if replay.windows:
        found = window_at(replay.windows, t, replay.grid)
        if found is None:
            assert window is not None
            return (
                start,
                window,
                f"The link's t={raw!r} is not in the public snapshot's windows; opened "
                f"{replay.windows[window].title} instead.",
            )
        return replay.grid_of(found).clamp(t), found, None
    if not replay.grid.contains(t):
        note = f"The link's t={raw!r} is outside the replay; moved into it."
        return replay.grid.clamp(t), None, note
    return replay.grid.clamp(t), None, None


def _to_window(replay: Replay) -> None:
    _set_moment(replay.windows[st.session_state["w_window"]].opening)


def _moment(replay: Replay) -> tuple[dt.datetime, Grid]:
    """*t* and the grid it moves in (the chosen window's, from a windowed snapshot)."""
    ss = st.session_state
    if "t" not in ss:
        start, window, note = _initial_moment(replay)
        ss["t_note"] = note
        if window is not None:
            ss["w_window"] = window
        _set_moment(start)
    window = ss.get("w_window") if replay.windows else None
    grid = replay.grid_of(window)
    if not grid.contains(ss["t"]):  # never expected: every change keeps t in its grid
        _set_moment(grid.clamp(ss["t"]))
    t: dt.datetime = ss["t"]
    st.query_params["t"] = iso_utc(t)
    return t, grid


def _sidebar(
    archive: Archive, meta: Mapping[str, Any], replay: Replay
) -> tuple[dt.datetime, Grid, bool]:
    sb = st.sidebar
    sb.title(TITLE)
    sb.caption(
        "Victoria (VIC1) electricity demand forecasts with their intervals, the price "
        "baselines and anomaly events, replayed as of a moment t."
    )
    t, grid = _moment(replay)
    if replay.windows:
        sb.selectbox(
            "Snapshot window",
            list(range(len(replay.windows))),
            format_func=lambda i: replay.windows[i].option,
            key="w_window",
            on_change=_to_window,
            args=(replay,),
        )
        chosen = replay.windows[st.session_state["w_window"]]
        sb.caption(f"Window {chosen.rule} of {len(replay.windows)}: {chosen.title}.")
    sb.markdown("**As of t (NEM time, UTC+10)**")
    sb.date_input(
        "Date (NEM)",
        key="w_date",
        min_value=nem_date(grid.first_moment),
        max_value=nem_date(grid.last_moment),
        on_change=_from_widgets,
        args=(grid,),
        format="YYYY-MM-DD",
    )
    sb.time_input(
        "Time (NEM)",
        key="w_time",
        step=dt.timedelta(minutes=5),
        on_change=_from_widgets,
        args=(grid,),
    )
    for row in (
        (("‹ 30 min", "issue", -1), ("30 min ›", "issue", 1)),
        (("« 1 day", "day", -1), ("1 day »", "day", 1)),
    ):
        for col, (label, unit, n) in zip(sb.columns(2), row, strict=True):
            col.button(
                label,
                key=f"step_{unit}_{n}",
                on_click=_step,
                args=(grid, unit, n),
                width="stretch",
            )
    note = st.session_state.get("t_note")
    if note:
        sb.warning(note)
    sb.markdown(f"t = **{text.nem_text(t)}**")
    sb.caption(
        f"{text.local_text(t)} · forecast shown: issued {text.nem_text(issue_time_at(t, grid))}"
    )
    hindsight = sb.toggle("Hindsight layer", value=True, key="hindsight")
    sb.caption(text.NOTE_HINDSIGHT)
    sb.divider()
    sb.caption(
        f"Data: {archive.source.name}, read-only archive (API version {meta['api_version']})."
    )
    info = snapshot_info(archive.source)
    if replay.windows and info is not None:
        sb.caption(text.snapshot_note(info))
    sb.markdown("**Data licences**")
    for line in text.licences(meta):
        sb.caption(line)
    return t, grid, hindsight


def _theme() -> str | None:
    try:
        return st.context.theme.type
    except Exception:  # no theme outside a browser session (AppTest)
        return None


def _context() -> Context:
    """The run's context; on a failure to reach the archive, a message and a stop."""
    try:
        archive = _archive()
        meta = archive.meta()
        full = Grid.from_meta(meta)
        info = snapshot_info(archive.source)
        windows = windows_of(info)
        replay = Replay(
            full, meta, windows, opening_window(windows, info) if windows and info else None
        )
    except (SourceError, ValueError) as exc:
        st.title(TITLE)
        st.error(str(exc))
        st.stop()
    t, grid, hindsight = _sidebar(archive, meta, replay)
    return Context(
        archive=archive,
        meta=meta,
        grid=grid,
        t=t,
        hindsight=hindsight,
        palette=for_mode(_theme()),
        merge_gap=settings.MERGE_GAP,
    )


def guarded(name: str, ctx: Context) -> None:
    """Draw page ``name``: a failed request shows its message, any other error a fixed
    message (logged with its traceback, never shown)."""
    title, render = {**PAGES, **LIVE_PAGES}[name]
    st.title(title)
    try:
        render(ctx)
    except SourceError as exc:
        st.error(str(exc))
    except Exception:
        log.exception("dashboard page %s failed at t=%s", name, iso_utc(ctx.t))
        st.error(text.UNEXPECTED)


def run_page(name: str) -> None:
    ctx = _context()
    guarded(name, ctx)


def main() -> None:
    st.set_page_config(page_title=f"{TITLE} dashboard", layout="wide")
    ctx = _context()

    def page(name: str) -> st.Page:
        def run() -> None:
            guarded(name, ctx)

        run.__name__ = f"page_{name}"
        title = {**PAGES, **LIVE_PAGES}[name][0]
        return st.Page(run, title=title, url_path=name, default=name == text.FORECAST)

    live = snapshot_info(ctx.archive.source) is None
    names = [*PAGES, *(LIVE_PAGES if live else ())]
    st.navigation([page(name) for name in names]).run()
