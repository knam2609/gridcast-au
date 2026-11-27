"""The Streamlit app (m6_plan.md §2): the shared sidebar, the four pages, and the guard that
keeps a failing request or a bug from showing a traceback (V5).

* :func:`main` is the entry point (``dashboard/streamlit_app.py``): ``st.navigation`` over the
  four pages.
* :func:`run_page` draws one page with the same sidebar, for ``AppTest`` (the tests and
  step 5's verification), without the navigation.

The moment *t* lives in ``st.session_state["t"]`` (UTC). It starts from the ``t`` query
parameter when one is given (any ISO 8601 time with an offset, moved into the replay
range), else at the last issue time, and the query parameter follows it, so a moment can be
linked to. The sidebar's date and time are NEM time.

Tests replace the archive with :func:`use_archive` (``AppTest`` runs the script in this
process); otherwise it is built once from :mod:`gridcast.dashboard.settings`.
"""

from __future__ import annotations

import datetime as dt
import logging
from collections.abc import Callable

import streamlit as st

from gridcast.dashboard import settings, text
from gridcast.dashboard.asof import Grid, issue_time_at, step_days, step_issues
from gridcast.dashboard.pages import anomalies, evolution, explain, forecast
from gridcast.dashboard.pages.common import Context
from gridcast.dashboard.palette import for_mode
from gridcast.dashboard.source import (
    ApiSource,
    Archive,
    CachingSource,
    SnapshotSource,
    Source,
    SourceError,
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

_override: Archive | None = None


def use_archive(archive: Archive | None) -> None:
    """Tests: draw every page from ``archive`` (``None`` restores the configured one)."""
    global _override
    _override = archive


@st.cache_resource(show_spinner=False)
def _configured_archive() -> Archive:
    cfg = settings.load()
    source: Source
    if cfg.source == "api":
        source = ApiSource(cfg.api_url, cfg.api_timeout_s)
    elif cfg.snapshot_file is None:
        raise SourceError(
            "No snapshot file is configured: set GRIDCAST_DASHBOARD_SNAPSHOT, or "
            "GRIDCAST_DASHBOARD_SOURCE=api for the local API."
        )
    else:
        source = SnapshotSource(cfg.snapshot_file)
    return Archive(CachingSource(source, cfg.cache_mb * 1024 * 1024))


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


def _initial_moment(grid: Grid) -> tuple[dt.datetime, str | None]:
    raw = st.query_params.get("t")
    if not raw:
        return grid.last_issue, None
    try:
        t = parse_utc(raw)
    except ValueError:
        return grid.last_issue, f"The link's t={raw!r} is not a time with an offset; ignored."
    if not grid.contains(t):
        return grid.clamp(t), f"The link's t={raw!r} is outside the replay; moved into it."
    return grid.clamp(t), None


def _moment(grid: Grid) -> dt.datetime:
    ss = st.session_state
    if "t" not in ss:
        start, note = _initial_moment(grid)
        ss["t_note"] = note
        _set_moment(start)
    t: dt.datetime = ss["t"]
    st.query_params["t"] = iso_utc(t)
    return t


def _sidebar(archive: Archive, meta: dict, grid: Grid) -> tuple[dt.datetime, bool]:
    sb = st.sidebar
    sb.title(TITLE)
    sb.caption(
        "Victoria (VIC1) electricity demand forecasts with their intervals, the price "
        "baselines and anomaly events, replayed as of a moment t."
    )
    t = _moment(grid)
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
    sb.markdown("**Data licences**")
    for line in text.licences(meta):
        sb.caption(line)
    return t, hindsight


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
        grid = Grid.from_meta(meta)
    except (SourceError, ValueError) as exc:
        st.title(TITLE)
        st.error(str(exc))
        st.stop()
    t, hindsight = _sidebar(archive, meta, grid)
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
    title, render = PAGES[name]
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
        title = PAGES[name][0]
        return st.Page(run, title=title, url_path=name, default=name == text.FORECAST)

    st.navigation([page(name) for name in PAGES]).run()
