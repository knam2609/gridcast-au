"""Live monitoring (M7 step 4d): the worker now, as ``/v1/monitor/*`` serves it.

What is stored today: the latest tick and each step's record, the feeds' newest rows, the
published cycles (counts, the last 24 hours' wall times) and the live retrains. Step 5 adds
the alarms, rolling accuracy and coverage, the alert rate and drift.

The page does not replay: the moment *t* does not apply. From a snapshot (the public app)
it only says that monitoring needs the live API.
"""

from __future__ import annotations

import datetime as dt

import streamlit as st

from gridcast.dashboard import figures, text
from gridcast.dashboard.pages.common import Context, chart, table
from gridcast.dashboard.source import monitor_cycles_request, monitor_ticks_request, snapshot_info
from gridcast.dashboard.times import parse_utc

WINDOW = dt.timedelta(hours=24)


def render(ctx: Context) -> None:
    if snapshot_info(ctx.archive.source) is not None:
        st.info(text.NOTE_MONITOR_SNAPSHOT)
        return
    st.caption(text.NOTE_MONITOR_NOW)
    status = ctx.archive.monitor_status()
    now = parse_utc(status["now"])
    worker, cycles, retrains = status["worker"], status["cycles"], status["retrains"]

    tick = worker["last_tick"]
    last_issue = cycles["last_issue"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Last worker tick",
        "none recorded" if tick is None else text.age_text(now, parse_utc(tick["started_at"])),
        None if tick is None else ("all steps ok" if tick["ok"] else "a step failed"),
        delta_color="off",
    )
    c2.metric(
        "Newest issue time published",
        "none yet" if last_issue is None else text.nem_text(parse_utc(last_issue)),
        f"next: {text.nem_text(parse_utc(cycles['next_issue']))}",
        delta_color="off",
    )
    c3.metric(
        "Cycles published",
        f"{cycles['published']:,}",
        f"{cycles['live']:,} live, {cycles['backfill']:,} backfill",
        delta_color="off",
    )
    c4.metric(
        "Serving retrain",
        retrains["serving"] or "none",
        f"next scheduled: {retrains['next_scheduled']}"
        + (f" · due: {retrains['due']}" if retrains["due"] else ""),
        delta_color="off",
    )
    open_note = (
        ""
        if cycles["open_events"] is None
        else f"; still open at {text.nem_text(parse_utc(cycles['open_events_at']))}: "
        f"{cycles['open_events']} (published once they close)"
    )
    st.caption(
        f"Ticks in the last 24 h: {worker['ticks_24h']} ({worker['failed_ticks_24h']} with a "
        f"failed step). Anomaly events published (closed): {cycles['events']}{open_note}. "
        f"Server time {text.nem_text(now)}."
    )

    st.markdown("**Feeds: newest row stored**")
    table(figures.feeds_table(status), "monitor_feeds")

    st.markdown("**Worker steps (last 7 days)**")
    if worker["steps"]:
        table(figures.steps_table(status), "monitor_steps")
    else:
        st.info("No tick recorded in the last 7 days.")

    st.markdown("**Cycles, last 24 hours of issue times**")
    end = parse_utc(cycles["next_issue"])
    request = monitor_cycles_request(end - WINDOW, end)
    body = ctx.archive.get(request)
    if body["cycles"]:
        chart(figures.cycles_figure(body, request.key, ctx.palette), "monitor_cycles")
    else:
        st.info("No cycle published in this window.")

    ticks = ctx.archive.get(monitor_ticks_request(now - WINDOW, now))
    failed = figures.failed_ticks_table(ticks)
    if failed["errors"]:
        st.markdown("**Ticks with a failed step (last 24 h)**")
        table(failed, "monitor_failed_ticks")

    st.markdown("**Live retrains**")
    if retrains["stored"]:
        table(figures.retrains_table(status), "monitor_retrains")
    else:
        st.info("No live retrain stored.")
