"""Live monitoring (M7 steps 4d and 5d): the worker now, as ``/v1/monitor/*`` serves it.

The open alarms and those of the last 7 days, the latest tick and each step's record, the
feeds' newest rows, the published cycles (counts, the last 24 hours' wall times), the daily
metrics against their limits (rolling accuracy and coverage, alert rate, drift) and the live
retrains.

The page does not replay: the moment *t* does not apply. From a snapshot (the public app)
it only says that monitoring needs the live API.
"""

from __future__ import annotations

import datetime as dt

import streamlit as st

from gridcast.dashboard import figures, text
from gridcast.dashboard.pages.common import Context, chart, table
from gridcast.dashboard.source import (
    monitor_alarms_request,
    monitor_cycles_request,
    monitor_days_request,
    monitor_ticks_request,
    snapshot_info,
)
from gridcast.dashboard.times import parse_utc

WINDOW = dt.timedelta(hours=24)
ALARMS_WINDOW = dt.timedelta(days=7)
DAYS_WINDOW = dt.timedelta(days=60)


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

    alarms = status["open_alarms"]
    st.markdown(f"**Open alarms: {len(alarms) or 'none'}**")
    if alarms:
        table(figures.alarms_table(alarms, closed=False), "monitor_open_alarms")
    recent = ctx.archive.get(monitor_alarms_request(now - ALARMS_WINDOW, now))
    closed = [a for a in recent["alarms"] if a["closed_at"] is not None]
    if closed:
        st.markdown("**Alarms closed in the last 7 days**")
        table(figures.alarms_table(closed, closed=True), "monitor_closed_alarms")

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

    st.markdown("**Daily metrics against their limits**")
    st.caption(text.NOTE_MONITOR_DAILY)
    request = monitor_days_request(now - DAYS_WINDOW, now)
    body = ctx.archive.get(request)
    if body["days"]:
        for metric, title, y_title in (
            ("accuracy", "Error of the served demand forecast, rolling 7 days", "MAE, MW"),
            ("coverage", "Coverage of the served 80% interval, rolling 7 days", "share"),
        ):
            if any(d["metric"] == metric for d in body["days"]):
                fig = figures.daily_figure(body, metric, request.key, title, y_title, ctx.palette)
                chart(fig, f"monitor_{metric}")
        table(figures.days_table(body), "monitor_days")
    else:
        st.info("No complete NEM day measured in the last 60 days.")

    st.markdown("**Live retrains**")
    if retrains["stored"]:
        table(figures.retrains_table(status), "monitor_retrains")
    else:
        st.info("No live retrain stored.")
