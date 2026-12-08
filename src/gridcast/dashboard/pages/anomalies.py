"""Anomaly browser (m6_plan.md §2.2, view 2): the v2 events known at *t* on a timeline and in
a list, filtered, and one closed event's summary and evidence."""

from __future__ import annotations

import datetime as dt
from typing import Any

import streamlit as st

from gridcast.dashboard import figures, text
from gridcast.dashboard.asof import EventAt, events_at, evidence_layers
from gridcast.dashboard.pages.common import Context, chart, md, show_disclosures, table
from gridcast.dashboard.source import ApiError, event_request
from gridcast.dashboard.times import iso_utc, parse_utc

WINDOWS = {"7 days": 7, "30 days": 30, "1 year": 365}
DEFAULT_WINDOW = "30 days"
TIERS = ("notable", "severe")


def _options(events: list[Any], field: str) -> list[str]:
    return sorted({v for e in events for v in e[field]})


def _event_label(s: EventAt) -> str:
    ev = s.event
    assert ev is not None
    return f"Event {ev['event_id']} · {ev['tier']} · from {text.nem_text(s.first_interval_end)}"


def render(ctx: Context) -> None:
    listing = ctx.archive.events(ctx.meta)
    events = listing.events

    cols = st.columns(4)
    window = cols[0].selectbox(
        "Window (first alert before t)",
        list(WINDOWS),
        index=list(WINDOWS).index(DEFAULT_WINDOW),
        key="anomaly_window",
    )
    tiers = cols[1].multiselect("Tier", list(TIERS), key="anomaly_tiers")
    categories = cols[2].multiselect(
        "Category", _options(events, "categories"), key="anomaly_categories"
    )
    detectors = cols[3].multiselect(
        "Detector", _options(events, "detectors"), key="anomaly_detectors"
    )
    since = ctx.t - dt.timedelta(days=WINDOWS[window])
    recent = [e for e in events if parse_utc(e["first_interval_end"]) > since]
    shown = events_at(
        recent,
        ctx.t,
        ctx.merge_gap,
        tiers=tiers or None,
        categories=categories or None,
        detectors=detectors or None,
    )
    n_open = sum(s.state == "open" for s in shown)
    st.markdown(
        f"**{len(shown) - n_open} closed** and **{n_open} open** events in the {window} to t "
        "(filters apply to closed events only)."
    )
    chart(
        figures.events_figure(shown, listing.requests, ctx.t, ctx.palette, window), "events_chart"
    )
    with st.expander("Table: the events known at t", expanded=True):
        table(figures.events_table(shown), "events_table")

    closed = [s for s in reversed(shown) if s.state == "closed"]
    st.subheader("Event detail")
    if not closed:
        st.info("No closed event in the window: an event's detail is shown once it has closed.")
    else:
        by_id = {int(s.event["event_id"]): s for s in closed if s.event is not None}
        pick = st.selectbox(
            "Closed event (latest first)",
            list(by_id),
            format_func=lambda i: _event_label(by_id[i]),
            key=f"anomaly_event-{iso_utc(ctx.t)}",
        )
        _detail(ctx, by_id[pick])
    show_disclosures(ctx, text.ANOMALIES, dev_shown=False)


def _detail(ctx: Context, pick: EventAt) -> None:
    assert pick.event is not None
    request = event_request(int(pick.event["event_id"]))
    try:
        detail = ctx.archive.get(request)
    except ApiError as exc:
        st.warning(f"Event detail: {exc}")
        return
    st.markdown(md(detail["summary"]))
    st.caption(
        f"{text.SPLIT_NAMES[detail['split']].capitalize()} run {detail['run_id']} · peak "
        f"{text.nem_text(parse_utc(detail['peak_interval_end']))} · lowest p "
        f"{'none (price lines only)' if detail['min_p'] is None else detail['min_p']}"
    )
    layers = evidence_layers(detail["evidence"])
    st.markdown("**Evidence known at the time** (relative to the event's peak)")
    for group, items in layers.known.items():
        st.markdown(f"*{group}*")
        table(figures.evidence_table(items), f"evidence_known_{group}")
    n_later = sum(len(v) for v in layers.hindsight.values())
    if not n_later:
        return
    if ctx.hindsight:
        st.markdown("**Hindsight: retrospective evidence** (published after the event)")
        for group, items in layers.hindsight.items():
            st.markdown(f"*{group}*")
            table(figures.evidence_table(items), f"evidence_hindsight_{group}")
    else:
        st.caption(f"{n_later} retrospective evidence items are hidden (hindsight is off).")
