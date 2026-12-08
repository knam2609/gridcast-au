"""What every page shares: the context of one run, disclosures, and the actuals of a chart."""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import streamlit as st

from gridcast.dashboard import text
from gridcast.dashboard.asof import Grid, Item, actual_days, partition_actuals
from gridcast.dashboard.palette import Palette
from gridcast.dashboard.source import ApiError, Archive, actuals_request


@dataclass(frozen=True)
class Context:
    """One run of a page: the archive, ``/v1/meta``, the moment *t* and the switches."""

    archive: Archive
    meta: Mapping[str, Any]
    grid: Grid
    t: dt.datetime
    hindsight: bool
    palette: Palette
    merge_gap: dt.timedelta


def md(value: str) -> str:
    """Text shown through Streamlit's Markdown with its dollar signs escaped, so that
    '$300/MWh … $5,000' is not read as a formula; nothing else changes."""
    return value.replace("$", r"\$")


def show_disclosures(ctx: Context, view: str, dev_shown: bool) -> None:
    """The view's ``/v1/meta`` disclosures (verbatim) and the dashboard's own notes."""
    st.markdown("**Disclosures**")
    for value in text.disclosures(ctx.meta, view, dev_shown):
        st.caption(md(value))
    for value in text.NOTES[view]:
        st.caption(md(value))


def chart(fig: Any, key: str) -> None:
    st.plotly_chart(fig, key=key, theme=None, width="stretch")


TABLE_PREFIX = "table-"


def table(columns: Mapping[str, list[Any]], key: str) -> None:
    """A table inside a container keyed ``table-<key>``: Streamlit keeps a container's key in
    the messages it sends (a read-only table's own key is dropped), so checks can find it."""
    with st.container(key=TABLE_PREFIX + key):
        st.dataframe(dict(columns), hide_index=True, width="stretch")


@dataclass
class ChartActuals:
    """The actuals of a chart from ``lo`` to ``hi``, fetched by whole NEM day, split at *t*."""

    known: list[Item] = field(default_factory=list)
    later: list[Item] = field(default_factory=list)
    requests: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)


def chart_actuals(ctx: Context, lo: dt.datetime, hi: dt.datetime) -> ChartActuals:
    out = ChartActuals()
    intervals: list[Item] = []
    for day in actual_days(lo, hi, ctx.grid.step):
        request = actuals_request(day)
        try:
            body = ctx.archive.get(request)
        except ApiError as exc:
            out.problems.append(f"Actuals of {day:%-d %b %Y} (NEM): {exc}")
            continue
        out.requests.append(request.key)
        intervals.extend(body["intervals"])
    out.known, out.later = partition_actuals(intervals, ctx.t, lo, hi)
    return out
