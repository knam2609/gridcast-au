"""Evolution and scorecard (m6_plan.md §2.2, view 4): every forecast of a chosen half-hour
target issued by *t*, and the pooled metrics ``/v1/meta`` serves (whole-period hindsight)."""

from __future__ import annotations

import datetime as dt

import streamlit as st

from gridcast.dashboard import figures, text
from gridcast.dashboard.asof import actual_is_known, issue_time_at, known_evolution, targets_of
from gridcast.dashboard.pages.common import Context, chart, show_disclosures, table
from gridcast.dashboard.source import ApiError, actuals_request, evolution_request
from gridcast.dashboard.times import iso_utc, nem_date, parse_utc


def render(ctx: Context) -> None:
    issue = issue_time_at(ctx.t, ctx.grid)
    targets = targets_of(issue, ctx.grid)
    target = st.selectbox(
        "Target: the 5 minutes ending at (a half-hour of the forecast shown at t)",
        targets,
        index=0,
        format_func=text.nem_text,
        key=f"evolution_target-{iso_utc(issue)}",
    )
    request = evolution_request(target)
    try:
        evolution = ctx.archive.get(request)
    except ApiError as exc:
        st.warning(f"Evolution: {exc}")
    else:
        known = known_evolution(evolution["items"], ctx.t)
        actual, actual_key = _actual(ctx, target)
        st.markdown(
            f"**{text.split_label([i['split'] for i in known])}** · {len(known)} forecasts of "
            "this target issued by t"
        )
        fig = figures.evolution_figure(
            evolution,
            request.key,
            known,
            actual,
            actual_key,
            actual_is_known(target, ctx.t),
            ctx.palette,
            ctx.hindsight,
        )
        chart(fig, "evolution_chart")
        with st.expander("Table: the forecasts of this target issued by t"):
            table(figures.evolution_table(known), "evolution_table")

    st.subheader("Scorecard")
    st.caption(text.NOTE_SCORECARD)
    table(figures.scorecard_table(ctx.meta), "scorecard")
    show_disclosures(ctx, text.EVOLUTION, dev_shown=True)


def _actual(ctx: Context, target: dt.datetime) -> tuple[dict | None, str | None]:
    """The actual interval ending at the target, from its NEM day's actuals (or none)."""
    request = actuals_request(nem_date(target - ctx.grid.step))
    try:
        body = ctx.archive.get(request)
    except ApiError as exc:
        st.caption(f"Actual at the target: {exc}")
        return None, None
    for item in body["intervals"]:
        if parse_utc(item["interval_end"]) == target:
            return item, request.key
    return None, None
