"""Forecast explorer (m6_plan.md §2.2, view 1): the demand forecast shown at *t* with its
bands and the actuals, then the price baselines of the same issue time."""

from __future__ import annotations

import datetime as dt

import streamlit as st

from gridcast.dashboard import figures, text
from gridcast.dashboard.asof import issue_time_at
from gridcast.dashboard.pages.common import (
    Context,
    chart,
    chart_actuals,
    show_disclosures,
    table,
)
from gridcast.dashboard.source import ApiError, demand_request, price_request

LOOKBACK = dt.timedelta(hours=6)  # actuals drawn before the issue time, for context


def render(ctx: Context) -> None:
    issue = issue_time_at(ctx.t, ctx.grid)
    lo, hi = issue - LOOKBACK, issue + ctx.grid.horizon
    actuals = chart_actuals(ctx, lo, hi)
    for problem in actuals.problems:
        st.warning(problem)
    st.markdown(
        f"Forecast shown: issued **{text.nem_text(issue)}**, the latest issue time at or before t."
    )

    dev_shown = False
    request = demand_request(issue)
    try:
        demand = ctx.archive.get(request)
    except ApiError as exc:
        st.warning(f"Demand forecast: {exc}")
    else:
        dev_shown = demand["split"] == "dev"
        st.markdown(f"**{text.split_label([demand['split']])}** · {demand['interval_method']}")
        fig = figures.demand_figure(
            demand,
            request.key,
            actuals.known,
            actuals.later,
            actuals.requests,
            ctx.t,
            ctx.palette,
            ctx.hindsight,
        )
        chart(fig, "demand_chart")
        missing = figures.leads_without_forecast(demand)
        st.caption(
            "Leads without a stored forecast: "
            + (", ".join(str(h) for h in missing) if missing else "none")
        )
        with st.expander("Table: the demand forecast by lead"):
            table(figures.demand_table(demand), "demand_table")

    request = price_request(issue)
    try:
        price = ctx.archive.get(request)
    except ApiError as exc:
        st.warning(f"Price baselines: {exc}")
    else:
        dev_shown = dev_shown or price["split"] == "dev"
        st.markdown(f"**{text.split_label([price['split']])}** · {price['label']}")
        fig = figures.price_figure(
            price,
            request.key,
            actuals.known,
            actuals.later,
            actuals.requests,
            ctx.t,
            ctx.palette,
            ctx.hindsight,
        )
        chart(fig, "price_chart")
        with st.expander("Table: the price baselines by lead"):
            table(figures.price_table(price), "price_table")

    show_disclosures(ctx, text.FORECAST, dev_shown)
