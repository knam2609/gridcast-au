"""Forecast explanation (m6_plan.md §2.2, view 3): for a chosen lead of the forecast shown at
*t*, the anchor, the base value and the feature contributions (SHAP), as the API serves them,
with E1's gate."""

from __future__ import annotations

from typing import Any

import streamlit as st

from gridcast.dashboard import figures, text
from gridcast.dashboard.asof import issue_time_at
from gridcast.dashboard.pages.common import Context, chart, md, show_disclosures, table
from gridcast.dashboard.source import ApiError, explain_request
from gridcast.dashboard.times import iso_utc, parse_utc


def render(ctx: Context) -> None:
    issue = issue_time_at(ctx.t, ctx.grid)
    st.markdown(f"Forecast explained: issued **{text.nem_text(issue)}**, the forecast shown at t.")
    post = ctx.meta["splits"].get("post")
    if post is not None and parse_utc(post[0]) <= issue:
        st.info(text.NOTE_EXPLAIN_POST)
        return
    request = explain_request(issue)
    try:
        explanation = ctx.archive.get(request)
    except ApiError as exc:
        st.warning(f"Explanation: {exc}")
        show_disclosures(ctx, text.EXPLAIN, dev_shown=False)
        return
    dev_shown = explanation["split"] == "dev"
    st.markdown(f"**{text.split_label([explanation['split']])}**")
    by_lead: dict[int, Any] = {int(x["lead"]): x for x in explanation["leads"]}
    peak = figures.peak_lead(explanation)
    if peak is None:
        st.info("No lead of this forecast has a stored forecast to explain.")
        show_disclosures(ctx, text.EXPLAIN, dev_shown)
        return
    leads = list(by_lead)
    lead = st.selectbox(
        "Lead (opens on the forecast's highest point)",
        leads,
        index=leads.index(peak),
        format_func=lambda h: text.lead_label(by_lead[h]),
        key=f"explain_lead-{iso_utc(issue)}",
    )
    item = by_lead[lead]
    chart(figures.explanation_figure(explanation, request.key, lead, ctx.palette), "explain_chart")
    st.markdown("**How the forecast adds up**")
    table(figures.decomposition_table(item), "explain_sum")
    with st.expander("Table: every feature's value and contribution", expanded=False):
        table(figures.features_table(item), "explain_features")
    gate = explanation["gate"]
    st.caption(
        f"E1 gate ({gate['n']} leads explained): "
        + ("passed" if gate["passed"] else "failed")
        + ". The API withholds an explanation whose gate fails."
    )
    with st.expander("Table: E1's gate as served"):
        table(figures.gate_table(gate), "explain_gate")
    missing = explanation["leads_without_forecast"]
    if missing:
        st.caption(
            "Leads without a stored forecast (not explained): " + ", ".join(str(h) for h in missing)
        )
    st.caption(md(explanation["method"]))
    show_disclosures(ctx, text.EXPLAIN, dev_shown)
