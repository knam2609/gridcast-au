"""Plotly figures and table columns of the four views and the Monitoring page: API
responses in, figures out (pure).

Every drawn value is a field of an API response, handed over as it was parsed (V1): numbers
are passed as Python floats (plain JSON lists in the spec, never numpy arrays) and times
only go through the stated UTC → NEM conversion (:func:`gridcast.dashboard.text.nem_axis`).
Nothing is summed, rounded or derived in the data; rounding happens only in hover and label
text.

Each data trace carries ``meta`` saying where its values come from, for the checks of
step 5 (V1, V3): ``role``, ``layer`` (``known`` or ``hindsight``), ``requests`` (the request
keys), ``items`` (the list of the body the points are items of), and the ``x``/``y`` fields
(``"nem:<field>"`` for a converted time; ``None`` for a fixed category, such as the "open"
row of the event timeline). Shapes (the line at *t*) are not data.
"""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Mapping, Sequence
from typing import Any

import plotly.graph_objects as go

from gridcast.dashboard.asof import EventAt, Item
from gridcast.dashboard.palette import Palette
from gridcast.dashboard.text import (
    ACTUAL_KNOWN,
    ACTUAL_LATER,
    SPLIT_NAMES,
    age_text,
    nem_axis,
    nem_point,
    nem_text,
)
from gridcast.dashboard.times import parse_utc

BANDS = ((95, "lo95_mw", "hi95_mw"), (80, "lo80_mw", "hi80_mw"), (50, "lo50_mw", "hi50_mw"))
NEM_AXIS_TITLE = "NEM time (UTC+10)"
Columns = dict[str, list[Any]]


def _meta(
    role: str,
    layer: str,
    requests: Sequence[str],
    items: str,
    x: str | None,
    y: str | None,
) -> dict[str, Any]:
    return {
        "role": role,
        "layer": layer,
        "requests": list(requests),
        "items": items,
        "x": x,
        "y": y,
    }


def _xs(items: Sequence[Item], field: str) -> list[str]:
    return [nem_axis(i[field]) for i in items]


def _ys(items: Sequence[Item], field: str) -> list[Any]:
    return [i[field] for i in items]


def _layout(fig: go.Figure, palette: Palette, title: str, y_title: str, x_title: str) -> None:
    fig.update_layout(
        title={"text": title, "font": {"size": 15, "color": palette.ink}},
        paper_bgcolor=palette.surface,
        plot_bgcolor=palette.surface,
        font={"color": palette.ink_secondary, "family": "system-ui, sans-serif"},
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.0, "x": 0, "title": None},
        margin={"l": 60, "r": 20, "t": 70, "b": 50},
        height=420,
    )
    axis = {
        "gridcolor": palette.grid,
        "linecolor": palette.axis,
        "zeroline": False,
        "showline": True,
    }
    fig.update_xaxes(title=x_title, **axis)
    fig.update_yaxes(title=y_title, separatethousands=True, **axis)


def _mark_t(fig: go.Figure, t: dt.datetime, palette: Palette) -> None:
    x = nem_point(t)
    fig.add_shape(
        type="line", x0=x, x1=x, y0=0, y1=1, yref="paper", line={"color": palette.ink, "width": 1}
    )
    fig.add_annotation(
        x=x,
        y=1,
        yref="paper",
        text="t",
        showarrow=False,
        yanchor="bottom",
        font={"color": palette.ink},
    )


def _bands(
    fig: go.Figure,
    items: Sequence[Item],
    x_field: str,
    key: str,
    list_name: str,
    palette: Palette,
) -> None:
    xs = _xs(items, x_field)
    colours = {95: palette.band95, 80: palette.band80, 50: palette.band50}
    for level, lo, hi in BANDS:
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=_ys(items, lo),
                mode="lines",
                line={"width": 0},
                showlegend=False,
                hoverinfo="skip",
                name=f"{level}% interval (lower)",
                meta=_meta(f"band{level}_lower", "known", [key], list_name, f"nem:{x_field}", lo),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=_ys(items, hi),
                mode="lines",
                line={"width": 0},
                fill="tonexty",
                fillcolor=colours[level],
                name=f"{level}% interval",
                hovertemplate=f"{level}%: %{{y:,.0f}} MW (upper)<extra></extra>",
                meta=_meta(f"band{level}_upper", "known", [key], list_name, f"nem:{x_field}", hi),
            )
        )


def _actuals(
    fig: go.Figure,
    known: Sequence[Item],
    later: Sequence[Item],
    keys: Sequence[str],
    field: str,
    unit: str,
    palette: Palette,
    hindsight: bool,
) -> None:
    layers = [("known", known, ACTUAL_KNOWN, {"color": palette.ink, "width": 2})]
    if hindsight:
        line = {"color": palette.ink_secondary, "width": 2, "dash": "dash"}
        layers.append(("hindsight", later, ACTUAL_LATER, line))
    for layer, items, name, style in layers:
        fig.add_trace(
            go.Scatter(
                x=_xs(items, "interval_end"),
                y=_ys(items, field),
                mode="lines",
                name=name,
                line=style,
                hovertemplate=f"{name}: %{{y:,.2f}} {unit}<extra></extra>",
                meta=_meta(f"actual_{field}", layer, keys, "intervals", "nem:interval_end", field),
            )
        )


# --------------------------------------------------------------------------- forecast explorer


def demand_figure(
    demand: Mapping[str, Any],
    demand_key: str,
    known: Sequence[Item],
    later: Sequence[Item],
    actual_keys: Sequence[str],
    t: dt.datetime,
    palette: Palette,
    hindsight: bool,
) -> go.Figure:
    """The demand forecast of one issue time with its 50/80/95% bands, and the actuals."""
    leads = demand["leads"]
    fig = go.Figure()
    _bands(fig, leads, "target_end", demand_key, "leads", palette)
    fig.add_trace(
        go.Scatter(
            x=_xs(leads, "target_end"),
            y=_ys(leads, "point_mw"),
            mode="lines",
            name="Forecast (LightGBM C)",
            line={"color": palette.point, "width": 2},
            hovertemplate="Forecast: %{y:,.0f} MW<extra></extra>",
            meta=_meta("point", "known", [demand_key], "leads", "nem:target_end", "point_mw"),
        )
    )
    _actuals(fig, known, later, actual_keys, "demand_mw", "MW", palette, hindsight)
    _mark_t(fig, t, palette)
    split = SPLIT_NAMES[demand["split"]]
    issued = nem_axis(demand["issue_time"])[:16]
    _layout(
        fig, palette, f"Demand forecast issued {issued} NEM · {split} split", "MW", NEM_AXIS_TITLE
    )
    return fig


def price_figure(
    price: Mapping[str, Any],
    price_key: str,
    known: Sequence[Item],
    later: Sequence[Item],
    actual_keys: Sequence[str],
    t: dt.datetime,
    palette: Palette,
    hindsight: bool,
) -> go.Figure:
    """The two M1 price baselines of one issue time (labelled baselines), and actual prices."""
    leads = price["leads"]
    fig = go.Figure()
    for field, name, colour in (
        ("persistence_aud_mwh", "Persistence (baseline)", palette.series1),
        ("median_profile_aud_mwh", "28-day median profile (baseline)", palette.series2),
    ):
        fig.add_trace(
            go.Scatter(
                x=_xs(leads, "target_end"),
                y=_ys(leads, field),
                mode="lines",
                name=name,
                line={"color": colour, "width": 2},
                hovertemplate=f"{name}: $%{{y:,.2f}}/MWh<extra></extra>",
                meta=_meta(field, "known", [price_key], "leads", "nem:target_end", field),
            )
        )
    _actuals(fig, known, later, actual_keys, "price_aud_mwh", "$/MWh", palette, hindsight)
    _mark_t(fig, t, palette)
    split = SPLIT_NAMES[price["split"]]
    issued = nem_axis(price["issue_time"])[:16]
    _layout(
        fig,
        palette,
        f"Price baselines issued {issued} NEM · {split} split",
        "$/MWh",
        NEM_AXIS_TITLE,
    )
    return fig


def demand_table(demand: Mapping[str, Any]) -> Columns:
    leads = demand["leads"]
    cols: Columns = {
        "lead": _ys(leads, "lead"),
        "target (NEM)": _xs(leads, "target_end"),
        "point_mw": _ys(leads, "point_mw"),
    }
    for field in ("lo95_mw", "lo80_mw", "lo50_mw", "hi50_mw", "hi80_mw", "hi95_mw"):
        cols[field] = _ys(leads, field)
    return cols


def price_table(price: Mapping[str, Any]) -> Columns:
    leads = price["leads"]
    return {
        "lead": _ys(leads, "lead"),
        "target (NEM)": _xs(leads, "target_end"),
        "persistence_aud_mwh": _ys(leads, "persistence_aud_mwh"),
        "median_profile_aud_mwh": _ys(leads, "median_profile_aud_mwh"),
    }


def leads_without_forecast(demand: Mapping[str, Any]) -> list[int]:
    return [int(x["lead"]) for x in demand["leads"] if x["point_mw"] is None]


# --------------------------------------------------------------------------- anomaly browser

TIER_SYMBOLS = {"notable": "circle", "severe": "diamond"}


def events_figure(
    shown: Sequence[EventAt],
    event_keys: Sequence[str],
    t: dt.datetime,
    palette: Palette,
    window: str,
) -> go.Figure:
    """The events known at *t* on a timeline by first interval end: closed ones by tier,
    open ones on their own row with nothing but their start."""
    fig = go.Figure()
    for tier, colour in (("notable", palette.notable), ("severe", palette.severe)):
        events = [s.event for s in shown if s.event is not None and s.event["tier"] == tier]
        fig.add_trace(
            go.Scatter(
                x=_xs(events, "first_interval_end"),
                y=_ys(events, "tier"),
                mode="markers",
                name=f"{tier.capitalize()} (closed)",
                marker={
                    "color": colour,
                    "size": 11,
                    "symbol": TIER_SYMBOLS[tier],
                    "line": {"color": palette.surface, "width": 2},
                },
                text=_ys(events, "summary"),
                customdata=_ys(events, "event_id"),
                hovertemplate="Event %{customdata}: %{text}<extra></extra>",
                meta=_meta(
                    f"events_{tier}",
                    "known",
                    event_keys,
                    "events",
                    "nem:first_interval_end",
                    "tier",
                ),
            )
        )
    opened = [s for s in shown if s.state == "open"]
    fig.add_trace(
        go.Scatter(
            x=[nem_point(s.first_interval_end) for s in opened],
            y=["open"] * len(opened),
            mode="markers",
            name="Open alert (details hidden until it closes)",
            marker={
                "color": palette.surface,
                "size": 11,
                "symbol": "circle-open",
                "line": {"color": palette.ink_secondary, "width": 2},
            },
            hovertemplate="Alert open since %{x}<extra></extra>",
            meta=_meta(
                "events_open", "known", event_keys, "events", "nem:first_interval_end", None
            ),
        )
    )
    _mark_t(fig, t, palette)
    _layout(
        fig,
        palette,
        f"Anomaly events (recipe v2) known at t · {window}",
        "",
        "First alerting interval end, " + NEM_AXIS_TITLE,
    )
    fig.update_yaxes(
        categoryorder="array", categoryarray=["open", "notable", "severe"], type="category"
    )
    fig.update_layout(height=300, hovermode="closest")
    return fig


def events_table(shown: Sequence[EventAt]) -> Columns:
    """One row per event known at *t*, latest first; an open event shows only its start."""
    rows = list(reversed(shown))
    cols: Columns = {
        "event": [],
        "state": [],
        "first interval end (NEM)": [],
        "last interval end (NEM)": [],
        "tier": [],
        "detectors": [],
        "categories": [],
    }
    for s in rows:
        ev = s.event
        cols["event"].append(None if ev is None else ev["event_id"])
        cols["state"].append(s.state)
        cols["first interval end (NEM)"].append(nem_point(s.first_interval_end))
        cols["last interval end (NEM)"].append(
            None if ev is None else nem_axis(ev["last_interval_end"])
        )
        cols["tier"].append(None if ev is None else ev["tier"])
        cols["detectors"].append(None if ev is None else ", ".join(ev["detectors"]))
        cols["categories"].append(None if ev is None else ", ".join(ev["categories"]))
    return cols


def evidence_table(items: Mapping[str, Item]) -> Columns:
    """One group's evidence items: the value as the API's JSON (exact), its unit, when it was
    known, its source and note; an unavailable item shows its reason."""
    cols: Columns = {"field": [], "value": [], "unit": [], "known": [], "source": [], "note": []}
    for name, item in items.items():
        cols["field"].append(name)
        if "unavailable" in item and "known" not in item:
            cols["value"].append(None)
            cols["unit"].append(None)
            cols["known"].append("unavailable")
            cols["source"].append(None)
            cols["note"].append(item["unavailable"])
            continue
        cols["value"].append(json.dumps(item.get("value"), ensure_ascii=False))
        cols["unit"].append(item.get("unit"))
        cols["known"].append(item["known"])
        cols["source"].append(item.get("source"))
        extra = {k: v for k, v in item.items() if k not in ("value", "unit", "known", "source")}
        note = extra.pop("note", None)
        if extra:
            more = json.dumps(extra, ensure_ascii=False)
            note = more if note is None else f"{note} {more}"
        cols["note"].append(note)
    return cols


# --------------------------------------------------------------------------- explanation


def peak_lead(explanation: Mapping[str, Any]) -> int | None:
    """The default lead: the shown forecast's highest point forecast, the earlier on ties
    (a choice among served values, not a new number)."""
    best: tuple[float, int] | None = None
    for lead in explanation["leads"]:
        key = (-float(lead["forecast_mw"]), int(lead["lead"]))
        if best is None or key < best:
            best = key
    return None if best is None else best[1]


def explained_lead(explanation: Mapping[str, Any], lead: int) -> Item:
    for item in explanation["leads"]:
        if int(item["lead"]) == lead:
            return item
    raise KeyError(f"lead {lead} is not explained")


def explanation_figure(
    explanation: Mapping[str, Any], key: str, lead: int, palette: Palette
) -> go.Figure:
    """One lead's contributions by feature family, signed: what raised and what lowered the
    forecast relative to the anchor and base value."""
    item = explained_lead(explanation, lead)
    families = item["families"]
    path = f"leads[lead={lead}].families"
    fig = go.Figure()
    for role, name, colour, positive in (
        ("families_raises", "Raises the forecast", palette.raises, True),
        ("families_lowers", "Lowers the forecast", palette.lowers, False),
    ):
        part = [f for f in families if (float(f["contribution_mw"]) >= 0) == positive]
        fig.add_trace(
            go.Bar(
                x=_ys(part, "contribution_mw"),
                y=_ys(part, "title"),
                orientation="h",
                name=name,
                marker={"color": colour},
                width=0.5,
                hovertemplate="%{y}: %{x:+,.1f} MW<extra></extra>",
                meta=_meta(role, "known", [key], path, "contribution_mw", "title"),
            )
        )
    order = _ys(families, "title")
    _layout(fig, palette, f"Contributions by feature family · lead {lead}", "", "Contribution (MW)")
    fig.update_yaxes(
        categoryorder="array", categoryarray=list(reversed(order)), type="category", automargin=True
    )
    fig.update_layout(barmode="relative", barcornerradius=4, hovermode="closest", height=360)
    fig.add_vline(x=0, line={"color": palette.axis, "width": 1})
    return fig


def features_table(item: Item) -> Columns:
    feats = item["features"]
    return {
        "feature": _ys(feats, "name"),
        "family": _ys(feats, "family"),
        "value": _ys(feats, "value"),
        "contribution_mw": _ys(feats, "contribution_mw"),
    }


def decomposition_table(item: Item) -> Columns:
    """The lead's sum as the API serves it: anchor, base value, the stored forecast and M2's
    float64 forecast (the contributions are in the features table)."""
    return {
        "term": ["anchor", "base value", "forecast (stored, float32)", "forecast (float64)"],
        "MW": [
            item["anchor"]["mw"],
            item["base_value_mw"],
            item["forecast_mw"],
            item["forecast_float64_mw"],
        ],
        "note": [
            "terms: " + (", ".join(item["anchor"]["terms"]) or "none"),
            "the booster's expected raw prediction",
            f"target form: {item['target_form']}",
            "anchor + base value + Σ contributions",
        ],
    }


def gate_table(gate: Mapping[str, Any]) -> Columns:
    names = list(gate)
    return {"check": names, "value": [json.dumps(gate[n]) for n in names]}


# --------------------------------------------------------------------------- evolution + scorecard


def evolution_figure(
    evolution: Mapping[str, Any],
    key: str,
    known_items: Sequence[Item],
    actual: Item | None,
    actual_key: str | None,
    actual_known: bool,
    palette: Palette,
    hindsight: bool,
) -> go.Figure:
    """Every forecast of one target issued by *t*, against its issue time, with its bands;
    the actual at the target as one marker (hindsight when the target is after *t*)."""
    fig = go.Figure()
    _bands(fig, known_items, "issue_time", key, "items", palette)
    fig.add_trace(
        go.Scatter(
            x=_xs(known_items, "issue_time"),
            y=_ys(known_items, "point_mw"),
            mode="lines+markers",
            name="Forecast of the target (LightGBM C)",
            line={"color": palette.point, "width": 2},
            marker={"size": 8, "line": {"color": palette.surface, "width": 2}},
            hovertemplate="Issued %{x}: %{y:,.0f} MW<extra></extra>",
            meta=_meta("evolution_point", "known", [key], "items", "nem:issue_time", "point_mw"),
        )
    )
    if actual is not None and actual_key is not None and (actual_known or hindsight):
        layer = "known" if actual_known else "hindsight"
        name = "Actual at the target" + ("" if actual_known else " (after t, hindsight)")
        colour = palette.ink if actual_known else palette.ink_secondary
        fig.add_trace(
            go.Scatter(
                x=[nem_axis(actual["interval_end"])],
                y=[actual["demand_mw"]],
                mode="markers",
                name=name,
                marker={
                    "size": 12,
                    "symbol": "star",
                    "color": colour,
                    "line": {"color": palette.surface, "width": 2},
                },
                hovertemplate=f"{name}: %{{y:,.2f}} MW<extra></extra>",
                meta=_meta(
                    "actual_at_target",
                    layer,
                    [actual_key],
                    "intervals",
                    "nem:interval_end",
                    "demand_mw",
                ),
            )
        )
    target = nem_axis(evolution["target_end"])[:16]
    _layout(
        fig,
        palette,
        f"Forecasts of the 5 minutes to {target} NEM, by issue time",
        "MW",
        "Issue time, " + NEM_AXIS_TITLE,
    )
    fig.update_layout(hovermode="closest")
    return fig


def evolution_table(known_items: Sequence[Item]) -> Columns:
    cols: Columns = {
        "issue time (NEM)": _xs(known_items, "issue_time"),
        "split": _ys(known_items, "split"),
        "lead": _ys(known_items, "lead"),
        "point_mw": _ys(known_items, "point_mw"),
    }
    for field in ("lo95_mw", "lo80_mw", "lo50_mw", "hi50_mw", "hi80_mw", "hi95_mw"):
        cols[field] = _ys(known_items, field)
    return cols


def scorecard_table(meta: Mapping[str, Any]) -> Columns:
    """The pooled metrics ``/v1/meta`` serves, one row per (product, split, metric)."""
    cols: Columns = {
        "product": [],
        "split": [],
        "metric": [],
        "value": [],
        "n": [],
        "source": [],
    }
    for product in meta["products"]:
        for split in product["splits"]:
            metrics = split.get("metrics")
            if not metrics:
                continue
            for name, value in metrics["values"].items():
                cols["product"].append(product["label"])
                cols["split"].append(SPLIT_NAMES.get(split["split"], split["split"]))
                cols["metric"].append(name)
                cols["value"].append(value)
                cols["n"].append(metrics["n"])
                cols["source"].append(metrics["source"])
    return cols


# --------------------------------------------------------------------------- monitoring (M7)

CYCLE_KINDS = (("backfill", "Backfill cycle"), ("live", "Live cycle"))


def cycles_figure(body: Mapping[str, Any], key: str, palette: Palette) -> go.Figure:
    """Each published cycle's wall time by issue time, backfill and live apart; a cycle that
    saved the CQR states takes longer and is marked."""
    cycles = body["cycles"]
    fig = go.Figure()
    for (kind, name), colour in zip(CYCLE_KINDS, (palette.series1, palette.series2), strict=True):
        part = [c for c in cycles if c["kind"] == kind]
        if not part:
            continue
        fig.add_trace(
            go.Scatter(
                x=_xs(part, "issue_time"),
                y=_ys(part, "seconds"),
                mode="markers",
                name=name,
                marker={
                    "color": colour,
                    "size": [9 if c["state_saved"] else 6 for c in part],
                    "symbol": ["diamond" if c["state_saved"] else "circle" for c in part],
                },
                hovertemplate="%{x}: %{y:.2f} s<extra>" + name + "</extra>",
                meta=_meta(f"cycles_{kind}", "known", [key], "cycles", "nem:issue_time", "seconds"),
            )
        )
    _layout(
        fig, palette, "Cycle wall time by issue time (◆ saved the CQR states)", "s", NEM_AXIS_TITLE
    )
    fig.update_layout(height=320, hovermode="closest")
    fig.update_yaxes(rangemode="tozero")
    return fig


def _when(now: dt.datetime, value: str | None) -> tuple[str, str]:
    if value is None:
        return "—", "—"
    t = parse_utc(value)
    return nem_text(t), age_text(now, t)


def feeds_table(status: Mapping[str, Any]) -> Columns:
    now = parse_utc(status["now"])
    feeds = status["feeds"]
    rows = (
        ("Dispatch (market) intervals", "market_last"),
        ("Generation intervals", "generation_last"),
        ("Official market layer", "official_last"),
        ("GFS run (initialised)", "gfs_last_run"),
        ("GFS run usable from", "gfs_available_at"),
        ("ERA5 (every site)", "era5_last"),
    )
    whens = [_when(now, feeds[field]) for _, field in rows]
    return {
        "feed": [label for label, _ in rows],
        "newest (NEM)": [w[0] for w in whens],
        "age": [w[1] for w in whens],
    }


def steps_table(status: Mapping[str, Any]) -> Columns:
    now = parse_utc(status["now"])
    steps = status["worker"]["steps"]
    return {
        "step": _ys(steps, "name"),
        "last run": [_when(now, s["last_at"])[1] for s in steps],
        "last result": ["ok" if s["last_ok"] else "failed" for s in steps],
        "last success": [_when(now, s["last_ok_at"])[1] for s in steps],
        "runs (24 h)": _ys(steps, "runs_24h"),
        "failures (24 h)": _ys(steps, "failures_24h"),
        "last error": [s["last_error"] or "" for s in steps],
    }


def retrains_table(status: Mapping[str, Any]) -> Columns:
    stored = status["retrains"]["stored"]
    serving = status["retrains"]["serving"]
    return {
        "retrain (NEM date)": _ys(stored, "label"),
        "models": [
            ", ".join(f"{x['model_name']} (run {x['run_id']})" for x in r["models"]) for r in stored
        ],
        "status": [", ".join(sorted({x["status"] for x in r["models"]})) for r in stored],
        "serving": ["yes" if r["label"] == serving else "" for r in stored],
    }


def failed_ticks_table(body: Mapping[str, Any]) -> Columns:
    failed = [t for t in body["ticks"] if not t["ok"]]
    return {
        "tick started (NEM)": [nem_text(parse_utc(t["started_at"])) for t in failed],
        "failed steps": [", ".join(s["name"] for s in t["steps"] if not s["ok"]) for t in failed],
        "errors": [" | ".join(s["error"] or "" for s in t["steps"] if not s["ok"]) for t in failed],
    }


def _subject(item: Mapping[str, Any]) -> str:
    return str(item["subject"]).replace("_", " ") or "—"


def _fact(value: Any) -> str:
    return f"{value:.4g}" if isinstance(value, float) else str(value)


def alarms_table(alarms: Sequence[Item], closed: bool) -> Columns:
    """Open or closed alarms, newest first: what each means, what the check found, when it
    opened, and when it closed or whether it was notified."""
    shown = sorted(alarms, key=lambda a: parse_utc(a["opened_at"]), reverse=True)
    out: Columns = {
        "alarm": _ys(shown, "title"),
        "about": [_subject(a) for a in shown],
        "found when it opened": [
            ", ".join(f"{k}: {_fact(v)}" for k, v in a["detail"].items() if v is not None)
            for a in shown
        ],
        "opened (NEM)": [nem_text(parse_utc(a["opened_at"])) for a in shown],
    }
    if closed:
        out["closed (NEM)"] = [nem_text(parse_utc(a["closed_at"])) for a in shown]
    else:
        out["notified"] = [
            "shown only" if not a["notify"] else ("yes" if a["notified_open_at"] else "not yet")
            for a in shown
        ]
    return out


DAILY_NAMES = {
    "accuracy": "LightGBM C error, 7 days (MAE, MW)",
    "coverage": "80% interval coverage, 7 days",
    "alert_rate": "Share of p ≤ 0.01, 28 days",
    "drift": "Input drift, 28 days (PSI)",
}


def days_table(body: Mapping[str, Any]) -> Columns:
    """Each metric's newest day against its limits."""
    newest: dict[tuple[str, str], Item] = {}
    for d in body["days"]:  # served by day, so the last one seen is the newest
        newest[(d["metric"], d["subject"])] = d
    shown = [d for m in DAILY_NAMES for (metric, _), d in sorted(newest.items()) if metric == m]
    return {
        "metric": [DAILY_NAMES[d["metric"]] for d in shown],
        "about": [_subject(d) for d in shown],
        "status": ["outside" if d["breached"] else "ok" for d in shown],
        "value": _ys(shown, "value"),
        "lower limit": _ys(shown, "lower_limit"),
        "upper limit": _ys(shown, "upper_limit"),
        "NEM day": _ys(shown, "day"),
    }


def daily_figure(
    body: Mapping[str, Any], metric: str, key: str, title: str, y_title: str, palette: Palette
) -> go.Figure:
    """One daily metric (without subjects) as a line, its limits dashed and named, and each
    day outside them marked. A day that is not stored leaves a gap in the days, not a zero."""
    days = [d for d in body["days"] if d["metric"] == metric]
    fig = go.Figure()

    def add(items: Sequence[Item], field: str, role: str, name: str, **style: Any) -> None:
        fig.add_trace(
            go.Scatter(
                x=_xs(items, "day_start"),
                y=_ys(items, field),
                name=name,
                hovertemplate="%{y:.4g}",
                meta=_meta(role, "known", [key], "days", "nem:day_start", field),
                **style,
            )
        )

    dashed = {"color": palette.ink_secondary, "width": 1.5, "dash": "6px,4px"}
    for field, name in (("upper_limit", "Upper limit"), ("lower_limit", "Lower limit")):
        having = [d for d in days if d[field] is not None]
        if having:
            label = f"{name} ({_fact(having[-1][field])})"
            add(having, field, f"daily_{metric}_{field}", label, mode="lines", line=dashed)
    line = {"color": palette.series1, "width": 2}
    marker = {"color": palette.series1, "size": 8}
    add(days, "value", f"daily_{metric}", "Value", mode="lines+markers", line=line, marker=marker)
    outside = [d for d in days if d["breached"]]
    if outside:
        ring = {"color": palette.surface, "width": 2}
        cross = {"color": palette.severe, "size": 12, "symbol": "x", "line": ring}
        role, name = f"daily_{metric}_outside", "Outside the limits"
        add(outside, "value", role, name, mode="markers", marker=cross)
    _layout(fig, palette, title, y_title, "NEM day (the window's last)")
    fig.update_layout(height=320)
    return fig
