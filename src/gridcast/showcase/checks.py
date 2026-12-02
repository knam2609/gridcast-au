"""Judging one page run from what Streamlit would send to the browser (m6_plan.md §3).

A :class:`PageRun` holds a page's element messages as ``AppTest`` exposes them (the Plotly
specs, the tables, the texts of the main area and the sidebar, any exception) and the API
bodies the page fetched. Three checks return their problems as text (none: pass):

* :func:`fidelity` (V1): every point of every data trace is a field of a fetched response,
  exactly (float equality on the parsed JSON; times after the UTC → NEM conversion), and
  every data trace says where its values come from; every table equals its independent
  rebuild from the bodies, cell by cell (:mod:`gridcast.showcase.tables`);
* :func:`no_hindsight` (V3): the §2.1 rules hold for what is drawn and listed;
* :func:`disclosures` (V4): the view's disclosure texts (exact), the split label wherever a
  forecast is drawn, the licences, and in the public snapshot its own note.

Pixels are not judged (§3.2). The checks share the dashboard's own rules only where the rule
is the definition (the latest issue time at or before *t*, an event's state); the values
they compare against come from the bodies, not from the dashboard's figure code.
"""

from __future__ import annotations

import datetime as dt
import json
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from gridcast.dashboard import text
from gridcast.dashboard.asof import Grid, event_state, issue_time_at
from gridcast.dashboard.pages.common import TABLE_PREFIX
from gridcast.dashboard.settings import MERGE_GAP
from gridcast.dashboard.source import Reply, meta_request
from gridcast.dashboard.times import NEM, UTC, parse_utc
from gridcast.showcase import tables as table_oracle

ITEMS = re.compile(r"(\w+)(?:\[(\w+)=(-?\d+)\]\.(\w+))?")
EVENT_DETAIL = re.compile(r"/v1/anomalies/(\d+)")
NEM_FORMAT = "%Y-%m-%d %H:%M:%S"
FORECAST_PATHS = {
    text.FORECAST: ("/v1/forecasts/demand", "/v1/forecasts/price"),
    text.EXPLAIN: ("/v1/forecasts/demand/explain",),
}


@dataclass
class PageRun:
    view: str
    t: dt.datetime
    hindsight: bool
    charts: list[dict[str, Any]] = field(default_factory=list)
    tables: dict[str, Any] = field(default_factory=dict)  # key → AppTest's DataFrame
    texts: list[str] = field(default_factory=list)  # main area
    sidebar: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    exceptions: list[str] = field(default_factory=list)
    bodies: dict[str, Any] = field(default_factory=dict)  # request key → parsed 200 body
    snapshot: Mapping[str, Any] | None = None  # the info of a windowed snapshot read from
    choices: dict[str, Any] = field(default_factory=dict)  # the page's widget values (CHOICES)

    @property
    def meta(self) -> Mapping[str, Any]:
        return self.bodies[meta_request().key]


def _bodies(replies: Mapping[str, Reply]) -> dict[str, Any]:
    return {k: r.body for k, r in replies.items() if r.status == 200}


# The page widgets whose values decide what a table holds: choice → (kind, key or prefix).
CHOICES = {
    "explain_lead": ("selectbox", "explain_lead-"),
    "evolution_target": ("selectbox", "evolution_target-"),
    "anomaly_window": ("selectbox", "anomaly_window"),
    "anomaly_event": ("selectbox", "anomaly_event-"),
    "anomaly_tiers": ("multiselect", "anomaly_tiers"),
    "anomaly_categories": ("multiselect", "anomaly_categories"),
    "anomaly_detectors": ("multiselect", "anomaly_detectors"),
}


def choices(at: Any) -> dict[str, Any]:
    """The values of the page's choice widgets (:data:`CHOICES`), by choice; a prefix
    matches one widget per page (its key carries the issue time or *t*)."""
    out: dict[str, Any] = {}
    for name, (kind, key) in CHOICES.items():
        found = [
            w
            for w in getattr(at, kind)
            if w.key == key or (key.endswith("-") and str(w.key).startswith(key))
        ]
        if len(found) > 1:
            raise ValueError(f"{len(found)} widgets match {key!r}")
        if found:
            out[name] = found[0].value
    return out


def collect(
    at: Any,
    view: str,
    t: dt.datetime,
    hindsight: bool,
    replies: Mapping[str, Reply],
    snapshot: Mapping[str, Any] | None = None,
) -> PageRun:
    """The run of ``at`` (an ``AppTest`` after ``run()``) with the replies its source gave;
    ``snapshot`` is the info of the windowed snapshot it read from, if any."""

    def texts(block: Any) -> list[str]:
        out: list[str] = []
        for kind in ("markdown", "caption", "info", "warning", "error"):
            out.extend(str(e.value) for e in getattr(block, kind))
        return out

    run = PageRun(view=view, t=t, hindsight=hindsight, bodies=_bodies(replies), snapshot=snapshot)
    run.charts = [json.loads(c.proto.spec) for c in at.get("plotly_chart")]
    run.tables = _tables(at.main)
    run.texts = texts(at.main)
    run.sidebar = texts(at.sidebar)
    run.errors = [str(e.value) for e in at.error]
    run.exceptions = [str(e.value) for e in at.exception]
    run.choices = choices(at)
    return run


def _tables(block: Any) -> dict[str, Any]:
    """Each table by the key of its ``table-<key>`` container (see ``pages.common.table``)."""
    out: dict[str, Any] = {}

    def walk(node: Any) -> None:
        children = getattr(node, "children", {})
        for child in children.values() if isinstance(children, dict) else children:
            key = getattr(child, "key", None)
            if type(child).__name__ == "Block" and key and key.startswith(TABLE_PREFIX):
                frames = child.dataframe
                if len(frames) != 1:
                    raise ValueError(f"container {key} holds {len(frames)} tables")
                name = key[len(TABLE_PREFIX) :]
                if name in out:
                    raise ValueError(f"two tables keyed {name}")
                out[name] = frames[0].value
            walk(child)

    walk(block)
    return out


def unescape(value: str) -> str:
    return value.replace(r"\$", "$")


def nem_to_utc(value: str) -> dt.datetime:
    return dt.datetime.strptime(value, NEM_FORMAT).replace(tzinfo=NEM).astimezone(UTC)


def _nem(value: str) -> str:
    return parse_utc(value).astimezone(NEM).strftime(NEM_FORMAT)


def _items(body: Any, path: str) -> list[Any]:
    m = ITEMS.fullmatch(path)
    if m is None:
        raise ValueError(f"bad items path {path!r}")
    items = body[m[1]]
    if m[2]:
        chosen = [x for x in items if str(x[m[2]]) == m[3]]
        if len(chosen) != 1:
            raise ValueError(f"{path!r} selects {len(chosen)} items")
        items = chosen[0][m[4]]
    return list(items)


def _value(item: Mapping[str, Any], spec: str) -> Any:
    if spec.startswith("nem:"):
        return _nem(item[spec[4:]])
    return item[spec]


def _same(drawn: Any, source: Any) -> bool:
    if drawn is None or source is None:
        return drawn is None and source is None
    if isinstance(drawn, bool) or isinstance(source, bool):
        return drawn is source
    if isinstance(drawn, (int, float)) and isinstance(source, (int, float)):
        return float(drawn) == float(source)
    return bool(drawn == source)


def _traces(run: PageRun) -> Iterable[tuple[int, dict[str, Any]]]:
    for i, spec in enumerate(run.charts):
        for trace in spec.get("data", []):
            yield i, trace


# --------------------------------------------------------------------------- V1


def fidelity(run: PageRun, merge_gap: dt.timedelta = MERGE_GAP) -> list[str]:
    """V1 for the charts (each trace against the source its ``meta`` names) and the tables
    (against :func:`gridcast.showcase.tables.table_problems`)."""
    return chart_fidelity(run) + table_oracle.table_problems(run, merge_gap)


def chart_fidelity(run: PageRun) -> list[str]:
    problems: list[str] = []
    for c, trace in _traces(run):
        name = f"chart {c} trace {trace.get('name')!r}"
        meta = trace.get("meta")
        if not isinstance(meta, dict) or "role" not in meta:
            problems.append(f"{name}: no source (meta)")
            continue
        xs, ys = trace.get("x", []), trace.get("y", [])
        if not isinstance(xs, list) or not isinstance(ys, list):
            problems.append(f"{name}: x or y is not a plain list")
            continue
        if len(xs) != len(ys):
            problems.append(f"{name}: {len(xs)} x values but {len(ys)} y values")
            continue
        missing = [k for k in meta["requests"] if k not in run.bodies]
        if missing:
            problems.append(f"{name}: cites requests the page did not get: {missing}")
            continue
        pairs: dict[Any, list[Any]] = defaultdict(list)
        try:
            for key in meta["requests"]:
                for item in _items(run.bodies[key], meta["items"]):
                    x = _value(item, meta["x"])
                    pairs[x].append(None if meta["y"] is None else _value(item, meta["y"]))
        except (KeyError, ValueError, TypeError) as exc:
            problems.append(f"{name}: its source does not resolve ({exc})")
            continue
        for x, y in zip(xs, ys, strict=True):
            if x not in pairs:
                problems.append(f"{name}: x={x!r} is not a source value")
            elif meta["y"] is not None and not any(_same(y, v) for v in pairs[x]):
                problems.append(f"{name}: at x={x!r}, y={y!r} is not the source's {pairs[x]}")
    return problems


# --------------------------------------------------------------------------- V3


def _event_by_first(run: PageRun) -> dict[str, list[Mapping[str, Any]]]:
    out: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for key, body in run.bodies.items():
        if key.startswith("/v1/anomalies?"):
            for ev in body["events"]:
                out[_nem(ev["first_interval_end"])].append(ev)
    return out


def no_hindsight(run: PageRun, grid: Grid, merge_gap: dt.timedelta) -> list[str]:
    problems: list[str] = []
    t = run.t
    issue = issue_time_at(t, grid)
    events = _event_by_first(run)
    for c, trace in _traces(run):
        meta = trace.get("meta") or {}
        name = f"chart {c} trace {trace.get('name')!r}"
        role, layer = meta.get("role", ""), meta.get("layer")
        xs = trace.get("x", []) or []
        if layer == "hindsight":
            if not run.hindsight:
                problems.append(f"{name}: hindsight drawn with the layer off")
            if "hindsight" not in str(trace.get("name", "")).lower():
                problems.append(f"{name}: a hindsight trace not named as such")
        elif layer != "known":
            problems.append(f"{name}: no layer")
        if meta.get("items") in ("leads",) or role.startswith("families"):
            for key in meta.get("requests", []):
                body = run.bodies.get(key)
                if body is not None and parse_utc(body["issue_time"]) != issue:
                    problems.append(f"{name}: issued {body['issue_time']}, not the latest ≤ t")
        if role.startswith("actual_") or role == "actual_at_target":
            for x in xs:
                after = nem_to_utc(x) > t
                if after != (layer == "hindsight"):
                    problems.append(f"{name}: x={x} is {'after' if after else 'at or before'} t")
        if meta.get("items") == "items":  # evolution: issue times
            for x in xs:
                if nem_to_utc(x) > t:
                    problems.append(f"{name}: a forecast issued at {x}, after t")
        if role.startswith("events_"):
            want = "open" if role == "events_open" else "closed"
            for x in xs:
                states = {event_state(ev, t, merge_gap) for ev in events.get(x, [])}
                if states != {want}:
                    problems.append(f"{name}: the event at {x} is {sorted(states)} at t")
    problems.extend(_listed_events(run, merge_gap))
    problems.extend(_evidence(run, merge_gap))
    if run.view == text.EVOLUTION and text.NOTE_SCORECARD not in run.texts:
        problems.append("the scorecard's hindsight label is missing")
    return problems


def _listed_events(run: PageRun, merge_gap: dt.timedelta) -> list[str]:
    df = run.tables.get("events_table")
    if df is None:
        return []
    problems = []
    events = _event_by_first(run)
    hidden = ("event", "last interval end (NEM)", "tier", "detectors", "categories")
    for row in df.to_dict("records"):
        first = row["first interval end (NEM)"]
        states = {event_state(ev, run.t, merge_gap) for ev in events.get(first, [])}
        if states != {row["state"]}:
            problems.append(f"events table: the event at {first} is {sorted(states)} at t")
        if row["state"] == "open":
            shown = [c for c in hidden if row[c] is not None and row[c] == row[c]]  # not NaN
            if shown:
                problems.append(f"events table: an open event at {first} shows {shown}")
    return problems


def _evidence(run: PageRun, merge_gap: dt.timedelta) -> list[str]:
    problems = []
    for key, body in run.bodies.items():
        if EVENT_DETAIL.fullmatch(key) and event_state(body, run.t, merge_gap) != "closed":
            problems.append(f"{key}: the detail of an event not closed at t was fetched")
    for key, df in run.tables.items():
        if not key or not key.startswith("evidence_"):
            continue
        labels = set(df["known"])
        if key.startswith("evidence_known_") and labels - {"known at the time", "unavailable"}:
            problems.append(f"{key}: holds {sorted(labels)}")
        if key.startswith("evidence_hindsight_"):
            if not run.hindsight:
                problems.append(f"{key}: retrospective evidence with the layer off")
            if labels != {"retrospective"}:
                problems.append(f"{key}: holds {sorted(labels)}")
    return problems


# --------------------------------------------------------------------------- V4


def _drawn_splits(run: PageRun, grid: Grid) -> list[list[str]]:
    """The splits of each forecast drawn, from the bodies: one list per labelled forecast."""
    issue = issue_time_at(run.t, grid)
    out = []
    if run.view in FORECAST_PATHS:
        for key, body in run.bodies.items():
            path = key.partition("?")[0]
            if path in FORECAST_PATHS[run.view] and parse_utc(body["issue_time"]) == issue:
                out.append([body["split"]])
    if run.view == text.EVOLUTION:
        for key, body in run.bodies.items():
            if key.startswith("/v1/forecasts/demand/evolution?"):
                known = [i for i in body["items"] if parse_utc(i["issue_time"]) <= run.t]
                out.append([i["split"] for i in known])
    return out


def disclosures(run: PageRun, grid: Grid) -> list[str]:
    problems = []
    splits = _drawn_splits(run, grid)
    dev_shown = any("dev" in s for s in splits)
    texts = {unescape(x) for x in run.texts}
    for want in text.disclosures(run.meta, run.view, dev_shown) + list(text.NOTES[run.view]):
        if want not in texts:
            problems.append(f"missing disclosure: {want[:60]}…")
    for s in splits:
        label = text.split_label(s)
        if label and not any(label in x for x in run.texts):
            problems.append(f"missing split label {label!r}")
    side = set(run.sidebar)
    for line in text.licences(run.meta):
        if line not in side:
            problems.append(f"missing licence: {line[:60]}…")
    if run.snapshot is not None and text.snapshot_note(run.snapshot) not in side:
        problems.append("missing the public snapshot's note")
    return problems


def judge(run: PageRun, grid: Grid, merge_gap: dt.timedelta) -> dict[str, list[str]]:
    """Every check's problems, by criterion; the run must also have raised nothing and shown
    no error (a page that stopped on one was not judged)."""
    return {
        "V1": fidelity(run, merge_gap),
        "V3": no_hindsight(run, grid, merge_gap),
        "V4": disclosures(run, grid),
        "exceptions": list(run.exceptions),
        "errors": list(run.errors),
    }


def failures(results: Mapping[str, Sequence[str]]) -> list[str]:
    return [f"{k}: {p}" for k, ps in results.items() for p in ps]
