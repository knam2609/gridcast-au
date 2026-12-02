"""V1 for tables (m6_plan.md §3; step 5's question round): an independent oracle.

For a page run, :func:`expected_tables` rebuilds every table the page should show from the
API response bodies it fetched, with its own code (never the dashboard's ``figures``), and
:func:`table_problems` compares the tables Streamlit would send (``AppTest``'s frames) with
them: the same tables, the same columns in order, the same number of rows, and every cell
exactly equal:

* numbers by float equality on the parsed JSON (a missing value is ``None``/NaN on both
  sides; a bool is never a number);
* times after the stated UTC → NEM conversion, as text;
* values shown as JSON (an evidence item's value, the E1 gate) parsed back and compared
  with the source by :func:`same_json` (types kept: ``1`` is not ``1.0``, ``True`` is not
  ``1``);
* lists shown joined (an event's detectors and categories) against the joined list;
* labels the dashboard writes itself (an event's state, ``unavailable``, the decomposition's
  term names and notes, split names) as stated here.

Which rows a table holds follows the §2.1 rules: the forecast issued at the latest issue
time ≤ *t*, the evolution's forecasts issued ≤ *t*, the events known at *t* in the chosen
anomaly window (the event state rule is the definition, shared with V3), a closed event's
evidence by its ``known`` label. The page's choices (lead, target, window, filters, event)
are read from its widgets (:attr:`~gridcast.showcase.checks.PageRun.choices`).
"""

from __future__ import annotations

import datetime as dt
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from gridcast.dashboard import text
from gridcast.dashboard.asof import Grid, event_state, issue_time_at
from gridcast.dashboard.pages.anomalies import WINDOWS
from gridcast.dashboard.source import (
    demand_request,
    event_request,
    evolution_request,
    explain_request,
    price_request,
)
from gridcast.dashboard.times import NEM, parse_utc

if TYPE_CHECKING:
    from gridcast.showcase.checks import PageRun

NEM_FORMAT = "%Y-%m-%d %H:%M:%S"
BAND_FIELDS = ("lo95_mw", "lo80_mw", "lo50_mw", "hi50_mw", "hi80_mw", "hi95_mw")


# --------------------------------------------------------------------------- exact equality


def same_json(a: Any, b: Any) -> bool:
    """Parsed JSON values equal exactly: the same types (bool, int, float, str, None, list,
    object), floats by ``==``, lists in order, objects with the same keys."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same_json(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(same_json(x, y) for x, y in zip(a, b, strict=True))
    return bool(a == b)


def first_difference(a: Any, b: Any, path: str = "$") -> str | None:
    """Where two parsed JSON values first differ (``None``: they are equal)."""
    if same_json(a, b):
        return None
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            return f"{path}: keys {sorted(set(a) ^ set(b))} differ"
        for k in a:
            d = first_difference(a[k], b[k], f"{path}.{k}")
            if d:
                return d
    if isinstance(a, list) and isinstance(b, list) and not isinstance(a, bool):
        if len(a) != len(b):
            return f"{path}: {len(a)} items vs {len(b)}"
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            d = first_difference(x, y, f"{path}[{i}]")
            if d:
                return d
    return f"{path}: {a!r} vs {b!r}"


# --------------------------------------------------------------------------- cells


@dataclass(frozen=True)
class Cell:
    """What one cell must hold: ``value`` as is (``kind='value'``) or as JSON text
    (``kind='json'``)."""

    value: Any
    kind: str = "value"


Table = dict[str, list[Cell]]


def _missing(x: Any) -> bool:
    if x is None:
        return True
    try:
        return bool(x != x)  # NaN, pd.NA raises
    except TypeError:
        return True


def _cell_ok(drawn: Any, want: Cell) -> bool:
    if want.kind == "json":
        if not isinstance(drawn, str):
            return False
        try:
            return same_json(json.loads(drawn), want.value)
        except ValueError:
            return False
    v = want.value
    if v is None:
        return _missing(drawn)
    if _missing(drawn):
        return False
    drawn = drawn.item() if hasattr(drawn, "item") else drawn  # numpy scalars
    if isinstance(v, bool) or isinstance(drawn, bool):
        return type(v) is type(drawn) and v == drawn
    if isinstance(v, (int, float)):
        return (
            isinstance(drawn, (int, float))
            and math.isfinite(float(drawn))
            and (float(drawn) == float(v))
        )
    return type(drawn) is type(v) and bool(drawn == v)


def _nem(value: str) -> str:
    return parse_utc(value).astimezone(NEM).strftime(NEM_FORMAT)


def _col(items: Sequence[Mapping[str, Any]], field: str) -> list[Cell]:
    return [Cell(i[field]) for i in items]


def _times(items: Sequence[Mapping[str, Any]], field: str) -> list[Cell]:
    return [Cell(_nem(i[field])) for i in items]


# --------------------------------------------------------------------------- the oracle


def _forecast(run: PageRun, issue: dt.datetime) -> dict[str, Table]:
    out: dict[str, Table] = {}
    demand = run.bodies.get(demand_request(issue).key)
    if demand is not None:
        leads = demand["leads"]
        table: Table = {
            "lead": _col(leads, "lead"),
            "target (NEM)": _times(leads, "target_end"),
            "point_mw": _col(leads, "point_mw"),
        }
        for f in BAND_FIELDS:
            table[f] = _col(leads, f)
        out["demand_table"] = table
    price = run.bodies.get(price_request(issue).key)
    if price is not None:
        leads = price["leads"]
        out["price_table"] = {
            "lead": _col(leads, "lead"),
            "target (NEM)": _times(leads, "target_end"),
            "persistence_aud_mwh": _col(leads, "persistence_aud_mwh"),
            "median_profile_aud_mwh": _col(leads, "median_profile_aud_mwh"),
        }
    return out


def _explain(run: PageRun, issue: dt.datetime) -> dict[str, Table]:
    body = run.bodies.get(explain_request(issue).key)
    if body is None or not body["leads"]:
        return {}
    lead = run.choices.get("explain_lead")
    chosen = [x for x in body["leads"] if x["lead"] == lead]
    if len(chosen) != 1:
        raise ValueError(f"the page's lead {lead!r} is not one lead of the explanation")
    item = chosen[0]
    feats = item["features"]
    gate = body["gate"]
    return {
        "explain_sum": {
            "term": [
                Cell("anchor"),
                Cell("base value"),
                Cell("forecast (stored, float32)"),
                Cell("forecast (float64)"),
            ],
            "MW": [
                Cell(item["anchor"]["mw"]),
                Cell(item["base_value_mw"]),
                Cell(item["forecast_mw"]),
                Cell(item["forecast_float64_mw"]),
            ],
            "note": [
                Cell("terms: " + (", ".join(item["anchor"]["terms"]) or "none")),
                Cell("the booster's expected raw prediction"),
                Cell(f"target form: {item['target_form']}"),
                Cell("anchor + base value + Σ contributions"),
            ],
        },
        "explain_features": {
            "feature": _col(feats, "name"),
            "family": _col(feats, "family"),
            "value": _col(feats, "value"),
            "contribution_mw": _col(feats, "contribution_mw"),
        },
        "explain_gate": {
            "check": [Cell(k) for k in gate],
            "value": [Cell(gate[k], "json") for k in gate],
        },
    }


def _evolution(run: PageRun) -> dict[str, Table]:
    meta = run.meta
    out: dict[str, Table] = {}
    target = run.choices.get("evolution_target")
    if target is not None:
        body = run.bodies.get(evolution_request(target).key)
        if body is not None:
            known = [i for i in body["items"] if parse_utc(i["issue_time"]) <= run.t]
            table: Table = {
                "issue time (NEM)": _times(known, "issue_time"),
                "split": _col(known, "split"),
                "lead": _col(known, "lead"),
                "point_mw": _col(known, "point_mw"),
            }
            for f in BAND_FIELDS:
                table[f] = _col(known, f)
            out["evolution_table"] = table
    score: Table = {k: [] for k in ("product", "split", "metric", "value", "n", "source")}
    for product in meta["products"]:
        for split in product["splits"]:
            metrics = split.get("metrics")
            if not metrics:
                continue
            for name, value in metrics["values"].items():
                score["product"].append(Cell(product["label"]))
                score["split"].append(Cell(text.SPLIT_NAMES.get(split["split"], split["split"])))
                score["metric"].append(Cell(name))
                score["value"].append(Cell(value))
                score["n"].append(Cell(metrics["n"]))
                score["source"].append(Cell(metrics["source"]))
    out["scorecard"] = score
    return out


def _listed(run: PageRun) -> list[Mapping[str, Any]]:
    events: list[Mapping[str, Any]] = []
    for key, body in run.bodies.items():
        if key.startswith("/v1/anomalies?"):
            events.extend(body["events"])
    return events


def _evidence_rows(items: Mapping[str, Mapping[str, Any]]) -> Table:
    table: Table = {k: [] for k in ("field", "value", "unit", "known", "source", "note")}
    for name, item in items.items():
        table["field"].append(Cell(name))
        if "unavailable" in item and "known" not in item:
            for col in ("value", "unit", "source"):
                table[col].append(Cell(None))
            table["known"].append(Cell("unavailable"))
            table["note"].append(Cell(item["unavailable"]))
            continue
        table["value"].append(Cell(item.get("value"), "json"))
        table["unit"].append(Cell(item.get("unit")))
        table["known"].append(Cell(item["known"]))
        table["source"].append(Cell(item.get("source")))
        extra = {k: v for k, v in item.items() if k not in ("value", "unit", "known", "source")}
        note = extra.pop("note", None)
        if extra:
            more = json.dumps(extra, ensure_ascii=False)
            note = more if note is None else f"{note} {more}"
        table["note"].append(Cell(note))
    return table


def _anomalies(run: PageRun, merge_gap: dt.timedelta) -> dict[str, Table]:
    window = run.choices.get("anomaly_window")
    if window not in WINDOWS:
        raise ValueError(f"the anomaly window {window!r} is not one the page offers")
    since = run.t - dt.timedelta(days=WINDOWS[window])
    tiers = set(run.choices.get("anomaly_tiers") or [])
    cats = set(run.choices.get("anomaly_categories") or [])
    dets = set(run.choices.get("anomaly_detectors") or [])
    rows: list[tuple[str, Mapping[str, Any]]] = []
    for ev in _listed(run):
        if not parse_utc(ev["first_interval_end"]) > since:
            continue
        state = event_state(ev, run.t, merge_gap)
        if state == "absent":
            continue
        if state == "closed" and (
            (tiers and ev["tier"] not in tiers)
            or (cats and not cats & set(ev["categories"]))
            or (dets and not dets & set(ev["detectors"]))
        ):
            continue
        rows.append((state, ev))
    rows.reverse()  # latest first
    events: Table = {
        k: []
        for k in (
            "event",
            "state",
            "first interval end (NEM)",
            "last interval end (NEM)",
            "tier",
            "detectors",
            "categories",
        )
    }
    for shown, ev in rows:
        closed = shown == "closed"
        events["event"].append(Cell(ev["event_id"] if closed else None))
        events["state"].append(Cell(shown))
        events["first interval end (NEM)"].append(Cell(_nem(ev["first_interval_end"])))
        events["last interval end (NEM)"].append(
            Cell(_nem(ev["last_interval_end"]) if closed else None)
        )
        events["tier"].append(Cell(ev["tier"] if closed else None))
        events["detectors"].append(Cell(", ".join(ev["detectors"]) if closed else None))
        events["categories"].append(Cell(", ".join(ev["categories"]) if closed else None))
    out: dict[str, Table] = {"events_table": events}
    picked = run.choices.get("anomaly_event")
    if picked is None:
        if any(shown == "closed" for shown, _ in rows):
            raise ValueError("closed events are listed but no event is picked")
        return out
    detail = run.bodies.get(event_request(int(picked)).key)
    if detail is None:
        return out
    for group, items in detail["evidence"].items():
        if not isinstance(items, Mapping):
            continue
        known = {
            n: i
            for n, i in items.items()
            if i.get("known") == "known at the time" or ("unavailable" in i and "known" not in i)
        }
        later = {n: i for n, i in items.items() if i.get("known") == "retrospective"}
        if known:
            out[f"evidence_known_{group}"] = _evidence_rows(known)
        if later and run.hindsight:
            out[f"evidence_hindsight_{group}"] = _evidence_rows(later)
    return out


def expected_tables(run: PageRun, merge_gap: dt.timedelta) -> dict[str, Table]:
    """Every table the page should show, rebuilt from the bodies it fetched."""
    grid = Grid.from_meta(run.meta)
    if run.view == text.FORECAST:
        return _forecast(run, issue_time_at(run.t, grid))
    if run.view == text.EXPLAIN:
        return _explain(run, issue_time_at(run.t, grid))
    if run.view == text.EVOLUTION:
        return _evolution(run)
    if run.view == text.ANOMALIES:
        return _anomalies(run, merge_gap)
    raise ValueError(f"unknown view {run.view!r}")


def table_problems(run: PageRun, merge_gap: dt.timedelta) -> list[str]:
    """V1 for the run's tables: missing or extra tables, columns, rows and every cell."""
    try:
        want = expected_tables(run, merge_gap)
    except (KeyError, ValueError, TypeError) as exc:
        return [f"tables: the oracle could not rebuild them ({exc})"]
    problems = []
    for name in sorted(set(run.tables) - set(want)):
        problems.append(f"table {name!r}: drawn, but no source rebuilds it")
    for name in sorted(set(want) - set(run.tables)):
        problems.append(f"table {name!r}: its sources were fetched, but it is not drawn")
    for name in sorted(set(want) & set(run.tables)):
        problems.extend(_compare(name, run.tables[name], want[name]))
    return problems


def _compare(name: str, frame: Any, want: Table) -> list[str]:
    cols = [str(c) for c in frame.columns]
    if cols != list(want):
        return [f"table {name!r}: columns {cols} are not {list(want)}"]
    n = len(next(iter(want.values()))) if want else 0
    if len(frame) != n:
        return [f"table {name!r}: {len(frame)} rows, its source has {n}"]
    problems = []
    for col, cells in want.items():
        values = frame[col].tolist()
        for i, (drawn, cell) in enumerate(zip(values, cells, strict=True)):
            if not _cell_ok(drawn, cell):
                problems.append(f"table {name!r} row {i} {col!r}: {drawn!r} is not {cell.value!r}")
    return problems


def cells(run: PageRun) -> int:
    """How many cells the run's tables hold (what V1 compared)."""
    return sum(len(f) * len(f.columns) for f in run.tables.values())
