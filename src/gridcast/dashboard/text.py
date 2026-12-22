"""The dashboard's words: which ``/v1/meta`` disclosures each view shows (m6_plan.md §2.3),
the dashboard's own notes, and how times and labels are written.

Disclosure texts are never written here: they are looked up by key in ``/v1/meta`` and shown
verbatim (V4). Only the dashboard's own notes are fixed below.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping, Sequence
from typing import Any

from gridcast.dashboard.times import parse_utc, to_local, to_nem

FORECAST = "forecast"
ANOMALIES = "anomalies"
EXPLAIN = "explain"
EVOLUTION = "evolution"
VIEWS = (FORECAST, ANOMALIES, EXPLAIN, EVOLUTION)
MONITORING = "monitoring"  # live only (M7): not a replay view, never in a snapshot

DEV_TWICE = "dev_forecasts_looked_at_twice"

# Per view: (disclosure key, shown only when a development forecast is drawn).
VIEW_DISCLOSURES: dict[str, tuple[tuple[str, bool], ...]] = {
    FORECAST: (
        ("intervals_rearranged", False),
        (DEV_TWICE, True),
        ("price_baselines", False),
        ("archive_not_live", False),
    ),
    ANOMALIES: (("anomaly_v2_post_hoc", False), ("archive_not_live", False)),
    EXPLAIN: ((DEV_TWICE, True),),
    EVOLUTION: (
        (DEV_TWICE, False),
        ("intervals_rearranged", False),
        ("price_baselines", False),
    ),
}

NOTE_POINT_OUTSIDE = (
    "The point forecast can lie outside its own 50% interval: the intervals (CQR) are not "
    "centred on the point."
)
NOTE_OPEN_ALERT = (
    "An alert still open at t shows only when it opened. Its tier, peak, detectors, evidence "
    "and summary stay hidden until it has closed, 30 quiet minutes after its last alert "
    "(another alert within them would join the event)."
)
NOTE_NOT_CAUSES = "Contributions describe the model's arithmetic, not causes."
NOTE_SCORECARD = (
    "Whole-period hindsight: these metrics score every forecast of each split, including "
    "those issued after t."
)
NOTE_HINDSIGHT = (
    "Hindsight layer: what happened after t (grey, dashed, labelled 'hindsight'), and "
    "evidence published later ('retrospective'). Switch it off to see only what was known "
    "at t."
)
NOTE_EXPLAIN_POST = (
    "Explanations are served for development and holdout forecasts only. Live (post-holdout) "
    "forecasts are made by the live retrains, which the API does not load; their events get "
    "M4's evidence at the judgment."
)
NOTE_MONITOR_NOW = (
    "The live worker now, read from the API on every run; the moment t in the sidebar does "
    "not apply here."
)
NOTE_MONITOR_DAILY = (
    "Operational monitoring, one value per complete NEM day. The limits come from the "
    "development and holdout periods and were fixed before go-live. These numbers do not "
    "judge the forecasts: the post-holdout criteria are evaluated once, at the end of the "
    "period."
)
NOTE_MONITOR_SNAPSHOT = (
    "Monitoring needs the live API: the public snapshot is a fixed archive and records no "
    "worker activity."
)
UNEXPECTED = "This view could not be drawn because of an unexpected error. It has been logged."

NOTES: dict[str, tuple[str, ...]] = {
    FORECAST: (NOTE_POINT_OUTSIDE,),
    ANOMALIES: (NOTE_OPEN_ALERT,),
    EXPLAIN: (NOTE_NOT_CAUSES,),
    EVOLUTION: (NOTE_SCORECARD,),
}

SPLIT_NAMES = {"dev": "development", "holdout": "holdout", "post": "live (post-holdout)"}

ACTUAL_KNOWN = "Actual (to t)"
ACTUAL_LATER = "Actual (after t, hindsight)"


def disclosures(meta: Mapping[str, Any], view: str, dev_shown: bool) -> list[str]:
    """The texts of ``view``'s disclosures, verbatim from ``meta``; a key missing from the
    API's list raises (the view must not silently drop one)."""
    texts = {d["key"]: d["text"] for d in meta["disclosures"]}
    out = []
    for key, dev_only in VIEW_DISCLOSURES[view]:
        if dev_only and not dev_shown:
            continue
        if key not in texts:
            raise KeyError(f"the API serves no disclosure {key!r}")
        out.append(texts[key])
    return out


def licences(meta: Mapping[str, Any]) -> list[str]:
    return [f"{x['data']}: {x['licence']}. {x['attribution']}." for x in meta["licences"]]


def split_label(splits: Sequence[str]) -> str:
    """'Development split', 'Holdout split' or both, from the responses' ``split`` fields."""
    names = [SPLIT_NAMES[s] for s in dict.fromkeys(sorted(splits))]
    if not names:
        return ""
    return " and ".join(names).capitalize() + (" splits" if len(names) > 1 else " split")


def nem_axis(text: str) -> str:
    """An API time (UTC) as the NEM wall-clock string the charts plot: the stated UTC → NEM
    (UTC+10) conversion, nothing else."""
    return to_nem(parse_utc(text)).strftime("%Y-%m-%d %H:%M:%S")


def nem_point(t: dt.datetime) -> str:
    return to_nem(t).strftime("%Y-%m-%d %H:%M:%S")


def nem_text(t: dt.datetime) -> str:
    """e.g. '13:47 Tue 13 Feb 2024 NEM'."""
    return to_nem(t).strftime("%H:%M %a %-d %b %Y NEM")


def local_text(t: dt.datetime) -> str:
    return to_local(t).strftime("%H:%M %a %-d %b %Y (Melbourne time)")


def lead_label(lead: Mapping[str, Any]) -> str:
    """'lead 6 · 30 min ahead · target 14:00 Tue 13 Feb 2024 NEM'."""
    hours, minutes = divmod(int(lead["lead_minutes"]), 60)
    ahead = " ".join(
        p for p in (f"{hours} h" if hours else "", f"{minutes} min" if minutes else "") if p
    )
    return f"lead {lead['lead']} · {ahead} ahead · target {nem_text(parse_utc(lead['target_end']))}"


WINDOWS_DOC = "docs/m6_snapshot_windows.md"


def snapshot_note(info: Mapping[str, Any]) -> str:
    """What the public snapshot holds, the rule of its windows, when and from which API
    build it was recorded (m6_plan.md §2.3, every page), from the snapshot's ``info``."""
    build = info["api"]["build"]
    exported = parse_utc(str(info["exported_at"])).strftime("%-d %b %Y %H:%M UTC")
    return (
        f"Public snapshot: {len(info['windows'])} two-day windows, picked by a fixed rule "
        f"({WINDOWS_DOC}) that includes each split's worst-forecast day, with every response "
        f"their moments need, and all {int(info['events']):,} v2 anomaly events. Recorded from "
        f"the API at commit {str(build['git_sha'])[:12]} on {exported} "
        f"({int(info['requests']):,} responses). A recording, not a service: nothing is "
        "recomputed."
    )


def age_text(now: dt.datetime, then: dt.datetime) -> str:
    """How long before ``now`` ``then`` was, in whole minutes: '4 min', '2 h 05 min',
    '3 d 4 h' ('in 5 min' for a time after ``now``)."""
    minutes = int((now - then).total_seconds() // 60)
    ahead = minutes < 0
    minutes = abs(minutes)
    if minutes < 60:
        out = f"{minutes} min"
    elif minutes < 24 * 60:
        out = f"{minutes // 60} h {minutes % 60:02d} min"
    else:
        out = f"{minutes // (24 * 60)} d {minutes % (24 * 60) // 60} h"
    return f"in {out}" if ahead else f"{out} ago"
