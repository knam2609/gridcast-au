"""The host watcher (M7 step 5c; m7_plan.md §2.5): ``gridcast monitor-notify``, run every
minute by its own launchd agent.

One pass:

1. read the newest recorded tick. ``worker_silent`` opens when no tick has been recorded for
   ``worker_silent_minutes``, or when no tick in that time had a working monitor step;
2. post a macOS notification for every alarm not notified yet, opened or closed, and record
   when. An alarm is recorded only after its notification command succeeded, so a failed one is
   tried again a minute later;
3. if the database cannot be reached (Docker stopped, the Mac just started), say so once, and
   once more when it is back. That state is kept in a file, because there is no database to
   keep it in.

The watcher imports little: it starts 1,440 times a day.
"""

from __future__ import annotations

import datetime as dt
import json
import subprocess
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import Engine, text
from sqlalchemy.exc import OperationalError

from gridcast.live.alarms import TEXTS, Check, settle
from gridcast.timeutils import NEM_TZ

Send = Callable[[str, str], None]  # title, message
MAX_AT_ONCE = 5  # more waiting notifications than this become one summary
DOWN_TITLE = "GridCast: database unreachable"
UP_TITLE = "GridCast: database reachable again"


def osascript(title: str, message: str) -> None:
    """Post a macOS notification. The texts are passed as arguments, never as script."""
    script = (
        "on run argv\ndisplay notification (item 2 of argv) with title (item 1 of argv)\nend run"
    )
    subprocess.run(
        ["/usr/bin/osascript", "-e", script, title, message],
        check=True,
        capture_output=True,
        timeout=20,
    )


def _when(value: Any) -> str:
    return f"{pd.Timestamp(value).tz_convert(NEM_TZ):%a %d %b %H:%M} NEM"


def _facts(kind: str, detail: Mapping[str, Any]) -> str:
    """One short phrase from an alarm's detail."""

    def at(key: str) -> str:
        return _when(detail[key]) if detail.get(key) else "none stored"

    if kind == "dispatch_stale":
        return f"newest interval: {at('newest_interval')}"
    if kind == "weather_stale":
        return f"last usable since {at('usable_since')}"
    if kind == "issue_late" and detail.get("unpublished_since"):
        return f"waiting since {at('unpublished_since')}"
    if kind == "worker_silent":
        return f"last tick: {at('last_tick')}"
    if kind in ("cycle_failed", "retrain_failed"):
        errors = detail.get("errors") or {}
        first = next(iter(errors.values() if isinstance(errors, dict) else errors), "")
        return str(first)[:120]
    if kind == "retrain_overdue":
        return f"due {detail.get('due')}"
    if kind == "disk_low":
        return f"{detail.get('free_gb', '?')} GB free"
    if kind in ("accuracy", "coverage", "alert_rate"):
        return f"{detail.get('value', float('nan')):.4g}, limit {detail.get('upper')}"
    return ""


def message(alarm: Mapping[str, Any], closed: bool) -> tuple[str, str]:
    """The title and text of an alarm's opening or closing notification."""
    kind, subject = str(alarm["kind"]), str(alarm["subject"])
    head = TEXTS[kind] + (f" ({subject})" if subject else "")
    if closed:
        return f"GridCast, resolved: {head}", (
            f"Open from {_when(alarm['opened_at'])} to {_when(alarm['closed_at'])}"
        )
    facts = _facts(kind, alarm["detail"])
    return f"GridCast alarm: {head}", f"Since {_when(alarm['opened_at'])}" + (
        f"; {facts}" if facts else ""
    )


# --------------------------------------------------------------------------- the database


def worker_silent(engine: Engine, minutes: int, now: pd.Timestamp) -> Check:
    since = (now - pd.Timedelta(minutes=minutes)).to_pydatetime()
    with engine.connect() as conn:
        row = conn.execute(
            text(
                """
                SELECT max(finished_at) AS last,
                       bool_or(finished_at >= :since) AS ticked,
                       bool_or(finished_at >= :since AND EXISTS (
                           SELECT 1 FROM jsonb_array_elements(steps) e
                           WHERE e ->> 'name' LIKE 'monitor%' AND (e ->> 'ok')::boolean
                       )) AS monitored
                FROM (SELECT finished_at, steps FROM live_ticks
                      WHERE finished_at <= :now ORDER BY started_at DESC LIMIT 50) t
                """
            ),
            {"since": since, "now": now.to_pydatetime()},
        ).one()
    last = None if row.last is None else pd.Timestamp(row.last).tz_convert("UTC")
    reason = None if row.monitored else ("no tick" if not row.ticked else "the monitor step fails")
    return Check("worker_silent", reason is not None, {"last_tick": last, "reason": reason})


def pending(engine: Engine, region: str) -> list[tuple[dict[str, Any], bool]]:
    """The alarms to notify, oldest first, and whether it is their closing. One that opened and
    closed before it was notified gets its closing only."""
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT alarm_id, kind, subject, opened_at, closed_at, detail "
                "FROM monitor_alarms WHERE region_id = :r AND notify AND "
                "((closed_at IS NULL AND notified_open_at IS NULL) OR "
                " (closed_at IS NOT NULL AND notified_closed_at IS NULL)) "
                "ORDER BY coalesce(closed_at, opened_at), alarm_id"
            ),
            {"r": region},
        ).mappings()
        return [(dict(r), r["closed_at"] is not None) for r in rows]


def _record(engine: Engine, alarm_id: int, closed: bool, now: pd.Timestamp) -> None:
    column = "notified_closed_at" if closed else "notified_open_at"
    with engine.begin() as conn:
        conn.execute(
            text(
                f"UPDATE monitor_alarms SET {column} = :at WHERE alarm_id = :id "
                f"AND {column} IS NULL"
            ),
            {"at": now.to_pydatetime(), "id": alarm_id},
        )


# --------------------------------------------------------------------------- one pass


@dataclass(frozen=True, slots=True)
class Pass:
    reachable: bool
    sent: int
    failed: int


def _down_since(path: Path) -> str | None:
    try:
        return str(json.loads(path.read_text())["down_since"])
    except (OSError, ValueError, KeyError):
        return None


def notify_pass(
    engine: Engine,
    region: str,
    silent_minutes: int,
    state: Path,
    now: pd.Timestamp,
    send: Send = osascript,
) -> Pass:
    """One pass of the watcher. ``state`` is the file that remembers an unreachable database."""
    down = _down_since(state)
    try:
        settle(engine, region, [worker_silent(engine, silent_minutes, now)], now)
        waiting = pending(engine, region)
    except OperationalError as exc:
        if down is not None:
            return Pass(False, 0, 0)
        reason = str(exc.orig or exc).strip().splitlines()[0][:120]
        if not _try(send, DOWN_TITLE, f"Since {_when(now)}; {reason}"):
            return Pass(False, 0, 1)
        state.parent.mkdir(parents=True, exist_ok=True)
        state.write_text(json.dumps({"down_since": now.isoformat()}))
        return Pass(False, 1, 0)
    sent = failed = 0
    if down is not None:
        if _try(send, UP_TITLE, f"Unreachable since {_when(dt.datetime.fromisoformat(down))}"):
            state.unlink(missing_ok=True)
            sent += 1
        else:
            failed += 1
    if len(waiting) > MAX_AT_ONCE:  # after an outage: one summary, not a stream
        opened = sum(not c for _, c in waiting)
        kinds = ", ".join(sorted({str(a["kind"]) for a, _ in waiting}))
        title = f"GridCast: {opened} alarms opened, {len(waiting) - opened} resolved"
        done = _try(send, title, kinds)
        sent, failed = sent + done, failed + (not done)
        if done:
            for alarm, closed in waiting:
                _record(engine, int(alarm["alarm_id"]), closed, now)
        return Pass(True, sent, failed)
    for alarm, closed in waiting:
        if _try(send, *message(alarm, closed)):
            _record(engine, int(alarm["alarm_id"]), closed, now)
            sent += 1
        else:
            failed += 1
    return Pass(True, sent, failed)


def _try(send: Send, title: str, body: str) -> bool:
    try:
        send(title, body)
    except (OSError, subprocess.SubprocessError):
        return False
    return True
