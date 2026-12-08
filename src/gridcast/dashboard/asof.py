"""The replay's rules (m6_plan.md §2.1) as pure functions: what is known at a moment *t*.

At a moment *t* (UTC, any minute from the first published issue time up to, not including,
the last one plus one issue interval):

* the **forecast** shown is that of the latest issue time at or before *t*; the price
  baselines are those of the same issue time;
* **actuals** ending at or before *t* are known; those ending after *t*, up to the end of
  the chart, belong to the hindsight layer;
* the **evolution** of a target *T* draws only forecasts issued at or before *t*; the actual
  at *T* is known if *T* ≤ *t*, else it is hindsight;
* an **anomaly event** whose first interval ends after *t* is absent; one that is open at *t*
  (first interval end ≤ *t* < last interval end + the merge gap) shows only when its alert
  opened; a closed one shows every field, its ``retrospective`` evidence in hindsight only.

Nothing here computes a value to show: the functions choose and partition the API's own
response items (the same objects, not copies) and convert nothing but times.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

from gridcast.dashboard.times import DAY, ceil_to, floor_to, nem_date, parse_utc

KNOWN = "known at the time"
RETROSPECTIVE = "retrospective"
EventState = Literal["absent", "open", "closed"]
Item = Mapping[str, Any]


# --------------------------------------------------------------------------- the moment


@dataclass(frozen=True)
class Grid:
    """The archive's time grid, from ``/v1/meta``."""

    step: dt.timedelta  # one lead, the 5-minute interval
    issue_every: dt.timedelta  # 30 minutes
    leads: int  # 288
    first_issue: dt.datetime  # the first published demand issue time
    last_issue: dt.datetime  # the last one

    @classmethod
    def from_meta(cls, meta: Mapping[str, Any]) -> Grid:
        demand = next(p for p in meta["products"] if p["product"] == "demand_point")
        firsts = [parse_utc(s["first_issue"]) for s in demand["splits"]]
        lasts = [parse_utc(s["last_issue"]) for s in demand["splits"]]
        return cls(
            step=dt.timedelta(minutes=int(meta["lead_minutes"])),
            issue_every=dt.timedelta(minutes=int(meta["issue_every_minutes"])),
            leads=int(meta["leads"]),
            first_issue=min(firsts),
            last_issue=max(lasts),
        )

    @property
    def horizon(self) -> dt.timedelta:
        return self.leads * self.step

    @property
    def first_moment(self) -> dt.datetime:
        return self.first_issue

    @property
    def last_moment(self) -> dt.datetime:
        """The last whole minute whose latest issue time is the last one."""
        return self.last_issue + self.issue_every - dt.timedelta(minutes=1)

    def contains(self, t: dt.datetime) -> bool:
        return self.first_moment <= t <= self.last_moment

    def clamp(self, t: dt.datetime) -> dt.datetime:
        """``t`` moved into the moment range (whole minutes)."""
        t = floor_to(t, dt.timedelta(minutes=1))
        return min(max(t, self.first_moment), self.last_moment)


def issue_time_at(t: dt.datetime, grid: Grid) -> dt.datetime:
    """The latest issue time at or before ``t``: the forecast shown at ``t``."""
    if not grid.contains(t):
        raise ValueError(
            f"{t.isoformat()} is outside the replay ({grid.first_moment.isoformat()} → "
            f"{grid.last_moment.isoformat()})"
        )
    return floor_to(t, grid.issue_every)


def step_issues(t: dt.datetime, n: int, grid: Grid) -> dt.datetime:
    """``n`` issue times forward (``n`` > 0) or back, landing on an issue time: from a moment
    between two issue times, one step back is the earlier of them. Clamped to the first and
    last issue times."""
    if n == 0:
        return grid.clamp(t)
    base = floor_to(t, grid.issue_every) if n > 0 else ceil_to(t, grid.issue_every)
    out = base + n * grid.issue_every
    return min(max(out, grid.first_issue), grid.last_issue)


def step_days(t: dt.datetime, n: int, grid: Grid) -> dt.datetime:
    """``n`` days forward or back, at the same NEM wall-clock time (NEM time has no daylight
    saving), clamped to the moment range."""
    return grid.clamp(t + n * DAY)


FORECAST_LOOKBACK = dt.timedelta(hours=6)  # actuals drawn before the issue time, for context


def forecast_span(issue_time: dt.datetime, grid: Grid) -> tuple[dt.datetime, dt.datetime]:
    """``(lo, hi)`` of the forecast explorer's chart for one issue time: from 6 h before it to
    its last target. Its actuals are fetched by the NEM days :func:`actual_days` gives."""
    return issue_time - FORECAST_LOOKBACK, issue_time + grid.horizon


def opening_issue(meta: Mapping[str, Any], grid: Grid) -> dt.datetime:
    """Where the live app opens: the last issue time at which every served product is
    published (the price baselines end before the demand forecasts), in the grid."""
    lasts = [
        max(parse_utc(s["last_issue"]) for s in product["splits"]) for product in meta["products"]
    ]
    return floor_to(grid.clamp(min(lasts)), grid.issue_every)


def targets_of(issue_time: dt.datetime, grid: Grid) -> list[dt.datetime]:
    """The half-hourly targets of one forecast: issue time + 30 min, …, + 24 h (48), which
    the evolution view offers (m6_plan.md §1)."""
    n = grid.horizon // grid.issue_every
    return [issue_time + k * grid.issue_every for k in range(1, n + 1)]


def actual_days(lo: dt.datetime, hi: dt.datetime, step: dt.timedelta) -> list[dt.date]:
    """The NEM days holding every interval that ends in (``lo``, ``hi``], which the actuals
    of a chart from ``lo`` to ``hi`` are fetched by (whole days, so moments share requests).
    An interval belongs to the NEM day it starts in."""
    first_end = floor_to(lo, step) + step
    last_end = floor_to(hi, step)
    if last_end < first_end:
        return []
    first, last = nem_date(first_end - step), nem_date(last_end - step)
    return [first + dt.timedelta(days=i) for i in range((last - first).days + 1)]


# --------------------------------------------------------------------------- actuals and evolution


def partition_actuals(
    intervals: Iterable[Item], t: dt.datetime, lo: dt.datetime, hi: dt.datetime
) -> tuple[list[Item], list[Item]]:
    """``(known, hindsight)`` of the intervals ending in (``lo``, ``hi``]: known if they end at
    or before ``t``, hindsight if after. Intervals outside (``lo``, ``hi``] are dropped."""
    known: list[Item] = []
    later: list[Item] = []
    for item in intervals:
        end = parse_utc(item["interval_end"])
        if lo < end <= hi:
            (known if end <= t else later).append(item)
    return known, later


def known_evolution(items: Iterable[Item], t: dt.datetime) -> list[Item]:
    """The evolution items issued at or before ``t``; later forecasts are never drawn."""
    return [item for item in items if parse_utc(item["issue_time"]) <= t]


def actual_is_known(target_end: dt.datetime, t: dt.datetime) -> bool:
    """Whether the actual of a target interval is known at ``t`` (else it is hindsight)."""
    return target_end <= t


# --------------------------------------------------------------------------- anomaly events


def event_state(event: Item, t: dt.datetime, merge_gap: dt.timedelta) -> EventState:
    """``absent`` before the first alert; ``open`` until the merge gap has passed quietly
    after the last alert (another alert within it would join the event); then ``closed``."""
    first = parse_utc(event["first_interval_end"])
    if t < first:
        return "absent"
    if t < parse_utc(event["last_interval_end"]) + merge_gap:
        return "open"
    return "closed"


@dataclass(frozen=True)
class EventAt:
    """An event as known at *t*. ``event`` (the API's summary) is set only when it is
    closed; an open event carries only the end of its first alerting interval."""

    state: Literal["open", "closed"]
    first_interval_end: dt.datetime
    event: Item | None


def events_at(
    events: Iterable[Item],
    t: dt.datetime,
    merge_gap: dt.timedelta,
    tiers: Collection[str] | None = None,
    categories: Collection[str] | None = None,
    detectors: Collection[str] | None = None,
) -> list[EventAt]:
    """The events known at ``t``, in the given order. Filters (``None``: no filter; a
    category or detector filter passes an event having any of the chosen ones) apply to
    closed events only: an open event's tier, categories and detectors are not known yet,
    so it is listed whatever the filters are."""
    out: list[EventAt] = []
    for ev in events:
        state = event_state(ev, t, merge_gap)
        if state == "absent":
            continue
        first = parse_utc(ev["first_interval_end"])
        if state == "open":
            out.append(EventAt("open", first, None))
            continue
        if tiers is not None and ev["tier"] not in tiers:
            continue
        if categories is not None and not set(ev["categories"]) & set(categories):
            continue
        if detectors is not None and not set(ev["detectors"]) & set(detectors):
            continue
        out.append(EventAt("closed", first, ev))
    return out


@dataclass(frozen=True)
class EvidenceLayers:
    """A closed event's evidence, group by group, split by when it was known: ``known``
    holds the items labelled ``known at the time`` and the ``unavailable`` notes (statements
    about the archive, not values); ``hindsight`` the items labelled ``retrospective``.
    ``other`` keeps the top-level entries that are not groups (``version``)."""

    known: dict[str, dict[str, Item]]
    hindsight: dict[str, dict[str, Item]]
    other: dict[str, Any]


def evidence_item_layer(item: Item) -> Literal["known", "hindsight"]:
    if "unavailable" in item and "known" not in item:
        return "known"
    label = item.get("known")
    if label == KNOWN:
        return "known"
    if label == RETROSPECTIVE:
        return "hindsight"
    raise ValueError(f"an evidence item is neither labelled nor unavailable: {sorted(item)}")


def evidence_layers(evidence: Mapping[str, Any]) -> EvidenceLayers:
    """Every item of the API's evidence in exactly one layer, groups and order kept. An item
    that is neither labelled nor unavailable raises :class:`ValueError` (never guessed)."""
    known: dict[str, dict[str, Item]] = {}
    hindsight: dict[str, dict[str, Item]] = {}
    other: dict[str, Any] = {}
    for group, items in evidence.items():
        if not isinstance(items, Mapping):
            other[group] = items
            continue
        for name, item in items.items():
            if not isinstance(item, Mapping):
                raise ValueError(f"evidence item {group}.{name} is not an object")
            layer = known if evidence_item_layer(item) == "known" else hindsight
            layer.setdefault(group, {})[name] = item
    return EvidenceLayers(known, hindsight, other)
