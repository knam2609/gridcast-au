"""Property tests of the replay rules (m6_plan.md §2.1; criterion V3's unit part, step 1).

Moments are drawn at minute resolution over the whole replay, and also near its edges and
the development/holdout boundary, so off-grid minutes and split boundaries are covered.
Each rule is checked against its definition in the plan; the boundary cases of the event
states are also pinned by example, with a leaky variant shown to fail them.
"""

from __future__ import annotations

import datetime as dt
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from gridcast.dashboard import asof
from gridcast.dashboard.asof import Grid
from gridcast.dashboard.settings import MERGE_GAP
from gridcast.dashboard.times import (
    NEM,
    UTC,
    floor_to,
    from_nem,
    iso_utc,
    nem_date,
    nem_day_window,
    on_grid,
    parse_utc,
)
from tests.dashboard_fixtures import (
    FIRST_ISSUE,
    HOLDOUT_START,
    LAST_ISSUE,
    fake_event,
    fake_evidence,
    fake_meta,
)

MIN = dt.timedelta(minutes=1)
STEP = dt.timedelta(minutes=5)
HALF_HOUR = dt.timedelta(minutes=30)
GRID = Grid(
    step=STEP, issue_every=HALF_HOUR, leads=288, first_issue=FIRST_ISSUE, last_issue=LAST_ISSUE
)
SPAN_MINUTES = (GRID.last_moment - GRID.first_moment) // MIN
EDGES = (GRID.first_moment, HOLDOUT_START, GRID.last_issue, GRID.last_moment)


def _moment(minutes: int) -> dt.datetime:
    return GRID.first_moment + minutes * MIN


uniform = st.integers(0, SPAN_MINUTES).map(_moment)
near_edges = st.builds(
    lambda edge, k: edge + k * MIN, st.sampled_from(EDGES), st.integers(-120, 120)
).filter(GRID.contains)
moments = st.one_of(uniform, near_edges)


# --------------------------------------------------------------------------- the grid


def test_the_grid_comes_from_meta() -> None:
    assert Grid.from_meta(fake_meta()) == GRID
    assert GRID.horizon == dt.timedelta(hours=24)
    assert GRID.last_moment == dt.datetime(2026, 9, 30, 13, 59, tzinfo=UTC)


@given(moments)
def test_the_forecast_shown_is_the_latest_issue_time_at_or_before_t(t: dt.datetime) -> None:
    it = asof.issue_time_at(t, GRID)
    assert it <= t < it + HALF_HOUR
    assert on_grid(it, HALF_HOUR)
    assert GRID.first_issue <= it <= GRID.last_issue


def test_at_the_split_boundary_the_holdout_forecast_starts() -> None:
    assert asof.issue_time_at(HOLDOUT_START - MIN, GRID) == HOLDOUT_START - HALF_HOUR
    assert asof.issue_time_at(HOLDOUT_START, GRID) == HOLDOUT_START


@pytest.mark.parametrize("t", [FIRST_ISSUE - MIN, GRID.last_moment + MIN])
def test_moments_outside_the_replay_are_refused(t: dt.datetime) -> None:
    with pytest.raises(ValueError, match="outside the replay"):
        asof.issue_time_at(t, GRID)


@given(st.integers(-3 * 10**6, 3 * 10**6).map(lambda m: FIRST_ISSUE + m * MIN))
def test_clamp_lands_in_the_replay(t: dt.datetime) -> None:
    c = GRID.clamp(t)
    assert GRID.contains(c)
    if GRID.contains(t):
        assert c == t


@given(moments, st.integers(-200, 200))
def test_stepping_by_issue_times_lands_on_an_issue_time(t: dt.datetime, n: int) -> None:
    out = asof.step_issues(t, n, GRID)
    if n == 0:  # no step: the moment itself
        assert out == GRID.clamp(t)
        return
    assert GRID.first_issue <= out <= GRID.last_issue
    assert on_grid(out, HALF_HOUR)
    clamped = out in (GRID.first_issue, GRID.last_issue)
    if n > 0:
        assert out > t or clamped
        if not clamped:
            assert out == floor_to(t, HALF_HOUR) + n * HALF_HOUR
    else:
        assert out < t or clamped
        if not clamped:
            assert out - n * HALF_HOUR >= t > out - (n + 1) * HALF_HOUR


@given(moments)
def test_one_step_forward_then_back_returns_to_the_forecast_shown(t: dt.datetime) -> None:
    shown = asof.issue_time_at(t, GRID)
    if shown < GRID.last_issue:
        assert asof.step_issues(asof.step_issues(t, 1, GRID), -1, GRID) == shown


@given(moments, st.integers(-30, 30))
def test_stepping_by_days_keeps_the_nem_clock_time(t: dt.datetime, n: int) -> None:
    out = asof.step_days(t, n, GRID)
    assert GRID.contains(out)
    if GRID.contains(t + n * dt.timedelta(days=1)):
        assert out == t + n * dt.timedelta(days=1)
        assert out.astimezone(NEM).time() == t.astimezone(NEM).time()


def test_the_evolution_targets_are_the_forecasts_half_hours() -> None:
    targets = asof.targets_of(HOLDOUT_START, GRID)
    assert len(targets) == 48
    assert targets[0] == HOLDOUT_START + HALF_HOUR
    assert targets[-1] == HOLDOUT_START + dt.timedelta(hours=24)


# --------------------------------------------------------------------------- actuals


@given(moments, st.integers(1, 3 * 24 * 60))
def test_actual_days_hold_exactly_the_intervals_of_a_chart(t: dt.datetime, width: int) -> None:
    lo, hi = t, t + width * MIN
    days = asof.actual_days(lo, hi, STEP)
    ends = []
    e = floor_to(lo, STEP) + STEP
    while e <= hi:
        ends.append(e)
        e += STEP
    covered = [nem_day_window(d) for d in days]
    for end in ends:  # every interval of the chart is in a fetched day
        assert any(a < end <= b for a, b in covered)
    for a, b in covered:  # and every fetched day holds one of them
        assert any(a < end <= b for end in ends)
    assert days == sorted(set(days))


def test_actual_days_at_nem_midnight() -> None:
    midnight = from_nem(dt.date(2024, 2, 13))
    assert asof.actual_days(midnight - STEP, midnight, STEP) == [dt.date(2024, 2, 12)]
    assert asof.actual_days(midnight, midnight + STEP, STEP) == [dt.date(2024, 2, 13)]
    assert asof.actual_days(midnight, midnight + MIN, STEP) == []


def _intervals(first_end: dt.datetime, n: int) -> list[dict[str, Any]]:
    return [
        {
            "interval_start": iso_utc(first_end + (i - 1) * STEP),
            "interval_end": iso_utc(first_end + i * STEP),
            "demand_mw": 5000.0 + i,
        }
        for i in range(n)
    ]


@given(moments, st.integers(0, 24 * 60), st.integers(1, 30 * 60))
@settings(max_examples=200)
def test_actuals_after_t_are_only_ever_hindsight(t: dt.datetime, before: int, after: int) -> None:
    lo, hi = t - before * MIN, t + after * MIN
    items = _intervals(floor_to(lo, STEP) - 6 * STEP, (before + after) // 5 + 20)
    known, later = asof.partition_actuals(items, t, lo, hi)
    assert all(lo < parse_utc(i["interval_end"]) <= t for i in known)
    assert all(t < parse_utc(i["interval_end"]) <= hi for i in later)
    inside = [i for i in items if lo < parse_utc(i["interval_end"]) <= hi]
    assert [id(i) for i in known + later] == [id(i) for i in inside]  # the API's own items


# --------------------------------------------------------------------------- evolution


@given(moments, st.integers(-24 * 60, 24 * 60))
def test_no_forecast_issued_after_t_is_drawn(t: dt.datetime, offset: int) -> None:
    target = floor_to(t + offset * MIN, STEP)
    first = floor_to(target - dt.timedelta(hours=24), HALF_HOUR) + HALF_HOUR
    items = [
        {"issue_time": iso_utc(first + k * HALF_HOUR), "point_mw": float(k)}
        for k in range(48)
        if first + k * HALF_HOUR < target
    ]
    shown = asof.known_evolution(items, t)
    assert all(parse_utc(i["issue_time"]) <= t for i in shown)
    assert [id(i) for i in shown] == [id(i) for i in items if parse_utc(i["issue_time"]) <= t]
    assert asof.actual_is_known(target, t) == (target <= t)


# --------------------------------------------------------------------------- anomaly events


def _event(first: dt.datetime, minutes: int, **kw: Any) -> dict[str, Any]:
    return fake_event(1, first, first + minutes * STEP, **kw)


@given(moments, moments, st.integers(0, 60))
def test_an_events_state_follows_the_merge_rule(
    first: dt.datetime, t: dt.datetime, steps: int
) -> None:
    first = floor_to(first, STEP)
    ev = _event(first, steps)
    last = first + steps * STEP
    state = asof.event_state(ev, t, MERGE_GAP)
    if t < first:
        assert state == "absent"
    elif t < last + MERGE_GAP:
        assert state == "open"
    else:
        assert state == "closed"


FIRST = dt.datetime(2024, 2, 13, 2, 5, tzinfo=UTC)
LAST = dt.datetime(2024, 2, 13, 5, 15, tzinfo=UTC)


@pytest.mark.parametrize(
    ("t", "state"),
    [
        (FIRST - MIN, "absent"),
        (FIRST, "open"),
        (LAST, "open"),
        (LAST + MERGE_GAP - MIN, "open"),
        (LAST + MERGE_GAP, "closed"),
    ],
)
def test_event_states_at_their_boundaries(t: dt.datetime, state: str) -> None:
    ev = fake_event(1644, FIRST, LAST)
    assert asof.event_state(ev, t, MERGE_GAP) == state


def test_a_leaky_merge_rule_fails_the_boundary_cases() -> None:
    """Control: closing an event at its last alert (no merge gap) would show it as complete
    while another alert could still join it."""
    ev = fake_event(1644, FIRST, LAST)
    assert asof.event_state(ev, LAST, dt.timedelta(0)) == "closed"
    assert asof.event_state(ev, LAST, MERGE_GAP) == "open"


tiers = st.sampled_from(["notable", "severe"])
detectors = st.lists(
    st.sampled_from(["demand_level", "price_level", "price_line_300", "robust_distance"]),
    min_size=1,
    max_size=3,
    unique=True,
)


@st.composite
def event_lists(draw: st.DrawFn) -> list[dict[str, Any]]:
    n = draw(st.integers(0, 12))
    out = []
    for i in range(n):
        first = floor_to(draw(near_edges), STEP)
        dets = draw(detectors)
        out.append(
            fake_event(
                i + 1,
                first,
                first + draw(st.integers(0, 40)) * STEP,
                tier=draw(tiers),
                detectors=tuple(dets),
                categories=tuple(f"cat-{d}" for d in dets),
            )
        )
    return out


@given(
    event_lists(),
    near_edges,
    st.none() | st.sets(tiers, min_size=1),
    st.none() | st.sets(st.sampled_from(["demand_level", "price_level"]), min_size=1),
)
@settings(max_examples=300)
def test_events_known_at_t(
    events: list[dict[str, Any]],
    t: dt.datetime,
    tier_filter: set[str] | None,
    detector_filter: set[str] | None,
) -> None:
    shown = asof.events_at(events, t, MERGE_GAP, tiers=tier_filter, detectors=detector_filter)
    for item in shown:
        assert item.first_interval_end <= t  # never one that has not started
        if item.state == "open":
            assert item.event is None  # only its start
        else:
            ev = item.event
            assert ev is not None
            assert tier_filter is None or ev["tier"] in tier_filter
            assert detector_filter is None or set(ev["detectors"]) & detector_filter
    # the plan's rule, event by event, in the API's order
    want: list[tuple[str, dt.datetime, object]] = []
    for ev in events:
        first = parse_utc(ev["first_interval_end"])
        if t < first:
            continue  # absent
        if t < parse_utc(ev["last_interval_end"]) + MERGE_GAP:
            want.append(("open", first, None))  # listed whatever the filters
        elif (tier_filter is None or ev["tier"] in tier_filter) and (
            detector_filter is None or set(ev["detectors"]) & detector_filter
        ):
            want.append(("closed", first, ev))
    assert [(i.state, i.first_interval_end, i.event) for i in shown] == want


def test_category_filters_apply_to_closed_events() -> None:
    closed = fake_event(1, FIRST, FIRST, categories=("high price",))
    other = fake_event(2, FIRST + STEP, FIRST + STEP, categories=("unusual demand",))
    t = FIRST + dt.timedelta(hours=2)
    shown = asof.events_at([closed, other], t, MERGE_GAP, categories={"high price"})
    assert [i.event for i in shown] == [closed]


# --------------------------------------------------------------------------- evidence


def test_retrospective_evidence_is_hindsight_only() -> None:
    layers = asof.evidence_layers(fake_evidence())
    assert layers.other == {"version": 1}
    assert {g: list(v) for g, v in layers.known.items()} == {
        "event": ["tier"],
        "values": ["price"],
        "weather": ["gfs_temp_latest"],
        "forecasts": ["aemo_p5min_latest"],
    }
    assert {g: list(v) for g, v in layers.hindsight.items()} == {
        "weather": ["era5_temp"],
        "forecasts": ["aemo_predispatch_latest"],
    }


labels = st.sampled_from(["known at the time", "retrospective", None])


@st.composite
def evidences(draw: st.DrawFn) -> dict[str, Any]:
    out: dict[str, Any] = {"version": 1}
    for g in range(draw(st.integers(0, 5))):
        group = {}
        for k in range(draw(st.integers(0, 6))):
            label = draw(labels)
            group[f"f{k}"] = (
                {"unavailable": "not loaded"}
                if label is None
                else {"known": label, "value": k, "unit": None, "source": "s"}
            )
        out[f"g{g}"] = group
    return out


@given(evidences())
def test_every_evidence_item_is_in_exactly_one_layer(evidence: dict[str, Any]) -> None:
    layers = asof.evidence_layers(evidence)
    for group, items in evidence.items():
        if not isinstance(items, dict):
            assert layers.other[group] == items
            continue
        for name, item in items.items():
            in_known = name in layers.known.get(group, {})
            in_hindsight = name in layers.hindsight.get(group, {})
            assert in_known != in_hindsight
            if item.get("known") == "retrospective":
                assert in_hindsight and layers.hindsight[group][name] is item
            else:
                assert in_known and layers.known[group][name] is item


@pytest.mark.parametrize(
    "item", [{"value": 1}, {"known": "later", "value": 1}, {"known": None, "value": 1}]
)
def test_an_unlabelled_evidence_item_is_refused(item: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="neither labelled nor unavailable"):
        asof.evidence_layers({"values": {"x": item}})


def test_an_evidence_item_must_be_an_object() -> None:
    with pytest.raises(ValueError, match=r"values\.x is not an object"):
        asof.evidence_layers({"values": {"x": 3}})


# --------------------------------------------------------------------------- times


@given(moments)
def test_times_round_trip(t: dt.datetime) -> None:
    assert parse_utc(iso_utc(t)) == t
    assert iso_utc(t).endswith("Z")
    assert from_nem(nem_date(t), t.astimezone(NEM).time()) == t


def test_a_time_without_an_offset_is_refused() -> None:
    with pytest.raises(ValueError, match="offset"):
        parse_utc("2024-02-13T02:00:00")
    with pytest.raises(ValueError, match="without a zone"):
        from_nem(dt.date(2024, 2, 13), dt.time(tzinfo=UTC))
