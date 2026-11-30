"""The snapshot's window rule (m6_plan.md §2.6) on synthetic inputs: eligibility, each
ranking, the skips, the seeded draw, and the document; and the export's preflight."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pytest

from gridcast.config import PROJECT_ROOT, load_config
from gridcast.dashboard import settings
from gridcast.dashboard.snapshot import Window
from gridcast.dashboard.times import UTC, from_nem
from gridcast.showcase import snapshot as export_mod
from gridcast.showcase.windows import (
    LABELS,
    PAIRS_PER_DAY,
    DayError,
    Inputs,
    SevereEvent,
    WindowsError,
    choose_windows,
    eligible_days,
    lower_median,
    render,
)

HALF = dt.timedelta(minutes=30)
D = dt.date


def issue_times(first_day: dt.date, last_day: dt.date) -> frozenset[dt.datetime]:
    """Every issue time from 00:00 NEM of ``first_day`` to 23:30 NEM of ``last_day``."""
    out, t, end = set(), from_nem(first_day), from_nem(last_day + dt.timedelta(days=1))
    while t < end:
        out.add(t)
        t += HALF
    return frozenset(out)


def days(first: dt.date, last: dt.date) -> list[dt.date]:
    return [first + dt.timedelta(days=i) for i in range((last - first).days + 1)]


def event(eid: int, split: str, day: dt.date, n: int, minutes: int, hour: int = 12) -> SevereEvent:
    first = from_nem(day, dt.time(hour, 5))
    dets = tuple(f"d{i}" for i in range(n))
    return SevereEvent(eid, split, first, first + dt.timedelta(minutes=minutes), dets)


DEV = (D(2024, 1, 1), D(2024, 1, 31))
HOLD = (D(2026, 1, 1), D(2026, 1, 31))


def inputs(
    dev_errors: dict[dt.date, float] | None = None,
    hold_errors: dict[dt.date, float] | None = None,
    events: list[SevereEvent] | None = None,
    prices: dict[dt.date, float] | None = None,
    complete: dict[str, frozenset[dt.datetime]] | None = None,
) -> Inputs:
    """Development issue times through January 2024, holdout through January 2026; every
    eligible day an error of 100 MW unless given."""
    complete = complete or {"dev": issue_times(*DEV), "holdout": issue_times(*HOLD)}
    errors = {}
    for split, given in (("dev", dev_errors or {}), ("holdout", hold_errors or {})):
        errs = {
            d: DayError(100.0 + d.day / 1000, PAIRS_PER_DAY) for d in eligible_days(complete[split])
        }
        errs.update({d: DayError(v, PAIRS_PER_DAY) for d, v in given.items()})
        errors[split] = errs
    all_days = days(*DEV) + days(*HOLD)
    return Inputs(
        complete=complete,
        errors=errors,
        events=events
        or [event(1, "dev", D(2024, 1, 20), 3, 30), event(2, "holdout", D(2026, 1, 20), 3, 30)],
        max_price={d: (prices or {}).get(d, 50.0) for d in all_days},
        runs={"dev": 39, "holdout": 61},
        anomaly_runs={"dev": 106, "holdout": 108},
        region="VIC1",
    )


def by_rule(ins: Inputs, seed: int = 606) -> dict[int, Window]:
    return {w.rule: w for w in choose_windows(ins, seed).windows}


# --------------------------------------------------------------------------- eligibility


def test_a_window_is_96_issue_times_from_the_day_before() -> None:
    w = Window(1, "dev", D(2024, 2, 13), "x")
    times = w.issue_times(HALF)
    assert len(times) == 96
    assert times[0] == dt.datetime(2024, 2, 11, 14, 0, tzinfo=UTC)  # 12 Feb 00:00 NEM
    assert times[-1] == dt.datetime(2024, 2, 13, 13, 30, tzinfo=UTC)  # 13 Feb 23:30 NEM
    assert w.opening == dt.datetime(2024, 2, 12, 14, 0, tzinfo=UTC)  # 13 Feb 00:00 NEM


def test_windows_overlap_when_their_days_are_at_most_one_apart() -> None:
    w = Window(1, "dev", D(2024, 2, 13), "x")
    assert w.overlaps(Window(2, "dev", D(2024, 2, 14), "x"))
    assert w.overlaps(Window(2, "dev", D(2024, 2, 12), "x"))
    assert not w.overlaps(Window(2, "dev", D(2024, 2, 15), "x"))
    shared = set(w.issue_times(HALF)) & set(Window(2, "dev", D(2024, 2, 14), "x").issue_times(HALF))
    assert len(shared) == 48
    assert not set(w.issue_times(HALF)) & set(
        Window(2, "dev", D(2024, 2, 15), "x").issue_times(HALF)
    )


def test_eligible_days_need_every_issue_time_of_their_window() -> None:
    complete = issue_times(D(2024, 1, 1), D(2024, 1, 10))
    assert eligible_days(complete) == days(D(2024, 1, 2), D(2024, 1, 10))
    hole = from_nem(D(2024, 1, 5), dt.time(7, 30))
    # an issue time on 5 Jan is in the windows of 5 and 6 Jan
    assert eligible_days(complete - {hole}) == [
        d for d in days(D(2024, 1, 2), D(2024, 1, 10)) if d not in (D(2024, 1, 5), D(2024, 1, 6))
    ]
    assert eligible_days(frozenset()) == []


def test_lower_median() -> None:
    assert lower_median([4.0, 1.0, 3.0, 2.0]) == 2.0
    assert lower_median([3.0, 1.0, 2.0]) == 2.0


# --------------------------------------------------------------------------- the rankings


def test_the_highest_error_day_of_each_split() -> None:
    w = by_rule(inputs({D(2024, 1, 10): 900.0}, {D(2026, 1, 25): 800.0}))
    assert (w[1].split, w[1].day, w[1].label) == ("dev", D(2024, 1, 10), LABELS["error_high"])
    assert (w[2].split, w[2].day) == ("holdout", D(2026, 1, 25))


def test_ties_go_to_the_earlier_day() -> None:
    w = by_rule(inputs({D(2024, 1, 10): 900.0, D(2024, 1, 7): 900.0}))
    assert w[1].day == D(2024, 1, 7)


def test_the_median_day_is_nearest_the_lower_median_and_skips_overlaps() -> None:
    dev = {d: 300.0 for d in days(D(2024, 1, 2), D(2024, 1, 31))}  # 30 eligible days
    dev.update({d: 50.0 for d in days(D(2024, 1, 2), D(2024, 1, 9))})
    dev.update({d: 150.0 for d in days(D(2024, 1, 12), D(2024, 1, 17))})
    dev[D(2024, 1, 10)] = 900.0  # rule 1
    dev[D(2024, 1, 11)] = 200.0  # the 15th of 30: the lower median, next to rule 1's day
    dev[D(2024, 1, 25)] = 201.0
    result = choose_windows(inputs(dev), 606)
    assert result.medians["dev"] == 200.0
    ranking = result.choices[2].ranking
    assert ranking[0].day == D(2024, 1, 11)
    assert ranking[0].outcome == "shares issue times with window 1"
    assert (ranking[1].day, ranking[1].outcome) == (D(2024, 1, 25), "taken")
    assert result.choices[2].window.day == D(2024, 1, 25)
    assert len(ranking) == 2 + 5  # up to the one taken, and five more


def test_events_rank_by_detectors_then_length_then_time_and_need_an_eligible_day() -> None:
    evs = [
        event(10, "dev", D(2024, 1, 8), 4, 30),
        event(11, "dev", D(2024, 1, 5), 4, 60),  # same detectors, longer: first
        event(12, "dev", D(2023, 6, 1), 6, 10),  # most detectors, but no forecast then
        event(13, "dev", D(2024, 1, 25), 4, 60, hour=13),  # ties 11 on both; later
        event(20, "holdout", D(2026, 1, 9), 2, 5),
    ]
    result = choose_windows(inputs(events=evs), 606)
    dev_rank = result.choices[4].ranking
    assert [c.value.split(":")[0] for c in dev_rank[:3]] == ["event 12", "event 11", "event 13"]
    assert dev_rank[0].outcome == "not eligible"
    assert result.choices[4].window.day == D(2024, 1, 5)
    assert result.choices[5].window.day == D(2026, 1, 9)


def test_the_highest_price_day_comes_from_either_split() -> None:
    w = by_rule(inputs(prices={D(2026, 1, 10): 17500.0, D(2024, 1, 3): 16000.0}))
    assert (w[7].split, w[7].day) == ("holdout", D(2026, 1, 10))
    w = by_rule(inputs(prices={D(2026, 1, 15): 17500.0, D(2024, 1, 3): 16000.0}))
    assert (w[7].split, w[7].day) == ("dev", D(2024, 1, 3))  # 15 Jan 2026 is next to window 4


def test_the_draw_is_seeded_and_avoids_every_earlier_window() -> None:
    ins = inputs()
    a, b = by_rule(ins, 606), by_rule(ins, 606)
    assert a[8] == b[8]
    draws = {by_rule(ins, seed)[8].day for seed in range(40)}
    assert len(draws) > 5
    for seed in range(40):
        w = by_rule(ins, seed)
        assert not any(w[8].overlaps(w[r]) for r in range(1, 8))


def test_no_candidate_left_raises() -> None:
    complete = {"dev": issue_times(D(2024, 1, 1), D(2024, 1, 3)), "holdout": issue_times(*HOLD)}
    with pytest.raises(WindowsError, match="rule 3"):
        choose_windows(inputs(complete=complete), 606)


# --------------------------------------------------------------------------- the document


def test_the_document_is_deterministic_and_lists_every_window() -> None:
    result = choose_windows(inputs(), 606)
    doc = render(result, 4)
    assert doc == render(choose_windows(inputs(), 606), 4)
    for w in result.windows:
        assert f"| {w.rule} | {w.label} |" in doc
    assert "The public app opens on window 4" in doc
    assert "| development | 30 |" in doc  # eligible days: 2 → 31 Jan


def test_the_config_names_the_record_the_app_reads() -> None:
    cfg = load_config()
    assert PROJECT_ROOT / cfg.dashboard.snapshot.record == settings.RECORD
    assert 1 <= cfg.dashboard.snapshot.opening_rule <= 8


# --------------------------------------------------------------------------- the export's preflight

CLEAN = {
    "status": "ok",
    "checks": {},
    "build": {"git_sha": "a" * 40, "dirty": False, "source": "image"},
}


def test_preflight_passes_a_clean_image_and_the_committed_doc(tmp_path: Path) -> None:
    doc = tmp_path / "w.md"
    doc.write_text("rule output\n")
    assert export_mod.preflight(CLEAN, "a" * 40, doc, "rule output\n", lambda _: True) == []


def test_preflight_refuses_a_changed_or_uncommitted_doc_and_a_stale_image(tmp_path: Path) -> None:
    doc = tmp_path / "w.md"
    assert any("does not exist" in p for p in export_mod.preflight(CLEAN, "a" * 40, doc, "x"))
    doc.write_text("old\n")
    problems = export_mod.preflight(CLEAN, "a" * 40, doc, "new\n", lambda _: False)
    assert any("not what the rule gives" in p for p in problems)
    assert any("not committed" in p for p in problems)
    problems = export_mod.preflight(CLEAN, "b" * 40 + "-dirty", doc, "old\n", lambda _: True)
    assert any("uncommitted changes" in p for p in problems)
    assert any("run make api-up" in p for p in problems)


def test_release_url() -> None:
    cfg = load_config()
    url = export_mod.release_url(cfg, "gridcast-snapshot-0123456789ab.zip")
    assert url == (
        "https://github.com/knam2609/gridcast-au/releases/download/m6-snapshot/"
        "gridcast-snapshot-0123456789ab.zip"
    )
