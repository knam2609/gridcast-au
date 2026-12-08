"""The public snapshot's windows (m6_plan.md §2.6): the rule, its inputs from Postgres, and
``docs/m6_snapshot_windows.md``.

A **window** for NEM day *D* is the 96 issue times from *D*−1 00:00 to *D* 23:30 NEM
(:class:`gridcast.dashboard.snapshot.Window`). A day is **eligible** in a split when every
issue time of its window lies in that split and has all 288 leads stored. The day's **error**
is the MAE of LightGBM C over the stored (issue time, lead) pairs whose 5-minute target
interval lies in *D*, from the published ``forecasts`` rows against
``market_intervals.total_demand_mw`` (the served actuals).

Windows are chosen in this order; a candidate that is not eligible, or whose window shares an
issue time with an earlier window, is skipped for the next one in its own ranking:

1. development, the eligible day with the highest error (ties: the earlier day);
2. holdout, the same;
3. development, the median day: days ranked by distance from the median error (the lower
   median), ties to the earlier day;
4. holdout, the same;
5. development, the day of the largest severe v2 event's first interval: events ranked by
   most detectors, then longest (last − first interval), then earliest;
6. holdout, the same;
7. the eligible day (either split) with the highest 5-minute price, ties to the earlier day;
8. a seeded uniform draw from the remaining eligible days of both splits
   (``dashboard.snapshot.seed``).

Nothing here is tuned: the rule was fixed in the plan before any daily error was computed.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import text as sql
from sqlalchemy.engine import Engine

from gridcast.config import PROJECT_ROOT, AppConfig
from gridcast.dashboard.snapshot import Window
from gridcast.dashboard.text import SPLIT_NAMES
from gridcast.dashboard.times import nem_date, to_nem

SPLITS = ("dev", "holdout")
STEP = dt.timedelta(minutes=5)
ISSUE_EVERY = dt.timedelta(minutes=30)
LEADS = 288
PAIRS_PER_DAY = 288 * 48  # 288 targets, each forecast by the 48 issue times of the day before
SHOWN = 5  # candidates listed per ranking, beyond those up to the one taken

LABELS = {
    "error_high": "highest-error day",
    "error_median": "median-error day",
    "event": "largest severe event",
    "price": "highest-price day",
    "draw": "seeded draw",
}
RULES: tuple[tuple[int, str, str | None], ...] = (
    (1, "error_high", "dev"),
    (2, "error_high", "holdout"),
    (3, "error_median", "dev"),
    (4, "error_median", "holdout"),
    (5, "event", "dev"),
    (6, "event", "holdout"),
    (7, "price", None),
    (8, "draw", None),
)


class WindowsError(Exception):
    """The rule could not pick a window (no candidate left)."""


# --------------------------------------------------------------------------- inputs


@dataclass(frozen=True)
class DayError:
    mae: float  # MW
    pairs: int  # stored pairs with an actual


@dataclass(frozen=True)
class SevereEvent:
    event_id: int
    split: str
    first_interval_end: dt.datetime
    last_interval_end: dt.datetime
    detectors: tuple[str, ...]

    @property
    def duration(self) -> dt.timedelta:
        return self.last_interval_end - self.first_interval_end

    @property
    def day(self) -> dt.date:
        """The NEM day its first interval starts in."""
        return nem_date(self.first_interval_end - STEP)


@dataclass(frozen=True)
class Inputs:
    """What the rule reads, by split: the issue times with all 288 leads stored, the daily
    errors, the severe v2 events and each NEM day's highest 5-minute price."""

    complete: Mapping[str, frozenset[dt.datetime]]
    errors: Mapping[str, Mapping[dt.date, DayError]]
    events: Sequence[SevereEvent]
    max_price: Mapping[dt.date, float]
    runs: Mapping[str, int]  # forecast run by split (for the document)
    anomaly_runs: Mapping[str, int]
    region: str


def eligible_days(complete: Iterable[dt.datetime]) -> list[dt.date]:
    """The NEM days whose 96 window issue times are all in ``complete``."""
    times = frozenset(complete)
    if not times:
        return []
    days = sorted({nem_date(t) for t in times})
    out = []
    for d in range(days[0].toordinal(), days[-1].toordinal() + 2):
        day = dt.date.fromordinal(d)
        if all(t in times for t in Window(0, "dev", day, "").issue_times(ISSUE_EVERY)):
            out.append(day)
    return out


# --------------------------------------------------------------------------- the rule


@dataclass(frozen=True)
class Candidate:
    day: dt.date
    split: str | None  # None: not eligible in any split
    value: str  # the ranking input, formatted
    outcome: str  # "taken", "not eligible", "shares issue times with window k", or ""


@dataclass(frozen=True)
class Choice:
    window: Window
    value: str  # the taken candidate's ranking input
    ranking: list[Candidate]  # the candidates up to the one taken, and SHOWN more
    pool: int  # candidates in the ranking (rule 8: days drawn from)


@dataclass
class WindowsResult:
    choices: list[Choice]
    eligible: dict[str, list[dt.date]]
    errors: dict[str, dict[dt.date, DayError]]  # eligible days only
    medians: dict[str, float]
    seed: int
    inputs: Inputs = field(repr=False)

    @property
    def windows(self) -> list[Window]:
        return [c.window for c in self.choices]


def lower_median(values: Sequence[float]) -> float:
    ordered = sorted(values)
    return ordered[(len(ordered) - 1) // 2]


def _walk(
    ranked: Sequence[tuple[dt.date, str | None, str]],
    chosen: Sequence[Window],
    rule: int,
    label: str,
) -> Choice:
    """The first candidate of ``ranked`` that is eligible and overlaps no chosen window."""
    seen: list[Candidate] = []
    taken: Choice | None = None
    for day, split, value in ranked:
        if taken is not None:
            if len(seen) >= len(taken.ranking) + SHOWN:
                break
            seen.append(Candidate(day, split, value, ""))
            continue
        if split is None:
            seen.append(Candidate(day, split, value, "not eligible"))
            continue
        window = Window(rule, split, day, label)
        clash = next((w for w in chosen if w.overlaps(window)), None)
        if clash is not None:
            why = f"shares issue times with window {clash.rule}"
            seen.append(Candidate(day, split, value, why))
            continue
        seen.append(Candidate(day, split, value, "taken"))
        taken = Choice(window, value, list(seen), len(ranked))
    if taken is None:
        raise WindowsError(f"rule {rule} ({label}): no candidate left")
    return Choice(taken.window, taken.value, seen, len(ranked))


def _mw(x: float) -> str:
    return f"{x:,.1f} MW"


def choose_windows(inputs: Inputs, seed: int) -> WindowsResult:
    """Apply the rule (module docstring) to ``inputs``."""
    eligible = {s: eligible_days(inputs.complete.get(s, frozenset())) for s in SPLITS}
    split_of = {d: s for s in SPLITS for d in eligible[s]}
    errors = {
        s: {d: inputs.errors[s][d] for d in eligible[s] if d in inputs.errors.get(s, {})}
        for s in SPLITS
    }
    missing = {s: [d for d in eligible[s] if d not in errors[s]] for s in SPLITS}
    if any(missing.values()):
        raise WindowsError(f"eligible days without a daily error: {missing}")
    medians = {s: lower_median([e.mae for e in errors[s].values()]) for s in SPLITS if errors[s]}

    chosen: list[Window] = []
    choices: list[Choice] = []
    for rule, kind, split in RULES:
        label = LABELS[kind]
        ranked: list[tuple[dt.date, str | None, str]]
        if kind == "error_high":
            assert split is not None
            days = sorted(errors[split], key=lambda d: (-errors[split][d].mae, d))
            ranked = [(d, split, _mw(errors[split][d].mae)) for d in days]
        elif kind == "error_median":
            assert split is not None
            m = medians[split]
            days = sorted(errors[split], key=lambda d: (abs(errors[split][d].mae - m), d))
            ranked = []
            for d in days:
                mae = errors[split][d].mae
                ranked.append((d, split, f"{_mw(mae)} ({mae - m:+,.2f} MW from the median)"))
        elif kind == "event":
            assert split is not None
            events = sorted(
                (e for e in inputs.events if e.split == split),
                key=lambda e: (-len(e.detectors), -e.duration, e.first_interval_end, e.event_id),
            )
            ranked = [
                (e.day, split if split_of.get(e.day) == split else None, _event_value(e))
                for e in events
            ]
        elif kind == "price":
            days = sorted(
                (d for d in split_of if d in inputs.max_price),
                key=lambda d: (-inputs.max_price[d], d),
            )
            ranked = [(d, split_of[d], f"${inputs.max_price[d]:,.2f}/MWh") for d in days]
        else:  # the seeded draw
            pool = sorted(
                d for d in split_of if not any(abs((w.day - d).days) <= 1 for w in chosen)
            )
            if not pool:
                raise WindowsError("rule 8: no eligible day left to draw from")
            k = int(np.random.default_rng(seed).integers(len(pool)))
            day = pool[k]
            window = Window(rule, split_of[day], day, label)
            value = f"draw {k + 1:,} of {len(pool):,}"
            taken = [Candidate(day, split_of[day], value, "taken")]
            choice = Choice(window, value, taken, len(pool))
            chosen.append(window)
            choices.append(choice)
            continue
        choice = _walk(ranked, chosen, rule, label)
        chosen.append(choice.window)
        choices.append(choice)
    return WindowsResult(choices, eligible, errors, medians, seed, inputs)


def _event_value(e: SevereEvent) -> str:
    minutes = int(e.duration.total_seconds() // 60)
    return (
        f"event {e.event_id}: {len(e.detectors)} detectors ({', '.join(e.detectors)}), "
        f"{minutes} min, from {to_nem(e.first_interval_end - STEP):%H:%M} NEM"
    )


# --------------------------------------------------------------------------- inputs from Postgres

NEM_DAY = "(({col} AT TIME ZONE 'UTC') + interval '10 hours' - interval '5 minutes')::date"


def load_inputs(engine: Engine, cfg: AppConfig) -> Inputs:
    """The rule's inputs from the published forecasts, the actuals and the v2 events."""
    region = cfg.serving.region
    runs = {s: cfg.serving.sources["demand_point"][s].run_id for s in SPLITS}
    anomaly_runs = {s: cfg.serving.anomaly_runs[s].run_id for s in SPLITS}
    complete: dict[str, frozenset[dt.datetime]] = {}
    errors: dict[str, dict[dt.date, DayError]] = {}
    with engine.connect() as conn:
        for s in SPLITS:
            rows = conn.execute(
                sql(
                    "SELECT issue_time FROM forecasts WHERE run_id = :r AND region_id = :g "
                    "GROUP BY issue_time HAVING count(*) = :n"
                ),
                {"r": runs[s], "g": region, "n": LEADS},
            ).all()
            complete[s] = frozenset(r.issue_time.astimezone(dt.UTC) for r in rows)
            # numeric sums: exact, so the ranking does not depend on the summation order
            rows = conn.execute(
                sql(
                    f"SELECT {NEM_DAY.format(col='f.target_end')} AS day, "
                    "avg(abs(f.point::numeric - m.total_demand_mw::numeric)) AS mae, "
                    "count(*) AS pairs "
                    "FROM forecasts f JOIN market_intervals m "
                    "ON m.region_id = f.region_id AND m.interval_end = f.target_end "
                    "WHERE f.run_id = :r AND f.region_id = :g "
                    "AND m.total_demand_mw IS NOT NULL GROUP BY 1"
                ),
                {"r": runs[s], "g": region},
            ).all()
            errors[s] = {r.day: DayError(float(r.mae), int(r.pairs)) for r in rows}
        rows = conn.execute(
            sql(
                "SELECT event_id, split, first_interval_end, last_interval_end, detectors "
                "FROM anomalies WHERE run_id = ANY(:runs) AND tier = 'severe'"
            ),
            {"runs": list(anomaly_runs.values())},
        ).all()
        events = [
            SevereEvent(
                int(r.event_id),
                str(r.split),
                r.first_interval_end.astimezone(dt.UTC),
                r.last_interval_end.astimezone(dt.UTC),
                tuple(r.detectors),
            )
            for r in rows
        ]
        rows = conn.execute(
            sql(
                f"SELECT {NEM_DAY.format(col='interval_end')} AS day, "
                "max(rrp_aud_mwh) AS max_price FROM market_intervals "
                "WHERE region_id = :g AND rrp_aud_mwh IS NOT NULL GROUP BY 1"
            ),
            {"g": region},
        ).all()
        max_price = {r.day: float(r.max_price) for r in rows}
    return Inputs(complete, errors, events, max_price, runs, anomaly_runs, region)


# --------------------------------------------------------------------------- the document


def _day(d: dt.date) -> str:
    return f"{d:%a %-d %b %Y}"


def _span(w: Window) -> str:
    first, last = to_nem(w.first_issue), to_nem(w.last_issue(ISSUE_EVERY))
    return f"{first:%-d %b %H:%M} → {last:%-d %b %H:%M}"


def _rule_title(rule: int, kind: str, split: str | None) -> str:
    where = f"{SPLIT_NAMES[split].capitalize()}: " if split else "Either split: "
    return f"{rule}. {where}{LABELS[kind]}"


def render(result: WindowsResult, opening_rule: int) -> str:
    """``docs/m6_snapshot_windows.md``: deterministic for the same inputs."""
    inp = result.inputs
    lines = [
        "# M6: the public snapshot's windows",
        "",
        "Generated by `gridcast dashboard-windows` from the database (m6_plan.md §2.6); do not "
        "edit. It is committed before the first export, and `gridcast dashboard-snapshot` "
        "applies the rule again and refuses to export unless the result is this file.",
        "",
        "## The rule",
        "",
        "- **Window** of NEM day *D*: the 96 issue times from *D*−1 00:00 to *D* 23:30 NEM.",
        f"- **Eligible** in a split: every issue time of the window lies in that split and has "
        f"all {LEADS} leads stored.",
        "- **Error** of a day: the MAE of LightGBM C over the stored (issue time, lead) pairs "
        "whose 5-minute target interval lies in *D*, from the published `forecasts` rows "
        f"(run {inp.runs['dev']} development, run {inp.runs['holdout']} holdout) against "
        f"`market_intervals.total_demand_mw` ({inp.region}).",
        f"- **Events:** the severe v2 events of anomaly runs {inp.anomaly_runs['dev']} "
        f"(development) and {inp.anomaly_runs['holdout']} (holdout). An event's day is the NEM "
        "day its first interval starts in.",
        "- **Price:** the highest `market_intervals.rrp_aud_mwh` of the day's 5-minute intervals.",
        "- **Order:** a candidate that is not eligible, or whose window shares an issue time with "
        "an earlier window (days at most one apart), is skipped for the next one in its own "
        "ranking. Ties go to the earlier day (events: the earlier first interval).",
        f"- **Seed** of rule 8's draw (`dashboard.snapshot.seed`): {result.seed}. The draw is "
        "one integer from NumPy's `default_rng(seed)` over the remaining eligible days, sorted.",
        "",
        "## Eligible days and their errors",
        "",
        "| Split | Eligible days | First | Last | Lower median MAE | Lowest | Highest | "
        f"Days without all {PAIRS_PER_DAY:,} pairs |",
        "|---|---:|---|---|---:|---:|---:|---:|",
    ]
    for s in SPLITS:
        days = result.eligible[s]
        errs = result.errors[s]
        maes = [e.mae for e in errs.values()]
        short = sum(e.pairs != PAIRS_PER_DAY for e in errs.values())
        lines.append(
            f"| {SPLIT_NAMES[s]} | {len(days):,} | {_day(days[0])} | {_day(days[-1])} | "
            f"{_mw(result.medians[s])} | {_mw(min(maes))} | {_mw(max(maes))} | {short} |"
        )
    lines += [
        "",
        "## The windows",
        "",
        "| Window | Rule | Split | Day *D* (NEM) | Issue times (NEM) | Ranking input |",
        "|---:|---|---|---|---|---|",
    ]
    for c in result.choices:
        w = c.window
        kind = RULES[w.rule - 1][1]
        lines.append(
            f"| {w.rule} | {LABELS[kind]} | {SPLIT_NAMES[w.split]} | {_day(w.day)} | "
            f"{_span(w)} | {c.value} |"
        )
    opening = next(c.window for c in result.choices if c.window.rule == opening_rule)
    lines += [
        "",
        f"The public app opens on window {opening_rule} at 00:00 NEM of its day "
        f"({_day(opening.day)}), as chosen in step 4's question round.",
        "",
        "## Each ranking",
        "",
        f"Each ranking's candidates up to the one taken, and up to {SHOWN} after it.",
    ]
    for (rule, kind, split), c in zip(RULES, result.choices, strict=True):
        lines += ["", f"### {_rule_title(rule, kind, split)}", ""]
        lines.append(f"{c.pool:,} candidates.")
        lines += [
            "",
            "| Rank | Day (NEM) | Split | Ranking input | Outcome |",
            "|---:|---|---|---|---|",
        ]
        for i, cand in enumerate(c.ranking, 1):
            where = SPLIT_NAMES[cand.split] if cand.split else "—"
            lines.append(f"| {i} | {_day(cand.day)} | {where} | {cand.value} | {cand.outcome} |")
    return "\n".join(lines) + "\n"


def doc_path(cfg: AppConfig) -> Path:
    return PROJECT_ROOT / cfg.dashboard.snapshot.windows_doc


def compute(engine: Engine, cfg: AppConfig) -> tuple[WindowsResult, str]:
    """The windows and their document, from the database."""
    result = choose_windows(load_inputs(engine, cfg), cfg.dashboard.snapshot.seed)
    return result, render(result, cfg.dashboard.snapshot.opening_rule)


def windows_info(result: WindowsResult) -> list[dict[str, Any]]:
    return [w.as_info() for w in result.windows]
