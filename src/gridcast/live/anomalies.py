"""The v2 detectors in the live cycles (M7 plan §2.1, step 4c; decided in steps 1 and 4).

Each run is the frozen v2 code (recipe v2) over the whole market series to an issue time
``until`` with the QR band issued up to it, as step 3's continuity run (run 114) was: the
holdout's band from M3's stored batch, then the post band, the published ``post_quantiles``
(q025, q975) of the served pairs (step 3: the served models' mask equals the nine-model mask
M4's band used). The split is P's: every detector from ``live.start``'s NEM day, no end, so
P's events begin in P as the holdout's (run 108) ended with it; the split masks only the
tiers, never a score or p-value.

The detectors are causal (M4's A5), so one run to the last of several issue times gives each
of them what a run cut at it would: the backfill runs v2 once over its period and checks
that bit for bit at a sample of issue times; a worker tick runs it once to its last due
issue time. What each issue time ``t`` publishes:

* **intervals:** every detector's score, p-value, window size and tier of the intervals of P
  ending in ``(t − 30 min, t]``, the ones first scored at ``t``;
* **events:** the events that close at ``t``: alerts at most ``merge_gap_minutes`` apart form
  one event, so an event whose last alert ends at ``e`` can no longer grow once ``e + gap``
  has been scored, at the first issue time at or after it. Published then, never changed.

A live event carries its own columns, ``evidence`` ``{}`` and a one-sentence facts-only
summary (user, 2026-12-21: M4's evidence is computed once at the judgment).
"""

from __future__ import annotations

import itertools
import time
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any, cast

import numpy as np
import pandas as pd
import psycopg
from psycopg import sql
from sqlalchemy import Engine

from gridcast.anomalies.detectors import LINES
from gridcast.anomalies.events import Event
from gridcast.anomalies.evidence import _p_text, _span, check_summary
from gridcast.anomalies.inputs import concat_bands, load_market_series, split_band
from gridcast.anomalies.recipe import recipe_for
from gridcast.anomalies.run import Detection, Split, detect
from gridcast.anomalies.series import INTERVAL, MarketSeries, QuantileBand
from gridcast.config import AppConfig
from gridcast.forecasting.origins import nem_midnight_utc
from gridcast.live.forecast import CycleForecasts
from gridcast.serving.pgcopy import RowLayout, copy_out
from gridcast.timeutils import NEM_TZ

ISSUE_STEP = pd.Timedelta(minutes=30)
VERSION = 2
LOWER, UPPER = "q025", "q975"
BAND_LAYOUT = RowLayout(
    (
        ("issue_time", "timestamptz"),
        ("horizon", "smallint"),
        (LOWER, "real"),
        (UPPER, "real"),
        ("served", "boolean"),
    )
)


class V2Refused(RuntimeError):
    """v2 cannot run for these issue times (a gap in the series, a band that does not join)."""


def detectors(cfg: AppConfig) -> tuple[str, ...]:
    """The stored detectors, in their code order: recipe v2's calibrated ones, then the lines."""
    return (*recipe_for(cfg, VERSION).detectors, *LINES)


def live_start(cfg: AppConfig) -> pd.Timestamp:
    return nem_midnight_utc(str(cfg.live.start))


def post_split(cfg: AppConfig) -> Split:
    day = cfg.live.start
    return Split("post", day, day, None)


# --------------------------------------------------------------------------- the band


def holdout_band(cfg: AppConfig) -> QuantileBand:
    """M4's holdout band (development and holdout batches), issue times before P."""
    start = live_start(cfg)
    band, _ = split_band(cfg, "holdout")
    band = band.issued_until(start - ISSUE_STEP)
    if len(band.issue_times) == 0 or band.issue_times[-1] != start - ISSUE_STEP:
        raise V2Refused(f"the holdout band does not reach the issue time before {start}")
    return band


def _band(
    times: pd.DatetimeIndex,
    lower: np.ndarray,
    upper: np.ndarray,
    served: np.ndarray,
    like: QuantileBand,
) -> QuantileBand:
    dtype = like.lower.dtype
    lo, hi = lower.astype(dtype), upper.astype(dtype)
    valid = served & np.isfinite(lo) & np.isfinite(hi)
    return QuantileBand(pd.DatetimeIndex(times).tz_convert("UTC"), lo, hi, valid)


def stored_band(
    engine: Engine, cfg: AppConfig, run_id: int, before: pd.Timestamp, like: QuantileBand
) -> QuantileBand:
    """The published band of ``run_id`` (the post quantiles), every issue time of P before
    ``before``; refused if one is missing."""
    start, h = live_start(cfg), like.n_leads
    times = pd.date_range(start, before, freq=ISSUE_STEP, inclusive="left")
    query = sql.SQL(
        "SELECT issue_time, horizon, {lo}, {hi}, served FROM post_quantiles "
        "WHERE run_id = {run} AND issue_time < {before} ORDER BY issue_time, horizon"
    ).format(
        lo=sql.Identifier(LOWER),
        hi=sql.Identifier(UPPER),
        run=sql.Literal(int(run_id)),
        before=sql.Literal(before.to_pydatetime()),
    )
    with engine.connect() as conn:
        driver = cast(psycopg.Connection[Any], conn.connection.driver_connection)
        got = copy_out(driver.cursor(), query, BAND_LAYOUT)
    lower = np.full((len(times), h), np.nan, np.float32)
    upper, served = lower.copy(), np.zeros(lower.shape, bool)
    if len(got["horizon"]):
        step_us = int(ISSUE_STEP / pd.Timedelta(microseconds=1))
        row = (got["issue_time"] - times.as_unit("us").asi8[0]) // step_us
        col = got["horizon"].astype(np.int64) - 1
        if row.min() < 0 or row.max() >= len(times) or col.min() < 0 or col.max() >= h:
            raise V2Refused("post_quantiles has rows outside the post band")
        lower[row, col], upper[row, col], served[row, col] = got[LOWER], got[UPPER], got["served"]
    if len(np.unique(got["issue_time"])) != len(times):
        raise V2Refused(f"post_quantiles lacks issue times of P before {before}")
    return _band(times, lower, upper, served, like)


def join_bands(parts: Sequence[QuantileBand]) -> QuantileBand:
    """Consecutive bands, refused unless every issue time follows the previous one."""
    parts = [b for b in parts if len(b.issue_times)]
    for a, b in itertools.pairwise(parts):
        if b.issue_times[0] != a.issue_times[-1] + ISSUE_STEP:
            raise V2Refused(f"the band jumps from {a.issue_times[-1]} to {b.issue_times[0]}")
    band, _ = concat_bands([(b, np.zeros(b.lower.shape)) for b in parts])
    return band


# --------------------------------------------------------------------------- one run


@dataclass(frozen=True, slots=True)
class V2Event:
    first: pd.Timestamp  # interval ends (UTC)
    last: pd.Timestamp
    peak: pd.Timestamp
    tier: str
    detectors: tuple[str, ...]
    min_p: float | None
    categories: tuple[str, ...]
    summary: str


@dataclass(slots=True)
class V2Rows:
    """One issue time's v2 rows: long form (one row per interval and detector) and events."""

    interval_end: np.ndarray  # (n,) int64 Unix microseconds
    detector: np.ndarray  # (n,) int16, the code in :func:`detectors`
    score: np.ndarray  # float64, NaN where none
    p: np.ndarray  # float64, NaN where none
    n_window: np.ndarray  # int32, -1 where no p
    tier: np.ndarray  # int16
    names: tuple[str, ...]  # the detector codes' names
    events: list[V2Event] = field(default_factory=list)

    @property
    def n_intervals(self) -> int:
        return len(np.unique(self.interval_end))

    def columns(self) -> dict[str, np.ndarray]:
        return {
            "interval_end": self.interval_end,
            "detector": self.detector,
            "score": self.score,
            "p": self.p,
            "n_window": self.n_window,
            "tier": self.tier,
        }


@dataclass(slots=True)
class V2Run:
    until: pd.Timestamp
    seconds: float
    by_issue: dict[pd.Timestamp, V2Rows]
    open_events: int  # events not closed at ``until``
    detection: Detection
    series: MarketSeries

    def record(self) -> dict[str, object]:
        """What ``live_cycles.anomalies`` records of the run."""
        return {
            "until": str(self.until),
            "issue_times": len(self.by_issue),
            "seconds": self.seconds,
            "open_events": self.open_events,
        }


def summary(event: V2Event, tz: str) -> str:
    """One facts-only sentence: tier, span (local time), categories and the lowest p."""
    start = (event.first - INTERVAL).tz_convert(tz)
    end = event.last.tz_convert(tz)
    place = tz.rsplit("/", 1)[-1].replace("_", " ")
    what = ", ".join(event.categories)
    p = f"; lowest p {_p_text(event.min_p)}" if event.min_p is not None else ""
    return f"{event.tier.capitalize()} event, {_span(start, end)} ({place} time): {what}{p}."


def closing_time(last_end: pd.Timestamp, cfg: AppConfig) -> pd.Timestamp:
    """The first issue time at which an event whose last alert ends at ``last_end`` is closed."""
    return (last_end + pd.Timedelta(minutes=cfg.anomalies.events.merge_gap_minutes)).ceil(
        ISSUE_STEP
    )


def _event(e: Event, ends: pd.DatetimeIndex, tz: str, cfg: AppConfig) -> V2Event:
    ev = V2Event(
        first=ends[e.first],
        last=ends[e.last],
        peak=ends[e.peak],
        tier=e.tier,
        detectors=tuple(e.detectors),
        min_p=e.min_p,
        categories=tuple(e.categories),
        summary="",
    )
    text = summary(ev, tz)
    banned = check_summary(text, cfg.anomalies)
    if banned:
        raise V2Refused(f"a summary uses banned phrases {banned}: {text!r}")
    return replace(ev, summary=text)


def interval_rows(det: Detection, series: MarketSeries, idx: np.ndarray, cfg: AppConfig) -> V2Rows:
    """Long-form rows of the intervals ``idx``: every detector, in code order."""
    names = detectors(cfg)
    k = len(idx)
    ends_us = series.ends.as_unit("us").asi8[idx]
    cols: dict[str, list[np.ndarray]] = {c: [] for c in ("score", "p", "n_window", "tier")}
    for name in names:
        if name in LINES:
            cols["score"].append(np.full(k, np.nan))
            cols["p"].append(np.full(k, np.nan))
            cols["n_window"].append(np.full(k, -1, np.int32))
        else:
            cols["score"].append(np.asarray(det.run.scores[name], np.float64)[idx])
            cols["p"].append(np.asarray(det.run.pvalues[name], np.float64)[idx])
            cols["n_window"].append(np.asarray(det.run.n_window[name]).astype(np.int32)[idx])
        cols["tier"].append(np.asarray(det.tiers[name]).astype(np.int16)[idx])
    # interval-major order: (interval, detector)
    d = len(names)
    order = np.arange(k * d).reshape(d, k).T.ravel()
    return V2Rows(
        interval_end=np.tile(ends_us, d)[order],
        detector=np.repeat(np.arange(d, dtype=np.int16), k)[order],
        score=np.concatenate(cols["score"])[order],
        p=np.concatenate(cols["p"])[order],
        n_window=np.concatenate(cols["n_window"])[order],
        tier=np.concatenate(cols["tier"])[order],
        names=names,
    )


def run_post_v2(
    engine: Engine,
    cfg: AppConfig,
    region_id: str,
    band: QuantileBand,
    times: pd.DatetimeIndex,
) -> V2Run:
    """v2 to ``times[-1]``, and each of ``times``' rows (consecutive issue times of P)."""
    t0 = time.perf_counter()
    until = times[-1]
    if len(times) > 1 and not np.all(np.diff(times.as_unit("ns").asi8) == ISSUE_STEP.value):
        raise V2Refused("the issue times are not consecutive")
    try:
        series = load_market_series(engine, cfg, region_id, last_end=until)
    except ValueError as exc:  # a gap in the grid, generation rows missing
        raise V2Refused(f"the market series to {until} is incomplete: {exc}") from exc
    if series.ends[-1] != until:
        raise V2Refused(f"the market series ends at {series.ends[-1]}, not at {until}")
    det = detect(
        series,
        band.issued_until(until),
        post_split(cfg),
        cfg.anomalies,
        recipe=recipe_for(cfg, VERSION),
    )
    ends, start = series.ends, live_start(cfg)
    by_issue = {}
    for t in times:
        idx = np.flatnonzero((ends > max(t - ISSUE_STEP, start)) & (ends <= t))
        by_issue[t] = interval_rows(det, series, idx, cfg)
    open_events = 0
    for e in det.events:
        closes = closing_time(ends[e.last], cfg)
        if closes in by_issue:
            by_issue[closes].events.append(_event(e, ends, series.tz, cfg))
        elif closes > until:
            open_events += 1
    return V2Run(until, round(time.perf_counter() - t0, 1), by_issue, open_events, det, series)


def v2_for(
    engine: Engine,
    cfg: AppConfig,
    region_id: str,
    quantiles_run: int | None,
    fc: CycleForecasts,
) -> tuple[V2Run, QuantileBand]:
    """v2 for the issue times of ``fc`` (consecutive, not yet published): the band is the
    holdout's, the published post band before ``fc.times[0]`` (run ``quantiles_run``), then
    ``fc``'s own quantiles and served mask (equal to what publishing them stores)."""
    holdout = holdout_band(cfg)
    first = fc.times[0]
    parts = [holdout]
    if first > live_start(cfg):
        if quantiles_run is None:
            raise V2Refused(f"issue times before {first} are published under no run")
        parts.append(stored_band(engine, cfg, quantiles_run, first, holdout))
    parts.append(_band(fc.times, fc.quantiles[LOWER], fc.quantiles[UPPER], fc.served, holdout))
    band = join_bands(parts)
    return run_post_v2(engine, cfg, region_id, band, fc.times), band


# --------------------------------------------------------------------------- the sample check


def _floats_differ(a: np.ndarray, b: np.ndarray) -> int:
    """Values whose bits differ (NaN equals NaN)."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    same = (a.view(np.uint64) == b.view(np.uint64)) | (np.isnan(a) & np.isnan(b))
    return int((~same).sum())


def _event_key(e: Event, ends: pd.DatetimeIndex) -> tuple[object, ...]:
    return (
        ends[e.first],
        ends[e.last],
        ends[e.peak],
        e.tier,
        tuple(e.detectors),
        e.min_p,
        tuple(e.categories),
    )


def closed_events(run: V2Run, at: pd.Timestamp, cfg: AppConfig) -> list[tuple[object, ...]]:
    ends = run.series.ends
    return [
        _event_key(e, ends) for e in run.detection.events if closing_time(ends[e.last], cfg) <= at
    ]


@dataclass(frozen=True, slots=True)
class CutCheck:
    """A run cut at ``issue_time`` against the once-run, over every interval up to it."""

    issue_time: str
    intervals: int
    compared: int
    differ: int
    events: int
    events_differ: int
    seconds: float

    @property
    def passed(self) -> bool:
        return self.differ == 0 and self.events_differ == 0


def check_cut(
    engine: Engine,
    cfg: AppConfig,
    region_id: str,
    band: QuantileBand,
    once: V2Run,
    t: pd.Timestamp,
) -> CutCheck:
    """v2 cut at ``t`` must equal ``once`` (a run to a later issue time) on every interval up
    to ``t``, from 2022: each calibrated detector's score, p-value and window size, every
    tier; and on the events closed at ``t`` (M4's A5 in the live setting)."""
    cut = run_post_v2(engine, cfg, region_id, band, pd.DatetimeIndex([t]))
    n = len(cut.series)
    if not once.series.ends[:n].equals(cut.series.ends):
        raise V2Refused(f"the series cut at {t} is not a prefix of the once-run's")
    a, b = once.detection, cut.detection
    values = differ = 0
    for name in recipe_for(cfg, VERSION).detectors:
        for got, want in (
            (b.run.scores[name], a.run.scores[name][:n]),
            (b.run.pvalues[name], a.run.pvalues[name][:n]),
        ):
            differ += _floats_differ(got, want)
            values += n
        differ += int((np.asarray(b.run.n_window[name]) != a.run.n_window[name][:n]).sum())
        values += n
    for name in detectors(cfg):
        differ += int((np.asarray(b.tiers[name]) != a.tiers[name][:n]).sum())
        values += n
    want_events, got_events = closed_events(once, t, cfg), closed_events(cut, t, cfg)
    events_differ = abs(len(want_events) - len(got_events)) + sum(
        x != y for x, y in zip(want_events, got_events, strict=False)
    )
    return CutCheck(str(t), n, values, differ, len(want_events), events_differ, cut.seconds)


def sample_times(times: pd.DatetimeIndex, n: int, seed: int) -> pd.DatetimeIndex:
    """The first issue time of each NEM month inside ``times`` (where D6 changes its month
    model), then a seeded random draw, ``n`` in all (fewer if ``times`` is shorter), sorted."""
    months = times.tz_convert(NEM_TZ).tz_localize(None).to_period("M")
    firsts = [times[i] for i in range(1, len(times)) if months[i] != months[i - 1]]
    rest = times.difference(pd.DatetimeIndex(firsts))
    k = max(n - len(firsts), 0)
    rng = np.random.default_rng(seed)
    drawn = rest[np.sort(rng.choice(len(rest), size=min(k, len(rest)), replace=False))]
    return pd.DatetimeIndex([*firsts, *drawn]).sort_values()[: max(n, len(firsts))]


def sample_check_v2(
    engine: Engine,
    cfg: AppConfig,
    region_id: str,
    band: QuantileBand,
    once: V2Run,
    times: pd.DatetimeIndex,
) -> dict[str, object]:
    """:func:`check_cut` at each of ``times``."""
    cuts = [check_cut(engine, cfg, region_id, band, once, t) for t in times]
    return {
        "passed": all(c.passed for c in cuts),
        "issue_times": len(cuts),
        "compared": sum(c.compared for c in cuts),
        "differ": sum(c.differ for c in cuts),
        "events": sum(c.events for c in cuts),
        "events_differ": sum(c.events_differ for c in cuts),
        "cuts": [
            {f: getattr(c, f) for f in ("issue_time", "intervals", "differ", "events", "seconds")}
            for c in cuts
        ],
    }
