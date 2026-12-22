"""The incremental CQR driver (M7 plan §2.1 and §2.3; criteria O1, O2).

The frozen CQR is :func:`gridcast.intervals.conformal.run_conformal` on a
:func:`~gridcast.intervals.conformal.quantile_problem`: one loop over every issue time from the
start of the data, carrying calibration windows, ACI state and the per-retrain selection. A
whole rerun took 611.8 s for the three levels in step 1, more than a live cycle can spend, so
the live worker carries the stream's state forward instead (step 1's decision).

:class:`CqrDriver` restates that loop for one level as a stepper: :meth:`CqrDriver.step` takes
one issue time and returns its bounds once the first selection has happened. Every quantity
that reaches a bound or a selection is computed as the frozen loop computes it, with the frozen
functions where there is one (``known_lag``, ``conformal_rank``, ``window_steps``,
``band_index``, ``epoch_minutes``, ``alpha``, ``tod_labels``, ``_scatter_add``), on arrays of
the same shapes in the same order, so the result is the same to the bit. The loop's
diagnostics (daily statistics, clipped-bound counts) are not kept: no bound depends on them.

What the driver needs at issue time ``i`` (:class:`StepInput`):

* the level's lower and upper quantile forecasts of ``i`` (sorted QR, as stored);
* ``served``: the pairs of ``i`` whose served forecasts exist (LightGBM C and M2's three
  baselines); with the actual, they make the frozen common mask (step 3 measured the two
  masks equal on all 19.8M stored pairs of run 2 and ``holdout_main``);
* ``known_y``: for each lead ``h``, the actual of the pair ``(i − lag(h), h)``, the one whose
  target has just become known (NaN if missing or before the first issue time).

Order statistics come from a provider. :class:`FrozenOrderStats` wraps the frozen
:class:`~gridcast.intervals.rolling.RollingOrderStats`, which ranks every score up front and so
needs the whole history: it serves replays over stored inputs (the O2 run).
:class:`WindowOrderStats` reads the driver's own history, sorting each window when it is
queried: it serves live steps, whose scores arrive one issue time at a time. A k-th smallest
score is one value of the window, so both return the same floats; tests check them against each
other and against ``run_conformal``. A replay hands over to the window provider at any issue
time.

The selection instants are the frozen schedule (M2's quarterly retrains from
``intervals.first_issue``), and may extend past the last issue time: an outcome counts towards
the first retrain at or after its target, as in the frozen loop, which drops outcomes only
because its schedule ends with its data.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

from gridcast.intervals.conformal import (
    BETA_MAX,
    TAILS,
    CandidateGrid,
    ConformalProblem,
    Selection,
    _scatter_add,
    band_index,
    band_label,
    conformal_rank,
    epoch_minutes,
    known_lag,
    tod_labels,
    window_steps,
)
from gridcast.intervals.rolling import RollingOrderStats
from gridcast.intervals.scores import alpha

LO, HI = 0, 1  # score matrices of a CQR level: q̂_lo − y and y − q̂_hi (quantile_problem's order)
STATE_VERSION = 1


@dataclass(frozen=True, slots=True)
class CqrSetup:
    """The fixed settings of one level's stream (from the frozen interval config)."""

    level: int
    grid: CandidateGrid
    bands: tuple[tuple[int, int], ...]
    selection_weeks: float
    issue_every_steps: int
    latency_steps: int
    n_leads: int
    tz: str
    tod_block_starts: tuple[int, ...]
    step_minutes: int = 5

    @property
    def issue_minutes(self) -> int:
        return self.issue_every_steps * self.step_minutes

    def lag(self) -> np.ndarray:
        return known_lag(np.arange(1, self.n_leads + 1), self.issue_every_steps, self.latency_steps)

    def windows(self) -> list[int]:
        return [window_steps(w, self.issue_minutes) for w in self.grid.window_weeks]

    def history_rows(self) -> int:
        """Rows the window provider reads back: the longest window behind the longest lag."""
        return max(self.windows()) + int(self.lag().max()) + 1

    def tod(self, time: pd.Timestamp) -> np.ndarray:
        """``lead_tod`` group of each lead's target for the issue time ``time`` (frozen labels)."""
        labels, _ = tod_labels(
            pd.DatetimeIndex([time]),
            self.n_leads,
            self.issue_every_steps,
            self.tz,
            self.tod_block_starts,
            self.step_minutes,
        )
        return labels[0]

    def n_groups(self, grouping: str) -> int:
        return 1 if grouping == "lead" else len(self.tod_block_starts)


@dataclass(frozen=True, slots=True)
class StepInput:
    """One issue time's inputs (see the module docstring)."""

    time: pd.Timestamp
    q_lo: np.ndarray  # (H,) the level's lower quantile forecast, as stored
    q_hi: np.ndarray  # (H,)
    served: np.ndarray  # (H,) bool: the served forecasts of (i, h) exist
    known_y: np.ndarray  # (H,) float64: actual of (i − lag(h), h); NaN if missing or unknown


class OrderStats(Protocol):
    def advance(self, i: int) -> None: ...

    def counts(self, si: int, gi: int, labels: np.ndarray) -> np.ndarray: ...

    def kth(self, si: int, gi: int, k: np.ndarray, labels: np.ndarray) -> np.ndarray: ...


class FrozenOrderStats:
    """The frozen engines over a whole known problem (one per score matrix and grouping)."""

    def __init__(self, problem: ConformalProblem, setup: CqrSetup) -> None:
        lag = setup.lag()
        windows = setup.windows()
        self.engines: dict[tuple[int, int], RollingOrderStats] = {}
        for gi, gname in enumerate(setup.grid.groupings):
            labels, n_groups = problem.groups[gname]
            for si, scores in enumerate(problem.scores):
                self.engines[(si, gi)] = RollingOrderStats(
                    scores, problem.valid, labels, n_groups, lag, windows
                )
        self.n = problem.shape[0]

    def advance(self, i: int) -> None:
        if i < self.n:
            for eng in self.engines.values():
                eng.advance(i)

    def counts(self, si: int, gi: int, labels: np.ndarray) -> np.ndarray:
        return self.engines[(si, gi)].counts(labels)

    def kth(self, si: int, gi: int, k: np.ndarray, labels: np.ndarray) -> np.ndarray:
        return self.engines[(si, gi)].kth(k, labels)


@dataclass(slots=True)
class History:
    """The last ``rows`` issue times, in a ring indexed by issue position modulo ``rows``.

    A pair's score, validity and group are set when its target becomes known; until then it is
    not valid. Quantiles and the served mask are kept until then.
    """

    rows: int
    n_leads: int
    n_groupings: int
    q_lo: np.ndarray = field(init=False)
    q_hi: np.ndarray = field(init=False)
    served: np.ndarray = field(init=False)
    valid: np.ndarray = field(init=False)
    scores: np.ndarray = field(init=False)  # (2, rows, H) float64
    groups: np.ndarray = field(init=False)  # (G, rows, H) int16

    def __post_init__(self) -> None:
        r, h = self.rows, self.n_leads
        self.q_lo = np.full((r, h), np.nan)
        self.q_hi = np.full((r, h), np.nan)
        self.served = np.zeros((r, h), dtype=bool)
        self.valid = np.zeros((r, h), dtype=bool)
        self.scores = np.full((2, r, h), np.nan)
        self.groups = np.zeros((self.n_groupings, r, h), dtype=np.int16)


class WindowOrderStats:
    """Order statistics read from the driver's :class:`History` (live steps).

    The window of ``(i, h)`` holds the valid pairs ``(j, h)`` with
    ``i − lag(h) − window < j ≤ i − lag(h)`` and ``j ≥ 0`` that share the queried group
    (``RollingOrderStats``'s definition). Each window is sorted once per issue time.
    """

    def __init__(self, driver: CqrDriver) -> None:
        self.d = driver
        self._cache: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]] = {}
        self._at = -1

    def advance(self, i: int) -> None:  # the history is kept by the driver itself
        return None

    def _window(
        self, si: int, gi: int, wi: int, labels: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        d = self.d
        if self._at != d.i:
            self._cache.clear()
            self._at = d.i
        key = (si, gi, wi)
        if key in self._cache:
            return self._cache[key]
        hist = d.history
        w = d.windows[wi]
        top = d.i - d.lag  # (H,) newest pair of each lead's window
        j = top[None, :] - np.arange(w)[:, None]  # (w, H)
        ok = j >= 0
        if np.any(ok & (j <= d.i - hist.rows)):
            raise RuntimeError("the history does not reach back over the longest window")
        row = j % hist.rows
        cols = d.leads[None, :]
        mask = ok & hist.valid[row, cols] & (hist.groups[gi][row, cols] == labels[None, :])
        vals = np.where(mask, hist.scores[si][row, cols], np.inf)
        out = (np.sort(vals, axis=0), mask.sum(axis=0).astype(np.int64))
        self._cache[key] = out
        return out

    def counts(self, si: int, gi: int, labels: np.ndarray) -> np.ndarray:
        return np.stack([self._window(si, gi, wi, labels)[1] for wi in range(len(self.d.windows))])

    def kth(self, si: int, gi: int, k: np.ndarray, labels: np.ndarray) -> np.ndarray:
        out = np.full(k.shape, np.nan)
        for wi, w in enumerate(self.d.windows):
            ordered, count = self._window(si, gi, wi, labels)
            kk = k[wi].astype(np.int64)  # (Q, H)
            good = (kk >= 1) & (kk <= count[None, :])
            pos = np.clip(kk - 1, 0, w - 1).T  # (H, Q)
            picked = np.take_along_axis(ordered.T, pos, axis=1).T  # (Q, H)
            out[wi] = np.where(good, picked, np.nan)
        return out


class CqrDriver:
    """One CQR level's stream, one issue time per :meth:`step` (the frozen loop, restated)."""

    def __init__(
        self,
        setup: CqrSetup,
        first_time: pd.Timestamp,
        retrains: Sequence[pd.Timestamp],
    ) -> None:
        self.setup = setup
        self.first_time = pd.Timestamp(first_time)
        self.lag = setup.lag()
        self.windows = setup.windows()
        self.leads = np.arange(setup.n_leads)
        self.band_of = band_index(list(setup.bands), setup.n_leads)
        self.n_b = len(setup.bands)
        self.candidates = setup.grid.candidates()
        n_w, n_g, n_gam = setup.grid.shape
        self.stream_shape = (n_w, n_g, n_gam, 1)
        self.n_streams = n_w * n_g * n_gam
        self.alphas = np.array([alpha(setup.level)])
        self.beta_star = self.alphas / 2
        self.gam = np.asarray(setup.grid.gammas, dtype=np.float64)[None, None, None, :, None]
        self.span = round(setup.selection_weeks * 7 * 1440)
        self.ring_len = int(self.lag.max()) + 1
        self.first_minute = int(epoch_minutes([self.first_time])[0])

        self.r_min = np.zeros(0, np.int64)
        self.acc_sum = np.zeros((0, *self.stream_shape))
        self.acc_cnt = np.zeros((0, *self.stream_shape))
        self.extend_retrains(retrains)
        warm = self.first_minute + (max(self.windows) + int(self.lag.max())) * setup.issue_minutes
        if self.r_min[0] - self.span < warm:
            raise ValueError("the first selection slice starts before the longest window is full")

        H = setup.n_leads
        self.beta = np.broadcast_to(
            self.beta_star[None, None, None, None, :, None], (H, n_w, n_g, n_gam, 1, 2)
        ).copy()
        self.ring = np.full((self.ring_len, H, n_w, n_g, n_gam, 1, 2), np.nan)
        self.history = History(setup.history_rows(), H, n_g)
        self.chosen: np.ndarray | None = None
        self.selections: list[Selection] = []
        self.crossed = 0
        self.i = -1  # the last issue position stepped
        self.stats: OrderStats = WindowOrderStats(self)

    # ------------------------------------------------------------------ schedule

    def extend_retrains(self, retrains: Sequence[pd.Timestamp]) -> None:
        """Add selection instants after the known ones (each must be an issue time)."""
        new = np.sort(epoch_minutes(list(retrains))) if len(retrains) else np.zeros(0, np.int64)
        new = new[new > (self.r_min[-1] if self.r_min.size else -(2**62))]
        if np.any((new - self.first_minute) % self.setup.issue_minutes != 0):
            raise ValueError("every retrain must be an issue time of the grid")
        if new.size == 0 and self.r_min.size == 0:
            raise ValueError("need at least one selection instant")
        self.r_min = np.concatenate([self.r_min, new])
        pad = np.zeros((len(new) * self.n_b, *self.stream_shape))
        self.acc_sum = np.concatenate([self.acc_sum, pad])
        self.acc_cnt = np.concatenate([self.acc_cnt, pad.copy()])

    def minute_of(self, i: int | np.ndarray) -> np.ndarray:
        return self.first_minute + np.asarray(i, dtype=np.int64) * self.setup.issue_minutes

    def use(self, stats: OrderStats) -> None:
        self.stats = stats

    # ------------------------------------------------------------------ one issue time

    def step(self, inp: StepInput) -> tuple[np.ndarray, np.ndarray] | None:
        """Advance to the next issue time; its (lower, upper) bounds, or None before the first
        selection. Bounds are float32, as the frozen run outputs them."""
        s = self.setup
        i = self.i + 1
        t_i = int(self.minute_of(i))
        if int(epoch_minutes([inp.time])[0]) != t_i:
            raise ValueError(f"step {i} expects issue time {pd.Timestamp(t_i, unit='m', tz='UTC')}")
        H = s.n_leads
        hist = self.history
        row = i % hist.rows
        hist.q_lo[row] = inp.q_lo
        hist.q_hi[row] = inp.q_hi
        hist.served[row] = inp.served
        hist.valid[row] = False
        hist.scores[:, row] = np.nan
        for gi, gname in enumerate(s.grid.groupings):
            hist.groups[gi, row] = 0 if gname == "lead" else s.tod(inp.time)
        self.i = i

        # ---- the pairs whose target becomes known now: (j, h), j = i − lag(h)
        j = i - self.lag
        ok = j >= 0
        if ok.any():
            hh, jj = self.leads[ok], j[ok]
            r_j = jj % hist.rows
            yk_flat = np.asarray(inp.known_y, dtype=np.float64)[ok]
            lo_q, hi_q = hist.q_lo[r_j, hh], hist.q_hi[r_j, hh]
            valid = hist.served[r_j, hh] & np.isfinite(yk_flat)
            if np.any(valid & ~(np.isfinite(lo_q) & np.isfinite(hi_q))):
                raise ValueError("a valid pair has a missing quantile")
            hist.valid[r_j, hh] = valid
            hist.scores[LO, r_j, hh] = np.where(valid, lo_q - yk_flat, np.nan)
            hist.scores[HI, r_j, hh] = np.where(valid, yk_flat - hi_q, np.nan)
        self.stats.advance(i)

        if ok.any():
            past = self.ring[jj % self.ring_len, hh]  # (E, W, G, Γ, 1, 2)
            lo, hi = past[..., 0], past[..., 1]
            yk = yk_flat[:, None, None, None, None]
            has = np.isfinite(lo) & np.isfinite(hi) & valid[:, None, None, None, None]
            below = has & (yk < lo)
            above = has & (yk > hi)
            step = np.where(has, self.gam, 0.0)
            self.beta[hh, ..., 0] += step * (self.beta_star - below)
            self.beta[hh, ..., 1] += step * (self.beta_star - above)
            np.clip(self.beta, 0.0, BETA_MAX, out=self.beta)
            with np.errstate(invalid="ignore"):
                width = np.where(has, hi - lo, 0.0)
                score = np.where(
                    has,
                    width
                    + (2 / self.alphas) * (np.maximum(lo - yk, 0.0) + np.maximum(yk - hi, 0.0)),
                    0.0,
                )
            target = self.minute_of(jj) + s.step_minutes * (hh + 1)
            r = np.searchsorted(self.r_min, target, side="left")
            inc = r < len(self.r_min)
            inc[inc] &= self.minute_of(jj[inc]) >= self.r_min[r[inc]] - self.span
            if inc.any():
                keys = r[inc] * self.n_b + self.band_of[hh[inc]]
                _scatter_add(self.acc_sum, keys, score[inc])
                _scatter_add(self.acc_cnt, keys, has[inc].astype(np.float64))

        # ---- selection at a retrain
        at = np.flatnonzero(self.r_min == t_i)
        if at.size:
            self._select(int(at[0]), t_i)

        # ---- every candidate's bounds at i
        n_w, n_g, n_gam, _ = self.stream_shape
        bounds = np.empty((H, n_w, n_g, n_gam, 1, 2))
        base = {LO: hist.q_lo[row].astype(np.float64), HI: hist.q_hi[row].astype(np.float64)}
        for gi in range(n_g):
            labels = hist.groups[gi, row]
            for si, ti in ((LO, 0), (HI, 1)):
                count = self.stats.counts(si, gi, labels)[:, None, :]  # (W, 1, H)
                b_now = self.beta[:, :, gi, :, 0, ti].transpose(1, 2, 0)  # (W, Γ, H)
                k, _ = conformal_rank(count, b_now)
                v = self.stats.kth(si, gi, k, labels)  # (W, Γ, H)
                sign = 1.0 if ti == 1 else -1.0
                bounds[:, :, gi, :, 0, ti] = base[si][:, None, None] + sign * v.transpose(2, 0, 1)
        self.ring[i % self.ring_len] = bounds

        if self.chosen is None:
            return None
        lower = np.empty(H, np.float32)
        upper = np.empty(H, np.float32)
        for b in range(self.n_b):
            w, g, gm = np.unravel_index(self.chosen[0, b], (n_w, n_g, n_gam))
            cols = self.band_of == b
            lo_b = bounds[cols, w, g, gm, 0, 0]
            hi_b = bounds[cols, w, g, gm, 0, 1]
            cross = lo_b > hi_b
            if cross.any():
                self.crossed += int(cross.sum())
                mid = (lo_b + hi_b) / 2
                lo_b = np.where(cross, mid, lo_b)
                hi_b = np.where(cross, mid, hi_b)
            lower[cols] = lo_b
            upper[cols] = hi_b
        return lower, upper

    def _select(self, r: int, t_i: int) -> None:
        when = pd.Timestamp(t_i, unit="m", tz="UTC")
        chosen = np.empty((1, self.n_b), dtype=np.int64)
        for b in range(self.n_b):
            cnt = self.acc_cnt[r * self.n_b + b].reshape(self.n_streams, 1)
            tot = self.acc_sum[r * self.n_b + b].reshape(self.n_streams, 1)
            c = cnt[:, 0]
            eligible = (c == c.max()) & (c > 0)
            if not eligible.any():
                raise ValueError(f"no pairs to select on at {when}")
            with np.errstate(invalid="ignore", divide="ignore"):
                mean = np.where(eligible, tot[:, 0] / c, np.nan)
            best = int(np.nanargmin(mean))
            chosen[0, b] = best
            self.selections.append(
                Selection(
                    retrain=when.isoformat(),
                    level=self.setup.level,
                    band=band_label(self.setup.bands[b]),
                    chosen=self.candidates[best].key,
                    n_pairs=int(c.max()),
                    scores={cand.key: float(mean[k]) for k, cand in enumerate(self.candidates)},
                )
            )
        self.chosen = chosen

    # ------------------------------------------------------------------ state

    def save(self, path: Path) -> None:
        """The whole state, to resume with :meth:`load` (one ``.npz`` file)."""
        h = self.history
        np.savez_compressed(
            path,
            version=np.array(STATE_VERSION),
            i=np.array(self.i),
            first_minute=np.array(self.first_minute),
            level=np.array(self.setup.level),
            r_min=self.r_min,
            acc_sum=self.acc_sum,
            acc_cnt=self.acc_cnt,
            beta=self.beta,
            ring=self.ring,
            chosen=self.chosen if self.chosen is not None else np.zeros((0, self.n_b), np.int64),
            crossed=np.array(self.crossed),
            q_lo=h.q_lo,
            q_hi=h.q_hi,
            served=h.served,
            valid=h.valid,
            scores=h.scores,
            groups=h.groups,
        )

    @classmethod
    def load(cls, path: Path, setup: CqrSetup) -> CqrDriver:
        """A driver resumed from :meth:`save`'s file (selections are not kept in the file)."""
        with np.load(path) as z:
            if int(z["version"]) != STATE_VERSION or int(z["level"]) != setup.level:
                raise ValueError(
                    f"{path}: not a level-{setup.level} state of version {STATE_VERSION}"
                )
            first = pd.Timestamp(int(z["first_minute"]), unit="m", tz="UTC")
            r_min = z["r_min"]
            d = cls(setup, first, [pd.Timestamp(int(m), unit="m", tz="UTC") for m in r_min])
            d.acc_sum[...] = z["acc_sum"]
            d.acc_cnt[...] = z["acc_cnt"]
            d.beta[...] = z["beta"]
            d.ring[...] = z["ring"]
            d.chosen = z["chosen"].copy() if z["chosen"].size else None
            d.crossed = int(z["crossed"])
            d.i = int(z["i"])
            h = d.history
            for name in ("q_lo", "q_hi", "served", "valid", "scores", "groups"):
                getattr(h, name)[...] = z[name]
        return d

    @property
    def time(self) -> pd.Timestamp:
        """The last issue time stepped."""
        return pd.Timestamp(int(self.minute_of(self.i)), unit="m", tz="UTC")


__all__ = [
    "TAILS",
    "CqrDriver",
    "CqrSetup",
    "FrozenOrderStats",
    "StepInput",
    "WindowOrderStats",
]
