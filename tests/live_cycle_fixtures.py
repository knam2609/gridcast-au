"""Stand-ins for the live cycle's tests: forecasts and CQR drivers without models."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from gridcast.live.anomalies import V2Event, V2Rows
from gridcast.live.cqr import StepInput
from gridcast.live.forecast import CycleForecasts

KEYS = ("q025", "q100", "q250", "q750", "q900", "q975")
H = 6


def forecasts(
    start: str, n: int, missing: tuple[int, int] | None = None, h: int = H
) -> CycleForecasts:
    """``n`` issue times from ``start``, ``h`` leads each; ``missing`` = (issue, lead) with no
    C forecast."""
    times = pd.date_range(pd.Timestamp(start, tz="UTC"), periods=n, freq="30min")
    base = 5000 + np.arange(n * h, dtype=np.float32).reshape(n, h)
    point = base.copy()
    quantiles = {k: base + np.float32(10 * (j - 2.5)) for j, k in enumerate(KEYS)}
    if missing is not None:
        point[missing] = np.nan
    served = np.isfinite(point)
    price = {
        "price_persistence": np.full((n, h), 80.5, np.float32),
        "price_median_profile": np.full((n, h), 95.25, np.float32),
    }
    known = np.full((n, h), 5000.0)
    return CycleForecasts(times, ["2026-08-01"] * n, point, quantiles, served, price, known)


class FakeDriver:
    """Steps like a CQR driver: bounds = the level's quantiles widened by the level."""

    def __init__(self, level: int, time: pd.Timestamp) -> None:
        self.level = level
        self.i = 0
        self._time = time
        self.selections: list[object] = []

    @property
    def time(self) -> pd.Timestamp:
        return self._time

    def step(self, inp: StepInput) -> tuple[np.ndarray, np.ndarray]:
        self._time = inp.time
        self.i += 1
        w = np.float32(self.level / 10)
        lo = np.where(inp.served, inp.q_lo.astype(np.float32) - w, np.nan).astype(np.float32)
        hi = np.where(inp.served, inp.q_hi.astype(np.float32) + w, np.nan).astype(np.float32)
        return lo, hi

    def save(self, path: Path) -> None:
        path.write_bytes(f"level {self.level} at {self._time}".encode())


V2_NAMES = (
    "demand_level",
    "demand_residual_short",
    "demand_residual_dayahead",
    "price_level",
    "price_volatility",
    "robust_distance",
    "price_line_300",
    "price_line_5000",
)


def v2_rows(times: pd.DatetimeIndex, event_at: int | None = None) -> dict[pd.Timestamp, V2Rows]:
    """Each issue time's v2 rows: its six intervals × eight detectors (the lines without score
    or p; demand_level without a p-value at the first interval), and at ``event_at`` one
    closed event, alerted by demand_level."""
    out = {}
    d = len(V2_NAMES)
    for k, t in enumerate(times):
        ends = pd.date_range(t - pd.Timedelta(minutes=25), t, freq="5min")
        n = len(ends)
        score = np.tile(np.linspace(0.1, 2.0, d), n) + k
        p = np.tile(np.linspace(0.002, 0.9, d), n)
        n_window = np.full(n * d, 8064, np.int32)
        tier = np.zeros(n * d, np.int16)
        lines = np.tile(np.arange(d) >= d - 2, n)
        score[lines], p[lines], n_window[lines] = np.nan, np.nan, -1
        p[0], n_window[0] = np.nan, -1  # demand_level, first interval: no p-value
        events = []
        if event_at == k:
            tier[2 * d] = 1  # demand_level alerts at the third interval
            p[2 * d] = 0.005
            first = ends[2]
            events.append(
                V2Event(
                    first=first,
                    last=first,
                    peak=first,
                    tier="notable",
                    detectors=("demand_level",),
                    min_p=0.005,
                    categories=("unusual demand",),
                    summary="Notable event, test (Melbourne time): unusual demand; lowest p 0.005.",
                )
            )
        out[t] = V2Rows(
            interval_end=np.repeat(ends.as_unit("us").asi8, d),
            detector=np.tile(np.arange(d, dtype=np.int16), n),
            score=score,
            p=p,
            n_window=n_window,
            tier=tier,
            names=V2_NAMES,
            events=events,
        )
    return out


V2_RUN = {"until": "2026-09-30 15:00:00+00:00", "issue_times": 0, "seconds": 0.0, "open_events": 0}
