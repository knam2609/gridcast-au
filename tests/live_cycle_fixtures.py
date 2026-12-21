"""Stand-ins for the live cycle's tests: forecasts and CQR drivers without models."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from gridcast.live.cqr import StepInput
from gridcast.live.forecast import CycleForecasts

KEYS = ("q025", "q100", "q250", "q750", "q900", "q975")
H = 6


def forecasts(start: str, n: int, missing: tuple[int, int] | None = None) -> CycleForecasts:
    """``n`` issue times from ``start``; ``missing`` = (issue, lead) with no C forecast."""
    times = pd.date_range(pd.Timestamp(start, tz="UTC"), periods=n, freq="30min")
    base = 5000 + np.arange(n * H, dtype=np.float32).reshape(n, H)
    point = base.copy()
    quantiles = {k: base + np.float32(10 * (j - 2.5)) for j, k in enumerate(KEYS)}
    if missing is not None:
        point[missing] = np.nan
    served = np.isfinite(point)
    price = {
        "price_persistence": np.full((n, H), 80.5, np.float32),
        "price_median_profile": np.full((n, H), 95.25, np.float32),
    }
    known = np.full((n, H), 5000.0)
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
