"""Live v2 (M7 step 4c): when events close, what a cycle stores, the sample draw, the band."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from gridcast.anomalies.series import QuantileBand
from gridcast.config import load_config
from gridcast.live import anomalies as v2

CFG = load_config()
UTC = "UTC"


def ts(s: str) -> pd.Timestamp:
    return pd.Timestamp(s, tz=UTC)


@pytest.mark.parametrize(
    ("last", "closes"),
    [
        # The gap is 30 minutes: an alert at last + 30 min would still join the event.
        ("2026-10-03 04:00", "2026-10-03 04:30"),
        ("2026-10-03 04:05", "2026-10-03 05:00"),
        ("2026-10-03 04:25", "2026-10-03 05:00"),
        ("2026-10-03 04:30", "2026-10-03 05:00"),
    ],
)
def test_an_event_closes_once_its_gap_has_been_scored(last: str, closes: str) -> None:
    assert CFG.anomalies.events.merge_gap_minutes == 30
    assert v2.closing_time(ts(last), CFG) == ts(closes)


def test_the_summary_is_one_facts_only_sentence() -> None:
    event = v2.V2Event(
        first=ts("2026-10-03 04:35"),  # 14:30–14:40 in Melbourne (AEST until 4 Oct)
        last=ts("2026-10-03 04:40"),
        peak=ts("2026-10-03 04:40"),
        tier="severe",
        detectors=("demand_residual_short", "price_line_300"),
        min_p=0.00034,
        categories=("unexpected demand (short-term)", "high price"),
        summary="",
    )
    text = v2.summary(event, "Australia/Melbourne")
    assert text == (
        "Severe event, 14:30–14:40 Sat 3 Oct 2026 (Melbourne time): "
        "unexpected demand (short-term), high price; lowest p 3.4 × 10⁻⁴."
    )
    lines_only = v2.summary(
        v2.V2Event(
            event.first,
            event.first,
            event.first,
            "notable",
            ("price_line_300",),
            None,
            ("high price",),
            "",
        ),
        "Australia/Melbourne",
    )
    assert lines_only == "Notable event, 14:30–14:35 Sat 3 Oct 2026 (Melbourne time): high price."


def test_interval_rows_are_interval_major_with_the_lines_empty() -> None:
    names = v2.detectors(CFG)
    calibrated = [n for n in names if not n.startswith("price_line")]
    ends = pd.date_range(ts("2026-10-03 04:05"), periods=4, freq="5min")
    det = SimpleNamespace(
        run=SimpleNamespace(
            scores={n: np.arange(4.0) + 10 * k for k, n in enumerate(calibrated)},
            pvalues={n: np.full(4, 0.5) for n in calibrated},
            n_window={n: np.full(4, 8064) for n in calibrated},
        ),
        tiers={n: np.array([0, 1, 0, 2]) for n in names},
    )
    rows = v2.interval_rows(det, SimpleNamespace(ends=ends), np.array([1, 2]), CFG)  # type: ignore[arg-type]
    d = len(names)
    assert rows.names == names and len(rows.detector) == 2 * d
    assert rows.detector.tolist() == list(range(d)) * 2
    assert np.array_equal(rows.interval_end, np.repeat(ends[1:3].as_unit("us").asi8, d))
    first = rows.score[:d]
    assert first[: len(calibrated)].tolist() == [1.0 + 10 * k for k in range(len(calibrated))]
    assert np.isnan(first[len(calibrated) :]).all()
    assert rows.n_window[len(calibrated) : d].tolist() == [-1, -1]
    assert rows.tier[:d].tolist() == [1] * d and rows.tier[d:].tolist() == [0] * d
    assert rows.n_intervals == 2


def test_the_sample_takes_each_month_start_then_a_seeded_draw() -> None:
    times = pd.date_range(ts("2026-09-30 14:00"), ts("2026-12-18 15:30"), freq="30min")
    got = v2.sample_times(times, 10, 704)
    assert len(got) == 10 and got.is_monotonic_increasing and got.isin(times).all()
    assert {ts("2026-10-31 14:00"), ts("2026-11-30 14:00")} <= set(got)  # NEM month starts
    assert got.equals(v2.sample_times(times, 10, 704))
    assert not got.equals(v2.sample_times(times, 10, 705))


def _band(start: str, n: int) -> QuantileBand:
    times = pd.date_range(ts(start), periods=n, freq="30min")
    lo = np.zeros((n, 3))
    return QuantileBand(times, lo, lo + 1, np.ones((n, 3), bool))


def test_bands_join_only_without_a_gap() -> None:
    joined = v2.join_bands([_band("2026-09-30 12:00", 4), _band("2026-09-30 14:00", 2)])
    assert len(joined.issue_times) == 6
    with pytest.raises(v2.V2Refused, match="jumps"):
        v2.join_bands([_band("2026-09-30 12:00", 4), _band("2026-09-30 14:30", 2)])
