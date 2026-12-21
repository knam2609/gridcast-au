"""The live cycle's forecast helpers (M7 step 4b): no database, no model files."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from gridcast.forecasting.origins import ForecastSetup, build_context
from gridcast.intervals.conformal import known_lag
from gridcast.live.forecast import (
    ForecastRefused,
    ModelStore,
    RetrainModels,
    band_of,
    known_actuals,
    padded_market,
    positions,
)
from gridcast.models.baselines import default_baselines
from gridcast.timeutils import INTERVAL
from tests.forecast_fixtures import MEL, calendar

SETUP = ForecastSetup()


def _market(start: str = "2026-09-01 00:05", days: int = 10) -> pd.DataFrame:
    ends = pd.date_range(pd.Timestamp(start, tz="UTC"), periods=days * 288, freq=INTERVAL)
    y = np.arange(len(ends), dtype=np.float64)
    return pd.DataFrame(
        {
            "interval_end": ends,
            "total_demand_mw": y,
            "rrp_aud_mwh": -y,
            "apc_flag_bits": np.zeros(len(ends), dtype=np.int16),
            "market_suspended_flag": np.zeros(len(ends), dtype=np.int16),
            "price_flag": np.zeros(len(ends), dtype=bool),
        }
    )


def test_band_of() -> None:
    assert band_of("h001-006") == (1, 6)
    assert band_of("h145-288") == (145, 288)


def test_padding_puts_the_targets_on_the_grid_and_changes_nothing_before() -> None:
    market = _market()
    last = market["interval_end"].max()
    until = last + pd.Timedelta(hours=24)
    padded = padded_market(market, until)
    assert len(padded) == len(market) + 1
    plain = build_context(market, "total_demand_mw", MEL, calendar())
    ctx = build_context(padded, "total_demand_mw", MEL, calendar())
    n = len(plain.times)
    assert ctx.times[-1] == until and len(ctx.times) == n + 288
    assert ctx.times[:n].equals(plain.times)
    assert np.array_equal(ctx.y[:n], plain.y)
    assert np.isnan(ctx.y[n:]).all()
    # The targets' calendar is the calendar's, as if the rows were stored.
    full = build_context(
        _market(days=11), "total_demand_mw", MEL, calendar()
    )  # one more day of real rows
    assert np.array_equal(ctx.local_day, full.local_day)
    assert np.array_equal(ctx.day_type, full.day_type)
    assert np.array_equal(ctx.slot, full.slot)
    assert not ctx.frame["price_flag"].iloc[n:].any()
    # Nothing to pad: the frame is returned as it is.
    assert padded_market(market, last) is market


def test_baselines_of_the_newest_issue_time_read_only_the_past() -> None:
    market = _market()
    last = market["interval_end"].max()
    issue = last.floor("30min")
    ctx = build_context(
        padded_market(market[market["interval_end"] <= issue], issue + pd.Timedelta(hours=24)),
        "total_demand_mw",
        MEL,
        calendar(),
    )
    full = build_context(market, "total_demand_mw", MEL, calendar())
    pos = positions(ctx, pd.DatetimeIndex([issue - pd.Timedelta(hours=24)]))
    pos_full = positions(full, pd.DatetimeIndex([issue - pd.Timedelta(hours=24)]))
    for model in default_baselines("demand"):
        a = model.predict(ctx, pos, SETUP)
        b = model.predict(full, pos_full, SETUP)
        assert np.array_equal(a, b, equal_nan=True), model.name
    # The newest issue time itself has a full row of forecasts.
    newest = positions(ctx, pd.DatetimeIndex([issue]))
    for model in default_baselines("demand"):
        assert np.isfinite(model.predict(ctx, newest, SETUP)).all(), model.name


def test_positions_refuse_a_time_off_the_grid() -> None:
    ctx = build_context(_market(), "total_demand_mw", MEL, calendar())
    with pytest.raises(ForecastRefused):
        positions(ctx, pd.DatetimeIndex([pd.Timestamp("2030-01-01", tz="UTC")]))


def test_known_actuals_follow_the_driver_lag() -> None:
    ctx = build_context(_market(), "total_demand_mw", MEL, calendar())
    pos = np.array([288 * 3, 288 * 3 + 6])
    got = known_actuals(ctx, SETUP, pos)
    leads = np.arange(1, SETUP.horizon_steps + 1)
    lag = known_lag(leads, SETUP.issue_every_steps, SETUP.latency_steps)
    for r, p in enumerate(pos):
        # Pair (i − lag(h), h) targets position p − 6·lag(h) + h; y equals the position here.
        assert np.array_equal(got[r], (p - 6 * lag + leads).astype(np.float64))
        # Every such target ended at or before the issue time.
        assert ((p - 6 * lag + leads) <= p).all()
    # The values are float32-rounded (as M2's stored actuals), widened to float64.
    odd = build_context(
        _market().assign(total_demand_mw=lambda f: f["total_demand_mw"] + 0.1),
        "total_demand_mw",
        MEL,
        calendar(),
    )
    k = known_actuals(odd, SETUP, pos)
    assert k.dtype == np.float64
    assert np.array_equal(k, k.astype(np.float32).astype(np.float64))
    assert not np.array_equal(k[0], got[0] + 0.1)  # the double-precision values are not used
    # At the series' first position only the targets ending there exist (h a multiple of 6).
    early = known_actuals(ctx, SETUP, np.array([0]))
    assert np.array_equal(np.isfinite(early[0]), leads % 6 == 0)


def _row(label: str) -> tuple[dict, dict]:  # type: ignore[type-arg]
    return ({"config": {"retrain": label}}, {"config": {"retrain": label}})


def test_the_newest_stored_retrain_at_or_before_each_issue_time_serves_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded: list[str] = []

    def fake_load(cfg, point_row, qr_row):  # type: ignore[no-untyped-def]
        label = point_row["config"]["retrain"]
        loaded.append(label)
        return RetrainModels(label, pd.Timestamp(label, tz="UTC"), None, {}, (), (0, 0))  # type: ignore[arg-type]

    monkeypatch.setattr("gridcast.live.forecast.load_retrain", fake_load)
    store = ModelStore(None)  # type: ignore[arg-type]
    rows = [_row("2026-08-01"), _row("2026-11-01")]
    # NEM midnight of 1 Nov is 31 Oct 14:00 UTC.
    times = pd.DatetimeIndex(["2026-10-31 13:30", "2026-10-31 14:00", "2026-12-01 00:00"], tz="UTC")
    served = store.serving(rows, times)
    assert [m.label for m in served] == ["2026-08-01", "2026-11-01", "2026-11-01"]
    assert loaded == ["2026-08-01", "2026-11-01"]  # each loaded once
    store.serving(rows, times)
    assert loaded == ["2026-08-01", "2026-11-01"]
    # A retrain not yet stored: the previous one keeps serving.
    assert [m.label for m in store.serving(rows[:1], times)] == ["2026-08-01"] * 3
    with pytest.raises(ForecastRefused):
        store.serving(rows, pd.DatetimeIndex(["2026-07-31 13:30"], tz="UTC"))
    # A catch-up serves each published issue time with the retrain it recorded.
    assert [m.label for m in store.by_label(rows, ["2026-08-01", "2026-11-01"])] == [
        "2026-08-01",
        "2026-11-01",
    ]
    with pytest.raises(ForecastRefused, match="2027-02-01 retrain is not stored"):
        store.by_label(rows, ["2027-02-01"])
