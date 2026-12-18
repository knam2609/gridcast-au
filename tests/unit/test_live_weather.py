"""M7 step 2: the weather layer's pure parts, and the run split (plan §1, "Decided in step 2")."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from gridcast.config import WEATHER_VARIABLES, load_config
from gridcast.features.weather import SOURCES, WeatherInputs, select_forecast
from gridcast.ingestion.open_meteo import OpenMeteoResponse
from gridcast.live.layers import first_issue_time, split_run_init
from gridcast.live.weather import (
    backfill_runs,
    complete_run,
    gfs_request,
    parse_meta,
    parse_runs,
    run_grid,
)
from tests.open_meteo_fixtures import fake_payload

UTC = "UTC"
H = pd.Timedelta(hours=1)


def test_split_gives_every_issue_time_its_own_rule() -> None:
    """Features from the stored layers (M2's 6 h before the split run, 8 h from it on) equal,
    for every issue time before P, those of M2's rule everywhere, and for every issue time of
    P, those of the backfill's rule everywhere."""
    cfg = load_config()
    split = split_run_init(cfg)
    p_start = first_issue_time(cfg)
    times = pd.date_range("2026-09-27 00:05", "2026-10-03 00:00", freq="5min", tz=UTC)
    hours = pd.date_range("2026-09-26 00:00", "2026-10-03 01:00", freq="1h", tz=UTC)
    weights = {"melbourne": 0.7, "geelong": 0.3}
    rows = []
    for site, bump in (("melbourne", 0.0), ("geelong", 0.5)):
        for k in (1, 2):
            run = (hours - pd.Timedelta(hours=24 * k)).floor("6h")
            # values that tell runs apart, so a wrong selection changes the features
            base = (run - run.min()) / H + 0.25 * k + bump
            frame = pd.DataFrame({"site_id": site, "offset_days": k, "valid_time": hours})
            frame["run_init"] = run
            for i, var in enumerate(WEATHER_VARIABLES):
                frame[var] = np.asarray(base, dtype="float64") % 50 + i
            rows.append(frame)
    hourly = pd.concat(rows, ignore_index=True)
    kinds = {name: v.kind for name, v in cfg.weather.variables.items()}

    def inputs(available_at: pd.Series) -> WeatherInputs:
        return WeatherInputs.from_hourly(
            times, weights, kinds, "melbourne", forecasts=hourly.assign(available_at=available_at)
        )

    m2 = hourly["run_init"] + 6 * H
    backfill = hourly["run_init"] + 8 * H
    stored = m2.where(hourly["run_init"] < split, backfill)
    layers, rule6, rule8 = inputs(stored), inputs(m2), inputs(backfill)

    origins = times[(times.minute % 30 == 0) & (times >= times[0] + pd.Timedelta(days=1))]
    origins = origins[origins <= times[-1] - pd.Timedelta(days=1)]
    before, after = 0, 0
    for o in origins:
        o_pos = np.full(288, times.get_loc(o))
        t_pos = o_pos + np.arange(1, 289)
        got, got_k = select_forecast(layers, list(SOURCES), o_pos, t_pos)
        ref = rule6 if o < p_start else rule8
        want, want_k = select_forecast(ref, list(SOURCES), o_pos, t_pos)
        np.testing.assert_array_equal(got_k, want_k)
        for name in SOURCES:
            np.testing.assert_array_equal(got[name], want[name])
        before += o < p_start
        after += o >= p_start
    assert before > 48 and after > 48
    # the check has teeth: across the split the two rules really select differently
    o_pos = np.full(288, times.get_loc(p_start + 5 * H))  # the 12Z run: 18:00 vs 20:00
    t_pos = o_pos + np.arange(1, 289)
    assert (select_forecast(rule6, ["temp_weighted"], o_pos, t_pos)[1]
            != select_forecast(rule8, ["temp_weighted"], o_pos, t_pos)[1]).any()  # fmt: skip


def test_run_grid() -> None:
    cfg = load_config()
    run = pd.Timestamp("2026-10-01 06:00", tz=UTC)
    grid = run_grid(cfg, [run])
    assert len(grid) == 5 * 2 * 6
    for k in (1, 2):
        valid = grid.loc[grid["offset_days"] == k, "valid_time"]
        assert valid.min() == run + pd.Timedelta(hours=24 * k)
        assert valid.max() == run + pd.Timedelta(hours=24 * k + 5)
    # previous_dayK at valid hour t comes from floor_6h(t - 24 K h): the grid's own run
    lead = pd.to_timedelta(grid["offset_days"].astype("int64") * 24, unit="h")
    assert ((grid["valid_time"] - lead).dt.floor("6h") == grid["run_init"]).all()


def test_gfs_request_covers_the_runs_valid_hours() -> None:
    cfg = load_config()
    runs = [pd.Timestamp("2026-10-01 18:00", tz=UTC), pd.Timestamp("2026-10-02 00:00", tz=UTC)]
    req = gfs_request(cfg, "melbourne", runs)
    assert (req.start_date, req.end_date) == (dt.date(2026, 10, 2), dt.date(2026, 10, 4))
    assert req.api == "previous_runs"
    assert "temperature_2m_previous_day2" in req.hourly


def test_parse_runs_keeps_only_the_runs_keys() -> None:
    cfg = load_config()
    run = pd.Timestamp("2026-10-01 06:00", tz=UTC)
    req = gfs_request(cfg, "geelong", [run])
    payload = fake_payload(req.params())
    # one key all-missing: kept, with NaN values (a refetch logs it)
    t = run + pd.Timedelta(hours=25)
    idx = payload["hourly"]["time"].index(t.strftime("%Y-%m-%dT%H:%M"))
    for var in WEATHER_VARIABLES:
        payload["hourly"][f"{var}_previous_day1"][idx] = None
    rows = parse_runs(cfg, OpenMeteoResponse(req, payload, "x", 1, False, None), [run])
    assert len(rows) == 12
    assert (rows["run_init"] == run).all()
    assert rows["site_id"].eq("geelong").all()
    missing = rows[rows[list(WEATHER_VARIABLES)].isna().all(axis=1)]
    assert list(missing["valid_time"]) == [t]


def test_backfill_runs_stop_a_day_before_the_fetch() -> None:
    cfg = load_config()
    runs = backfill_runs(cfg, pd.Timestamp("2026-10-02 05:59", tz=UTC))
    assert runs[0] == split_run_init(cfg)
    assert runs[-1] == pd.Timestamp("2026-10-01 00:00", tz=UTC)
    assert backfill_runs(cfg, pd.Timestamp("2026-10-01 11:00", tz=UTC)) == []


def test_parse_meta() -> None:
    run, claimed = parse_meta(
        {"last_run_initialisation_time": 1766037600, "last_run_availability_time": 1766058240}
    )
    assert run == pd.Timestamp("2025-12-18 06:00", tz=UTC)
    assert claimed == pd.Timestamp("2025-12-18 11:44", tz=UTC)
    with pytest.raises(ValueError, match="last_run_initialisation_time"):
        parse_meta({})


def test_complete_run_stops_at_the_first_gap() -> None:
    after = pd.Timestamp("2026-10-31 14:00", tz=UTC)
    hours = pd.date_range(after - H, periods=8, freq="1h")
    frame = pd.DataFrame({"valid_time": hours})
    for var in WEATHER_VARIABLES:
        frame[var] = 1.0
    frame.loc[5, "cloud_cover"] = np.nan  # after + 4 h: incomplete
    got = complete_run(frame, after)
    assert list(got["valid_time"]) == [after + H * i for i in (1, 2, 3)]
    # a missing hour also stops it
    assert len(complete_run(frame.drop(index=3), after)) == 1
