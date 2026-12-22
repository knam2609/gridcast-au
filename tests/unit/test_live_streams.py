"""The continuous CQR and v2 runs' O2 machinery (M7 plan §2.3).

On the synthetic CQR data of ``test_live_cqr``: the replay (frozen order statistics, then the
window provider after a save and a load) equals the frozen ``run_conformal``, also with the
selection schedule continued past the data; the O2 comparisons pass on the stored outputs and
name one changed bound, one changed score, a missing selection or other issue times. Also the
live split, the live selection schedule, and the core event comparison.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gridcast.config import load_config
from gridcast.intervals.batch import wide
from gridcast.live import streams
from gridcast.live.streams import CqrInputs, CqrReplay
from tests.interval_fixtures import _groups
from tests.unit.test_live_cqr import BLOCKS, _data, _frozen, _retrains, _setup

LEVEL = 50


def _inputs() -> CqrInputs:
    times, y, lo, hi, served = _data(LEVEL)
    return CqrInputs(times, y, lo, hi, served, _groups(times, y.shape, BLOCKS), True)


def _replay(tmp_path: Path, retrains: list[pd.Timestamp] | None = None) -> CqrReplay:
    times = _data(LEVEL)[0]
    return streams.replay(
        _inputs(), _setup(LEVEL), retrains or _retrains(times), tmp_path / "s.npz", handover=40
    )


@pytest.mark.parametrize("later", [False, True])
def test_the_replay_equals_the_frozen_run(tmp_path: Path, later: bool) -> None:
    times = _data(LEVEL)[0]
    retrains = _retrains(times)
    if later:  # the live schedule continues past the data
        retrains = [*retrains, times[-1] + pd.Timedelta(days=1), times[-1] + pd.Timedelta(days=3)]
    got = _replay(tmp_path, retrains)
    res = _frozen(LEVEL)
    assert got.times.equals(res.origin_times)
    np.testing.assert_array_equal(got.lower, res.lower[LEVEL])
    np.testing.assert_array_equal(got.upper, res.upper[LEVEL])
    assert [asdict(s) | {"scores": None} for s in got.selections] == [
        asdict(s) | {"scores": None} for s in res.selections
    ]
    for a, b in zip(got.selections, res.selections, strict=True):
        assert all(
            a.scores[k] == v or (np.isnan(a.scores[k]) and np.isnan(v)) for k, v in b.scores.items()
        )
    assert got.first_window_step == times[len(times) - 40]
    assert (tmp_path / "s.npz").is_file()


def test_the_replay_needs_issue_times_on_both_sides_of_the_handover(tmp_path: Path) -> None:
    times = _data(LEVEL)[0]
    with pytest.raises(ValueError, match="handover"):
        streams.replay(_inputs(), _setup(LEVEL), _retrains(times), tmp_path / "s.npz", 0)


# --------------------------------------------------------------------------- O2 checks


def _store(directory: Path, replay: CqrReplay, rows: np.ndarray) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for side, values in (("lo", replay.lower), ("hi", replay.upper)):
        frame = wide(replay.times[rows], values[rows])
        frame.to_parquet(directory / f"cqr_lgbm_C__{side}{LEVEL}.parquet", index=False)


def _config(replay: CqrReplay, before: pd.Timestamp | None = None) -> dict:
    sel = [asdict(s) for s in replay.selections]
    if before is not None:
        sel = [s for s in sel if pd.Timestamp(s["retrain"]) < before]
    return {"selections": sel}


def test_the_o2_checks_pass_on_the_stored_parts_and_name_differences(tmp_path: Path) -> None:
    r = _replay(tmp_path)
    split = _retrains(_data(LEVEL)[0])[0] + pd.Timedelta(days=1)  # between the selections
    end = r.times[-1] + pd.Timedelta(minutes=30)
    dev_rows, hold_rows = np.asarray(r.times < split), np.asarray(r.times >= split)
    assert dev_rows.any() and hold_rows.any()
    _store(tmp_path / "dev", r, dev_rows)
    _store(tmp_path / "hold", r, hold_rows)
    dev_cfg, hold_cfg = _config(r, split), _config(r)

    dev = streams.check_cqr_development([r], 86, "b86", tmp_path / "dev", dev_cfg, split)
    hold = streams.check_cqr_holdout([r], 97, "b97", tmp_path / "hold", hold_cfg, split, end)
    assert dev.passed and hold.passed, (dev.mismatches, hold.mismatches)
    assert dev.items == {"bounds": 2 * int(dev_rows.sum()) * r.lower.shape[1], "selections": 2}
    assert hold.items["selections"] == 4
    assert hold.items["selection scores"] == 4 * len(r.selections[0].scores)

    # One bound one ulp away.
    bad = CqrReplay(**{**{f: getattr(r, f) for f in r.__slots__}, "lower": r.lower.copy()})
    k = np.flatnonzero(np.isfinite(bad.lower[hold_rows]))[0]
    sub = bad.lower[hold_rows]
    sub.flat[k] = np.nextafter(sub.flat[k], np.float32(np.inf))
    bad.lower[hold_rows] = sub
    hold = streams.check_cqr_holdout([bad], 97, "b97", tmp_path / "hold", hold_cfg, split, end)
    assert hold.mismatches == ["cqr_lgbm_C__lo50.parquet: 1 bounds differ"]

    # One candidate's score in the last bit, and a selection the run did not make.
    changed = _config(r)
    key = next(k for k, v in changed["selections"][-1]["scores"].items() if np.isfinite(v))
    changed["selections"][-1]["scores"][key] = np.nextafter(
        changed["selections"][-1]["scores"][key], np.inf
    )
    hold = streams.check_cqr_holdout([r], 97, "b97", tmp_path / "hold", changed, split, end)
    assert hold.mismatches == [f"1 of {hold.items['selection scores']} selection scores differ"]
    fewer = {"selections": _config(r)["selections"][1:]}
    hold = streams.check_cqr_holdout([r], 97, "b97", tmp_path / "hold", fewer, split, end)
    assert hold.mismatches == ["3 stored selections, 4 new"]
    dev_fewer = {"selections": dev_cfg["selections"][1:]}
    dev = streams.check_cqr_development([r], 86, "b86", tmp_path / "dev", dev_fewer, split)
    assert dev.mismatches == ["selections differ (1 stored, 2 new)"]

    # Bounds stored for other issue times.
    dev = streams.check_cqr_development(
        [r], 86, "b86", tmp_path / "dev", dev_cfg, split + pd.Timedelta(hours=1)
    )
    assert "cqr_lgbm_C__lo50.parquet: the issue times differ" in dev.mismatches


def test_null_scores_in_the_store_are_nan() -> None:
    r = CqrReplay(LEVEL, pd.DatetimeIndex([], tz="UTC"), np.zeros((0, 2)), np.zeros((0, 2)),
                  [], pd.Timestamp(0, tz="UTC"), True, 0.0)  # fmt: skip
    sel = streams.Selection("2024-01-01T00:00:00+00:00", LEVEL, "h001-004", "a", 3, {"a": 1.0,
                            "b": float("nan")})  # fmt: skip
    r.selections.append(sel)
    stored = {"selections": [asdict(sel) | {"scores": {"a": 1.0, "b": None}}]}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(streams, "_bounds", lambda *a, **k: None)
        check = streams.check_cqr_holdout(
            [r], 97, "b", Path(), stored, pd.Timestamp(0, tz="UTC"),
            pd.Timestamp("2025-01-01", tz="UTC"),
        )  # fmt: skip
    assert check.passed, check.mismatches
    assert streams._jsonable_selection(sel)["scores"] == {"a": 1.0, "b": None}


# --------------------------------------------------------------------------- v2, schedule


def test_the_live_split_scores_every_detector_from_the_holdout_on() -> None:
    cfg = load_config()
    split = streams.live_split(cfg)
    assert split.end_day is None
    assert split.market_first_day == split.residual_first_day == cfg.backtest.holdout_start
    ends = pd.DatetimeIndex(
        ["2025-09-30 13:55", "2025-09-30 14:05", "2026-10-01 00:00", "2027-06-01 00:00"],
        tz="UTC",
    )  # 23:55 and 00:05 NEM either side of the holdout's first day, then P and later
    for name, mask in split.masks(ends).items():
        assert mask.tolist() == [False, True, True, True], name


def test_the_live_selection_schedule_runs_through_p() -> None:
    cfg = load_config()
    labels = [
        t.tz_convert("Australia/Brisbane").strftime("%Y-%m-%d")
        for t in streams.live_selection_retrains(cfg)
    ]
    assert labels[0] == str(cfg.intervals.first_issue)
    assert labels[-3:] == ["2026-08-01", "2026-11-01", "2027-02-01"]


def test_core_events_check_ignores_the_evidence_and_names_differences() -> None:
    t = pd.Timestamp("2026-01-01 00:05", tz="UTC")
    row = {
        "first_interval_end": t,
        "last_interval_end": t,
        "peak_interval_end": t,
        "tier": "alert",
        "detectors": ["price_level"],
        "min_p": 0.001,
        "categories": ["price"],
        "lines_only": False,
    }
    got = pd.DataFrame([row])
    stored = pd.DataFrame([row | {"evidence": {"x": 1}, "summary": "s"}])
    assert streams.core_events_check(got, stored).differences == ()
    other = pd.DataFrame([row | {"tier": "watch"}])
    assert streams.core_events_check(other, stored).differences == (
        "tier: 1 events differ (first at event 0)",
    )
    assert streams.core_events_check(got.iloc[:0], stored).differences == ("0 events != stored 1",)
