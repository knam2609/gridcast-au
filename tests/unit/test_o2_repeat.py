"""The O2 repeat (M7 step 6): its guards, its verdict and the reading of its commands."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sqlalchemy import make_url

from gridcast.live import o2_repeat as o2

MAIN = make_url("postgresql+psycopg://u:p@localhost:1/gridcast")
STATES: dict[str, list[str]] = {f"state_{lv}.npz": [] for lv in (50, 80, 95)}


def model(passed: bool = True) -> dict[str, Any]:
    return {"status": "success" if passed else "failed", "checks": {"a": {"passed": passed}}}


def good() -> dict[str, dict[str, Any]]:
    return {
        "models": {"exit_code": 0, "models": {"lgbm_C": model(), "qr_lgbm_C": model()}},
        "streams": {"exit_code": 0, "models": {n: model() for n in o2.STREAMS}},
    }


def test_only_its_own_databases_are_written_or_dropped() -> None:
    for call in (
        lambda: o2.drop_databases(MAIN, ["gridcast"]),
        lambda: o2.copy_databases(MAIN, {"models": "gridcast", "streams": "gridcast_test"}),
        lambda: o2.forget_o2(MAIN, None),
        lambda: o2.run_command("live-continuity", MAIN, Path("x"), Path("y")),
    ):
        with pytest.raises(o2.RepeatRefused, match="not one of this command's databases"):
            call()


def test_verdict_needs_every_model_check_and_state() -> None:
    assert o2.verdict(good(), STATES)
    for job, name in (
        ("models", "lgbm_C"),
        ("models", "qr_lgbm_C"),
        *(("streams", n) for n in o2.STREAMS),
    ):
        failed, missing, unchecked = good(), good(), good()
        failed[job]["models"][name] = model(False)
        del missing[job]["models"][name]
        unchecked[job]["models"][name]["checks"] = {}
        assert not o2.verdict(failed, STATES)
        assert not o2.verdict(missing, STATES)
        assert not o2.verdict(unchecked, STATES)
    for job in ("models", "streams"):
        stopped = good()
        stopped[job]["exit_code"] = 1
        assert not o2.verdict(stopped, STATES)
    assert not o2.verdict(good(), STATES | {"state_80.npz": ["ring"]})
    assert not o2.verdict(good(), {"state_80.npz": []})


def test_verdict_without_qr_uses_cs_comparison() -> None:
    jobs = good()
    jobs["models"] = {"exit_code": None, "point_only": {"passed": True, "mismatches": []}}
    assert o2.verdict(jobs, STATES)
    failed = deepcopy(jobs)
    failed["models"]["point_only"]["passed"] = False
    assert not o2.verdict(failed, STATES)


def test_cs_comparison_is_read_from_the_log() -> None:
    line = json.dumps({"event": o2.POINT_EVENT, "passed": True, "mismatches": []})
    assert o2._stop_at_point(line) == {"passed": True, "mismatches": []}
    bad = json.dumps({"event": o2.POINT_EVENT, "passed": False, "mismatches": ["x"]})
    assert o2._stop_at_point(bad) == {"passed": False, "mismatches": ["x"]}
    for other in ("not json", "3", json.dumps({"event": "live.fit_point", "passed": True})):
        assert o2._stop_at_point(other) is None


def test_states_are_compared_array_for_array(tmp_path: Path) -> None:
    arrays = {"i": np.array(3), "ring": np.array([1.0, np.nan]), "valid": np.array([True, False])}
    np.savez_compressed(tmp_path / "a.npz", **arrays)
    np.savez_compressed(tmp_path / "b.npz", **arrays)
    assert o2.same_state(tmp_path / "a.npz", tmp_path / "b.npz") == []
    ring = np.array([np.nextafter(1.0, 2.0), np.nan])
    np.savez_compressed(tmp_path / "c.npz", **(arrays | {"ring": ring}))
    assert o2.same_state(tmp_path / "a.npz", tmp_path / "c.npz") == ["ring"]
    np.savez_compressed(tmp_path / "d.npz", i=arrays["i"])
    assert o2.same_state(tmp_path / "a.npz", tmp_path / "d.npz") == ["the files hold other arrays"]


def test_environment_names_the_openmp_libraries() -> None:
    env = o2.environment()
    assert env["native_threads"], "no OpenMP library recorded"
    assert all(len(lib["sha256"]) == 64 for lib in env["native_threads"])
    assert env["packages"]["lightgbm"] == env["lightgbm"]
