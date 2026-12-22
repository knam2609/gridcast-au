"""M7 step 3: do the frozen streams reproduce their stored outputs bit for bit on this platform?

usage:
  uv run python scripts/spikes/m7/stream_parity.py cqr
  uv run python scripts/spikes/m7/stream_parity.py v2
  uv run python scripts/spikes/m7/stream_parity.py mask
  uv run python scripts/spikes/m7/stream_parity.py diff-fits FILE   # a retrain_probe.py --dump

Like ``stream_reruns.py`` (step 1), but it compares the holdout part too, and the floats that
the M3/M4 checks leave out. Run on the host and inside a container (docs/m7_spike.md §8):

* ``cqr``: the frozen CQR over the joined inputs, each level in turn. Bounds against run 86
  (development) and run 97 (holdout, M3 step 6b); every selection's chosen candidate, and every
  candidate's selection score bit for bit, against run 97's 156 stored selections.
* ``v2``: the joined inputs and ``detect`` (v2 recipe, holdout split). The development part
  against run 106 (M4's check), and the whole continuous run's interval frame (scores,
  p-values, window sizes, tiers, flags) and month models against run 108; per column, the rows
  that differ.
* ``mask``: M2's common mask (the actual and all nine stored models) against the actual and the
  served models only (LightGBM C and the three baselines), on run 2 and ``holdout_main``.
* ``diff-fits``: a field-by-field diff of the fit records dumped by ``retrain_probe.py --dump``.

Nothing is scored, written or stored.
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from gridcast.config import load_config
from gridcast.database.engine import get_engine

SERVED = ("lgbm_C", "persistence", "daily_naive", "weekly_naive")


def peak_gb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / (1e9 if sys.platform == "darwin" else 1e6)  # bytes on macOS, KiB on Linux


def run_cqr(region: str) -> int:
    from sqlalchemy import text

    from gridcast.evaluation.holdout import holdout_window, same_instants
    from gridcast.intervals.cqr_batch import RUN_NAME as CQR_RUN_NAME
    from gridcast.intervals.cqr_batch import check_qr_batch, merge_levels
    from gridcast.intervals.holdout import (
        Sources,
        Task,
        compare_development,
        qr_holdout_batch,
        run_task,
    )
    from gridcast.intervals.inputs import read_wide
    from gridcast.intervals.qr_holdout import holdout_point_batch
    from gridcast.intervals.report import find_runs

    cfg = load_config()
    engine = get_engine()
    window = holdout_window(cfg)
    point = holdout_point_batch(engine, region, str(cfg.backtest.frozen_ml_config_hash))
    dev_qr = check_qr_batch(engine, cfg)
    qr_hold = qr_holdout_batch(engine, cfg, region, point.batch_id)
    src = Sources(
        cfg,
        region,
        cfg.data_path(cfg.paths.backtest_dir),
        cfg.intervals.source_batch,
        point.batch_id,
        window.holdout_start,
        window.holdout_end,
        dev_qr.directory,
        qr_hold.directory,
    )
    levels = list(cfg.intervals.levels)
    parts = []
    t0 = time.perf_counter()
    for lv in levels:
        t = time.perf_counter()
        parts.append(run_task(Task("cqr", src, level=lv)))
        print(
            f"CQR level {lv}: {time.perf_counter() - t:.1f} s, peak {peak_gb():.2f} GB", flush=True
        )
    merged = merge_levels(parts, levels)
    times = merged.origin_times
    print(f"CQR, all levels: {time.perf_counter() - t0:.1f} s, {len(times):,} issue times")

    runs = find_runs(engine, cfg, region)
    rep = compare_development(
        CQR_RUN_NAME, runs[CQR_RUN_NAME], merged, window.holdout_start, cfg.data_root()
    )
    print(
        f"development (run {rep.run_id}): bounds equal {rep.bounds_equal} "
        f"{list(rep.differing_bounds)}; selections equal {rep.selections_equal}"
    )

    with engine.connect() as conn:
        row = conn.execute(
            text("SELECT artifact_path, config FROM model_runs WHERE run_id = 97")
        ).one()
    stored_cfg = row.config if isinstance(row.config, dict) else json.loads(row.config)
    directory = Path(row.artifact_path)
    if not directory.is_absolute():
        directory = cfg.data_root() / directory
    hold = np.asarray(times >= window.holdout_start)
    bounds_ok = True
    for lv in levels:
        for side, values in (("lo", merged.lower[lv]), ("hi", merged.upper[lv])):
            f = directory / f"{CQR_RUN_NAME}__{side}{lv}.parquet"
            t, stored = read_wide(f)
            new = values[hold].astype(np.float64)
            same = same_instants(t, times[hold]) and np.array_equal(stored, new, equal_nan=True)
            bounds_ok &= bool(same)
            if not same:
                print(f"  holdout {f.name}: DIFFERS")
    print(f"holdout (run 97): bounds equal {bounds_ok}")

    stored_sel = stored_cfg["selections"]
    chosen_ok = len(stored_sel) == len(merged.selections) and all(
        (a["retrain"], a["level"], a["band"], a["chosen"], a["n_pairs"])
        == (b.retrain, b.level, b.band, b.chosen, b.n_pairs)
        for a, b in zip(stored_sel, merged.selections, strict=False)
    )
    n_scores = n_diff = 0
    for a, b in zip(stored_sel, merged.selections, strict=False):
        for k, v in a["scores"].items():
            w = b.scores[k]
            n_scores += 1
            n_diff += not (v == w or (np.isnan(v) and np.isnan(w)))
    gaps = []
    for b in merged.selections:
        vals = sorted(v for v in b.scores.values() if np.isfinite(v))
        gaps.append((vals[1] - vals[0]) / vals[0])
    print(
        f"selections (run 97, {len(stored_sel)}): chosen equal {chosen_ok}; scores differing "
        f"bit for bit {n_diff} of {n_scores}; smallest relative margin of a choice {min(gaps):.3g}"
    )
    print(f"peak {peak_gb():.2f} GB")
    return 0 if (rep.passed and bounds_ok and chosen_ok and n_diff == 0) else 1


def run_v2(region: str) -> int:
    from gridcast.anomalies.dev import forest_frame, interval_frame
    from gridcast.anomalies.holdout import development_part, load_inputs
    from gridcast.anomalies.recipe import dev_split, holdout_split, recipe_for
    from gridcast.anomalies.report import load_run
    from gridcast.anomalies.reproduce import frame_check
    from gridcast.anomalies.run import detect

    cfg = load_config()
    engine = get_engine()
    t = time.perf_counter()
    inputs = load_inputs(engine, cfg, region)
    print(
        f"v2 inputs: {time.perf_counter() - t:.1f} s, {len(inputs.series):,} intervals", flush=True
    )
    t = time.perf_counter()
    split = holdout_split(cfg)
    det = detect(inputs.series, inputs.band, split, cfg.anomalies, recipe=recipe_for(cfg, 2))
    print(f"v2 detection: {time.perf_counter() - t:.1f} s, peak {peak_gb():.2f} GB", flush=True)

    ok = True
    dev = development_part(
        det, inputs.series, dev_split(cfg), load_run(engine, cfg, region, 2), cfg
    )
    for c in dev:
        ok &= c.ok
        print(f"  run 106, {c.name}: {'equal' if c.ok else 'DIFFERS'}")
    stored = load_run(engine, cfg, region, 2, split="holdout")
    got = interval_frame(det, split).reset_index(drop=True)
    checks = [
        frame_check("intervals", got, stored.intervals),
        frame_check("month models", forest_frame(det).reset_index(drop=True), stored.forests),
    ]
    for c in checks:
        ok &= c.ok
        print(f"  run {stored.run_id}, {c.name}: {'equal' if c.ok else 'DIFFERS'} ({c.items:,})")
    if len(got) == len(stored.intervals):
        from gridcast.forecasting.origins import nem_midnight_utc

        start = nem_midnight_utc(str(cfg.backtest.holdout_start))
        dev_rows = np.asarray(pd.to_datetime(got["interval_end"], utc=True) <= start)
        for col in got.columns:
            a, b = got[col].to_numpy(), stored.intervals[col].to_numpy()
            try:
                same = (a == b) | (pd.isna(a) & pd.isna(b))
            except TypeError:
                continue
            if not np.all(same):
                print(
                    f"    {col}: {int((~same).sum()):,} rows differ "
                    f"({int((~same & dev_rows).sum()):,} before the holdout)"
                )
    return 0 if ok else 1


def run_mask() -> int:
    from gridcast.intervals.inputs import read_stored_batch

    cfg = load_config()
    root = cfg.data_path(cfg.paths.backtest_dir)
    for name, batch in (
        ("run 2", cfg.intervals.source_batch),
        ("holdout_main", cfg.anomalies.explain.holdout_batch),
    ):
        b = read_stored_batch(root, batch, "demand")
        full = b.common_mask()
        served = np.isfinite(b.actual)
        for model in SERVED:
            served &= np.isfinite(b.forecasts[model])
        print(
            f"{name}: {len(b.forecasts)} models, {full.size:,} pairs; valid with all models "
            f"{int(full.sum()):,}, with the served models {int(served.sum()):,}; "
            f"differ {int((full != served).sum()):,}"
        )
    return 0


def diff_fits(path: Path) -> int:
    d = json.loads(path.read_text())
    differ = 0
    for a, b in zip(d["stored"], d["new"], strict=True):
        band = a["band"]
        for k in a:
            if k != "candidates" and a[k] != b[k]:
                differ += 1
                print(f"  {band} {k}: stored {a[k]!r}, new {b[k]!r}")
        for ca, cb in zip(a["candidates"], b["candidates"], strict=True):
            for k in ca:
                if ca[k] != cb[k]:
                    differ += 1
                    x, y = ca[k], cb[k]
                    rel = f" (relative {abs(x - y) / abs(x):.2e})" if isinstance(x, float) else ""
                    print(f"  {band} {ca['setting']} {k}: {x!r} vs {y!r}{rel}")
        maes = sorted(c["mae"] for c in a["candidates"])
        margin = (maes[1] - maes[0]) / maes[0]
        print(
            f"  {band}: chosen {a['chosen']}, trees {a['params']['n_trees']} (stored) / "
            f"{b['params']['n_trees']} (new); winner's relative margin {margin:.2e}"
        )
    print(f"{differ} differing fields")
    return 0 if differ == 0 else 1


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("what", choices=["cqr", "v2", "mask", "diff-fits"])
    parser.add_argument("file", nargs="?")
    parser.add_argument("--region", default="VIC1")
    args = parser.parse_args()
    if args.what == "cqr":
        return run_cqr(args.region)
    if args.what == "v2":
        return run_v2(args.region)
    if args.what == "mask":
        return run_mask()
    return diff_fits(Path(args.file))


if __name__ == "__main__":
    sys.exit(main())
