"""M7 step 1: how long a whole rerun of the frozen streams takes at today's length (plan §2.1).

usage:
  uv run python scripts/spikes/m7/stream_reruns.py cqr
  uv run python scripts/spikes/m7/stream_reruns.py v2

The frozen CQR and the v2 detectors are streams over the whole history. If a whole rerun fits
well inside the 10-minute cycle budget, every live cycle can rerun the frozen code; if not, an
incremental driver must carry their state forward (plan §2.1).

Today's length is the longest stored: the continuous runs of the M3 and M4 holdouts, which end
at 30 Sep 2026 (CQR from the first ML issue time, 2022-11-01; v2 from the first market data).
A live run at the judgment will be about five months longer.

* ``cqr``: the frozen CQR (:func:`gridcast.intervals.holdout.run_task`) for each level in turn,
  on the joined point and QR inputs, timed per level; then the development part against the
  stored development CQR batch (``compare_development``: bounds and selections exact).
* ``v2``: the joined inputs (:func:`gridcast.anomalies.holdout.load_inputs`) and the detection
  (``detect`` with the v2 recipe and the holdout split), timed; then the development part
  against the stored v2 development run (``development_part``).

Nothing is scored, written or stored: only timings, peak memory and whether the development
parts are exact are printed.
"""

from __future__ import annotations

import argparse
import resource
import sys
import time

from gridcast.config import load_config
from gridcast.database.engine import get_engine


def peak_rss_gb() -> float:
    # macOS reports ru_maxrss in bytes
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9


def run_cqr(region: str) -> int:
    from gridcast.evaluation.holdout import holdout_window
    from gridcast.intervals.cqr_batch import RUN_NAME as CQR_RUN_NAME
    from gridcast.intervals.cqr_batch import check_qr_batch, merge_levels
    from gridcast.intervals.holdout import (
        Sources,
        Task,
        compare_development,
        qr_holdout_batch,
        run_task,
    )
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
    parts, secs = [], {}
    for lv in levels:
        t = time.perf_counter()
        parts.append(run_task(Task("cqr", src, level=lv)))
        secs[lv] = time.perf_counter() - t
        print(
            f"CQR level {lv}: {secs[lv]:.1f} s (peak RSS so far {peak_rss_gb():.2f} GB)", flush=True
        )
    merged = merge_levels(parts, levels)
    n_times = len(merged.origin_times)
    print(
        f"CQR, all levels serially: {sum(secs.values()):.1f} s over {n_times:,} issue times "
        f"({merged.origin_times[0]} → {merged.origin_times[-1]})"
    )
    dev_runs = find_runs(engine, cfg, region)
    rep = compare_development(
        CQR_RUN_NAME, dev_runs[CQR_RUN_NAME], merged, window.holdout_start, cfg.data_root()
    )
    print(
        f"development part equals the stored CQR batch: {rep.passed} "
        f"(bounds differing: {list(rep.differing_bounds) or 'none'}; "
        f"selections equal: {rep.selections_equal})"
    )
    return 0 if rep.passed else 1


def run_v2(region: str) -> int:
    from gridcast.anomalies.holdout import development_part, load_inputs
    from gridcast.anomalies.recipe import dev_split, holdout_split, recipe_for
    from gridcast.anomalies.report import load_run
    from gridcast.anomalies.run import detect

    cfg = load_config()
    engine = get_engine()
    t = time.perf_counter()
    inputs = load_inputs(engine, cfg, region)
    t_load = time.perf_counter() - t
    print(
        f"v2 inputs (market series + joined QR band): {t_load:.1f} s; "
        f"{len(inputs.series):,} intervals ({inputs.series.ends[0]} → {inputs.series.ends[-1]})",
        flush=True,
    )
    t = time.perf_counter()
    det = detect(
        inputs.series, inputs.band, holdout_split(cfg), cfg.anomalies, recipe=recipe_for(cfg, 2)
    )
    t_detect = time.perf_counter() - t
    print(
        f"v2 detection over the whole series: {t_detect:.1f} s (peak RSS {peak_rss_gb():.2f} GB)",
        flush=True,
    )
    checks = development_part(
        det, inputs.series, dev_split(cfg), load_run(engine, cfg, region, 2), cfg
    )
    for c in checks:
        print(f"  {c.name}: {'equal' if c.ok else 'DIFFERS'} ({c.items:,} items)")
    return 0 if all(c.ok for c in checks) else 1


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("stream", choices=["cqr", "v2"])
    parser.add_argument("--region", default="VIC1")
    args = parser.parse_args()
    return run_cqr(args.region) if args.stream == "cqr" else run_v2(args.region)


if __name__ == "__main__":
    sys.exit(main())
