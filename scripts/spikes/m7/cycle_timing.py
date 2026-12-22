"""M7 step 1: one cycle's forecast time with the frozen M2 code (plan §2.1, §5).

usage: uv run python scripts/spikes/m7/cycle_timing.py [--issue "2026-09-30 23:30"] [--repeat 3]

A live cycle rebuilds the features from everything stored, then forecasts 288 leads with
LightGBM C (four lead bands) and the six QR quantiles. This times those parts for one stored
issue time (default: the holdout's last, 30 Sep 2026 23:30 NEM), with the models of the retrain
that served it (``holdout_main`` for C, run 92 for QR):

1. the feature context (the whole market series and the calendar, M2's ``load_context``);
2. the weather inputs and the builder (``load_feature_builder``);
3. the 288 feature rows (M4's ``feature_rows``, as the API's recompute builds them);
4. C: loading the four boosters and predicting (M2's ``LightGBMModel.predict``); the result
   is compared bit for bit with ``holdout_main``'s stored forecast of that issue time;
5. QR: loading the 24 boosters and predicting with the raw boosters (the target-form
   arithmetic is left out: it is a few vector operations).

Steps 1–3 and 5 are repeated ``--repeat`` times (the cache is warm after the first). Nothing is
written. Prints timings and whether C matched; no forecast value.
"""

from __future__ import annotations

import argparse
import gzip
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from gridcast.config import load_config
from gridcast.database.engine import get_engine
from gridcast.timeutils import NEM_TZ


def peak_rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9


def main() -> int:
    import lightgbm as lgb

    from gridcast.api.runtime import PathModelCache, split_fits
    from gridcast.explainability.sample import feature_rows, origin_positions
    from gridcast.explainability.stored import locate
    from gridcast.features.inputs import load_context, load_feature_builder
    from gridcast.intervals.inputs import read_stored_batch

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--issue", default="2026-09-30 23:30", help="issue time, NEM")
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()

    cfg = load_config()
    engine = get_engine()
    region = cfg.serving.region
    variant = cfg.anomalies.explain.variant
    issue = pd.Timestamp(args.issue).tz_localize(NEM_TZ).tz_convert("UTC")
    horizon = 288
    leads = np.arange(1, horizon + 1, dtype=np.int64)
    times = pd.DatetimeIndex([issue]).repeat(horizon)

    fits = split_fits(engine, cfg, "holdout")
    where = locate(fits, times, leads)
    if (where < 0).any():
        print("no stored holdout fit for some leads of this issue time")
        return 1
    used = sorted(set(int(k) for k in where))
    retrain = fits[used[0]].retrain
    print(f"issue time {issue} (UTC); C fits of retrain {retrain}: {len(used)} bands")

    rows = []
    for i in range(args.repeat):
        r: dict[str, float] = {}
        t = time.perf_counter()
        ctx = load_context(engine, cfg, region)
        r["context"] = time.perf_counter() - t
        t = time.perf_counter()
        builder = load_feature_builder(engine, cfg, region, ctx=ctx)
        r["weather+builder"] = time.perf_counter() - t
        t = time.perf_counter()
        X = feature_rows(builder, variant, origin_positions(builder, times), leads)
        r["feature rows"] = time.perf_counter() - t
        complete = np.isfinite(X).all(axis=1)

        t = time.perf_counter()
        cache = PathModelCache(cfg)
        models = {k: cache.get(fits[k]) for k in used}
        r["C load"] = time.perf_counter() - t
        t = time.perf_counter()
        forecast = np.full(horizon, np.nan, dtype=np.float64)
        for k in used:
            idx = np.flatnonzero(complete & (where == k))
            forecast[idx] = np.asarray(models[k].predict(X[idx]), dtype=np.float64)
        r["C predict"] = time.perf_counter() - t

        qr_dir = cfg.data_root() / "models" / cfg.anomalies.residual.holdout_qr_batch / "qr_lgbm_C"
        bands = sorted({fits[k].band for k in used})
        t = time.perf_counter()
        boosters: dict[tuple[tuple[int, int], Path], lgb.Booster] = {}
        for band in bands:
            for path in sorted(qr_dir.glob(f"{retrain}_h{band[0]:03d}-{band[1]:03d}_q*.txt.gz")):
                if path.name.startswith("._"):
                    continue
                with gzip.open(path, "rt", encoding="utf-8") as fh:
                    boosters[(band, path)] = lgb.Booster(model_str=fh.read())
        r["QR load"] = time.perf_counter() - t
        t = time.perf_counter()
        for (band, _), booster in boosters.items():
            idx = np.flatnonzero(complete & (leads >= band[0]) & (leads <= band[1]))
            booster.predict(X[idx], num_threads=cfg.ml.lightgbm.num_threads)
        r["QR predict"] = time.perf_counter() - t
        r["QR boosters"] = len(boosters)
        rows.append(r)
        print(
            f"run {i + 1}: "
            + ", ".join(
                f"{k} {v:.2f} s" if k != "QR boosters" else f"{k} {int(v)}" for k, v in r.items()
            ),
            flush=True,
        )

    stored = read_stored_batch(
        cfg.data_path(cfg.paths.backtest_dir), cfg.anomalies.explain.holdout_batch, "demand"
    )
    pos = np.flatnonzero(stored.origin_times == issue)
    if pos.size != 1:
        print("the issue time is not in holdout_main's batch")
        return 1
    ref = stored.forecasts["lgbm_C"][pos[0]].astype(np.float32)
    got = forecast.astype(np.float32)
    same = bool(np.array_equal(got, ref, equal_nan=True))
    print(
        f"C forecast equals holdout_main's stored forecast bit for bit: {same} "
        f"({int(np.isfinite(ref).sum())} stored leads, {int(complete.sum())} complete rows)"
    )
    frame = pd.DataFrame(rows)
    print("\nmedian over runs (s):")
    print(frame.median().round(2).to_string())
    print(f"peak RSS {peak_rss_gb():.2f} GB")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
