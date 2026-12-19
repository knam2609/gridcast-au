"""M7 step 1: the time and memory of one frozen-recipe LightGBM C retrain (plan §2.3, §6).

usage: uv run python scripts/spikes/m7/retrain_probe.py [--retrain 2026-08-01] [--no-forecast]
                                                       [--bands h007-024,...] [--dump FILE]

Mirrors :func:`gridcast.forecasting.walkforward.run_walk_forward` for one retrain and the
LightGBM C spec only. As in the frozen main set, the training rows are those every variant of
the group (A, C, D) can use (``shared_usable``): D's features are ERA5 at the target, so the
rows depend on ERA5 through the cutoff. The four lead bands are selected over the frozen grid
and refitted, then the fold's issue times are forecast.

Checks, against ``holdout_main`` (the frozen M2 holdout batch): the fit records of that retrain
(the fields M2's reproduction compares) and the fold's forecasts, bit for bit. Prints timings
per phase, peak memory and the check results; nothing is stored. ``--bands`` fits only the named
lead bands (and compares only their records); ``--dump`` writes the stored and the new records
(the compared fields) to a JSON file, for a field-by-field diff (step 3: the container against
the host; docs/m7_spike.md §8).
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd


def peak_rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        1e9 if sys.platform == "darwin" else 1e6
    )


def main() -> int:
    from gridcast.config import load_config
    from gridcast.database.engine import get_engine
    from gridcast.evaluation.holdout import RECORD_FIELDS, VOLATILE_SCORE_FIELDS
    from gridcast.explainability.stored import HOLDOUT_SET, batch_config
    from gridcast.features.inputs import load_context, load_feature_builder
    from gridcast.forecasting.ml_backtest import MAIN_VARIANTS, grid_specs
    from gridcast.forecasting.origins import nem_midnight_utc, origin_positions
    from gridcast.forecasting.walkforward import (
        BandedModel,
        band_key,
        fit_key,
        fit_rows,
        grid_position,
        predict_origins,
        select_and_refit,
        shared_usable,
        train_origins,
        training_sample,
    )
    from gridcast.intervals.inputs import read_stored_batch
    from gridcast.models.baselines import DAY_STEPS

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--retrain", default="2026-08-01", help="NEM date")
    parser.add_argument("--no-forecast", action="store_true")
    parser.add_argument("--bands", help="comma-separated band keys, e.g. h007-024 (default: all)")
    parser.add_argument("--dump", help="write the stored and new fit records to this JSON file")
    args = parser.parse_args()
    only = set(args.bands.split(",")) if args.bands else None

    cfg = load_config()
    engine = get_engine()
    region = cfg.serving.region
    secs: dict[str, float] = {}
    t0 = time.perf_counter()

    t = time.perf_counter()
    ctx = load_context(engine, cfg, region)
    builder = load_feature_builder(engine, cfg, region, ctx=ctx)
    secs["features loaded"] = time.perf_counter() - t
    print(
        f"features loaded: {secs['features loaded']:.1f} s, peak {peak_rss_gb():.2f} GB", flush=True
    )

    retrain = nem_midnight_utc(args.retrain)
    setup, ml = builder.setup, cfg.ml
    cutoff = grid_position(builder, retrain) - setup.latency_steps
    es_steps = ml.early_stopping_weeks * 7 * DAY_STEPS

    t = time.perf_counter()
    origins = train_origins(builder, cutoff)
    samples = {
        v: training_sample(builder, v, origins, ml.sample_every_steps) for v in MAIN_VARIANTS
    }
    usable = shared_usable(list(samples.values()))
    sample = samples["C"]
    secs["samples A, C, D"] = time.perf_counter() - t
    print(
        f"samples A, C, D: {secs['samples A, C, D']:.1f} s; {len(sample.X):,} rows × "
        f"{sample.X.shape[1]} C features, {int(usable.sum()):,} usable by all three; "
        f"peak {peak_rss_gb():.2f} GB",
        flush=True,
    )
    only_c = int(sample.usable.sum())
    print(
        f"rows usable by C alone: {only_c:,} "
        f"(the group's mask removes {only_c - int(usable.sum()):,})"
    )
    del samples

    spec = next(
        s for s in grid_specs(MAIN_VARIANTS, cfg) if s.variant == "C" and s.family == "lightgbm"
    )
    label = retrain.tz_convert("Australia/Brisbane").strftime("%Y-%m-%d")
    rows, es_train, es_valid = fit_rows(sample, usable, cutoff, es_steps)
    horizons = sample.horizons[rows]
    fitted = BandedModel()
    records = []
    t = time.perf_counter()
    for band in ml.lead_bands:
        bkey = band_key(band)
        if only is not None and bkey not in only:
            continue
        tb = time.perf_counter()
        in_band = (horizons >= band[0]) & (horizons <= band[1])
        X, actual = sample.X[rows[in_band]], sample.actual[rows[in_band]]
        model, record = select_and_refit(
            spec,
            sample.columns,
            X,
            actual,
            es_train[in_band],
            es_valid[in_band],
            fit_key(label, bkey),
            ml,
        )
        record.retrain, record.band = label, bkey
        record.cutoff = str(builder.ctx.times[cutoff])
        records.append(record)
        fitted.bands[tuple(band)] = model
        print(
            f"  band {bkey}: {time.perf_counter() - tb:.1f} s ({len(X):,} rows, "
            f"{len(spec.candidates)} candidates); peak {peak_rss_gb():.2f} GB",
            flush=True,
        )
        del X, actual
    secs["select + refit, 4 bands"] = time.perf_counter() - t

    # The fit records against holdout_main's (the fields M2's reproduction compares; the
    # fold's issue-time count is filled in below as run_walk_forward does).
    config = batch_config(engine, cfg, cfg.anomalies.explain.holdout_batch, HOLDOUT_SET)
    fitted_bands = {r.band for r in records}
    stored = [
        r
        for r in config["model_params"]["retrains"]
        if r["retrain"] == label and r["band"] in fitted_bands
    ]

    def norm(rec: dict) -> dict:
        rec = json.loads(json.dumps(rec, default=str))
        out = {k: rec[k] for k in RECORD_FIELDS if k != "fold_origins"}
        out["candidates"] = [
            {k: v for k, v in c.items() if k not in VOLATILE_SCORE_FIELDS}
            for c in out["candidates"]
        ]
        return out

    if args.dump:
        with Path(args.dump).open("w") as fh:
            json.dump(
                {"stored": [norm(r) for r in stored], "new": [norm(asdict(r)) for r in records]},
                fh,
                indent=1,
                sort_keys=True,
            )
    ok_records = [norm(r) for r in stored] == [norm(asdict(r)) for r in records]
    print(f"fit records equal holdout_main's ({len(stored)} stored): {ok_records}")

    if not args.no_forecast and only is None:
        t = time.perf_counter()
        ref = read_stored_batch(
            cfg.data_path(cfg.paths.backtest_dir), cfg.anomalies.explain.holdout_batch, "demand"
        )
        nxt = nem_midnight_utc(
            (pd.Timestamp(args.retrain) + pd.DateOffset(months=ml.retrain_every_months))
            .date()
            .isoformat()
        )
        sel = (ref.origin_times >= retrain) & (ref.origin_times < nxt)
        fold_times = ref.origin_times[sel]
        pos = origin_positions(builder.ctx, setup, retrain)
        pos = pos[np.isin(builder.ctx.times[pos], fold_times)]
        pred = predict_origins(builder, "C", pos, {"lgbm_C": fitted})["lgbm_C"]
        secs["fold forecast"] = time.perf_counter() - t
        old = ref.forecasts["lgbm_C"][sel].astype(np.float32)
        same = bool(np.array_equal(old, pred, equal_nan=True))
        print(
            f"fold forecasts ({len(fold_times):,} issue times) "
            f"equal holdout_main's bit for bit: {same}"
        )

    secs["total"] = time.perf_counter() - t0
    print("\nseconds:")
    for k, v in secs.items():
        print(f"  {k:<28} {v:8.1f}")
    print(f"peak RSS {peak_rss_gb():.2f} GB; LightGBM threads {ml.lightgbm.num_threads}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
