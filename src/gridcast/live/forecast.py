"""The live cycle's forecasts (M7 plan §2.1; §4, step 4b).

For a run of consecutive issue times, everything a cycle publishes or feeds the CQR stream
with, computed by the frozen code:

* **the series contexts** (demand and price) of the stored market rows, padded with empty
  rows to 24 h past the last issue time, so its targets exist on the grid. The frozen features
  read nothing after an origin (M2's leakage tests), and the targets' calendar comes from
  ``calendar_days``; the weather is the frozen loader's, each row with its stored
  ``available_at``;
* **LightGBM C and the six QR quantiles**, from the live retrain serving each issue time (the
  newest *stored* one at or before its date: the backfill switches at the date, a live retrain
  once it is stored), loaded from its stored files; the quantiles sorted per pair, as stored
  (the frozen ``rearrange``);
* **M2's three demand baselines**, which with C make the pairs CQR's mask serves, and **M1's
  price baselines** (persistence and the median profile: two published products);
* **each lead's newly known actual** (``known_y``) for the CQR step, rounded to float32 as
  M2's batches stored the actuals the frozen CQR read.
"""

from __future__ import annotations

import gzip
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import Engine

from gridcast.config import AppConfig
from gridcast.features import catalogue
from gridcast.features.builder import FeatureBuilder
from gridcast.features.calendar import load_calendar_days
from gridcast.features.inputs import load_weather_inputs
from gridcast.forecasting.origins import ForecastSetup, SeriesContext, build_context
from gridcast.forecasting.walkforward import BandedModel, predict_origins
from gridcast.intervals.conformal import known_lag
from gridcast.intervals.quantile import QuantileLightGBMModel, quantile_key
from gridcast.intervals.scores import rearrange
from gridcast.live.continuation import LIVE_SET, live_batches
from gridcast.models.baselines import default_baselines
from gridcast.models.ml import LightGBMModel
from gridcast.timeutils import NEM_TZ

VARIANT = "C"
POINT = "lgbm_C"
QR = "qr_lgbm_C"
DEMAND_COLUMN = "total_demand_mw"
PRICE_COLUMN = "rrp_aud_mwh"
DEMAND_BASELINES = ("persistence", "daily_naive", "weekly_naive")  # with C: CQR's served pairs
PRICE_PRODUCTS = {"price_persistence": "persistence", "price_median_profile": "median_profile"}


class ForecastRefused(RuntimeError):
    """The cycle cannot forecast (no stored retrain serves an issue time, a bad file)."""


# --------------------------------------------------------------------------- the models


def band_of(key: str) -> tuple[int, int]:
    """``"h001-006"`` → ``(1, 6)``."""
    lo, hi = key.removeprefix("h").split("-")
    return int(lo), int(hi)


def _booster(path: Path, columns: Sequence[str], n_trees: int) -> Any:
    """A stored booster; refuses a file whose features or tree count differ from its record
    (as M4's ``load_model``)."""
    import lightgbm as lgb

    with gzip.open(path, "rt", encoding="utf-8") as fh:
        booster = lgb.Booster(model_str=fh.read())
    if list(booster.feature_name()) != list(columns):
        raise ForecastRefused(f"{path.name}: feature columns differ from variant {VARIANT}'s")
    if booster.num_trees() != n_trees:
        raise ForecastRefused(f"{path.name}: {booster.num_trees()} trees, the record has {n_trees}")
    return booster


@dataclass(frozen=True, slots=True)
class RetrainModels:
    """One live retrain's C and QR models, as stored."""

    label: str  # NEM date, e.g. "2026-11-01"
    retrain: pd.Timestamp  # its NEM midnight, UTC
    point: BandedModel
    quantiles: dict[str, BandedModel]  # quantile key -> banded model
    taus: tuple[float, ...]
    run_ids: tuple[int, int]  # (C, QR)


def load_retrain(
    cfg: AppConfig, point_row: dict[str, Any], qr_row: dict[str, Any]
) -> RetrainModels:
    """C's and QR's models of one retrain from their ``model_runs`` rows and files."""
    columns = catalogue.feature_names(VARIANT)
    lgb_cfg, seed = cfg.ml.lightgbm, cfg.ml.seed
    root = cfg.data_root()
    label = str(point_row["config"]["retrain"])
    if str(qr_row["config"]["retrain"]) != label:
        raise ForecastRefused("the C and QR rows are of different retrains")
    point = BandedModel()
    for rec in point_row["config"]["model_params"]["retrains"]:
        params = rec["params"]
        model = LightGBMModel(
            columns,
            params["target_form"],
            params["objective"],
            params["num_leaves"],
            lgb_cfg,
            seed,
        )
        model.booster = _booster(root / rec["path"], columns, int(params["n_trees"]))
        model.n_trees = int(params["n_trees"])
        point.bands[band_of(rec["band"])] = model
    taus = tuple(float(t) for t in qr_row["config"]["taus"])
    quantiles = {quantile_key(t): BandedModel() for t in taus}
    for fit in qr_row["config"]["fits"]:
        band = band_of(fit["band"])
        for q in fit["quantiles"]:
            chosen = q["chosen"]
            qm = QuantileLightGBMModel(
                columns, chosen["target_form"], float(q["tau"]), chosen["num_leaves"], lgb_cfg, seed
            )
            qm.booster = _booster(root / q["path"], columns, int(q["n_trees"]))
            qm.n_trees = int(q["n_trees"])
            quantiles[quantile_key(float(q["tau"]))].bands[band] = qm
    bands = set(point.bands)
    if any(set(m.bands) != bands for m in quantiles.values()):
        raise ForecastRefused(f"retrain {label}: the QR bands differ from C's")
    retrain = pd.Timestamp(label).tz_localize(NEM_TZ).tz_convert("UTC")
    return RetrainModels(
        label, retrain, point, quantiles, taus, (int(point_row["run_id"]), int(qr_row["run_id"]))
    )


def stored_retrains(engine: Engine, region_id: str) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """The live batch's successful (C, QR) row pairs, one per retrain, oldest first."""
    rows = [r for r in live_batches(engine, region_id) if r["status"] == "success"]
    by: dict[str, dict[str, dict[str, Any]]] = {}
    for r in rows:
        if r["model_name"] in (POINT, QR) and r["config"].get("evaluation_set") == LIVE_SET:
            by.setdefault(str(r["config"]["retrain"]), {})[r["model_name"]] = r
    return [(v[POINT], v[QR]) for _, v in sorted(by.items()) if POINT in v and QR in v]


class ModelStore:
    """The live retrains' models, each loaded once."""

    def __init__(self, cfg: AppConfig) -> None:
        self.cfg = cfg
        self._loaded: dict[str, RetrainModels] = {}

    def serving(
        self, rows: Sequence[tuple[dict[str, Any], dict[str, Any]]], times: pd.DatetimeIndex
    ) -> list[RetrainModels]:
        """Per issue time, the newest stored retrain at or before it."""
        labels = [str(p["config"]["retrain"]) for p, _ in rows]
        starts = pd.DatetimeIndex(
            [pd.Timestamp(lb).tz_localize(NEM_TZ).tz_convert("UTC") for lb in labels]
        )
        pos = starts.searchsorted(times, side="right") - 1
        if (pos < 0).any():
            raise ForecastRefused(f"no stored live retrain serves {times[pos < 0][0]}")
        return self.by_label(rows, [labels[int(k)] for k in pos])

    def by_label(
        self, rows: Sequence[tuple[dict[str, Any], dict[str, Any]]], labels: Sequence[str]
    ) -> list[RetrainModels]:
        """The stored retrains named ``labels`` (e.g. those published cycles recorded)."""
        index = {str(p["config"]["retrain"]): k for k, (p, _) in enumerate(rows)}
        out = []
        for label in labels:
            if label not in index:
                raise ForecastRefused(f"the {label} retrain is not stored")
            if label not in self._loaded:
                self._loaded[label] = load_retrain(self.cfg, *rows[index[label]])
            out.append(self._loaded[label])
        return out


# --------------------------------------------------------------------------- the data


def padded_market(market: pd.DataFrame, until: pd.Timestamp) -> pd.DataFrame:
    """``market`` (``load_market_frame``'s rows) with one empty row at ``until``, so the
    frozen ``build_context`` puts every interval up to it on the grid (empty: NaN values,
    False flags)."""
    last = pd.Timestamp(market["interval_end"].max())
    if until <= last:
        return market
    row: dict[str, Any] = {}
    for col in market.columns:
        if col == "interval_end":
            row[col] = until
        elif market[col].dtype == bool:
            row[col] = False
        elif col == "region_id":
            row[col] = market[col].iloc[0]
        else:
            row[col] = np.nan
    return pd.concat([market, pd.DataFrame([row])], ignore_index=True)


@dataclass(slots=True)
class CycleData:
    """The contexts and the feature builder of one cycle's read of the database."""

    demand: SeriesContext
    price: SeriesContext
    builder: FeatureBuilder
    last_stored: pd.Timestamp  # the newest stored interval end (before padding)


def cycle_data(
    engine: Engine,
    cfg: AppConfig,
    region_id: str,
    market: pd.DataFrame,
    until: pd.Timestamp,
) -> CycleData:
    """Contexts padded to ``until`` (the last issue time + the horizon) and the builder."""
    region = cfg.region(region_id)
    with engine.connect() as conn:
        calendar = load_calendar_days(conn, region.holiday_subdiv)
    padded = padded_market(market, until)
    demand = build_context(padded, DEMAND_COLUMN, region.local_tz, calendar)
    price = build_context(padded, PRICE_COLUMN, region.local_tz, calendar)
    weather = load_weather_inputs(engine, cfg, region_id, demand.times)
    builder = FeatureBuilder(
        demand, ForecastSetup.from_config(cfg), weather, cfg.features.degree_base_c
    )
    return CycleData(demand, price, builder, pd.Timestamp(market["interval_end"].max()))


def positions(ctx: SeriesContext, times: pd.DatetimeIndex) -> np.ndarray:
    pos = np.asarray(ctx.times.searchsorted(times), dtype=np.int64)
    bad = (pos >= len(ctx.times)) | (ctx.times[np.minimum(pos, len(ctx.times) - 1)] != times)
    if bad.any():
        raise ForecastRefused(f"{int(bad.sum())} issue times are not on the data grid")
    return pos


# --------------------------------------------------------------------------- the forecasts


@dataclass(slots=True)
class CycleForecasts:
    """Everything the cycle computes for ``times`` (each array ``(n, H)``)."""

    times: pd.DatetimeIndex
    retrains: list[str]  # the live retrain serving each issue time
    point: np.ndarray  # float32, C
    quantiles: dict[str, np.ndarray]  # float32, sorted per pair (as stored)
    served: np.ndarray  # bool: C and M2's three demand baselines exist
    price: dict[str, np.ndarray]  # product -> float32 (as M1's batch stored them)
    known_y: np.ndarray  # float64: actual of (i − lag(h), h), NaN if missing


def forecast(
    cfg: AppConfig,
    data: CycleData,
    models: Sequence[RetrainModels],
    times: pd.DatetimeIndex,
) -> CycleForecasts:
    """C, QR and the baselines for ``times`` (ascending), with ``models[k]`` serving
    ``times[k]``."""
    if len(models) != len(times):
        raise ValueError("one serving retrain per issue time")
    setup = data.builder.setup
    H = setup.horizon_steps
    pos = positions(data.demand, times)
    if (pos + H > len(data.demand.times) - 1).any():
        raise ForecastRefused("the context does not reach the last target")
    n = len(times)
    point = np.full((n, H), np.nan, np.float32)
    keys = [quantile_key(t) for t in models[0].taus]
    raw = np.full((len(keys), n, H), np.nan, np.float32)
    for label in dict.fromkeys(m.label for m in models):
        sel = np.flatnonzero([m.label == label for m in models])
        m = next(x for x in models if x.label == label)
        if [quantile_key(t) for t in m.taus] != keys:
            raise ForecastRefused("the live retrains' quantile levels differ")
        preds = predict_origins(data.builder, VARIANT, pos[sel], {POINT: m.point, **m.quantiles})
        point[sel] = preds[POINT]
        for k, key in enumerate(keys):
            raw[k, sel] = preds[key]
    stacked = rearrange(raw)
    quantiles = {key: stacked[k] for k, key in enumerate(keys)}

    served = np.isfinite(point)
    for model in default_baselines("demand"):
        if model.name in DEMAND_BASELINES:
            served &= np.isfinite(model.predict(data.demand, pos, setup))
    price = price_baselines(cfg, data.price, setup, times)
    return CycleForecasts(
        times,
        [m.label for m in models],
        point,
        quantiles,
        served,
        price,
        known_actuals(data.demand, setup, pos),
    )


def price_baselines(
    cfg: AppConfig, ctx: SeriesContext, setup: ForecastSetup, times: pd.DatetimeIndex
) -> dict[str, np.ndarray]:
    """M1's persistence and median profile on the price context, float32 as M1 stored them."""
    pos = positions(ctx, times)
    lookback = cfg.baselines.median_profile_lookback_days
    by_name = {m.name: m for m in default_baselines("price", lookback)}
    return {
        product: by_name[name].predict(ctx, pos, setup).astype(np.float32)
        for product, name in PRICE_PRODUCTS.items()
    }


def known_actuals(ctx: SeriesContext, setup: ForecastSetup, pos: np.ndarray) -> np.ndarray:
    """``(n, H)``: for issue position ``pos[k]`` and lead ``h``, the actual of the pair
    ``(i − lag(h), h)`` (the CQR driver's ``known_y``); NaN off the series or missing.

    Rounded to float32, as M2's batches stored the actuals the frozen CQR (and step 3's replay)
    read; the database holds them in double precision.
    """
    H = setup.horizon_steps
    leads = np.arange(1, H + 1)
    lag = known_lag(leads, setup.issue_every_steps, setup.latency_steps)
    target = pos[:, None] - lag[None, :] * setup.issue_every_steps + leads[None, :]
    out = np.full(target.shape, np.nan)
    ok = (target >= 0) & (target < len(ctx.y))
    out[ok] = ctx.y[target[ok]].astype(np.float32)
    return out


__all__ = [
    "CycleData",
    "CycleForecasts",
    "ForecastRefused",
    "ModelStore",
    "RetrainModels",
    "cycle_data",
    "forecast",
    "known_actuals",
    "load_retrain",
    "padded_market",
    "price_baselines",
    "stored_retrains",
]
