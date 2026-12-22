"""The daily monitoring metrics and their limits (M7 step 5; m7_plan.md §2.5).

One value per NEM day *D* and metric, over the ``window_days`` complete NEM days ending with
*D* (an interval belongs to the day that holds it: its end minus five minutes):

* **accuracy:** C's pooled absolute error (MW) over every published pair whose target falls in
  the window;
* **coverage:** the share of the served 80% intervals that hold their actual, same pairs;
* **alert_rate:** per calibrated v2 detector, the share of scored intervals with p at most
  ``alert_rate.p``;
* **drift:** the population stability index (PSI) of the window against the same season of the
  serving retrain's training window (days of the year within ``season_days`` of the window's
  middle), for demand and for the GFS day-1 temperature C reads (population weighted).

A value exists only for a complete window. The limits come from the development and holdout
outputs alone, through these same functions (:func:`compute_limits`; ``gridcast
monitor-limits``), and are fixed in ``configs/base.yaml`` before go-live.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import Engine, text

from gridcast.config import AppConfig
from gridcast.timeutils import INTERVAL, NEM_TZ

NEM_SQL = "Etc/GMT-10"  # the fixed UTC+10 offset, as the tz database (and Postgres) names it
DAY = pd.Timedelta(days=1)
PSI_FLOOR = 1e-4  # an empty bin's share, so the logarithm exists
DRIFT_INPUTS = ("demand", "temperature")


def nem_day(ends: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """The NEM day (naive midnight) holding each interval that ends at ``ends``."""
    return (ends - INTERVAL).tz_convert(NEM_TZ).tz_localize(None).normalize()


def day_start(day: pd.Timestamp | dt.date) -> pd.Timestamp:
    """00:00 NEM of ``day``, in UTC. The day's intervals end in (this, this + 24 h]."""
    return pd.Timestamp(day).tz_localize(NEM_TZ).tz_convert("UTC")


# --------------------------------------------------------------------------- daily sums

_DAY = "((f.target_end - INTERVAL '5 minutes') AT TIME ZONE :tz)::date"
_PAIRS = """
    JOIN market_intervals m ON m.region_id = f.region_id AND m.interval_end = f.target_end
    WHERE f.run_id = ANY(:runs) AND f.region_id = :region AND m.total_demand_mw IS NOT NULL
      AND f.issue_time >= :issued AND f.issue_time < :hi
      AND f.target_end > :lo AND f.target_end <= :hi
      AND m.interval_end > :lo AND m.interval_end <= :hi
"""
ACCURACY_SQL = f"""
    SELECT {_DAY} AS day, sum(abs(f.point - m.total_demand_mw)) AS num, count(*) AS n
    FROM forecasts f {_PAIRS} AND f.point <> 'NaN'::float8 GROUP BY 1
"""
COVERAGE_SQL = f"""
    SELECT {_DAY} AS day,
           count(*) FILTER (WHERE m.total_demand_mw BETWEEN f.lo80 AND f.hi80) AS num,
           count(*) AS n
    FROM forecast_intervals f {_PAIRS} AND f.hi80 <> 'NaN'::real GROUP BY 1
"""


def _frame(rows: Sequence[Any]) -> pd.DataFrame:
    index = pd.DatetimeIndex([pd.Timestamp(r.day) for r in rows], name="day")
    return pd.DataFrame(
        {"num": [float(r.num) for r in rows], "n": [int(r.n) for r in rows]}, index=index
    ).sort_index()


def pair_days(
    engine: Engine,
    cfg: AppConfig,
    region: str,
    query: str,
    runs: Sequence[int],
    first: pd.Timestamp,
    last: pd.Timestamp,
) -> pd.DataFrame:
    """``ACCURACY_SQL`` or ``COVERAGE_SQL`` of the NEM days first..last: num and n per day."""
    lo, hi = day_start(first), day_start(last + DAY)
    horizon = cfg.forecast.horizon_steps * INTERVAL
    with engine.begin() as conn:
        # One process per query: parallel workers share the container's 64 MB of /dev/shm,
        # which a few of these at once exhaust. No nested loop: with one table's statistics
        # behind the other's, the planner chose one that ran for over a minute. And a limit,
        # so a bad plan can never hold up the worker's next tick for long.
        for setting in (
            "max_parallel_workers_per_gather = 0",
            "enable_nestloop = off",
            "statement_timeout = '60s'",
        ):
            conn.execute(text(f"SET LOCAL {setting}"))
        rows = conn.execute(
            text(query),
            {
                "tz": NEM_SQL,
                "runs": [int(r) for r in runs],
                "region": region,
                "lo": lo.to_pydatetime(),
                "hi": hi.to_pydatetime(),
                "issued": (lo - horizon).to_pydatetime(),
            },
        ).all()
    return _frame(rows)


def alert_days(ends: pd.DatetimeIndex, p: np.ndarray, limit: float) -> pd.DataFrame:
    """Per NEM day, the scored intervals (a p-value exists) and those with p <= ``limit``."""
    scored = np.isfinite(p)
    frame = pd.DataFrame(
        {"num": (scored & (np.where(scored, p, 1.0) <= limit)).astype(float), "n": scored},
        index=nem_day(ends).rename("day"),
    )
    return frame.groupby(level="day").sum().astype({"n": int})


def rolling_ratio(days: pd.DataFrame, window: int) -> pd.Series:
    """num / n pooled over each ``window`` consecutive days; a missing day gives no value."""
    if days.empty:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([], name="day"))
    full = days.reindex(pd.date_range(days.index[0], days.index[-1], freq="D", name="day"))
    sums = full.rolling(window, min_periods=window).sum()
    return (sums["num"] / sums["n"].where(sums["n"] > 0)).dropna()


# --------------------------------------------------------------------------- drift


@dataclass(frozen=True)
class DayValues:
    """One input's values in time order, with each value's NEM day."""

    day: np.ndarray  # datetime64[D], ascending
    value: np.ndarray

    @classmethod
    def of(cls, days: pd.DatetimeIndex, values: np.ndarray) -> DayValues:
        keep = np.isfinite(values)
        d = days.to_numpy().astype("datetime64[D]")[keep]
        if (np.diff(d) < np.timedelta64(0, "D")).any():
            raise ValueError("drift values must be in time order")
        return cls(d, values[keep].astype(float))

    def between(self, first: pd.Timestamp, last: pd.Timestamp) -> DayValues:
        """The values of the days first..last."""
        a = np.searchsorted(self.day, np.datetime64(first, "D"), side="left")
        b = np.searchsorted(self.day, np.datetime64(last, "D"), side="right")
        return DayValues(self.day[a:b], self.value[a:b])


def psi(reference: np.ndarray, current: np.ndarray, bins: int) -> float:
    """The population stability index over the reference's ``bins`` quantile bins."""
    if not len(reference) or not len(current):
        raise ValueError("PSI needs values on both sides")
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)[1:-1]))

    def shares(x: np.ndarray) -> np.ndarray:
        counts = np.bincount(np.searchsorted(edges, x, side="left"), minlength=len(edges) + 1)
        return np.maximum(counts / len(x), PSI_FLOOR)

    ref, cur = shares(reference), shares(current)
    return float(((cur - ref) * np.log(cur / ref)).sum())


def in_season(days: np.ndarray, centre: pd.Timestamp, half: int) -> np.ndarray:
    """Which ``days`` (datetime64[D]) fall within ``half`` days of ``centre``'s day of year."""
    doy = (days - days.astype("datetime64[Y]").astype("datetime64[D]")).astype(int) + 1
    gap = np.abs(doy - centre.day_of_year)
    return np.asarray(np.minimum(gap, 365 - gap) <= half)


def drift_value(
    values: DayValues, day: pd.Timestamp, retrain: pd.Timestamp, cfg: AppConfig
) -> float | None:
    """PSI of the window ending with ``day`` against the same season of the data before
    ``retrain`` (the serving retrain's NEM date); None unless every day of the window has
    values."""
    d = cfg.live.monitor.drift
    first = day - (d.window_days - 1) * DAY
    current = values.between(first, day)
    if len(np.unique(current.day)) != d.window_days:
        return None
    before = values.day < np.datetime64(retrain, "D")
    season = before & in_season(values.day, first + (d.window_days // 2) * DAY, d.season_days)
    if not season.any():
        return None
    return psi(values.value[season], current.value, d.bins)


def drift_inputs(engine: Engine, cfg: AppConfig, region: str) -> dict[str, DayValues]:
    """The monitored inputs over the whole stored series."""
    weights = cfg.weather.site_weights(region)
    with engine.connect() as conn:
        market = conn.execute(
            text(
                "SELECT interval_end AS time, total_demand_mw AS value FROM market_intervals "
                "WHERE region_id = :r AND total_demand_mw IS NOT NULL ORDER BY interval_end"
            ),
            {"r": region},
        ).all()
        # An hour counts only with every site's value. The hour labelled t is taken as the
        # day holding t (temperature is instantaneous).
        temperature = conn.execute(
            text(
                """
                SELECT f.valid_time AS time, sum(f.temperature_2m * w.weight) AS value
                FROM weather_forecasts f
                JOIN unnest(CAST(:sites AS text[]), CAST(:weights AS float8[]))
                     AS w (site_id, weight) USING (site_id)
                WHERE f.model = :model AND f.offset_days = :offset
                  AND f.temperature_2m IS NOT NULL
                GROUP BY f.valid_time HAVING count(*) = :n ORDER BY f.valid_time
                """
            ),
            {
                "sites": list(weights),
                "weights": list(weights.values()),
                "n": len(weights),
                "model": cfg.weather.forecasts.model,
                "offset": min(cfg.weather.forecasts.offsets_days),
            },
        ).all()

    def times(rows: Sequence[Any]) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(pd.to_datetime([r.time for r in rows], utc=True))

    def values(rows: Sequence[Any]) -> np.ndarray:
        return np.array([r.value for r in rows], dtype=float)

    return {
        "demand": DayValues.of(nem_day(times(market)), values(market)),
        "temperature": DayValues.of(nem_day(times(temperature) + INTERVAL), values(temperature)),
    }


# --------------------------------------------------------------------------- the limits


@dataclass(frozen=True)
class History:
    """The seen data the limits come from: each metric's daily values."""

    accuracy: dict[str, pd.Series]  # split -> rolling MAE
    coverage: dict[str, pd.Series]  # split -> rolling 80% coverage
    alerts: dict[str, pd.Series]  # detector -> rolling share, development then holdout
    drift: dict[str, pd.Series]  # input -> PSI of each holdout day
    holdout: tuple[pd.Timestamp, pd.Timestamp]  # its first and last NEM day


def published_run(engine: Engine, region: str, product: str, split: str) -> int:
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT DISTINCT run_id FROM publications WHERE region_id = :r "
                "AND product = :p AND split = :s AND status = 'success'"
            ),
            {"r": region, "p": product, "s": split},
        ).all()
    if len(rows) != 1:
        raise LookupError(f"expected one published {split} run of {product}, found {len(rows)}")
    return int(rows[0].run_id)


def holdout_days(cfg: AppConfig) -> tuple[pd.Timestamp, pd.Timestamp]:
    """The holdout's first and last NEM day."""
    end = cfg.backtest.holdout_end
    if end is None:
        raise ValueError("backtest.holdout_end is not set")
    return pd.Timestamp(cfg.backtest.holdout_start), pd.Timestamp(end) - DAY


def alert_series(engine: Engine, cfg: AppConfig, region: str) -> dict[str, pd.Series]:
    """Each calibrated v2 detector's rolling share over its scored development period and the
    holdout (runs 106 and 108: the holdout run is one continuous run whose development part
    equals the development run)."""
    from gridcast.anomalies.recipe import recipe_for
    from gridcast.anomalies.report import load_run

    m = cfg.live.monitor.alert_rate
    dev = load_run(engine, cfg, region, 2, "dev").intervals
    whole = load_run(engine, cfg, region, 2, "holdout").intervals
    ends = pd.DatetimeIndex(pd.to_datetime(whole["interval_end"], utc=True))
    dev_ends = pd.DatetimeIndex(pd.to_datetime(dev["interval_end"], utc=True))
    out = {}
    for name in recipe_for(cfg, 2).detectors:
        scored = dev_ends[dev[f"{name}__in_period"].to_numpy(bool)]
        after = ends >= scored[0]
        inside = after & (ends.isin(scored) | whole[f"{name}__in_period"].to_numpy(bool))
        if not (inside == after).all():
            raise ValueError(f"{name}: development and holdout do not join")
        days = alert_days(ends[after], whole[f"{name}__p"].to_numpy(float)[after], m.p)
        out[name] = rolling_ratio(days, m.window_days)
    return out


def drift_history(engine: Engine, cfg: AppConfig, region: str) -> dict[str, pd.Series]:
    from gridcast.live.continuation import scheduled_retrains

    first, last = holdout_days(cfg)
    retrains = pd.DatetimeIndex(
        [t.tz_convert(NEM_TZ).tz_localize(None) for t in scheduled_retrains(cfg, day_start(last))]
    )
    out = {}
    for name, values in drift_inputs(engine, cfg, region).items():
        got = {}
        for day in pd.date_range(first, last, freq="D"):
            v = drift_value(values, day, retrains[retrains <= day][-1], cfg)
            if v is None:
                raise ValueError(f"drift of {name} has no value on {day.date()}")
            got[day] = v
        out[name] = pd.Series(got)
    return out


def history(engine: Engine, cfg: AppConfig, region: str) -> History:
    """Every metric over the development and holdout outputs (independent parts, in
    parallel). Nothing after the holdout is read into a metric."""
    mon = cfg.live.monitor
    dev_days = (pd.Timestamp(cfg.backtest.eval_start), holdout_days(cfg)[0] - DAY)
    spans = {"dev": dev_days, "holdout": holdout_days(cfg)}

    def pairs(query: str, product: str, split: str, window: int) -> pd.Series:
        run = published_run(engine, region, product, split)
        return rolling_ratio(pair_days(engine, cfg, region, query, [run], *spans[split]), window)

    with ThreadPoolExecutor(max_workers=6) as pool:
        acc = {
            s: pool.submit(pairs, ACCURACY_SQL, "demand_point", s, mon.accuracy.window_days)
            for s in spans
        }
        cov = {
            s: pool.submit(pairs, COVERAGE_SQL, "demand_interval", s, mon.coverage.window_days)
            for s in spans
        }
        alerts = pool.submit(alert_series, engine, cfg, region)
        drift = pool.submit(drift_history, engine, cfg, region)
        return History(
            accuracy={s: f.result() for s, f in acc.items()},
            coverage={s: f.result() for s, f in cov.items()},
            alerts=alerts.result(),
            drift=drift.result(),
            holdout=holdout_days(cfg),
        )


def compute_limits(cfg: AppConfig, seen: History) -> dict[str, Any]:
    """The limits of §2.5 from the seen data, rounded as ``configs/base.yaml`` holds them."""
    mon = cfg.live.monitor
    lo_q, hi_q = mon.coverage.quantiles
    acc, cov = seen.accuracy["holdout"], seen.coverage["holdout"]
    return {
        "accuracy": {"upper": round(float(acc.quantile(mon.accuracy.quantile)), 1)},
        "coverage": {
            "lower": round(float(cov.quantile(lo_q)), 4),
            "upper": round(float(cov.quantile(hi_q)), 4),
        },
        "alert_rate": {
            "upper": {
                k: round(float(s.quantile(mon.alert_rate.quantile)), 4)
                for k, s in seen.alerts.items()
            }
        },
        "drift": {
            "upper": {
                k: round(float(s.quantile(mon.drift.quantile)), 3) for k, s in seen.drift.items()
            }
        },
    }


def configured_limits(cfg: AppConfig) -> dict[str, Any]:
    mon = cfg.live.monitor
    return {
        "accuracy": {"upper": mon.accuracy.upper},
        "coverage": {"lower": mon.coverage.lower, "upper": mon.coverage.upper},
        "alert_rate": {"upper": dict(mon.alert_rate.upper)},
        "drift": {"upper": dict(mon.drift.upper)},
    }
