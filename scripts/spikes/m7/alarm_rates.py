"""M7 step 5: how often would the alarms of m7_plan.md §2.5 have fired on seen data?

usage: uv run python scripts/spikes/m7/alarm_rates.py

Read-only, on the development and holdout outputs only (nothing after 30 Sep 2026). It
compares the rules planned on 2026-12-13 with the ones chosen in step 5's question round
(2026-12-23), through the live code (``gridcast.live.metrics``). The result is printed and
written to ``<data root>/interim/m7_step5/alarm_rates.json``. The planned drift rule is
measured on GFS temperature, demand and price.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import text

from gridcast.config import AppConfig, load_config
from gridcast.database.engine import get_engine
from gridcast.live import metrics as mx
from gridcast.live.continuation import scheduled_retrains
from gridcast.timeutils import NEM_TZ

REGION = "VIC1"
A1_BAND = (0.005, 0.02)  # A1's band, the planned alert_rate rule
PLANNED_PSI, PLANNED_DAYS = 0.25, 7
P_MONTHS = (10, 11, 12, 1, 2)  # P's months


def fires(mask: pd.Series) -> dict[str, Any]:
    start = mask & ~mask.shift(fill_value=False)
    return {"days": int(mask.sum()), "of": len(mask), "share": round(float(mask.mean()), 4),
            "spells": int(start.sum())}  # fmt: skip


def outside(s: pd.Series, lo: float | None, hi: float) -> pd.Series:
    return (s > hi) | (s < lo) if lo is not None else s > hi


def planned_drift(cfg: AppConfig, values: mx.DayValues) -> pd.Series:
    first, last = mx.holdout_days(cfg)
    schedule = scheduled_retrains(cfg, mx.day_start(last))
    retrains = pd.DatetimeIndex([t.tz_convert(NEM_TZ).tz_localize(None) for t in schedule])
    out = {}
    for day in pd.date_range(first, last, freq="D"):
        cut = np.datetime64(retrains[retrains <= day][-1], "D")
        window = values.between(day - (PLANNED_DAYS - 1) * mx.DAY, day)
        out[day] = mx.psi(values.value[values.day < cut], window.value, cfg.live.monitor.drift.bins)
    return pd.Series(out)


def main() -> None:
    cfg, engine = load_config(), get_engine()
    mon = cfg.live.monitor
    seen = mx.history(engine, cfg, REGION)
    first, _ = seen.holdout
    result: dict[str, Any] = {}
    for name, by, lo, hi in (
        ("accuracy", seen.accuracy, None, mon.accuracy.upper),
        ("coverage", seen.coverage, mon.coverage.lower, mon.coverage.upper),
    ):
        result[name] = {}
        for split, s in by.items():
            f = outside(s, lo, hi)
            in_p = f[f.index.month.isin(P_MONTHS)]
            result[name][split] = {**fires(f), "oct_to_feb": fires(in_p)}
    planned, chosen, dev_only = {}, {}, {}
    any_planned, any_chosen, any_dev_only = [], [], []
    for d, s in seen.alerts.items():
        hold = s[s.index >= first + (mon.alert_rate.window_days - 1) * mx.DAY]
        dev = s[s.index < first]
        a = outside(hold, *A1_BAND)
        b = outside(hold, None, mon.alert_rate.upper[d])
        c = outside(hold, None, float(dev.quantile(mon.alert_rate.quantile)))
        planned[d], chosen[d], dev_only[d] = fires(a), fires(b), fires(c)
        any_planned.append(a), any_chosen.append(b), any_dev_only.append(c)
    result["alert_rate"] = {
        "planned_band": {**planned, "any": fires(pd.concat(any_planned, axis=1).any(axis=1))},
        "chosen": {**chosen, "any": fires(pd.concat(any_chosen, axis=1).any(axis=1))},
        "limits_from_development_only": {
            **dev_only, "any": fires(pd.concat(any_dev_only, axis=1).any(axis=1))},
    }  # fmt: skip
    values = mx.drift_inputs(engine, cfg, REGION)
    with engine.connect() as conn:
        price = conn.execute(
            text("SELECT interval_end AS time, rrp_aud_mwh AS value FROM market_intervals WHERE "
                 "region_id = :r AND rrp_aud_mwh IS NOT NULL AND interval_end <= :hi ORDER BY 1"),
            {"r": REGION, "hi": mx.day_start(cfg.live.start).to_pydatetime()},
        ).all()  # fmt: skip
    times = pd.DatetimeIndex(pd.to_datetime([r.time for r in price], utc=True))
    values["price"] = mx.DayValues.of(mx.nem_day(times), np.array([r.value for r in price], float))
    result["drift"] = {
        "planned": {k: fires(planned_drift(cfg, v) >= PLANNED_PSI) for k, v in values.items()},
        "chosen": {k: fires(s > mon.drift.upper[k]) for k, s in seen.drift.items()},
    }
    out = cfg.data_root() / "interim" / "m7_step5" / "alarm_rates.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=1))
    print(f"written to {out}")


if __name__ == "__main__":
    main()
