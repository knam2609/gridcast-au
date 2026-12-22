"""Where M7's as-received layer begins (docs/plans/m7_plan.md §2.2, §1 "Decided in step 2").

The layer is the rows stored after the M2-M4 holdout, in the milestone 1-2 tables:

* market and generation rows from the first interval of ``live.start`` (NEM);
* GFS forecast rows of the runs initialised from ``live.gfs_split_run_init``;
* ERA5 rows from ``live.start`` 00:00 NEM.

Migration 0010 refuses any change to those rows. The milestone 1-2 loaders (MMSDM months,
NEMWeb's daily reports as M2 loaded them, Open-Meteo months) stop before the layer; the M7
loaders write it, and MMSDM's months after the holdout go to the official tables.
"""

from __future__ import annotations

import datetime as dt

import pandas as pd

from gridcast.config import AppConfig
from gridcast.timeutils import INTERVAL, NEM_TZ


class LayerGuardError(ValueError):
    """A milestone 1-2 loader was asked to write into the as-received layer."""


def first_issue_time(cfg: AppConfig) -> pd.Timestamp:
    """P's first issue time (UTC): ``live.start`` 00:00 NEM."""
    start = dt.datetime.combine(cfg.live.start, dt.time(), tzinfo=NEM_TZ)
    return pd.Timestamp(start).tz_convert("UTC")


def first_interval_end(cfg: AppConfig) -> pd.Timestamp:
    """The first market interval of the layer (UTC ``interval_end``)."""
    return first_issue_time(cfg) + INTERVAL


def split_run_init(cfg: AppConfig) -> pd.Timestamp:
    """The first GFS run of the layer (UTC)."""
    return pd.Timestamp(cfg.live.gfs_split_run_init).tz_convert("UTC")


def month_last_day(month: dt.date) -> dt.date:
    nxt = (month.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
    return nxt - dt.timedelta(days=1)


def guard_before_layer(cfg: AppConfig, last_day: dt.date, loader: str) -> None:
    """Refuse a milestone 1-2 load that reaches NEM day ``cfg.live.start`` or later."""
    if last_day >= cfg.live.start:
        raise LayerGuardError(
            f"{loader} loads only days before {cfg.live.start} (NEM time). From that day the "
            "as-received layer is written by `gridcast ingest-received`, and MMSDM's months go "
            "to the official tables through `gridcast ingest-official` "
            "(docs/plans/m7_plan.md §2.2)"
        )
