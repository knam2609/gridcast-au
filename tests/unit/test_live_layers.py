"""M7 step 2: where the as-received layer begins (config, migration 0010 and the guard)."""

from __future__ import annotations

import datetime as dt
import re

import pandas as pd
import pytest

from gridcast.config import PROJECT_ROOT, AppConfig, load_config
from gridcast.ingestion.daily import ingest_daily
from gridcast.ingestion.generation import ingest_generation_daily, ingest_generation_range
from gridcast.ingestion.pipeline import ingest_range
from gridcast.ingestion.weather import ingest_weather_range
from gridcast.live.layers import (
    LayerGuardError,
    first_interval_end,
    first_issue_time,
    guard_before_layer,
    split_run_init,
)
from gridcast.live.weather import RULE_LIVE

MIGRATION = PROJECT_ROOT / "sql" / "schema" / "0010_live_layers.up.sql"
RULE_MIGRATION = PROJECT_ROOT / "sql" / "schema" / "0014_weather_rule.up.sql"
UTC = dt.UTC


def _with_live(cfg: AppConfig, **changes: object) -> AppConfig:
    data = cfg.model_dump()
    data["live"] = {**data["live"], **changes}
    return AppConfig.model_validate(data)


def test_layer_boundaries() -> None:
    cfg = load_config()
    assert first_issue_time(cfg) == pd.Timestamp("2026-09-30 14:00", tz="UTC")
    assert first_interval_end(cfg) == pd.Timestamp("2026-09-30 14:05", tz="UTC")
    assert split_run_init(cfg) == pd.Timestamp("2026-09-30 12:00", tz="UTC")


def test_migration_uses_the_configured_boundaries() -> None:
    """The triggers and constraints of migration 0010 hard-code the config's boundaries."""
    cfg = load_config()
    sql = MIGRATION.read_text()
    stamps = {pd.Timestamp(s) for s in re.findall(r"'(\d{4}-\d\d-\d\d \d\d:\d\d\+00)'", sql)}
    stamps -= {pd.Timestamp("2000-01-01", tz="UTC")}  # date_bin's origin
    assert stamps == {first_issue_time(cfg), first_interval_end(cfg), split_run_init(cfg)}
    assert f"'run_init', '{split_run_init(cfg):%Y-%m-%d %H:%M}+00'" in sql
    assert f"'interval_end', '{first_interval_end(cfg):%Y-%m-%d %H:%M}+00'" in sql
    assert f"'valid_time', '{first_issue_time(cfg):%Y-%m-%d %H:%M}+00'" in sql
    assert f"available_at = run_init + interval '{cfg.live.backfill_delay_hours:g} hours'" in sql
    # The live rule's minimum was 6 h until migration 0014, which adds the rule in use.
    assert "WHEN 'meta_30min' THEN available_at >= run_init + interval '6 hours'" in sql
    minimum = f"interval '{cfg.live.gfs_meta.min_delay_hours:g} hours'"
    rule = f"WHEN '{RULE_LIVE}' THEN available_at >= run_init + {minimum}"
    assert rule in RULE_MIGRATION.read_text()


@pytest.mark.parametrize(
    ("split", "message"),
    [
        # 30 Sep 06Z + 6 h = 12:00 UTC: the holdout's last issue time (13:30 UTC) reads it
        (dt.datetime(2026, 9, 30, 6, tzinfo=UTC), "holdout issue time could read"),
        # the run before (30 Sep 12Z) is usable under 8 h only at 20:00 UTC
        (dt.datetime(2026, 9, 30, 18, tzinfo=UTC), "not usable by P's first issue time"),
        (dt.datetime(2026, 9, 30, 13, tzinfo=UTC), "must be a GFS run time"),
    ],
)
def test_split_must_give_each_issue_time_its_rule(split: dt.datetime, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _with_live(load_config(), gfs_split_run_init=split)


def test_live_delays_never_shorter_than_m2s() -> None:
    cfg = load_config()
    with pytest.raises(ValueError, match="leakage"):
        _with_live(cfg, backfill_delay_hours=5)
    meta = {**cfg.live.gfs_meta.model_dump(), "min_delay_hours": 5}
    with pytest.raises(ValueError, match="shorter than M2's delay"):
        _with_live(cfg, gfs_meta=meta)


def test_live_start_is_the_holdout_end() -> None:
    with pytest.raises(ValueError, match="holdout_end"):
        _with_live(load_config(), start=dt.date(2026, 11, 1))


def test_guard() -> None:
    cfg = load_config()
    guard_before_layer(cfg, dt.date(2026, 9, 30), "x")
    with pytest.raises(LayerGuardError, match="ingest-received"):
        guard_before_layer(cfg, dt.date(2026, 10, 1), "x")


def test_milestone_loaders_stop_before_the_layer() -> None:
    """Every milestone 1-2 loader refuses before touching the network or the database."""
    cfg = load_config()
    oct_ = dt.date(2026, 10, 1)
    sep = dt.date(2026, 9, 1)
    engine = None  # never reached
    with pytest.raises(LayerGuardError):
        ingest_range(engine, cfg, sep, oct_, ["VIC1"])  # type: ignore[arg-type]
    with pytest.raises(LayerGuardError):
        ingest_generation_range(engine, cfg, oct_, oct_, ["VIC1"])  # type: ignore[arg-type]
    with pytest.raises(LayerGuardError):
        ingest_daily(engine, cfg, [oct_], sep, ["VIC1"])  # type: ignore[arg-type]
    with pytest.raises(LayerGuardError):
        ingest_generation_daily(engine, cfg, [oct_], sep, ["VIC1"])  # type: ignore[arg-type]
    with pytest.raises(LayerGuardError):
        ingest_weather_range(engine, cfg, sep, oct_)  # type: ignore[arg-type]
