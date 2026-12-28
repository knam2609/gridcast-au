"""As-received GFS forecasts and ERA5 (M7 plan §2.2; §1 "Decided in step 1" and "in step 2").

**GFS** (``weather_forecasts``), runs from ``live.gfs_split_run_init`` on. Open-Meteo's
Previous Runs API serves ``previous_dayK`` at valid hour *t* from the run initialised at
``floor_6h(t − 24·K h)``, so run *R* supplies the valid hours ``[R + 24·K h, R + 24·K h + 6 h)``
of each offset *K*. Until a run is published the API serves a fill-in instead, and nothing
in a response tells the two apart (step 1), so a run is stored only once it is known to be
published:

* **backfill** (source ``open_meteo_backfill``, rule ``fixed_8h``): runs at least
  ``live.backfill_min_run_age_hours`` old at the fetch, stored with
  ``available_at = run_init + live.backfill_delay_hours``;
* **live** (source ``open_meteo_live``, rule ``meta_30min_9h``): every check reads both GFS
  domains' ``meta.json`` and records when each first listed a run (``gfs_run_listings``). A
  run is stored once both domains have listed it, or a later run, for
  ``live.gfs_meta.wait_minutes``, and never before ``run_init + min_delay_hours``, with
  ``available_at`` = the time of that check. Rows with the rule ``meta_30min`` were stored
  before step 6 (2026-12-28), when the minimum was 6 h; two of those runs were stored before
  the API had switched, and migration 0014 replaced them with their refetch.

**The handover** (step 4, §1 "Decided in step 4"): the live poller starts before go-live. A run
usable under the backfill's rule by the poller's first metadata read (the earliest listing
recorded) stays the backfill's, stored once it is a day old; every later run follows the live
rule. Before the first read, every run is the backfill's.

**ERA5** (``weather_observations``): the hours after the last stored one, about 5 days late.
Only complete hours (every variable) are stored, in order, so a later fill-in of a partial
hour is never a silent change.

Rows are inserted once and never changed. A later fetch of stored keys (the 6-hour GFS
refetch, ERA5's revisions, the judgment) is kept in full in the fetch logs and compared there.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import pandas as pd
import pandera.errors as pe
from sqlalchemy import Engine, text

from gridcast.config import WEATHER_VARIABLES, AppConfig
from gridcast.database.load import (
    WEATHER_FORECAST_COLUMNS,
    WEATHER_OBSERVATION_COLUMNS,
    append_rows,
    ensure_regions,
    ensure_weather_sites,
    finish_ingestion_run,
    insert_new,
    start_ingestion_run,
)
from gridcast.ingestion.open_meteo import OpenMeteoClient, OpenMeteoRequest, OpenMeteoResponse
from gridcast.ingestion.weather import (
    clip_artefacts,
    forecast_column,
    parse_forecasts,
    parse_observations,
)
from gridcast.live.layers import first_issue_time, split_run_init
from gridcast.logs import get_logger
from gridcast.timeutils import NEM_TZ
from gridcast.validation.schemas import (
    summarise_schema_errors,
    weather_forecasts_schema,
    weather_observations_schema,
)

log = get_logger(__name__)

SOURCE_BACKFILL = "open_meteo_backfill"
SOURCE_LIVE = "open_meteo_live"
SOURCE_JUDGMENT = "open_meteo_judgment"
RULE_BACKFILL = "fixed_8h"
RULE_LIVE = "meta_30min_9h"
LIVE_RULES = ("meta_30min", RULE_LIVE)  # with the rule used before step 6's 9 h minimum
Purpose = Literal["refetch", "judgment"]
HOUR = pd.Timedelta(hours=1)
FORECAST_KEY = ("model", "site_id", "offset_days", "valid_time")
OBSERVATION_KEY = ("model", "site_id", "valid_time")
STORED_FORECAST_COLUMNS = (*WEATHER_FORECAST_COLUMNS, "availability_rule")
FETCH_FORECAST_COLUMNS = (
    "model",
    "site_id",
    "offset_days",
    "valid_time",
    "run_init",
    *WEATHER_VARIABLES,
    "purpose",
    "fetched_at",
)
FETCH_OBSERVATION_COLUMNS = (
    "model",
    "site_id",
    "valid_time",
    *WEATHER_VARIABLES,
    "purpose",
    "fetched_at",
)


@dataclass(frozen=True, slots=True)
class WeatherLoad:
    """One ingestion run of the weather layer."""

    source: str
    dataset: str
    run_id: int
    rows: int
    inserted: int
    runs: tuple[pd.Timestamp, ...] = ()  # GFS runs covered
    differing: int | None = None  # refetches: keys whose values differ from the stored row


def _now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


def _period(ts: pd.Timestamp) -> dt.date:
    """NEM month of a UTC time (for ``ingestion_runs.period_month``)."""
    return ts.tz_convert(NEM_TZ).date().replace(day=1)


def run_grid(cfg: AppConfig, runs: Sequence[pd.Timestamp]) -> pd.DataFrame:
    """Every key the runs supply: one row per (site, offset, valid hour), with ``run_init``."""
    fc = cfg.weather.forecasts
    every = pd.Timedelta(fc.run_every)
    hours = range(int(every / HOUR))
    rows = [
        (site, k, run + pd.Timedelta(hours=24 * k) + h * HOUR, run)
        for run in runs
        for k in fc.offsets_days
        for site in cfg.weather.sites
        for h in hours
    ]
    return pd.DataFrame(rows, columns=["site_id", "offset_days", "valid_time", "run_init"])


def gfs_request(cfg: AppConfig, site_id: str, runs: Sequence[pd.Timestamp]) -> OpenMeteoRequest:
    """One Previous Runs request covering every valid hour the runs supply at a site."""
    w = cfg.weather
    grid = run_grid(cfg, runs)
    site = w.sites[site_id]
    return OpenMeteoRequest(
        api="previous_runs",
        model=w.forecasts.model,
        site_id=site_id,
        latitude=site.latitude,
        longitude=site.longitude,
        hourly=tuple(forecast_column(v, k) for k in w.forecasts.offsets_days for v in w.variables),
        start_date=grid["valid_time"].min().date(),
        end_date=grid["valid_time"].max().date(),
    )


def parse_runs(
    cfg: AppConfig, response: OpenMeteoResponse, runs: Sequence[pd.Timestamp]
) -> pd.DataFrame:
    """The rows of ``runs`` in a Previous Runs response, every key of the runs' grid
    included (all-missing keys keep NaN values), clipped as M2 clips them."""
    w = cfg.weather
    fc = w.forecasts
    req = response.request
    frame = parse_forecasts(
        response.payload,
        req.site_id,
        req.model,
        w.variables,
        fc.offsets_days,
        pd.Timedelta(fc.run_every),
        pd.Timedelta(fc.publication_delay),
    )
    grid = run_grid(cfg, runs)
    grid = grid[grid["site_id"] == req.site_id]
    keyed = grid.merge(
        frame.drop(columns=["model", "site_id", "available_at"]),
        on=["offset_days", "valid_time", "run_init"],
        how="left",
        validate="one_to_one",
    )
    keyed.insert(0, "model", req.model)
    keyed["offset_days"] = keyed["offset_days"].astype("int16")
    keyed, clipped = clip_artefacts(keyed, w.variables, w.clip_tolerance)
    if clipped:
        log.info("weather.clipped", site=req.site_id, clipped=clipped)
    return keyed.reset_index(drop=True)


def _validate_stored(cfg: AppConfig, frame: pd.DataFrame) -> pd.DataFrame:
    """M2's schema (run timing at M2's delay, bounds, duplicates) on the non-empty rows."""
    fc = cfg.weather.forecasts
    rows = frame[frame[list(WEATHER_VARIABLES)].notna().any(axis=1)].copy()
    rows["available_at"] = rows["run_init"] + pd.Timedelta(fc.publication_delay)
    schema = weather_forecasts_schema(
        list(cfg.weather.sites),
        fc.offsets_days,
        pd.Timedelta(fc.run_every),
        pd.Timedelta(fc.publication_delay),
    )
    try:
        return schema.validate(rows[list(WEATHER_FORECAST_COLUMNS)], lazy=True)
    except pe.SchemaErrors as exc:
        raise ValueError(f"schema validation failed: {summarise_schema_errors(exc)}") from exc


def fetch_runs(
    cfg: AppConfig, client: OpenMeteoClient, runs: Sequence[pd.Timestamp]
) -> tuple[pd.DataFrame, list[dict[str, Any]], pd.Timestamp]:
    """Every site's rows of ``runs`` (fresh, never from the cache), the lineage records and
    the time of the last response."""
    parts, records = [], []
    for site_id in cfg.weather.sites:
        response = client.fetch(gfs_request(cfg, site_id, runs), refresh=True)
        records.append(response.record())
        parts.append(parse_runs(cfg, response, runs))
    return pd.concat(parts, ignore_index=True), records, _now()


def _keys_stored(engine: Engine, cfg: AppConfig, first: pd.Timestamp) -> dict[pd.Timestamp, bool]:
    """GFS runs from ``first`` with a stored row, and whether every key of each is stored."""
    fc = cfg.weather.forecasts
    full = len(cfg.weather.sites) * len(fc.offsets_days) * int(pd.Timedelta(fc.run_every) / HOUR)
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                """
                SELECT run_init, count(*) = :full AS whole FROM weather_forecasts
                WHERE model = :model AND run_init >= :first GROUP BY run_init
                """
            ),
            {"model": fc.model, "first": first.to_pydatetime(), "full": full},
        ).all()
    return {pd.Timestamp(r.run_init).tz_convert("UTC"): bool(r.whole) for r in rows}


def stored_runs(engine: Engine, cfg: AppConfig, first: pd.Timestamp) -> set[pd.Timestamp]:
    """GFS runs from ``first`` whose every key is stored. All-missing keys are never stored:
    a run with one is fetched again, and only what it was missing is added."""
    return {run for run, whole in _keys_stored(engine, cfg, first).items() if whole}


def _not_stored(engine: Engine, frame: pd.DataFrame, runs: Sequence[pd.Timestamp]) -> pd.DataFrame:
    """The rows of ``frame`` whose key is not stored yet."""
    with engine.connect() as conn:
        held = {
            (r.model, r.site_id, int(r.offset_days), pd.Timestamp(r.valid_time))
            for r in conn.execute(
                text(
                    "SELECT model, site_id, offset_days, valid_time FROM weather_forecasts "
                    "WHERE run_init = ANY(:runs)"
                ),
                {"runs": [r.to_pydatetime() for r in runs]},
            )
        }
    keys = zip(
        frame["model"], frame["site_id"], frame["offset_days"], frame["valid_time"], strict=True
    )
    new = [(m, s, int(k), pd.Timestamp(t)) not in held for m, s, k, t in keys]
    return frame[new].reset_index(drop=True)


def _store_forecasts(
    engine: Engine,
    cfg: AppConfig,
    source: str,
    frame: pd.DataFrame,
    records: list[dict[str, Any]],
    runs: Sequence[pd.Timestamp],
) -> WeatherLoad:
    with engine.begin() as conn:
        ensure_regions(conn, cfg)
        ensure_weather_sites(conn, cfg)
        run_id = start_ingestion_run(conn, source, "weather_forecasts", _period(min(runs)))
    try:
        with engine.begin() as conn:
            inserted, _ = insert_new(
                conn, "weather_forecasts", frame, STORED_FORECAST_COLUMNS, FORECAST_KEY, run_id
            )
            finish_ingestion_run(
                conn,
                run_id,
                status="success",
                files=records,
                rows_parsed=len(frame),
                duplicates_dropped=0,
                rows_loaded=inserted,
            )
    except Exception as exc:
        with engine.begin() as conn:
            finish_ingestion_run(
                conn,
                run_id,
                status="failed",
                files=records,
                error=f"{type(exc).__name__}: {exc}"[:4000],
            )
        raise
    log.info("weather.stored", source=source, runs=len(runs), rows=len(frame), inserted=inserted)
    return WeatherLoad(source, "weather_forecasts", run_id, len(frame), inserted, tuple(runs))


def feeds_start(engine: Engine) -> pd.Timestamp | None:
    """The live poller's first metadata read (the earliest listing recorded), if any."""
    with engine.connect() as conn:
        first = conn.execute(text("SELECT min(first_listed_at) FROM gfs_run_listings")).scalar()
    return None if first is None else pd.Timestamp(first).tz_convert("UTC")


def handover_run(cfg: AppConfig, start: pd.Timestamp | None) -> pd.Timestamp | None:
    """The newest run the backfill keeps: usable under its rule by ``start``, the poller's
    first metadata read. ``None`` before the poller has read any (no bound)."""
    if start is None:
        return None
    every = pd.Timedelta(cfg.weather.forecasts.run_every)
    return (start - pd.Timedelta(hours=cfg.live.backfill_delay_hours)).floor(every)


def backfill_runs(
    cfg: AppConfig, now: pd.Timestamp, last: pd.Timestamp | None = None
) -> list[pd.Timestamp]:
    """Every run from the split up to the newest one at least the minimum age old, and no
    later than ``last`` (the handover) if given."""
    every = pd.Timedelta(cfg.weather.forecasts.run_every)
    newest = (now - pd.Timedelta(hours=cfg.live.backfill_min_run_age_hours)).floor(every)
    if last is not None:
        newest = min(newest, last)
    first = split_run_init(cfg)
    if newest < first:
        return []
    return list(pd.date_range(first, newest, freq=every))


def backfill_gfs(
    engine: Engine,
    cfg: AppConfig,
    client: OpenMeteoClient,
    now: pd.Timestamp | None = None,
    max_runs: int = 40,
) -> list[WeatherLoad]:
    """Store every run of the backfill not stored yet, ``max_runs`` per request, under
    ``fixed_8h``: runs a day old, up to the handover once the live poller has started."""
    now = now or _now()
    done = stored_runs(engine, cfg, split_run_init(cfg))
    last = handover_run(cfg, feeds_start(engine))
    todo = [r for r in backfill_runs(cfg, now, last) if r not in done]
    loads = []
    delay = pd.Timedelta(hours=cfg.live.backfill_delay_hours)
    for i in range(0, len(todo), max_runs):
        runs = todo[i : i + max_runs]
        frame, records, _ = fetch_runs(cfg, client, runs)
        rows = _validate_stored(cfg, frame)
        rows["available_at"] = rows["run_init"] + delay
        rows["availability_rule"] = RULE_BACKFILL
        loads.append(_store_forecasts(engine, cfg, SOURCE_BACKFILL, rows, records, runs))
    return loads


# --- The live rule ----------------------------------------------------------------------------


def parse_meta(payload: dict[str, Any]) -> tuple[pd.Timestamp, pd.Timestamp | None]:
    """A domain's latest run and the availability time its metadata claims (backdated)."""
    init = payload.get("last_run_initialisation_time")
    if not isinstance(init, int | float):
        raise ValueError("meta.json has no last_run_initialisation_time")
    claimed = payload.get("last_run_availability_time")
    return (
        pd.Timestamp(init, unit="s", tz="UTC"),
        pd.Timestamp(claimed, unit="s", tz="UTC") if isinstance(claimed, int | float) else None,
    )


def record_listings(
    engine: Engine, cfg: AppConfig, client: OpenMeteoClient, now: pd.Timestamp | None = None
) -> dict[str, pd.Timestamp]:
    """Read every domain's metadata once; record a run the first time a domain lists it."""
    now = now or _now()
    latest = {}
    for domain in cfg.live.gfs_meta.domains:
        run, claimed = parse_meta(client.get_json(cfg.live.gfs_meta.url.format(domain=domain)))
        latest[domain] = run
        with engine.begin() as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO gfs_run_listings (domain, run_init, first_listed_at,
                                                  claimed_available_at)
                    VALUES (:domain, :run, :now, :claimed)
                    ON CONFLICT (domain, run_init) DO NOTHING
                    """
                ),
                {
                    "domain": domain,
                    "run": run.to_pydatetime(),
                    "now": now.to_pydatetime(),
                    "claimed": claimed.to_pydatetime() if claimed is not None else None,
                },
            )
    return latest


def due_live_runs(engine: Engine, cfg: AppConfig, now: pd.Timestamp) -> list[pd.Timestamp]:
    """Runs not stored yet that the live rule allows at ``now``.

    A run is due once every domain has listed it, or a later run, at least ``wait_minutes``
    before ``now``, and ``now`` is at least ``min_delay_hours`` after its initialisation. A
    run whose own listing was missed (the worker was down) is due once a later one is
    listed: it was published, and it is stored late, at ``now``. Runs up to the handover
    are the backfill's, never due here.

    A run stored in part (the API had no value for some hour) is due again until it is whole
    or its last hour has passed, when no forecast can read what is missing.
    """
    meta = cfg.live.gfs_meta
    cutoff = now - pd.Timedelta(minutes=meta.wait_minutes)
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                """
                SELECT domain, max(run_init) AS latest
                FROM gfs_run_listings
                WHERE domain = ANY(:domains) AND first_listed_at <= :cutoff
                GROUP BY domain
                """
            ),
            {"domains": list(meta.domains), "cutoff": cutoff.to_pydatetime()},
        ).all()
    if len(rows) < len(meta.domains):
        return []
    newest = min(pd.Timestamp(r.latest).tz_convert("UTC") for r in rows)
    newest = min(
        newest,
        (now - pd.Timedelta(hours=meta.min_delay_hours)).floor(
            pd.Timedelta(cfg.weather.forecasts.run_every)
        ),
    )
    every = pd.Timedelta(cfg.weather.forecasts.run_every)
    first = split_run_init(cfg)
    last = handover_run(cfg, feeds_start(engine))
    if last is not None:
        first = max(first, last + every)
    if newest < first:
        return []
    reach = pd.Timedelta(days=max(cfg.weather.forecasts.offsets_days)) + every - HOUR
    done = {
        run
        for run, whole in _keys_stored(engine, cfg, first).items()
        if whole or now >= run + reach
    }
    return [r for r in pd.date_range(first, newest, freq=every) if r not in done]


def store_live_runs(
    engine: Engine,
    cfg: AppConfig,
    client: OpenMeteoClient,
    now: pd.Timestamp,
    runs: Sequence[pd.Timestamp],
) -> WeatherLoad | None:
    """Fetch and store ``runs`` under the live rule, with ``available_at = now`` (the time of
    the check that found them due). Of a run stored in part, only the missing keys are added:
    its stored rows keep their values and the time they became usable (a revision is the
    refetch's to find)."""
    if not runs:
        return None
    floor = max(runs) + pd.Timedelta(hours=cfg.live.gfs_meta.min_delay_hours)
    if now < floor:
        raise ValueError(f"run {max(runs)} cannot be stored before {floor}")
    frame, records, _ = fetch_runs(cfg, client, runs)
    rows = _not_stored(engine, _validate_stored(cfg, frame), runs)
    rows["available_at"] = now
    rows["availability_rule"] = RULE_LIVE
    return _store_forecasts(engine, cfg, SOURCE_LIVE, rows, records, runs)


# --- Refetches into the fetch log --------------------------------------------------------------


def due_refetches(engine: Engine, cfg: AppConfig, now: pd.Timestamp) -> list[pd.Timestamp]:
    """Runs stored under a live rule at least ``refetch_after_hours`` before ``now`` (by
    ``available_at``, the time of the check that stored them) and not refetched yet (the
    ``weather_revised`` alarm's input)."""
    cut = now - pd.Timedelta(hours=cfg.live.gfs_meta.refetch_after_hours)
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                """
                SELECT DISTINCT f.run_init
                FROM weather_forecasts f
                WHERE f.availability_rule = ANY(:rules) AND f.available_at <= :cut
                  AND NOT EXISTS (
                      SELECT 1 FROM weather_forecast_fetches x
                      WHERE x.model = f.model AND x.run_init = f.run_init
                        AND x.purpose = 'refetch')
                ORDER BY f.run_init
                """
            ),
            {"rules": list(LIVE_RULES), "cut": cut.to_pydatetime()},
        ).all()
    return [pd.Timestamp(r.run_init).tz_convert("UTC") for r in rows]


def refetch_gfs(
    engine: Engine,
    cfg: AppConfig,
    client: OpenMeteoClient,
    runs: Sequence[pd.Timestamp],
    purpose: Purpose,
    source: str,
) -> WeatherLoad:
    """Fetch stored runs again into ``weather_forecast_fetches`` (every key of the runs,
    all-missing ones included) and count the keys whose values differ from the stored rows
    (a key stored on one side only counts as differing)."""
    frame, records, fetched_at = fetch_runs(cfg, client, runs)
    frame["purpose"] = purpose
    frame["fetched_at"] = fetched_at
    with engine.begin() as conn:
        run_id = start_ingestion_run(conn, source, "weather_forecast_fetches", _period(min(runs)))
    with engine.begin() as conn:
        inserted = append_rows(
            conn, "weather_forecast_fetches", frame, FETCH_FORECAST_COLUMNS, run_id
        )
        differing = _forecast_differences(conn, run_id)
        finish_ingestion_run(
            conn,
            run_id,
            status="success",
            files=records,
            rows_parsed=len(frame),
            duplicates_dropped=0,
            rows_loaded=inserted,
        )
    log.info("weather.refetched", runs=len(runs), rows=len(frame), differing=differing)
    return WeatherLoad(
        source, "weather_forecast_fetches", run_id, len(frame), inserted, tuple(runs), differing
    )


def _values_differ(a: str, b: str) -> str:
    return " OR ".join(f"{a}.{v} IS DISTINCT FROM {b}.{v}" for v in WEATHER_VARIABLES)


def _forecast_differences(conn: Any, run_id: int) -> int:
    has_value = " OR ".join(f"f.{v} IS NOT NULL" for v in WEATHER_VARIABLES)
    return int(
        conn.execute(
            text(
                f"""
                SELECT count(*)
                FROM weather_forecast_fetches f
                LEFT JOIN weather_forecasts t USING (model, site_id, offset_days, valid_time)
                WHERE f.ingestion_run_id = :rid
                  AND ((t.valid_time IS NULL AND ({has_value}))
                       OR (t.valid_time IS NOT NULL AND ({_values_differ("f", "t")})))
                """
            ),
            {"rid": run_id},
        ).scalar_one()
    )


# --- ERA5 -----------------------------------------------------------------------------------


def era5_request(cfg: AppConfig, site_id: str, first: dt.date, last: dt.date) -> OpenMeteoRequest:
    w = cfg.weather
    site = w.sites[site_id]
    return OpenMeteoRequest(
        api="archive",
        model=w.observations.model,
        site_id=site_id,
        latitude=site.latitude,
        longitude=site.longitude,
        hourly=tuple(w.variables),
        start_date=first,
        end_date=last,
    )


def _fetch_era5(
    cfg: AppConfig, client: OpenMeteoClient, site_id: str, first: dt.date, last: dt.date
) -> tuple[pd.DataFrame, dict[str, Any]]:
    w = cfg.weather
    response = client.fetch(era5_request(cfg, site_id, first, last), refresh=True)
    frame = parse_observations(response.payload, site_id, w.observations.model, w.variables)
    frame, clipped = clip_artefacts(frame, w.variables, w.clip_tolerance)
    record = response.record() | {"clipped_values": clipped}
    return frame, record


def latest_era5(engine: Engine, cfg: AppConfig) -> dict[str, pd.Timestamp | None]:
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                """
                SELECT site_id, max(valid_time) AS latest FROM weather_observations
                WHERE model = :model GROUP BY site_id
                """
            ),
            {"model": cfg.weather.observations.model},
        ).all()
    found = {r.site_id: pd.Timestamp(r.latest).tz_convert("UTC") for r in rows}
    return {s: found.get(s) for s in cfg.weather.sites}


def complete_run(frame: pd.DataFrame, after: pd.Timestamp) -> pd.DataFrame:
    """The consecutive complete hours (every variable present) right after ``after``."""
    rows = frame[frame["valid_time"] > after].sort_values("valid_time").reset_index(drop=True)
    expected = after + HOUR * (rows.index.to_numpy() + 1)
    ok = rows[list(WEATHER_VARIABLES)].notna().all(axis=1).to_numpy() & (
        rows["valid_time"].to_numpy() == expected
    )
    n = int(ok.argmin()) if not ok.all() else len(ok)
    return rows.iloc[:n]


def ingest_era5(
    engine: Engine,
    cfg: AppConfig,
    client: OpenMeteoClient,
    today: dt.date | None = None,
    source: str = SOURCE_BACKFILL,
) -> WeatherLoad | None:
    """Store, for every site, the complete hours after its last stored ERA5 hour (from the
    layer's first hour if none), up to what the archive serves on ``today`` (UTC). The live
    worker records its loads under ``source`` = ``open_meteo_live``."""
    today = today or _now().date()
    start = first_issue_time(cfg) - HOUR
    parts, records = [], []
    for site_id, latest in latest_era5(engine, cfg).items():
        after = max(latest, start) if latest is not None else start
        frame, record = _fetch_era5(cfg, client, site_id, after.date(), today)
        records.append(record)
        parts.append(complete_run(frame, after))
    frame = pd.concat(parts, ignore_index=True)
    if frame.empty:
        return None
    try:
        frame = weather_observations_schema(list(cfg.weather.sites)).validate(frame, lazy=True)
    except pe.SchemaErrors as exc:
        raise ValueError(f"schema validation failed: {summarise_schema_errors(exc)}") from exc
    with engine.begin() as conn:
        ensure_regions(conn, cfg)
        ensure_weather_sites(conn, cfg)
        run_id = start_ingestion_run(
            conn, source, "weather_observations", _period(frame["valid_time"].min())
        )
    with engine.begin() as conn:
        inserted, _ = insert_new(
            conn,
            "weather_observations",
            frame,
            WEATHER_OBSERVATION_COLUMNS,
            OBSERVATION_KEY,
            run_id,
        )
        finish_ingestion_run(
            conn,
            run_id,
            status="success",
            files=records,
            rows_parsed=len(frame),
            duplicates_dropped=0,
            rows_loaded=inserted,
        )
    log.info("era5.stored", rows=len(frame), inserted=inserted)
    return WeatherLoad(source, "weather_observations", run_id, len(frame), inserted)


def refetch_era5(
    engine: Engine,
    cfg: AppConfig,
    client: OpenMeteoClient,
    first: pd.Timestamp,
    last: pd.Timestamp,
    purpose: Purpose,
    source: str,
) -> WeatherLoad:
    """Fetch stored ERA5 hours ``[first, last]`` again into ``weather_observation_fetches``
    and count the hours whose values differ from the stored rows."""
    parts, records = [], []
    for site_id in cfg.weather.sites:
        frame, record = _fetch_era5(cfg, client, site_id, first.date(), last.date())
        records.append(record)
        parts.append(frame[frame["valid_time"].between(first, last)])
    frame = pd.concat(parts, ignore_index=True)
    frame["purpose"] = purpose
    frame["fetched_at"] = _now()
    with engine.begin() as conn:
        run_id = start_ingestion_run(conn, source, "weather_observation_fetches", _period(first))
    with engine.begin() as conn:
        inserted = append_rows(
            conn, "weather_observation_fetches", frame, FETCH_OBSERVATION_COLUMNS, run_id
        )
        has_value = " OR ".join(f"f.{v} IS NOT NULL" for v in WEATHER_VARIABLES)
        differing = int(
            conn.execute(
                text(
                    f"""
                    SELECT count(*)
                    FROM weather_observation_fetches f
                    LEFT JOIN weather_observations t USING (model, site_id, valid_time)
                    WHERE f.ingestion_run_id = :rid
                      AND ((t.valid_time IS NULL AND ({has_value}))
                           OR (t.valid_time IS NOT NULL AND ({_values_differ("f", "t")})))
                    """
                ),
                {"rid": run_id},
            ).scalar_one()
        )
        finish_ingestion_run(
            conn,
            run_id,
            status="success",
            files=records,
            rows_parsed=len(frame),
            duplicates_dropped=0,
            rows_loaded=inserted,
        )
    log.info("era5.refetched", rows=len(frame), differing=differing)
    return WeatherLoad(
        source, "weather_observation_fetches", run_id, len(frame), inserted, (), differing
    )
