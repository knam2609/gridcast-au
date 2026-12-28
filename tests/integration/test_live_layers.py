"""M7: migrations 0010 (step 2: the as-received and official layers, the fetch logs) and 0014
(step 6: the live weather rule's 9-hour minimum)."""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterator

import pandas as pd
import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, create_engine, make_url, text
from sqlalchemy.exc import DBAPIError, IntegrityError

from gridcast.config import PROJECT_ROOT, load_config
from gridcast.database.load import (
    ensure_regions,
    ensure_weather_sites,
    start_ingestion_run,
    upsert_market_intervals,
)
from tests.integration.conftest import _test_url
from tests.integration.factories import clean_month

pytestmark = pytest.mark.integration

UTC = dt.UTC
SPLIT = dt.datetime(2026, 9, 30, 12, tzinfo=UTC)
VARS = "temperature_2m, apparent_temperature, relative_humidity_2m, cloud_cover, "
VARS += "shortwave_radiation, wind_speed_10m"


def _insert_forecast(
    conn,  # type: ignore[no-untyped-def]
    run_init: dt.datetime,
    run_id: int,
    delay_h: float = 6,
    rule: str | None = None,
    available_at: dt.datetime | None = None,
    offset: int = 1,
) -> None:
    valid = run_init + dt.timedelta(hours=24 * offset)
    cols = "model, site_id, offset_days, valid_time, run_init, available_at, temperature_2m, "
    cols += "ingestion_run_id" + (", availability_rule" if rule else "")
    vals = ":model, 'melbourne', :k, :valid, :run, :avail, 20.5, :rid" + (", :rule" if rule else "")
    conn.execute(
        text(f"INSERT INTO weather_forecasts ({cols}) VALUES ({vals})"),
        {
            "model": "gfs_seamless",
            "k": offset,
            "valid": valid,
            "run": run_init,
            "avail": available_at or run_init + dt.timedelta(hours=delay_h),
            "rid": run_id,
            "rule": rule,
        },
    )


def _alembic(url: str, monkeypatch: pytest.MonkeyPatch, target: str, down: bool = False) -> None:
    monkeypatch.setenv("GRIDCAST_DATABASE_URL", url)
    cfg = Config(str(PROJECT_ROOT / "alembic.ini"))
    (command.downgrade if down else command.upgrade)(cfg, target)


@pytest.fixture
def scratch(engine: Engine) -> Iterator[str]:
    """A fresh database of its own, so that the migration can be run up and down."""
    url = make_url(_test_url())
    name = f"{url.database}_m0010"
    assert "_test" in name
    admin = create_engine(url.set(database="postgres"), isolation_level="AUTOCOMMIT")
    with admin.connect() as conn:
        conn.execute(text(f'DROP DATABASE IF EXISTS "{name}"'))
        conn.execute(text(f'CREATE DATABASE "{name}"'))
    try:
        yield url.set(database=name).render_as_string(hide_password=False)
    finally:
        with admin.connect() as conn:
            conn.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
        admin.dispose()


def test_migration_moves_m2s_runs_after_the_split(
    scratch: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = load_config()
    _alembic(scratch, monkeypatch, "0009")
    eng = create_engine(scratch, connect_args={"options": "-c timezone=UTC"})
    try:
        with eng.begin() as conn:
            ensure_regions(conn, cfg)
            ensure_weather_sites(conn, cfg)
            rid = start_ingestion_run(conn, "open_meteo", "weather_forecasts", dt.date(2026, 10, 1))
            for run in (SPLIT - dt.timedelta(hours=6), SPLIT, SPLIT + dt.timedelta(hours=6)):
                for k in (1, 2):
                    _insert_forecast(conn, run, rid, offset=k)
            before = conn.execute(
                text(f"SELECT run_init, offset_days, {VARS}, loaded_at FROM weather_forecasts")
            ).all()
        _alembic(scratch, monkeypatch, "0010")
        with eng.connect() as conn:
            kept = conn.execute(
                text("SELECT run_init, availability_rule FROM weather_forecasts")
            ).all()
            moved = conn.execute(
                text(
                    f"SELECT run_init, offset_days, {VARS}, fetched_at, purpose, ingestion_run_id "
                    "FROM weather_forecast_fetches ORDER BY run_init, offset_days"
                )
            ).all()
        assert {(r.run_init, r.availability_rule) for r in kept} == {
            (SPLIT - dt.timedelta(hours=6), "fixed_6h")
        }
        assert len(kept) == 2
        expected = sorted(
            (*r[:-1], r.loaded_at, "m2_fetch", rid) for r in before if r.run_init >= SPLIT
        )
        assert [tuple(r) for r in moved] == expected
        assert len(moved) == 4

        _alembic(scratch, monkeypatch, "0009", down=True)
        with eng.connect() as conn:
            after = conn.execute(
                text(f"SELECT run_init, offset_days, {VARS}, loaded_at FROM weather_forecasts")
            ).all()
            gone = conn.execute(text("SELECT to_regclass('weather_forecast_fetches')")).scalar()
            avail = conn.execute(
                text(
                    "SELECT bool_and(available_at = run_init + interval '6 h') "
                    "FROM weather_forecasts"
                )
            ).scalar()
        assert sorted(map(tuple, after)) == sorted(map(tuple, before))
        assert gone is None
        assert avail is True
    finally:
        eng.dispose()


EARLY = (dt.datetime(2026, 12, 24, 18, tzinfo=UTC), dt.datetime(2026, 12, 25, 0, tzinfo=UTC))
STORED = f"run_init, offset_days, valid_time, available_at, availability_rule, {VARS}"
STORED += ", ingestion_run_id"


def _insert_refetch(conn, run: dt.datetime, rid: int, at: dt.datetime, value: float) -> None:  # type: ignore[no-untyped-def]
    for k in (1, 2):
        conn.execute(
            text(
                "INSERT INTO weather_forecast_fetches (model, site_id, offset_days, valid_time, "
                "run_init, purpose, temperature_2m, ingestion_run_id, fetched_at) VALUES "
                "('gfs_seamless', 'melbourne', :k, :valid, :run, 'refetch', :v, :rid, :at)"
            ),
            {"k": k, "valid": run + dt.timedelta(hours=24 * k), "run": run, "v": value,
             "rid": rid, "at": at},
        )  # fmt: skip


def _early_runs(eng: Engine, refetched: tuple[dt.datetime, ...]) -> tuple[int, int]:
    """The two runs migration 0014 replaces and one it keeps, stored at 6.5 h under the rule
    before it; the runs in ``refetched`` also have a refetch at 12.5 h."""
    cfg = load_config()
    with eng.begin() as conn:
        ensure_regions(conn, cfg)
        ensure_weather_sites(conn, cfg)
        month = dt.date(2026, 12, 1)
        first = start_ingestion_run(conn, "open_meteo_live", "weather_forecasts", month)
        again = start_ingestion_run(conn, "open_meteo_live", "weather_forecast_fetches", month)
        for run in (EARLY[0] - dt.timedelta(hours=6), *EARLY):
            for k in (1, 2):
                _insert_forecast(conn, run, first, delay_h=6.5, rule="meta_30min", offset=k)
        for run in refetched:
            _insert_refetch(conn, run, again, run + dt.timedelta(hours=12.5), 21.5)
    return first, again


def test_migration_0014_replaces_the_runs_stored_too_early(
    scratch: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    kept = EARLY[0] - dt.timedelta(hours=6)
    _alembic(scratch, monkeypatch, "0013")
    eng = create_engine(scratch, connect_args={"options": "-c timezone=UTC"})
    try:
        first, again = _early_runs(eng, (kept, *EARLY))
        stored = text(f"SELECT {STORED} FROM weather_forecasts ORDER BY run_init, offset_days")
        with eng.connect() as conn:
            before = conn.execute(stored).all()
        _alembic(scratch, monkeypatch, "0014")
        with eng.connect() as conn:
            after = conn.execute(stored).all()
            moved = conn.execute(
                text(
                    "SELECT run_init, offset_days, temperature_2m, ingestion_run_id, fetched_at "
                    "FROM weather_forecast_fetches WHERE purpose = 'early_fetch' "
                    "ORDER BY run_init, offset_days"
                )
            ).all()
        assert after[:2] == before[:2]  # the run that is not one of the two
        # the refetched values, usable from the refetch and with its lineage
        assert [
            (r.run_init, r.offset_days, r.temperature_2m, r.available_at, r.ingestion_run_id)
            for r in after[2:]
        ] == [
            (run, k, 21.5, run + dt.timedelta(hours=12.5), again) for run in EARLY for k in (1, 2)
        ]
        assert {r.availability_rule for r in after} == {"meta_30min"}
        # the first copies are kept, with the time and lineage they were stored with
        assert [tuple(r) for r in moved] == [
            (run, k, 20.5, first, run + dt.timedelta(hours=6.5)) for run in EARLY for k in (1, 2)
        ]
        # the rows are protected again
        _refused(eng, "DELETE FROM weather_forecasts WHERE run_init = :r", {"r": EARLY[0]})
        _refused(eng, "DELETE FROM weather_forecast_fetches")

        with eng.begin() as conn:  # a row under the new rule goes back to the old label
            _insert_forecast(
                conn, EARLY[1] + dt.timedelta(hours=6), first, delay_h=9, rule="meta_30min_9h"
            )
        _alembic(scratch, monkeypatch, "0013", down=True)
        with eng.connect() as conn:
            back = conn.execute(stored).all()
            purposes = conn.execute(
                text("SELECT purpose, count(*) AS n FROM weather_forecast_fetches GROUP BY 1")
            ).all()
        assert back[:6] == before
        assert [r.availability_rule for r in back[6:]] == ["meta_30min"]
        assert [tuple(r) for r in purposes] == [("refetch", 6)]
        _refused(eng, "DELETE FROM weather_forecasts WHERE run_init = :r", {"r": EARLY[0]})
    finally:
        eng.dispose()


def test_migration_0014_refuses_a_run_it_cannot_replace(
    scratch: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _alembic(scratch, monkeypatch, "0013")
    eng = create_engine(scratch, connect_args={"options": "-c timezone=UTC"})
    try:
        _early_runs(eng, (EARLY[0],))
        with pytest.raises(DBAPIError, match="no refetch to replace it"):
            _alembic(scratch, monkeypatch, "0014")
        with eng.connect() as conn:  # nothing changed
            n = conn.execute(text("SELECT count(*) FROM weather_forecasts")).scalar()
            moved = conn.execute(
                text("SELECT count(*) FROM weather_forecast_fetches WHERE purpose <> 'refetch'")
            ).scalar()
        assert (n, moved) == (6, 0)
    finally:
        eng.dispose()


@pytest.fixture
def layer_db(db: Engine) -> Engine:
    cfg = load_config()
    with db.begin() as conn:
        ensure_regions(conn, cfg)
        ensure_weather_sites(conn, cfg)
    return db


def _run(db: Engine, source: str = "test", dataset: str = "x") -> int:
    with db.begin() as conn:
        return start_ingestion_run(conn, source, dataset, dt.date(2026, 10, 1))


def _refused(db: Engine, sql: str, params: dict[str, object] | None = None) -> None:
    with pytest.raises(DBAPIError, match="never changed"), db.begin() as conn:
        conn.execute(text(sql), params or {})


def test_market_rows_of_the_layer_never_change(layer_db: Engine) -> None:
    db = layer_db
    sep = clean_month(2026, 9)
    oct_ = clean_month(2026, 10)
    rid = _run(db)
    with db.begin() as conn:
        upsert_market_intervals(conn, pd.concat([sep.tail(3), oct_.head(3)]), rid)
    first = "2026-09-30 14:05+00"
    _refused(db, f"UPDATE market_intervals SET rrp_aud_mwh = 1 WHERE interval_end = '{first}'")
    _refused(db, f"DELETE FROM market_intervals WHERE interval_end = '{first}'")
    # an update moving a holdout row into the layer is refused too
    _refused(
        db,
        "UPDATE market_intervals SET interval_end = interval_end + interval '1 day', "
        "interval_start = interval_start + interval '1 day' "
        "WHERE interval_end = '2026-09-30 14:00+00'",
    )
    with db.begin() as conn:  # holdout rows stay editable (M1's re-ingestion)
        n = conn.execute(
            text("UPDATE market_intervals SET rrp_aud_mwh = 1 WHERE interval_end < :t"),
            {"t": first},
        ).rowcount
    assert n == 3

    # milestone 1's upsert: an identical row is a no-op, a changed one is refused
    with db.begin() as conn:
        assert upsert_market_intervals(conn, oct_.head(3), rid) == 0
    changed = oct_.head(3).assign(rrp_aud_mwh=999.0)
    with pytest.raises(DBAPIError, match="never changed"), db.begin() as conn:
        upsert_market_intervals(conn, changed, rid)


def test_gfs_rows_follow_their_rule(layer_db: Engine) -> None:
    db = layer_db
    rid = _run(db)
    before = SPLIT - dt.timedelta(hours=6)
    with db.begin() as conn:
        _insert_forecast(conn, before, rid)  # fixed_6h by default
        _insert_forecast(conn, SPLIT, rid, delay_h=8, rule="fixed_8h")
        _insert_forecast(
            conn,
            SPLIT + dt.timedelta(hours=6),
            rid,
            rule="meta_30min",
            available_at=SPLIT + dt.timedelta(hours=13, minutes=45),
        )
        _insert_forecast(
            conn, SPLIT + dt.timedelta(hours=6), rid, delay_h=9, rule="meta_30min_9h", offset=2
        )
    bad = [
        dict(run_init=SPLIT + dt.timedelta(hours=12), rule=None),  # fixed_6h after the split
        dict(run_init=before - dt.timedelta(hours=6), delay_h=8, rule="fixed_8h"),  # before it
        dict(run_init=SPLIT + dt.timedelta(hours=12), delay_h=7, rule="fixed_8h"),
        dict(
            run_init=SPLIT + dt.timedelta(hours=12),
            rule="meta_30min",
            available_at=SPLIT + dt.timedelta(hours=17, minutes=55),
        ),
        dict(run_init=SPLIT + dt.timedelta(hours=12), delay_h=8.99, rule="meta_30min_9h"),
        dict(run_init=SPLIT + dt.timedelta(hours=12), rule="fixed_7h"),
    ]
    for kwargs in bad:
        with pytest.raises(IntegrityError, match="check constraint"), db.begin() as conn:
            _insert_forecast(conn, run_id=rid, **kwargs)  # type: ignore[arg-type]
    _refused(
        db, "UPDATE weather_forecasts SET temperature_2m = 0 WHERE run_init = :r", {"r": SPLIT}
    )
    _refused(db, "DELETE FROM weather_forecasts WHERE run_init >= :r", {"r": SPLIT})
    with db.begin() as conn:
        n = conn.execute(
            text("UPDATE weather_forecasts SET temperature_2m = 0 WHERE run_init = :r"),
            {"r": before},
        ).rowcount
    assert n == 1


def test_era5_rows_of_the_layer_never_change(layer_db: Engine) -> None:
    db = layer_db
    rid = _run(db)
    with db.begin() as conn:
        for hour in (13, 14):
            conn.execute(
                text(
                    "INSERT INTO weather_observations (model, site_id, valid_time, "
                    "temperature_2m, ingestion_run_id) VALUES ('era5', 'melbourne', :t, 1, :r)"
                ),
                {"t": dt.datetime(2026, 9, 30, hour, tzinfo=UTC), "r": rid},
            )
    _refused(db, "DELETE FROM weather_observations WHERE valid_time >= '2026-09-30 14:00+00'")
    with db.begin() as conn:
        n = conn.execute(
            text("DELETE FROM weather_observations WHERE valid_time < '2026-09-30 14:00+00'")
        ).rowcount
    assert n == 1


def test_logs_and_official_tables_are_insert_only(layer_db: Engine) -> None:
    db = layer_db
    rid = _run(db)
    now = dt.datetime(2026, 12, 19, tzinfo=UTC)
    with db.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO weather_forecast_fetches (model, site_id, offset_days, valid_time, "
                "run_init, purpose, temperature_2m, ingestion_run_id, fetched_at) VALUES "
                "('gfs_seamless', 'melbourne', 1, :v, :r, 'refetch', NULL, :rid, :now)"
            ),
            {"v": SPLIT + dt.timedelta(hours=24), "r": SPLIT, "rid": rid, "now": now},
        )
        conn.execute(
            text(
                "INSERT INTO weather_observation_fetches (model, site_id, valid_time, purpose, "
                "temperature_2m, ingestion_run_id, fetched_at) VALUES "
                "('era5', 'melbourne', :v, 'refetch', 1, :rid, :now)"
            ),
            {"v": SPLIT, "rid": rid, "now": now},
        )
        conn.execute(
            text(
                "INSERT INTO gfs_run_listings (domain, run_init, first_listed_at) "
                "VALUES ('ncep_gfs013', :r, :t)"
            ),
            {"r": SPLIT, "t": SPLIT + dt.timedelta(hours=5)},
        )
        upsert_official = clean_month(2026, 10).head(2)
        cols = ", ".join(upsert_official.columns)
        for row in upsert_official.itertuples(index=False):
            conn.execute(
                text(
                    f"INSERT INTO market_official ({cols}, ingestion_run_id) VALUES "
                    f"({', '.join(':' + c for c in upsert_official.columns)}, :rid)"
                ),
                {**row._asdict(), "rid": rid},
            )
    for table in (
        "weather_forecast_fetches",
        "weather_observation_fetches",
        "gfs_run_listings",
        "market_official",
    ):
        _refused(db, f"DELETE FROM {table}")
    _refused(db, "UPDATE market_official SET rrp_aud_mwh = 0")
    early = clean_month(2026, 9).tail(1)
    with pytest.raises(IntegrityError, match="market_official_period_chk"), db.begin() as conn:
        row = next(early.itertuples(index=False))
        conn.execute(
            text(
                f"INSERT INTO market_official ({', '.join(early.columns)}) VALUES "
                f"({', '.join(':' + c for c in early.columns)})"
            ),
            row._asdict(),
        )
