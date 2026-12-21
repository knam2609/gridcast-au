"""Migration 0012 (M7 step 4c): the post split, post_quantiles, live_cycles and their guards."""

from __future__ import annotations

import json
import uuid

import pytest
from sqlalchemy import Engine, text
from sqlalchemy.exc import DBAPIError

from gridcast.config import load_config
from gridcast.database.load import ensure_regions

pytestmark = pytest.mark.integration

ISSUE = "2026-10-01 00:00+00"
TARGET = "2026-10-01 00:05+00"


def _run(db: Engine, evaluation_set: str, name: str = "lgbm_C") -> int:
    with db.begin() as conn:
        return int(
            conn.execute(
                text(
                    """
                    INSERT INTO model_runs (batch_id, model_name, model_kind, target, region_id,
                                            config, status)
                    VALUES (:b, :n, 'ml', 'demand', 'VIC1', CAST(:c AS jsonb), 'success')
                    RETURNING run_id
                    """
                ),
                {"b": uuid.uuid4(), "n": name, "c": json.dumps({"evaluation_set": evaluation_set})},
            ).scalar_one()
        )


@pytest.fixture
def post_db(db: Engine) -> Engine:
    with db.begin() as conn:
        ensure_regions(conn, load_config())
    return db


def _refused(db: Engine, sql: str, params: dict[str, object] | None = None) -> None:
    with pytest.raises(DBAPIError, match="never changed"), db.begin() as conn:
        conn.execute(text(sql), params or {})


def _forecast(db: Engine, run_id: int) -> None:
    with db.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO forecasts (run_id, region_id, issue_time, target_end, horizon, point) "
                "VALUES (:r, 'VIC1', :i, :t, 1, 5000)"
            ),
            {"r": run_id, "i": ISSUE, "t": TARGET},
        )


def test_rows_of_post_runs_never_change_and_others_still_can(post_db: Engine) -> None:
    db = post_db
    post, other = _run(db, "post"), _run(db, "holdout_main")
    _forecast(db, post)
    _forecast(db, other)
    _refused(db, "UPDATE forecasts SET point = 1 WHERE run_id = :r", {"r": post})
    _refused(db, "DELETE FROM forecasts WHERE run_id = :r", {"r": post})
    # A post run cannot be deleted (its cascade would pass the row checks).
    _refused(db, "DELETE FROM model_runs WHERE run_id = :r", {"r": post})
    with db.begin() as conn:
        conn.execute(text("UPDATE forecasts SET point = 1 WHERE run_id = :r"), {"r": other})
        conn.execute(text("DELETE FROM model_runs WHERE run_id = :r"), {"r": other})
        left = conn.execute(text("SELECT run_id FROM forecasts")).scalars().all()
    assert left == [post]


def test_the_post_split_is_accepted(post_db: Engine) -> None:
    db = post_db
    run = _run(db, "post")
    with db.begin() as conn:
        conn.execute(
            text(
                """
                INSERT INTO publications (product, split, region_id, run_id, source_run_id,
                                          source_files, status)
                VALUES ('demand_point', 'post', 'VIC1', :r, :r, '[]', 'success')
                """
            ),
            {"r": run},
        )
    with pytest.raises(DBAPIError, match="publications_split_check"), db.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO publications (product, split, region_id, run_id, source_run_id, "
                "source_files) VALUES ('demand_point', 'live', 'VIC1', :r, :r, '[]')"
            ),
            {"r": run},
        )


def _quantiles(db: Engine, run: int, values: tuple[float, ...], target: str = TARGET) -> None:
    with db.begin() as conn:
        conn.execute(
            text(
                """
                INSERT INTO post_quantiles (run_id, region_id, issue_time, target_end, horizon,
                                            q025, q100, q250, q750, q900, q975, served)
                VALUES (:r, 'VIC1', :i, :t, 1, :a, :b, :c, :d, :e, :f, true)
                """
            ),
            {"r": run, "i": ISSUE, "t": target, **dict(zip("abcdef", values, strict=True))},
        )


def test_post_quantiles_are_sorted_finite_and_insert_only(post_db: Engine) -> None:
    db = post_db
    run = _run(db, "post", "qr_lgbm_C")
    _quantiles(db, run, (1, 2, 3, 4, 5, 6))
    with pytest.raises(DBAPIError, match="sorted_chk"):
        _quantiles(db, run, (1, 3, 2, 4, 5, 6), "2026-10-01 00:10+00")
    with pytest.raises(DBAPIError, match=r"sorted_chk|finite_chk"):
        _quantiles(db, run, (1, 2, float("nan"), 4, 5, 6), "2026-10-01 00:10+00")
    _refused(db, "UPDATE post_quantiles SET q025 = 0")
    _refused(db, "DELETE FROM post_quantiles")


def test_live_cycles_are_insert_only_and_read_at_or_after_their_issue_time(
    post_db: Engine,
) -> None:
    db = post_db
    insert = text(
        """
        INSERT INTO live_cycles (region_id, issue_time, kind, retrain, market_last, inputs, rows,
                                 cqr, checks, git_sha, started_at, finished_at)
        VALUES ('VIC1', :i, 'live', '2026-11-01', :m, '{}', '{}', '{}', '{}', 'abc', now(), now())
        """
    )
    with db.begin() as conn:
        conn.execute(insert, {"i": ISSUE, "m": ISSUE})
    with pytest.raises(DBAPIError, match="live_cycles_read_chk"), db.begin() as conn:
        conn.execute(insert, {"i": "2026-10-01 00:30+00", "m": ISSUE})
    with pytest.raises(DBAPIError, match="live_cycles_region_id_issue_time_key"), db.begin() as c:
        c.execute(insert, {"i": ISSUE, "m": ISSUE})
    _refused(db, "UPDATE live_cycles SET kind = 'backfill'")
    _refused(db, "DELETE FROM live_cycles")
