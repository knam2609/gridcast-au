"""M7 step 3: the live model batch in ``model_runs`` (storage, the O2 gate, retrain refusals)."""

from __future__ import annotations

import uuid
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import Engine, text

from gridcast.config import load_config
from gridcast.database.load import ensure_regions
from gridcast.forecasting.origins import nem_midnight_utc
from gridcast.forecasting.walkforward import BandedModel, RetrainRecord
from gridcast.intervals.quantile import QrFitRecord, QrResult
from gridcast.live import continuation as cont

pytestmark = pytest.mark.integration

REGION = "VIC1"


def _point(day: str) -> cont.PointRetrain:
    record = RetrainRecord(
        retrain=day,
        band="h001-006",
        cutoff="2026-07-31 13:55:00+00:00",
        fold_origins=0,
        rows=10,
        es_train_rows=8,
        es_valid_rows=2,
        chosen={"target_form": "latest", "objective": "l1", "num_leaves": 127},
        params={"n_trees": 5},
        candidates=[],
        refit_seconds=0.1,
        path=f"models/b/lgbm_C/{day}_h001-006.txt.gz",
    )
    return cont.PointRetrain(
        label=day,
        retrain=nem_midnight_utc(day),
        cutoff=pd.Timestamp("2026-07-31 13:55", tz="UTC"),
        records=[record],
        model=BandedModel(),
        sample_rows=12,
        rows_variant=10,
        rows_shared=10,
        seconds=1.0,
    )


def _qr(day: str) -> QrResult:
    fit = QrFitRecord(day, "h001-006", "c", 0, 10, 8, 2, {}, 5, 0.1, [])
    return QrResult(np.arange(1), (0.1, 0.9), np.zeros((2, 1, 1)), np.zeros((1, 1)), fits=[fit])


def _store(
    db: Engine, batch: str, day: str, role: str, checks: dict[str, Any], qr: bool = True
) -> list[int]:
    return cont.store_retrain(
        db,
        load_config(),
        REGION,
        batch,
        _point(day),
        _qr(day) if qr else None,
        role,
        checks,
        {"note": "test"},
        "abc1234",
    )


@pytest.fixture
def regions(db: Engine) -> Engine:
    with db.begin() as conn:
        ensure_regions(conn, load_config())
    return db


def _rows(db: Engine) -> list[dict[str, Any]]:
    with db.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT model_name, model_kind, status, artifact_path, eval_start, git_sha, "
                "config FROM model_runs ORDER BY run_id"
            )
        ).all()
    return [dict(r._mapping) for r in rows]


PASS = {"point_o2": {"passed": True}, "qr_o2": {"passed": True}}


def test_a_passed_continuity_opens_the_batch_and_records_everything(regions: Engine) -> None:
    batch = str(uuid.uuid4())
    ids = _store(regions, batch, "2026-08-01", "continuity", PASS)
    assert len(ids) == 2
    rows = _rows(regions)
    assert [(r["model_name"], r["model_kind"], r["status"]) for r in rows] == [
        ("lgbm_C", "ml", "success"),
        ("qr_lgbm_C", "interval", "success"),
    ]
    assert rows[0]["artifact_path"] == f"models/{batch}/lgbm_C"
    assert rows[1]["artifact_path"] == f"models/{batch}/qr_lgbm_C"
    assert pd.Timestamp(rows[0]["eval_start"]) == nem_midnight_utc("2026-08-01")
    c = rows[0]["config"]
    assert c["evaluation_set"] == cont.LIVE_SET and c["role"] == "continuity"
    assert (c["rows_variant"], c["rows_shared"], c["note"]) == (10, 10, "test")
    assert c["model_params"]["retrains"][0]["chosen"]["num_leaves"] == 127
    assert rows[1]["config"]["fits"][0]["band"] == "h001-006"
    assert rows[0]["config"]["checks"] == rows[1]["config"]["checks"] == PASS
    got, _ = cont.continuity_batch(regions, REGION)
    assert got == batch


@pytest.mark.parametrize(
    ("checks", "qr", "statuses"),
    [
        ({"point_o2": {"passed": False}, "qr_o2": {"passed": False}}, False, ["failed"]),
        ({"point_o2": {"passed": True}, "qr_o2": {"passed": False}}, True, ["success", "failed"]),
    ],
)
def test_a_failed_continuity_keeps_the_batch_closed(
    regions: Engine, checks: dict[str, Any], qr: bool, statuses: list[str]
) -> None:
    _store(regions, str(uuid.uuid4()), "2026-08-01", "continuity", checks, qr=qr)
    assert [r["status"] for r in _rows(regions)] == statuses
    with pytest.raises(cont.ContinuationRefused, match="did not pass O2"):
        cont.continuity_batch(regions, REGION)


def test_no_batch_and_two_batches_are_refused(regions: Engine) -> None:
    with pytest.raises(cont.ContinuationRefused, match="no live model batch"):
        cont.continuity_batch(regions, REGION)
    _store(regions, str(uuid.uuid4()), "2026-08-01", "continuity", PASS)
    _store(regions, str(uuid.uuid4()), "2026-08-01", "continuity", PASS)
    with pytest.raises(cont.ContinuationRefused, match="2 live model batches"):
        cont.continuity_batch(regions, REGION)


@pytest.mark.parametrize(
    ("day", "match"),
    [
        ("2026-11-02", "not on the frozen retrain schedule"),
        ("2026-08-01", "not after the holdout's last retrain"),
        ("2027-02-01", "previous retrain, 2026-11-01, is not stored"),
    ],
)
def test_a_retrain_is_refused_off_schedule_or_out_of_order(
    regions: Engine, day: str, match: str
) -> None:
    _store(regions, str(uuid.uuid4()), "2026-08-01", "continuity", PASS)
    with pytest.raises(cont.ContinuationRefused, match=match):
        cont.run_retrain(regions, load_config(), REGION, None, day, "abc")  # type: ignore[arg-type]


def test_a_stored_retrain_is_never_refitted(regions: Engine) -> None:
    batch = str(uuid.uuid4())
    _store(regions, batch, "2026-08-01", "continuity", PASS)
    _store(regions, batch, "2026-11-01", "scheduled", {"qr_point_refit": {"passed": True}})
    with pytest.raises(cont.ContinuationRefused, match="already stored"):
        cont.run_retrain(
            regions,
            load_config(),
            REGION,
            None,  # type: ignore[arg-type]
            "2026-11-01",
            "abc",
        )
    # The next one passes every gate before the fit (it then needs the builder).
    with pytest.raises(AttributeError):
        cont.run_retrain(regions, load_config(), REGION, None, "2027-02-01", "abc")  # type: ignore[arg-type]


def test_the_stream_checks_need_the_batch_and_run_once(regions: Engine) -> None:
    from gridcast.live import streams

    cfg = load_config()
    with pytest.raises(cont.ContinuationRefused, match="live-continuity"):
        streams.run_stream_continuity(regions, cfg, REGION, "abc")
    batch = str(uuid.uuid4())
    _store(regions, batch, "2026-08-01", "continuity", PASS)
    streams._insert(
        regions, batch, streams.V2_NAME, "anomaly", "market", REGION, cfg,
        {"evaluation_set": cont.LIVE_SET, "role": "continuity", "x": float("nan")}, "abc",
        None, True,
    )  # fmt: skip
    rows = cont.live_batches(regions, REGION)
    assert [(r["model_name"], r["model_kind"]) for r in rows][-1] == ("anomalies_v2", "anomaly")
    assert rows[-1]["config"]["x"] is None
    with pytest.raises(cont.ContinuationRefused, match="already stored"):
        streams.run_stream_continuity(regions, cfg, REGION, "abc")
    # The model gate looks at C and QR only.
    assert cont.continuity_batch(regions, REGION)[0] == batch
