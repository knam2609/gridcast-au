"""M7 step 4d: the API serves the post split as the live cycles publish it."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import Engine, text

from gridcast.api import app as app_mod
from gridcast.api import monitor as mon
from gridcast.live.alarms import Check, settle
from gridcast.live.cycle import StateStore, create_post_runs, publish
from gridcast.live.worker import StepOutcome, Tick, record_tick
from gridcast.serving.sources import INTERVAL_COLUMNS
from tests.integration.test_api import Env, make_env
from tests.integration.test_publish import H
from tests.live_cycle_fixtures import V2_RUN, FakeDriver, forecasts, v2_rows

pytestmark = pytest.mark.integration

LEVELS = (50, 80, 95)
LIVE = pd.Timestamp("2026-09-30 14:00", tz="UTC")  # live.start, NEM midnight


@pytest.fixture
def env(db: Engine, tmp_path: Path) -> Iterator[Env]:
    with make_env(db, tmp_path) as e:
        yield e


def _cycles(env: Env, n: int):  # type: ignore[no-untyped-def]
    runs = create_post_runs(env.db, env.fx.cfg, "VIC1", "abc1234", {"live_batch": "test"})
    store = StateStore(env.data_root / "cqr", LEVELS)
    seeds = {}
    for lv in LEVELS:
        seeds[lv] = env.data_root / f"seed_{lv}.npz"
        seeds[lv].write_bytes(b"seed")
    store.seed(seeds)
    drivers = {lv: FakeDriver(lv, LIVE - pd.Timedelta(minutes=30)) for lv in LEVELS}
    fc = forecasts(str(LIVE.tz_localize(None)), n, missing=(1, 3), h=H)
    publish(
        env.db,
        "VIC1",
        runs,
        store,
        drivers,
        fc,
        kind="backfill",
        sha="abc1234",
        market_last=fc.times[-1],
        inputs=[{"gfs": "test"}] * n,
        v2=v2_rows(fc.times, event_at=1),
        v2_run=V2_RUN,
        save_every=2,
    )
    return runs, fc


def test_the_post_split_appears_as_cycles_publish(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    c = env.client
    meta = c.get("/v1/meta").json()
    assert meta["splits"]["post"] is None
    archive = next(d for d in meta["disclosures"] if d["key"] == "archive_not_live")
    assert "nothing issued after the holdout year" in archive["text"]
    assert all(s["split"] != "post" for p in meta["products"] for s in p["splits"])
    r = c.get("/v1/forecasts/demand", params={"issue_time": LIVE.isoformat()})
    assert r.status_code == 404 and "post split yet" in r.json()["detail"]

    runs, fc = _cycles(env, 3)
    # Within the refresh interval the catalogue is the one loaded before the cycles …
    assert c.get("/v1/meta").json()["splits"]["post"] is None
    # … and once older than it, the post split is re-read.
    monkeypatch.setattr(app_mod, "LIVE_TTL_SECONDS", 0.0)
    meta = c.get("/v1/meta").json()
    end = LIVE + pd.Timedelta(minutes=90)
    assert [pd.Timestamp(x) for x in meta["splits"]["post"]] == [LIVE, end]
    post = {
        p["product"]: next(s for s in p["splits"] if s["split"] == "post") for p in meta["products"]
    }
    assert set(post) == {
        "demand_point",
        "demand_interval",
        "price_persistence",
        "price_median_profile",
    }
    for product, s in post.items():
        assert s["run"]["run_id"] == s["source_run"]["run_id"] == runs[product]
        assert s["publication_id"] is None and s["issue_times"] == 3
        missing = 1 if product.startswith("demand") else 0  # one pair has no C forecast
        assert s["rows"] == 3 * H - missing and s["missing_pairs"] == missing
        assert pd.Timestamp(s["last_issue"]) == fc.times[-1]
    anomaly_runs = {a["split"]: a for a in meta["anomalies"]}
    assert anomaly_runs["post"]["run"]["run_id"] == runs["anomalies"]
    assert anomaly_runs["post"]["events"] == 1 and anomaly_runs["post"]["recipe_version"] == 2

    live = next(d for d in meta["disclosures"] if d["key"] == "archive_not_live")
    assert "published as they happen" in live["text"]

    health = c.get("/health").json()
    assert health["checks"]["anomaly_runs"]["detail"] == "recipe v2: dev, holdout, post"


def test_post_forecasts_events_and_refusals(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(app_mod, "LIVE_TTL_SECONDS", 0.0)
    runs, fc = _cycles(env, 3)
    c = env.client
    for i, t in enumerate(fc.times):
        body = c.get("/v1/forecasts/demand", params={"issue_time": t.isoformat()}).json()
        assert body["split"] == "post" and body["point_run_id"] == runs["demand_point"]
        assert len(body["leads"]) == H
        for h, lead in enumerate(body["leads"]):
            value = fc.point[i, h]
            if np.isnan(value):
                assert (i, h) == (1, 3)
                assert lead["point_mw"] is None and lead["lo80_mw"] is None
                continue
            assert lead["point_mw"] == float(value)
            # FakeDriver: the level's quantile pair widened by level / 10
            assert lead["lo80_mw"] == float(fc.quantiles["q100"][i, h] - np.float32(8))
            assert lead["hi95_mw"] == float(fc.quantiles["q975"][i, h] + np.float32(9.5))
            assert all(lead[f"{col}_mw"] is not None for col in INTERVAL_COLUMNS)
        price = c.get("/v1/forecasts/price", params={"issue_time": t.isoformat()}).json()
        assert price["split"] == "post"
        assert {x["persistence_aud_mwh"] for x in price["leads"]} == {80.5}

    # Evolution crosses the holdout/post boundary only where both are published; here every
    # issue time in [T - 24 h, T) is a post one.
    target = fc.times[2] + pd.Timedelta(minutes=5)
    items = c.get(
        "/v1/forecasts/demand/evolution", params={"target_end": target.isoformat()}
    ).json()["items"]
    assert [pd.Timestamp(x["issue_time"]) for x in items] == list(fc.times)
    assert {x["split"] for x in items} == {"post"}
    assert [x["lead"] for x in items] == [13, 7, 1]

    # Recompute and explain serve dev and holdout only.
    for path in ("/v1/forecasts/demand/recompute", "/v1/forecasts/demand/explain"):
        r = c.get(path, params={"issue_time": fc.times[0].isoformat()})
        assert r.status_code == 404 and "not available for the post split" in r.json()["detail"]
    # After the last cycle: not published, and the message names the post range.
    later = fc.times[-1] + pd.Timedelta(minutes=30)
    r = c.get("/v1/forecasts/demand", params={"issue_time": later.isoformat()})
    assert r.status_code == 404 and "post " + fc.times[0].isoformat() in r.json()["detail"]

    window = {"start": "2026-09-30T00:00:00Z", "end": "2026-10-02T00:00:00Z"}
    events = c.get("/v1/anomalies", params=window).json()["events"]
    assert [e["split"] for e in events] == ["post"]
    assert events[0]["run_id"] == runs["anomalies"] and events[0]["tier"] == "notable"
    detail = c.get(f"/v1/anomalies/{events[0]['event_id']}").json()
    assert detail["evidence"] == {}
    with env.db.connect() as conn:
        summary = conn.execute(
            text("SELECT summary FROM anomalies WHERE run_id = :r"), {"r": runs["anomalies"]}
        ).scalar_one()
    assert detail["summary"] == summary


def _tick(at: str, *steps: StepOutcome) -> Tick:
    start = pd.Timestamp(at, tz="UTC")
    return Tick("full", start, start + pd.Timedelta(seconds=40), steps)


def test_monitoring_serves_what_the_worker_stored(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    c = env.client
    now = pd.Timestamp("2026-10-01 00:00", tz="UTC")
    monkeypatch.setattr(mon, "now", lambda: now)
    s = c.get("/v1/monitor/status").json()
    assert s["worker"] == {"last_tick": None, "ticks_24h": 0, "failed_ticks_24h": 0, "steps": []}
    assert s["cycles"]["published"] == 0 and pd.Timestamp(s["cycles"]["next_issue"]) == LIVE
    assert s["cycles"]["open_events"] is None
    assert s["retrains"] == {
        "stored": [],
        "serving": None,
        "next_scheduled": "2026-11-01",
        "due": None,
    }
    with env.db.connect() as conn:
        market_last = conn.execute(text("SELECT max(interval_end) FROM market_intervals")).scalar()
    assert pd.Timestamp(s["feeds"]["market_last"]) == pd.Timestamp(market_last)
    assert s["feeds"]["generation_last"] is None and s["feeds"]["era5_last"] is None

    _, fc = _cycles(env, 3)
    ok = StepOutcome("market", True, 1.5, {"inserted": {"market": 1}})
    record_tick(env.db, _tick("2026-09-30 13:00", ok, StepOutcome("cycle", True, 9.0)), "abc")
    record_tick(env.db, _tick("2026-09-30 14:00", ok, StepOutcome("cycle", True, 2.0)), "abc")
    failed = StepOutcome("cycle", False, 0.5, {}, "RuntimeError: gap")
    record_tick(env.db, _tick("2026-09-30 23:55", ok, failed), "abc")
    record_tick(env.db, _tick("2026-09-20 00:00", ok), "abc")  # older than 7 days

    s = c.get("/v1/monitor/status").json()
    w = s["worker"]
    assert w["ticks_24h"] == 3 and w["failed_ticks_24h"] == 1
    assert w["last_tick"]["ok"] is False and w["last_tick"]["seconds"] == 40.0
    assert w["last_tick"]["steps"][1] == {
        "name": "cycle",
        "ok": False,
        "seconds": 0.5,
        "error": "RuntimeError: gap",
        "detail": {},
    }
    steps = {x["name"]: x for x in w["steps"]}
    assert set(steps) == {"market", "cycle"}
    assert (
        steps["cycle"]["last_ok"] is False and steps["cycle"]["last_error"] == "RuntimeError: gap"
    )
    assert pd.Timestamp(steps["cycle"]["last_ok_at"]) == pd.Timestamp("2026-09-30 14:00", tz="UTC")
    assert steps["cycle"]["runs_24h"] == 3 and steps["cycle"]["failures_24h"] == 1
    assert steps["market"]["last_ok"] is True and steps["market"]["runs_24h"] == 3
    cy = s["cycles"]
    assert (cy["published"], cy["backfill"], cy["live"], cy["events"]) == (3, 3, 0, 1)
    assert cy["open_events"] == 0  # V2_RUN, the stand-in run record
    assert pd.Timestamp(cy["open_events_at"]) == pd.Timestamp("2026-09-30 15:00", tz="UTC")
    assert pd.Timestamp(cy["next_issue"]) == fc.times[-1] + pd.Timedelta(minutes=30)

    monkeypatch.setattr(mon, "now", lambda: pd.Timestamp("2026-11-02", tz="UTC"))
    assert c.get("/v1/monitor/status").json()["retrains"]["due"] == "2026-11-01"
    monkeypatch.setattr(mon, "now", lambda: now)

    body = c.get("/v1/monitor/cycles", params={"end": "2026-10-01T00:00:00Z"}).json()
    assert [pd.Timestamp(x["issue_time"]) for x in body["cycles"]] == list(fc.times)
    first = body["cycles"][0]
    assert first["kind"] == "backfill" and first["retrain"] == "2026-08-01"
    assert first["demand_rows"] == H and body["cycles"][1]["demand_rows"] == H - 1
    assert [x["state_saved"] for x in body["cycles"]] == [False, True, True]
    assert [x["v2_events"] for x in body["cycles"]] == [0, 1, 0]
    assert {x["v2_intervals"] for x in body["cycles"]} == {6}

    ticks = c.get(
        "/v1/monitor/ticks", params={"start": "2026-09-30T00:00:00Z", "end": "2026-10-01T00:00:00Z"}
    ).json()["ticks"]
    assert [t["ok"] for t in ticks] == [True, True, False]
    assert ticks[0]["steps"][0]["detail"] == {"inserted": {"market": 1}}


def test_monitoring_serves_the_alarms_and_the_daily_metrics(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    c, t0 = env.client, pd.Timestamp("2026-10-20 03:00", tz="UTC")
    hour = pd.Timedelta(hours=1)
    monkeypatch.setattr(mon, "now", lambda: t0 + 5 * hour)
    assert c.get("/v1/monitor/status").json()["open_alarms"] == []
    assert c.get("/v1/monitor/alarms").json()["alarms"] == []
    assert c.get("/v1/monitor/days").json()["days"] == []

    low = {"free_gb": 9.5, "least_gb": 15.0}
    settle(env.db, "VIC1", [Check("disk_low", True, low, "system")], t0)
    settle(env.db, "VIC1", [Check("issue_late", True)], t0 + hour)
    settle(env.db, "VIC1", [Check("issue_late", False, {"on_time": True})], t0 + 2 * hour)
    (held,) = c.get("/v1/monitor/status").json()["open_alarms"]
    assert (held["kind"], held["subject"], held["title"]) == (
        "disk_low",
        "system",
        "Low disk space",
    )
    assert held["detail"] == low and held["closed_at"] is None and held["notify"] is True

    def kinds(lo: pd.Timestamp, hi: pd.Timestamp) -> list[str]:
        params = {"start": lo.isoformat(), "end": hi.isoformat()}
        return [a["kind"] for a in c.get("/v1/monitor/alarms", params=params).json()["alarms"]]

    both = c.get("/v1/monitor/alarms").json()["alarms"]  # the last 7 days by default
    assert [a["kind"] for a in both] == ["disk_low", "issue_late"]
    assert both[1]["closing"] == {"on_time": True}
    assert kinds(t0 + 3 * hour, t0 + 4 * hour) == ["disk_low"]  # issue_late had closed
    assert kinds(t0 - 2 * hour, t0) == []  # the end is exclusive

    with env.db.begin() as conn:
        for day, value in (("2026-10-17", 250.0), ("2026-10-18", 420.0)):
            conn.execute(
                text(
                    "INSERT INTO monitor_days (region_id, day, metric, value, n, upper_limit, "
                    "breached, git_sha, computed_at) "
                    "VALUES ('VIC1', :day, 'accuracy', :v, 10, 407.7, :v > 407.7, 'abc', :at)"
                ),
                {"day": day, "v": value, "at": t0.to_pydatetime()},
            )
    days = c.get("/v1/monitor/days").json()["days"]
    assert [(d["day"], d["value"], d["breached"]) for d in days] == [
        ("2026-10-17", 250.0, False),
        ("2026-10-18", 420.0, True),
    ]
    # A NEM day starts at 14:00 UTC the day before; the window holds the days that start in it.
    assert pd.Timestamp(days[1]["day_start"]) == pd.Timestamp("2026-10-17 14:00", tz="UTC")
    params = {"start": "2026-10-17T14:00:00Z", "end": "2026-10-18T14:00:00Z"}
    only = c.get("/v1/monitor/days", params=params).json()["days"]
    assert [d["day"] for d in only] == ["2026-10-18"]
