"""The dashboard on the live API (M7 step 4d): what the cache keeps, the Monitoring page and
the explain page at a post issue time."""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

from gridcast.dashboard import app, text
from gridcast.dashboard.source import (
    Archive,
    CachingSource,
    RecordingSource,
    Reply,
    Request,
    SnapshotSource,
    settled,
    write_snapshot,
)
from gridcast.dashboard.times import iso_utc
from gridcast.showcase import checks
from tests.dashboard_fixtures import MONITOR_NOW as NOW
from tests.dashboard_fixtures import T_DEV, T_HOLD, SyntheticApi, monitor_alarm

UTC = dt.UTC


@pytest.fixture(autouse=True)
def _restore_archive() -> Iterator[None]:
    yield
    app.use_archive(None)


# --------------------------------------------------------------------------- the cache


def _evolution(target: str, last_issue: str | None) -> Reply:
    items = [] if last_issue is None else [{"issue_time": last_issue}]
    return Reply.of(200, {"target_end": target, "items": items})


def _actuals(n: int) -> Reply:
    body = {"start": "2026-12-20T14:00:00Z", "end": "2026-12-21T14:00:00Z", "intervals": [{}] * n}
    return Reply.of(200, body)


@pytest.mark.parametrize(
    ("path", "reply", "kept"),
    [
        ("/v1/forecasts/demand", Reply.of(200, {}), True),
        ("/v1/forecasts/demand", Reply.of(404, {"detail": "not yet"}), False),
        ("/v1/forecasts/demand/explain", Reply.of(200, {}), True),
        ("/v1/anomalies/7", Reply.of(200, {}), True),
        ("/v1/meta", Reply.of(200, {}), False),
        ("/health", Reply.of(200, {}), False),
        ("/v1/anomalies", Reply.of(200, {}), False),
        ("/v1/monitor/status", Reply.of(200, {}), False),
        ("/v1/monitor/cycles", Reply.of(200, {}), False),
        # the newest issue time before 10:05 is 10:00: complete
        (
            "/v1/forecasts/demand/evolution",
            _evolution("2026-12-21T10:05:00Z", "2026-12-21T10:00:00Z"),
            True,
        ),
        # … and before 10:00 it is 09:30
        (
            "/v1/forecasts/demand/evolution",
            _evolution("2026-12-21T10:00:00Z", "2026-12-21T09:30:00Z"),
            True,
        ),
        (
            "/v1/forecasts/demand/evolution",
            _evolution("2026-12-21T10:05:00Z", "2026-12-21T09:30:00Z"),
            False,
        ),
        ("/v1/forecasts/demand/evolution", _evolution("2026-12-21T10:05:00Z", None), False),
        ("/v1/actuals", _actuals(288), True),
        ("/v1/actuals", _actuals(287), False),
    ],
)
def test_only_settled_live_replies_are_kept(path: str, reply: Reply, kept: bool) -> None:
    assert settled(Request.of(path), reply) is kept


class _Counting:
    def __init__(self, reply: Reply) -> None:
        self.reply = reply
        self.n = 0

    @property
    def name(self) -> str:
        return "counting"

    def fetch(self, request: Request) -> Reply:
        self.n += 1
        return self.reply


def test_the_live_cache_asks_again_for_what_can_change() -> None:
    inner = _Counting(Reply.of(200, {}))
    cache = CachingSource(inner, 1 << 20, keep=settled)
    for _ in range(2):
        cache.fetch(Request.of("/v1/meta"))
        cache.fetch(Request.of("/v1/forecasts/demand", issue_time=T_HOLD))
    assert inner.n == 3  # meta twice, the forecast once
    snapshot = CachingSource(_Counting(Reply.of(404, {"detail": "x"})), 1 << 20)
    snapshot.fetch(Request.of("/v1/meta"))
    snapshot.fetch(Request.of("/v1/meta"))
    assert snapshot.inner.n == 1  # type: ignore[attr-defined]  # a snapshot keeps all < 500


@pytest.mark.parametrize(
    ("minutes", "want"),
    [
        (0, "0 min ago"),
        (4.9, "4 min ago"),
        (125, "2 h 05 min ago"),
        (3 * 1440 + 250, "3 d 4 h ago"),
        (-5, "in 5 min"),
    ],
)
def test_age_text(minutes: float, want: str) -> None:
    assert text.age_text(NOW, NOW - dt.timedelta(minutes=minutes)) == want


def test_split_labels_name_the_post_split() -> None:
    assert text.split_label(["post"]) == "Live (post-holdout) split"
    assert text.split_label(["holdout", "post"]) == "Holdout and live (post-holdout) splits"


# --------------------------------------------------------------------------- the pages


class LiveApi(SyntheticApi):
    """The synthetic archive with a post split from ``post_from``."""

    def __init__(self, post_from: dt.datetime | None = None, **kw: Any) -> None:
        super().__init__(**kw)
        self.post_from = post_from

    def meta(self) -> dict[str, Any]:
        meta = super().meta()
        if self.post_from is not None:
            meta["splits"]["post"] = [iso_utc(self.post_from), "2026-12-22T03:30:00Z"]
        return meta


def _script(view: str) -> None:
    from gridcast.dashboard import app

    app.run_page(view)


def _run(view: str, t: dt.datetime, source: Any) -> AppTest:
    app.use_archive(Archive(source))
    at = AppTest.from_function(_script, args=(view,), default_timeout=30)
    at.query_params["t"] = iso_utc(t)
    at.run()
    return at


def test_the_monitoring_page_shows_the_worker_now() -> None:
    api = LiveApi()
    at = _run(text.MONITORING, T_HOLD, RecordingSource(api))
    assert not at.exception and not at.error, [e.value for e in at.error]
    metrics = {m.label: (m.value, m.proto.delta) for m in at.main.get("metric")}
    assert metrics["Last worker tick"] == ("2 min ago", "all steps ok")
    assert metrics["Cycles published"] == ("3,900", "4 live, 3,896 backfill")
    assert metrics["Serving retrain"] == ("2026-11-01", "next scheduled: 2027-02-01")
    assert metrics["Newest issue time published"][0] == text.nem_text(
        dt.datetime(2026, 12, 22, 3, 0, tzinfo=UTC)
    )
    tables = checks._tables(at.main)
    assert set(tables) == {
        "monitor_days",
        "monitor_feeds",
        "monitor_steps",
        "monitor_failed_ticks",
        "monitor_retrains",
    }
    assert list(tables["monitor_failed_ticks"]["errors"]) == ["RuntimeError: gap"]
    assert "qr_lgbm_C (run 116)" in list(tables["monitor_retrains"]["models"])[1]
    assert list(tables["monitor_retrains"]["serving"]) == ["", "yes"]
    feeds = tables["monitor_feeds"]
    assert list(feeds["age"]) == [
        "2 min ago",
        "2 min ago",
        "13 h 07 min ago",
        "9 h 07 min ago",
        "2 h 26 min ago",
        "—",
    ]
    assert len(at.main.get("plotly_chart")) == 3
    assert any("still open at" in str(c.value) and ": 1 (" in str(c.value) for c in at.caption)
    cycles = next(k for k in api.calls if k.startswith("/v1/monitor/cycles"))
    # the 24 hours of issue times before the next one
    assert "start=2026-12-21T03:30:00Z" in cycles and "end=2026-12-22T03:30:00Z" in cycles


def test_the_monitoring_page_lists_the_alarms() -> None:
    api = LiveApi()
    at = _run(text.MONITORING, T_HOLD, RecordingSource(api))
    assert any("Open alarms: none" in str(m.value) for m in at.markdown)
    api.alarms = [
        monitor_alarm("disk_low", "Low disk space", "system"),
        monitor_alarm("drift", "Inputs have drifted", "demand", opened_at="2026-12-22T03:00:00Z"),
        monitor_alarm("cycle_failed", "A cycle failed", closed_at="2026-12-22T02:50:00Z"),
    ]
    at = _run(text.MONITORING, T_HOLD, RecordingSource(api))
    assert not at.exception and not at.error
    assert any("Open alarms: 2" in str(m.value) for m in at.markdown)
    tables = checks._tables(at.main)
    shown = tables["monitor_open_alarms"]
    assert list(shown["alarm"]) == ["Inputs have drifted", "Low disk space"]  # newest first
    assert list(shown["about"]) == ["demand", "system"]
    assert list(shown["notified"]) == ["shown only", "not yet"]
    assert list(shown["found when it opened"])[1] == "free_gb: 9.5, least_gb: 15"
    assert list(tables["monitor_closed_alarms"]["alarm"]) == ["A cycle failed"]
    alarms = next(k for k in api.calls if k.startswith("/v1/monitor/alarms"))
    assert "start=2026-12-15T03:07:00Z" in alarms and "end=2026-12-22T03:07:00Z" in alarms


def test_the_daily_metrics_are_drawn_as_served_with_their_limits() -> None:
    source = RecordingSource(LiveApi())
    at = _run(text.MONITORING, T_HOLD, source)
    run = checks.collect(at, text.MONITORING, T_HOLD, False, source.replies)
    assert checks.chart_fidelity(run) == []
    accuracy, coverage = run.charts[1:]
    names = [[t["name"] for t in c["data"]] for c in (accuracy, coverage)]
    assert names == [
        ["Upper limit (407.7)", "Value", "Outside the limits"],
        ["Upper limit (0.9038)", "Lower limit (0.6431)", "Value"],
    ]
    assert accuracy["data"][1]["x"] == [f"2026-12-{d} 00:00:00" for d in (19, 20, 21)]
    assert accuracy["data"][2]["y"] == [420.0]
    table = run.tables["monitor_days"]
    assert list(table["about"]) == ["—", "—", "price level", "demand"]
    assert list(table["status"]) == ["outside", "ok", "ok", "outside"]
    assert set(map(str, table["NEM day"])) == {"2026-12-21"}  # the newest day only


def test_the_monitoring_page_without_a_measured_day_says_so() -> None:
    body = {"region": "VIC1", "start": "", "end": "", "days": []}
    api = LiveApi(faults={"/v1/monitor/days": (200, body)})
    at = _run(text.MONITORING, T_HOLD, RecordingSource(api))
    assert not at.exception and not at.error
    assert len(at.main.get("plotly_chart")) == 1
    assert any("No complete NEM day" in str(i.value) for i in at.info)


def test_the_monitoring_page_from_a_snapshot_says_it_needs_the_api(tmp_path: Path) -> None:
    rec = RecordingSource(SyntheticApi())
    rec.fetch(Request.of("/v1/meta"))
    path = tmp_path / "snap.zip"
    write_snapshot(path, rec.replies, {})
    at = _run(text.MONITORING, T_DEV, SnapshotSource(path))
    assert not at.exception and not at.error
    assert [i.value for i in at.main.get("alert")] == [text.NOTE_MONITOR_SNAPSHOT] or [
        i.value for i in at.info
    ] == [text.NOTE_MONITOR_SNAPSHOT]


def test_the_explain_page_at_a_post_issue_time_shows_a_note() -> None:
    api = LiveApi(post_from=dt.datetime(2026, 1, 20, 5, 0, tzinfo=UTC))
    at = _run(text.EXPLAIN, T_HOLD, RecordingSource(api))  # issue 05:30 ≥ the post start
    assert not at.exception and not at.error and not at.warning
    assert [i.value for i in at.info] == [text.NOTE_EXPLAIN_POST]
    assert not any("explain" in k for k in api.calls)
