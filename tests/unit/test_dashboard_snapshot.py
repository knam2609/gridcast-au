"""The public snapshot (m6_plan.md §4, step 4) on the synthetic API.

* The export records every request the pages make at the windows' moments, whatever is
  chosen on the page; the app reading it never says "Not in the public snapshot".
* The public app: the window picker keeps *t* inside a window, opens on the opening window
  at 00:00 NEM of its day, follows a link into a window, and shows the snapshot's note on
  every page (V4); every view passes V1/V3/V4 there.
* The committed record and the download: a file whose SHA-256 differs is refused (V5),
  downloaded or local, and a refused download leaves nothing behind.
* The live app opens at the last issue time where every product is published.
"""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from gridcast.config import load_config
from gridcast.dashboard import app, text
from gridcast.dashboard.asof import Grid, issue_time_at, opening_issue
from gridcast.dashboard.settings import MERGE_GAP
from gridcast.dashboard.snapshot import (
    SnapshotRecord,
    Window,
    check_file,
    download,
    issue_requests,
    open_snapshot,
    windows_of,
)
from gridcast.dashboard.source import (
    Archive,
    RecordingSource,
    SnapshotSource,
    SourceError,
    meta_request,
    snapshot_info,
)
from gridcast.dashboard.times import UTC, from_nem, iso_utc
from gridcast.showcase import checks
from gridcast.showcase.snapshot import export
from tests.dashboard_fixtures import PRICE_LAST, T_DEV, T_HOLD, SyntheticApi

MIN = dt.timedelta(minutes=1)
HALF = dt.timedelta(minutes=30)
FULL = Grid.from_meta(SyntheticApi().meta())
# T_HOLD is 15:31 NEM on 20 Jan 2026, T_DEV 13:47 NEM on 13 Feb 2024
WINDOWS = [
    Window(2, "holdout", dt.date(2026, 1, 20), "highest-error day"),
    Window(4, "holdout", dt.date(2026, 3, 14), "median-error day"),
    Window(5, "dev", dt.date(2024, 2, 13), "largest severe event"),
]
HEALTH = {
    "status": "ok",
    "checks": {},
    "build": {"git_sha": "c" * 40, "dirty": False, "source": "image"},
}


@pytest.fixture(scope="module")
def exported(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, Any]:
    d = tmp_path_factory.mktemp("snapshot")
    res = export(SyntheticApi(), HEALTH, WINDOWS, load_config(), d, d / "snapshot.json", "c" * 40)
    return res.path, res.record_path, res


@pytest.fixture(autouse=True)
def _restore_archive() -> Iterator[None]:
    yield
    app.use_archive(None)


def _script(view: str) -> None:
    from gridcast.dashboard import app

    app.run_page(view)


def _texts(at: AppTest) -> list[str]:
    out = []
    for block in (at.main, at.sidebar):
        for kind in ("markdown", "caption", "info", "warning", "error", "title", "subheader"):
            out.extend(str(e.value) for e in getattr(block, kind))
    return out


def _open(
    path: Path, view: str, t: dt.datetime | str | None = None
) -> tuple[AppTest, RecordingSource]:
    rec = RecordingSource(SnapshotSource(path))
    app.use_archive(Archive(rec))
    at = AppTest.from_function(_script, args=(view,), default_timeout=30)
    if t is not None:
        at.query_params["t"] = t if isinstance(t, str) else iso_utc(t)
    at.run()
    return at, rec


def _not_in_snapshot(at: AppTest) -> list[str]:
    return [x for x in _texts(at) if "Not in the public snapshot" in x]


# --------------------------------------------------------------------------- the export


def test_the_export_records_every_window_request_and_its_record(exported: Any) -> None:
    path, record_path, res = exported
    snap = SnapshotSource(path)
    keys = set(snap.keys())
    assert meta_request().key in keys
    for w in WINDOWS:
        for issue in w.issue_times(HALF):
            assert {r.key for r in issue_requests(issue, FULL)} <= keys
    # every event's detail
    assert {k for k in keys if k.startswith("/v1/anomalies/")} == {
        f"/v1/anomalies/{e['event_id']}" for e in SyntheticApi().events
    }
    assert len(keys) == res.requests == snap.info["requests"]
    assert [Window.from_info(x) for x in snap.info["windows"]] == WINDOWS
    assert snap.info["opening_rule"] == 4 and snap.info["api"]["build"] == HEALTH["build"]
    record = SnapshotRecord.load(record_path)
    assert path.name == f"gridcast-snapshot-{record.sha256[:12]}.zip"
    assert record.url.endswith(f"/m6-snapshot/{path.name}")
    assert record.bytes == path.stat().st_size and record.api_build == "c" * 40
    check_file(path, record)


def test_one_window_holds_96_issue_times_and_143_evolution_targets() -> None:
    w = WINDOWS[0]
    keys = {r.key for issue in w.issue_times(HALF) for r in issue_requests(issue, FULL)}
    by_path: dict[str, int] = {}
    for k in keys:
        p = k.split("?")[0]
        by_path[p] = by_path.get(p, 0) + 1
    assert by_path == {
        "/v1/forecasts/demand": 96,
        "/v1/forecasts/price": 96,
        "/v1/forecasts/demand/explain": 96,
        "/v1/forecasts/demand/evolution": 143,  # targets D−1 00:30 → D+1 23:30 NEM
        "/v1/actuals": 4,  # D−2 → D+1: the forecast chart starts 6 h before the issue time
    }


def test_a_server_error_during_the_export_writes_nothing(tmp_path: Path) -> None:
    api = SyntheticApi(faults={"/v1/forecasts/demand/explain": (503, {"detail": "busy"})})
    with pytest.raises(ValueError, match="500 or above"):
        export(api, HEALTH, WINDOWS[:1], load_config(), tmp_path, tmp_path / "r.json", "c" * 40)
    assert list(tmp_path.iterdir()) == []


# --------------------------------------------------------------------------- the public app


def test_it_opens_on_the_opening_window_at_midnight(exported: Any) -> None:
    at, _ = _open(exported[0], text.FORECAST)
    assert not at.exception
    assert at.session_state["w_window"] == 1  # rule 4, in rule order: 2, 4, 5
    assert at.session_state["t"] == from_nem(dt.date(2026, 3, 14))
    assert at.selectbox(key="w_window").options == [
        "20 Jan 2026 · holdout highest error",
        "14 Mar 2026 · holdout median day",
        "13 Feb 2024 · dev largest event",
    ]
    assert "Window 4 of 3: Holdout · median-error day · Sat 14 Mar 2026." in [
        c.value for c in at.sidebar.caption
    ]


def test_a_link_into_a_window_opens_that_window(exported: Any) -> None:
    at, _ = _open(exported[0], text.FORECAST, T_DEV)
    assert at.session_state["w_window"] == 2 and at.session_state["t"] == T_DEV
    assert not any(w.value for w in at.sidebar.warning)


def test_a_link_outside_the_windows_is_noted_and_opens_the_opening_window(exported: Any) -> None:
    at, _ = _open(exported[0], text.FORECAST, "2025-01-01T00:00:00Z")
    assert at.session_state["w_window"] == 1
    assert at.session_state["t"] == from_nem(dt.date(2026, 3, 14))
    assert any("not in the public snapshot's windows" in w.value for w in at.sidebar.warning)


def test_choosing_a_window_moves_t_to_its_midnight(exported: Any) -> None:
    at, _ = _open(exported[0], text.FORECAST)
    at.selectbox(key="w_window").set_value(WINDOWS[2].option).run()
    assert at.session_state["t"] == from_nem(dt.date(2024, 2, 13))
    assert not at.exception and not _not_in_snapshot(at)


def test_steps_and_dates_stay_inside_the_window(exported: Any) -> None:
    at, _ = _open(exported[0], text.FORECAST)  # 00:00 NEM 14 Mar 2026
    w = WINDOWS[1]
    at.button(key="step_day_1").click().run()
    assert at.session_state["t"] == w.grid(FULL).last_moment  # 23:59 NEM 14 Mar
    at.button(key="step_issue_1").click().run()
    assert at.session_state["t"] == w.last_issue(HALF)
    for _ in range(3):
        at.button(key="step_day_-1").click().run()
    assert at.session_state["t"] == w.first_issue
    d = at.date_input(key="w_date")
    assert (d.min, d.max) == (dt.date(2026, 3, 13), dt.date(2026, 3, 14))
    assert not at.exception and not _not_in_snapshot(at)


@pytest.mark.parametrize("view", list(app.PAGES))
@pytest.mark.parametrize(
    "t",
    [
        T_DEV,
        T_HOLD,
        from_nem(dt.date(2026, 3, 13)),
        from_nem(dt.date(2026, 3, 14), dt.time(23, 59)),
    ],
)
def test_every_view_passes_its_checks_from_the_snapshot(
    exported: Any, view: str, t: dt.datetime
) -> None:
    at, rec = _open(exported[0], view, t)
    assert not at.exception and not _not_in_snapshot(at)
    info = snapshot_info(rec)
    assert info is not None
    run = checks.collect(at, view, t, True, rec.replies, snapshot=info)
    problems = checks.failures(checks.judge(run, FULL, MERGE_GAP))
    assert not problems, problems
    assert text.snapshot_note(info) in run.sidebar


def test_v4_catches_a_missing_snapshot_note(exported: Any) -> None:
    at, rec = _open(exported[0], text.FORECAST, T_DEV)
    info = dict(snapshot_info(rec) or {})
    info["events"] = 999  # a note the page did not show
    run = checks.collect(at, text.FORECAST, T_DEV, True, rec.replies, snapshot=info)
    assert "missing the public snapshot's note" in checks.disclosures(run, FULL)


def test_every_choice_on_a_page_is_in_the_snapshot(exported: Any) -> None:
    """Choices away from the defaults: another lead, the last evolution target, another
    event and the longest anomaly window, at a moment off the issue grid."""
    at, _ = _open(exported[0], text.EXPLAIN, T_HOLD)
    issue = iso_utc(issue_time_at(T_HOLD, FULL))
    lead = at.selectbox(key=f"explain_lead-{issue}")
    lead.set_value(lead.options[-1]).run()
    assert not at.exception and not _not_in_snapshot(at)

    at, _ = _open(exported[0], text.EVOLUTION, T_HOLD)
    target = at.selectbox(key=f"evolution_target-{issue}")
    target.set_value(target.options[-1]).run()
    assert not at.exception and not _not_in_snapshot(at)

    at, _ = _open(exported[0], text.ANOMALIES, T_DEV)
    at.selectbox(key="anomaly_window").set_value("1 year").run()
    pick = at.selectbox(key=f"anomaly_event-{iso_utc(T_DEV)}")
    assert len(pick.options) > 1
    pick.set_value(pick.options[-1]).run()
    assert not at.exception and not _not_in_snapshot(at)


def test_a_snapshot_without_windows_replays_the_whole_archive(tmp_path: Path) -> None:
    """A recording with no windows (as in step 2's tests) keeps the full picker."""
    from gridcast.dashboard.source import write_snapshot

    rec = RecordingSource(SyntheticApi())
    rec.fetch(meta_request())
    path = tmp_path / "plain.zip"
    write_snapshot(path, rec.replies, {})
    assert windows_of(SnapshotSource(path).info) == []
    at, _ = _open(path, text.FORECAST, T_DEV)
    assert "w_window" not in at.session_state and at.session_state["t"] == T_DEV


# --------------------------------------------------------------------------- the live app


def test_the_live_app_opens_where_every_product_is_published() -> None:
    meta = SyntheticApi().meta()
    assert opening_issue(meta, FULL) == PRICE_LAST < FULL.last_issue
    app.use_archive(Archive(SyntheticApi()))
    at = AppTest.from_function(_script, args=(text.FORECAST,), default_timeout=30)
    at.run()
    assert at.session_state["t"] == PRICE_LAST
    assert not at.warning, "both charts draw at the opening moment"
    assert len(at.get("plotly_chart")) == 2


def test_the_opening_issue_is_on_the_grid_and_in_the_range() -> None:
    meta = SyntheticApi().meta()
    meta["products"][1]["splits"][1]["last_issue"] = "2026-09-29T14:07:00Z"
    assert opening_issue(meta, FULL) == PRICE_LAST
    meta["products"][1]["splits"][1]["last_issue"] = "2030-01-01T00:00:00Z"
    assert opening_issue(meta, FULL) == FULL.last_issue


# --------------------------------------------------------------------------- record and download

SHA = "ab" * 32


def _record(tmp_path: Path, **over: Any) -> Path:
    data = {
        "url": "https://github.com/o/r/releases/download/t/a.zip",
        "sha256": SHA,
        "bytes": 10,
        "exported_at": "2026-12-01T00:00:00Z",
        "api_build": "c" * 40,
        "requests": 3,
        **over,
    }
    p = tmp_path / "snapshot.json"
    p.write_text(json.dumps(data))
    return p


@pytest.mark.parametrize(
    "over", [{"sha256": "AB" * 32}, {"sha256": "ab"}, {"url": "http://x/a.zip"}, {"bytes": 0}]
)
def test_a_bad_record_is_refused(tmp_path: Path, over: dict[str, Any]) -> None:
    with pytest.raises(SourceError, match="not a valid snapshot record"):
        SnapshotRecord.load(_record(tmp_path, **over))


def test_a_missing_record_says_none_is_recorded(tmp_path: Path) -> None:
    with pytest.raises(SourceError, match="No public snapshot is recorded yet"):
        SnapshotRecord.load(tmp_path / "snapshot.json")


def _serving(body: bytes, status: int = 200) -> tuple[httpx.MockTransport, list[str]]:
    calls: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return httpx.Response(status, content=body)

    return httpx.MockTransport(handle), calls


def test_the_download_is_checked_and_kept_under_its_hash(exported: Any, tmp_path: Path) -> None:
    path, record_path, _ = exported
    record = SnapshotRecord.load(record_path)
    transport, calls = _serving(path.read_bytes())
    got = download(record, tmp_path / "cache", transport)
    assert got.read_bytes() == path.read_bytes() and len(calls) == 1
    assert download(record, tmp_path / "cache", transport) == got and len(calls) == 1  # cached
    got.write_bytes(b"damaged")
    assert download(record, tmp_path / "cache", transport).read_bytes() == path.read_bytes()
    assert len(calls) == 2  # a damaged copy is downloaded again


def test_a_tampered_download_is_refused_and_removed(exported: Any, tmp_path: Path) -> None:
    path, record_path, _ = exported
    record = SnapshotRecord.load(record_path)
    raw = path.read_bytes()
    transport, _ = _serving(raw[:-1] + bytes([raw[-1] ^ 1]))  # one bit flipped
    with pytest.raises(SourceError, match="is not the recorded one"):
        download(record, tmp_path / "cache", transport)
    assert list((tmp_path / "cache").iterdir()) == []


def test_a_failed_download_names_the_host(tmp_path: Path) -> None:
    record = SnapshotRecord.load(_record(tmp_path))
    transport, _ = _serving(b"", status=404)
    with pytest.raises(SourceError, match=r"from github.com \(HTTP 404\)"):
        download(record, tmp_path / "cache", transport)

    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route", request=request)

    with pytest.raises(SourceError, match=r"could not be downloaded from github\.com") as exc:
        download(record, tmp_path / "cache", httpx.MockTransport(refuse))
    assert "no route" not in str(exc.value)
    assert list((tmp_path / "cache").iterdir()) == []


def test_a_tampered_local_file_is_refused(exported: Any, tmp_path: Path) -> None:
    path, record_path, _ = exported
    assert len(open_snapshot(record_path, path, tmp_path)) > 0
    bad = tmp_path / "bad.zip"
    bad.write_bytes(path.read_bytes() + b"\x00")
    with pytest.raises(SourceError, match="not the recorded public snapshot"):
        open_snapshot(record_path, bad, tmp_path)
    with pytest.raises(SourceError, match="does not exist"):
        open_snapshot(record_path, tmp_path / "none.zip", tmp_path)


def test_the_app_shows_a_refused_snapshot_without_a_traceback(
    exported: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, record_path, _ = exported
    bad = tmp_path / "bad.zip"
    bad.write_bytes(path.read_bytes() + b"\x00")
    monkeypatch.setenv("GRIDCAST_DASHBOARD_SOURCE", "snapshot")
    monkeypatch.setenv("GRIDCAST_DASHBOARD_SNAPSHOT_RECORD", str(record_path))
    monkeypatch.setenv("GRIDCAST_DASHBOARD_SNAPSHOT", str(bad))
    app._configured_archive.clear()
    try:
        at = AppTest.from_function(_script, args=(text.FORECAST,), default_timeout=30)
        at.run()
        assert not at.exception
        assert [e.value for e in at.error] == [
            f"bad.zip is not the recorded public snapshot (SHA-256 "
            f"{__import__('hashlib').sha256(bad.read_bytes()).hexdigest()[:12]}…, recorded "
            f"{SnapshotRecord.load(record_path).sha256[:12]}…): refused."
        ]
    finally:
        app._configured_archive.clear()


def test_windows_of_lists_them_in_rule_order() -> None:
    info = {"windows": [w.as_info() for w in WINDOWS[::-1]]}
    assert [w.rule for w in windows_of(info)] == [2, 4, 5]
    assert windows_of(None) == [] and windows_of({}) == []
    assert WINDOWS[0].title == "Holdout · highest-error day · Tue 20 Jan 2026"
    assert WINDOWS[0].opening == dt.datetime(2026, 1, 19, 14, 0, tzinfo=UTC)
