"""The dashboard's data sources (m6_plan.md §1, §2.4, §2.5; step 1).

Requests are canonical; the API source sends them as built and reports failures without an
exception's text (V5); a snapshot replays exactly what was recorded and nothing else (V2);
the cache keeps what is immutable; the archive's requests are aligned as planned.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import socket
import threading
import zipfile
from pathlib import Path
from typing import Any

import httpx
import pytest

from gridcast.dashboard import source as src
from gridcast.dashboard.source import (
    ApiError,
    ApiSource,
    Archive,
    BadReply,
    CachingSource,
    NotInSnapshot,
    RecordingSource,
    Reply,
    Request,
    SnapshotSource,
    SourceError,
    Unreachable,
    write_snapshot,
)
from gridcast.dashboard.times import NEM, UTC
from tests.dashboard_fixtures import FakeSource, fake_event, fake_meta

T = dt.datetime(2024, 2, 13, 2, 0, tzinfo=UTC)

# --------------------------------------------------------------------------- requests


def test_a_request_is_canonical() -> None:
    a = Request.of("/v1/anomalies", start=T, end=T + dt.timedelta(days=1), limit=500, after=None)
    b = Request.of("/v1/anomalies", limit=500, end=T + dt.timedelta(days=1), start=T)
    assert a == b
    assert a.key == "/v1/anomalies?end=2024-02-14T02:00:00Z&limit=500&start=2024-02-13T02:00:00Z"
    assert Request.of("/v1/meta").key == "/v1/meta"


def test_a_request_sends_times_in_utc() -> None:
    nem = T.astimezone(NEM)
    assert Request.of("/v1/forecasts/demand", issue_time=nem) == Request.of(
        "/v1/forecasts/demand", issue_time=T
    )
    with pytest.raises(ValueError, match="offset"):
        Request.of("/v1/forecasts/demand", issue_time=dt.datetime(2024, 2, 13, 2, 0))
    with pytest.raises(ValueError, match="starts with"):
        Request.of("v1/meta")


def test_a_cursor_is_encoded_in_the_key() -> None:
    r = Request.of("/v1/anomalies", after="a/b+c=")
    assert r.key == "/v1/anomalies?after=a%2Fb%2Bc%3D"


# --------------------------------------------------------------------------- the API source


def _api(handler: Any) -> ApiSource:
    return ApiSource("http://api.test:8000/", transport=httpx.MockTransport(handler))


def test_the_api_source_sends_the_request_and_keeps_the_bytes() -> None:
    seen: list[httpx.Request] = []
    body = b'{"point_mw":7123.456789012345,"leads":[1,2]}'

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, content=body, headers={"content-type": "application/json"})

    reply = _api(handler).fetch(Request.of("/v1/forecasts/demand", issue_time=T))
    assert (reply.status, reply.raw) == (200, body)
    assert reply.body == {"point_mw": 7123.456789012345, "leads": [1, 2]}
    assert str(seen[0].url) == (
        "http://api.test:8000/v1/forecasts/demand?issue_time=2024-02-13T02%3A00%3A00Z"
    )
    assert seen[0].url.params["issue_time"] == "2024-02-13T02:00:00Z"


@pytest.mark.parametrize("status", [404, 422, 500, 503])
def test_the_api_source_returns_error_replies(status: int) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json={"detail": f"no {status}"})

    reply = _api(handler).fetch(Request.of("/v1/meta"))
    assert reply.status == status
    assert reply.body == {"detail": f"no {status}"}


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (httpx.ConnectError, "could not connect"),
        (httpx.ReadTimeout, "timed out"),
        (httpx.RemoteProtocolError, "the connection failed"),
    ],
)
def test_an_unreachable_api_is_named_without_the_exceptions_text(
    error: type[httpx.TransportError], reason: str
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise error("secret internals [Errno 61]", request=request)

    with pytest.raises(Unreachable) as info:
        _api(handler).fetch(Request.of("/health"))
    assert str(info.value) == f"The API at http://api.test:8000 did not answer ({reason})."
    assert "secret" not in str(info.value)
    assert info.value.__cause__ is None
    assert info.value.__suppress_context__


def test_a_closed_port_is_unreachable() -> None:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    api = ApiSource(f"http://127.0.0.1:{port}", timeout_s=2)
    with pytest.raises(Unreachable, match=f"127.0.0.1:{port} did not answer"):
        api.fetch(Request.of("/health"))
    api.close()


def test_a_non_json_reply_is_refused() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(502, text="<html>Bad Gateway</html>")

    with pytest.raises(BadReply, match="/v1/meta answered HTTP 502 without a JSON body"):
        _api(handler).fetch(Request.of("/v1/meta"))


# --------------------------------------------------------------------------- the archive's requests


def test_archive_raises_the_apis_detail() -> None:
    fake = FakeSource()
    fake.add(Request.of("/v1/forecasts/demand", issue_time=T), 404, {"detail": "nothing there"})
    fake.add(Request.of("/v1/forecasts/price", issue_time=T), 500, {"oops": 1})
    archive = Archive(fake)
    with pytest.raises(ApiError) as info:
        archive.demand(T)
    assert (info.value.status, str(info.value)) == (404, "nothing there")
    with pytest.raises(ApiError, match="HTTP 500 without a detail"):
        archive.price(T)


def test_health_is_returned_whatever_its_status() -> None:
    fake = FakeSource()
    fake.add(Request.of("/health"), 503, {"status": "unavailable", "checks": {}})
    reply = Archive(fake).health()
    assert (reply.status, reply.body["status"]) == (503, "unavailable")


def test_explanations_are_requested_for_every_lead() -> None:
    fake = FakeSource(handler=lambda r: Reply.of(200, {"leads": []}))
    Archive(fake).explain(T)
    assert fake.calls == ["/v1/forecasts/demand/explain?issue_time=2024-02-13T02:00:00Z"]


def test_actuals_are_requested_by_whole_nem_day() -> None:
    fake = FakeSource(handler=lambda r: Reply.of(200, {"intervals": []}))
    Archive(fake).actuals_day(dt.date(2024, 2, 13))
    assert fake.calls == ["/v1/actuals?end=2024-02-13T14:00:00Z&start=2024-02-12T14:00:00Z"]


def test_every_event_is_paged_through_once() -> None:
    meta = fake_meta()
    events = [fake_event(i, T + dt.timedelta(minutes=5 * i)) for i in range(1, 8)]
    pages = {None: (events[:3], "c1"), "c1": (events[3:6], "c2"), "c2": (events[6:], None)}

    def handler(request: Request) -> Reply:
        params = dict(request.params)
        part, nxt = pages[params.get("after")]
        return Reply.of(200, {"events": part, "next": nxt})

    fake = FakeSource(handler=handler)
    got = Archive(fake).events(meta)
    assert [e["event_id"] for e in got.events] == list(range(1, 8))
    assert got.requests == fake.calls
    window = "end=2026-09-21T16:50:00Z&limit=500&start=2022-05-01T23:30:00Z"
    assert fake.calls == [
        f"/v1/anomalies?{window}",
        f"/v1/anomalies?after=c1&{window}",
        f"/v1/anomalies?after=c2&{window}",
    ]


def test_no_events_without_a_run_range() -> None:
    meta = fake_meta()
    for run in meta["anomalies"]:  # runs without events
        run["first_event"] = run["last_event"] = None
    fake = FakeSource()
    assert Archive(fake).events(meta) == src.EventList([], [])
    assert fake.calls == []


def test_a_cursor_that_never_ends_is_stopped(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(src, "MAX_PAGES", 3)
    fake = FakeSource(handler=lambda r: Reply.of(200, {"events": [], "next": "again"}))
    with pytest.raises(SourceError, match="did not end after 3 pages"):
        Archive(fake).events(fake_meta())
    assert len(fake.calls) == 3


# --------------------------------------------------------------------------- snapshots


LATER = dt.datetime(2030, 1, 1, tzinfo=UTC)


def _recorded() -> dict[Request, Reply]:
    return {
        Request.of("/v1/meta"): Reply(200, {"a": 1.5}, b'{"a": 1.5}'),
        Request.of("/v1/forecasts/demand", issue_time=T): Reply.of(
            200, {"point_mw": 0.1 + 0.2, "unicode": "→ °C"}
        ),
        Request.of("/v1/forecasts/demand", issue_time=LATER): Reply.of(
            404, {"detail": "no forecast"}
        ),
    }


def _replies() -> dict[str, Reply]:
    return {r.key: reply for r, reply in _recorded().items()}


def test_a_snapshot_replays_exactly_what_was_recorded(tmp_path: Path) -> None:
    path = tmp_path / "snap.zip"
    write_snapshot(path, _replies(), {"api_build": "abc", "windows": 8})
    snap = SnapshotSource(path)
    assert snap.keys() == sorted(_replies())
    assert len(snap) == 3
    assert snap.info == {"api_build": "abc", "windows": 8}
    for request, want in _recorded().items():
        got = snap.fetch(request)
        assert (got.status, got.raw, got.body) == (want.status, want.raw, want.body)
    assert snap.name == "the public snapshot"
    snap.close()


def test_a_request_not_in_the_snapshot_says_so(tmp_path: Path) -> None:
    path = tmp_path / "snap.zip"
    write_snapshot(path, _replies(), {})
    snap = SnapshotSource(path)
    with pytest.raises(NotInSnapshot, match="Not in the public snapshot: /v1/actuals"):
        snap.fetch(Request.of("/v1/actuals", start=T, end=T + dt.timedelta(days=1)))


def test_snapshot_bytes_are_reproducible(tmp_path: Path) -> None:
    a, b = tmp_path / "a.zip", tmp_path / "b.zip"
    write_snapshot(a, _replies(), {"x": 1})
    write_snapshot(b, dict(reversed(list(_replies().items()))), {"x": 1})
    assert src.sha256_file(a) == src.sha256_file(b) == hashlib.sha256(a.read_bytes()).hexdigest()
    with zipfile.ZipFile(a) as zf:
        names = zf.namelist()
        assert names[0] == src.MANIFEST
        assert all(i.compress_type == zipfile.ZIP_DEFLATED for i in zf.infolist())
        assert {i.date_time for i in zf.infolist()} == {src.ZIP_TIME}
    assert not (tmp_path / "a.zip.partial").exists()


def test_a_snapshot_refuses_server_errors(tmp_path: Path) -> None:
    replies = _replies() | {"/v1/forecasts/demand/explain?issue_time=x": Reply.of(503, {})}
    with pytest.raises(ValueError, match="1 replies of 500 or above"):
        write_snapshot(tmp_path / "snap.zip", replies, {})
    assert not (tmp_path / "snap.zip").exists()


def test_a_file_that_is_not_a_snapshot_is_refused(tmp_path: Path) -> None:
    other = tmp_path / "other.zip"
    with zipfile.ZipFile(other, "w") as zf:
        zf.writestr("hello.txt", "hi")
    with pytest.raises(SourceError, match="not a dashboard snapshot"):
        SnapshotSource(other)
    newer = tmp_path / "newer.zip"
    with zipfile.ZipFile(newer, "w") as zf:
        zf.writestr(src.MANIFEST, json.dumps({"format": src.FORMAT, "version": 99}))
    with pytest.raises(SourceError, match="not a version-1 dashboard snapshot"):
        SnapshotSource(newer)


def test_recording_then_replaying_gives_the_pages_the_same_answers(tmp_path: Path) -> None:
    meta = fake_meta()
    events = [fake_event(1, T), fake_event(2, T + dt.timedelta(hours=1))]

    def handler(request: Request) -> Reply:
        if request.path == "/v1/meta":
            return Reply.of(200, meta)
        if request.path == "/v1/anomalies":
            return Reply.of(200, {"events": events, "next": None})
        if request.path == "/v1/actuals":
            return Reply.of(200, {"intervals": [{"demand_mw": 5000.125}]})
        return Reply.of(404, {"detail": "none"})

    def visit(archive: Archive) -> list[Any]:
        out: list[Any] = [archive.meta()]
        out.append(archive.events(out[0]))
        out.append(archive.actuals_day(dt.date(2024, 2, 13)))
        with pytest.raises(ApiError) as info:
            archive.demand(T)
        out.append((info.value.status, info.value.detail))
        return out

    live = FakeSource(handler=handler)
    rec = RecordingSource(live)
    first = visit(Archive(rec))
    path = tmp_path / "snap.zip"
    write_snapshot(path, rec.replies, {})
    snap = SnapshotSource(path)
    assert visit(Archive(snap)) == first
    assert snap.keys() == sorted(set(live.calls))
    with pytest.raises(NotInSnapshot):
        Archive(snap).price(T)


def test_recording_keeps_the_first_reply() -> None:
    answers = iter([Reply.of(200, {"n": 1}), Reply.of(200, {"n": 2})])
    rec = RecordingSource(FakeSource(handler=lambda r: next(answers)))
    rec.fetch(Request.of("/v1/meta"))
    rec.fetch(Request.of("/v1/meta"))
    assert rec.replies["/v1/meta"].body == {"n": 1}


# --------------------------------------------------------------------------- the cache


def _sized(n: int) -> Reply:
    return Reply(200, {"n": n}, b"x" * n)


def test_the_cache_answers_repeats_without_asking_again() -> None:
    fake = FakeSource(handler=lambda r: _sized(10))
    cache = CachingSource(fake, max_bytes=100)
    r = Request.of("/v1/meta")
    assert cache.fetch(r) is cache.fetch(r)
    assert fake.calls == ["/v1/meta"]
    assert r in cache
    assert cache.cached_bytes == 10


def test_the_cache_evicts_the_least_recently_used_by_size() -> None:
    sizes = {"/a": 40, "/b": 40, "/c": 40}
    fake = FakeSource(handler=lambda r: _sized(sizes[r.path]))
    cache = CachingSource(fake, max_bytes=100)
    a, b, c = (Request.of(p) for p in ("/a", "/b", "/c"))
    cache.fetch(a)
    cache.fetch(b)
    cache.fetch(a)  # a is now the most recent
    cache.fetch(c)  # 120 > 100: b goes
    assert (a in cache, b in cache, c in cache) == (True, False, True)
    assert cache.cached_bytes == 80


@pytest.mark.parametrize(("status", "kept"), [(200, True), (404, True), (500, False), (503, False)])
def test_the_cache_keeps_replies_below_500(status: int, kept: bool) -> None:
    fake = FakeSource(handler=lambda r: Reply.of(status, {"detail": "x"}))
    cache = CachingSource(fake, max_bytes=1000)
    cache.fetch(Request.of("/v1/meta"))
    cache.fetch(Request.of("/v1/meta"))
    assert len(fake.calls) == (1 if kept else 2)


def test_the_cache_skips_a_reply_larger_than_itself() -> None:
    fake = FakeSource(handler=lambda r: _sized(101))
    cache = CachingSource(fake, max_bytes=100)
    cache.fetch(Request.of("/big"))
    assert cache.cached_bytes == 0
    with pytest.raises(ValueError, match="positive"):
        CachingSource(fake, max_bytes=0)


def test_the_cache_is_shared_safely_between_threads() -> None:
    fake = FakeSource(handler=lambda r: _sized(int(r.path[1:]) % 7 + 1))
    cache = CachingSource(fake, max_bytes=50)
    errors: list[BaseException] = []

    def work(offset: int) -> None:
        try:
            for i in range(300):
                cache.fetch(Request.of(f"/{(i * 7 + offset) % 40}"))
        except BaseException as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(k,)) for k in range(8)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert not errors
    assert 0 < cache.cached_bytes <= 50
