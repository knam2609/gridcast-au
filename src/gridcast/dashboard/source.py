"""Where the dashboard's data comes from (m6_plan.md §1, §2.4, §2.5): one interface, two
implementations, so the pages cannot tell which one they use.

* :class:`ApiSource` asks the M5 API over HTTP.
* :class:`SnapshotSource` answers from responses recorded from the API (:func:`write_snapshot`).
* :class:`RecordingSource` wraps a source and keeps every request with its reply. The
  exporter (step 4) drives the pages' request code through it, so a snapshot holds exactly
  the requests the pages make.
* :class:`CachingSource` keeps replies in a bounded LRU cache. A snapshot never changes, so
  every reply below 500 is kept (a 503 may pass). From the API (M7 step 4d) the post split
  grows every 30 minutes, so only :func:`settled` replies are kept: those that can no longer
  change. Meta, health, monitoring and the event list are fetched on every run.

A :class:`Request` is a path and its query parameters; its :attr:`~Request.key` (sorted,
URL-encoded) is the same live and in a snapshot. A :class:`Reply` carries the HTTP status,
the parsed JSON body and the bytes as sent, which are what a snapshot records.

:class:`Archive` is the pages' only way in: one method per kind of request, built so that
moments share requests (actuals by whole NEM day; the v2 event list once, paged through
completely; explanations once per issue time, every lead). It raises :class:`ApiError` for
any status but 200, carrying the API's ``detail``.

Errors are :class:`SourceError`; ``str()`` of one is a message a page can show. None of them
carries an exception's text (V5): an unreachable API names its URL and a plain reason.

Snapshot file: a zip archive. ``manifest.json`` holds the format, an ``info`` object (what
was exported, from where) and, per request key, the status and the member holding the body;
each body is one member ``r/<sha256 of the key>.json`` with the API's bytes. Members are
deflated one by one and read on demand, so the whole snapshot is never parsed into memory.
The bytes are reproducible: sorted members, fixed timestamps and attributes.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import threading
import zipfile
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import quote, urlencode

import httpx

from gridcast.dashboard.times import floor_to, iso_utc, nem_date, nem_day_window, parse_utc

FORMAT = "gridcast-dashboard-snapshot"
FORMAT_VERSION = 1
MANIFEST = "manifest.json"
ZIP_TIME = (1980, 1, 1, 0, 0, 0)
EVENTS_PAGE = 500  # the API's largest page
MAX_PAGES = 1000  # a guard against a cursor that never ends

ParamValue = str | int | dt.datetime | None


# --------------------------------------------------------------------------- requests and replies


@dataclass(frozen=True, slots=True)
class Request:
    path: str
    params: tuple[tuple[str, str], ...] = ()

    @classmethod
    def of(cls, path: str, **params: ParamValue) -> Request:
        """A request with its parameters sorted by name; ``None`` drops a parameter and a
        datetime is sent as UTC (``…Z``)."""
        if not path.startswith("/"):
            raise ValueError(f"a request path starts with '/', got {path!r}")
        items = []
        for name, value in sorted(params.items()):
            if value is None:
                continue
            text = iso_utc(value) if isinstance(value, dt.datetime) else str(value)
            items.append((name, text))
        return cls(path, tuple(items))

    @property
    def key(self) -> str:
        """``path?a=1&b=2``: the same for the same request, whichever source answers it."""
        if not self.params:
            return self.path
        return f"{self.path}?{urlencode(self.params, safe=':', quote_via=quote)}"


@dataclass(frozen=True, slots=True)
class Reply:
    status: int
    body: Any = field(repr=False)
    raw: bytes = field(repr=False)

    @classmethod
    def of(cls, status: int, body: Any) -> Reply:
        """A reply built from a body (tests and fakes); ``raw`` is its compact JSON."""
        return cls(status, body, json.dumps(body, separators=(",", ":")).encode())


# --------------------------------------------------------------------------- errors


class SourceError(Exception):
    """A request the dashboard could not get an answer to; ``str()`` is shown to the user."""


class Unreachable(SourceError):
    def __init__(self, url: str, reason: str) -> None:
        super().__init__(f"The API at {url} did not answer ({reason}).")
        self.url = url
        self.reason = reason


class NotInSnapshot(SourceError):
    def __init__(self, request: Request) -> None:
        super().__init__(f"Not in the public snapshot: {request.key}")
        self.request = request


class BadReply(SourceError):
    def __init__(self, request: Request, status: int) -> None:
        super().__init__(f"{request.path} answered HTTP {status} without a JSON body.")
        self.request = request
        self.status = status


class ApiError(SourceError):
    """The API answered, but not with 200: its ``detail`` is the message."""

    def __init__(self, request: Request, status: int, body: Any) -> None:
        detail = body.get("detail") if isinstance(body, dict) else None
        text = detail if isinstance(detail, str) else f"HTTP {status} without a detail"
        super().__init__(text)
        self.request = request
        self.status = status
        self.detail = text
        self.body = body


def _parse(request: Request, status: int, raw: bytes) -> Any:
    try:
        return json.loads(raw)
    except ValueError:
        raise BadReply(request, status) from None


# --------------------------------------------------------------------------- sources


class Source(Protocol):
    @property
    def name(self) -> str:
        """What answers, for messages: the API's URL or the snapshot."""
        ...

    def fetch(self, request: Request) -> Reply:
        """The reply to ``request``, whatever its status. Raises :class:`Unreachable`,
        :class:`NotInSnapshot` or :class:`BadReply` when there is no reply to give."""
        ...


class ApiSource:
    """The M5 API over HTTP. ``transport`` is for tests (``httpx.MockTransport``)."""

    def __init__(
        self,
        base_url: str,
        timeout_s: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._client = httpx.Client(
            base_url=self.base_url,
            timeout=timeout_s,
            transport=transport,
            headers={"Accept": "application/json"},
        )

    @property
    def name(self) -> str:
        return f"the API at {self.base_url}"

    def fetch(self, request: Request) -> Reply:
        try:
            r = self._client.get(request.path, params=list(request.params))
        except httpx.TimeoutException:
            raise Unreachable(self.base_url, "timed out") from None
        except httpx.ConnectError:
            raise Unreachable(self.base_url, "could not connect") from None
        except httpx.TransportError:
            raise Unreachable(self.base_url, "the connection failed") from None
        raw = r.content
        return Reply(r.status_code, _parse(request, r.status_code, raw), raw)

    def close(self) -> None:
        self._client.close()


class SnapshotSource:
    """Responses recorded from the API, read from a snapshot file (see the module docstring)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        try:
            self._zip = zipfile.ZipFile(path)
        except (OSError, zipfile.BadZipFile):
            raise SourceError(f"{path.name} is not a readable snapshot file.") from None
        self._lock = threading.Lock()
        try:
            manifest = json.loads(self._zip.read(MANIFEST))
        except (KeyError, ValueError):
            self._zip.close()
            raise SourceError(f"{path.name} is not a dashboard snapshot (no manifest).") from None
        if manifest.get("format") != FORMAT or manifest.get("version") != FORMAT_VERSION:
            self._zip.close()
            raise SourceError(f"{path.name} is not a version-{FORMAT_VERSION} dashboard snapshot.")
        self.info: dict[str, Any] = manifest["info"]
        self._index: dict[str, tuple[int, str]] = {
            key: (int(entry["status"]), str(entry["member"]))
            for key, entry in manifest["requests"].items()
        }

    @property
    def name(self) -> str:
        return "the public snapshot"

    def keys(self) -> list[str]:
        return sorted(self._index)

    def __len__(self) -> int:
        return len(self._index)

    def fetch(self, request: Request) -> Reply:
        entry = self._index.get(request.key)
        if entry is None:
            raise NotInSnapshot(request)
        status, member = entry
        with self._lock:  # one file handle; members are read one at a time
            raw = self._zip.read(member)
        return Reply(status, _parse(request, status, raw), raw)

    def close(self) -> None:
        self._zip.close()


class RecordingSource:
    """Every request made through it, with its reply (the first one, if asked twice)."""

    def __init__(self, inner: Source) -> None:
        self.inner = inner
        self.replies: dict[str, Reply] = {}
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        return self.inner.name

    def fetch(self, request: Request) -> Reply:
        reply = self.inner.fetch(request)
        with self._lock:
            self.replies.setdefault(request.key, reply)
        return reply


def below_500(request: Request, reply: Reply) -> bool:
    """A snapshot's replies never change: keep all but server errors."""
    return reply.status < 500


VOLATILE = ("/health", "/v1/meta", "/v1/anomalies")
ISSUE_EVERY = dt.timedelta(minutes=30)
INTERVAL = dt.timedelta(minutes=5)


def settled(request: Request, reply: Reply) -> bool:
    """Whether a reply of the live API can no longer change, so it may be kept.

    * Only a 200 (an issue time not yet published answers 404 now and 200 later).
    * Never meta, health, the monitoring endpoints or the event list: they grow.
    * A forecast, an explanation or one event, once served, never changes (rows are only
      added, never changed).
    * An evolution once it holds the newest issue time before its target: cycles publish in
      order, so nothing can join it after that.
    * A NEM day of actuals once all 288 intervals are stored.
    """
    if reply.status != 200:
        return False
    path = request.path
    if path in VOLATILE or path.startswith("/v1/monitor/"):
        return False
    body = reply.body
    if path == "/v1/forecasts/demand/evolution":
        target = parse_utc(body["target_end"])
        newest = floor_to(target - dt.timedelta(microseconds=1), ISSUE_EVERY)
        items = body["items"]
        return bool(items) and parse_utc(items[-1]["issue_time"]) == newest
    if path == "/v1/actuals":
        span = parse_utc(body["end"]) - parse_utc(body["start"])
        return len(body["intervals"]) == span // INTERVAL
    return True


class CachingSource:
    """A bounded LRU cache of replies, by their raw size. Only replies that ``keep`` accepts
    are kept (by default all below 500), and none larger than the whole cache."""

    def __init__(
        self,
        inner: Source,
        max_bytes: int,
        keep: Callable[[Request, Reply], bool] = below_500,
    ) -> None:
        if max_bytes <= 0:
            raise ValueError("max_bytes must be positive")
        self.inner = inner
        self.max_bytes = max_bytes
        self.keep = keep
        self._replies: OrderedDict[str, Reply] = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        return self.inner.name

    @property
    def cached_bytes(self) -> int:
        return self._bytes

    def __contains__(self, request: Request) -> bool:
        return request.key in self._replies

    def fetch(self, request: Request) -> Reply:
        key = request.key
        with self._lock:
            hit = self._replies.get(key)
            if hit is not None:
                self._replies.move_to_end(key)
                return hit
        reply = self.inner.fetch(request)  # outside the lock: a slow request blocks no one
        if not self.keep(request, reply) or len(reply.raw) > self.max_bytes:
            return reply
        with self._lock:
            if key not in self._replies:
                self._replies[key] = reply
                self._bytes += len(reply.raw)
                while self._bytes > self.max_bytes:
                    _, old = self._replies.popitem(last=False)
                    self._bytes -= len(old.raw)
        return reply


def snapshot_info(source: Source) -> Mapping[str, Any] | None:
    """The ``info`` of the snapshot that ``source`` answers from, through any wrappers
    (``inner``); ``None`` when it is not a snapshot."""
    for _ in range(16):
        if isinstance(source, SnapshotSource):
            return source.info
        inner = getattr(source, "inner", None)
        if inner is None:
            return None
        source = inner
    return None


# --------------------------------------------------------------------------- snapshot files


def member_name(key: str) -> str:
    return f"r/{hashlib.sha256(key.encode()).hexdigest()}.json"


def _zip_info(name: str) -> zipfile.ZipInfo:
    zi = zipfile.ZipInfo(name, date_time=ZIP_TIME)
    zi.compress_type = zipfile.ZIP_DEFLATED
    zi.create_system = 3
    zi.external_attr = 0o644 << 16
    return zi


def write_snapshot(path: Path, replies: Mapping[str, Reply], info: Mapping[str, Any]) -> None:
    """Write ``replies`` (request key → reply) as a snapshot file, atomically.

    Refuses a reply of 500 or above: those can be transient (a 503), so an export must run
    against a healthy API.
    """
    bad = sorted(k for k, r in replies.items() if r.status >= 500)
    if bad:
        raise ValueError(f"{len(bad)} replies of 500 or above, e.g. {bad[0]}: not recorded")
    keys = sorted(replies)
    manifest = {
        "format": FORMAT,
        "version": FORMAT_VERSION,
        "info": dict(info),
        "requests": {
            k: {"status": replies[k].status, "member": member_name(k), "bytes": len(replies[k].raw)}
            for k in keys
        },
    }
    tmp = path.with_name(path.name + ".partial")
    with zipfile.ZipFile(tmp, "w", compresslevel=9) as zf:
        zf.writestr(_zip_info(MANIFEST), json.dumps(manifest, indent=1, sort_keys=True))
        for k in keys:
            zf.writestr(_zip_info(member_name(k)), replies[k].raw)
    tmp.replace(path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# --------------------------------------------------------------------------- the pages' requests


def meta_request() -> Request:
    return Request.of("/v1/meta")


def demand_request(issue_time: dt.datetime) -> Request:
    return Request.of("/v1/forecasts/demand", issue_time=issue_time)


def price_request(issue_time: dt.datetime) -> Request:
    return Request.of("/v1/forecasts/price", issue_time=issue_time)


def explain_request(issue_time: dt.datetime) -> Request:
    """Every lead at once (the explanation view picks one), so the live and snapshot apps
    make the same request and it is fetched once per issue time."""
    return Request.of("/v1/forecasts/demand/explain", issue_time=issue_time)


def evolution_request(target_end: dt.datetime) -> Request:
    return Request.of("/v1/forecasts/demand/evolution", target_end=target_end)


def actuals_request(day: dt.date) -> Request:
    """The 288 intervals of one NEM day."""
    start, end = nem_day_window(day)
    return Request.of("/v1/actuals", start=start, end=end)


def target_actuals_request(target_end: dt.datetime, step: dt.timedelta) -> Request:
    """The NEM day of actuals holding the interval that ends at ``target_end``."""
    return actuals_request(nem_date(target_end - step))


def event_request(event_id: int) -> Request:
    return Request.of(f"/v1/anomalies/{int(event_id)}")


def monitor_status_request() -> Request:
    return Request.of("/v1/monitor/status")


def monitor_cycles_request(start: dt.datetime, end: dt.datetime) -> Request:
    return Request.of("/v1/monitor/cycles", start=start, end=end)


def monitor_ticks_request(start: dt.datetime, end: dt.datetime) -> Request:
    return Request.of("/v1/monitor/ticks", start=start, end=end)


def monitor_alarms_request(start: dt.datetime, end: dt.datetime) -> Request:
    return Request.of("/v1/monitor/alarms", start=start, end=end)


def monitor_days_request(start: dt.datetime, end: dt.datetime) -> Request:
    return Request.of("/v1/monitor/days", start=start, end=end)


@dataclass(frozen=True)
class EventList:
    """Every served event, in the API's order, and the requests of its pages."""

    events: list[Any]
    requests: list[str]


class Archive:
    """The requests the pages make, through one source. Every method but :meth:`health`
    returns the parsed body of a 200 and raises :class:`ApiError` otherwise."""

    def __init__(self, source: Source) -> None:
        self.source = source

    def get(self, request: Request) -> Any:
        reply = self.source.fetch(request)
        if reply.status != 200:
            raise ApiError(request, reply.status, reply.body)
        return reply.body

    def health(self) -> Reply:
        """``/health`` answers 503 with a full body when the stored endpoints cannot work."""
        return self.source.fetch(Request.of("/health"))

    def meta(self) -> Any:
        return self.get(meta_request())

    def demand(self, issue_time: dt.datetime) -> Any:
        return self.get(demand_request(issue_time))

    def price(self, issue_time: dt.datetime) -> Any:
        return self.get(price_request(issue_time))

    def explain(self, issue_time: dt.datetime) -> Any:
        return self.get(explain_request(issue_time))

    def evolution(self, target_end: dt.datetime) -> Any:
        return self.get(evolution_request(target_end))

    def actuals_day(self, day: dt.date) -> Any:
        return self.get(actuals_request(day))

    def event(self, event_id: int) -> Any:
        return self.get(event_request(event_id))

    def monitor_status(self) -> Any:
        return self.get(monitor_status_request())

    def monitor_cycles(self, start: dt.datetime, end: dt.datetime) -> Any:
        return self.get(monitor_cycles_request(start, end))

    def monitor_ticks(self, start: dt.datetime, end: dt.datetime) -> Any:
        return self.get(monitor_ticks_request(start, end))

    def events(self, meta: Mapping[str, Any]) -> EventList:
        """Every served (v2) event, paged through in the API's order. The window is fixed by
        ``meta``: from the first run's first event to just after the last run's last one
        (``first_event``/``last_event`` are first interval ends; ``end`` is exclusive)."""
        runs = meta["anomalies"]
        firsts = [parse_utc(r["first_event"]) for r in runs if r["first_event"] is not None]
        lasts = [parse_utc(r["last_event"]) for r in runs if r["last_event"] is not None]
        if not firsts or not lasts:
            return EventList([], [])
        start = min(firsts)
        end = max(lasts) + dt.timedelta(minutes=int(meta["lead_minutes"]))
        events: list[Any] = []
        keys: list[str] = []
        after: str | None = None
        for _ in range(MAX_PAGES):
            request = Request.of(
                "/v1/anomalies", start=start, end=end, limit=EVENTS_PAGE, after=after
            )
            page = self.get(request)
            keys.append(request.key)
            events.extend(page["events"])
            after = page["next"]
            if after is None:
                return EventList(events, keys)
        raise SourceError(f"the event list did not end after {MAX_PAGES} pages")
