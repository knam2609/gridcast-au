"""``gridcast dashboard-verify``: V1–V5 (m6_plan.md §3; step 5 and its question round).

**Refused** (nothing run or saved) unless (:func:`preflight`):

* ``/health`` is ``ok`` and the API is the clean container image of the checkout's HEAD, with
  a clean checkout (M5's rule, :func:`gridcast.api.verify.build_problems`);
* **the no-change gate** (:func:`gate`): no input of the API image changed between the
  export's commit (``dashboard/snapshot.json``'s ``api_build``) and HEAD, except the
  dashboard's own code (:data:`EXEMPT_DIRS`, :data:`EXEMPT_FILES`) and the ``dashboard``
  section of ``configs/base.yaml``. The API never imports those (a unit test). This is how
  V2's "the clean image of the export's commit" is met;
* the snapshot file under the data root has the recorded SHA-256 and was recorded from the
  export's commit;
* the dashboard container answers Streamlit's health check and is the clean image of HEAD.

**What runs**, in order (pages under ``AppTest`` in this process, through the app's own
``run_page``; the checks of :mod:`gridcast.showcase.checks`):

1. **V2, parity:** every recorded response, parsed, against the live API's response to the
   same request (status and body, :func:`~gridcast.showcase.tables.same_json`). Whether the
   bytes are identical is reported only.
2. **S** (the snapshot, as the public app reads it): at each of the 768 issue times of the
   8 windows, each view in its default state; the explanation also at one seeded lead; at
   each window's last moment, every other evolution target. V1, V3 and V4 judge each state,
   and a request the snapshot lacks fails V2. Each moment's explanation figure is also built
   for every lead (the page's builder, serialised as Streamlit does) and its traces judged
   (V1, V3), with no page run.
3. **L** (the live API): ``live_moments`` moments drawn uniformly at minute resolution over
   the replay; each view in its default state, plus one seeded explanation lead and one
   seeded evolution target. API request times per view are kept (reported only).
4. **V5:** each view against a closed port; each view's main request answered 404 and 422
   by the real API (a request it refuses put in its place), and 500 by a stub (the API's
   error body, and a body that is not JSON): the API never answers 500 by design. A
   tampered snapshot file, through the configured app and through the download. Last, the
   **degraded API:** the same image restarted without its model files (:class:`ApiControl`),
   the pages at two moments, then the model files restored and ``/health`` required ``ok``
   on the same build.

A page that raised or showed an error was not judged, so it fails V1, V3 and V4. Seeds:
one ``numpy`` stream per purpose from ``dashboard.verify.seed`` (:data:`STREAMS`); a seeded
choice is one uniform draw per moment, mapped onto the options the page offers.

The result goes to ``<data root>/dashboard/verify_<UTC time>.json`` and is never
overwritten; ``gridcast report-m6`` renders every stored run.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import platform
import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import parse_qsl

import httpx
import numpy as np
import yaml
from pydantic import BaseModel, Field

from gridcast.api.verify import build_problems
from gridcast.config import PROJECT_ROOT, AppConfig, get_settings
from gridcast.dashboard import app, figures, settings, text
from gridcast.dashboard.asof import Grid, issue_time_at
from gridcast.dashboard.palette import for_mode
from gridcast.dashboard.snapshot import (
    SnapshotRecord,
    Window,
    check_file,
    download,
    windows_of,
)
from gridcast.dashboard.source import (
    ApiSource,
    Archive,
    CachingSource,
    NotInSnapshot,
    RecordingSource,
    Reply,
    Request,
    SnapshotSource,
    Source,
    SourceError,
    explain_request,
    meta_request,
)
from gridcast.dashboard.times import UTC, iso_utc
from gridcast.showcase import checks
from gridcast.showcase.tables import cells, first_difference

# The Makefile's IMAGE_FILES (a unit test ties them).
API_IMAGE_INPUTS = (
    "Dockerfile",
    ".dockerignore",
    "pyproject.toml",
    "uv.lock",
    "README.md",
    "configs",
    "src",
)
EXEMPT_DIRS = ("src/gridcast/dashboard/", "src/gridcast/showcase/")
EXEMPT_FILES = ("src/gridcast/cli.py",)
CONFIG_FILE = "configs/base.yaml"
CONFIG_SECTION = "dashboard"
DASHBOARD_CONTAINER = "gridcast-dashboard"
COMPOSE_UP = ("docker", "compose")
TIMEOUT_S = 120.0  # one AppTest run
CACHE_BYTES = 256 * 1024 * 1024
KEEP = 5  # problems kept per page run and criterion (every one is counted)
STREAMS = {"live_moments": 1, "s_leads": 2, "l_leads": 3, "l_targets": 4}
CRITERIA = ("V1", "V2", "V3", "V4", "V5")
UNJUDGED = ("exceptions", "errors", "setup")
LEAKS = ("Traceback", "Errno", 'File "', "Exception", "httpx", "JSONDecodeError", "ConnectError")
MODEL_FREE_VIEWS = (text.FORECAST, text.ANOMALIES, text.EVOLUTION)


class VerifySettings(BaseModel):
    """``dashboard.verify`` in ``configs/base.yaml``, fixed before the first run.

    It is parsed here, not by :class:`gridcast.config.AppConfig` (which ignores the section):
    the API imports ``gridcast.config``, so a new model there would change the API's code
    after the snapshot's export, which the no-change gate refuses."""

    seed: int  # L's moments; the seeded explanation leads (S, L); L's evolution targets
    live_moments: int = Field(gt=0)  # L
    max_examples: int = Field(gt=0)  # problems kept per criterion and judging set
    timeout_s: float = Field(gt=0)  # per API request
    restart_wait_s: float = Field(gt=0)  # V5: an API restart, until /health answers


def verify_settings(path: Path | None = None) -> VerifySettings:
    """The ``dashboard.verify`` section of the config file ``load_config`` reads."""
    cfg_path = path or get_settings().config
    if not cfg_path.is_absolute():
        cfg_path = PROJECT_ROOT / cfg_path
    with cfg_path.open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return VerifySettings.model_validate(raw["dashboard"]["verify"])


class VerifyRefused(Exception):
    """The verification may not start; nothing was run or saved."""


# --------------------------------------------------------------------------- the gate


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True
    ).stdout


@dataclass(frozen=True)
class GateResult:
    """The API image's inputs changed between the export's commit and HEAD, each with
    whether it is allowed and why."""

    export_commit: str
    head: str
    changed: list[dict[str, Any]]

    @property
    def passed(self) -> bool:
        return all(c["allowed"] for c in self.changed)

    @property
    def problems(self) -> list[str]:
        return [
            f"{c['path']} changed since the export's commit {self.export_commit[:12]} "
            f"({c['reason']}): re-export the snapshot"
            for c in self.changed
            if not c["allowed"]
        ]


def _config_outside_section(raw: str) -> Any:
    data = yaml.safe_load(raw) or {}
    data.pop(CONFIG_SECTION, None)
    return data


def gate(export_commit: str, head: str, git: Callable[..., str] = _git) -> GateResult:
    """The no-change gate (question round 2026-12-03)."""
    paths = git("diff", "--name-only", "--no-renames", export_commit, head, "--", *API_IMAGE_INPUTS)
    changed = []
    for path in [p for p in paths.splitlines() if p]:
        if path.startswith(EXEMPT_DIRS) or path in EXEMPT_FILES:
            allowed, reason = True, "dashboard code, which the API never imports"
        elif path == CONFIG_FILE:
            try:
                same = _config_outside_section(
                    git("show", f"{export_commit}:{path}")
                ) == _config_outside_section(git("show", f"{head}:{path}"))
            except subprocess.CalledProcessError:
                same = False
            allowed = same
            reason = (
                f"only its {CONFIG_SECTION!r} section changed"
                if same
                else f"changed outside its {CONFIG_SECTION!r} section"
            )
        else:
            allowed, reason = False, "an input of the API image"
        changed.append({"path": path, "allowed": allowed, "reason": reason})
    return GateResult(export_commit, head, changed)


# --------------------------------------------------------------------------- preflight


def _docker(*args: str) -> str:
    return subprocess.run(
        ["docker", *args], capture_output=True, text=True, check=True, timeout=60
    ).stdout


def dashboard_info(url: str, docker: Callable[..., str] = _docker) -> dict[str, Any]:
    """The dashboard container: Streamlit's health answer and its image's labels."""
    out: dict[str, Any] = {"url": url}
    try:
        r = httpx.get(f"{url.rstrip('/')}/_stcore/health", timeout=10)
        out["health"] = f"HTTP {r.status_code} {r.text.strip()[:40]}"
        out["healthy"] = r.status_code == 200 and r.text.strip() == "ok"
    except httpx.HTTPError as exc:
        out["health"] = f"no answer ({type(exc).__name__})"
        out["healthy"] = False
    try:
        labels = json.loads(docker("inspect", "-f", "{{json .Config.Labels}}", DASHBOARD_CONTAINER))
        out["revision"] = labels.get("org.opencontainers.image.revision")
        out["dirty"] = labels.get("org.gridcast.dirty")
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        out["revision"] = None
        out["dirty"] = None
        out["inspect_error"] = type(exc).__name__
    return out


def dashboard_problems(info: Mapping[str, Any], head: str) -> list[str]:
    problems = []
    if not info.get("healthy"):
        problems.append(f"the dashboard at {info.get('url')} is not healthy ({info.get('health')})")
    if info.get("revision") != head or info.get("dirty") != "false":
        problems.append(
            f"the dashboard image is at {str(info.get('revision'))[:12]} (dirty: "
            f"{info.get('dirty')}), not the clean image of {head[:12]}: run make dashboard-up"
        )
    return problems


def snapshot_problems(path: Path, record: SnapshotRecord) -> list[str]:
    if not path.is_file():
        return [f"the snapshot file {path} does not exist"]
    try:
        check_file(path, record)
    except SourceError as exc:
        return [str(exc)]
    snap = SnapshotSource(path)
    try:
        build = snap.info["api"]["build"]["git_sha"]
    finally:
        snap.close()
    if build != record.api_build:
        return [f"the snapshot was recorded from {build[:12]}, not {record.api_build[:12]}"]
    return []


def preflight(
    health: Any,
    checkout: str | None,
    record: SnapshotRecord,
    snapshot_path: Path,
    dashboard: Mapping[str, Any],
    git: Callable[..., str] = _git,
) -> tuple[list[str], GateResult | None]:
    """Why the verification may not start (empty: it may), and the gate's result."""
    problems = build_problems(health, checkout)
    result = None
    if checkout is not None:
        head = checkout.removesuffix("-dirty")
        try:
            result = gate(record.api_build, head, git)
        except subprocess.CalledProcessError as exc:
            problems.append(f"git could not compare {record.api_build[:12]} with HEAD ({exc})")
        else:
            problems.extend(result.problems)
        problems.extend(dashboard_problems(dashboard, head))
    problems.extend(snapshot_problems(snapshot_path, record))
    return problems, result


# --------------------------------------------------------------------------- page runs


class Probe:
    """Under the cache: times each request that reaches the source, by the view asking,
    and notes every request a snapshot does not hold."""

    def __init__(self, inner: Source) -> None:
        self.inner = inner
        self.view = ""
        self.timings: list[dict[str, Any]] = []
        self.missing: list[str] = []

    @property
    def name(self) -> str:
        return self.inner.name

    def fetch(self, request: Request) -> Reply:
        start = time.perf_counter()
        try:
            reply = self.inner.fetch(request)
        except NotInSnapshot:
            self.missing.append(request.key)
            raise
        path = request.path
        if path.startswith("/v1/anomalies/"):
            path = "/v1/anomalies/{id}"
        self.timings.append(
            {
                "view": self.view,
                "path": path,
                "seconds": time.perf_counter() - start,
                "status": reply.status,
            }
        )
        return reply


@dataclass
class PageResult:
    set: str  # S, L or V5
    view: str
    t: str
    state: str  # default, lead=<n>, target=<UTC>
    window: int | None
    seconds: float
    charts: int = 0
    points: int = 0
    tables: int = 0
    cells: int = 0
    counts: dict[str, int] = field(default_factory=dict)
    problems: dict[str, list[str]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)

    def failed(self, criterion: str) -> bool:
        """Whether this run fails V1, V3 or V4: a problem of that criterion, or the page was
        not judged (it raised, showed an error, or opened another moment)."""
        return self.counts.get(criterion, 0) > 0 or any(self.counts.get(k, 0) for k in UNJUDGED)


def _script(view: str) -> None:
    from gridcast.dashboard import app

    app.run_page(view)


def _points(run: checks.PageRun) -> int:
    return sum(len(tr.get("x") or []) for spec in run.charts for tr in spec.get("data", []))


def page_texts(at: Any) -> list[str]:
    out: list[str] = []
    for block in (at.main, at.sidebar):
        for kind in ("markdown", "caption", "info", "warning", "error", "title", "subheader"):
            out.extend(str(e.value) for e in getattr(block, kind))
    out.extend(str(e.value) for e in at.exception)
    return out


class PageRunner:
    """Runs pages under ``AppTest`` against one source (behind a shared cache) and judges
    each state with V1, V3 and V4."""

    def __init__(
        self,
        source: Source,
        set_name: str,
        grid: Grid,
        merge_gap: dt.timedelta,
        snapshot: Mapping[str, Any] | None = None,
        cache_bytes: int = CACHE_BYTES,
    ) -> None:
        self.probe = Probe(source)
        self.cache = CachingSource(self.probe, cache_bytes)
        self.set_name = set_name
        self.grid = grid
        self.merge_gap = merge_gap
        self.snapshot = snapshot
        self.rec = RecordingSource(self.cache)

    def _arm(self, view: str) -> None:
        self.rec = RecordingSource(self.cache)
        app.use_archive(Archive(self.rec))
        self.probe.view = view
        self.probe.missing = []

    def open(self, view: str, t: dt.datetime) -> tuple[Any, float]:
        from streamlit.testing.v1 import AppTest

        self._arm(view)
        at = AppTest.from_function(_script, args=(view,), default_timeout=TIMEOUT_S)
        at.query_params["t"] = iso_utc(t)
        start = time.perf_counter()
        at.run()
        return at, time.perf_counter() - start

    def choose(self, at: Any, view: str, key: str, index: int) -> float:
        """Pick option ``index`` of the selectbox ``key`` and run the page again."""
        at.selectbox(key=key).select_index(index)
        self._arm(view)
        start = time.perf_counter()
        at.run()
        return time.perf_counter() - start

    def judge(
        self, at: Any, view: str, t: dt.datetime, state: str, window: int | None, seconds: float
    ) -> PageResult:
        res = PageResult(self.set_name, view, iso_utc(t), state, window, seconds)
        res.warnings = [str(w.value) for w in at.warning][:KEEP]
        res.missing = list(self.probe.missing)
        problems: dict[str, list[str]] = {}
        shown = _state(at, "t")
        if shown != t:
            problems["setup"] = [f"the page opened t={shown}, not {iso_utc(t)}"]
        hindsight = bool(_state(at, "hindsight", True))
        try:
            run = checks.collect(at, view, t, hindsight, self.rec.replies, snapshot=self.snapshot)
        except (ValueError, KeyError) as exc:
            problems.setdefault("setup", []).append(f"the page could not be collected ({exc})")
        else:
            problems.update(checks.judge(run, self.grid, self.merge_gap))
            res.charts = len(run.charts)
            res.points = _points(run)
            res.tables = len(run.tables)
            res.cells = cells(run)
        res.counts = {k: len(v) for k, v in problems.items() if v}
        res.problems = {k: v[:KEEP] for k, v in problems.items() if v}
        return res

    def page(self, view: str, t: dt.datetime, window: int | None = None) -> tuple[Any, PageResult]:
        at, seconds = self.open(view, t)
        return at, self.judge(at, view, t, "default", window, seconds)


def _state(at: Any, key: str, default: Any = None) -> Any:
    """A session-state value of an ``AppTest`` (it has no ``get``)."""
    try:
        return at.session_state[key]
    except KeyError:
        return default


def _pick(u: float, n: int) -> int:
    return min(int(u * n), n - 1)


def _rng(seed: int, stream: str) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([seed, STREAMS[stream]]))


def _quiet_streamlit() -> None:
    # AppTest warns "missing ScriptRunContext" on every run, outside a browser session.
    import logging

    logging.getLogger("streamlit.runtime.scriptrunner_utils.script_run_context").disabled = True


# --------------------------------------------------------------------------- V2: parity


def request_of(key: str) -> Request:
    """The request whose key is ``key`` (the key must come back the same)."""
    path, _, query = key.partition("?")
    r = Request(path, tuple(parse_qsl(query, keep_blank_values=True)))
    if r.key != key:
        raise ValueError(f"the request key {key!r} does not round-trip ({r.key!r})")
    return r


def parity(
    snapshot: SnapshotSource,
    live: Source,
    keep: int,
    progress: Callable[[str], None] = lambda _: None,
) -> dict[str, Any]:
    """Every recorded response against the live API's answer to the same request."""
    start = time.perf_counter()
    keys = snapshot.keys()
    equal = raw_identical = 0
    examples: list[dict[str, str]] = []
    mismatches = 0
    statuses: dict[str, int] = {}
    for i, key in enumerate(keys, 1):
        request = request_of(key)
        recorded = snapshot.fetch(request)
        try:
            got = live.fetch(request)
        except SourceError as exc:
            mismatches += 1
            if len(examples) < keep:
                examples.append({"key": key, "difference": f"no live answer: {exc}"})
            continue
        statuses[str(got.status)] = statuses.get(str(got.status), 0) + 1
        diff = (
            f"HTTP {recorded.status} recorded, {got.status} live"
            if recorded.status != got.status
            else first_difference(recorded.body, got.body)
        )
        if diff is None:
            equal += 1
            raw_identical += recorded.raw == got.raw
        else:
            mismatches += 1
            if len(examples) < keep:
                examples.append({"key": key, "difference": diff[:300]})
        if i % 500 == 0:
            progress(f"  V2 parity: {i:,}/{len(keys):,} compared, {mismatches} differ")
    return {
        "requests": len(keys),
        "equal": equal,
        "mismatches": mismatches,
        "raw_identical": raw_identical,
        "live_statuses": dict(sorted(statuses.items())),
        "examples": examples,
        "seconds": time.perf_counter() - start,
    }


# --------------------------------------------------------------------------- S and L


def _selectbox(at: Any, key: str) -> Any | None:
    """The page's selectbox ``key``, or ``None`` when the page offers none (it stopped early;
    its default state is judged for that)."""
    found = [w for w in at.selectbox if w.key == key]
    return found[0] if found else None


def _explain_key(issue: dt.datetime) -> str:
    return f"explain_lead-{iso_utc(issue)}"


def _target_key(issue: dt.datetime) -> str:
    return f"evolution_target-{iso_utc(issue)}"


@dataclass
class Builds:
    """Every lead's explanation figure at the S moments, judged without a page run."""

    builds: int = 0
    traces: int = 0
    points: int = 0
    problems: int = 0
    examples: list[str] = field(default_factory=list)
    seconds: float = 0.0


def build_explanations(
    body: Mapping[str, Any],
    key: str,
    meta: Mapping[str, Any],
    t: dt.datetime,
    grid: Grid,
    merge_gap: dt.timedelta,
    out: Builds,
    keep: int,
) -> None:
    """Build every lead's figure as the page would, serialise it as Streamlit does
    (``plotly.io.to_json``), and judge its traces (V1 and V3's trace rules)."""
    import plotly.io

    start = time.perf_counter()
    palette = for_mode(None)  # what the page uses under AppTest
    bodies = {key: body, meta_request().key: meta}
    for item in body["leads"]:
        lead = int(item["lead"])
        fig = figures.explanation_figure(body, key, lead, palette)
        spec = json.loads(plotly.io.to_json(fig, validate=False))
        run = checks.PageRun(view=text.EXPLAIN, t=t, hindsight=True, charts=[spec], bodies=bodies)
        problems = checks.chart_fidelity(run) + checks.no_hindsight(run, grid, merge_gap)
        out.builds += 1
        out.traces += len(spec.get("data", []))
        out.points += _points(run)
        out.problems += len(problems)
        for p in problems[: max(0, keep - len(out.examples))]:
            out.examples.append(f"{iso_utc(t)} lead {lead}: {p}")
    out.seconds += time.perf_counter() - start


def set_s(
    snapshot: SnapshotSource,
    seed: int,
    keep: int,
    merge_gap: dt.timedelta = settings.MERGE_GAP,
    progress: Callable[[str], None] = lambda _: None,
    windows: Sequence[Window] | None = None,
    stride: int = 1,
) -> tuple[list[PageResult], Builds, list[str]]:
    """S: every window's moments from the snapshot, as the public app reads it. Returns the
    judged states, the figure builds and every request the snapshot lacked. ``stride`` > 1
    (tests only) takes every ``stride``-th moment and the last."""
    meta = snapshot.fetch(meta_request()).body
    grid = Grid.from_meta(meta)
    runner = PageRunner(snapshot, "S", grid, merge_gap, snapshot=snapshot.info)
    leads = _rng(seed, "s_leads")
    results: list[PageResult] = []
    builds = Builds()
    missing: list[str] = []
    for w in windows if windows is not None else windows_of(snapshot.info):
        start = time.perf_counter()
        moments = w.issue_times(grid.issue_every)
        if stride > 1:
            moments = moments[::stride] + ([moments[-1]] if (len(moments) - 1) % stride else [])
        for t in moments:
            u = float(leads.random())
            for view in app.PAGES:
                at, res = runner.page(view, t, w.rule)
                results.append(res)
                missing.extend(res.missing)
                if view == text.EXPLAIN:
                    key = explain_request(t).key
                    try:
                        body = Archive(runner.cache).get(explain_request(t))
                    except SourceError as exc:  # the page's default state failed on it too
                        builds.problems += 1
                        builds.examples.append(f"{iso_utc(t)}: no explanation ({exc})"[:300])
                    else:
                        build_explanations(body, key, meta, t, grid, merge_gap, builds, keep)
                    box = _selectbox(at, _explain_key(t))
                    if box is not None:
                        i = _pick(u, len(box.options))
                        seconds = runner.choose(at, view, _explain_key(t), i)
                        lead = at.selectbox(key=_explain_key(t)).value
                        results.append(runner.judge(at, view, t, f"lead={lead}", w.rule, seconds))
                        missing.extend(results[-1].missing)
                box = _selectbox(at, _target_key(t))
                if view == text.EVOLUTION and t == moments[-1] and box is not None:
                    for i in range(1, len(box.options)):
                        seconds = runner.choose(at, view, _target_key(t), i)
                        target = at.selectbox(key=_target_key(t)).value
                        state = f"target={iso_utc(target)}"
                        results.append(runner.judge(at, view, t, state, w.rule, seconds))
                        missing.extend(results[-1].missing)
        failed = sum(any(r.failed(c) for c in ("V1", "V3", "V4")) for r in results)
        progress(
            f"  S window {w.rule} ({w.title}): {len(moments)} moments, "
            f"{time.perf_counter() - start:.0f} s; {len(results):,} states so far, "
            f"{failed} failing; {builds.builds:,} figure builds, {builds.problems} problems"
        )
    app.use_archive(None)
    return results, builds, sorted(set(missing))


def live_moments(grid: Grid, n: int, seed: int) -> list[dt.datetime]:
    """``n`` distinct moments drawn uniformly at minute resolution over the replay, sorted."""
    minute = dt.timedelta(minutes=1)
    count = (grid.last_moment - grid.first_moment) // minute + 1
    picks = _rng(seed, "live_moments").choice(count, size=n, replace=False)
    return sorted(grid.first_moment + int(k) * minute for k in picks)


def set_l(
    api: Source,
    seed: int,
    n: int,
    merge_gap: dt.timedelta = settings.MERGE_GAP,
    progress: Callable[[str], None] = lambda _: None,
) -> tuple[list[PageResult], list[dict[str, Any]], list[dt.datetime]]:
    """L: seeded live moments against the API. Returns the judged states, the API request
    times (cache misses, by view) and the moments."""
    meta = api.fetch(meta_request()).body
    grid = Grid.from_meta(meta)
    runner = PageRunner(api, "L", grid, merge_gap)
    moments = live_moments(grid, n, seed)
    leads, targets = _rng(seed, "l_leads"), _rng(seed, "l_targets")
    results: list[PageResult] = []
    start = time.perf_counter()
    for k, t in enumerate(moments, 1):
        u_lead, u_target = float(leads.random()), float(targets.random())
        issue = issue_time_at(t, grid)
        for view in app.PAGES:
            at, res = runner.page(view, t)
            results.append(res)
            for u, key, name in (
                (u_lead, _explain_key(issue), "lead") if view == text.EXPLAIN else (0, "", ""),
                (u_target, _target_key(issue), "target") if view == text.EVOLUTION else (0, "", ""),
            ):
                if not key:
                    continue
                box = _selectbox(at, key)
                if box is None:  # the page offered no choice (e.g. nothing to explain)
                    continue
                i = _pick(u, len(box.options))
                seconds = runner.choose(at, view, key, i)
                value = at.selectbox(key=key).value
                shown = iso_utc(value) if isinstance(value, dt.datetime) else value
                results.append(runner.judge(at, view, t, f"{name}={shown}", None, seconds))
        if k % 25 == 0:
            failed = sum(any(r.failed(c) for c in ("V1", "V3", "V4")) for r in results)
            progress(
                f"  L: {k}/{len(moments)} moments, {time.perf_counter() - start:.0f} s, "
                f"{failed} failing states"
            )
    app.use_archive(None)
    return results, runner.probe.timings, moments


# --------------------------------------------------------------------------- V5


class ApiControl(Protocol):
    def restart(self, with_models: bool) -> str:
        """Restart the API container from its current image, with or without the model
        files; returns what the command printed. Raises on failure."""
        ...


class ComposeApi:
    """The API container through Docker Compose: the same image (``--no-build``),
    recreated with or without ``docker-compose.models.yml``."""

    def __init__(self, head: str, models_dir: Path, wait_s: float) -> None:
        self.head = head
        self.models_dir = models_dir
        self.wait_s = wait_s

    def restart(self, with_models: bool) -> str:
        files = ["-f", "docker-compose.yml"]
        if with_models:
            files += ["-f", "docker-compose.models.yml"]
        env = dict(os.environ)
        env.update(
            GRIDCAST_BUILD_GIT_SHA=self.head,
            GRIDCAST_BUILD_DIRTY="false",
            GRIDCAST_MODELS_DIR=str(self.models_dir.resolve()),
        )
        wait = str(int(self.wait_s))
        done = subprocess.run(
            [
                *COMPOSE_UP,
                *files,
                "up",
                "-d",
                "--no-build",
                "--wait",
                "--wait-timeout",
                wait,
                "api",
            ],
            cwd=PROJECT_ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=True,
            timeout=self.wait_s + 120,
        )
        return (done.stdout + done.stderr).strip()[-500:]


def get_health(url: str, transport: httpx.BaseTransport | None = None) -> dict[str, Any]:
    """``/health``'s body (any status), or ``{"status": "no answer (…)"}``."""
    try:
        with httpx.Client(base_url=url, timeout=10, transport=transport) as client:
            body = client.get("/health").json()
    except (httpx.HTTPError, ValueError) as exc:
        return {"status": f"no answer ({type(exc).__name__})"}
    return body if isinstance(body, dict) else {"status": "not a JSON object"}


def wait_health(
    url: str,
    status: str,
    build: str,
    wait_s: float,
    transport: httpx.BaseTransport | None = None,
    every_s: float = 2.0,
) -> dict[str, Any]:
    """Poll ``/health`` until it is ``status`` on ``build``; the last body seen otherwise."""
    deadline = time.monotonic() + wait_s
    while True:
        last = get_health(url, transport)
        if last.get("status") == status and (last.get("build") or {}).get("git_sha") == build:
            return last
        if time.monotonic() >= deadline:
            return last
        time.sleep(every_s)


def health_summary(body: Mapping[str, Any]) -> dict[str, Any]:
    build = body.get("build") or {}
    failing = [k for k, c in (body.get("checks") or {}).items() if not c.get("ok")]
    return {
        "status": body.get("status"),
        "git_sha": build.get("git_sha"),
        "dirty": build.get("dirty"),
        "failing": failing,
    }


def _case(group: str, name: str, ok: bool, details: Sequence[str], **extra: Any) -> dict[str, Any]:
    return {"group": group, "case": name, "passed": ok, "details": list(details), **extra}


def _leaks(at: Any) -> list[str]:
    return [f"shows {m!r}" for m in LEAKS if any(m in x for x in page_texts(at))]


class Answering:
    """An :class:`ApiSource` whose HTTP layer answers one path itself: with the live API's
    answer to another request (one the API refuses: ``instead``), or with a stub reply
    (``status`` and ``content``). Every other request goes to the live API. The page's
    request then goes through the source's own parsing, as a real answer would."""

    def __init__(
        self,
        url: str,
        path: str,
        instead: Request | None = None,
        status: int = 500,
        content: bytes = b"",
        content_type: str = "application/json",
        timeout_s: float = 120.0,
        upstream: httpx.BaseTransport | None = None,
    ) -> None:
        self.path = path
        self.answered: tuple[str, int, bytes] | None = None  # (asked path, status, bytes)
        self._real = httpx.Client(base_url=url, timeout=timeout_s, transport=upstream)

        def handle(request: httpx.Request) -> httpx.Response:
            asked = request.url.path
            if asked == path or (path.endswith("/") and asked.startswith(path)):
                if instead is not None:
                    r = self._real.get(instead.path, params=list(instead.params))
                    out = (r.status_code, r.content, r.headers.get("content-type", ""))
                else:
                    out = (status, content, content_type)
                self.answered = (asked, out[0], out[1])
                return httpx.Response(out[0], content=out[1], headers={"content-type": out[2]})
            r = self._real.get(asked, params=list(request.url.params.multi_items()))
            ctype = r.headers.get("content-type", "")
            return httpx.Response(r.status_code, content=r.content, headers={"content-type": ctype})

        self.source = ApiSource(url, timeout_s, transport=httpx.MockTransport(handle))

    def close(self) -> None:
        self.source.close()
        self._real.close()


# Per view: the main request's path, the 404 and 422 requests put in its place, the page's
# words before the API's detail, and what must still be drawn after it.
MAIN_REQUESTS: dict[str, tuple[str, Request, Request, str]] = {
    text.FORECAST: (
        "/v1/forecasts/demand",
        Request.of("/v1/forecasts/demand", issue_time="2000-01-01T00:00:00Z"),
        Request.of("/v1/forecasts/demand", issue_time="not-a-time"),
        "Demand forecast: ",
    ),
    text.ANOMALIES: (
        "/v1/anomalies/",
        Request.of("/v1/anomalies/999999999"),
        Request.of("/v1/anomalies/not-an-id"),
        "Event detail: ",
    ),
    text.EXPLAIN: (
        "/v1/forecasts/demand/explain",
        Request.of("/v1/forecasts/demand/explain", issue_time="2000-01-01T00:00:00Z"),
        Request.of("/v1/forecasts/demand/explain", issue_time="not-a-time"),
        "Explanation: ",
    ),
    text.EVOLUTION: (
        "/v1/forecasts/demand/evolution",
        Request.of("/v1/forecasts/demand/evolution", target_end="2000-01-01T00:00:00Z"),
        Request.of("/v1/forecasts/demand/evolution", target_end="not-a-time"),
        "Evolution: ",
    ),
}
STUB_DETAIL = "explanation failed: a model fault (the verifier's stub)"


def _run_view(source: Source, view: str, t: dt.datetime) -> Any:
    from streamlit.testing.v1 import AppTest

    app.use_archive(Archive(source))
    at = AppTest.from_function(_script, args=(view,), default_timeout=TIMEOUT_S)
    at.query_params["t"] = iso_utc(t)
    at.run()
    return at


def v5_unreachable(t: dt.datetime, closed_url: str) -> list[dict[str, Any]]:
    cases = []
    want = f"The API at {closed_url} did not answer (could not connect)."
    for view in app.PAGES:
        at = _run_view(ApiSource(closed_url, timeout_s=5), view, t)
        errors = [str(e.value) for e in at.error]
        details = [f"raised: {e.value}" for e in at.exception] + _leaks(at)
        if errors != [want]:
            details.append(f"errors {errors}, not [{want!r}]")
        cases.append(_case("unreachable", f"{view}: a closed port", not details, details))
    return cases


def v5_answers(
    url: str, t: dt.datetime, timeout_s: float, transport: httpx.BaseTransport | None = None
) -> list[dict[str, Any]]:
    """Each view's main request answered 404 and 422 by the API (a request it refuses in
    its place) and 500 by a stub: the API's error body, and a body that is not JSON."""
    cases = []
    stub = json.dumps({"detail": STUB_DETAIL}).encode()
    for view, (path, r404, r422, words) in MAIN_REQUESTS.items():
        variants: list[tuple[str, dict[str, Any], int]] = [
            ("404 from the API", {"instead": r404}, 404),
            ("422 from the API", {"instead": r422}, 422),
            ("500 from a stub (the API's error body)", {"content": stub}, 500),
            (
                "500 from a stub (not JSON)",
                {"content": b"Internal Server Error", "content_type": "text/plain"},
                500,
            ),
        ]
        for name, how, status in variants:
            api = Answering(url, path, timeout_s=timeout_s, upstream=transport, **how)
            try:
                at = _run_view(api.source, view, t)
            finally:
                api.close()
            details = [f"raised: {e.value}" for e in at.exception] + _leaks(at)
            errors = [str(e.value) for e in at.error]
            if api.answered is None:
                details.append(f"the page never asked for {path}")
            else:
                asked, got, raw = api.answered
                try:
                    detail = json.loads(raw).get("detail")
                except (ValueError, AttributeError):
                    detail = None
                if got != status:
                    details.append(f"{path} was answered {got}, not {status}")
                elif isinstance(detail, str):
                    want = words + detail
                    if want not in [str(w.value) for w in at.warning]:
                        details.append(f"no warning {want!r}")
                    if errors:
                        details.append(f"errors {errors}")
                    if text.NOTES[view][0] not in [checks.unescape(x) for x in page_texts(at)]:
                        details.append("the page stopped before its notes (it did not go on)")
                else:
                    want = f"{asked} answered HTTP {status} without a JSON body."
                    if errors != [want]:
                        details.append(f"errors {errors}, not [{want!r}]")
            cases.append(_case("answers", f"{view}: {name}", not details, details, status=status))
    return cases


@contextmanager
def _env(values: Mapping[str, str]) -> Iterator[None]:
    old = {k: os.environ.get(k) for k in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def v5_tampered(
    snapshot_path: Path, record_path: Path, record: SnapshotRecord
) -> list[dict[str, Any]]:
    """A copy of the snapshot with one byte changed: refused by the configured app (a local
    file) and by the download (served by a mock transport: the release is not published)."""
    from streamlit.testing.v1 import AppTest

    cases = []
    with tempfile.TemporaryDirectory(prefix="gridcast-v5-") as d:
        bad = Path(d) / snapshot_path.name
        shutil.copyfile(snapshot_path, bad)
        size = bad.stat().st_size
        with bad.open("r+b") as f:
            f.seek(size // 2)
            byte = f.read(1)
            f.seek(size // 2)
            f.write(bytes([byte[0] ^ 0xFF]))
        app.use_archive(None)
        app._configured_archive.clear()
        env = {
            "GRIDCAST_DASHBOARD_SOURCE": "snapshot",
            "GRIDCAST_DASHBOARD_SNAPSHOT_RECORD": str(record_path),
            "GRIDCAST_DASHBOARD_SNAPSHOT": str(bad),
            "GRIDCAST_DASHBOARD_SNAPSHOT_CACHE": str(Path(d) / "cache"),
        }
        try:
            with _env(env):
                at = AppTest.from_function(
                    _script, args=(text.FORECAST,), default_timeout=TIMEOUT_S
                )
                at.run()
        finally:
            app._configured_archive.clear()
        errors = [str(e.value) for e in at.error]
        details = [f"raised: {e.value}" for e in at.exception] + _leaks(at)
        if len(errors) != 1 or "is not the recorded public snapshot" not in errors[0]:
            details.append(f"errors {errors}: no refusal")
        cases.append(
            _case("snapshot", "a tampered local file, through the app", not details, details)
        )

        data = bad.read_bytes()
        transport = httpx.MockTransport(lambda _: httpx.Response(200, content=data))
        cache = Path(d) / "download"
        details = []
        try:
            download(record, cache, transport=transport)
            details.append("the tampered download was accepted")
        except SourceError as exc:
            if "is not the recorded one" not in str(exc):
                details.append(f"refused with {exc}")
        kept = sorted(p.name for p in cache.glob("*")) if cache.exists() else []
        if kept:
            details.append(f"files kept after the refusal: {kept}")
        cases.append(_case("snapshot", "a tampered download", not details, details))
    return cases


def v5_degraded(
    url: str,
    control: ApiControl,
    build: str,
    moments: Sequence[dt.datetime],
    wait_s: float,
    merge_gap: dt.timedelta = settings.MERGE_GAP,
    transport: httpx.BaseTransport | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The API restarted without its model files, the pages, then restored. Returns the
    cases and what happened to the API (``restored`` is whether it is ``ok`` again)."""
    cases: list[dict[str, Any]] = []
    record: dict[str, Any] = {"build": build}
    try:
        record["down"] = control.restart(with_models=False)
        body = wait_health(url, "degraded", build, wait_s, transport)
        record["degraded_health"] = health_summary(body)
        if body.get("status") != "degraded":
            cases.append(
                _case(
                    "degraded",
                    "restart without model files",
                    False,
                    [f"/health is {body.get('status')!r}, not 'degraded'"],
                )
            )
        else:
            api = ApiSource(url, timeout_s=wait_s, transport=transport)
            meta = api.fetch(meta_request()).body
            grid = Grid.from_meta(meta)
            for t in moments:
                issue = issue_time_at(t, grid)
                reason = api.fetch(explain_request(issue))
                for view in app.PAGES:
                    rec = RecordingSource(api)
                    at = _run_view(rec, view, t)
                    details = [f"raised: {e.value}" for e in at.exception] + _leaks(at)
                    if view == text.EXPLAIN:
                        want = f"Explanation: {(reason.body or {}).get('detail')}"
                        if reason.status != 503:
                            details.append(f"explain answered {reason.status}, not 503")
                        if [str(w.value) for w in at.warning] != [want]:
                            details.append(
                                f"warnings {[str(w.value) for w in at.warning]}, not [{want!r}]"
                            )
                    else:
                        run = checks.collect(at, view, t, True, rec.replies)
                        if not run.charts:
                            details.append("drew no chart")
                        details += checks.failures(checks.judge(run, grid, merge_gap))
                    cases.append(
                        _case("degraded", f"{view} at {iso_utc(t)}", not details, details[:KEEP])
                    )
            api.close()
    except (subprocess.SubprocessError, OSError, SourceError) as exc:
        cases.append(
            _case(
                "degraded",
                "restart without model files",
                False,
                [f"{type(exc).__name__}: {exc}"[:300]],
            )
        )
    finally:
        try:
            record["up"] = control.restart(with_models=True)
            body = wait_health(url, "ok", build, wait_s, transport)
        except (subprocess.SubprocessError, OSError) as exc:
            body = {"status": f"restart failed ({type(exc).__name__})"}
        record["restored_health"] = health_summary(body)
        record["restored"] = (
            body.get("status") == "ok"
            and (body.get("build") or {}).get("git_sha") == build
            and (body.get("build") or {}).get("dirty") is False
        )
        cases.append(
            _case(
                "degraded",
                "the model files restored: /health ok on the same build",
                record["restored"],
                []
                if record["restored"]
                else [f"/health after the restore: {health_summary(body)}"],
            )
        )
    return cases, record


# --------------------------------------------------------------------------- the run


@dataclass
class VerifyResult:
    started_at: str
    url: str
    checkout: str
    build: dict[str, Any]
    record: dict[str, Any]
    snapshot_path: str
    gate: dict[str, Any]
    dashboard: dict[str, Any]
    environment: dict[str, Any]
    settings: dict[str, Any]
    parity: dict[str, Any] = field(default_factory=dict)
    pages: list[PageResult] = field(default_factory=list)
    builds: Builds = field(default_factory=Builds)
    missing: list[str] = field(default_factory=list)
    request_times: list[dict[str, Any]] = field(default_factory=list)
    live_moments: list[str] = field(default_factory=list)
    v5: list[dict[str, Any]] = field(default_factory=list)
    api_restarts: dict[str, Any] = field(default_factory=dict)
    health_after: dict[str, Any] = field(default_factory=dict)
    phase_seconds: dict[str, float] = field(default_factory=dict)
    finished_at: str = ""

    def failing(self, criterion: str, set_name: str | None = None) -> int:
        return sum(r.failed(criterion) for r in self.pages if set_name is None or r.set == set_name)

    def verdicts(self) -> dict[str, bool]:
        judged = ("V1", "V3", "V4")
        out = {c: self.failing(c) == 0 for c in judged}
        out["V1"] = out["V1"] and self.builds.problems == 0 and self.builds.builds > 0
        out["V3"] = out["V3"] and self.builds.problems == 0
        out["V2"] = (
            bool(self.gate.get("passed"))
            and self.parity.get("requests", 0) == self.record.get("requests")
            and self.parity.get("mismatches", 1) == 0
            and not self.missing
        )
        out["V5"] = bool(self.v5) and all(c["passed"] for c in self.v5)
        return {c: out[c] for c in CRITERIA}

    @property
    def passed(self) -> bool:
        return all(self.verdicts().values()) and self.build_unchanged

    @property
    def build_unchanged(self) -> bool:
        after = self.health_after
        return after.get("status") == "ok" and after.get("git_sha") == self.build.get("git_sha")

    def as_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["verdicts"] = self.verdicts()
        out["passed"] = self.passed
        out["build_unchanged"] = self.build_unchanged
        return out


def _now() -> str:
    return dt.datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def environment() -> dict[str, Any]:
    import plotly
    import streamlit

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "streamlit": streamlit.__version__,
        "plotly": plotly.__version__,
        "httpx": httpx.__version__,
    }


def run_verify(
    url: str,
    cfg: AppConfig,
    checkout: str,
    health: Mapping[str, Any],
    record: SnapshotRecord,
    record_path: Path,
    snapshot_path: Path,
    gate_result: GateResult,
    dashboard: Mapping[str, Any],
    control: ApiControl,
    closed_url: str,
    vc: VerifySettings,
    progress: Callable[[str], None] = lambda _: None,
    transport: httpx.BaseTransport | None = None,
    stride: int = 1,
) -> VerifyResult:
    """V1–V5 in the order of the module docstring (the caller ran :func:`preflight`)."""
    _quiet_streamlit()
    build = dict(health["build"])
    result = VerifyResult(
        started_at=_now(),
        url=url,
        checkout=checkout,
        build=build,
        record=record.as_json(),
        snapshot_path=str(snapshot_path),
        gate={**asdict(gate_result), "passed": gate_result.passed},
        dashboard=dict(dashboard),
        environment=environment(),
        settings=vc.model_dump(),
    )
    clock = time.perf_counter()

    def phase(name: str) -> None:
        nonlocal clock
        now = time.perf_counter()
        result.phase_seconds[name] = now - clock
        clock = now
        progress(f"{name}: {result.phase_seconds[name] / 60:.1f} min")

    api = ApiSource(url, vc.timeout_s, transport=transport)
    snapshot = SnapshotSource(snapshot_path)
    try:
        progress(f"V2 parity: {len(snapshot):,} recorded responses against {url}")
        result.parity = parity(snapshot, api, vc.max_examples, progress)
        phase("V2 parity")

        progress("S: every window's moments from the snapshot")
        result.pages, result.builds, result.missing = set_s(
            snapshot, vc.seed, vc.max_examples, progress=progress, stride=stride
        )
        phase("S")

        progress(f"L: {vc.live_moments} seeded moments against {url}")
        pages, result.request_times, moments = set_l(
            api, vc.seed, vc.live_moments, progress=progress
        )
        result.pages.extend(pages)
        result.live_moments = [iso_utc(t) for t in moments]
        phase("L")

        windows = {w.rule: w for w in windows_of(snapshot.info)}
        meta = api.fetch(meta_request()).body
        grid = Grid.from_meta(meta)
        v5_moments = [windows[r].last_issue(grid.issue_every) for r in (5, 6) if r in windows]
        if not v5_moments:
            v5_moments = [grid.last_issue]
        progress("V5: unreachable, answers 404/422/500, a tampered snapshot")
        result.v5 = v5_unreachable(v5_moments[0], closed_url)
        result.v5 += v5_answers(url, v5_moments[0], vc.timeout_s, transport)
        result.v5 += v5_tampered(snapshot_path, record_path, record)
        progress("V5: the API restarted without its model files, then restored")
        cases, result.api_restarts = v5_degraded(
            url,
            control,
            str(build["git_sha"]),
            v5_moments,
            vc.restart_wait_s,
            transport=transport,
        )
        result.v5 += cases
        phase("V5")
    finally:
        app.use_archive(None)
        snapshot.close()
        api.close()
        result.health_after = health_summary(get_health(url, transport))
        result.finished_at = _now()
    return result


def save(result: VerifyResult, cfg: AppConfig) -> Path:
    """``<data root>/dashboard/verify_<UTC time>.json``; refuses to overwrite a stored run."""
    stamp = result.started_at.replace("-", "").replace(":", "").replace("T", "_").rstrip("Z")
    path = cfg.data_path(cfg.dashboard.snapshot.output_dir) / f"verify_{stamp}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as fh:
        json.dump(result.as_dict(), fh, indent=1, default=str)
        fh.write("\n")
    return path


def render(result: VerifyResult) -> str:
    """A terminal summary (the report is ``gridcast report-m6``)."""
    v = result.verdicts()
    lines = [
        f"dashboard-verify {result.url} at {result.started_at} (image "
        f"{str(result.build.get('git_sha'))[:12]}): " + ("PASS" if result.passed else "FAIL"),
        "  "
        + ", ".join(f"{k} {'pass' if ok else 'FAIL'}" for k, ok in v.items())
        + ("" if result.build_unchanged else "; the API is not ok on the same build after the run"),
        f"  V2: {result.parity.get('equal', 0):,}/{result.parity.get('requests', 0):,} equal, "
        f"{result.parity.get('raw_identical', 0):,} byte-identical; {len(result.missing)} "
        "requests missing from the snapshot in S",
    ]
    for s in ("S", "L"):
        runs = [r for r in result.pages if r.set == s]
        lines.append(
            f"  {s}: {len(runs):,} page states; failing V1 {result.failing('V1', s)}, "
            f"V3 {result.failing('V3', s)}, V4 {result.failing('V4', s)}; "
            f"{sum(r.points for r in runs):,} chart points, {sum(r.cells for r in runs):,} cells"
        )
    b = result.builds
    lines.append(f"  explanation figures: {b.builds:,} builds, {b.problems} problems")
    failed = [c for c in result.v5 if not c["passed"]]
    lines.append(f"  V5: {len(result.v5) - len(failed)}/{len(result.v5)} cases pass")
    for c in failed:
        lines.append(f"    FAIL {c['group']}: {c['case']}: {'; '.join(c['details'])[:300]}")
    for s in ("S", "L"):
        for r in [
            r for r in result.pages if r.set == s and any(r.failed(c) for c in ("V1", "V3", "V4"))
        ][:5]:
            lines.append(f"    {s} {r.view} {r.t} {r.state}: {r.problems}")
    if not result.api_restarts.get("restored", True):
        lines.append("  THE API WAS NOT RESTORED WITH ITS MODEL FILES: run make api-up")
    return "\n".join(lines)
