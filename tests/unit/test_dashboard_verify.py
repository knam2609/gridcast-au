"""``gridcast dashboard-verify`` and ``gridcast report-m6`` (m6_plan.md §3; step 5) on
synthetic inputs: the synthetic API served over HTTP (an ``httpx.MockTransport``), a
windowed snapshot exported from it, and a fake API restart.

* The no-change gate, the API's import closure (it never imports what the gate exempts),
  the Makefile's image inputs, and every refusal of the preflight.
* V2's parity (and controls: a changed value, a typed difference), S and L on synthetic
  data (no problem found; a request the snapshot lacks is caught), the table oracle's cell
  rules, and every V5 phase (with controls: a failed restore, an API that never degrades).
* The whole run end to end, its stored result (never overwritten) and the report.
"""

from __future__ import annotations

import ast
import dataclasses
import datetime as dt
import json
import math
import re
import socket
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
import yaml

from gridcast.config import PROJECT_ROOT, load_config
from gridcast.dashboard import app, text
from gridcast.dashboard.asof import Grid
from gridcast.dashboard.snapshot import SnapshotRecord, Window
from gridcast.dashboard.source import (
    ApiSource,
    Reply,
    Request,
    SnapshotSource,
    Source,
    write_snapshot,
)
from gridcast.dashboard.times import iso_utc
from gridcast.showcase import report, verify
from gridcast.showcase.snapshot import export
from gridcast.showcase.tables import Cell, _cell_ok, first_difference, same_json
from tests.dashboard_fixtures import T_DEV, T_HOLD, SyntheticApi

BUILD = "c" * 40
URL = "http://api.test"
HEALTH = {
    "status": "ok",
    "checks": {},
    "build": {"git_sha": BUILD, "dirty": False, "source": "image"},
}
# Rules 5 and 6 are where V5's moments come from (each window's last issue time).
WINDOWS = [
    Window(5, "dev", dt.date(2024, 2, 13), "largest severe event"),
    Window(6, "holdout", dt.date(2026, 1, 20), "largest severe event"),
]
FULL = Grid.from_meta(SyntheticApi().meta())


class Server:
    """The synthetic API over HTTP, answering as the M5 API does: 422 with a detail for a
    parameter it cannot parse, ``/health`` with a build, and with the model files off a
    ``degraded`` health and 503 from explain."""

    def __init__(self, build: str = BUILD) -> None:
        self.api = SyntheticApi()
        self.models = True
        self.build = build

    def handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/health":
            body = {
                "status": "ok" if self.models else "degraded",
                "checks": {"model_files": {"ok": self.models, "detail": "synthetic"}},
                "build": {"git_sha": self.build, "dirty": False, "source": "image"},
            }
            return httpx.Response(200, json=body)
        if path == "/v1/forecasts/demand/explain" and not self.models:
            return httpx.Response(503, json={"detail": "the model files are unavailable"})
        params = tuple(sorted(request.url.params.multi_items()))
        try:
            reply = self.api.fetch(Request(path, params))
        except (ValueError, KeyError) as exc:
            return httpx.Response(422, json={"detail": f"invalid request: {exc}"})
        return httpx.Response(
            reply.status, content=reply.raw, headers={"content-type": "application/json"}
        )

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)


class FakeControl:
    def __init__(self, server: Server, fail_restore: bool = False, degrade: bool = True) -> None:
        self.server = server
        self.fail_restore = fail_restore
        self.degrade = degrade
        self.calls: list[bool] = []

    def restart(self, with_models: bool) -> str:
        self.calls.append(with_models)
        if with_models and self.fail_restore:
            raise subprocess.CalledProcessError(1, "docker compose up")
        if with_models or self.degrade:
            self.server.models = with_models
        return "restarted"


@pytest.fixture(autouse=True)
def _restore_archive() -> Iterator[None]:
    yield
    app.use_archive(None)
    app._configured_archive.clear()


@pytest.fixture(scope="module")
def exported(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, SnapshotRecord]:
    d = tmp_path_factory.mktemp("verify")
    cfg = load_config()
    snap = cfg.dashboard.snapshot.model_copy(update={"opening_rule": 5})
    cfg = cfg.model_copy(update={"dashboard": cfg.dashboard.model_copy(update={"snapshot": snap})})
    res = export(SyntheticApi(), HEALTH, WINDOWS, cfg, d, d / "snapshot.json", BUILD)
    return res.path, res.record_path, res.record


def _closed_port() -> str:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return f"http://127.0.0.1:{s.getsockname()[1]}"


def _live(server: Server | None = None) -> ApiSource:
    return ApiSource(URL, 30, transport=(server or Server()).transport)


# --------------------------------------------------------------------------- the gate


def _git(names: list[str], configs: dict[str, str] | None = None) -> Any:
    def git(*args: str) -> str:
        if args[0] == "diff":
            return "\n".join(names) + "\n"
        if args[0] == "show":
            return (configs or {})[args[1]]
        raise AssertionError(args)

    return git


def test_the_gate_allows_dashboard_code_and_refuses_api_code() -> None:
    names = [
        "src/gridcast/dashboard/app.py",
        "src/gridcast/showcase/verify.py",
        "src/gridcast/cli.py",
        "src/gridcast/api/app.py",
        "uv.lock",
    ]
    g = verify.gate("a" * 40, "b" * 40, _git(names))
    allowed = {c["path"]: c["allowed"] for c in g.changed}
    assert allowed == {n: not (n.endswith("api/app.py") or n == "uv.lock") for n in names}
    assert not g.passed
    assert len(g.problems) == 2 and "src/gridcast/api/app.py changed" in g.problems[0]


def test_the_gate_allows_a_config_change_only_in_the_dashboard_section() -> None:
    base = {"forecast": {"leads": 288}, "dashboard": {"verify": {"seed": 1}}}
    other = {**base, "dashboard": {"verify": {"seed": 2}}}
    worse = {**other, "forecast": {"leads": 289}}
    configs = {
        f"{'a' * 40}:configs/base.yaml": yaml.safe_dump(base),
        f"{'b' * 40}:configs/base.yaml": yaml.safe_dump(other),
        f"{'c' * 40}:configs/base.yaml": yaml.safe_dump(worse),
    }
    ok = verify.gate("a" * 40, "b" * 40, _git(["configs/base.yaml"], configs))
    assert ok.passed and "only its 'dashboard' section" in ok.changed[0]["reason"]
    bad = verify.gate("a" * 40, "c" * 40, _git(["configs/base.yaml"], configs))
    assert not bad.passed and "outside its 'dashboard' section" in bad.changed[0]["reason"]


def test_no_change_passes_the_gate() -> None:
    g = verify.gate("a" * 40, "a" * 40, _git([]))
    assert g.passed and g.changed == [] and g.problems == []


def test_the_gate_lists_the_api_images_inputs_as_the_makefile_does() -> None:
    makefile = (PROJECT_ROOT / "Makefile").read_text(encoding="utf-8")
    line = re.search(r"^IMAGE_FILES := (.+)$", makefile, re.MULTILINE)
    assert line is not None
    assert tuple(line[1].split()) == verify.API_IMAGE_INPUTS


def _module_file(module: str) -> Path | None:
    base = PROJECT_ROOT / "src" / Path(*module.split("."))
    for path in (base.with_suffix(".py"), base / "__init__.py"):
        if path.is_file():
            return path
    return None


def _imports(module: str, path: Path) -> set[str]:
    """Every gridcast module ``module`` imports, anywhere in its file (functions too)."""
    package = module if path.name == "__init__.py" else module.rsplit(".", 1)[0]
    out: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                parts = package.split(".")
                base = ".".join(parts[: len(parts) - node.level + 1])
                base = f"{base}.{node.module}" if node.module else base
            else:
                base = node.module or ""
            out.add(base)
            out |= {f"{base}.{a.name}" for a in node.names}
    named = {m for m in out if m.split(".")[0] == "gridcast" and _module_file(m)}
    parents = {".".join(m.split(".")[:k]) for m in named for k in range(1, m.count(".") + 1)}
    return named | parents


def test_the_api_never_imports_what_the_gate_exempts() -> None:
    """A static closure over every import statement, from every module of gridcast.api."""
    start = {
        "gridcast.api." + p.stem if p.stem != "__init__" else "gridcast.api"
        for p in (PROJECT_ROOT / "src" / "gridcast" / "api").glob("*.py")
    }
    seen: set[str] = set()
    todo = list(start)
    while todo:
        m = todo.pop()
        if m in seen:
            continue
        seen.add(m)
        path = _module_file(m)
        if path is not None:
            todo.extend(_imports(m, path) - seen)
    assert "gridcast.serving" in {".".join(m.split(".")[:2]) for m in seen}  # the walk works
    exempt = [
        m
        for m in seen
        if m.startswith(("gridcast.dashboard", "gridcast.showcase")) or m == "gridcast.cli"
    ]
    assert exempt == []
    for prefix in verify.EXEMPT_DIRS:
        assert (PROJECT_ROOT / prefix).is_dir()
    for f in verify.EXEMPT_FILES:
        assert (PROJECT_ROOT / f).is_file()


def test_the_verify_settings_are_read_outside_the_apis_config() -> None:
    vc = verify.verify_settings()
    assert vc.seed == 1203 and vc.live_moments == 200
    raw = yaml.safe_load((PROJECT_ROOT / "configs" / "base.yaml").read_text(encoding="utf-8"))
    assert raw["dashboard"]["verify"] == vc.model_dump()
    assert "verify" not in load_config().dashboard.model_dump()  # the API's config ignores it


# --------------------------------------------------------------------------- preflight


def test_the_dashboard_must_be_healthy_and_the_clean_image_of_head() -> None:
    good = {"url": "u", "healthy": True, "health": "ok", "revision": BUILD, "dirty": "false"}
    assert verify.dashboard_problems(good, BUILD) == []
    assert "not healthy" in verify.dashboard_problems({**good, "healthy": False}, BUILD)[0]
    for bad in ({"revision": "d" * 40}, {"dirty": "true"}, {"revision": None}):
        assert "make dashboard-up" in verify.dashboard_problems({**good, **bad}, BUILD)[0]


def test_the_snapshot_file_must_be_the_recorded_one(exported: Any, tmp_path: Path) -> None:
    path, _, record = exported
    assert verify.snapshot_problems(path, record) == []
    assert "does not exist" in verify.snapshot_problems(tmp_path / "none.zip", record)[0]
    bad = tmp_path / "bad.zip"
    bad.write_bytes(path.read_bytes() + b"\0")
    assert "is not the recorded public snapshot" in verify.snapshot_problems(bad, record)[0]
    other = dataclasses.replace(record, api_build="d" * 40)
    assert "was recorded from" in verify.snapshot_problems(path, other)[0]


def test_preflight_passes_clean_inputs_and_refuses_a_dirty_checkout(exported: Any) -> None:
    path, _, record = exported
    dash = {"url": "u", "healthy": True, "health": "ok", "revision": BUILD, "dirty": "false"}
    problems, g = verify.preflight(HEALTH, BUILD, record, path, dash, _git([]))
    assert problems == [] and g is not None and g.passed
    problems, _ = verify.preflight(HEALTH, BUILD + "-dirty", record, path, dash, _git([]))
    assert any("uncommitted" in p for p in problems)
    problems, _ = verify.preflight(
        HEALTH, BUILD, record, path, dash, _git(["src/gridcast/api/x.py"])
    )
    assert any("re-export the snapshot" in p for p in problems)


# --------------------------------------------------------------------------- V2


def test_request_keys_round_trip(exported: Any) -> None:
    snap = SnapshotSource(exported[0])
    for key in snap.keys():  # noqa: SIM118 (a snapshot is not a mapping)
        assert verify.request_of(key).key == key
    with pytest.raises(ValueError, match="round-trip"):
        verify.request_of("/v1/actuals?start=%3A")  # we never escape ':' in a key


def test_same_json_keeps_types_and_finds_the_first_difference() -> None:
    assert same_json({"a": [1, 2.5, None, "x"]}, {"a": [1, 2.5, None, "x"]})
    assert not same_json(1, 1.0) and not same_json(True, 1) and not same_json([1], [1, 2])
    assert first_difference({"a": {"b": [1, 2]}}, {"a": {"b": [1, 3]}}) == "$.a.b[1]: 2 vs 3"
    assert first_difference({"a": 1}, {"b": 1}) == "$: keys ['a', 'b'] differ"


class Perturbed:
    """A live source with one request's body changed."""

    def __init__(self, inner: Source, path: str, change: Any) -> None:
        self.inner, self.path, self.change = inner, path, change

    @property
    def name(self) -> str:
        return "perturbed"

    def fetch(self, request: Request) -> Reply:
        reply = self.inner.fetch(request)
        if request.path == self.path:
            body = json.loads(reply.raw)
            self.change(body)
            return Reply.of(reply.status, body)
        return reply


def test_parity_finds_every_recorded_response_equal_to_the_live_one(exported: Any) -> None:
    snap = SnapshotSource(exported[0])
    res = verify.parity(snap, _live(), keep=5)
    assert res["requests"] == len(snap) == res["equal"] == res["raw_identical"]
    assert res["mismatches"] == 0 and res["live_statuses"]


def test_parity_catches_a_changed_value_and_a_type(exported: Any) -> None:
    snap = SnapshotSource(exported[0])

    def nudge(body: dict[str, Any]) -> None:
        body["leads"][3]["point_mw"] = math.nextafter(body["leads"][3]["point_mw"], math.inf)

    res = verify.parity(snap, Perturbed(_live(), "/v1/forecasts/demand", nudge), keep=2)
    assert res["mismatches"] == 192 and len(res["examples"]) == 2  # 2 windows × 96 issue times
    assert "$.leads[3].point_mw" in res["examples"][0]["difference"]

    def retype(body: dict[str, Any]) -> None:
        body["lead_minutes"] = float(body["lead_minutes"])

    res = verify.parity(snap, Perturbed(_live(), "/v1/meta", retype), keep=2)
    assert res["mismatches"] == 1 and "$.lead_minutes: 5 vs 5.0" in res["examples"][0]["difference"]


# --------------------------------------------------------------------------- the table oracle


@pytest.mark.parametrize(
    ("cell", "drawn", "ok"),
    [
        (Cell(1), np.int64(1), True),
        (Cell(2.5), np.float64(2.5), True),
        (Cell(2.5), 2.5000000000000004, False),
        (Cell(None), float("nan"), True),
        (Cell(None), None, True),
        (Cell(None), "x", False),
        (Cell("x"), float("nan"), False),
        (Cell(True), 1, False),
        (Cell(1, "json"), "1", True),
        (Cell(1, "json"), "1.0", False),
        (Cell({"a": [1, None]}, "json"), '{"a": [1, null]}', True),
        (Cell(None, "json"), "null", True),
        (Cell("a b"), "a b", True),
    ],
)
def test_a_table_cell_is_compared_exactly(cell: Cell, drawn: Any, ok: bool) -> None:
    assert _cell_ok(drawn, cell) is ok


# --------------------------------------------------------------------------- S and L


def test_s_judges_every_window_state_from_the_snapshot(exported: Any) -> None:
    snap = SnapshotSource(exported[0])
    pages, builds, missing = verify.set_s(snap, seed=7, keep=5, stride=48)
    # per window: moments 0, 48 and 95, each 4 views + a seeded lead; 47 more targets at 95
    assert len(pages) == 2 * (3 * 5 + 47)
    states = {p.state.split("=")[0] for p in pages}
    assert states == {"default", "lead", "target"}
    assert not missing
    bad = [
        (p.view, p.t, p.state, p.problems)
        for p in pages
        if any(p.failed(c) for c in ("V1", "V3", "V4"))
    ]
    assert bad == []
    assert sum(p.cells for p in pages) > 0 and sum(p.points for p in pages) > 0
    assert builds.builds == 6 * 286 and builds.problems == 0  # every lead with a forecast
    one = [WINDOWS[0]]
    first, _, _ = verify.set_s(snap, seed=7, keep=5, stride=96, windows=one)
    again, _, _ = verify.set_s(snap, seed=7, keep=5, stride=96, windows=one)
    assert [p.state for p in again] == [p.state for p in first]  # the seeded leads repeat
    other, _, _ = verify.set_s(snap, seed=8, keep=5, stride=96, windows=one)
    assert [p.state for p in other] != [p.state for p in first]


def test_s_reports_a_request_the_snapshot_lacks(exported: Any, tmp_path: Path) -> None:
    snap = SnapshotSource(exported[0])
    replies = {k: snap.fetch(verify.request_of(k)) for k in snap.keys()}  # noqa: SIM118
    first = iso_utc(WINDOWS[0].first_issue)
    gone = next(k for k in replies if k == f"/v1/forecasts/price?issue_time={first}")
    del replies[gone]
    path = tmp_path / "less.zip"
    write_snapshot(path, replies, snap.info)
    one = [WINDOWS[0]]
    _, _, missing = verify.set_s(SnapshotSource(path), seed=7, keep=5, stride=96, windows=one)
    assert missing == [gone]


def test_live_moments_are_seeded_distinct_and_on_whole_minutes() -> None:
    a = verify.live_moments(FULL, 200, seed=1203)
    assert a == verify.live_moments(FULL, 200, seed=1203)
    assert a != verify.live_moments(FULL, 200, seed=1204)
    assert len(set(a)) == 200 and a == sorted(a)
    assert all(FULL.contains(t) and t.second == 0 and t.microsecond == 0 for t in a)


def test_l_judges_each_moments_views_and_seeded_choices() -> None:
    pages, times, moments = verify.set_l(_live(), seed=3, n=3)
    assert len(moments) == 3
    assert [p.state.split("=")[0] for p in pages].count("default") == 12
    assert {p.state.split("=")[0] for p in pages} == {"default", "lead", "target"}
    bad = [(p.view, p.t, p.problems) for p in pages if any(p.failed(c) for c in ("V1", "V3", "V4"))]
    assert bad == []
    assert {t["view"] for t in times} == set(app.PAGES)
    assert "/v1/forecasts/demand/explain" in {t["path"] for t in times}


# --------------------------------------------------------------------------- V5


def test_an_unreachable_api_passes_every_view() -> None:
    cases = verify.v5_unreachable(T_DEV, _closed_port())
    assert len(cases) == 4 and all(c["passed"] for c in cases), cases


def test_error_answers_show_the_apis_detail_and_the_page_goes_on() -> None:
    server = Server()
    cases = verify.v5_answers(URL, T_DEV, 30, server.transport)
    assert len(cases) == 16
    assert all(c["passed"] for c in cases), [c for c in cases if not c["passed"]]


def test_leaks_find_a_traceback_in_any_text() -> None:
    class Text:
        def __init__(self, value: str) -> None:
            self.value = value

    class Block:
        def __init__(self, texts: list[str]) -> None:
            for kind in ("markdown", "caption", "info", "warning", "error", "title", "subheader"):
                setattr(self, kind, [Text(t) for t in texts] if kind == "error" else [])

    class Fake:
        main = Block(["Traceback (most recent call last):"])
        sidebar = Block([])
        exception: tuple[Any, ...] = ()

    assert verify._leaks(Fake()) == ["shows 'Traceback'"]


def test_a_tampered_snapshot_is_refused_by_the_app_and_the_download(exported: Any) -> None:
    path, record_path, record = exported
    cases = verify.v5_tampered(path, record_path, record)
    assert [c["case"] for c in cases] == [
        "a tampered local file, through the app",
        "a tampered download",
    ]
    assert all(c["passed"] for c in cases), cases


def test_the_degraded_api_keeps_the_stored_views_and_is_restored() -> None:
    server = Server()
    control = FakeControl(server)
    cases, rec = verify.v5_degraded(
        URL, control, BUILD, [T_DEV, T_HOLD], 5, transport=server.transport
    )
    assert control.calls == [False, True] and server.models
    assert len(cases) == 2 * 4 + 1 and all(c["passed"] for c in cases), cases
    assert rec["restored"] and rec["degraded_health"]["status"] == "degraded"
    assert rec["degraded_health"]["failing"] == ["model_files"]


def test_a_failed_restore_fails_loudly() -> None:
    server = Server()
    control = FakeControl(server, fail_restore=True)
    cases, rec = verify.v5_degraded(URL, control, BUILD, [T_DEV], 0.1, transport=server.transport)
    assert not rec["restored"]
    assert not cases[-1]["passed"] and "restored" in cases[-1]["case"]


def test_an_api_that_never_degrades_fails_the_case() -> None:
    server = Server()
    control = FakeControl(server, degrade=False)
    cases, rec = verify.v5_degraded(URL, control, BUILD, [T_DEV], 0.1, transport=server.transport)
    assert not cases[0]["passed"] and "not 'degraded'" in cases[0]["details"][0]
    assert rec["restored"]


# --------------------------------------------------------------------------- the whole run


@pytest.fixture(scope="module")
def stored(exported: Any, tmp_path_factory: pytest.TempPathFactory) -> tuple[Any, Path, Any]:
    path, record_path, record = exported
    out = tmp_path_factory.mktemp("runs")
    cfg = load_config()
    snap = cfg.dashboard.snapshot.model_copy(update={"output_dir": out})
    cfg = cfg.model_copy(update={"dashboard": cfg.dashboard.model_copy(update={"snapshot": snap})})
    vc = verify.verify_settings().model_copy(update={"live_moments": 2})
    server = Server()
    g = verify.gate(BUILD, BUILD, _git(["src/gridcast/showcase/verify.py"]))
    dashboard = {
        "url": "u",
        "healthy": True,
        "health": "HTTP 200 ok",
        "revision": BUILD,
        "dirty": "false",
    }
    result = verify.run_verify(
        URL,
        cfg,
        BUILD,
        HEALTH,
        record,
        record_path,
        path,
        g,
        dashboard,
        FakeControl(server),
        _closed_port(),
        vc,
        transport=server.transport,
        stride=96,
    )
    return result, verify.save(result, cfg), cfg


def test_the_whole_run_passes_on_synthetic_data(stored: Any) -> None:
    result, _, _ = stored
    assert result.verdicts() == dict.fromkeys(verify.CRITERIA, True), verify.render(result)
    assert result.passed and result.build_unchanged
    assert {p.set for p in result.pages} == {"S", "L"}
    assert len(result.v5) == 4 + 16 + 2 + (2 * 4 + 1)
    assert set(result.phase_seconds) == {"V2 parity", "S", "L", "V5"}
    assert "PASS" in verify.render(result).splitlines()[0]


def test_a_failing_page_fails_v1_v3_and_v4(stored: Any) -> None:
    result, _, _ = stored
    page = dataclasses.replace(result.pages[0], counts={"errors": 1})
    broken = dataclasses.replace(result, pages=[page, *result.pages[1:]])
    v = broken.verdicts()
    assert not v["V1"] and not v["V3"] and not v["V4"] and v["V2"] and v["V5"]
    assert not dataclasses.replace(result, missing=["/v1/x"]).verdicts()["V2"]


def test_a_stored_run_is_never_overwritten(stored: Any) -> None:
    result, path, cfg = stored
    assert path.name.startswith("verify_") and path.parent == cfg.dashboard.snapshot.output_dir
    with pytest.raises(FileExistsError):
        verify.save(result, cfg)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["passed"] is True and data["verdicts"]["V5"] is True


def test_the_report_renders_every_run(stored: Any) -> None:
    _, path, cfg = stored
    runs = report.load_runs(path.parent)
    later = json.loads(json.dumps(runs[0]))
    later["started_at"] = "2099-01-01T00:00:00Z"
    later["build"]["git_sha"] = "d" * 40
    later["verdicts"]["V4"] = False

    def log(a: str, b: str) -> list[str]:
        return ["abc1234 a fix"] if (a, b) == (BUILD, "d" * 40) else []

    out = report.render([*runs, later], cfg, log)
    assert "**5 of 5 criteria pass** on the first verification run" in out
    assert "1 later run(s) are listed below" in out
    assert "`abc1234` a fix" in out
    for title in report.VIEW_TITLES.values():
        assert title in out
    assert "Every lead's explanation figure" in out
    assert "## Warnings shown" in out and "evolution targets at 2 moments" in out
    assert text.NOTE_SCORECARD not in out  # the report quotes no page text
    assert "| V5 |" in out and "**PASS**" in out
    with pytest.raises(ValueError, match="no verification run"):
        report.render([], cfg)
