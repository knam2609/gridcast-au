"""M6 step 3: the dashboard's container, its Compose service and Make targets, and
``python -m gridcast.dashboard.smoke`` (m6_plan.md §1, §4 step 3).

* The image installs ``dashboard/requirements.txt`` only (what the public app installs) and
  copies nothing of the project but the dashboard package; its build context lets in exactly
  what it copies, and ``make dashboard-up``'s dirty flag covers the same files.
* The service is opt-in and local, reads the API over the Compose network, and the image's
  Streamlit settings send no usage statistics.
* The smoke check passes on the synthetic API, and fails a page that raises, shows an error
  or draws no chart.
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from gridcast.config import PROJECT_ROOT
from gridcast.dashboard import app, smoke, text
from gridcast.dashboard.asof import Grid
from gridcast.dashboard.source import Archive
from gridcast.dashboard.times import iso_utc
from tests.dashboard_fixtures import HOLDOUT_START, T_DEV, SyntheticApi

DOCKERFILE = PROJECT_ROOT / "dashboard" / "Dockerfile"
IGNORE = PROJECT_ROOT / "dashboard" / "Dockerfile.dockerignore"
MAKEFILE = PROJECT_ROOT / "Makefile"


@pytest.fixture(autouse=True)
def _restore_archive() -> Iterator[None]:
    yield
    app.use_archive(None)


def _compose() -> dict[str, Any]:
    data: dict[str, Any] = yaml.safe_load(
        (PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    )
    return data


def _dockerfile() -> list[str]:
    return DOCKERFILE.read_text(encoding="utf-8").splitlines()


def _make_variable(name: str) -> str:
    match = re.search(rf"^{name} :?= (.+)$", MAKEFILE.read_text(), re.MULTILINE)
    assert match is not None, name
    return match.group(1)


def _make_rule(target: str) -> str:
    """The target's line (with its prerequisites) and recipe."""
    match = re.search(rf"^{target}:.*?(?=^\S|\Z)", MAKEFILE.read_text(), re.MULTILINE | re.DOTALL)
    assert match is not None, target
    return match.group(0)


# --------------------------------------------------------------------------- the image


def test_the_image_installs_only_the_public_apps_requirements() -> None:
    lines = _dockerfile()
    installs = [line for line in lines if "pip install" in line or "uv sync" in line]
    assert len(installs) == 1
    assert "-r dashboard/requirements.txt" in installs[0]
    copies = [line for line in lines if line.startswith("COPY ") and "--from" not in line]
    copied = {line.split()[1] for line in copies}
    assert "pyproject.toml" not in copied and "uv.lock" not in copied  # not the project


def test_the_dirty_flag_and_the_build_context_cover_exactly_what_the_image_copies() -> None:
    copied = set()
    for line in _dockerfile():
        if line.startswith("COPY ") and "--from=" not in line:
            copied.update(p.rstrip("/") for p in line.split()[1:-1])
    assert copied == {
        "dashboard/requirements.txt",
        "dashboard/streamlit_app.py",
        "src/gridcast/__init__.py",
        "src/gridcast/dashboard",  # and no other gridcast module
    }
    image_files = set(_make_variable("DASHBOARD_IMAGE_FILES").split())
    assert image_files == copied | {"dashboard/Dockerfile", "dashboard/Dockerfile.dockerignore"}
    ignore = IGNORE.read_text(encoding="utf-8").splitlines()
    rules = [line for line in ignore if line and not line.startswith("#")]
    allowed = {line[1:].rstrip("/") for line in rules if line.startswith("!")}
    assert rules[0] == "*" and allowed == copied  # nothing else, so never .env or .venv


def test_the_entry_point_finds_the_package_itself() -> None:
    # No PYTHONPATH: the server relies on streamlit_app.py's own path, as the public app does.
    assert not any("PYTHONPATH" in line for line in _dockerfile())


def test_streamlit_runs_headless_without_usage_statistics() -> None:
    text_ = DOCKERFILE.read_text(encoding="utf-8")
    for setting in (
        "STREAMLIT_SERVER_HEADLESS=true",
        "STREAMLIT_BROWSER_GATHER_USAGE_STATS=false",
        "STREAMLIT_SERVER_FILE_WATCHER_TYPE=none",
        "STREAMLIT_CLIENT_TOOLBAR_MODE=viewer",
    ):
        assert setting in text_
    (cmd,) = [line for line in _dockerfile() if line.startswith("CMD ")]
    assert '"dashboard/streamlit_app.py"' in cmd
    assert '"--server.address=0.0.0.0"' in cmd and '"--server.port=8501"' in cmd
    assert re.search(r"^USER dashboard$", text_, re.MULTILINE)  # not root


# --------------------------------------------------------------------------- compose and make


def test_the_dashboard_service_is_local_opt_in_and_reads_the_api_over_compose() -> None:
    services = _compose()["services"]
    dash = services["dashboard"]
    assert dash["profiles"] == ["dashboard"]
    assert dash["ports"] == ["127.0.0.1:${GRIDCAST_DASHBOARD_PORT:-8501}:8501"]
    assert dash["build"]["dockerfile"] == "dashboard/Dockerfile"
    assert set(dash["build"]["args"]) == {"GIT_SHA", "GIT_DIRTY"}
    assert "volumes" not in dash and "depends_on" not in dash  # make dashboard-up starts the API
    env = dash["environment"]
    assert env["GRIDCAST_DASHBOARD_SOURCE"] == "api"
    api_port = services["api"]["ports"][0].rsplit(":", 1)[1]
    assert env["GRIDCAST_DASHBOARD_API_URL"] == f"http://api:{api_port}"
    health = " ".join(dash["healthcheck"]["test"])
    assert "http://127.0.0.1:8501/_stcore/health" in health


def test_make_dashboard_up_starts_the_api_first_and_db_down_stops_everything() -> None:
    up = _make_rule("dashboard-up")
    assert up.split("##")[0].split(":", 1)[1].split() == ["api-up"]
    assert "$(DASHBOARD_IMAGE_FILES)" in up and "GRIDCAST_BUILD_DIRTY=$$dirty" in up
    assert "docker compose up -d --build --wait dashboard" in up
    assert "docker compose rm --stop --force dashboard" in _make_rule("dashboard-down")
    assert "--profile api --profile dashboard down" in _make_rule("db-down")
    smoke_rule = _make_rule("dashboard-smoke")
    assert "docker exec -w /app/src gridcast-dashboard python -m gridcast.dashboard.smoke" in (
        smoke_rule
    )
    assert _compose()["services"]["dashboard"]["container_name"] == "gridcast-dashboard"


# --------------------------------------------------------------------------- the smoke check


def test_the_smoke_moments_straddle_the_split_and_lie_in_the_replay() -> None:
    meta = SyntheticApi().meta()
    grid = Grid.from_meta(meta)
    named = smoke.moments(meta)
    assert all(grid.contains(t) for t in named.values())
    assert named["last development minute"] == HOLDOUT_START - dt.timedelta(minutes=1)
    assert named["first holdout issue time"] == HOLDOUT_START
    assert named["end of the replay"] == grid.last_moment
    assert named["development, off the grid"].minute % 30 != 0


def test_the_smoke_check_passes_on_the_synthetic_api() -> None:
    app.use_archive(Archive(SyntheticApi()))
    lines: list[str] = []
    checks = smoke.run(Archive(SyntheticApi()), extra=[T_DEV], out=lines.append)
    assert all(c.ok for c in checks), lines
    # the entry point, then 4 views at 4 moments and one --at, then Monitoring
    assert len(checks) == 1 + len(app.PAGES) * 5 + 1
    assert checks[-1].view == text.MONITORING and checks[-1].charts == 1
    assert checks[0].view == "entry point" and checks[0].charts > 0
    assert lines[-1] == f"{len(checks)}/{len(checks)} page runs ok, 0 failed"
    assert lines[0].startswith("API /health: HTTP 200, ok")


def test_the_smoke_check_fails_a_page_that_shows_an_error() -> None:
    reason = "model files are missing"
    faults = {"/v1/forecasts/demand/explain": (503, {"detail": reason})}
    app.use_archive(Archive(SyntheticApi(faults)))
    lines: list[str] = []
    checks = smoke.run(Archive(SyntheticApi(faults)), entry_point=None, out=lines.append)
    failed = [c for c in checks if not c.ok]
    assert {c.view for c in failed} == {text.EXPLAIN}
    assert all(c.problems == ["drew no chart"] for c in failed)
    assert all(c.notes == [f"warning: Explanation: {reason}"] for c in failed)
    assert any(line.startswith("FAIL explain") and reason in line for line in lines)


def test_the_smoke_check_reports_a_degraded_api() -> None:
    body = {
        "status": "degraded",
        "build": {"git_sha": "0123456789abcdef", "dirty": False, "source": "image"},
        "checks": {"database": {"ok": True}, "model_files": {"ok": False}},
    }
    ok, line = smoke.health_line(Archive(SyntheticApi({"/health": (200, body)})))
    assert not ok
    assert line == (
        "API /health: HTTP 200, degraded, build 0123456789ab (dirty: False); failing: model_files"
    )


def test_a_page_that_raises_or_draws_nothing_fails() -> None:
    def charts(kind: str) -> list[Any]:
        assert kind == "plotly_chart"
        return []

    run = SimpleNamespace(
        exception=[SimpleNamespace(value="boom")],
        error=[],
        warning=[SimpleNamespace(value="not published")],
        info=[],
        get=charts,
    )
    check = smoke._judge(run, text.FORECAST, T_DEV, 0.1)
    assert check.problems == ["raised: boom", "drew no chart"]
    assert check.notes == ["warning: not published"]
    assert iso_utc(check.t) == iso_utc(T_DEV)
    # The explanation of a post issue time is a note, not a chart.
    post = SimpleNamespace(
        exception=[], error=[], warning=[], info=[SimpleNamespace(value=text.NOTE_EXPLAIN_POST)]
    )
    post.get = charts
    check = smoke._judge(post, text.EXPLAIN, T_DEV, 0.1)
    assert check.ok and check.notes == [f"info: {text.NOTE_EXPLAIN_POST}"]
