"""The dashboard package's boundaries (m6_plan.md §1, §2.4; step 1).

* ``gridcast.dashboard`` (and the app's entry point under ``dashboard/``) imports nothing
  from ``gridcast`` but itself, and no third-party package but the ``dashboard`` group's.
  The check is static (every import statement) and at run time (``sys.modules`` after
  importing every module in a fresh interpreter).
* ``dashboard/requirements.txt`` is exactly ``uv export`` of that group from ``uv.lock``.
* The API image installs no dependency group, so its dependencies are unchanged.
* The merge gap, the one constant the API does not serve, equals the anomaly config's.
"""

from __future__ import annotations

import ast
import datetime as dt
import json
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from gridcast.config import PROJECT_ROOT, load_config
from gridcast.dashboard import settings

PACKAGE = PROJECT_ROOT / "src" / "gridcast" / "dashboard"
APP_DIR = PROJECT_ROOT / "dashboard"
REQUIREMENTS = APP_DIR / "requirements.txt"
EXPORT = ("export", "--frozen", "--only-group", "dashboard", "--no-hashes")
# Third-party imports the dashboard may use: the dashboard group's packages, by import name.
ALLOWED = {"httpx", "plotly", "streamlit"}
GROUP = {"httpx", "plotly", "streamlit", "tzdata"}  # tzdata: zoneinfo's data on any platform


def _sources() -> list[Path]:
    files = sorted(PACKAGE.rglob("*.py")) + sorted(APP_DIR.rglob("*.py"))
    assert any(p.name == "source.py" for p in files)
    return files


def _module_name(path: Path) -> str:
    if path.is_relative_to(PACKAGE):
        rel = path.relative_to(PACKAGE.parent.parent).with_suffix("")
        parts = list(rel.parts)
        if parts[-1] == "__init__":
            parts.pop()
        return ".".join(parts)
    return "__main__"  # the entry point is run as a script


def _imports(path: Path) -> list[tuple[int, str]]:
    """(line, absolute module) of every import in ``path``, relative ones resolved."""
    tree = ast.parse(path.read_text(), filename=str(path))
    module = _module_name(path)
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out.extend((node.lineno, a.name) for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package.split(".")
                if node.level > 1:
                    base = base[: -(node.level - 1)]
                name = ".".join([*base, node.module] if node.module else base)
            else:
                name = node.module or ""
            out.append((node.lineno, name))
    return out


def test_the_dashboard_imports_only_itself_the_stdlib_and_its_group() -> None:
    bad = []
    for path in _sources():
        for line, name in _imports(path):
            root = name.split(".")[0]
            if name == "__future__" or root in sys.stdlib_module_names or root in ALLOWED:
                continue
            if name == "gridcast.dashboard" or name.startswith("gridcast.dashboard."):
                continue
            bad.append(f"{path.relative_to(PROJECT_ROOT)}:{line} imports {name}")
    assert not bad, "\n".join(bad)


def test_importing_every_dashboard_module_loads_no_other_gridcast_module() -> None:
    code = (
        "import importlib, json, pkgutil, sys\n"
        "import gridcast.dashboard as pkg\n"
        "for m in pkgutil.walk_packages(pkg.__path__, pkg.__name__ + '.'):\n"
        "    importlib.import_module(m.name)\n"
        "print(json.dumps(sorted(k for k in sys.modules if k.split('.')[0] == 'gridcast')))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=PROJECT_ROOT
    )
    loaded = json.loads(out.stdout)
    assert "gridcast.dashboard.source" in loaded
    others = [m for m in loaded if m != "gridcast" and not m.startswith("gridcast.dashboard")]
    assert not others


def test_the_dashboard_group_is_what_the_imports_allow() -> None:
    project = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text())
    group = project["dependency-groups"]["dashboard"]
    names = {req.split(">")[0].split("=")[0].split("<")[0].strip() for req in group}
    assert names == GROUP
    assert ALLOWED <= GROUP
    assert "dashboard" in project["tool"]["uv"]["default-groups"]


def test_requirements_are_the_lock_export_of_the_dashboard_group() -> None:
    uv = shutil.which("uv")
    if uv is None:
        pytest.fail("uv is needed to check dashboard/requirements.txt against uv.lock")
    out = subprocess.run(
        [uv, *EXPORT], capture_output=True, text=True, check=True, cwd=PROJECT_ROOT
    ).stdout
    assert REQUIREMENTS.read_text() == out, "out of date: run `make dashboard-requirements`"
    pins = {
        line.split("==")[0]: line
        for line in out.splitlines()
        if line and not line.startswith((" ", "#"))
    }
    for name in GROUP:
        assert name in pins
        assert ";" not in pins[name], f"{name} must be pinned on every platform"


def test_the_make_target_runs_the_same_export() -> None:
    makefile = (PROJECT_ROOT / "Makefile").read_text()
    assert f"$(UV) {' '.join(EXPORT)} > dashboard/requirements.txt" in makefile


def test_the_api_image_installs_no_dependency_group() -> None:
    syncs = [
        line for line in (PROJECT_ROOT / "Dockerfile").read_text().splitlines() if "uv sync" in line
    ]
    assert len(syncs) == 2
    assert all("--no-default-groups" in line and "--group" not in line for line in syncs)


def test_the_merge_gap_is_the_anomaly_configs() -> None:
    gap = load_config().anomalies.events.merge_gap_minutes
    assert dt.timedelta(minutes=gap) == settings.MERGE_GAP


def test_settings_defaults() -> None:
    s = settings.load({})
    assert s.source == "snapshot"
    assert s.api_url == "http://127.0.0.1:8000"
    assert s.api_timeout_s == 30
    assert s.snapshot_file is None
    assert s.cache_mb == 64


def test_settings_from_the_environment() -> None:
    s = settings.load(
        {
            "GRIDCAST_DASHBOARD_SOURCE": "api",
            "GRIDCAST_DASHBOARD_API_URL": "http://api:8000/",
            "GRIDCAST_DASHBOARD_API_TIMEOUT_S": "2.5",
            "GRIDCAST_DASHBOARD_SNAPSHOT": "/tmp/snap.zip",
            "GRIDCAST_DASHBOARD_CACHE_MB": "8",
        }
    )
    assert (s.source, s.api_url, s.api_timeout_s) == ("api", "http://api:8000", 2.5)
    assert s.snapshot_file == Path("/tmp/snap.zip")
    assert s.cache_mb == 8


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("SOURCE", "live", "SOURCE must be one of"),
        ("API_URL", "api:8000", "API_URL must start with"),
        ("API_TIMEOUT_S", "0", "API_TIMEOUT_S must be a positive number"),
        ("API_TIMEOUT_S", "soon", "API_TIMEOUT_S must be a positive number"),
        ("CACHE_MB", "1.5", "CACHE_MB must be a positive number"),
        ("CACHE_MB", "-3", "CACHE_MB must be a positive number"),
    ],
)
def test_settings_refuse_bad_values(name: str, value: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        settings.load({f"GRIDCAST_DASHBOARD_{name}": value})
