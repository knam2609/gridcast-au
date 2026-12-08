"""The README's screenshots (m6_plan.md §4, step 6; ``gridcast.showcase.screenshots``).

What can be checked without a browser: the moments and choices the window rule sets, the
command that serves the app, the public app's Streamlit settings, and that the committed
images are the script's (their manifest lists exactly its shots, run from a clean commit).
The images themselves are checked by eye (§3.2)."""

from __future__ import annotations

import datetime as dt
import json
import re
import tomllib
from pathlib import Path
from typing import Any

import pytest

from gridcast.config import PROJECT_ROOT
from gridcast.dashboard import text
from gridcast.dashboard.asof import Grid, issue_time_at, targets_of
from gridcast.dashboard.snapshot import Window
from gridcast.dashboard.source import Archive, demand_request, target_actuals_request
from gridcast.dashboard.times import UTC, from_nem, iso_utc, parse_utc
from gridcast.showcase import screenshots as sc
from tests.dashboard_fixtures import SyntheticApi

STEP = dt.timedelta(minutes=5)
GRID = Grid.from_meta(SyntheticApi().meta())
W2 = Window(2, "holdout", dt.date(2026, 1, 20), "highest-error day")
W6 = Window(6, "dev", dt.date(2024, 2, 13), "largest severe event")
FIGURES = PROJECT_ROOT / "reports" / "figures"


def _event(
    event_id: int,
    first: dt.datetime,
    minutes: int,
    detectors: tuple[str, ...],
    tier: str = "severe",
    split: str = "dev",
) -> dict[str, Any]:
    return {
        "event_id": event_id,
        "split": split,
        "tier": tier,
        "first_interval_end": iso_utc(first),
        "last_interval_end": iso_utc(first + dt.timedelta(minutes=minutes)),
        "detectors": list(detectors),
    }


# --------------------------------------------------------------------------- the shots


def test_one_shot_per_view_on_the_agreed_windows() -> None:
    """Question round 2026-12-07: the explorer and evolution on window 2 at its opening, the
    anomaly browser and explanation on window 6 at its last issue time."""
    by_view = {s.view: s for s in sc.SHOTS}
    assert sorted(by_view) == sorted(text.VIEWS)
    assert len({s.name for s in sc.SHOTS}) == len(sc.SHOTS)
    assert (by_view[text.FORECAST].rule, by_view[text.FORECAST].at) == (2, sc.OPENING)
    assert (by_view[text.EVOLUTION].rule, by_view[text.EVOLUTION].at) == (2, sc.OPENING)
    assert (by_view[text.ANOMALIES].rule, by_view[text.ANOMALIES].at) == (6, sc.LAST)
    assert (by_view[text.EXPLAIN].rule, by_view[text.EXPLAIN].at) == (6, sc.LAST)
    assert by_view[text.ANOMALIES].choose == sc.EVENT
    assert by_view[text.EVOLUTION].choose == sc.MISS
    assert all(s.name.startswith("m6_") and s.why for s in sc.SHOTS)


def test_the_moments_are_the_windows_opening_and_last_issue_time() -> None:
    opening = sc.Shot("a", text.FORECAST, 2, sc.OPENING, 900)
    last = sc.Shot("b", text.EXPLAIN, 2, sc.LAST, 900)
    assert sc.shot_moment(opening, W2, GRID) == from_nem(dt.date(2026, 1, 20))
    assert sc.shot_moment(last, W2, GRID) == from_nem(dt.date(2026, 1, 20), dt.time(23, 30))
    with pytest.raises(ValueError, match="unknown moment"):
        sc.shot_moment(sc.Shot("c", text.FORECAST, 2, "noon", 900), W2, GRID)


def test_page_urls_link_the_moment() -> None:
    t = dt.datetime(2026, 8, 8, 14, 0, tzinfo=UTC)
    assert sc.page_url("http://h:1/", text.FORECAST, t) == "http://h:1/?t=2026-08-08T14:00:00Z"
    assert sc.page_url("http://h:1", text.EVOLUTION, t) == (
        "http://h:1/evolution?t=2026-08-08T14:00:00Z"
    )


# --------------------------------------------------------------------------- the window's event


def test_the_windows_event_is_the_top_of_rule_6s_ranking_on_its_day() -> None:
    day = from_nem(W6.day)  # 00:00 NEM of D
    events = [
        _event(1, day + dt.timedelta(hours=12), 60, ("a", "b")),
        _event(2, day + dt.timedelta(hours=13), 120, ("a", "b")),  # as many, longer: taken
        _event(3, day + dt.timedelta(hours=14), 120, ("a", "b")),  # as long, later
        _event(4, day + dt.timedelta(hours=1), 600, ("a", "b", "c"), tier="notable"),
        _event(5, day + dt.timedelta(hours=1), 600, ("a", "b", "c"), split="holdout"),
        # first interval 23:55 → 00:00 of D: starts on D−1
        _event(6, day, 600, ("a", "b", "c")),
        # first interval 00:00 → 00:05 of D+1: starts on D+1
        _event(7, day + dt.timedelta(days=1, minutes=5), 600, ("a", "b", "c")),
    ]
    assert sc.window_event(events, W6, STEP) == 2
    # the first interval 23:55 → 00:00 of D+1 starts on D, and with more detectors wins
    events.append(_event(8, day + dt.timedelta(days=1), 5, ("a", "b", "c")))
    assert sc.window_event(events, W6, STEP) == 8


def test_a_window_without_a_severe_event_on_its_day_is_an_error() -> None:
    day = from_nem(W6.day)
    with pytest.raises(ValueError, match="no severe dev event"):
        sc.window_event([_event(1, day, 60, ("a",), tier="notable")], W6, STEP)


# --------------------------------------------------------------------------- the largest miss


def _forecast(points: dict[dt.datetime, float | None]) -> dict[str, Any]:
    return {"leads": [{"target_end": iso_utc(t), "point_mw": p} for t, p in points.items()]}


def test_the_largest_miss_is_the_target_furthest_from_its_actual() -> None:
    t0 = dt.datetime(2026, 8, 8, 14, 30, tzinfo=UTC)
    ts = [t0 + k * dt.timedelta(minutes=30) for k in range(5)]
    forecast = _forecast({ts[0]: 100.0, ts[1]: 100.0, ts[2]: None, ts[3]: 100.0, ts[4]: 50.0})
    actuals = {ts[0]: 130.0, ts[1]: 60.0, ts[2]: 900.0, ts[3]: None, ts[4]: 10.0}
    # ts[1] and ts[4] both miss by 40 MW: the earlier wins; ts[2] and ts[3] lack a value
    assert sc.largest_miss(forecast, actuals, ts) == (ts[1], 40.0)
    assert sc.largest_miss(forecast, actuals, ts[::-1]) == (ts[1], 40.0)
    with pytest.raises(ValueError, match="no target"):
        sc.largest_miss(forecast, actuals, [ts[2], ts[3]])


# --------------------------------------------------------------------------- the plan


def test_the_plan_takes_each_choice_from_the_responses() -> None:
    api = SyntheticApi()
    archive = Archive(api)
    info = {"windows": [W2.as_info(), W6.as_info()]}
    planned = {p.shot.view: p for p in sc.plan(archive, info)}
    assert planned[text.FORECAST].t == W2.opening and not planned[text.FORECAST].choice
    assert planned[text.EXPLAIN].t == W6.last_issue(GRID.issue_every)

    anomalies = planned[text.ANOMALIES]
    assert anomalies.choice == {"event_id": 4}  # the synthetic archive's severe event on D
    assert anomalies.select_text == "Event 4 ·"

    evolution = planned[text.EVOLUTION]
    issue = issue_time_at(evolution.t, GRID)
    targets = targets_of(issue, GRID)
    target = parse_utc(evolution.choice["target_end"])
    assert target in targets
    assert evolution.select_text == text.nem_text(target)
    # the chosen miss is the largest, recomputed here from the raw bodies
    points = {
        parse_utc(lead["target_end"]): lead["point_mw"]
        for lead in archive.get(demand_request(issue))["leads"]
    }
    misses = []
    for t in targets:
        body = archive.get(target_actuals_request(t, GRID.step))
        actual = next(
            i["demand_mw"] for i in body["intervals"] if parse_utc(i["interval_end"]) == t
        )
        misses.append(abs(points[t] - actual))
    assert evolution.choice["miss_mw"] == max(misses)


def test_the_manifest_says_what_each_image_shows() -> None:
    archive = Archive(SyntheticApi())
    planned = sc.plan(archive, {"windows": [W2.as_info(), W6.as_info()]})
    m = sc.manifest(planned, {"sha256": "a" * 64, "api_build": "b" * 40}, "c" * 40)
    assert m["code"] == "c" * 40
    assert [s["file"] for s in m["shots"]] == [f"{s.name}.png" for s in sc.SHOTS]
    assert m["viewport"] == {"width": sc.WIDTH, "scale": sc.SCALE, "color_scheme": "light"}
    assert m["shots"][1]["choice"] == {"event_id": 4}
    assert m["shots"][1]["collapsed"] == ["Table: the events known at t"]


# --------------------------------------------------------------------------- serving the app


def test_the_app_is_served_from_the_snapshot_file_on_the_loopback() -> None:
    cmd = sc.streamlit_command(8765)
    assert cmd[1:5] == ["-m", "streamlit", "run", "dashboard/streamlit_app.py"]
    assert cmd[cmd.index("--server.address") + 1] == "127.0.0.1"
    assert cmd[cmd.index("--server.port") + 1] == "8765"
    env = sc.streamlit_env(Path("/x/s.zip"), {"GRIDCAST_DASHBOARD_SOURCE": "api", "OTHER": "1"})
    assert env["GRIDCAST_DASHBOARD_SOURCE"] == "snapshot"
    assert env["GRIDCAST_DASHBOARD_SNAPSHOT"] == "/x/s.zip"
    assert env["OTHER"] == "1"


def test_the_public_apps_streamlit_settings_mirror_the_dashboard_image() -> None:
    """``.streamlit/config.toml`` (read by Community Cloud at the repository root) holds the
    dashboard image's STREAMLIT_* settings, value for value."""
    config = tomllib.loads((PROJECT_ROOT / ".streamlit" / "config.toml").read_text())
    dockerfile = (PROJECT_ROOT / "dashboard" / "Dockerfile").read_text()
    env = dict(re.findall(r"\b(STREAMLIT_[A-Z_]+)=(\S+)", dockerfile))
    assert env, "no STREAMLIT_* settings found in dashboard/Dockerfile"
    names = {
        "server": {
            "headless": "STREAMLIT_SERVER_HEADLESS",
            "fileWatcherType": "STREAMLIT_SERVER_FILE_WATCHER_TYPE",
        },
        "browser": {"gatherUsageStats": "STREAMLIT_BROWSER_GATHER_USAGE_STATS"},
        "client": {"toolbarMode": "STREAMLIT_CLIENT_TOOLBAR_MODE"},
    }
    flat = {name for section in names.values() for name in section.values()}
    assert flat == set(env), "a STREAMLIT_* setting of the image is not mirrored (or vice versa)"
    for section, options in names.items():
        assert set(config[section]) == set(options)
        for option, var in options.items():
            value = config[section][option]
            shown = str(value).lower() if isinstance(value, bool) else str(value)
            assert shown == env[var].rstrip("\\").strip(), f"{section}.{option}"


def test_playwright_is_for_development_only() -> None:
    requirements = (PROJECT_ROOT / "dashboard" / "requirements.txt").read_text().lower()
    assert "playwright" not in requirements
    pyproject = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text())
    assert any(d.startswith("playwright") for d in pyproject["dependency-groups"]["dev"])
    assert not any(d.startswith("playwright") for d in pyproject["project"]["dependencies"])


# --------------------------------------------------------------------------- the committed images


def test_the_committed_images_are_the_scripts() -> None:
    """``make dashboard-screenshots`` wrote every image with its manifest, from the recorded
    snapshot, at a clean commit, for exactly the script's shots."""
    m = json.loads((FIGURES / sc.MANIFEST).read_text())
    record = json.loads((PROJECT_ROOT / "dashboard" / "snapshot.json").read_text())
    assert m["snapshot"] == {"sha256": record["sha256"], "api_build": record["api_build"]}
    assert re.fullmatch(r"[0-9a-f]{40}", m["code"]), "run from a dirty or unknown checkout"
    assert [
        (s["file"], s["view"], s["window"], s["height"], s["collapsed"]) for s in m["shots"]
    ] == [(f"{s.name}.png", s.view, s.rule, s.height, list(s.collapse)) for s in sc.SHOTS]
    for s in m["shots"]:
        png = (FIGURES / s["file"]).read_bytes()
        assert png[:8] == b"\x89PNG\r\n\x1a\n"
        width = int.from_bytes(png[16:20], "big")
        height = int.from_bytes(png[20:24], "big")
        assert (width, height) == (sc.WIDTH * sc.SCALE, s["height"] * sc.SCALE)
