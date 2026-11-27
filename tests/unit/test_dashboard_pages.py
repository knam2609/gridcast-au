"""The four pages under ``AppTest`` on a synthetic API (m6_plan.md §4, step 2).

* Every view, at development and holdout moments (off the issue grid, at the split boundary
  and at the end of the replay), with the hindsight layer on and off, passes the checks of
  V1 (fidelity), V3 (no hindsight) and V4 (disclosures) in ``gridcast.showcase.checks``.
* Controls show the checks have teeth: a rounded value, a point after *t* drawn as known,
  hindsight with the layer off, an open event's tier, a missing disclosure or licence are
  each caught.
* V5 on synthetic failures: an unreachable API, a degraded explanation (503), 404/422/500
  answers, a request missing from a snapshot, and a bug in a page show a message and never
  a traceback or an exception's text.
"""

from __future__ import annotations

import copy
import datetime as dt
import socket
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

from gridcast.dashboard import app, figures, text
from gridcast.dashboard.asof import Grid, issue_time_at
from gridcast.dashboard.settings import MERGE_GAP
from gridcast.dashboard.source import (
    ApiSource,
    Archive,
    RecordingSource,
    SnapshotSource,
    Source,
    write_snapshot,
)
from gridcast.dashboard.times import iso_utc
from gridcast.showcase import checks
from tests.dashboard_fixtures import (
    HOLDOUT_START,
    LAST_ISSUE,
    NULL_LEADS,
    T_DEV,
    T_HOLD,
    SyntheticApi,
)

MIN = dt.timedelta(minutes=1)
GRID = Grid.from_meta(SyntheticApi().meta())
VIEWS = list(app.PAGES)
MOMENTS = {
    "dev": T_DEV,
    "holdout": T_HOLD,
    "boundary": HOLDOUT_START - MIN,
    "holdout_start": HOLDOUT_START,
    "end": LAST_ISSUE + 29 * MIN,
}


@pytest.fixture(autouse=True)
def _restore_archive() -> Iterator[None]:
    yield
    app.use_archive(None)


def _script(view: str) -> None:
    from gridcast.dashboard import app

    app.run_page(view)


def _run(
    view: str,
    t: dt.datetime | str,
    hindsight: bool = True,
    source: Source | None = None,
) -> tuple[AppTest, checks.PageRun]:
    rec = RecordingSource(source if source is not None else SyntheticApi())
    app.use_archive(Archive(rec))
    at = AppTest.from_function(_script, args=(view,), default_timeout=30)
    at.query_params["t"] = t if isinstance(t, str) else iso_utc(t)
    at.session_state["hindsight"] = hindsight
    at.run()
    moment = at.session_state.get("t", T_DEV)
    return at, checks.collect(at, view, moment, hindsight, rec.replies)


def _texts(at: AppTest) -> str:
    parts = []
    for block in (at.main, at.sidebar):
        for kind in ("markdown", "caption", "info", "warning", "error", "title", "subheader"):
            parts.extend(str(e.value) for e in getattr(block, kind))
    return "\n".join(parts)


# --------------------------------------------------------------------------- every view passes


@pytest.mark.parametrize("hindsight", [True, False])
@pytest.mark.parametrize("moment", list(MOMENTS))
@pytest.mark.parametrize("view", VIEWS)
def test_every_view_passes_v1_v3_v4(view: str, moment: str, hindsight: bool) -> None:
    at, run = _run(view, MOMENTS[moment], hindsight)
    assert not at.exception
    assert run.charts, "every view draws a chart"
    problems = checks.failures(checks.judge(run, GRID, MERGE_GAP))
    assert not problems, problems
    assert text.UNEXPECTED not in _texts(at)


# --------------------------------------------------------------------------- what each view shows


def test_the_forecast_explorer_draws_the_latest_forecast_and_both_layers() -> None:
    at, run = _run(text.FORECAST, T_DEV)
    demand, _price = run.charts
    names = [tr["name"] for tr in demand["data"]]
    assert names[-2:] == [text.ACTUAL_KNOWN, text.ACTUAL_LATER]
    assert "development split" in demand["layout"]["title"]["text"]
    assert f"Leads without a stored forecast: {NULL_LEADS[0]}, {NULL_LEADS[1]}" in _texts(at)
    issued = issue_time_at(T_DEV, GRID)
    assert any(f"issued **{text.nem_text(issued)}**" in m for m in run.texts)
    assert set(run.tables) == {"demand_table", "price_table"}
    assert list(run.tables["demand_table"]["point_mw"].isna().to_numpy().nonzero()[0] + 1) == list(
        NULL_LEADS
    )


def test_hindsight_off_draws_only_what_was_known() -> None:
    _, run = _run(text.FORECAST, T_DEV, hindsight=False)
    for spec in run.charts:
        assert all(tr["meta"]["layer"] == "known" for tr in spec["data"])


def test_the_dev_disclosure_shows_only_for_a_development_forecast() -> None:
    twice = "Development forecasts were looked at twice (synthetic)."
    at, _ = _run(text.FORECAST, T_DEV)
    assert twice in _texts(at)
    at, _ = _run(text.FORECAST, T_HOLD)
    assert twice not in _texts(at)


def test_dollar_signs_are_escaped_in_markdown_but_kept_in_the_text() -> None:
    _at, run = _run(text.FORECAST, T_DEV)
    shown = [m for m in run.texts if "$300" in checks.unescape(m)]
    assert shown and all(r"\$300" in m for m in shown)


def test_after_the_price_baselines_end_the_demand_forecast_still_shows() -> None:
    at, run = _run(text.FORECAST, LAST_ISSUE)
    assert len(run.charts) == 1
    assert any(w.value.startswith("Price baselines: nothing issued at") for w in at.warning)


def test_the_explanation_opens_on_the_forecasts_peak() -> None:
    at, run = _run(text.EXPLAIN, T_DEV)
    body = run.bodies[next(k for k in run.bodies if k.startswith("/v1/forecasts/demand/explain"))]
    peak = max(body["leads"], key=lambda x: (x["forecast_mw"], -x["lead"]))["lead"]
    assert at.selectbox[0].value == peak
    assert run.charts[0]["layout"]["title"]["text"].endswith(f"lead {peak}")


def test_peak_lead_ties_go_to_the_earlier_lead() -> None:
    body = {
        "leads": [
            {"lead": 3, "forecast_mw": 7.0},
            {"lead": 1, "forecast_mw": 7.0},
            {"lead": 2, "forecast_mw": 6.0},
        ]
    }
    assert figures.peak_lead(body) == 1
    assert figures.peak_lead({"leads": []}) is None


def test_choosing_another_lead_redraws_the_explanation() -> None:
    at, _ = _run(text.EXPLAIN, T_DEV)
    at.selectbox[0].set_value(12).run()
    assert not at.exception
    assert any("lead 12" in c.proto.spec for c in at.get("plotly_chart"))


def test_the_evolution_opens_on_the_next_half_hour() -> None:
    at, run = _run(text.EVOLUTION, T_DEV)
    issued = issue_time_at(T_DEV, GRID)
    assert at.selectbox[0].value == issued + dt.timedelta(minutes=30)
    point = next(tr for tr in run.charts[0]["data"] if tr["meta"]["role"] == "evolution_point")
    assert len(point["x"]) == 48  # issued T − 24 h + 30 min … the forecast shown
    star = run.charts[0]["data"][-1]
    assert star["meta"]["layer"] == "hindsight" and "hindsight" in star["name"]
    assert text.NOTE_SCORECARD in run.texts
    assert list(run.tables["scorecard"]["metric"]) == ["mae", "bias", "mae", "bias", "mae", "bias"]


def test_the_anomaly_browser_hides_what_is_not_known_at_t() -> None:
    at, run = _run(text.ANOMALIES, T_DEV)
    table = run.tables["events_table"]
    assert list(table["state"]) == ["open", "closed", "closed"]  # latest first
    assert table["tier"].isna().tolist() == [True, False, False]
    assert 5 not in set(table["event"].dropna())  # starts after t
    assert 1 not in set(table["event"].dropna())  # outside the 30-day window
    assert at.selectbox[1].value == 3  # the latest closed event
    keys = set(run.tables)
    assert {"evidence_known_values", "evidence_hindsight_weather"} <= keys
    assert not any(k.startswith("/v1/anomalies/4") for k in run.bodies)  # open: not fetched


def test_filters_keep_an_open_event_whose_tier_is_unknown() -> None:
    at, _ = _run(text.ANOMALIES, T_DEV)
    at.multiselect[0].set_value(["notable"]).run()
    run = checks.collect(at, text.ANOMALIES, T_DEV, True, {})
    assert list(run.tables["events_table"]["state"]) == ["open", "closed"]
    assert list(run.tables["events_table"]["event"].dropna()) == [3]


def test_with_hindsight_off_retrospective_evidence_is_hidden_and_counted() -> None:
    at, run = _run(text.ANOMALIES, T_DEV, hindsight=False)
    assert not any(k.startswith("evidence_hindsight_") for k in run.tables)
    assert "2 retrospective evidence items are hidden (hindsight is off)." in _texts(at)


# --------------------------------------------------------------------------- the moment


def test_an_off_grid_moment_shows_the_latest_issue_time_and_is_linked() -> None:
    at, _ = _run(text.FORECAST, "2024-02-13T13:47:00+10:00")
    assert at.session_state["t"] == T_DEV
    assert at.query_params["t"] == ["2024-02-13T03:47:00Z"] or at.query_params["t"] == (
        "2024-02-13T03:47:00Z"
    )


@pytest.mark.parametrize(
    ("raw", "note"), [("noon", "not a time with an offset"), ("2030-01-01T00:00Z", "outside")]
)
def test_a_bad_link_moment_is_noted(raw: str, note: str) -> None:
    at, _ = _run(text.FORECAST, raw)
    assert not at.exception
    assert any(note in w.value for w in at.sidebar.warning)
    assert GRID.contains(at.session_state["t"])


def test_the_step_buttons_move_by_issue_times_and_days() -> None:
    at, _ = _run(text.FORECAST, T_DEV)
    at.button(key="step_issue_1").click().run()
    assert at.session_state["t"] == dt.datetime(2024, 2, 13, 4, 0, tzinfo=dt.UTC)
    at.button(key="step_issue_-1").click().run()
    assert at.session_state["t"] == dt.datetime(2024, 2, 13, 3, 30, tzinfo=dt.UTC)
    at.button(key="step_day_1").click().run()
    assert at.session_state["t"] == dt.datetime(2024, 2, 14, 3, 30, tzinfo=dt.UTC)
    assert at.date_input(key="w_date").value == dt.date(2024, 2, 14)
    assert not at.exception


def test_the_date_and_time_widgets_set_the_moment() -> None:
    at, _ = _run(text.FORECAST, T_DEV)
    at.time_input(key="w_time").set_value(dt.time(9, 5)).run()
    assert at.session_state["t"] == dt.datetime(2024, 2, 12, 23, 5, tzinfo=dt.UTC)
    at.date_input(key="w_date").set_value(dt.date(2025, 1, 2)).run()
    assert at.session_state["t"] == dt.datetime(2025, 1, 1, 23, 5, tzinfo=dt.UTC)
    assert not at.exception


# --------------------------------------------------------------------------- controls


def _first(run: checks.PageRun, role: str) -> dict[str, Any]:
    return next(tr for spec in run.charts for tr in spec["data"] if tr["meta"]["role"] == role)


def test_v1_catches_a_rounded_or_unsourced_value() -> None:
    _, run = _run(text.FORECAST, T_DEV)
    bad = copy.deepcopy(run)
    point = _first(bad, "point")
    point["y"][0] = round(point["y"][0], 1)
    assert any("is not the source's" in p for p in checks.fidelity(bad))
    bad = copy.deepcopy(run)
    del _first(bad, "point")["meta"]
    assert any("no source" in p for p in checks.fidelity(bad))
    bad = copy.deepcopy(run)
    _first(bad, "point")["x"][3] = "1999-01-01 00:00:00"
    assert any("is not a source value" in p for p in checks.fidelity(bad))


def test_v3_catches_a_known_point_after_t_and_hindsight_when_off() -> None:
    _, run = _run(text.FORECAST, T_DEV)
    bad = copy.deepcopy(run)
    known = _first(bad, "actual_demand_mw")
    later = next(tr for tr in bad.charts[0]["data"] if tr["meta"]["layer"] == "hindsight")
    known["x"].append(later["x"][0])
    assert any("after t" in p for p in checks.no_hindsight(bad, GRID, MERGE_GAP))
    bad = copy.deepcopy(run)
    bad.hindsight = False
    assert any("layer off" in p for p in checks.no_hindsight(bad, GRID, MERGE_GAP))


def test_v3_catches_an_open_event_shown_with_its_tier() -> None:
    _, run = _run(text.ANOMALIES, T_DEV)
    bad = copy.deepcopy(run)
    bad.tables["events_table"].loc[0, "tier"] = "severe"
    assert any("an open event" in p for p in checks.no_hindsight(bad, GRID, MERGE_GAP))
    bad = copy.deepcopy(run)
    _first(bad, "events_open")["meta"]["role"] = "events_severe"
    assert any("is ['open'] at t" in p for p in checks.no_hindsight(bad, GRID, MERGE_GAP))


def test_v4_catches_a_missing_disclosure_label_or_licence() -> None:
    _, run = _run(text.FORECAST, T_DEV)
    bad = copy.deepcopy(run)
    bad.texts = [x for x in bad.texts if "archive, not a live" not in x]
    assert any("missing disclosure" in p for p in checks.disclosures(bad, GRID))
    bad = copy.deepcopy(run)
    bad.texts = [x for x in bad.texts if "Development split" not in x]
    assert any("missing split label" in p for p in checks.disclosures(bad, GRID))
    bad = copy.deepcopy(run)
    bad.sidebar = bad.sidebar[:-1]
    assert any("missing licence" in p for p in checks.disclosures(bad, GRID))


# --------------------------------------------------------------------------- V5: failures


def _closed_port() -> str:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return f"http://127.0.0.1:{s.getsockname()[1]}"


@pytest.mark.parametrize("view", VIEWS)
def test_an_unreachable_api_is_named_without_a_traceback(view: str) -> None:
    url = _closed_port()
    at, _ = _run(view, T_DEV, source=ApiSource(url, timeout_s=2))
    assert not at.exception
    assert [e.value for e in at.error] == [f"The API at {url} did not answer (could not connect)."]
    assert "Traceback" not in _texts(at) and "Errno" not in _texts(at)


def test_a_degraded_api_still_draws_the_stored_views() -> None:
    reason = "the feature context or the model files are unavailable"
    faults = {"/v1/forecasts/demand/explain": (503, {"detail": reason})}
    at, _ = _run(text.EXPLAIN, T_DEV, source=SyntheticApi(faults))
    assert not at.exception
    assert [w.value for w in at.warning] == [f"Explanation: {reason}"]
    at, run = _run(text.FORECAST, T_DEV, source=SyntheticApi(faults))
    assert len(run.charts) == 2 and not at.warning


@pytest.mark.parametrize("status", [404, 422, 500])
def test_an_error_answer_shows_the_apis_detail_and_the_page_goes_on(status: int) -> None:
    faults = {"/v1/forecasts/demand": (status, {"detail": f"demand says {status}"})}
    at, run = _run(text.FORECAST, T_DEV, source=SyntheticApi(faults))
    assert not at.exception
    assert f"Demand forecast: demand says {status}" in [w.value for w in at.warning]
    assert len(run.charts) == 1  # the price baselines


def test_an_unavailable_meta_stops_with_its_detail() -> None:
    faults = {"/v1/meta": (503, {"detail": "database unavailable"})}
    at, _ = _run(text.FORECAST, T_DEV, source=SyntheticApi(faults))
    assert not at.exception
    assert [e.value for e in at.error] == ["database unavailable"]


def test_a_bug_in_a_page_shows_a_fixed_message(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("secret internals")

    monkeypatch.setattr(figures, "demand_figure", broken)
    at, _ = _run(text.FORECAST, T_DEV)
    assert not at.exception
    assert [e.value for e in at.error] == [text.UNEXPECTED]
    assert "secret" not in _texts(at)


def test_a_request_missing_from_a_snapshot_says_so(tmp_path: Path) -> None:
    rec = RecordingSource(SyntheticApi())
    app.use_archive(Archive(rec))
    at = AppTest.from_function(_script, args=(text.FORECAST,), default_timeout=30)
    at.query_params["t"] = iso_utc(T_DEV)
    at.run()
    path = tmp_path / "snap.zip"
    write_snapshot(path, rec.replies, {})
    snap = SnapshotSource(path)
    at, run = _run(text.FORECAST, T_DEV, source=snap)  # recorded: all there
    assert not at.exception and len(run.charts) == 2
    at, _ = _run(text.EXPLAIN, T_DEV, source=snap)  # never recorded
    assert not at.exception
    assert next(e.value for e in at.error).startswith("Not in the public snapshot: ")
