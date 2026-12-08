"""``gridcast report-m6``: ``reports/m6_dashboard.md`` from the stored verification runs
(m6_plan.md §3.1).

Every run of ``gridcast dashboard-verify`` (``<data root>/dashboard/verify_*.json``) is shown:
the first run's verdicts lead, and each later run is listed with the commits between it and
the run before (a rerun follows a change). The snapshot's size and request count come from
the committed record (``dashboard/snapshot.json``).

Tables only. Every number is read from those files, none typed by hand.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from gridcast.api.report import git_log, n, table, verdict
from gridcast.config import PROJECT_ROOT, AppConfig
from gridcast.dashboard import text

REPORT = PROJECT_ROOT / "reports" / "m6_dashboard.md"
CRITERIA = ("V1", "V2", "V3", "V4", "V5")
JUDGED = ("V1", "V3", "V4")
UNJUDGED = ("exceptions", "errors", "setup")
VIEW_TITLES = {
    text.FORECAST: "Forecast explorer",
    text.ANOMALIES: "Anomaly browser",
    text.EXPLAIN: "Forecast explanation",
    text.EVOLUTION: "Evolution and scorecard",
}
SETS = {"S": "S (the snapshot)", "L": "L (the live API)"}
PASS_IF = {
    "V1": "in S and L, every value handed to a chart or table equals the field of the API "
    "response it comes from, exactly (float equality on the parsed JSON; times after the "
    "stated UTC → NEM conversion); no drawn value lacks a source field",
    "V2": "every recorded response, parsed, equals the live API's response to the same "
    "request exactly; the API is the clean image of the export's commit; running S against "
    "the snapshot makes no request that the snapshot lacks",
    "V3": "in S and L, every §2.1 rule holds: nothing issued after t is drawn; actuals after "
    "t and `retrospective` evidence appear only in the labelled hindsight layer; an event "
    "whose first interval is after t is absent; an open event shows only its start; the "
    "scorecard carries its hindsight label",
    "V4": "in S and L, each view shows every §2.3 text that applies (exact text match), the "
    "split label wherever a forecast is drawn, and the licences",
    "V5": "against an unreachable API, the API restarted without model files, and answers "
    "404/422/500: no page shows a traceback or an exception's text; the stored views render "
    "when degraded, the explanation shows the API's reason, the app keeps running; a "
    "tampered snapshot is refused",
}


def load_runs(directory: Path) -> list[dict[str, Any]]:
    """Every stored verification run, oldest first."""
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in directory.glob("verify_*.json")]
    return sorted(runs, key=lambda r: r["started_at"])


def pct(values: Sequence[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=float), q))


def _failed(page: Mapping[str, Any], criterion: str) -> bool:
    counts = page["counts"]
    return counts.get(criterion, 0) > 0 or any(counts.get(k, 0) for k in UNJUDGED)


def _pages(run: Mapping[str, Any], set_name: str | None = None) -> list[dict[str, Any]]:
    return [p for p in run["pages"] if set_name is None or p["set"] == set_name]


def _sum(pages: Iterable[Mapping[str, Any]], key: str) -> int:
    return sum(int(p[key]) for p in pages)


def _unjudged(pages: Iterable[Mapping[str, Any]]) -> int:
    return sum(any(p["counts"].get(k, 0) for k in UNJUDGED) for p in pages)


# --------------------------------------------------------------------------- criteria


def criteria_rows(run: Mapping[str, Any]) -> list[list[str]]:
    pages = _pages(run)
    b = run["builds"]
    par = run["parity"]
    gate = run["gate"]
    v = run["verdicts"]
    failing = {c: sum(_failed(p, c) for p in pages) for c in JUDGED}
    states = f"{n(len(pages))} page states in S and L"
    unjudged = _unjudged(pages)
    not_judged = f"; {n(unjudged)} not judged (raised or showed an error)" if unjudged else ""
    v5 = run["v5"]
    body = {
        "V1": f"{states}: {n(_sum(pages, 'points'))} chart points and {n(_sum(pages, 'cells'))} "
        f"table cells compared, {n(failing['V1'])} states failing{not_judged}. Every lead's "
        f"explanation figure at the S moments: {n(b['builds'])} built, {n(b['points'])} bar "
        f"values compared, {n(b['problems'])} problems",
        "V2": f"{n(par['equal'])} of {n(par['requests'])} recorded responses equal the live "
        f"API's (status and parsed body); {n(par['mismatches'])} differ. The gate: "
        f"{len(gate['changed'])} API-image inputs changed since the export's commit "
        f"`{gate['export_commit'][:12]}`, "
        + ("all allowed" if gate["passed"] else "**not all allowed**")
        + f". S asked for {n(len(run['missing']))} requests the snapshot lacks",
        "V3": f"{states}, {n(failing['V3'])} failing{not_judged}; the explanation figure "
        f"builds' trace rules: {n(b['problems'])} problems",
        "V4": f"{states}, {n(failing['V4'])} failing{not_judged}",
        "V5": f"{sum(c['passed'] for c in v5)} of {len(v5)} cases pass"
        + ("" if run["api_restarts"].get("restored") else "; **the API was not restored**"),
    }
    return [[c, PASS_IF[c], f"{verdict(bool(v[c]))}: {body[c]}"] for c in CRITERIA]


# --------------------------------------------------------------------------- sections


def runs_section(runs: Sequence[Mapping[str, Any]], log: Callable[[str, str], list[str]]) -> str:
    rows = []
    prev: str | None = None
    for k, r in enumerate(runs, 1):
        sha = r["build"].get("git_sha") or "?"
        if prev is None:
            changes = "the first run"
        elif prev == sha:
            changes = "none (same commit)"
        else:
            commits = log(prev, sha)
            changes = (
                "<br>".join(f"`{c.split(' ', 1)[0]}` {c.split(' ', 1)[1]}" for c in commits)
                or f"`{prev[:7]}..{sha[:7]}`"
            )
        stable = "" if r.get("build_unchanged", True) else " (not ok on the same build after)"
        rows.append(
            [
                k,
                r["started_at"],
                f"`{sha[:12]}`{stable}",
                changes,
                *("pass" if r["verdicts"][c] else "**fail**" for c in CRITERIA),
            ]
        )
        prev = sha
    return table(
        ["Run", "Started (UTC)", "API image", "Changes since the run before", *CRITERIA], rows
    )


def judged_section(run: Mapping[str, Any]) -> str:
    rows = []
    for s, title in SETS.items():
        for view, vt in VIEW_TITLES.items():
            pages = [p for p in _pages(run, s) if p["view"] == view]
            if not pages:
                continue
            states: dict[str, int] = defaultdict(int)
            for p in pages:
                states["default" if p["state"] == "default" else p["state"].split("=")[0]] += 1
            kinds = ", ".join(f"{k} {n(v)}" for k, v in sorted(states.items()))
            rows.append(
                [
                    title,
                    vt,
                    f"{n(len(pages))} ({kinds})",
                    n(_sum(pages, "charts")),
                    n(_sum(pages, "points")),
                    n(_sum(pages, "tables")),
                    n(_sum(pages, "cells")),
                    *(n(sum(_failed(p, c) for p in pages)) for c in JUDGED),
                    n(_unjudged(pages)),
                ]
            )
    b = run["builds"]
    rows.append(
        [
            "S (no page run)",
            "Every lead's explanation figure",
            f"{n(b['builds'])} builds",
            n(b["builds"]),
            n(b["points"]),
            "—",
            "—",
            n(b["problems"]),
            n(b["problems"]),
            "—",
            "—",
        ]
    )
    return table(
        [
            "Set",
            "View",
            "Page states",
            "Charts",
            "Chart points",
            "Tables",
            "Table cells",
            "V1 failing",
            "V3 failing",
            "V4 failing",
            "Not judged",
        ],
        rows,
    )


def gate_section(run: Mapping[str, Any]) -> str:
    gate = run["gate"]
    lines = [
        f"The snapshot was exported from the clean API image of `{gate['export_commit'][:12]}`; "
        f"this run's API was the clean image of `{gate['head'][:12]}` (the checkout's HEAD). "
        "Every input of the API image that differs between the two commits:",
        "",
    ]
    if gate["changed"]:
        lines.append(
            table(
                ["File", "Allowed", "Why"],
                [
                    [f"`{c['path']}`", "yes" if c["allowed"] else "**no**", c["reason"]]
                    for c in gate["changed"]
                ],
            )
        )
    else:
        lines.append("None.")
    par = run["parity"]
    statuses = ", ".join(f"{k}: {n(v)}" for k, v in par["live_statuses"].items())
    lines += [
        "",
        f"**Parity:** {n(par['requests'])} recorded responses (the record lists "
        f"{n(run['record']['requests'])}), each requested from the live API: {n(par['equal'])} "
        f"equal, {n(par['mismatches'])} differ. Live statuses: {statuses}. Byte-identical "
        f"bodies (reported only): {n(par['raw_identical'])}. Took {par['seconds'] / 60:.1f} min.",
    ]
    for e in par["examples"]:
        lines.append(f"- `{e['key']}`: {e['difference']}")
    lines += [
        "",
        f"**Requests the snapshot lacks, asked for in S:** {n(len(run['missing']))}.",
    ]
    lines += [f"- `{k}`" for k in run["missing"][:20]]
    return "\n".join(lines)


def v5_section(run: Mapping[str, Any]) -> str:
    groups = {
        "unreachable": "Unreachable (a closed port)",
        "answers": "An error answer to the view's main request",
        "snapshot": "A tampered snapshot",
        "degraded": "The API without its model files",
    }
    rows = [
        [
            groups.get(c["group"], c["group"]),
            c["case"],
            "pass" if c["passed"] else "**fail**",
            "; ".join(c["details"]) or "—",
        ]
        for c in run["v5"]
    ]
    r = run["api_restarts"]
    down = r.get("degraded_health") or {}
    up = r.get("restored_health") or {}
    failing = ", ".join(down.get("failing") or []) or "none"
    return "\n".join(
        [
            table(["Group", "Case", "Result", "Details"], rows),
            "",
            f"Without the model files, `/health` was `{down.get('status')}` on "
            f"`{str(down.get('git_sha'))[:12]}` (failing: {failing}). "
            f"Restored, it was `{up.get('status')}` on `{str(up.get('git_sha'))[:12]}` "
            f"(dirty: {up.get('dirty')}).",
        ]
    )


def times_section(run: Mapping[str, Any]) -> str:
    rows = []
    for s, title in SETS.items():
        for view, vt in VIEW_TITLES.items():
            secs = [p["seconds"] for p in _pages(run, s) if p["view"] == view]
            if secs:
                rows.append(
                    [title, vt, n(len(secs)), f"{pct(secs, 50):.3f}", f"{pct(secs, 95):.3f}"]
                )
    lines = [
        "Page run times (`AppTest`, on the host, each state's run; responses cached across "
        "runs as in the app, so a state's time excludes requests already answered):",
        "",
        table(["Set", "View", "Runs", "p50 (s)", "p95 (s)"], rows),
        "",
        "API request times in L (the requests that reached the API, by the view asking; "
        "client-side, sequential):",
        "",
    ]
    by: dict[tuple[str, str], list[float]] = defaultdict(list)
    for t in run["request_times"]:
        by[(t["view"], t["path"])].append(t["seconds"] * 1000)
    rows = [
        [
            VIEW_TITLES.get(v, v),
            f"`{path}`",
            n(len(ms)),
            f"{pct(ms, 50):,.1f}",
            f"{pct(ms, 95):,.1f}",
        ]
        for (v, path), ms in sorted(by.items())
    ]
    lines.append(table(["View", "Request", "Requests", "p50 (ms)", "p95 (ms)"], rows))
    phases = ", ".join(f"{k} {v / 60:.1f} min" for k, v in run["phase_seconds"].items())
    lines += ["", f"Phases: {phases}."]
    return "\n".join(lines)


def problems_section(run: Mapping[str, Any]) -> str:
    lines = []
    for s in SETS:
        bad = [p for p in _pages(run, s) if any(_failed(p, c) for c in JUDGED)]
        for p in bad[:20]:
            for crit, ps in p["problems"].items():
                for x in ps:
                    lines.append(f"- {s} · {p['view']} · `{p['t']}` · {p['state']} · {crit}: {x}")
    lines += [f"- figure build: {x}" for x in run["builds"]["examples"]]
    return "\n".join(lines) if lines else "None."


def warnings_section(run: Mapping[str, Any]) -> str:
    """The warnings pages showed (reported only: a warning is the page saying what the API
    did not serve, e.g. no stored forecast to explain), and the choices not offered."""
    lines = []
    for s, title in SETS.items():
        shown = [(p, w) for p in _pages(run, s) for w in p["warnings"]]
        lines.append(f"- **{title}:** {n(len(shown))} warnings shown.")
        lines += [f"  - {p['view']} · `{p['t']}` · {p['state']}: {w}" for p, w in shown[:10]]
    moments = run["live_moments"]
    leads = sum(p["set"] == "L" and p["state"].startswith("lead=") for p in run["pages"])
    targets = sum(p["set"] == "L" and p["state"].startswith("target=") for p in run["pages"])
    lines.append(
        f"- **L's seeded choices:** {n(leads)} explanation leads and {n(targets)} evolution "
        f"targets at {len(moments)} moments. A moment whose page offers no choice (nothing to "
        "explain) is judged in its default state only."
    )
    return "\n".join(lines)


def reported_section(run: Mapping[str, Any], cfg: AppConfig) -> str:
    rec = run["record"]
    d = run["dashboard"]
    env = run["environment"]
    moments = run["live_moments"]
    return "\n".join(
        [
            f"- **The snapshot:** `{rec['url'].rsplit('/', 1)[1]}`, {rec['bytes'] / 1e6:.1f} MB, "
            f"{n(rec['requests'])} responses, exported {rec['exported_at']} from the API at "
            f"`{rec['api_build'][:12]}` (`dashboard/snapshot.json`).",
            f"- **The dashboard container:** `{d.get('url')}`, Streamlit health {d.get('health')}, "
            f"image `{str(d.get('revision'))[:12]}` (dirty: {d.get('dirty')}).",
            f"- **L's moments:** {len(moments)} drawn with seed {run['settings']['seed']}, from "
            f"{moments[0] if moments else '—'} to {moments[-1] if moments else '—'}.",
            f"- **Environment of the page runs:** Python {env['python']}, Streamlit "
            f"{env['streamlit']}, Plotly {env['plotly']}, httpx {env['httpx']}, "
            f"{env['platform']}.",
            "- **The public app's start time** is not measured: it is deployed after this step "
            "(§3.1).",
        ]
    )


DISCLOSURES = (
    "**How V2's API is pinned (question round 2026-12-03).** The API was the clean image of "
    "the checkout's HEAD (M5's rule). V2's \"the clean image of the export's commit\" is met by "
    "a gate: `dashboard-verify` refuses unless no input of the API image changed between the "
    "export's commit and HEAD, apart from `src/gridcast/dashboard/`, `src/gridcast/showcase/`, "
    "`src/gridcast/cli.py` and the `dashboard` section of `configs/base.yaml`. A unit test "
    "shows that the API's modules import none of them.",
    "**The pages ran on the host,** under `AppTest` in the project environment (the same "
    "pinned Streamlit as the dashboard image, by the requirements drift test). L reached the "
    "API container through the dashboard's `ApiSource`. The dashboard container itself was "
    "required to be healthy and the clean image of HEAD, but it served no judged page: its "
    "image holds only what the public app installs.",
    "**V1 for tables** is an independent oracle (`gridcast.showcase.tables`): it rebuilds each "
    "table from the response bodies with its own code and compares every cell.",
    "**A page that raised or showed an error was not judged,** so it counts as failing V1, V3 "
    "and V4.",
    "**The 500 answers come from a stub:** the API answers 500 only on a model fault or a "
    "failed E1 gate, which cannot be caused on demand. The 404 and 422 answers are the real "
    "API's, to a request it refuses put in place of the page's.",
    "**The tampered download** was served by a mock transport: the release is not published "
    "yet. A tampered local file went through the configured app.",
    "**The degraded API** was the same image restarted by `docker compose` without "
    "`docker-compose.models.yml`, then restored with it.",
    '**The "Warnings shown" section was added after the first run** (step 5b), to explain '
    "why L holds fewer seeded leads than moments. No verdict or number changed.",
    "**V3's property tests** (random *t*, off-grid minutes, split boundaries) are unit tests "
    "(`tests/unit/test_dashboard_asof.py`), run by `make test`, not by this command.",
)


def render(
    runs: Sequence[Mapping[str, Any]],
    cfg: AppConfig,
    log: Callable[[str, str], list[str]] = git_log,
) -> str:
    if not runs:
        raise ValueError("no verification run is stored: run make dashboard-verify first")
    first = runs[0]
    rows = criteria_rows(first)
    passed = sum(bool(first["verdicts"][c]) for c in CRITERIA)
    later = len(runs) - 1
    s_pages = _pages(first, "S")
    s_states = len(s_pages)
    s_moments = len({p["t"] for p in s_pages})
    s_windows = len({p["window"] for p in s_pages})
    l_states = len(_pages(first, "L"))
    lines = [
        "# M6: the dashboard (Victoria)",
        "",
        "Generated by `gridcast report-m6` from the stored verification runs "
        f"(`<data root>/{cfg.dashboard.snapshot.output_dir}/verify_*.json`, {len(runs)} stored) "
        "and the snapshot's record (`dashboard/snapshot.json`). The criteria were pre-registered "
        "in [`docs/plans/m6_plan.md`](../docs/plans/m6_plan.md) §3 before any dashboard code "
        "existed, and `gridcast dashboard-verify` judged them against the running API and "
        "dashboard containers and the exported snapshot.",
        "",
        "This is a software check, not a statistical holdout: reruns are allowed, and each is "
        "shown with the change before it (§3.1). Nothing is re-scored: the dashboard draws the "
        "API's values and computes none.",
        "",
        "**Judging sets** (§3): **S**, the snapshot as the public app reads it: each view at "
        f"each of the {n(s_moments)} issue times of the {s_windows} windows, the explanation "
        "also at one seeded lead per moment, and every evolution target at each window's last "
        f"moment ({n(s_states)} page states). **L**, {len(first['live_moments'])} moments drawn "
        "uniformly at minute resolution over the replay, against the live API: each view, plus "
        f"one seeded explanation lead and one seeded evolution target ({n(l_states)} page "
        "states). What is judged is what Streamlit would send to the browser (chart specs, "
        "table data, text), not pixels.",
        "",
        "## Verdicts (the first verification run)",
        "",
        table(["#", "Pass if", "Result"], rows),
        "",
        f"**{passed} of {len(CRITERIA)} criteria pass** on the first verification run "
        f"({first['started_at']}, API image `{str(first['build'].get('git_sha'))[:12]}`)"
        + (f"; {later} later run(s) are listed below." if later else ".")
        + (
            ""
            if first.get("build_unchanged", True)
            else " **The API was not ok on the same build after the run.**"
        ),
        "",
        "## Verification runs",
        "",
        runs_section(runs, log),
        "",
        "## What was judged (the first run)",
        "",
        judged_section(first),
        "",
        "## Snapshot parity and the API's code (V2, the first run)",
        "",
        gate_section(first),
        "",
        "## Failure behaviour (V5, the first run)",
        "",
        v5_section(first),
        "",
        "## Problems found (the first run)",
        "",
        problems_section(first),
        "",
        "## Speed (reported only, the first run)",
        "",
        times_section(first),
        "",
        "## Warnings shown (reported only, the first run)",
        "",
        warnings_section(first),
        "",
        "## Reported only",
        "",
        reported_section(first, cfg),
        "",
        "## Disclosures",
        "",
        *[f"- {d}" for d in DISCLOSURES],
        "",
    ]
    return "\n".join(lines)


def write_report(cfg: AppConfig, path: Path = REPORT) -> Path:
    runs = load_runs(cfg.data_path(cfg.dashboard.snapshot.output_dir))
    path.write_text(render(runs, cfg), encoding="utf-8")
    return path
