"""A check of the deployed public app (m6_plan.md §4, step 6's follow-up; question round
2026-12-10): ``gridcast dashboard-check-public`` / ``make dashboard-check-public``.

Reported only: nothing here is a pre-registered criterion, and no number is judged against
a threshold. One visit, from a fresh headless Chrome, writes
``reports/figures/m6_public_app.json`` with:

* **the file the app can have loaded.** The app opens only the file whose SHA-256
  ``dashboard/snapshot.json`` records (:func:`gridcast.dashboard.snapshot.download` refuses
  any other), so a page that draws is reading that file. GitHub's own digest of the release
  asset is recorded beside it.
* **whether this visit made the app download it**, from the asset's download count on
  GitHub before and after the visit. GitHub shows a download minutes late: on 2026-12-09 a
  direct download took 5-10 minutes to show, and the first check's 3-minute wait saw no
  change. So the check waits up to 20 minutes. Another visitor in that time would raise
  the count too.
* **how long the visitor waited:** until Community Cloud's health check answered, until the
  first page had drawn its charts (on a fresh start, that includes the download and the hash
  check), and for each of the four pages after it.
* **what the pages showed:** the opening moment and window, the sidebar's snapshot note,
  the number of charts, and any error, warning or exception.

The intended run follows a "Reboot app" with no visit in between, so the first page pays the
download. It is a restart, not a wake from sleep: a sleeping app first shows a page that
asks the visitor to wake it, which this check does not click.
"""

from __future__ import annotations

import datetime as dt
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from urllib.parse import parse_qs, urlsplit

import httpx

from gridcast.dashboard.snapshot import SnapshotRecord
from gridcast.dashboard.times import UTC, iso_utc
from gridcast.showcase.screenshots import CHART, PROBLEMS, RUNNING, SETTLE_MS

PUBLIC_APP = "https://gridcast-au.streamlit.app"
INNER = "/~/+/"  # Community Cloud serves the app itself here, inside its own frame page
RECORD = "m6_public_app.json"
PAGES = (
    ("Forecast explorer", ""),
    ("Anomaly browser", "anomalies"),
    ("Forecast explanation", "explain"),
    ("Evolution and scorecard", "evolution"),
)
WIDTH, HEIGHT = 1440, 1000  # CSS pixels
PAGE_TIMEOUT_MS = 600_000  # a cold first page downloads the snapshot
GITHUB_API = "https://api.github.com"
COUNT_POLL_S = 60.0  # GitHub's download count lags the download by minutes
COUNT_WAIT_S = 1200.0
RELEASE_URL = re.compile(
    r"^https://github\.com/(?P<owner>[^/]+)/(?P<repo>[^/]+)/releases/download/"
    r"(?P<tag>[^/]+)/(?P<name>[^/]+)$"
)


class CheckError(RuntimeError):
    """The check could not run (not a finding about the app)."""


@dataclass(frozen=True)
class ReleaseAsset:
    """The release file ``dashboard/snapshot.json`` points to."""

    owner: str
    repo: str
    tag: str
    name: str

    @classmethod
    def from_url(cls, url: str) -> ReleaseAsset:
        m = RELEASE_URL.match(url)
        if m is None:
            raise CheckError(f"not a GitHub release download URL: {url!r}")
        return cls(m["owner"], m["repo"], m["tag"], m["name"])


def asset_state(client: httpx.Client, asset: ReleaseAsset) -> dict[str, Any]:
    """The asset's download count, size and digest, as GitHub reports them now."""
    r = client.get(f"{GITHUB_API}/repos/{asset.owner}/{asset.repo}/releases/tags/{asset.tag}")
    if r.status_code != 200:
        raise CheckError(f"GitHub answered {r.status_code} for release {asset.tag}")
    for a in r.json().get("assets", []):
        if a.get("name") == asset.name:
            return {
                "download_count": int(a["download_count"]),
                "size": int(a["size"]),
                "digest": a.get("digest"),
            }
    raise CheckError(f"release {asset.tag} has no asset {asset.name}")


def branch_head(client: httpx.Client, asset: ReleaseAsset, branch: str = "main") -> str:
    """The commit at the head of ``branch`` on GitHub (Community Cloud deploys it)."""
    r = client.get(f"{GITHUB_API}/repos/{asset.owner}/{asset.repo}/commits/{branch}")
    if r.status_code != 200:
        raise CheckError(f"GitHub answered {r.status_code} for branch {branch}")
    return str(r.json()["sha"])


def wait_healthy(client: httpx.Client, base: str, timeout_s: float = 600.0) -> float:
    """Seconds until the app's health check answers ``ok``."""
    start = time.monotonic()
    while time.monotonic() - start < timeout_s:
        try:
            r = client.get(f"{base}{INNER}_stcore/health")
            if r.status_code == 200 and r.text.strip() == "ok":
                return round(time.monotonic() - start, 1)
        except httpx.TransportError:
            pass
        time.sleep(2.0)
    raise CheckError(f"{base} did not answer its health check within {timeout_s:.0f} s")


def count_after(
    read: Callable[[], int],
    before: int,
    wait_s: float = COUNT_WAIT_S,
    poll_s: float = COUNT_POLL_S,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[int, float]:
    """The download count after the visit, read until it rises above ``before`` or
    ``wait_s`` has passed (GitHub's count can lag), with the seconds waited."""
    waited = 0.0
    while True:
        now = read()
        if now > before or waited >= wait_s:
            return now, waited
        sleep(poll_s)
        waited += poll_s


def sidebar_facts(sidebar: str) -> dict[str, str | None]:
    """The opening window, moment and snapshot note, from the sidebar's text."""

    def line(prefix: str) -> str | None:
        return next((s for s in sidebar.splitlines() if s.startswith(prefix)), None)

    return {
        "window": line("Window "),
        "t_nem": line("t = "),
        "snapshot_note": line("Public snapshot:"),
    }


def _settle(page: Any) -> None:
    page.wait_for_timeout(300)
    page.wait_for_selector(RUNNING, state="detached", timeout=PAGE_TIMEOUT_MS)
    page.wait_for_selector(CHART, timeout=PAGE_TIMEOUT_MS)
    page.wait_for_timeout(SETTLE_MS)


def _problems(page: Any) -> list[str]:
    found = []
    for sel in PROBLEMS:
        loc = page.locator(sel)
        found += [loc.nth(i).inner_text() for i in range(loc.count())]
    return found


def visit(base: str, progress: Callable[[str], None] = print) -> dict[str, Any]:
    """Open the app as a new visitor (no ``t``), then each page from the sidebar."""
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        try:
            page = browser.new_page(viewport={"width": WIDTH, "height": HEIGHT})
            start = time.monotonic()
            page.goto(base + INNER, timeout=PAGE_TIMEOUT_MS)
            _settle(page)
            first = round(time.monotonic() - start, 1)
            progress(f"first page drawn after {first} s")
            sidebar = page.locator('[data-testid="stSidebar"]').inner_text()
            opened = {"url": page.url, "t": parse_qs(urlsplit(page.url).query).get("t", [None])[0]}
            pages = []
            for title, path in PAGES:
                t0 = time.monotonic()
                page.locator('[data-testid="stSidebarNav"]').get_by_text(title, exact=True).click()
                _settle(page)
                seconds = round(time.monotonic() - t0, 1)
                pages.append(
                    {
                        "title": title,
                        "path": urlsplit(page.url).path,
                        "expected_path": INNER + path,
                        "seconds": seconds,
                        "charts": page.locator(CHART).count(),
                        "problems": _problems(page),
                    }
                )
                progress(f"{title}: {seconds} s")
        finally:
            browser.close()
    return {"first_page_s": first, "opened": opened, "sidebar": sidebar, "pages": pages}


def build_record(
    *,
    record: SnapshotRecord,
    before: Mapping[str, Any],
    after_count: int,
    after_wait_s: float,
    head: str,
    health_s: float,
    seen: Mapping[str, Any],
    code: str | None,
    checked_at: dt.datetime,
    app: str = PUBLIC_APP,
) -> dict[str, Any]:
    """The JSON the check writes."""
    facts = sidebar_facts(seen["sidebar"])
    pages: Sequence[Mapping[str, Any]] = seen["pages"]
    digest = before.get("digest")
    return {
        "generated_by": "gridcast dashboard-check-public",
        "reported_only": True,
        "code": code,
        "checked_at": iso_utc(checked_at),
        "app": app,
        "main_head": head,
        "snapshot": {
            "url": record.url,
            "sha256_required": record.sha256,
            "bytes": record.bytes,
            "github_digest": digest,
            "github_size": before.get("size"),
            "github_digest_equal": digest == f"sha256:{record.sha256}",
        },
        "download_count": {
            "before": before["download_count"],
            "after": after_count,
            "after_wait_s": after_wait_s,
            "rose": after_count > before["download_count"],
        },
        "seconds": {"health": health_s, "first_page": seen["first_page_s"]},
        "opened": {**seen["opened"], "window": facts["window"], "t_nem": facts["t_nem"]},
        "snapshot_note": facts["snapshot_note"],
        "snapshot_note_names_export": bool(
            facts["snapshot_note"] and record.api_build[:12] in facts["snapshot_note"]
        ),
        "pages": [dict(p) for p in pages],
        "problems": sum(len(p["problems"]) for p in pages),
        "pages_without_charts": [p["title"] for p in pages if p["charts"] == 0],
        "pages_off_path": [p["title"] for p in pages if p["path"] != p["expected_path"]],
    }


def findings(rec: Mapping[str, Any]) -> list[str]:
    """What in the record would need a look (the check exits non-zero on any)."""
    out = []
    if not rec["snapshot"]["github_digest_equal"]:
        out.append("GitHub's digest of the release asset is not the recorded SHA-256")
    if rec["problems"]:
        out.append(f"{rec['problems']} error/warning/exception element(s) on the pages")
    if rec["pages_without_charts"]:
        out.append(f"pages without charts: {', '.join(rec['pages_without_charts'])}")
    if rec["pages_off_path"]:
        out.append(f"pages at an unexpected path: {', '.join(rec['pages_off_path'])}")
    if not rec["snapshot_note_names_export"]:
        out.append("the sidebar's snapshot note does not name the export's API commit")
    return out


def run(
    record: SnapshotRecord,
    code: str | None,
    app: str = PUBLIC_APP,
    client: httpx.Client | None = None,
    progress: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Visit the deployed app once and return the record (the caller writes it)."""
    asset = ReleaseAsset.from_url(record.url)
    own = client is None
    http = client or httpx.Client(timeout=30.0, headers={"Accept": "application/vnd.github+json"})
    try:
        head = branch_head(http, asset)
        before = asset_state(http, asset)
        progress(f"main at {head[:12]}; {asset.name} downloaded {before['download_count']} times")
        checked_at = dt.datetime.now(UTC)
        health_s = wait_healthy(http, app)
        progress(f"health check ok after {health_s} s")
        seen = visit(app, progress)
        after_count, waited = count_after(
            lambda: int(asset_state(http, asset)["download_count"]), before["download_count"]
        )
        progress(f"download count after the visit: {after_count} (waited {waited:.0f} s)")
    finally:
        if own:
            http.close()
    return build_record(
        record=record,
        before=before,
        after_count=after_count,
        after_wait_s=waited,
        head=head,
        health_s=health_s,
        seen=seen,
        code=code,
        checked_at=checked_at,
        app=app,
    )
