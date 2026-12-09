"""The check of the deployed public app (``gridcast.showcase.public``).

What can be checked without the network or a browser: the release URL's parts, GitHub's
answers read through a mock transport, the wait for GitHub's download count, the sidebar's
facts, the record and its findings, and that a committed record is the command's, from a
clean commit, for the recorded snapshot."""

from __future__ import annotations

import datetime as dt
import json
from typing import Any

import httpx
import pytest

from gridcast.config import PROJECT_ROOT
from gridcast.dashboard.snapshot import SnapshotRecord
from gridcast.dashboard.times import UTC
from gridcast.showcase import public as pc

RECORD = SnapshotRecord.load(PROJECT_ROOT / "dashboard" / "snapshot.json")
ASSET = pc.ReleaseAsset.from_url(RECORD.url)
SIDEBAR = "\n\n".join(
    [
        "Forecast explorer",
        "GridCast-AU",
        "Snapshot window",
        "Window 4 of 8: Holdout · median-error day · Sat 11 Apr 2026.",
        "t = 00:00 Sat 11 Apr 2026 NEM",
        "Hindsight layer",
        f"Public snapshot: 8 two-day windows … Recorded from the API at commit "
        f"{RECORD.api_build[:12]} on 30 Nov 2026 14:59 UTC (4,611 responses).",
    ]
)


def _release(count: int = 4, name: str | None = None, digest: str | None = None) -> dict:
    return {
        "tag_name": ASSET.tag,
        "assets": [
            {
                "name": name or ASSET.name,
                "download_count": count,
                "size": RECORD.bytes,
                "digest": digest or f"sha256:{RECORD.sha256}",
            }
        ],
    }


def _client(handler: Any) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def _page(title: str, path: str, **kw: Any) -> dict[str, Any]:
    return {
        "title": title,
        "path": pc.INNER + path,
        "expected_path": pc.INNER + path,
        "seconds": 1.9,
        "charts": 3,
        "problems": [],
        **kw,
    }


def _seen(**kw: Any) -> dict[str, Any]:
    pages = [_page(title, path) for title, path in pc.PAGES]
    return {
        "first_page_s": 6.2,
        "opened": {"url": pc.PUBLIC_APP + pc.INNER + "?t=2026-04-10T14%3A00%3A00Z", "t": "x"},
        "sidebar": SIDEBAR,
        "pages": pages,
        **kw,
    }


def _record(seen: dict[str, Any] | None = None, digest: str | None = None) -> dict[str, Any]:
    return pc.build_record(
        record=RECORD,
        before={
            "download_count": 4,
            "size": RECORD.bytes,
            "digest": digest or f"sha256:{RECORD.sha256}",
        },
        after_count=5,
        after_wait_s=15.0,
        head="f" * 40,
        health_s=0.5,
        seen=seen or _seen(),
        code="a" * 40,
        checked_at=dt.datetime(2026, 12, 10, 1, 0, tzinfo=UTC),
    )


def test_the_release_url_names_the_repository_tag_and_file() -> None:
    assert (ASSET.owner, ASSET.repo, ASSET.tag) == ("knam2609", "gridcast-au", "m6-snapshot")
    assert ASSET.name == f"gridcast-snapshot-{RECORD.sha256[:12]}.zip"
    with pytest.raises(pc.CheckError):
        pc.ReleaseAsset.from_url("https://example.com/snapshot.zip")


def test_asset_state_reads_the_named_asset() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == f"/repos/knam2609/gridcast-au/releases/tags/{ASSET.tag}"
        return httpx.Response(200, json=_release(count=7))

    with _client(handler) as client:
        state = pc.asset_state(client, ASSET)
    assert state == {
        "download_count": 7,
        "size": RECORD.bytes,
        "digest": f"sha256:{RECORD.sha256}",
    }


@pytest.mark.parametrize(
    "response",
    [httpx.Response(404, json={}), httpx.Response(200, json=_release(name="other.zip"))],
)
def test_asset_state_refuses_a_missing_release_or_asset(response: httpx.Response) -> None:
    with _client(lambda _: response) as client, pytest.raises(pc.CheckError):
        pc.asset_state(client, ASSET)


def test_branch_head_reads_the_commit() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/repos/knam2609/gridcast-au/commits/main"
        return httpx.Response(200, json={"sha": "b" * 40})

    with _client(handler) as client:
        assert pc.branch_head(client, ASSET) == "b" * 40


def test_count_after_waits_for_github_to_count_the_download() -> None:
    counts = iter([4, 4, 5])
    slept: list[float] = []
    poll = pc.COUNT_POLL_S
    assert pc.count_after(lambda: next(counts), 4, sleep=slept.append) == (5, 2 * poll)
    assert slept == [poll, poll]


def test_count_after_gives_up_after_the_wait() -> None:
    slept: list[float] = []
    now, waited = pc.count_after(lambda: 4, 4, wait_s=45.0, poll_s=15.0, sleep=slept.append)
    assert (now, waited) == (4, 45.0)
    assert len(slept) == 3


def test_sidebar_facts() -> None:
    facts = pc.sidebar_facts(SIDEBAR)
    assert facts["window"] == "Window 4 of 8: Holdout · median-error day · Sat 11 Apr 2026."
    assert facts["t_nem"] == "t = 00:00 Sat 11 Apr 2026 NEM"
    assert facts["snapshot_note"] is not None
    assert facts["snapshot_note"].startswith("Public snapshot:")
    assert pc.sidebar_facts("nothing here") == {
        "window": None,
        "t_nem": None,
        "snapshot_note": None,
    }


def test_a_clean_visit_has_no_findings() -> None:
    rec = _record()
    assert pc.findings(rec) == []
    assert rec["snapshot"]["github_digest_equal"] is True
    assert rec["download_count"] == {"before": 4, "after": 5, "after_wait_s": 15.0, "rose": True}
    assert rec["seconds"] == {"health": 0.5, "first_page": 6.2}
    assert rec["checked_at"] == "2026-12-10T01:00:00Z"
    assert rec["opened"]["window"].startswith("Window 4 of 8")
    assert rec["snapshot_note_names_export"] is True
    json.dumps(rec)  # the record is plain JSON


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({"digest": "sha256:" + "0" * 64}, "digest"),
        ({"page": {"problems": ["Something went wrong"]}}, "error/warning/exception"),
        ({"page": {"charts": 0}}, "without charts"),
        ({"page": {"path": "/~/+/elsewhere"}}, "unexpected path"),
        ({"sidebar": "Window 4 of 8"}, "snapshot note"),
    ],
)
def test_each_problem_is_a_finding(change: dict[str, Any], expected: str) -> None:
    seen = _seen()
    if "page" in change:
        seen["pages"][1] = {**seen["pages"][1], **change["page"]}
    if "sidebar" in change:
        seen["sidebar"] = change["sidebar"]
    found = pc.findings(_record(seen, digest=change.get("digest")))
    assert len(found) == 1
    assert expected in found[0]


def test_the_committed_record_is_the_commands_for_the_recorded_snapshot() -> None:
    path = PROJECT_ROOT / "reports" / "figures" / pc.RECORD
    if not path.exists():
        pytest.skip("no check of the public app committed yet")
    rec = json.loads(path.read_text(encoding="utf-8"))
    assert rec["generated_by"] == "gridcast dashboard-check-public"
    assert rec["code"] and not rec["code"].endswith("-dirty")
    assert rec["snapshot"]["sha256_required"] == RECORD.sha256
    assert rec["snapshot"]["url"] == RECORD.url
    assert [p["title"] for p in rec["pages"]] == [title for title, _ in pc.PAGES]
    assert pc.findings(rec) == []
