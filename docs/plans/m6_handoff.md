# M6 handoff: start here

Read this, then [`m6_plan.md`](m6_plan.md). For the M5 history, see [`m5_handoff.md`](m5_handoff.md) and [`m5_plan.md`](m5_plan.md).

> **Update, 2026-11-28 (step 1 done):** the data layer and replay rules, code `2310b86` (local, not pushed; on `m6-dashboard`).
> - **What exists:** `src/gridcast/dashboard/` with `source.py` (`ApiSource`, `SnapshotSource`, `RecordingSource`, `CachingSource` and `Archive`, the pages' requests), `asof.py` (the §2.1 rules), `times.py` and `settings.py`. Also the `dashboard` dependency group, `dashboard/requirements.txt` (`make dashboard-requirements`), and `tests/dashboard_fixtures.py` (a fake source, synthetic bodies) for step 2's page tests.
> - **Tests:** 81 new (import isolation, static and at run time; the requirements drift; the merge gap tied to the config; property tests of every §2.1 rule, including off-grid minutes and the split boundary). 696 unit tests, ruff and mypy pass.
> - **Caught before commit:** a property test found that `actual_days` fetched a NEM day for a chart window holding no whole interval. Fixed.
> - **Informal check against the running API** (the `9e70b42` image): `Archive.events` returned all 1,127 v2 events in 3 pages (994 + 133). Each NEM day of actuals had 288 intervals. Every event's evidence was classified, with no unlabelled item. Event 1644 shows as open at 13:47 NEM on 13 Feb 2024.
> - **Decided while building, for the user's review** (plan §4, step 1): the snapshot is a zip read member by member; open events ignore the filters; `unavailable` notes are in the known layer; the source defaults to the snapshot; `tzdata` is pinned; the Dockerfile syncs with `--no-default-groups`.
> - **Gotcha:** the API image is now stale (`pyproject.toml`, `uv.lock` and the `Dockerfile` changed; its dependencies did not). It can keep serving steps 2–4. Rebuild with `make api-up` at the export's commit, because V2 needs the clean image of that commit.
> - **Next: step 2** (the pages). Start with a question round: layout, the default lead and target, the hindsight default, the colours.

> **Update, 2026-11-28: M6 (the dashboard) planned** on branch `m6-dashboard` from `main` at `0ed280d` (local, not pushed). Two question rounds; the user chose every recommendation (plan §1):
> - **Hosting and stack:** local + a public snapshot; Streamlit + Plotly.
> - **Views:** all four (forecast explorer, anomaly browser, explanation, evolution + scorecard).
> - **Framing:** replay "as of" a moment.
> - **Snapshot:** rule-picked windows including failures (§2.6), with explanations at every lead, stored as a GitHub Release asset with its SHA-256 in the repo.
> - **Criteria:** V1–V5, speed reported only (§3).
> - **Open alerts:** shown without detail until closed.
>
> - **Corrected and re-asked:** I first gave an all-lead explanation as ~0.4 MB gzipped (extrapolated). Measured, it is 136 KB. The user then chose every lead (~126 MB) over the 5 fixed leads (~28 MB) they had picked on the wrong figure.
> - **Measured while planning** (plan §1): response sizes per item; a snapshot of about 126 MB; explain 51 ms for one lead, 205 ms for all; 769/774 development and 364/366 holdout target days fully stored; events close 30 min after their last alert; three evidence paths are `retrospective`, and the summaries use none of them.
> - **Seen while planning:** the event ranking for windows 5–6 (development event 1644, holdout event 2401), not the daily errors (§2.6).
> - **Decided while planning, for the user's review:** the API is not changed; the dashboard computes no new numbers; `gridcast.dashboard` imports nothing else from `gridcast`; one source interface (API or snapshot); requests aligned by NEM day; explanations fetched once per issue time (all leads) and cached; a `dashboard` Compose service on 127.0.0.1:8501.
> - **Next: step 1** (data layer, as-of rules, the `dashboard` dependency group, import-isolation and property tests). Step 2 starts with a question round (layout, defaults, hindsight default, colours).
