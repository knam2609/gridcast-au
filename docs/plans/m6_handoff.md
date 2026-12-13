# M6 handoff: start here

Read this, then [`m6_plan.md`](m6_plan.md). For the M5 history, see [`m5_handoff.md`](m5_handoff.md) and [`m5_plan.md`](m5_plan.md).

> **Update, 2026-12-13 (M6 closed, M7 started):** the note below says `m6-public-app` is "local, not pushed", but it was written before the push. **The public-app follow-up was pushed and merged into `main` on 2026-12-12** (merge commit: PR #7 → `06bac23`). The remote branch `m6-public-app` is kept. M7 continues on `m7-live-monitoring`, branched from `main`; start from [`m7_handoff.md`](m7_handoff.md).

> **Update, 2026-12-12 (M6 merged and deployed; the public app checked; branch `m6-public-app`, local, not pushed):**
> - **Merged:** PR #6 into `main` as `f0b7b63` (2026-12-08), with a merge commit; the remote branch `m6-dashboard` is kept. The user published the release `m6-snapshot` and deployed https://gridcast-au.streamlit.app from `main`.
> - **The check of the deployed app:** `make dashboard-check-public` (`98dd6e4`, wait fixed in `d920166`). After a reboot, the first page drew in 5.9 s with the download included, and the four pages drew with no problem (`a18c78b`, `reports/figures/m6_public_app.json`). README link and results: `4826c9c`. Plan §4, step 6 has the details, including the first run whose download is unknown.
> - **Keep in mind:** GitHub shows a release download 5–10 minutes late. Rerun the check only after a "Reboot app" with no visit in between, or it times a warm app. A merge into `main` redeploys the app; the snapshot and its hash are unchanged.
> - **Next, only when the user asks:** push `m6-public-app`, open the PR, and merge it with a merge commit; fast-forward local `main`. Then M7 (live data and monitoring), starting with a question round.

> **Update, 2026-12-07 (step 6 done; M6 complete, local, not pushed; on `m6-dashboard`):** 6a code `d54bbaf`, 6b screenshots `474af3a`, 6c README `88f2e41`. 888 unit tests pass, and ruff and mypy pass.
> - **What exists:** `gridcast dashboard-screenshots` / `make dashboard-screenshots` (needs Google Chrome; about 10 s); `.streamlit/config.toml` at the root; `reports/figures/m6_*.png` with `m6_screenshots.json`; the README's M6 sections.
> - **Re-asked while building:** the evolution screenshot's target. The default target (00:30) did not show window 2's miss, so the user chose the target with the largest miss, by rule (13:00 NEM, 3,388.8 MW).
> - **Informal:** a fresh environment with only `dashboard/requirements.txt`, run from the repository root, served the snapshot file. All four pages drew with no error, warning or "Deploy" button.
> - **For the user's review:** plan §4, step 6 ("Decided while building"), and the earlier steps' lists.
> - **Keep in mind:** the gate now refuses `dashboard-verify` against this snapshot, because `README.md` changed. A dashboard fix (for example one the deployment needs) means `make api-up`, `make dashboard-snapshot` (a new file and SHA-256 in `dashboard/snapshot.json`), a rerun, `make report-m6`, and new screenshots.
> - **Next, only when the user asks:**
>   1. push `m6-dashboard`, open the PR, and merge it with a merge commit (as for M1–M5); fast-forward local `main`;
>   2. the user publishes the GitHub Release `m6-snapshot` with the asset `gridcast-snapshot-dd0fa727a888.zip` (from `<data root>/dashboard/`). Its URL must equal `dashboard/snapshot.json`'s;
>   3. the user deploys on Streamlit Community Cloud: the repository, branch `main`, main file `dashboard/streamlit_app.py`, Python 3.12 under "Advanced settings". No secrets or settings are needed (the source defaults to the snapshot);
>   4. a follow-up commit adds the app's link to the README, with the SHA-256 the deployed app loaded and its start time (reported only).

> **Update, 2026-12-07 (step 6 question round):** the user chose every recommendation (plan §4, step 6): screenshots from a committed script (`make dashboard-screenshots`, Playwright with the installed Chrome, the app reading the snapshot file); one per view at moments set by the window rule (windows 2 and 6); the README written now with the public app "not deployed yet", the link added after the user deploys; the no-change gate left as committed, so after the README commit a dashboard fix means a re-export and a rerun. The Community Cloud docs were checked (plan §4, step 6): `.streamlit/config.toml` belongs at the repository root, and `dashboard/requirements.txt` is used.

> **Update, 2026-12-03 (step 5 done):** the verification (local, not pushed; on `m6-dashboard`). Question round `afc1e0f`: the user chose every recommendation. Those were a no-change gate for V2's API image; an independent table oracle; the verifier restarts the API without its model files itself; and L's pages run on the host. Code `fafb056` + `1ce85c9`, report renderer `9bca4c7`, report `1215ccb`.
> - **What exists:**
>   - `gridcast dashboard-verify` / `make dashboard-verify` (`src/gridcast/showcase/verify.py`). It refuses unless the API and dashboard images are the clean HEAD and the gate passes. It never overwrites a stored run (`<data root>/dashboard/verify_<stamp>.json`).
>   - The V1 table oracle (`showcase/tables.py`).
>   - `gridcast report-m6` / `make report-m6` (`showcase/report.py`), which writes `reports/m6_dashboard.md` from every stored run.
>   - Config `dashboard.verify` (seed 1203, 200 live moments). It is parsed in `showcase/verify.py`, not `gridcast.config`.
> - **The first run passes V1–V5,** on the clean images of `1ce85c9`. Every number is in [`reports/m6_dashboard.md`](../../reports/m6_dashboard.md); plan §4 step 5b has a summary. Phases: V2 7.0 min, S 29.8 min, L 2.4 min, V5 0.4 min. The API was restored to `ok` on the same build.
> - **Keep in mind:**
>   - **Never add dashboard settings to `src/gridcast/config.py`.** The API imports it, so the gate refuses, and the snapshot would have to be re-exported. The gate refused my own first 5a commit for exactly this, before any run.
>   - Any change to an API-image input outside the exceptions has the same effect: re-export the snapshot, then rerun.
> - **Disclosed:** the report's "Warnings shown" section was added after the run, with no rerun. It explains 198 leads for 200 L moments: two moments fall in M3's GFS archive gap, where the API has no forecast to explain (404).
> - **For the user's review:** the choices listed in plan §4, step 5a.
> - **Open for step 6** (question round first): the README's dashboard section, written from the report; screenshots, and how they are made; `.streamlit/config.toml` for Community Cloud. Then, only when the user asks: push, the PR, the `m6-snapshot` release with the file, and the deployment.

> **Update, 2026-12-01 (step 4 done):** the public snapshot (local, not pushed; on `m6-dashboard`). Question round `cdc6afd` (the user chose every recommendation: a window picker; the public app opens on window 4 at 00:00 NEM; the live app opens where every product is published). Code `290129a` + `25f63f5`, windows `1136a82`, record `7498d05`, picker fix `22b3a20`.
> - **What exists:**
>   - `gridcast dashboard-windows` / `make dashboard-windows` (`src/gridcast/showcase/windows.py`) → `docs/m6_snapshot_windows.md`, each ranking with its candidates;
>   - `gridcast dashboard-snapshot` / `make dashboard-snapshot` (`showcase/snapshot.py`) → `<data root>/dashboard/gridcast-snapshot-<sha12>.zip` and `dashboard/snapshot.json`;
>   - `src/gridcast/dashboard/snapshot.py`: `Window`, `issue_requests` (what a moment can ask for), the committed record, the download kept under its hash, and the hash check;
>   - in the app: the window picker, the snapshot's note on every page (checked by V4), and the live opening moment;
>   - config section `dashboard.snapshot` (seed 606, opening rule 4, release tag `m6-snapshot`).
> - **The windows:** 16 Dec 2024 and 9 Aug 2026 (worst days), 3 Jul 2024 and 11 Apr 2026 (median days), 13 Feb 2024 and 8 Jul 2026 (events 1644, 2401), 5 Aug 2024 (highest price) and 19 Oct 2025 (seeded draw). Details and rankings in the doc and plan §4.
> - **The snapshot:** `gridcast-snapshot-dd0fa727a888.zip`, 134.6 MB, 4,611 responses (all 200), exported in 4.1 min from the clean API image of `1136a82`. SHA-256 `dd0fa727a88873513c8f073914234e8e4eba81c192f1c5f7a857722ba8d196c1`.
> - **Run it from the file:** `GRIDCAST_DASHBOARD_SOURCE=snapshot GRIDCAST_DASHBOARD_SNAPSHOT=<data root>/dashboard/gridcast-snapshot-dd0fa727a888.zip uv run streamlit run dashboard/streamlit_app.py`. Without `GRIDCAST_DASHBOARD_SNAPSHOT` it downloads the release URL, which 404s until the release is published.
> - **Tests:** 56 new (the rule on synthetic inputs, the preflight, the export, the app from a windowed snapshot at every kind of choice, the record, the download and tampering). 835 unit tests, ruff and mypy pass.
> - **Informal checks:** 128 page runs from the real file, with no missing request and V1/V3/V4 passing; Chrome as in plan §4.
> - **Corrected:** a window has 143 evolution targets, not the 96 in plan §1. The snapshot is 134.6 MB, not about 126 MB.
> - **For the user's review:** the choices listed in plan §4, step 4 (how requests are enumerated, the export guard, rule details, the release names, the picker).
> - **Open for step 5** (question round first):
>   - **V2 and the API image.** V2 says the API is "the clean image of the export's commit", and `dashboard-verify` refuses unless the image is the checkout's HEAD. The API image copies all of `src` and `configs`, so it is a different image at every later commit. The export's commit is `1136a82`; `22b3a20` already changed dashboard code, and step 5 will commit the verifier. Options: (a) rebuild at step 5's HEAD and also require that no file the API serves from has changed since `1136a82`; (b) re-export at step 5's commit, so the image is that of the export and the verification.
>   - **V1 for tables** (open since step 2).
>   - **S on the windows:** the 768 issue times are the windows' moments; the explanation's seeded lead and every evolution target at each window's last moment.
> - **For step 6:** the image hides the "Deploy" button with `STREAMLIT_CLIENT_TOOLBAR_MODE=viewer`; Community Cloud reads `.streamlit/config.toml`, which does not exist yet. Publishing the `m6-snapshot` release with the file is the user's action, and so is deploying.

> **Update, 2026-11-29 (step 3 done):** the local service, code `5cac84c` (local, not pushed; on `m6-dashboard`).
> - **What exists:**
>   - a `dashboard` Compose service: profile `dashboard`, on 127.0.0.1 at `GRIDCAST_DASHBOARD_PORT` (default 8501), built from `dashboard/Dockerfile`, reading the API at `http://api:8000`;
>   - `make dashboard-up` (starts the API first with `make api-up`), `make dashboard-down` and `make dashboard-smoke`;
>   - `src/gridcast/dashboard/smoke.py`.
> - **Run it:** `make dashboard-up`, then open http://127.0.0.1:8501. A moment can be linked, e.g. `/?t=2025-09-30T03:47:00Z`.
> - **Tests:** 11 new. They cover the image's install and build context, the dirty flag, the Streamlit settings, the service and Make targets, and the smoke on the synthetic API (a degraded explanation, a page that raises). 779 unit tests, ruff and mypy pass.
> - **Smoke against the clean images of `5cac84c`** (informal):
>   - 17 of 17 page runs ok inside the container, over the Compose network. The API's `/health` was ok, build `5cac84c`, not dirty.
>   - The explanation page took 0.26–0.63 s; the other pages took 0.05–0.10 s. The entry point, the first run, took 0.39 s.
>   - Memory after the smoke: dashboard 70 MiB, API 787 MiB, PostgreSQL 163 MiB. The same reading on the uncommitted trial image gave the dashboard 134 MiB; the difference was not looked into.
> - **In Chrome** (the extension, against the container's Streamlit server):
>   - The four pages render, with no console errors.
>   - With the API container stopped, the app shows "The API at http://api:8000 did not answer (could not connect)." and no traceback.
>   - Once the API was started again, the next page load rendered, without restarting the dashboard.
> - **Caught while building:**
>   - The smoke first failed a degraded explanation only for "drew no chart", because the page gives the API's reason as a warning. Warnings are now printed as notes.
>   - The trial image showed Streamlit's "Deploy" button. The toolbar is now the viewer's.
> - **For the user's review** (plan §4, step 3):
>   - The image installs only `dashboard/requirements.txt` and copies only the dashboard package, as the public app will.
>   - `make dashboard-up` also rebuilds and restarts the API when its files have changed.
>   - The image is 948 MB as `docker images` lists it (209 MB compressed), not the few hundred MB the plan expected.
>   - The live app opens at the last issue time, where no price baseline is published: they end at 2026-09-29 14:00 UTC, a day earlier. So the first page opens with a warning in place of the price chart. One option is to open at the last issue time where every product is published.
>   - Cosmetic: in the "did not answer" message, the API URL is drawn as a link, which a browser on the host cannot open.
> - **Next: step 4** (the snapshot):
>   - 4a: `gridcast dashboard-windows`, then `docs/m6_snapshot_windows.md` committed before any export; `gridcast dashboard-snapshot`; `SnapshotSource`'s download and hash check; `dashboard/snapshot.json`.
>   - 4b: the export. V2 needs the API to be the clean image of the export's commit, so run `make api-up` at that commit.

> **Update, 2026-11-28 (step 2 done):** the pages, code `ea591f3` (local, not pushed; on `m6-dashboard`). The question round is recorded in `fdf72f7`; the user chose every recommendation.
> - **What exists:** `dashboard/streamlit_app.py` (entry point), `src/gridcast/dashboard/app.py` (sidebar, navigation, V5 guard, `run_page` for `AppTest`), `figures.py` (pure builders; each trace's `meta` names its source and layer), `pages/` (the four views), `palette.py`, `text.py`. `src/gridcast/showcase/checks.py` holds the V1/V3/V4 checks that step 5 reuses.
> - **Run it:** `GRIDCAST_DASHBOARD_SOURCE=api GRIDCAST_DASHBOARD_API_URL=http://127.0.0.1:8001 uv run streamlit run dashboard/streamlit_app.py` (Compose comes in step 3).
> - **Tests:** 72 page tests on `SyntheticApi` (`tests/dashboard_fixtures.py`). Each view at five moments, with hindsight on and off, passes V1/V3/V4. Controls prove each check bites. The V5 cases pass. 768 unit tests, ruff and mypy pass.
> - **Caught while building:**
>   - Streamlit drops a read-only table's key, so the table checks first ran on nothing (all tables collapsed onto one key). Tables now sit in keyed containers.
>   - Looking at the rendered pages showed four problems, all fixed: the forecast line was hard to tell from the actuals (now orange), the step-button labels were truncated, the explanation's family names were clipped, and lead labels read "2.58333 h".
> - **For the user's review** (plan §4, step 2):
>   - The point forecast is orange, not the blue the question round described.
>   - The forecast chart shows 6 h before the issue time.
>   - The anomaly window is 7 days, 30 days (default) or 1 year.
>   - The live app opens at the last issue time.
>   - `/forecast` shows "Page not found"; links use `/?t=…`.
> - **Informal checks against the live API** (the `9e70b42` image): the checks found no problem at 5 moments × 4 views × hindsight on/off. Timing put S at about 25 min (under the 2-hour threshold, so no re-ask).
> - **Open for step 5:** V1 for tables (charts only so far). The verifier also needs the seeded explanation lead and the evolution targets of S.
> - **Next: step 3:** the Compose `dashboard` service, `make dashboard-up` / `dashboard-down`, and a smoke check against the running API.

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
