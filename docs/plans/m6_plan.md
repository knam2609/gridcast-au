# Milestone 6 plan: the dashboard

**Goal:** a dashboard that shows what milestones 1–5 produced, through the M5 API only:
- the demand forecasts with their 50/80/95% intervals, and the price baselines;
- the anomaly events (recipe v2) with their evidence;
- per-forecast explanations (SHAP);
- how forecasts of one target evolved, and the scored metrics.

It replays the archive **as of a chosen moment**: it shows what was known then, and shows what happened afterwards only in a separately labelled hindsight layer. It runs locally against the API. A **public snapshot**, recorded from the API and checked equal to it, lets anyone open it without the stack.

**Status:** planned 2026-11-28 after two question rounds with the user, on branch `m6-dashboard` from `main` at `0ed280d` (M1–M5 merged). The user chose every recommendation (§1); one choice was re-asked after a size correction and the recommendation chosen again. The success criteria in §3 were fixed before any dashboard code existed. Local, not pushed.

## 1. Decisions (agreed 2026-11-28)

| Topic | Decision |
|---|---|
| Hosting | **Local + public snapshot.** The full dashboard runs locally in Compose against the API. A second deployment reads a snapshot exported from the API and checked equal to it, and is hosted free. No API or database is public, and recompute stays local |
| Stack | **Streamlit + Plotly**, in Python. The app calls the API from the server. Pages are tested headlessly with Streamlit's `AppTest` |
| Views | **All four:** forecast explorer, anomaly browser, forecast explanation, evolution + scorecard |
| Framing | **Replay "as of" a moment.** The user picks a moment *t*, and the dashboard shows what was known at *t*. What happened after *t* is shown only in a labelled hindsight layer. Each step forward is one issue time (30 min) |
| Snapshot contents | **Rule-picked windows, including failures:** 8 two-day windows chosen by the rule in §2.6, which is fixed before export. Every issue time inside them is included, as are all 1,127 v2 events and **explanations at every lead** (re-asked; see the correction below) |
| Snapshot storage | **A GitHub Release asset.** Its SHA-256 is recorded in the repo. The public app downloads it at start and refuses it if the hash differs. Publishing the release and deploying the app are the user's actions |
| Criteria | **V1–V5, speed reported only** (§3) |
| Open alerts | **"Open alert" without detail.** An event still open at *t* appears only as "alert open since ⟨first interval⟩". Its tier, peak, detectors, evidence and summary stay hidden until it has closed |

**Corrected during planning (2026-11-28), and re-asked:** in the second question round I gave one issue time's all-lead explanation as about 0.4 MB gzipped. That figure was extrapolated from one lead's compression ratio, not measured. Measured, it is 136 KB. On that basis the user had chosen explanations at 5 fixed leads (a snapshot of about 28 MB). With the measured figure, every lead costs about 126 MB. The question was asked again with both sizes, and the user chose every lead.

**Measured during planning** (the running API: the clean image of `9e70b42` that M5's verification used; informal; each response gzipped at level 9 on its own):
- **Per issue time:** demand forecast with intervals 16.0 KB; price baselines 4.6 KB.
- **Explanations:** one lead 1.7 KB; all 288 leads 136 KB (1.05 MB raw).
- **Evolution and actuals:** evolution of one target 2.9 KB; one NEM day of actuals 4.6 KB.
- **Anomalies:** 500 event summaries 27.0 KB; every v2 event's detail with its evidence, 3.45 MB in all (1,127 responses, 13.5 MB raw).
- **Snapshot estimate:** about **126 MB**. Per window: 96 issue times (demand, price, every lead's explanation), 96 evolution targets and 4 days of actuals, about 15.3 MB; 8 windows come to about 123 MB. Every event's detail adds 3.45 MB. With 5 fixed leads it would have been about 28 MB. *Corrected in step 4:* a window has 143 evolution targets, not 96 (the 48 targets offered at each of 96 issue times cover *D*−1 00:30 → *D*+1 23:30 NEM). Measured, the snapshot is 134.6 MB.
- **Response times:** explain took 51 ms for one lead and 205 ms for all leads (one holdout issue time; M5's P5 measured a p95 of 427 ms for all leads); event details had a median of 1.3 ms; the stored endpoints took 5–17 ms.
- **Data coverage:** 769 of 774 development target days, and 364 of 366 holdout days, have every one of their 13,824 (issue time, lead) pairs stored. The rest are edge days. Days with no stored forecast at all are absent.
- **The event-merge rule:** an event closes after 30 quiet minutes (`anomalies.events.merge_gap_minutes`). So whether an event is complete is known only at its last interval + 30 min.
- **Evidence timing:** each evidence item is labelled `known at the time` (relative to the event's peak) or `retrospective`. In v2's events only three paths are retrospective: `weather.era5_temp` (all 1,127 events), `forecasts.aemo_predispatch_latest` (305) and `forecasts.aemo_predispatch_dayahead` (207). The fact-only summaries use none of them (they read `event.*`, `flags.span` and `values.*` only).

**Added by this plan (for the user's review):**
- **The API is not changed.** It is M5's verified contract. Every value the dashboard shows comes from an API response. A constant the API doesn't serve (the 30-minute merge gap) is a dashboard setting, and a unit test ties it to `configs/base.yaml`.
- **The dashboard computes no new numbers.** It converts times (UTC → NEM time, UTC+10, and local Victorian time where labelled) and chooses which served values to show. Errors, coverage and the like are not computed. The scorecard shows the pooled metrics `/v1/meta` serves.
- **`src/gridcast/dashboard/` imports nothing else from `gridcast`** (a unit test enforces this). It is an API client. So the public app needs only Streamlit, Plotly and httpx: a `dashboard` dependency group, pinned in `dashboard/requirements.txt` from `uv.lock`, with a drift test. The API image keeps its current dependencies.
- **One data-source interface, two implementations:** `ApiSource` (httpx to the API) and `SnapshotSource` (the recorded responses). The pages cannot tell which one they use. The exporter drives the same request code over every snapshot moment and records each request with its response, so the snapshot holds exactly what the pages ask for. A request missing from the snapshot shows "not in the public snapshot".
- **Requests are aligned so moments share them.** Actuals are fetched by whole NEM days. The v2 event list is fetched once, paged through completely, and filtered by *t* on the client.
- **Explanations are requested once per issue time, all leads, and cached** (M5's advice: one lead at a time, or cache). The explanation view picks the chosen lead out of that response, so the live and snapshot apps make the same request. Live, the first look at an issue time waits for it (205 ms measured; M5's p95 427 ms, p99 538 ms).
- **Evolution targets are half-hourly:** the view offers the 48 half-hour targets of the shown forecast, live and in the snapshot, so both make the same requests (96 targets per window).
- **Ports and Compose:** a `dashboard` service with profile `dashboard`, on 127.0.0.1 at `GRIDCAST_DASHBOARD_PORT` (default 8501, free on this Mac). It talks to the `api` service over the Compose network. `make dashboard-up` / `dashboard-down`.

## 2. Design

### 2.1 As-of rules (the replay)

At a moment *t* (UTC, any minute in the published range):

| Item | Known at *t* (drawn normally) | Hindsight layer (labelled, can be switched off) |
|---|---|---|
| Demand forecast | The forecast of the latest issue time ≤ *t* (30-minute grid), with its intervals | — |
| Price baselines | Those of the same issue time | — |
| Actuals | Intervals ending ≤ *t* | Intervals ending after *t*, up to the forecast's last target |
| Evolution of a target *T* | Forecasts of *T* issued ≤ *t*; the actual at *T* if *T* ≤ *t* | The actual at *T* when *T* > *t* |
| Explanation | Of the shown forecast (issued ≤ *t*), any lead | — |
| Anomaly event, first interval > *t* | Absent | Absent |
| Anomaly event, open at *t* (first interval ≤ *t* < last interval + 30 min) | "Alert open since ⟨first interval⟩" and nothing else | — |
| Anomaly event, closed by *t* | Every field. Evidence items labelled `known at the time` | Evidence items labelled `retrospective` |
| Scorecard (pooled metrics) | — | The whole page is labelled as whole-period hindsight |

- The hindsight layer has one switch for the whole app. Whether it is on by default is decided in step 2's question round. Its marks are styled and named differently, e.g. "Actual (after *t*, hindsight)".
- *t* is chosen with a date-time picker and step buttons (± one issue time, ± one day). Splits are labelled (development / holdout) wherever a forecast is shown.

### 2.2 Views

1. **Forecast explorer:**
   - the 24-hour demand forecast issued at the latest issue time ≤ *t*, its 50/80/95% bands, and the actuals (known, then hindsight);
   - the two price baselines on a second chart;
   - the split label, the issue time, and the leads without a stored forecast.
2. **Anomaly browser:**
   - the v2 events on a timeline (as of *t*), filtered by tier, category and detector;
   - a list, and an event's detail: summary, evidence grouped as the API groups it, with each item's source and its `known` label.
3. **Forecast explanation:**
   - for a chosen lead of the shown forecast, the base value and the feature contributions with their values (SHAP, M4's decomposition), as the API serves them;
   - the E1 gate result the API returns.
4. **Evolution + scorecard:**
   - every forecast of a chosen target *T* issued ≤ *t*, against the issue time;
   - the pooled metrics per product and split from `/v1/meta`, with every disclosure.

The layout, the default lead and target, and the hindsight default are fixed in step 2's question round.

### 2.3 Disclosures (V4)

Each view shows the `/v1/meta` disclosure texts verbatim where they apply, plus the dashboard's own notes:

| View | Disclosures |
|---|---|
| Forecast explorer | `intervals_rearranged`; `dev_forecasts_looked_at_twice` (when the split is development); `price_baselines`; `archive_not_live`. Note: the point forecast can lie outside its own 50% interval (CQR is not centred on the point) |
| Anomaly browser | `anomaly_v2_post_hoc`; `archive_not_live`. Note: the open-alert rule (§2.1) |
| Forecast explanation | `dev_forecasts_looked_at_twice` (development). Note: contributions describe the model's arithmetic, not causes |
| Evolution + scorecard | `dev_forecasts_looked_at_twice`; `intervals_rearranged`; `price_baselines`; the hindsight label |
| Every page | The data licences and attributions from `/v1/meta`. In the snapshot: what the snapshot holds, the window rule (§2.6), its export time and the API build it was recorded from |

### 2.4 Code layout

- `src/gridcast/dashboard/`:
  - `source.py`: the data-source interface, `ApiSource`, `SnapshotSource`, and request recording;
  - `asof.py`: the §2.1 rules as pure functions;
  - `figures.py`: Plotly figure and table builders (pure: responses in, figures out);
  - `pages/`: the four Streamlit pages;
  - `settings.py`: API URL, snapshot location, merge gap.
- `dashboard/streamlit_app.py` (the entry point, local and public), `dashboard/requirements.txt`, `dashboard/snapshot.json` (release URL, SHA-256, size, export time, API build).
- The exporter and verifier live in `src/gridcast/showcase/` (they may read Postgres for the window rule; the dashboard package may not):
  - `gridcast dashboard-windows`, which writes `docs/m6_snapshot_windows.md`;
  - `gridcast dashboard-snapshot`;
  - `gridcast dashboard-verify`;
  - `gridcast report-m6`.

### 2.5 Failure behaviour (V5)

- **API unreachable:** a message naming the API URL. No traceback.
- **API degraded (model files missing):** the stored views work. The explanation view shows the API's reason.
- **404, 422 or 500 from a request:** the view shows the API's `detail` and keeps running.
- **Snapshot:**
  - a hash mismatch or failed download: the app refuses the file and says so;
  - a request not in the snapshot: "not in the public snapshot".

### 2.6 Snapshot windows (the rule, fixed now)

A **window** for NEM day *D* is the 96 issue times from *D*−1 00:00 to *D* 23:30 NEM, so replay starts when the first forecasts of *D* (24-hour lead) are issued.

A day is **eligible** in a split when every issue time of its window lies in that split and has all 288 leads stored.

The day's **error** is the MAE of LightGBM C over the 13,824 stored (issue time, lead) pairs whose 5-minute target interval lies in *D*. It is computed from the published `forecasts` rows (runs 39 and 61) against `market_intervals.total_demand_mw`, the served actuals.

Windows are chosen in this order. A candidate whose window shares an issue time with an earlier window is skipped for the next one in its own ranking.

1. Development: the eligible day with the highest error.
2. Holdout: the same.
3. Development: the median day. Days are ranked by distance from the median error (lower median), ties to the earlier day.
4. Holdout: the same.
5. Development: the day of the largest severe v2 event's first interval. Events are ranked by most detectors, then longest (last − first interval), then earliest.
6. Holdout: the same.
7. The eligible day (either split) with the highest 5-minute price; ties to the earlier day.
8. A seeded uniform draw from the remaining eligible days of both splits (`dashboard.snapshot.seed`).

`gridcast dashboard-windows` applies the rule, writes the chosen days with their ranking inputs to `docs/m6_snapshot_windows.md`, and is committed before the first export.

**Seen while planning:** the event ranking (inputs already published). It would put development event 1644 (13 Feb 2024 NEM, 5 detectors) and holdout event 2401 (8 Jul 2026 NEM, 4 detectors) first, if their days are eligible. The daily errors were not computed.

## 3. Success criteria (pre-registered)

**Judging sets:**
- **S, every snapshot moment:** the 768 issue times of the 8 windows. Each view is judged in its default state at every moment, the explanation also at one seeded lead per moment, and every evolution target at each window's last moment (about 4,600 page runs). Every lead's explanation figure is also checked at every moment through the figure builder the page calls (221,184 builds, no page run).
- **L, a seeded live sample:** 200 moments *t* drawn uniformly at minute resolution over the published range, against the Compose dashboard and API. Each view is judged in its default state, plus one seeded explanation lead and one seeded evolution target.

**What is judged:** `AppTest` runs each page, and the element messages Streamlit would send to the browser are checked: chart specs, table data and text. Pixels are not judged.

| Id | Criterion | Pass if |
|---|---|---|
| **V1** | Fidelity | In S and L, every value handed to a chart or table equals the field of the API response it comes from, exactly (float equality on the parsed JSON; times after the stated UTC → NEM conversion). No drawn value lacks a source field. Display rounding is allowed only in formatted text (labels, hovers), never in the data |
| **V2** | Snapshot parity | Every recorded response, parsed, equals the live API's response to the same request exactly. The API is the clean image of the export's commit. Running S against the snapshot makes no request that the snapshot lacks |
| **V3** | No hindsight | In S and L, every §2.1 rule holds. No forecast or evolution point issued after *t* is drawn. Actuals ending after *t*, and `retrospective` evidence items, appear only in the labelled hindsight layer. An event whose first interval is after *t* is absent. An open event shows only its start. The scorecard carries its hindsight label. Unit property tests cover random *t*, including off-grid minutes and split boundaries |
| **V4** | Disclosures | In S and L, each view shows every §2.3 text that applies (exact text match), the split label wherever a forecast is drawn, and the licences |
| **V5** | Failure behaviour | Against an unreachable API (a closed port), the API restarted without model files, and requests answered 404/422/500: no page shows a traceback or an exception's text. The stored views still render when degraded, the explanation view shows the API's reason, and the app keeps running. For the snapshot: a tampered file (wrong hash) is refused |

### 3.1 Reporting rules

- `gridcast dashboard-verify` judges V1–V5. It refuses unless the API image and the checkout are the same commit and clean (M5's rule). Results are stored under `<data root>/dashboard/`. `gridcast report-m6` writes `reports/m6_dashboard.md` from them. Both commands are committed before the first verification run.
- **Every verification run is kept,** and the report shows the first run's verdicts. Later runs are shown beside the change that preceded each one (a software check, as in M5).
- **Reported only:**
  - page run times (p50/p95 per view, from `AppTest`, live and snapshot) and API request times per view;
  - the snapshot's size and request count;
  - the public app's start time, if measured after the user deploys it.
- The README's numbers come only from `reports/m6_dashboard.md` and the earlier reports.

### 3.2 What the criteria do not cover

- **Accuracy.** Nothing is re-scored.
- **Pixels and browsers.** A rendering bug in the Plotly front end would not be caught. The screenshots in step 6 are checked by eye.
- **Load and concurrency,** and accessibility beyond a colour-blind-safe palette and text labels on every mark.
- **The public deployment itself.** Community Cloud's build is the user's action. A smoke check of the deployed app (the hash it loaded) is reported only.

### 3.3 Disclosures written now

- Every M5 disclosure carries over (§2.3).
- **The windows are chosen by a rule, not by eye,** and include each split's worst-forecast day. The event ranking was seen while planning (§2.6).
- **The snapshot is a recording,** not a service: no recompute, 8 windows only.
- **Seen during planning:** the response sizes and times and the coverage counts in §1. No dashboard result existed.

## 4. Steps (vertical slices; one branch, one commit per logical step)

0. **Plan** (this file, `m6_handoff.md`), and a top note in `m5_handoff.md` that M5 is merged.
1. **Data layer and replay rules:** `source.py` (both sources, recording), `asof.py`, `settings.py`; the `dashboard` dependency group (Streamlit, Plotly) and `dashboard/requirements.txt` with its drift test; the import-isolation test; property tests for §2.1. No pages yet.
   - **Outcome (2026-11-28):** code `2310b86`; see the handoff. 696 unit tests pass (81 new). Decided while building (for the user's review):
     - **Snapshot format:** a zip archive with a manifest and one deflated member per request, holding the API's bytes as sent. Members are read on demand, so the ~1 GB of raw JSON is never parsed at once (Community Cloud has about 2.7 GB). The bytes are reproducible. A reply of 500 or above is refused at export, and the cache keeps only replies below 500.
     - **Open events and filters:** an open event is listed whatever the tier, category and detector filters are, because its attributes are not known at *t*.
     - **`unavailable` evidence notes** go in the known layer: they state what the archive lacks, not a value. An item that is neither labelled nor unavailable is refused, never guessed.
     - **The moment range** is the first issue time to the last issue time + 29 min, at minute resolution.
     - **Defaults:** the source defaults to the snapshot (the public app needs no configuration); Compose and Make will set `api`. The API URL defaults to `http://127.0.0.1:8000`.
     - **`tzdata`** is in the `dashboard` group: uv's export pinned it for Windows only, and the Linux app needs Australia/Melbourne.
     - **The `dashboard` group is a default uv group,** so `uv sync` installs it locally. The Dockerfile now syncs with `--no-default-groups` (was `--no-dev`): the API's dependency export is identical before and after.
2. **The pages.** A question round first: layout, the default lead and target, the hindsight default, the colours.
   - **Question round (2026-11-28):** the user chose every recommendation:
     - **Layout:** a multipage app (`st.navigation`, four pages) with a shared sidebar: the moment *t* (NEM date and time, ±30 min, ±1 day), the hindsight switch and the licences. Each page makes only its own requests.
     - **Defaults:** the explanation opens on the lead of the shown forecast's own highest point forecast (known at *t*; ties to the earlier lead). The evolution opens on the next half-hour target, issue time + 30 min, which has the most forecasts issued by *t* (48).
     - **Hindsight is on by default,** styled and named apart (e.g. grey dashed "Actual (after *t*, hindsight)"). The default state then holds both layers, so V1, V3 and V4 judge both without extra page runs. The judging sets of §3 are unchanged.
     - **Colours:** the validated reference palette of the dataviz guidance, light and dark, checked by its validator in this step. The forecast is blue, with its 50/80/95% bands as three steps of one blue ramp. Actuals are in the text ink; hindsight is grey and dashed. The price baselines are blue and orange. The anomaly tiers use the status colours (notable amber, severe red), always with a label.
   - `figures.py` and the four pages, with the §2.3 disclosures and §2.5 behaviour;
   - `AppTest` tests on a fake source, covering V1, V3, V4 and V5's checks on synthetic responses;
   - a first measurement of page run times, to estimate step 5's duration. If S's judging would take over 2 hours, re-ask.
   - **Outcome (2026-11-28):** code `ea591f3`; see the handoff. 768 unit tests pass (72 new page tests). Changed or decided while building (for the user's review):
     - **The point forecast is orange, not blue** (a change to the question round's palette). Rendered, a dark blue point line could hardly be told from the actuals' ink line. Orange is slot 2 of the same validated palette: against the ink, worst CVD ΔE 42.0 light and 30.6 dark. The bands stay blue.
     - **Layout details:** the forecast chart starts 6 h before the issue time. The anomaly browser's window is 7 days, 30 days (the default) or 1 year before *t*. The live app opens at the last issue time; the snapshot's opening moment is left to step 4. A moment can be linked as `/?t=…`. The default page is served at `/`, so `/forecast` shows "Page not found".
     - **The checks are code now:** `src/gridcast/showcase/checks.py` judges V1 (charts), V3 and V4 from what `AppTest` exposes. Each table sits in a container keyed `table-<name>`, because Streamlit drops a read-only table's own key. **Open for step 5:** V1 for tables. Only specific unit tests check table values so far.
     - **Timing (informal, the live API, one window of 12 moments):** the four views of one moment took 0.62 s including judging, with the explanation request about 0.37 s of it. Every lead's explanation figure with its fidelity check took 3.3 ms. S would take about 25 min: about 8 min for the default states, 2 min for the extra runs and 12 min for the 221,184 builds. That is under the 2-hour threshold, so no re-ask.
3. **Local service:** the Compose `dashboard` service and `make dashboard-up` / `dashboard-down`, plus a smoke check against the running API (informal).
   - **Outcome (2026-11-29):** code `5cac84c`; see the handoff. 779 unit tests pass (11 new). Decided while building (for the user's review):
     - **The image installs what the public app installs.** `dashboard/Dockerfile` installs `dashboard/requirements.txt` only, and copies only the dashboard package and its entry point (`dashboard/Dockerfile.dockerignore` lets in nothing else). There is no `PYTHONPATH`, so the server finds the package through `streamlit_app.py`'s own path, as the public app will. The image runs as a non-root user, headless, sends no usage statistics, and shows the viewer's toolbar (no "Deploy" button).
     - **`make dashboard-up` starts the API first** (`make api-up`, which rebuilds the API image at HEAD when its files have changed), then the dashboard. The service has no Compose `depends_on`, so Compose never builds the API without its commit. `make dashboard-down` removes only the dashboard. `make db-down` now stops all three containers.
     - **The smoke check** is `make dashboard-smoke`. It checks Streamlit's health, then runs `gridcast.dashboard.smoke` inside the container. That draws the entry point, and each page at four moments from `/v1/meta`, with `AppTest`. A run fails if it raises, shows an error or draws no chart. Warnings are printed as notes. It judges no value.
     - **Image size:** 948 MB as `docker images` lists it (209 MB compressed). That is more than §5's estimate of a few hundred MB. The venv is 520 MB, mostly pyarrow, pandas, plotly and numpy, which Streamlit and Plotly need. The API image is 2.06 GB (458 MB compressed).
     - **Smoke (informal; the clean images of `5cac84c`):** 17 of 17 page runs ok. A check in Chrome of the four pages, the API stopped and the API restarted is in the handoff.
     - **Seen, for the user's review:** the live app opens at the last issue time, a step 2 choice. No price baseline is published there: they end at 2026-09-29 14:00 UTC, a day before the last demand issue time. So the forecast explorer opens with a warning in place of the price chart.
4. **Snapshot.**
   - **Question round (2026-12-01):** the user chose every recommendation:
     - **Navigation in the public app:** a window picker. The sidebar lists the 8 windows by their rule and NEM day. The date, time and step buttons stay inside the chosen window, and a `/?t=…` link inside a window opens that window. Every moment a viewer can reach is in the snapshot.
     - **The snapshot app opens on** window 4 (the holdout median-error day) at 00:00 NEM of its day *D*. The forecast issued then covers the whole of *D*.
     - **The live app opens at the last issue time where every product is published** (demand and both price baselines), read from `/v1/meta`: 00:00 30 Sep 2026 NEM, not 23:30, where no price baseline is published. A `/?t=…` link still opens any moment.
   - **4a (code):** `gridcast dashboard-windows`, then `docs/m6_snapshot_windows.md` committed. `gridcast dashboard-snapshot`, `SnapshotSource`'s download and hash check, and `dashboard/snapshot.json`.
   - **4b (run):** the export (written to `<data root>/dashboard/`), its size, and its SHA-256 recorded in `dashboard/snapshot.json`.
   - **Outcome (2026-12-01):** code `290129a` (+ `25f63f5`, the doc's number format), windows `1136a82`, record `7498d05`, picker fix `22b3a20`; see the handoff. 835 unit tests pass (56 new).
     - **The windows** (`docs/m6_snapshot_windows.md`, committed before the export): 1 development highest-error day 16 Dec 2024 (MAE 1,147.4 MW); 2 holdout highest-error day 9 Aug 2026 (970.7 MW); 3 development median day 3 Jul 2024 (254.2 MW); 4 holdout median day 11 Apr 2026 (286.8 MW; the public app opens here); 5 development event 1644, 13 Feb 2024; 6 holdout event 2401, 8 Jul 2026; 7 the highest price, 5 Aug 2024 ($17,500/MWh; 8 Jul 2026 was higher, $19,069.69, but shares issue times with window 6); 8 the seeded draw, 19 Oct 2025. 767 development and 364 holdout days are eligible, each with all 13,824 pairs.
     - **The export** (the clean API image of `1136a82`): 4.1 min (estimated 3–6), 4,611 responses, all 200: `/v1/meta`, 3 event-list pages, 1,127 event details, and 435 requests per window (96 issue times × demand, price and explanation; 143 evolution targets; 4 NEM days of actuals). The file is 134.6 MB (estimated about 126 MB; 932.0 MB raw), `gridcast-snapshot-dd0fa727a888.zip` under `<data root>/dashboard/`.
     - **Informal checks:** from the exported file, 128 page runs (4 views × 4 moments × 8 windows) made no request the snapshot lacks and passed V1, V3 and V4 (median 0.06 s per run). In Chrome, served from the file: the picker, a window change, a link into a window and an event's detail, with no console error. Chrome showed the picker cutting every window's title before its date; fixed in `22b3a20`.
     - **Decided while building** (for the user's review):
       - **How the requests are enumerated:** the exporter does not run the pages. It lists each moment's requests with the functions the pages call (`issue_requests`; the forecast chart's span and an evolution target's actuals are now shared functions). Page tests at every kind of choice (another lead, the last target, another event, the 1-year window) find every request in a synthetic snapshot; V2 checks S in step 5.
       - **The export's guard:** refused unless the API is the clean image of HEAD and the windows doc is committed and equal to the rule's output now.
       - **Rule details the plan left implicit:** an event's day that is not eligible is skipped, like an overlap; ties in the error ranking go to the earlier day, and in the event ranking to the earlier first interval. Daily errors are summed as `numeric`, so the ranking does not depend on summation order. The seed (606) was set in config before the rule first ran.
       - **The release:** tag `m6-snapshot`, asset `gridcast-snapshot-<first 12 of the SHA-256>.zip`; `dashboard/snapshot.json` holds its URL, size and SHA-256. The public app downloads it once into the system's temporary directory, under its hash. A local file (`GRIDCAST_DASHBOARD_SNAPSHOT`) is checked against the same record. The real download is untested until the release exists (tested with a mock server).
       - **The public app:** the picker's options are short and date first ("11 Apr 2026 · holdout median day"), with the full title below. Changing window moves *t* to 00:00 NEM of its day. Every page's sidebar shows the snapshot's note (what it holds, the rule, the export time and API commit), and V4 now checks it.
       - **The live app** opens at the last issue time of the product that ends first (the price baselines): 00:00 30 Sep 2026 NEM.
5. **Verification.** Committed before any run: `gridcast dashboard-verify`, `gridcast report-m6` and their tests. Then one run and `reports/m6_dashboard.md`. A failure is reported as found; any fix and rerun is disclosed.
   - **Question round (2026-12-03):** the user chose every recommendation:
     - **V2's API: rebuilt at HEAD, plus a no-change gate.** M5's rule stays exact: the API is the clean container image of the checkout's HEAD (`make api-up`). V2's "the clean image of the export's commit" (`1136a82`, in `dashboard/snapshot.json`) is met by a gate: the verifier refuses unless no input of the API image has changed between the export's commit and HEAD. The exceptions are `src/gridcast/dashboard/`, `src/gridcast/showcase/`, `src/gridcast/cli.py`, and the `dashboard` section of `configs/base.yaml`. A unit test shows that the API process imports none of those modules. Before step 5's first commit, the only differences were 3 files in `src/gridcast/dashboard/`. This is how V2's wording is met; the report discloses it.
     - **V1 for tables: an independent oracle per table.** `checks.py` rebuilds each of the 10 tables from the response bodies with its own code, not `figures.py`. It compares the row count and every cell exactly: numbers by float equality, times after the UTC → NEM conversion, values shown as JSON parsed back, and joined lists against the list. Labels that the dashboard writes itself (an event's state, `unavailable`, the decomposition's term names) are compared as stated.
     - **V5's degraded API: the verifier restarts it.** As its last phase, `dashboard-verify` restarts the same image (no rebuild) without the model files and waits for `/health` to be `degraded`. It runs the pages, then restores the model files and requires `/health` to be `ok` on the same build. A failed restore fails the run loudly. "Unreachable" is a closed port. 404 and 422 come from the real API; 500 comes from a local stub, because the API never answers 500 (M5's P6).
     - **L runs on the host, against the Compose API.** `AppTest` runs in the project environment, which has the same pinned Streamlit as the image (the requirements drift test). It reaches the API container through `ApiSource`. The verifier also records the dashboard container's health and its image's commit, which must be HEAD and clean (`make dashboard-up`). The image holds only what the public app installs, so the checks cannot run inside it. The report discloses that the pages ran on the host.
   - **5a (code, committed before any run):** `gridcast dashboard-verify` (`src/gridcast/showcase/verify.py`, `make dashboard-verify`), the table oracle (`showcase/tables.py`), and `gridcast report-m6` (`showcase/report.py`, `make report-m6`). Config `dashboard.verify`: seed 1203, 200 live moments, 20 examples kept, a 120 s request timeout, and 240 s to wait for an API restart. 41 new tests: 876 unit tests, ruff and mypy pass. Decided while building (for the user's review):
     - **The gate caught my own change, before any run.** The first 5a commit (`fafb056`) added the `dashboard.verify` model to `src/gridcast/config.py`, which the API imports. Before any verification ran, a check of the gate against the real history refused it. The model now lives in `showcase/verify.py`, which reads the section itself, and `config.py` is again byte-identical to the export's (`AppConfig` ignores the new section). The gate's exceptions are unchanged.
     - **A page that raised or showed an error is not judged,** so it fails V1, V3 and V4. It is counted as "not judged".
     - **S's moments are the windows' issue times** (96 per window). "Every evolution target at each window's last moment" means the 47 targets other than the default, chosen at the last issue time (*D* 23:30 NEM). The explanation's figure builds are judged by V1 and by V3's trace rules. They use `plotly.io.to_json(fig, validate=False)`, as Streamlit does.
     - **Seeds:** one `numpy` stream per purpose (L's moments; S's leads; L's leads; L's targets). A seeded choice is one uniform draw per moment, mapped onto the options the page offers, so the draws do not depend on how many options there are. L's 200 moments are distinct.
     - **V5's cases:**
       - every view against a closed port;
       - each view's main request (demand forecast; event detail; explanation; evolution) answered 404 and 422 by the real API, which receives a request it refuses in place of the page's. It is also answered 500 by a stub, both with the API's error body and with a body that is not JSON. A non-JSON answer stops the page with a message (it is not an API error); a JSON one shows the API's detail, and the page goes on;
       - a copy of the snapshot with one byte flipped, both through the configured app and through the download (served by a mock transport);
       - the degraded API at windows 5 and 6's last issue times.
       The page cases run at window 5's last issue time, where the anomaly browser has closed events to open.
     - **API request times** count only the requests that reach the API: the verifier caches responses as the app does.
     - **The table oracle lives in `showcase/tables.py`,** not in `checks.py` as the question round said. `checks.fidelity` calls it.
   - **5b (the first run, 2026-12-02 15:12 UTC, on the clean API and dashboard images of `1ce85c9`): all five criteria pass.** The numbers are in [`reports/m6_dashboard.md`](../../reports/m6_dashboard.md) (`1215ccb`). The run is stored as `<data root>/dashboard/verify_20261202_151217.json`, and its terminal output as `<data root>/logs/dashboard_verify_run1.log`.
     - **V1:** 5,414 page states (S 4,216; L 1,198), with 3,666,626 chart points and 5,672,370 table cells compared; 0 states failing. 221,184 explanation figure builds; 0 problems.
     - **V2:** 4,611 of 4,611 recorded responses equal the live API's, and all are byte-identical. The gate found 9 API-image inputs changed since `1136a82`, all allowed. S asked for 0 requests the snapshot lacks.
     - **V3, V4:** 0 failing states in S and L.
     - **V5:** 31 of 31 cases. `/health` was `degraded` (model_files) without the model files, then `ok` on `1ce85c9` (not dirty) once they were restored.
     - **Phases:** V2 parity 7.0 min, S 29.8 min, L 2.4 min, V5 0.4 min.
     - **Changed after the run, with no rerun.** `9bca4c7` added a reported-only "Warnings shown" section to the report, to explain why L has 198 seeded leads for 200 moments. Two L moments (2023-12-30 20:03 and 2024-01-14 04:55 UTC) fall on issue times inside the configured gap in the GFS temperature archive ([`reports/m3_intervals.md`](../../reports/m3_intervals.md)). The API serves the demand and price forecasts there, but answers the explanation with 404 "no stored forecast … to explain". The page shows that and offers no lead. No verdict or number changed. The report discloses the addition.
6. **README and publishing.** A question round first (screenshots: how they are made; what the README says about the public app).
   - **Question round (2026-12-07):** the user chose every recommendation:
     - **Screenshots are made by a committed script,** `make dashboard-screenshots`. Playwright drives the installed Chrome (no browser download) against the app reading the snapshot file. It waits for the charts to draw, and writes `reports/figures/m6_*.png` at a fixed viewport. Every moment is listed in the script, so the images can be regenerated. `playwright` joins the dev group only; the public app's dependencies are unchanged. The images are checked by eye (§3.2).
     - **One screenshot per view, at moments set by the window rule:**
       - the forecast explorer and the evolution on window 2 (the holdout's highest-error day, 9 Aug 2026), at 00:00 NEM of that day, with hindsight on, so the miss shows;
       - the anomaly browser and the explanation on window 6 (holdout event 2401, 8 Jul 2026), at the window's last issue time, so the event has closed and its detail opens.
       Each caption names the window and why it was chosen.
     - **The README is written now, and the link added later.** M6 is spread through the README as M5 was: the status, a "The dashboard" section (the views, the as-of replay, the snapshot and its window rule, running it locally and from the snapshot file), Results (V1–V5), failure cases, limitations, the Make targets and the layout. The public app is described as not deployed yet. Once the user deploys it, a follow-up commit adds the link and the hash the app loaded (reported only).
     - **The no-change gate stays as committed.** The README is an input of the API image (copied as package metadata; the API never reads it), so once it is committed, `dashboard-verify` refuses every later run against this snapshot. A later dashboard fix (for example one the deployment needs) would mean a re-export (~4 min, a new snapshot hash and release file) and then a rerun (~40 min), which the fix would need anyway.
   - **Checked before building (Streamlit's Community Cloud docs, read 2026-12-07):** the app runs from the repository root, and `.streamlit/config.toml` must be at the root even when the entry point is in a subdirectory. The entry point's directory is searched for a dependency file before the root, so `dashboard/requirements.txt` is used, not the root's `uv.lock`. Python defaults to 3.12, chosen under "Advanced settings" when deploying. Community Cloud sets some options itself, overriding `config.toml`: among them `browser.gatherUsageStats = true` and `client.showErrorDetails = false`. The docs state no memory limit (§6's 2.7 GB was a forum figure).
   - The README's dashboard section, written from `reports/m6_dashboard.md`.
   - The outcome in this plan and the handoff.
   - **Re-asked while building (2026-12-07):** at the agreed moment (window 2, 00:00 NEM on 9 Aug 2026), the evolution page opens on its default target, 00:30, where the forecasts were close to the actual. So the day's miss, the reason given for the moment, did not show. Asked again, the user chose the recommendation: the target, of the 48 offered, where the forecast shown at *t* is furthest from the actual. The script computes that distance from the snapshot's responses only to choose; nothing new is drawn.
   - **Outcome (2026-12-07):** 6a code `d54bbaf`, 6b screenshots `474af3a`, 6c README `88f2e41`. 888 unit tests pass (12 new), and ruff and mypy pass.
     - **6a:** `gridcast dashboard-screenshots` / `make dashboard-screenshots` (`src/gridcast/showcase/screenshots.py`), `.streamlit/config.toml`, and `playwright` in the dev group. The API's dependency export and `dashboard/requirements.txt` are unchanged.
     - **6b:** four images (2.1 MB in all) and `reports/figures/m6_screenshots.json`, made at the clean commit `d54bbaf` from the recorded snapshot. The rule chose event 2401 (window 6) and the evolution target 13:00 NEM on 9 Aug 2026, 3,388.8 MW from the forecast shown at *t*. Checked by eye.
     - **6c:** the README, spread like M5's: status, the problem, architecture, a "The dashboard" section, results (V1–V5), failure cases, an operational note, limitations, the Make targets with their refusal rules, and the layout. The public app is described as not deployed yet. A script checked every added number against the M6 report, the windows doc, the snapshot record and the screenshot manifest. The only numbers found elsewhere were 1,127 (the v2 events, from `reports/m5_api.md`) and 3,388.8 (the manifest's 3,388.79 rounded).
     - **Decided while building** (for the user's review):
       - **The images:** 1440 CSS px wide at scale 2, light theme. The heights are 1450 (forecast), 1500 (anomalies), 1000 (explanation) and 1100 (evolution) CSS px, enough for each page's main chart. The anomaly browser's events table is collapsed, so the event's detail is in view. The mouse rests in the empty header, so no hover state shows. A page showing an error, a warning or an exception stops the run. The manifest records the commit the script ran at, and a test requires it to be clean.
       - **`.streamlit/config.toml`** mirrors the dashboard image's four `STREAMLIT_*` settings, and a test ties the two. One of them, `fileWatcherType = "none"`, also stops a local `streamlit run` from the repository root from reloading on save. Community Cloud overrides `browser.gatherUsageStats` (to true), as its docs say; the README says so.
       - **The explanation screenshot** is of the forecast issued at the event window's last issue time. That forecast covers 9 Jul 2026, not the event's day, as agreed.
     - **Informal check before deploying:** a fresh Python 3.12 environment with only `dashboard/requirements.txt`, run from the repository root as Community Cloud runs it, with only `GRIDCAST_DASHBOARD_SNAPSHOT` set. The app opened on window 4 at 00:00 NEM on 11 Apr 2026, and all four pages drew with no error, warning or "Deploy" button. The download itself stays untested until the release exists.
     - **The no-change gate now refuses** a `dashboard-verify` rerun against this snapshot, because `README.md` changed (as agreed).
   - Then, only when the user asks: push, the PR and merge; the release with the snapshot; the Community Cloud deployment (the user's login).
   - **Done after the merge (2026-12-08 to 2026-12-12, branch `m6-public-app`).** M6 was merged into `main` (PR #6, `f0b7b63`). The user published the release `m6-snapshot` and deployed the app at https://gridcast-au.streamlit.app from `main`.
     - **Question round (2026-12-10):** the plan wanted the start time reported, and only a warm load could be measured. The user chose a committed check, run after a "Reboot app" with no visit in between, over leaving the start time unmeasured.
     - **The check** (`98dd6e4`): `gridcast dashboard-check-public` / `make dashboard-check-public` writes `reports/figures/m6_public_app.json`. It records GitHub's digest of the asset beside the recorded SHA-256, the asset's download count before and after the visit, the seconds to the health check, the first page and each page, and any error, warning or exception. Reported only; it exits non-zero on a finding.
     - **First run** (`ff6af05`): the first page drew in 11.2 s, but the download count did not rise within the 3-minute wait. A direct download of the asset (mine, as a test) also took 5–10 minutes to show. So the wait became 20 minutes (`d920166`), and the user rebooted the app again.
     - **Second run** (`a18c78b`): the count rose from 6 to 7, so the start included the download. The first page drew in 5.9 s, each page in 1.8–1.9 s, with no problem, and GitHub's digest is the recorded SHA-256. A wake from sleep is not measured.
     - **README** (`4826c9c`): the link (under the introduction and in the status), how the app gets its snapshot, the check in Results, and the start time in the failure cases with the earlier 11.2 s run. A script checked every added number against the two records.

## 5. New dependencies and compute

- **Runtime (dashboard group only):** `streamlit`, `plotly`. httpx is already a dependency.
- **Compute:**
  - export: about 3–6 min (768 issue times at about 0.25–0.45 s each, mostly explain, from the measured response times; the 1,127 event details took 1.7 s);
  - V2's recheck: about the same;
  - V1/V3/V4 on S: about 4,600 page runs and 221,184 figure builds, timed in step 2.
- **Disk:** about 126 MB per snapshot under `<data root>/dashboard/`. The dashboard image was expected to be a few hundred MB. Measured in step 3, it is 948 MB as `docker images` lists it (209 MB compressed).

## 6. Risks

- **Community Cloud specifics** are documented but unverified here and may change:
  - it reads the dependency file next to the entry point first;
  - Python 3.12 is selectable;
  - about 2.7 GB of memory (a forum figure);
  - apps sleep after 12 h without traffic, and a cold start also downloads the ~126 MB snapshot (unmeasured).
  The fallback is installing the whole project from `uv.lock`, which is slower.
- **Chart access in `AppTest`** goes through the element's proto (`proto.figure.spec`), which a Streamlit forum describes, not the documented API. Streamlit is pinned, and the tests fail loudly if the spec moves.
- **Streamlit reruns the page script** on every interaction. Responses are cached per request (they are immutable), so an issue time's explanation is fetched once.
- **Licences:**
  - the snapshot redistributes AEMO-derived values (with attribution) and Open-Meteo-derived feature values (CC BY 4.0, non-commercial free tier). Every page shows the attributions;
  - a commercial use would need Open-Meteo's terms rechecked.
- **The SSD** must be mounted for the export and for live explanations. The stored views don't need it.

## 7. Out of scope for M6

- Authentication, rate limiting and a public API. Nothing but the snapshot app is public.
- Live data, forecasts after the holdout, and monitoring (M7).
- A price model, price intervals, C⁺, and anomaly v1.
- Changes to the API or to any scored output.
- Regions other than Victoria.
