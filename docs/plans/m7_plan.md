# Milestone 7 plan: live data and monitoring

**Goal:** run the frozen milestone 2–4 recipes on new data as a service on this Mac, and watch them:
- every 30 minutes, ingest NEM dispatch data and GFS weather forecasts as they are published, issue the LightGBM C demand forecast with its CQR intervals and the price baselines, score the v2 anomaly detectors, and publish all of it through the M5 API and the M6 dashboard;
- retrain on the frozen quarterly schedule;
- monitor the feeds, the pipeline, accuracy, interval coverage, the alert rate and input drift, with alarms in the dashboard, the logs and macOS notifications;
- judge the post-holdout period (issue times 1 Oct 2026 → 28 Feb 2027) once, against criteria fixed now.

**Status:** planned 2026-12-13 after three question rounds with the user, on branch `m7-live-monitoring` from `main` at `06bac23` (M1–M6 merged, the public-app follow-up included). The user chose every recommendation except one: alarms also go to macOS notifications. The criteria in §3 were fixed before any post-holdout forecast existed. Local, not pushed.

**Step 1 (the spike, 2026-12-13/14):** measurements in [`docs/m7_spike.md`](../m7_spike.md). In its question round the user chose every recommendation: Docker Desktop raised to 16 GB and 8 CPUs, the v2 detectors rerun in full once per issue time, and retrains that wait for ERA5 and run the frozen code unchanged (§1, "Decided in step 1"). CQR takes the incremental driver by §2.1's rule. At the frozen 6-hour mark, Open-Meteo's Previous Runs API had not yet switched to the new run; after a poll timed the switch, a second question round (2026-12-15, every recommendation again) set the live weather rule. After a second poll, a third round (2026-12-19, every recommendation) changed it to: a run is stored 30 minutes after both GFS domains' metadata list it, the backfill assumes 8 hours, and a refetch alarms on any difference.

**Step 3 (question round, 2026-12-20):** a probe found that inside a Linux container the frozen v2 scores and LightGBM's early-stopping MAEs differ in their last bits from the stored outputs, all computed on macOS, while on the host everything reproduces exactly ([`docs/m7_spike.md`](../m7_spike.md) §8). The user chose the recommendation: **the worker runs on the host** under launchd; Postgres, the API and the dashboard stay in Compose (§1, "Decided in step 3"). **Step 3 done (2026-12-20):** O2 passed, and the 2026-11-01 retrain is stored (§4, step 3).

## 1. Decisions (agreed 2026-12-13)

| Topic | Decision |
|---|---|
| Scope | **The full stack live:** LightGBM C, its CQR intervals as M5 serves them (rearranged), the price baselines and the v2 anomaly detectors. Published to the serving tables, so the API and the dashboard show them. The recipes stay frozen, and retrains follow the frozen quarterly schedule |
| Where | **This Mac, in Compose:** a `live` worker service beside Postgres and the API, with data on the SSD. Gaps when the Mac, Docker or the SSD is off are recorded, not hidden. **Step 1:** the Docker VM is raised to 16 GB and 8 CPUs (the user's setting), because a retrain (4.84 GB) and a whole v2 rerun (5.54 GB) do not fit in 4 GB; retrains run in Compose too. **Step 3: the worker (cycles and retrains) runs on the host instead,** under launchd, because only macOS reproduces the frozen outputs exactly ("Decided in step 3") |
| Period | **Backfill from 1 Oct 2026** with the same code the live worker runs, then live. The judged period P is issue times **1 Oct 2026 00:00 → 28 Feb 2027 23:30 NEM** (7,248 issue times): spring and summer, and the 2027-02-01 retrain |
| Judging | **Pre-registered, judged once,** like the M2–M4 holdouts. The judgment runs **once AEMO's MMSDM archive for February 2027 is published** (expected mid to late March 2027), so the actuals come from AEMO's official archive. Monitoring keeps reporting after it |
| Accuracy criteria | **M2–M4's, re-applied** on P: S1, S2, U1, U2, A1 (§3). They compare with baselines in the same period, so the season mix does not bias them. The holdout's level is reported beside them |
| Operational criteria | Parity with a batch rerun, continuity with the holdout, no look-ahead, **≥ 95% of issue times published within 10 minutes, every issue time counting** (outages included), alarms that fire on injected faults, and one judgment (§3) |
| Burn-in | **The first 7 days live** are a shakedown: their timeliness is reported, not judged. The clock's start date is written into this plan before the burn-in ends. **Clock start: 7 Jan 2027 00:00 NEM (6 Jan 14:00 UTC)** (step 6) |
| Monitors | Feeds and pipeline; forecast accuracy and interval coverage; the v2 alert rate; input drift (reported only) |
| Alarms | A Monitoring page in the local dashboard, structured logs, `make monitor-status`, **and macOS notifications** from a host-side watcher. The user chose this over the recommended page and logs only |
| Retrains | **Automatic, on schedule** (next 2027-02-01, inside P), with the frozen recipe, once the data checks for the previous month pass. Until the new models are ready, the previous quarter's keep serving, and those issue times are labelled. **Step 1:** "the data" includes ERA5 up to the cutoff, so a live retrain starts about 5–6 days after its date (§2.3) |
| Public view | **The live dashboard stays local** (with the new Monitoring page). After the judgment, a snapshot of the post-holdout period is exported and the user publishes it as a release, as in M6. Nothing is published automatically, and no GitHub token is stored on this Mac |

**Measured or checked during planning (2026-12-13, informal; no post-holdout demand, price or forecast was looked at):**
- **NEMWeb.** `MMSDM_2026_10` is published; `MMSDM_2026_11` returns 404. The daily archive (`Reports/Archive/DispatchIS_Reports/`) holds the days 2025-12-02 → 2026-12-11. The current reports (`Reports/Current/DispatchIS_Reports/`) held 576 five-minute files (two days). The newest was for the interval ending 13:15 NEM, and it was already listed at 13:13 NEM.
- **Open-Meteo.** The Previous Runs API returned GFS `temperature_2m`, `_previous_day1` and `_previous_day2` at the Melbourne site for 12–14 Dec 2026 (12 values were printed). For hours whose day-1 run could not have been published yet, `_previous_day1` equalled the latest forecast. Step 1 checks this (§6).
- **Models.** The frozen recipe's last retrain is 2026-08-01, the last one the holdout used. The next one, 2026-11-01, is already due. From the logs of the M2 holdout run and of M3's QR holdout run (run 92):
  - a C fold (LightGBM C and ridge C fitted, then the fold forecast) took 12–29 min per retrain;
  - a QR fold took 51–67 min for four retrains, and 2.8 h for the fifth (cause not checked).
- **This Mac.** A desktop on AC power with system sleep disabled, 24 GB of memory and 12 cores. Docker is running, but its VM has **4 GB and 4 CPUs**. The SSD has 846 GB free.

**Added by this plan (for the user's review):**
- **U1 and U2 judge the served intervals.** M3's headline was CQR before sorting; M5 serves the rearranged row (each pair's bounds sorted so that the levels nest). M7 judges what it serves, and reports the unsorted headline beside it.
- **Two data layers after the holdout:**
  - **As received:** NEMWeb's dispatch reports (the daily archive for the backfill, the current reports live) and the GFS rows. Each row is stamped with when it was stored, and is never overwritten: a database trigger refuses updates and deletes of post-holdout rows. October 2026 is backfilled from the daily archive too, so the whole period has one source.
  - **Official:** MMSDM's months for the period, in a separate table. They give the actuals at the judgment and the revision report.
- **A weather row is stored only once its run is usable** (its `available_at` under the frozen 6-hour rule is no later than the fetch). A value the API fills in for a run not yet published is therefore never stored. A later refetch that differs is a revision, which is reported. **Step 1 found this rule insufficient live:** two minutes after the 6-hour mark, the API still served the fill-in for each of three runs (`docs/m7_spike.md` §2). **Decided after two polls:** a run is stored 30 minutes after both GFS domains' metadata list it, with `available_at` = the time of the check that stores it; backfill rows take `run_init` + 8 h (§1, "Decided in step 1").
- **Monitoring shows accuracy before the judgment.** Nothing can be tuned on it, because the recipes are frozen. Any code change after go-live is listed with its date and whether it changed an output; O1 shows whether it did.
- **The judgment is locked,** like the M2–M4 holdouts: `gridcast evaluate-post-holdout` refuses to run a second time.
- **The alarm thresholds come from the holdout's stored outputs** (data already seen). They are fixed in the config before go-live (§2.5).
- **A live retrain starts after its data is complete,** so for an hour or more after each retrain date the previous models keep serving. The backtests switched models exactly at the retrain date. The issue times served by the older models are labelled and counted in the report. The backfill switches at the date, as the backtests did. **Corrected in step 1:** the data include ERA5 up to the cutoff, which is about 5 days late, so the previous models serve for about 5–6 days (about 250–290 issue times at 2027-02-01).

**Decided in step 1 (question rounds 2026-12-14 and, on the weather rule after each poll, 2026-12-15 and 2026-12-19; the user chose every recommendation in all three).** The measurements are in [`docs/m7_spike.md`](../m7_spike.md); all were taken on the host.

| Topic | Measured | Decision |
|---|---|---|
| Where the worker and the retrains run | A frozen-recipe C retrain (2026-08-01): 708 s, peak 4.84 GB, and it reproduced `holdout_main` exactly. A whole v2 rerun: peak 5.54 GB. One cycle's forecast: peak 1.74 GB. The Docker VM: 3.83 GiB, 1.7 GB of it in use | **Docker Desktop raised to 16 GB and 8 CPUs** (the user's setting, once); the worker and the retrains stay in Compose. A retrain during a cycle needs about 14 GB at worst. Rejected: the worker on the host under launchd; cycles in Compose with retrains on the host |
| The v2 cadence | A whole v2 rerun: 61.8 s (about 70 s by Feb 2027); its development part equals run 106 exactly | **A full rerun of the frozen v2 code once per issue time,** after the forecast. Alerts appear up to about 31 minutes after their interval (latency reported only). Rejected: a full rerun every 5 minutes; an incremental v2 driver |
| CQR | A whole CQR rerun: 611.8 s for the three levels, peak 5.88 GB; its development part equals run 86 exactly | **An incremental driver** (§2.1's rule: a whole rerun does not fit the 10-minute budget), built from the frozen functions and tested equal to the batch run |
| When a live retrain runs | The frozen walk-forward trains C and QR on the rows A, C and D can all use; D's features are ERA5, about 5 days 6 hours late on 13 Dec 2026. In the backtests the mask removed nothing (2026-08-01: 8,005,408 rows either way) | **Wait for ERA5, frozen code:** a retrain starts once ERA5 covers its cutoff, about 5–6 days after its date; the previous models serve meanwhile, labelled and counted. **ERA5 joins the as-received layer** (§2.2). Rejected: a new code path on C's own rows at the date; the frozen code at the date (it would drop about 5 days of rows) |
| The live weather rule (2026-12-15; re-asked 2026-12-19) | At its 6-hour mark the API still served the fill-in, for seven runs of seven. Two 10-minute polls (14–17 Dec) timed 12 switches at +5.84 to +8.34 h after initialisation (median 6.93 h), and no run changed afterwards. Both domains' metadata listed 2 of the 12 runs one poll before the switch, 4 at the same poll, 6 after; `ncep_gfs013`'s alone listed all 12 before. Storing at the listing was safe for 6 of 12; 30 minutes after it, for 12 of 12 (median 7.75 h, max 8.84 h). The metadata's own availability time is backdated | **30 minutes after both domains' metadata list the run:** every 5 minutes the worker reads both domains' `meta.json`; a run is fetched and stored 30 minutes after both list it, never before `run_init` + 6 h, with `available_at` = the time of the check that stores it. First decided without the wait (2026-12-15, on the first poll's four runs); re-asked when the second poll found two runs listed before the switch. Rejected: storing at the listing; a fixed 9-hour delay (safe for the 12, but a later run would be stored as fill-in, silently); detecting the switch in the data (more code, and no reference after downtime) |
| The backfill's weather delay (2026-12-15) | Rows fetched for the backfill cannot show when each run became usable. M2's 8-hour sensitivity on the holdout: C's pooled MAE 314.1 against 312.0 MW, the same up to the 6 h lead | **8 hours:** backfill rows are stored with `available_at` = `run_init` + 8 h, the typical live switch and M2's tested setting; the live delay per run is reported beside it. Step 2 fixes where the layers meet: issue times up to 30 Sep 2026 23:30 NEM keep M2's stored rows (O2 reproduces them), and no backfilled issue time reads a 6-hour row. The retrains from 2026-11-01 train on the rows as stored. Rejected: the frozen 6 h (it would flatter the backfilled half of P). **Re-asked 2026-12-19, kept:** near the live rule's median on the 12 timed runs (7.75 h); 1 of 12 switched after 8 h (+8.34 h). Rejected: 9 h |
| Disclosure (2026-12-15) | M2's headline, and M3's intervals built on it, assumed every run usable 6 h after initialisation | **A note in the README's M2 section at step 8,** citing M2's 8-hour sensitivity and `docs/m7_spike.md` §2; the M7 report says it too; the frozen reports are unchanged. Rejected: the note now (it would make the running API image stale); M7's documents only |
| More evidence (2026-12-15) | Four switches timed | **A second 48-hour poll** (15 Dec 05:10 → 17 Dec 05:30 UTC) while step 2 is built; if a run switches after both domains' metadata list it, the rule is re-asked. **A live refetch alarm,** `weather_revised` (§2.5). **Outcome:** 290 polls, no gap over 11 minutes, 8 more switches timed; two runs were listed before the switch, and the rule was re-asked (above) |

**Decided in step 2's question round (2026-12-19; the user chose every recommendation).** M2 had already stored post-holdout rows. GFS: 7,110 rows from the runs 30 Sep 12Z → 30 Oct 12Z UTC, fetched 8 Nov 2026 and labelled `run_init` + 6 h. ERA5: all of October 2026, fetched 8 Nov. Market and generation: 1 Oct 2026 NEM, from the daily archive. `weather_forecasts` keeps one row per (site, offset, valid hour), so a row can carry only one `available_at`.

| Topic | Found | Decision |
|---|---|---|
| Where the GFS layers meet | A split by run gives every issue time exactly its own rule. No holdout issue time (the last is 30 Sep 23:30 NEM = 13:30 UTC) can read a run from 30 Sep 12Z on: its 6-hour mark is 18:00 UTC. Every run up to 30 Sep 06Z is usable under 8 h by 14:00 UTC, the first issue time of P, so P's issue times read M2's 6-hour rows of those runs exactly as an 8-hour rule would | **The layers meet at the run initialised 30 Sep 2026 12Z:** earlier runs stay M2's; from it on, runs belong to P's as-received layer. Migration 0010 moves M2's 7,110 rows of those runs into the fetch log (kept, with their fetch time and ingestion run), and the backfill loader refetches those runs with `available_at` = `run_init` + 8 h. The 8 Nov copy against the new fetch is a revision check. A test checks that the features of issue times on both sides of the split equal those of each side's own rule. Rejected: relabelling the rows in place (P's first month would keep M2's ingestion run and an edited label); a separate table with a split at the issue time (retrains would need a stitched loader instead of the frozen one) |
| M2's other post-holdout rows | Market and generation for 1 Oct 2026 NEM come from the daily archive file the backfill reads (SHA-256 recorded), and the holdout's last day used them as actuals. ERA5 has no availability label | **Kept as P's first rows:** the trigger protects them from migration 0010 on, and the market and ERA5 backfills continue from where they end. ERA5's October is refetched once into the fetch log, which shows any revision since 8 Nov. Rejected: deleting and reloading them (the same values for the market; a risk to O2 for nothing) |
| How a weather row records its rule | M2's `weather_run_timing` check assumes one fixed delay | **A column `availability_rule` on `weather_forecasts`:** `fixed_6h` (M2's rows), `fixed_8h` (the backfill), `meta_30min` (live); and each ingestion run records its source (`open_meteo_backfill`, `open_meteo_live`). The data check and the live delay report read the rule directly; the frozen loader names its columns and ignores it. Rejected: the source alone (every check and report would need a join) |
| Refetches and revisions | Refetches: GFS about 6 h after storing (`weather_revised`), at the judgment; ERA5 (preliminary values can be revised) | **A fetch log with full copies:** tables `weather_forecast_fetches` and `weather_observation_fetches` hold every other fetch of a stored key (key, `fetched_at`, ingestion run, values). The stored rows never change; the alarm and the revision report compare by SQL. About 240 GFS rows a day for the 6-hour refetch (5 sites × 2 offsets × 6 hours × 4 runs). Rejected: the differences only (a matching refetch would keep nothing to recheck); raw responses on the SSD (comparisons need a parser) |

**Decided in step 3's question round (2026-12-20; the user chose the recommendation).** Measured in a container built from the API image (Linux, the same `uv.lock`) and on the host; [`docs/m7_spike.md`](../m7_spike.md) §8.

| Topic | Measured | Decision |
|---|---|---|
| Where the worker and the retrains run | **In the container:** a 2026-08-01 C refit gave `holdout_main`'s rows, choices, tree counts, trees and fold forecasts (2,928 issue times), but the candidates' early-stopping MAEs differed in the last digits (9–15 of 16 per band, relative ≤ 4.3e-15), also with 12 OpenMP threads, and between two container runs (6 of 16). CQR reproduced runs 86 and 97 exactly (bounds, 156 selections, 3,744 scores). v2 kept its tiers, events and month models, but its scores differed in the last bits (D6 on 404,753 of 420,768 development rows; 963 + 64 p-values). **On the host:** all of it equal, v2's holdout part (run 108) and CQR's (run 97) included. Container times varied about fourfold between identical runs (the VM's CPUs include slow cores) | **The worker runs on the host:** a launchd agent, which the user installs (like the watcher), runs the cycles and the retrains from a git worktree pinned at the go-live commit, so edits to the working checkout do not reach it; a code change after go-live moves the worktree and is listed (§3.1). Postgres, the API and the dashboard stay in Compose. O2 and O1's batch rerun run on the host too. Rejected: the worker in Compose with O2 amended before it runs (the model, tiers, events and month models judged exactly, the score bits and early-stopping MAEs reported), a disclosed change to a pre-registered criterion |

**Decided in step 4's question round (2026-12-21; the user chose every recommendation).** No measurement was new; the numbers are step 1's.

| Topic | Found | Decision |
|---|---|---|
| When the backfill runs, and from which commit | The backfill stores only GFS runs at least a day old (step 2). Whichever of the backfill and the live poller started last, about the last day of backfilled issue times would read older weather. Built in step 4, the backfill would also exist before monitoring, and a later change to the cycle code would leave it on another commit than live | **Feeds first:** in step 4 the launchd worker (the user installs it) starts with the feeds only: dispatch every 5 minutes, GFS by the live rule, ERA5 daily. It publishes nothing. GFS runs usable under 8 h before the feeds' first metadata read stay the backfill's (stored once a day old, at `run_init` + 8 h); every later run follows the live rule. **At go-live (step 6),** `gridcast live-backfill` runs once from the go-live commit and publishes every issue time from 1 Oct 2026; then the worker's cycles start, and the first issue time they publish opens L. All of P comes from one commit, and no post-holdout forecast exists before monitoring is built. Step 4 tests the engine on a copy of the database. Rejected: the backfill in step 4, from that step's commit; everything at go-live (go-live would wait about a day for the newest GFS runs) |
| v2 over the backfill | Live, v2 reruns in full at every issue time (61.8 s in step 1). At every backfilled issue time that would add about 70–80 h | **Once over the backfilled period** (about a minute), after the backfill's forecasts. The detectors are causal (M4's A5), so it should equal a run at each issue time: a test checks scores, p-values and tiers bit for bit at a sample of backfilled issue times. Its events are those at the backfill's end. Rejected: every backfilled issue time |
| How live v2 events are published | Alerts at most 30 minutes apart form one event (`merge_gap_minutes`), so an event open at one issue time can grow at the next. `anomalies` holds one row per event | **When closed:** an event is published once it can no longer grow (an alert-free 30 minutes after its last alert has been scored), then never changed, so published rows stay append-only and O1 compares them exactly. It appears 30–60 minutes after its last alert. Each cycle stores the scores, p-values and tiers of the intervals it scored (for O1 and the alert-rate monitor), and the Monitoring page shows open alerts from them. Rejected: a new version of every open event at each issue time; updating an open event's row |
| Retrains while serving (a default, not asked) | A retrain took 77 min on the host (2026-11-01: C 19 min, QR 58 min), against a 10-minute cycle budget | The worker starts each retrain as a child process (`gridcast live-retrain`) and keeps serving with the previous quarter's models until the new rows are stored |

**Decided in step 5's question round (2026-12-23; the user chose every recommendation).** Before anything was built, the planned rules were run over the development and holdout outputs (`scripts/spikes/m7/alarm_rates.py`, [`docs/m7_spike.md`](../m7_spike.md) §9); nothing after 30 Sep 2026 was read. `accuracy` and `coverage` stay as planned.

| Topic | Found | Decision |
|---|---|---|
| `alert_rate` | A1's band [0.5%, 2%] is met by every v2 detector over the holdout's year, but not over 28 days: on all 338 holdout days with a full window, at least one detector was outside it | **An upper limit per detector:** the 99th percentile of its own 28-day shares over its scored development period and the holdout. No lower limit: a quiet 28 days is normal. Rejected: the share shown without an alarm; the planned band. A1 itself, over P, is unchanged |
| `drift` | The last 7 days against the whole training window gave a PSI ≥ 0.25 on 68% (demand), 88% (temperature) and 99% (price) of the holdout's days: mostly the season | **The same season, 28 days,** for demand and the GFS temperature C reads (C has no price feature), limits at the holdout's 95th percentiles; shown, never notified. Rejected: numbers without a limit; the planned rule |
| `weather_stale`, `retrain_overdue` | A healthy GFS run is replaced 6 h + 7.75 h (median; step 1) after its initialisation, so a 12 h age fires on a healthy feed; retrains wait 5–6 days for ERA5 (step 1), so 6 h after the date opens at every retrain | **Both corrected:** 12 h since a run last became usable; 6 h after ERA5 covers the cutoff, or 10 days after the date |
| Where step 5 is built | The session moved to the worker's worktree, whose agent is not installed | On branch `m7-step5-monitoring`, in that worktree. **`make live-install` must wait** until the worktree is pinned to a commit again |

Defaults, not asked: `disk_low` (the system disk filled on 2026-12-21, step 4b); the daily alarms act on the newest complete NEM day only, so the backfill's past days open none; every alarm but `drift` is notified.

**Decided in step 6's question round (2026-12-23).** The user chose the recommendation on the alert limits, O5 and go-live, and a stricter course than the recommended one on macOS. Nothing after 30 Sep 2026 was read beyond row counts.

| Topic | Found | Decision |
|---|---|---|
| `alert_rate`'s history | The 10.1% quoted in step 5's round came from another rule: limits from development alone, from October 2023. With the rule as decided (development and holdout together), the limits fire on none of the 338 holdout days, whether the history starts in 2022 or in October 2023 (spike §9) | **Kept as built:** the whole scored history. The price detectors' limits include 2022's crisis, so an alarm there means something rarer. Rejected: from October 2023 (price limits about 18% lower); development only from October 2023 (34 of 338 holdout days, all price volatility) |
| macOS during P | The Mac installs macOS updates by itself, 27.3.1 is waiting, FileVault holds a restarted Mac at the login window, and Docker does not start at login. C, QR and CQR's holdout runs were made on 27.2 and reproduced on 27.2.1 (O2); 27.3.1 is untested. LightGBM loads Homebrew's `libomp` (23.1.5), which `uv.lock` does not pin | **Update to 27.3.1 before go-live, then hold it.** Before: the database, the artifacts and the environment backed up, and O2 made repeatable on isolated copies (`gridcast o2-repeat`), the live model batch only read. After: O2 repeated in full (C, QR, CQR, v2); **any failed check blocks go-live** and is reported. Then automatic macOS installs off, background security updates on, Docker at login, FileVault kept, and recovery after a restart verified. Until the judgment, each critical security update is reviewed on its own, installed by hand at a chosen time, followed by O2's repeat, and listed with every other change of the environment (`libomp` included). Automatic updates return after the judgment. Rejected: staying on 27.2.1 (recommended); automatic updates |
| O5 | It passed at `fca470a`; two fixes to the cycle's, the backfill's and the weather loader's code came after | **Run again at the go-live commit;** go-live waits for a pass. The report shows both runs and why there are two |
| Go-live and the clock | About 4,000 issue times to backfill, 1.5 to 2.5 hours by step 4's trials | **As soon as the checks above pass,** run by Claude, stopping at any failure. **The clock starts at the first NEM midnight at least 7 full days after the first live cycle's issue time,** whatever happens in the burn-in |

**Decided in step 6's second question round (2026-12-28; the user chose every recommendation).** The `weather_revised` alarm found two live runs stored with wrong values before go-live. Measurements in [`docs/m7_spike.md`](../m7_spike.md) §2.2: counts and times only.

| Topic | Found | Decision |
|---|---|---|
| The live weather rule | 2 of the 21 live runs refetched by 28 Dec 03:29 UTC (24 Dec 18Z, stored at +6.59 h; 25 Dec 00Z, at +6.26 h) differ from their refetch in all 60 rows; the other 19 in none. Most likely both were stored before the API had switched. A third poll timed 8 more switches, 20 in all: +5.84 to +8.34 h. The metadata listed 3 of the 20 before the switch | **Never before `run_init` + 9 h,** still 30 minutes after both domains' metadata list the run (`live.gfs_meta.min_delay_hours`; rows labelled `meta_30min_9h`). Later than all 20 timed switches; **not shown to be enough for the two bad runs,** whose switch was not timed. `weather_revised` catches a later one, and the report counts them. Rejected: 13 h; detecting the switch in the data; the rule unchanged |
| The two runs stored too early | Nothing had been published from them; the backfill and the 2027-02-01 retrain would read them | **Moved and replaced (migration 0014):** the 120 rows go to the fetch log (`early_fetch`, with the time and ingestion run they were stored with), and the refetched values take their place, usable from the refetch, the first time they are known to have been held. Rejected: keeping them, disclosed |
| The backfill's weather delay | 19 of the 20 timed switches came within 8 h, one at +8.34 h | **Kept at 8 h** (M2's tested setting), so backfilled forecasts can read a run up to about an hour earlier than live ones. The report states it. Rejected: 9 h there too, which would change 332 protected runs |

## 2. Design

### 2.1 The cycle

The worker runs on NEM time (UTC+10, no daylight saving), as AEMO does.

- **Every 5 minutes** it fetches the new dispatch report files from NEMWeb's current reports. Demand, price, the M4 supply columns (wind, solar, UIGF, dispatchable, battery) and the price flags go into the as-received layer. **Step 1:** it also reads both GFS domains' metadata, and stores the rows of any run that both have listed for 30 minutes, with `available_at` = the time of that check (§1, "Decided in step 1").
- **At each issue time *o*** (:00 and :30), once the interval ending at *o* is stored:
  1. fetch the GFS rows of any run that has become usable (step 1: both domains' metadata have listed it for 30 minutes; step 6: and it is at least 9 h old), if the 5-minute check has not;
  2. build the features from the as-received rows stored so far, through the frozen milestone 2 code;
  3. forecast with LightGBM C (four lead bands) and the six QR quantiles, compute the CQR intervals and rearrange them, and compute the price baselines;
  4. publish everything for *o*, read it back bit-exactly, and record the cycle: start, publication time, the latest `loaded_at` among its inputs, and the models that served it.
- **The anomaly detectors** score each new 5-minute interval with the frozen v2 recipe. Whether they run every 5 minutes or once per issue time is decided in step 1, from a measurement. Alert latency is reported only. **Step 1: once per issue time,** after the forecast (§1, "Decided in step 1"). **Step 4:** a live event is published once it is closed; the backfill runs v2 once over its period (§1, "Decided in step 4").
- **The go-live sequence (step 4).** The worker's feeds start in step 4, publishing nothing. At go-live, `gridcast live-backfill` publishes every issue time from 1 Oct 2026 up to the latest completed one, from the go-live commit; then the worker's cycles start. Issue times published by the backfill are the backfill's; the first issue time published by a cycle opens L.
- **Rerun or incremental?** The frozen CQR and the v2 detectors are written as streams over the whole history, from 2022. Step 1 measures a whole rerun at today's length. If it fits comfortably inside the 10-minute budget, every cycle reruns the frozen code. If not, an incremental driver carries their state forward, built from the frozen functions and tested equal to the batch run. Either way, O1 judges the result. **Step 1:** v2 reruns in full (61.8 s); CQR takes the incremental driver (a whole rerun took 611.8 s).
- **After downtime,** the worker catches up the missed issue times in order. It uses the current reports, which hold about two days, or else the daily archive, which is published the day after (**step 1:** at about 01:00 NEM two days after the day, so a gap of more than about 47 hours waits for it). Each caught-up forecast still uses only the data available at its issue time (§2.2), but it counts as late for O4.

### 2.2 Data layers (migration 0010)

- **As received** (`market_intervals`, `generation_intervals` and `weather_forecasts`, from 1 Oct 2026 NEM):
  - each ingestion records its source (`nemweb_daily`, `nemweb_current`, `open_meteo_backfill` or `open_meteo_live`) in `ingestion_runs`, and each row its `loaded_at`;
  - a trigger refuses any update or delete of these rows.
  - **Step 2:** for GFS, "from 1 Oct" means the runs initialised from 30 Sep 2026 12Z UTC (§1, "Decided in step 2"), and each row records its `availability_rule`. M2's rows of 1 Oct NEM (market, generation) and of October (ERA5) are kept as the layer's first rows. Every other fetch of a stored weather key goes to the fetch log (`weather_forecast_fetches`, `weather_observation_fetches`), full copies.
  - The live and backfill feature inputs are these rows, filtered at each cycle to those stored by then. The filtering is done in new code, since the frozen loader cannot filter, and a test shows it gives the frozen loader's result on pre-holdout data.
  - **Added in step 1: ERA5** (`weather_observations`, the frozen variables, from Open-Meteo's archive API) joins this layer under the same rules, fetched daily as it appears (about 5 days late). The retrains need it (§2.3), M2's feature loader refuses to run without observations, and M4's event evidence quotes it. A later refetch that differs (ERA5's preliminary values can be revised) is a revision, reported, never written over.
- **Official** (`market_official`, `generation_official`): MMSDM's monthly files for Oct 2026 → Feb 2027, loaded when each month is published. Milestone 1's MMSDM ingestion is guarded so that it can no longer replace post-holdout rows of the as-received layer.
- **Run records:** `live_cycles` (one row per issue time attempt) and `monitor_alarms` (one row per alarm: kind, opened, closed, detail, when notified). **Moved to step 4** (migration 0011), with the cycle that writes them. **Step 4a:** migration 0011 holds the worker's ticks (`live_ticks`, insert-only, its heartbeat in feeds-only mode); the cycles' records come with the cycle (0012).
- **Data checks:** milestone 1's checks run on the as-received layer, plus a revision check (as received against official) once an official month is loaded.
  - **As built (step 2):** `gridcast dq-received` runs the M1–M4 value checks over the layer's rows; `weather_run_timing` judges each GFS row by its `availability_rule` (`meta_30min`, and from step 6 `meta_30min_9h`, against the recorded metadata listings). New: gaps in the market and supply rows, in the GFS runs and in ERA5, each up to the latest stored row; revisions (as received against official, and the fetch logs against the stored rows), reported as warnings. Milestone 1's own run (`gridcast dq`) leaves the layer's rows alone.

### 2.3 Models and the continuation

- **Point (C) and QR:** the 2026-08-01 retrain is refitted with the frozen recipe. Its fit records and its forecasts for the Aug–Sep 2026 issue times must equal those stored by `holdout_main` (C) and run 92 (QR) exactly. Then the 2026-11-01 retrain is fitted on the as-received layer and stored as a new batch. Later retrains are added to the same batch by the worker.
- **CQR and v2:** a continuous run from the first issue time. Its part up to 30 Sep 2026 must equal the stored holdout outputs exactly: the interval batch of M3's step 6b, and run 108 for v2.
- These checks are O2. Until they pass, no post-holdout forecast is published.
- **Where retrains run** is decided in step 1. A retrain inside the 4 GB, 4-CPU Docker VM may run out of memory or take far longer than on the host. If so, the options are re-asked: raise Docker Desktop's limits (the user's setting), or run retrains as a host job that the worker waits for. **Step 1:** a C retrain peaked at 4.84 GB on the host, above the VM's whole memory, so the user raises Docker Desktop to 16 GB and 8 CPUs; retrains run in Compose. **Step 3:** retrains, like the cycles, run on the host (§1, "Decided in step 3"). **Step 4:** each as a child process of the worker, which keeps serving meanwhile.
- **When a live retrain runs (step 1).** The frozen walk-forward trains C, and QR, on the rows every variant of the main set (A, C, D) can use, and D's features are ERA5 at the target. A live retrain therefore starts only once the as-received ERA5 covers its cutoff (about 5–6 days after its date), with the frozen code unchanged. A test checks that ERA5 reached the cutoff before the fit; the fit record stores the rows C alone could use beside the shared rows, so the report shows the mask removed nothing.

### 2.4 Serving

- **A third split, `post`,** in the serving tables and the API: issue times from 1 Oct 2026, appended at each cycle with milestone 5's bit-exact read-back. `/v1/meta` lists the split. The scorecard shows no post-holdout metric before the judgment.
- **Monitoring endpoints** (`/v1/monitor/…`) serve the cycles, the alarms and the rolling numbers of §2.5. The dashboard draws only what the API serves, as in M6.
- **The dashboard:** the local app opens at the newest issue time, and a fifth page, Monitoring, shows the feeds, the cycles, the alarms, the rolling accuracy and coverage, the alert rate and the drift.
- **The public app is unchanged** until step 8.

### 2.5 Monitoring and alarms

Every rule and threshold below is fixed in `configs/base.yaml` before go-live.

| Alarm | Fires when | Checked |
|---|---|---|
| `dispatch_stale` | The newest stored dispatch interval is more than 15 min old | every 5 min |
| `weather_stale` | No GFS run has become usable for more than 12 h (about two missed runs; step 5) | every 5 min |
| `weather_revised` (step 1) | A stored GFS run, refetched about 6 h after it was stored, differs in any value (the stored rows are never changed) | every 5 min |
| `issue_late` | An issue time is not published 10 min after it, or the newest live one was published later than that. One alarm covers a stall: it stays open until an issue time is on time | every 5 min |
| `cycle_failed` | A cycle raised an error | every cycle |
| `retrain_overdue`, `retrain_failed` | A due retrain is not stored 6 h after the stored ERA5 covers its cutoff, or 10 days after its date in any case (step 5); or it failed | every 5 min |
| `disk_low` (step 5) | Less than 15 GB free on the system disk, or 20 GB on the data root's | every 5 min |
| `worker_silent` | No worker tick with a working `monitor` step for 15 min (step 5), or the database is unreachable (raised by the host watcher) | every minute, on the host |
| `accuracy` | C's rolling 7-day pooled MAE is above the 95th percentile of the holdout's rolling 7-day MAE | daily |
| `coverage` | The served 80% interval's rolling 7-day coverage is outside the 2.5th–97.5th percentiles of the holdout's | daily |
| `alert_rate` | A calibrated v2 detector's rolling 28-day share of p ≤ 0.01 is above the 99th percentile of its own development and holdout values (step 5; no lower limit) | daily |
| `drift` | The last 28 days' PSI against the same season (± 30 days of the year) of the serving retrain's training window is above the holdout's 95th percentile, for demand or C's GFS temperature (step 5; shown on the page, never notified, never triggers a retrain) | daily |

- **The host watcher** is a launchd agent that runs `gridcast monitor-notify` every minute. It reads new and closed alarms from Postgres (127.0.0.1) and posts a macOS notification for each through `osascript`. It raises `worker_silent` itself, so a stopped Docker still notifies. If the Mac is off, nothing can notify, and the gap is recorded afterwards. The user installs the agent (`make notify-install`), because it changes their login items.
- **`make monitor-status`** prints the open alarms, the last cycles and the feeds' ages.

### 2.6 The judgment

Once MMSDM February 2027 is published:
1. load the official months Oct 2026 → Feb 2027, and AEMO's all-runs forecast archives for the benchmark;
2. run `gridcast evaluate-post-holdout` once (locked), on the host, where the worker runs (step 3). It runs O1's batch rerun, collects O2–O5 from their stored records, and scores S1, S2, U1, U2 and A1;
3. write `reports/m7_live.md` with `gridcast report-m7`.

## 3. Success criteria (pre-registered)

**Sets:**
- **P**, the judged period: issue times 1 Oct 2026 00:00 → 28 Feb 2027 23:30 NEM, backfill and live.
- **L**, the live part: issue times in P from the first live cycle on.
- **K**, the clock: issue times in L from the clock start (written here before the burn-in ends) on: **7 Jan 2027 00:00 NEM = 6 Jan 2027 14:00 UTC** (go-live, 30 Dec 2026).

**Pairs scored:** every (issue time in P, lead) pair whose target has an official actual (MMSDM Oct 2026 → Feb 2027 as loaded), on the common mask of the models compared. The pairs left out, whose targets fall in March 2027, are counted in the report.

| Id | Criterion | Pass if |
|---|---|---|
| **O1** | Parity | For every issue time in L, the published point forecast, intervals and price baselines, and the v2 scores, p-values, tiers and events of the intervals scored live, equal a batch rerun at the judgment on the as-received rows stored by each publication time. Exactly: the same float bits, missing in the same places |
| **O2** | Continuity | Before any post-holdout forecast is published, the refitted 2026-08-01 retrain reproduces `holdout_main`'s C fit records and Aug–Sep 2026 forecasts, and run 92's QR ones, exactly; and the continuous CQR and v2 runs equal the stored holdout outputs up to 30 Sep 2026 exactly |
| **O3** | No look-ahead | For every issue time in P, every input used ended by the issue time (market data) or was available by it (weather `available_at`). In L, every input was also stored before the publication. Every milestone 2–4 leakage property test passes (run by the report) |
| **O4** | On time | At least 95% of the issue times in K have their forecast (point, intervals and price baselines) published within 10 minutes. An issue time published late or never, for any reason, counts as late |
| **O5** | Alarms work | Each alarm of §2.5 fires on its injected fault within its stated delay; the feed and pipeline alarms stay silent on a clean replay; a test alarm reaches the watcher's notification command. Run once before go-live (`gridcast monitor-selftest`) |
| **O6** | Judged once | P is judged by a single `gridcast evaluate-post-holdout` run, and the command refuses to run again |
| **S1** | As M2, on P | MAE_C(h) < min over M2's baselines of MAE(h), for every h ∈ [24, 288] |
| **S2** | As M2, on P | pooled MAE_C < mean over h of (min over baselines of MAE(h)) |
| **U1** | As M3, on P, the served intervals | pooled 80% coverage ∈ [78%, 82%] |
| **U2** | As M3, on P, the served intervals | coverage(h) ∈ [75%, 85%] for every h ∈ [1, 288] |
| **A1** | As M4, v2, on P | for every calibrated detector, the share of scored 5-minute intervals in P's days with p ≤ 0.01 lies in [0.5%, 2%], and with p ≤ 0.001 in [0.05%, 0.2%] (12 checks) |

### 3.1 Reporting rules

- The judgment and report commands are committed, with tests on synthetic data, before the judgment runs. Every number in the README comes from `reports/m7_live.md` and the earlier reports.
- **Reported only:**
  - the holdout's level beside each accuracy criterion; the unsorted CQR headline; U3 (sharpness against the baseline intervals);
  - the AEMO benchmark (pre-dispatch and 5-minute pre-dispatch) on P;
  - revisions (as received against official; weather refetched at the judgment);
  - input drift; cycle durations (p50/p95/max); downtime spans; the live weather delay per GFS run, from initialisation to storage (step 1); the burn-in's timeliness; alert latency; the issue times served by the previous quarter's models;
  - the events of P with their evidence (A4's check) and E1's gate results;
  - the live runs found stored too early by their refetch, before and after the 9-hour minimum, and the difference between the backfill's 8 h and the live rule (step 6);
  - any code change after go-live, with its date and whether it changed an output.
- If a criterion fails, the report says so. Nothing is re-run to change a verdict: a fixed bug is shown beside the first result, as in M5 and M6.

### 3.2 What the criteria do not cover

- The correctness of AEMO's or Open-Meteo's data beyond the revision report.
- Price forecasting skill: the price products are baselines.
- Load, concurrency and security beyond binding to 127.0.0.1.
- The Mac's uptime, except through O4.

### 3.3 Disclosures written now

- Every M2–M6 disclosure carries over.
- **Seen during planning:** the NEMWeb listings (file names and counts), and 12 GFS temperatures at the Melbourne site for 12–14 Dec 2026. No post-holdout demand, price, forecast or score.
- **The criteria re-apply M2–M4's thresholds** unchanged. O4's 10 minutes and 95% come from the design (a cycle can start a minute after its issue time), not from a measurement.
- **Monitoring shows rolling accuracy before the judgment** (§1).
- **Live retrains switch models later than the backtests did** (§1).

## 4. Steps (vertical slices; one branch, one commit per logical step)

0. **Plan** (this file, `m7_handoff.md`), and a top note in `m6_handoff.md` that the public-app follow-up is merged.
1. **Spike** (informal; no post-holdout score). Measure:
   - a current-report file against the same intervals in the daily archive (equal?);
   - the weather rule: rows fetched as soon as their run is usable, refetched a day later (equal?);
   - a whole CQR rerun and a whole v2 rerun at today's length, and one cycle's forecast time;
   - the memory and time of a C retrain and a QR retrain inside the Docker VM.
   Then decide rerun or incremental (§2.1), the anomaly cadence, and where retrains run. A question round follows if a measurement changes a decision or an estimate.

   **Outcome (2026-12-13/14, [`docs/m7_spike.md`](../m7_spike.md)):** the current reports equal the daily archive (12 Dec 2026: 288 intervals, every column; the inner zips byte-identical). A whole CQR rerun took 611.8 s and a whole v2 rerun 61.8 s; one cycle's forecast 4.5 s. A C retrain took 708 s at a 4.84 GB peak on the host and reproduced `holdout_main` exactly; it was not run in the VM, whose memory it exceeds. Found on the way: retrains need ERA5, and the 6-hour weather rule does not hold live. Decisions: §1, "Decided in step 1". The live weather rule followed a 10-minute poll and a second question round (2026-12-15): live, a run is stored 30 minutes after both GFS domains' metadata list it (re-asked 2026-12-19, after a second poll found two runs listed before the switch); the backfill assumes 8 h; `weather_revised` alarms on a refetch that differs.
2. **Data:** migration 0010, the as-received loaders (daily archive, current reports, weather by the rule, ERA5), the official loader and the guard on milestone 1's ingestion, the data checks; the backfill ingestion from 1 Oct 2026 to now. **Question round (2026-12-19):** where the layers meet, M2's post-holdout rows, the rule label and the fetch log (§1, "Decided in step 2").

   **Outcome (2026-12-19; commits 2a–2e):**
   - **Built:** migration 0010; the `live:` config section, checked against the backtest at load; the guard (milestone 1, 2 and 4 loaders refuse any day from 1 Oct 2026); the loaders (`gridcast ingest-received`, `refetch-era5`, `ingest-official`); the checks (`gridcast dq-received`). Rows are only added: a batch whose key is stored with other values fails.
   - **Decided while building:**
     - the backfill stores only GFS runs at least a day old;
     - live, a run whose listing was missed is stored late, with `available_at` = the time it is stored;
     - ERA5 stores only complete, consecutive hours;
     - the database's rule constraint covers M7's rules only, since M2's own tests write wrong 6-hour rows on purpose; M2's rows keep M2's guards (validation on load, `weather_run_timing`);
     - the insert-only triggers do not cover TRUNCATE.
   - **Migration 0010 on the main database:** `weather_forecasts` 440,650 → 433,540 rows; M2's 7,110 rows of the runs from 30 Sep 12Z are in `weather_forecast_fetches` (`m2_fetch`). A dump of the table taken before it is at `<data root>/backups/weather_forecasts_pre_0010_20261219.dump`.
   - **The backfill (to 19 Dec 01:55 NEM):**
     - market rows have no gap from 1 Oct 00:05 NEM: 22,464 intervals from the daily archive (with M2's 1 Oct), then 311 from the current reports, each with the 4 supply kinds;
     - GFS: 313 runs (30 Sep 12Z → 17 Dec 12Z), 18,780 rows at `fixed_8h`, every run complete;
     - ERA5: 5,085 new rows (31 Oct 15:00 → 12 Dec 23:00 UTC), after M2's 3,725 of October.
   - **Official:** MMSDM October and November 2026 are published and loaded (17,568 intervals, 70,272 supply rows).
   - **Revisions:**
     - the 8 Nov copy of the 7,110 GFS values against the backfill's refetch: none differ;
     - ERA5's October refetched (3,725 values): none differ;
     - as received against official: 171 intervals differ, all in `price_status` (NOT FIRM in the daily archive, FIRM in MMSDM); no price, demand or supply value differs.
   - **Checks:** `dq-received` has no failure. Three warnings:
     - `price_not_firm` 271 (all from the daily archive; the 100 in December have no official month yet);
     - `received_revisions` 171 (above);
     - `generation_above_uigf` 10 (solar, up to 34.2 MW; milestone 1's run shows 707 over the history).
     Milestone 1's run is unchanged except `daily_report_days` 288 → 0: 1 Oct is now the layer's.
3. **The continuation (O2):** the refits and the 2026-11-01 retrain (C and QR), and the continuous CQR and v2 runs, with their reproduction checks. Nothing is scored.
   **O2 passed (2026-12-19/20, on the host; live model batch `cd74f5ca-97f4-4f4f-a015-7e889cb00f49`, `model_runs` 111–114; logs in `<data root>/interim/m7_step3_o2/`).** Nothing post-holdout was computed for it.
   - `gridcast live-continuity` (the 2026-08-01 refit): **C** equals `holdout_main` (4 fit records; 2,928 issue times, 843,264 forecast values; the 4 model files byte for byte). **QR** equals run 92 (4 band records; 5,902,848 values: the six sorted quantiles and the crossing flags; the 24 model files byte for byte). 13,541 s in all (C 22 min, QR 3.4 h), peak 3.27 GB. QR took longer than the holdout logs' 51–67 min per retrain: the lower quantiles of the 73–288 band took up to 43 min each. The 2026-11-01 retrain's QR, on more data, took 58 min, so the slowdown is not the recipe's; its cause was not isolated (this session started nothing else while it ran).
   - `gridcast live-continuity-streams`: **CQR** through the incremental driver (frozen order statistics, then the window provider from 28 Sep 2026 14:00 UTC after a save and load) equals run 86 (65,691,648 development bounds, 108 selections) and run 97 (30,274,560 holdout bounds, 156 selections, all 3,744 selection scores bit for bit); the served models' mask equals the nine-model mask at every level; each level's state is saved at 30 Sep 2026 13:30 UTC. 443, 252 and 210 s per level, peak 5.44 GB. **v2** under the live split equals run 106 (420,768 development intervals, 47 month models, 994 events) and run 108 (525,888 intervals, 59 month models, 133 events; the events without M4's evidence, which the live run does not compute). 52 s.
   - Before the 2026-11-01 retrain, `gridcast dq-received` found no failure (warnings as in step 2: `price_not_firm` 271, `received_revisions` 171, `generation_above_uigf` 10).
   - **The 2026-11-01 retrain is stored** (`gridcast live-retrain 2026-11-01`, launched at `dcd854d` on the as-received layer; cutoff 31 Oct 2026 14:00 UTC): `model_runs` 115 (C) and 116 (QR) in the same batch, both `success`. ERA5 covered the cutoff at every site (the earliest site's last hour: 12 Dec 2026 23:00 UTC). Check `qr_point_refit` passed: the point model that the QR run refits from the stored setting and tree count gives the new C retrain's forecasts at the 48 issue times of 1 Nov 2026. Training rows: 8,524,704 in the sample, 8,429,344 usable on C's own mask and on the shared A/C/D mask alike. 4,637 s in all (C 1,164 s, QR 3,467 s), peak 4.64 GB. Its forecasts were neither scored nor compared with any outcome.
4. **The live engine and the backfill:** the cycle, publishing to the `post` split, the worker as a launchd agent on the host (step 3; `make live-install`, which the user runs) and its Make targets, retrain automation; the backfill from 1 Oct 2026 through the same cycle code. API (`post` split, monitoring endpoints, regenerated OpenAPI contract) and dashboard (the Monitoring page). **Question round (2026-12-21):** the feeds start in this step and publish nothing; the backfill itself runs at go-live; v2 runs once over the backfill; live events are published when closed (§1, "Decided in step 4"). The engine is tested on a copy of the database.

   **4a, the feeds (2026-12-21):**
   - **Built:** `src/gridcast/live/worker.py` (the loop, its feed steps, the tick records, the lock); `gridcast live-worker` (feeds only for now) and `gridcast live-status`; migration 0011 (`live_ticks`); the handover in `live/weather.py`; the 6-hour GFS refetch (`due_refetches`); `dispatch.ingest_archive_gaps`, shared with `ingest-received`; `scripts/live/` (the launchd entry point, the worktree and install scripts, the agent template); `make live-worktree`, `live-install`, `live-uninstall`, `live-status`, `live-logs`.
   - **The loop:** a tick every 5 minutes at 20 s past the boundary; the current reports, both GFS domains' metadata, the live rule's runs, the backfill's runs up to the handover and the refetches at every tick; the daily archive and ERA5 hourly. A failing step is recorded and the others still run; a tick that cannot be recorded is logged. One worker per database (a Postgres advisory lock). The worktree has its own environment, synced from its `uv.lock` with the same groups as the checkout where O2 passed, and links the checkout's `.env`; logs go to `~/Library/Logs/gridcast/`.
   - **Build order for the rest of step 4 (2026-12-21):**
     - **4b, the cycle's forecasts:** load a live retrain's C and QR models from its stored files (tree counts and feature names checked); the retrain serving an issue time is the newest *stored* one at or before its date, so the backfill switches at the date and live retrains switch once stored; the series context padded 24 h past the newest stored interval (empty rows, so the newest issue time has its targets; the frozen features read nothing after the origin); C, the six QR quantiles (sorted as stored), M2's three demand baselines (the CQR mask) and M1's two price baselines; each CQR level stepped once per issue time, in order, never skipping one (the driver requires it), with `known_y` from the series. **A host check before anything is published:** the cycle code, on market data cut at each issue time, reproduces the holdout's last day: C equals `holdout_main`, QR equals run 92, and the CQR bounds (the driver resumed from a replay saved a day earlier) equal run 97.
     - **4b, built (2026-12-21):** `src/gridcast/live/forecast.py` (the models loaded from their stored files with their tree counts and feature names checked; the context padded with one empty row 24 h past the last issue time; C, QR, the served mask, the price baselines, `known_y`) and `gridcast live-cycle-check` (`live/cycle_check.py`; read only, the result written to `live/cycle_check.json` under the data root with its commit). Its comparisons, all bit for bit: C against `holdout_main`, the six sorted quantiles against run 92, the served mask and `known_y` against `holdout_main`'s batch, the CQR bounds of each level against run 97, all at the holdout's last 48 issue times; the two price baselines against M1's batch at *its* last 48 issue times (it ends 29 Sep 14:00 UTC, a day before the holdout).
     - **A dry run on two issue times (before the recorded run)** found two things, both fixed: the CQR driver's `known_y` must be the actuals rounded to float32 (M2's batches stored them so, and the frozen CQR and step 3's replay read those; the database holds double precision), and M1's batch does not reach the holdout's last day. C, QR, the served mask and the CQR bounds already matched. It also filled the system disk: the replayed CQR states went to the system temporary folder while the replay held 5–6 GB in memory, and Docker Desktop (whose disk image holds Postgres) stopped; Postgres recovered on restart (212 kB of WAL replayed). The check now writes its temporary states under the data root.
     - **The host check passed (2026-12-21, commit `a6407c8`, `gridcast live-cycle-check`):** at the holdout's last 48 issue times (29 Sep 14:00 to 30 Sep 13:30 UTC, served by the 2026-08-01 refit), every comparison bit for bit with nothing differing: C 13,824 values, the sorted quantiles 82,944, the served mask 13,824, `known_y` 13,824, the CQR bounds 82,944 (three levels, both sides); the price baselines 13,824 each at M1's last 48 issue times (28 Sep 14:30 to 29 Sep 14:00 UTC). Seconds: forecasts 164 (one market read and context per issue time), price 8, the three CQR replays 702; peak memory 7.4 GB. The result is `live/cycle_check.json` under the data root.
     - **4c, publishing:** migration 0012 (the `post` split in `publications` and `anomalies`, `live_cycles`, the post runs), the rows of each issue time inserted and read back bit for bit, the CQR states saved per issue time so a restart resumes from the last published one; the worker's `full` mode; `gridcast live-backfill`; v2 live (once per cycle, its interval scores stored, events published when closed) and once over the backfill; retrains as a child process.
     - **4c, the publishing engine (built 2026-12-21; not yet run on the main database):**
       - **Migration 0012:** the split `post` in `publications` and `anomalies`; `post_anomaly_intervals` (v2, below); `post_quantiles` (each cycle's six sorted QR quantiles and whether the pair was served, i.e. C and M2's three demand baselines exist: v2's band reads the outer two on the served pairs with an actual, as M4's band read them on M2's scored pairs); `live_cycles` (one row per published issue time: the serving retrain, the newest stored interval read, the newest GFS run usable and its rule, the rows written, the CQR selections, whether the states were saved, the commit). Published post rows are never changed: UPDATE and DELETE are refused on `live_cycles` and `post_quantiles`, on the post runs' rows of `forecasts`, `forecast_intervals` and `anomalies`, and a post run itself cannot be deleted (its cascade would pass the row checks).
       - **The cycle (`live/cycle.py`):** issue times are published in order, never skipping one; each in one transaction (C and the price baselines into `forecasts`, the rearranged CQR bounds into `forecast_intervals`, the quantiles into `post_quantiles`, the `live_cycles` row), then read back bit for bit (a difference stops the worker). The post runs are five `model_runs` rows (`demand_point`, `demand_interval`, `demand_quantiles`, `price_persistence`, `price_median_profile`) with `config->>'evaluation_set' = 'post'`.
       - **The CQR states:** a save takes about 10 s (three 35 MB files), so they are saved after the commit every cycle live and every 48 cycles in the backfill, replacing the previous ones atomically (under the data root: `live/cqr/<post batch>/`). A restart whose states are behind the last published issue time catches up: it recomputes those issue times, steps the drivers through them and requires every row, the bounds included, to equal the published one bit for bit, then saves. Starting states: step 3's replay (run 113, at 30 Sep 13:30 UTC), copied into the post store with their hashes recorded.
       - **`gridcast live-backfill` (`live/backfill.py`):** every issue time from `live.start` to the newest one the stored market reaches, forecast from one read of the database; 20 of them (seed 704) recomputed with the market cut at the issue time must equal those bit for bit before anything is written; then the post runs (their config holds the end, the seed states and the sample check), the seeded states, and the issue times published. Refused once complete; resumed (catch-up first) if interrupted.
       - **The worker's `full` mode (`live/publisher.py`):** after the feeds, each tick publishes every issue time due since the last published one (the market has an interval at or after it), refusing until the backfill is complete; the drivers stay in memory, and after a failure they are loaded and caught up at the next tick. A catch-up (worker or backfill) recomputes each published issue time with the retrain its cycle recorded (`live_cycles.retrain`), so a retrain stored in the meantime cannot make it differ from what was published.
       - **Tests:** migration 0012's guards, in-order publishing and read-back, a failed cycle storing nothing and leaving the states, catch-up accepting the published rows and refusing altered ones, the worker's cycle step; v2's rows and events published and read back with each cycle, `post_anomaly_intervals`' checks, when an event closes, the summary, the cut-run sample; all pass (unit 974, integration 144).
       - **A trial backfill (2026-12-21, on `gridcast_trial`, a copy of the main database without M5's served rows and AEMO's forecasts; before v2):** 3,796 issue times (30 Sep 14:00 to 18 Dec 15:30 UTC) in 88 min: 1.19 s per issue time (p95 1.21 s), 9.24 s with a state save; about 100 s before the first publish (every issue time's forecasts and the sample check, which passed: 20 issue times, 63,360 values). Interrupted after 134 cycles, it left no partial one (115,776 forecast rows, 134 × 288 × 3).
       - **v2 in the cycles (`live/anomalies.py`).** The user chose (2026-12-21) live events with their own columns, `evidence` `{}` and a one-sentence facts-only summary (tier, span in Melbourne time, categories, lowest p; M4's banned phrases checked); M4's evidence is computed once at the judgment. Rejected: M4's evidence when an event closes (the evidence loader adapted to the post forecasts and the serving retrain's SHAP); core rows now and evidence later in a separate table.
         - Each run is the frozen v2 over the whole series to an issue time, with M4's holdout band, then the published post band (q025 and q975 on the served pairs; step 3 found the served mask equal to the nine-model mask), under P's split (every detector from 1 Oct, NEM time: P's events begin in P, as the holdout's ended with it; the split masks tiers only).
         - Each issue time stores the scores, p-values, window sizes and tiers of the intervals of P ending in its half hour (`post_anomaly_intervals`, one row per detector, the lines with NaN score and p) and publishes the events that close at it, at the first issue time at or after the last alert's end plus 30 minutes (`anomalies`, split `post`, under a sixth post run `anomalies_v2`); `live_cycles.anomalies` records both. All of it in the cycle's transaction, read back bit for bit.
         - One run serves several issue times (the backfill's period; a tick's due issue times): the detectors are causal. The backfill checks it with 10 cut runs (the first issue time of each NEM month, where D6 changes its month model, then a seeded draw): every score, p-value, window size and tier up to the cut, and the events closed by then, bit for bit, before anything is written.
         - **A dry run on the trial copy** (to 18 Dec 15:30): 60.5 s, peak 6.3 GB; 22,770 intervals, 50 events closed, none open. Cut runs at 31 Oct and 30 Nov 14:00 UTC equalled it (13.9 M and 14.1 M values, 18 and 33 events, none differing).
         - **A gap in the as-received series stops v2, and with it the cycle** (the frozen detectors need a complete grid), until the daily archive fills it (at most about two days). The backfill's period has none; step 5's monitoring flags a stalled cycle.
       - **Retrains as a child process (`live/retrains.py`):** each `full` tick, after the cycles, the earliest scheduled retrain after the holdout's whose NEM date has come and that is not stored starts as `gridcast live-retrain <day>` (step 3's command, unchanged) once the as-received ERA5 covers its date (the child checks the exact cutoff), with its output in `live/logs/retrain_<day>.log`; later ticks poll it. A child that ends without storing the retrain fails the step and is started again no sooner than 6 hours later; one stored with a failed check is not served and not restarted (the `retrain_failed` alarm, step 5).
       - **Second trial** (2026-12-21/22; the copy recreated at the amended 0012, code at `0609ad4`; the main database untouched):
         - **Backfill to 5 Oct 14:00:**
           - The forecast sample check passed: 20 issue times, 63,360 values.
           - The v2 sample check passed: 10 cut runs, 136,925,256 values, 34 events, none differing; 52–92 s per cut.
           - Interrupted after 110 cycles (saves at 48 and 96). The database held 110 whole cycles and no partial one.
           - The resume caught up 14 and published 131 more (2 events) in 440 s, peak 7.67 GB.
         - **The worker's cycle step** (`Publisher.run()`, one long catch-up tick: 3,554 issue times due):
           - Interrupted after 156 cycles.
           - The second run caught up the 12 published since the last save (cycle 144), then published 3,399 issue times to 18 Dec 15:30 UTC: 44 events, 0 open. v2 took 120.5 s; 2.18 h in all, about 2 s per cycle, peak 7.39 GB.
         - **The database after both:**
           - 3,796 cycles (241 backfill, 3,555 from the cycle step), no gaps, 79 state saves.
           - The 2026-08-01 retrain served up to 31 Oct 13:30 UTC; 2026-11-01 served from 31 Oct 14:00 UTC (1 Nov NEM).
           - 1,093,248 quantile rows (3,796 × 288), 182,160 v2 rows and 50 events.
           - One fresh v2 run over the whole period (112.7 s) gives every stored v2 row and all 50 events exactly, matching the dry run's 50 despite three interruptions.
     - **4d, serving:** the API (`post` split, refreshed as cycles publish; monitoring endpoints; the OpenAPI contract) and the dashboard's Monitoring page.
       - **Question round (2026-12-22); the user chose every recommendation:**
         - **The post split in the API:** the catalogue finds the six post runs (`model_runs` with `evaluation_set` `post`) and takes the split's extent from `live_cycles`, re-read when older than about 30 s, so a new cycle shows within a minute without a restart. No `publications` rows for post: each cycle's bit-exact read-back plays the role of M5's P1. Rejected: a `publications` row per product and cycle.
         - **Recompute and explain** answer "not available for the post split" at post issue times, and the dashboard hides those two panels there; the API's startup load stays as M5 made it (P's events get M4's evidence, SHAP included, at the judgment). Rejected: the live retrains' boosters and a feature context reloaded as data arrive.
         - **Monitoring in 4d is what is stored now:** worker ticks and feed steps, the published cycles (durations, serving retrain, v2 intervals and events, open events) and the retrain step, in `/v1/monitor/…` and the Monitoring page. Step 5 adds the alarms, rolling accuracy and coverage, the alert rate and drift to both. Rejected: all monitoring in step 5.
       - **Built:**
         - **The live preflight also checks v2's recipe hash** against `anomalies_v2.frozen_config_hash`. Each post run records the frozen hashes it was checked against: C `config_hash`, CQR `interval_config_hash`, QR `qr_config_hash`, and v2 `anomaly_config_hash` with `recipe_version` 2.
         - **The post split in the API.**
           - The catalogue's live part (`load_live`) holds:
             - the six post runs;
             - per product, the issue-time range and row count summed from `live_cycles.rows`, with missing pairs = cycles × 288 − rows;
             - the post anomaly run, refused unless it is `anomalies_v2`, recipe 2, with the frozen hash;
             - the actuals window.
           - The live part is re-read once the last attempt is more than 30 s old. A failed re-read keeps the catalogue as it was and is logged.
           - A post run that fails its check degrades `/health` (check `post`) but leaves M5's dev and holdout events served.
           - `split_of` maps issue times from the live start to `post`. Before the first cycle such an issue time answers 404 ("nothing is published for the post split yet"), not 503.
           - Meta gains `splits.post` and each product's post split (`publication_id` null).
           - The `archive_not_live` disclosure keeps its key; its text says the post split is published live once a cycle exists.
           - Recompute and explain answer 404 at post issue times.
           - Live events carry `evidence` `{}` (described in the schema).
         - **Monitoring endpoints** (`api/monitor.py`; read on every request, empty before migrations 0011 and 0012):
           - `/v1/monitor/status` serves:
             - the latest tick;
             - each step's last result, last success (within 7 days) and 24-hour runs and failures;
             - the feeds' newest rows: dispatch, generation, official, GFS run and usable time, ERA5 at every site;
             - the cycle counts with the next issue time, the events, and the open events at the end of the newest cycle's v2 run;
             - the stored live retrains, the serving one, the next scheduled and any due.
           - `/v1/monitor/cycles` (≤ 7 days) and `/v1/monitor/ticks` (≤ 2 days) default to the last 24 hours.
           - The 422 table and the no-500 search cover them.
           - `docs/openapi.json` was regenerated. Every change is additive except `publication_id`, which is now nullable.
         - **The dashboard.**
           - From the API, the cache keeps only replies that can no longer change (`settled`):
             - a forecast, an explanation or an event once served;
             - an evolution once it holds the newest issue time before its target;
             - a NEM day of actuals once all 288 intervals are stored.
           - Meta, health, monitoring and the event list are fetched on every run. A snapshot still keeps every reply below 500.
           - The Monitoring page is offered only from the API, never exported to a snapshot. It shows:
             - four metrics: the last tick, the newest issue time, the cycles, and the serving retrain;
             - tables of the feeds, the steps, the failed ticks and the retrains;
             - the last 24 hours of cycle wall times, with state saves marked.
           - The explain page shows a note at post issue times.
           - The smoke check adds a post moment and the Monitoring page; an explanation's post note is not a failure.
         - **Tests:** unit 1,005 passed; integration `test_api_post.py` (the split appearing after the refresh interval, post forecasts, events and refusals, the monitoring endpoints on stored ticks and cycles).
         - **A test fix:** the first full integration run since `0609ad4` failed 24 later tests with "I/O operation on closed file". That commit's `ingest-received` lock test runs the CLI under `CliRunner`. The CLI configures logging to the stderr of the moment, and structlog caches its loggers. The test now stubs the CLI's logging setup.
         - **On the trial copy** (read-only):
           - `/v1/monitor/status` took 0.08 s with 1,491 cycles published.
           - Its post anomaly run predates the recorded hashes, so `/health` was degraded with that reason while the dev and holdout events served.
           - The dashboard smoke against the API on the copy (uvicorn, port 8765) passed 27 of 30 page runs:
             - forecast, anomaly and evolution pages at dev, holdout and post moments (including 17 Oct and 3 Nov 2026);
             - the post note on the explain page;
             - the Monitoring page with its chart, in 0.20 s.
           - The 3 failures were the explain page at dev and holdout moments: the copy was made without the data of `forecasts`, so M2's stored forecasts are not in it.
         - **Tests:** integration 148 passed (the full suite).
   - **Trial** (one tick from the uncommitted tree against the emptied test database, the real sources): 745 s, every step ok. It stored the market and supply rows from 1 Oct (the daily archive, then two days of current reports; 576 report files at NEMWeb's one request a second took most of the time), completed two days the current reports had half filled (118 intervals already stored, none changed), 323 GFS runs under the backfill rule up to the handover's day-old limit, and ERA5 to 15 Dec 23:00 UTC. A steady tick fetches one report file.
5. **Monitoring:** the checks and alarms, the thresholds from the holdout (config), `make monitor-status`, the host watcher (`make notify-install`), and `gridcast monitor-selftest`. Its run (O5) is stored before go-live.
   - **Build order (2026-12-23):** 5a the metrics and their limits; 5b the alarms (migration 0013, the worker's `monitor` step); 5c the host watcher; 5d the API and the Monitoring page; 5e `gridcast monitor-selftest` and its stored run (O5).
   - **5a, the metrics and limits (2026-12-23):** `src/gridcast/live/metrics.py` computes each metric per NEM day for the live period and for the seen data alike; `gridcast monitor-limits` recomputes the limits in `configs/base.yaml` (`live.monitor`) and fails if one differs. **With these limits,** `accuracy` would have fired on 5.3% of the holdout's days and 2.9% of development's (October to February: 10.3% and 7.2%), `coverage` on 5.0% and 3.8% (6.9% and 6.5%), and `alert_rate` on none of the holdout's 338. The alert-rate limits include 2022, whose energy crisis widened the price detectors' shares.
   - **5b, the alarms (2026-12-23):**
     - Migration 0013: `monitor_days` (each NEM day's metrics with the limits they were held against, insert-only) and `monitor_alarms` (one row from opening to closing; at most one open per kind and subject; a trigger lets an update fill in only an empty closing or notification time).
     - The worker's `monitor` step runs last in every tick (`live/monitor.py`). A failing check does not stop the others; the step then fails, naming it. In `feeds` mode it checks the feeds and disks only.
     - `live/synthetic.py`: a synthetic live system on a simulated clock, shared by the tests and the self-test.
     - **Found by repeating the tests:** the daily accuracy query took 76 s once, on a nested loop chosen from stale statistics; it is now bounded, planned without nested loops or parallel workers (the container's `/dev/shm` is 64 MB), and stopped after 60 s.
     - **Tests:** unit 1,015 passed, integration 157 passed (the full suites).
   - **5c, the host watcher (2026-12-23):**
     - `gridcast monitor-notify` (`live/notify.py`), one pass a minute by its own launchd agent: raises `worker_silent`, then sends one macOS notification for each alarm opened and one for each closed, and records when. A failed notification is tried again a minute later; more than five waiting become one summary. `drift` is never sent.
     - An unreachable database is said once, and once more when it is back; that state is in `~/Library/Application Support/gridcast/monitor_notify.json`, because there is no database to hold it.
     - `make notify-install`, `notify-uninstall`, `monitor-status`. The installer (worker and watcher) now also refuses a worktree on a branch, and a database not at the worktree's migration: the main database is at 0011, and the `monitor` step needs 0013.
   - **5d, serving (2026-12-23):**
     - `/v1/monitor/status` gains the open alarms; new `/v1/monitor/alarms` (open at some time in the window; ≤ 92 days, the last 7 by default) and `/v1/monitor/days` (each NEM day's metrics with their limits; ≤ 92 days, the last 28 by default). `docs/openapi.json` regenerated.
     - The Monitoring page gains the open alarms, those closed in the last 7 days, the rolling error and coverage against their limits (60 days) and a table of every metric's newest day. A note says these numbers do not judge the forecasts.
   - **5e, the self-test (2026-12-23):** `gridcast monitor-selftest` (`live/selftest.py`), on databases it creates and drops: a clean replay of 72 hours (every GFS delay timed in step 1), one fault or more per alarm kind, and one real notification. When each rule starts to hold is worked out apart from the monitor's code. **Negative controls** in the tests: with a check disabled, or with `weather_stale` as first planned, the self-test fails. **Tests (5c to 5e):** unit 1,021 passed, integration 167 passed (the full suites).
   - **O5 passed (2026-12-23, commit `fca470a`, 28.7 s):** all 24 fault outcomes, covering the 13 alarm kinds, fired within their limits (5 min for the worker's checks, 1 min for the watcher's; the slowest took 300 s, one whole tick); the 72-hour clean replay opened nothing; the notification command accepted the test alarm. Whether macOS then shows it depends on the user's notification settings. Stored in `<data root>/live/selftest/20261222T150806Z_fca470a.json`. Trial runs from uncommitted code came first, so this is a functional test, not a blind one.
   - **On real data (a throwaway copy of the trial database, 3,796 cycles):** the first tick stored the 562 daily values it was behind (73 days) in 2.4 s, the next ones took 0.04 s; the last day's accuracy, coverage and six alert rates equal a separate recomputation from the rows. Only counts and equalities were printed, no value or breach: the alert-rate limits may still change.
   - **After the PR's automated review (#8, 2026-12-23):** two findings in step 4's code, both reproduced as failing tests, then fixed.
     - **A GFS run stored in part blocked every later run.** If the API had no value for some hour, the run's next fetch gave its stored rows a new `available_at`, which the insert-only loader refuses, and later runs shared that transaction. Now only the missing keys are added, usable from the check that got them; the stored rows keep their values and time. A run is let go once its last hour has passed. None of the 313 runs in the main database is partial.
     - **An interrupted save of the CQR states stopped publishing for good.** The three levels were replaced one by one, and levels at different issue times are refused at every later cycle. Now a save is one folder, renamed into place when every level is in it. Checked with step 3's real states on the data drive.
     - **Also closed:** a backfill stopped between creating its runs and seeding their states can now be resumed.
6. **Go-live:** move the worker's worktree to the go-live commit, run `gridcast live-backfill` once, then start the worker's cycles; the 7-day burn-in; the clock's start written into this plan and committed before the burn-in ends. The handoff is updated weekly until the judgment.
   - **`gridcast o2-repeat` (2026-12-23):** O2's two commands, unchanged, against copies of the database (without the served rows) and of the stored outputs; then the three CQR states against the live batch's, and the live batch's rows and files against what they were. It records the macOS build, the OpenMP libraries with their hashes, and the packages.
   - **On 27.2.1, before the update (commit `139d6e2`, 31 min):** C, CQR and v2 passed with nothing differing (95,966,208 CQR bounds, 264 selections, v2's 994 and 133 events), the three states were equal and the live batch untouched. QR was not refitted in this run; O2 passed for it on this version on 2026-12-20. Stored in `<data root>/live/o2_repeat/20261223T101843Z_139d6e2_26B131.json`.
   - **On 27.3.1, after the update (2026-12-24, commit `55f11e3`, 3 h 16 min): O2 passed in full,** C, QR, CQR and v2, with nothing differing. The 2026-08-01 refits gave the same forecasts (843,264 values for C, 5,902,848 for QR, 2,928 issue times) and the same model files (4 and 24); CQR's 95,966,208 bounds and 264 selections and v2's 994 and 133 events were equal, and so were the three states; the live batch was untouched. Against the run on 27.2.1, only the macOS build and the kernel changed: same packages, `uv.lock` and OpenMP libraries. Stored in `<data root>/live/o2_repeat/20261224T095902Z_55f11e3_26C91.json`.
   - **The restart test (25 Dec 2026, 16:12 AEDT): passed.** Docker, the database, the worker and the watcher came back by themselves, with no gap over 6 minutes between ticks.
   - **Go-live held on 26 Dec:** two live GFS runs had been stored too early (§1, "Decided in step 6's second question round"). The rule's 9-hour minimum, migration 0014 and the corrected checks come before the go-live commit. They change which weather the live part reads, not the frozen recipes.
   - **O5 repeated at the go-live commit (28 Dec 2026, `da2025c`, 23.8 s): passed.** All 24 fault outcomes, covering the 13 alarm kinds, fired within their limits (the slowest took 300 s, one whole tick); the 72-hour clean replay opened nothing; the notification command accepted the test alarm. Stored in `<data root>/live/selftest/20261228T034139Z_da2025c.json`. The first run, at `fca470a`, is in step 5; the code changed in between.
   - **Before the backfill (30 Dec 2026):** automatic macOS installs off, macOS still 27.3.1 (26C91), `libomp` 23.1.5 pinned, no open alarm, `dq-received` without a failure (4 warnings, as on 28 Dec); a full dump of the database, read back (`<data root>/backups/pre_go_live_20261230/`, on the same drive as the originals).
   - **The backfill (30 Dec 2026, commit `da2025c`, 6,693 s): complete in one run.** 4,351 issue times, 30 Sep 14:00 to 30 Dec 05:00 UTC, none missing; retrains 2026-08-01 and 2026-11-01; model_runs 117 to 122; 64 v2 events, none open. Its two checks passed before anything was written: 20 issue times recomputed with the market cut at each (63,360 values, none differ), and 10 cut v2 runs (140,231,676 values and 270 closed events, none differ).
   - **Live since 30 Dec 2026.** The worker went to `full` mode at 06:52 UTC, on the same commit. **The first live cycle's issue time, which opens L, is 30 Dec 05:30 UTC (15:30 NEM).** It and the next two (06:00, 06:30) came due while the backfill ran, so they were published 84, 54 and 24 minutes late, inside the burn-in, and opened `issue_late`. The first on-time one, 07:00, was published 89 s after its issue time and closed the alarm. **By the rule above, the clock starts on 7 Jan 2027 at 00:00 NEM (6 Jan 14:00 UTC).**
   - **`accuracy` opened at the first live tick:** C's rolling 7-day MAE was 555.9 MW on 29 Dec against the limit of 407.7, and had been above it every day since 23 Dec (9 of the 84 days since 7 Oct). No input fault was found: every day has its 288 intervals; the first high day, 21 Dec (38 °C), came before the live worker's weather was in use; and against ERA5 (to 24 Dec) the live runs' temperatures are at least as close as the backfill's. The holdout crossed the limit on 19 of 359 days, 25, 26 and 31 Dec 2025 among them, but its highest value was 491.3. The cause is not isolated. Nothing changes: the recipes are frozen. No baseline or benchmark was compared.
   - **The API and the dashboard** run in Compose from the images of `da2025c`; `/health` is `ok`.
7. **The judgment code:** `gridcast evaluate-post-holdout` (with its lock), the official-month and AEMO-benchmark ingestion, `gridcast report-m7`; tests on synthetic data. Committed before the judgment.
8. **The judgment** (after MMSDM February 2027 is published): one run, `reports/m7_live.md`, the README (with the note on M2's 6-hour assumption, step 1); then a post-holdout snapshot for the public app, which the user publishes as a release. A question round comes first.

## 5. New dependencies and compute

- **Dependencies:** none expected. The scheduler is a plain Python loop in the worker; the watcher uses launchd and `osascript`.
- **Compute:**
  - the backfill: about 3,800 issue times from 1 Oct 2026 to a go-live in late December, at a cycle time measured in step 1;
  - the 2026-08-01 refit and the 2026-11-01 retrain: on the host, about 12–29 min for C and 1–3 h for QR per retrain, from the holdout logs. Inside the Docker VM, measured in step 1. **Measured in step 3 (host):** 22 min and 3.4 h for the refit, 19 min and 58 min for the 2026-11-01 retrain;
  - each live cycle: measured in step 1; the budget is 10 minutes.
  - **Step 1 (host, all cores):** one cycle's forecast 4.5 s warm (8.1 s cold); a whole v2 rerun 61.8 s; a LightGBM C retrain 708 s. The backfill at one cycle per issue time would take about 3,800 × (4.5 + 62) s ≈ 70 h if v2 ran at every issue time. **Step 4's question round:** v2 runs once over the backfilled period instead, which the detectors' causality (A5) should make equal, checked by a test; the backfill then takes about 4,000 × 4.5 s ≈ 5 h plus publishing, at go-live. (The VM's times are moot since step 3.)
- **Memory (step 1, host):** a cycle's forecast 1.74 GB, a whole v2 rerun 5.54 GB, a whole CQR rerun 5.88 GB (the incremental driver should need less), a C retrain 4.84 GB. Hence the 16 GB VM. **Step 3:** the worker runs on the host (24 GB), so the VM holds only Postgres, the API and the dashboard.
- **Disk:** small. A day of serving rows is 48 issue times × 288 leads per product, against the 63.4M rows M5 published.

## 6. Risks

- **This Mac's uptime.** Any outage of the Mac, Docker or the SSD (exFAT over USB) counts against O4. **Step 3:** the worker runs on the host and needs Docker only for Postgres.
- **The platform (step 3).** Only macOS reproduces the frozen outputs exactly (`docs/m7_spike.md` §8). An update of macOS, or of the worker worktree's environment, could change last bits the same way; the environment is pinned by `uv.lock` in the worktree, and a change is listed with its date (§3.1), with O1 showing whether it changed an output. A gap longer than the current reports' two days is caught up from the daily archive, a day later (step 1: at about 01:00 NEM two days after the day).
- **The Docker VM's 4 GB and 4 CPUs** may not fit a retrain (the last C retrain trained on 8,005,408 rows). Step 1 measures this before anything is built. **Step 1:** it does not fit (4.84 GB); the VM is raised to 16 GB and 8 CPUs.
- **ERA5 is about 5 days late** (step 1), so each live retrain waits about 5–6 days for it. If Open-Meteo's ERA5 falls further behind, the previous models serve longer; the delay is recorded and reported.
- **Open-Meteo:**
  - the free tier is for non-commercial use, at up to 10,000 calls a day. A GFS run becomes usable every 6 hours, so the worker fetches about 4 times a day for 5 sites (well under 100 calls with retries). **Step 1:** plus the refetch of each run, and two metadata reads every 5 minutes (576 a day, if they count), still well within the limit;
  - its archive APIs have been overloaded for over an hour before (2026-11-02). The frozen builder then falls back to the day-2 offset or leaves the pair unforecast, and the effect is reported;
  - the Previous Runs API fills `_previous_day1` for runs not yet published (seen in planning). The storage rule (§1) keeps those values out; step 1 checks it. **Step 1:** it does not keep them out: at `run_init` + 6 h 02 min the API still served the fill-in for three runs out of three. `gfs_seamless` blends two GFS domains whose metadata showed one run available 5.45 h after its initialisation and another 6.31 h after. **After two polls:** 12 timed runs switched 5.84–8.34 h after initialisation; both domains' metadata listed 2 of them one poll before the switch. The live rule waits 30 minutes after both list a run (safe for 12 of 12), and `weather_revised` catches a run stored before its switch. **Step 6:** it caught two; the rule now also waits for 9 h after initialisation (§1).
- **Upstream changes:** a GFS upgrade, or a new version of AEMO's report format, would show as drift or as a parse failure (an alarm).
- **Daylight saving** began in Victoria on 4 Oct 2026, inside P. The worker runs on NEM time; the calendar features follow local time, as in M2.
- **The frozen loader** reads the whole series. If that is slow at every cycle, the new filtered loader (§2.2) must reproduce it exactly, which its test checks.

## 7. Out of scope for M7

- A price model and price intervals; C⁺; anomaly v1 live.
- Retrains outside the frozen schedule (drift is reported only and never triggers one).
- AEMO's forecasts as model inputs (they stay a benchmark).
- Cloud hosting, a public API, authentication, and automatic publishing.
- Regions other than Victoria.
