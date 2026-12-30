# M7 handoff: start here

Read this, then [`m7_plan.md`](m7_plan.md). For the M6 history, see [`m6_handoff.md`](m6_handoff.md) and [`m6_plan.md`](m6_plan.md).

> **Update, 2026-12-30 (step 6: LIVE since 30 Dec 2026; go-live commit `da2025c`):**
> - **The backfill is complete** (4,351 issue times, 30 Sep 14:00 to 30 Dec 05:00 UTC; both checks passed) and is refused from now on. The worker runs in `full` mode (`GRIDCAST_LIVE_MODE=full` in `.env`) from `gridcast-au-live` at `da2025c`. Never edit that folder; later docs commits do not move it.
> - **L opens at 30 Dec 05:30 UTC. The clock starts on 7 Jan 2027 at 00:00 NEM (6 Jan 14:00 UTC);** until then it is the burn-in.
> - **O5 passed at the go-live commit** (plan §4, step 6).
> - **`accuracy` has been open since the first live tick** (555.9 MW against 407.7; no input fault found, cause not isolated). It is reported, not acted on: the recipes are frozen.
> - **Until the judgment:** update this handoff weekly; list every change of the code or the environment with its date and whether it changed an output; no macOS update without O2's repeat (plan §1, "Decided in step 6").
> - **Next:** the 2027-02-01 retrain (by the worker, once ERA5 covers its cutoff), and step 7, the judgment code, committed before the judgment.

> **Update, 2026-12-28 (step 6: the live weather rule corrected before go-live; branch `m7-step6-go-live`, local):**
> - **Found by the `weather_revised` alarm:** two of 21 live GFS runs (24 Dec 18Z, 25 Dec 00Z) had been stored with values that their refetch does not confirm, most likely before the API had switched ([`docs/m7_spike.md`](../m7_spike.md) §2.2). Go-live was held.
> - **Decided** (plan §1, "Decided in step 6's second question round"): live runs are never stored before +9 h; the two runs' rows are replaced by their refetch (migration 0014); the backfill stays at 8 h, disclosed.
> - **The restart test passed** (25 Dec).
> - **Still open for the user:** automatic macOS installs.
> - **Order from here:** migration 0014 on the main database (after a backup) → the worker's worktree to the new commit → O5 at the go-live commit → `gridcast live-backfill` → the worker in `full` mode.

> **Update, 2026-12-23 (step 6 started: its question round; branch `m7-step6-go-live` from `main` at `93e1d8a`, local):**
> - **Since step 5:** PR #8 merged (`93e1d8a`); the main database is at migration 0013; the worker (feeds only) and the watcher run from the worktree `gridcast-au-live`, pinned at `6999cec`. That folder is the running worker's code: never edit it or switch its branch; develop in the main checkout and move it with `make live-worktree`.
> - **Decided** (plan §1, "Decided in step 6"): the alert limits stay; macOS goes to 27.3.1 before go-live, with O2 repeated in full afterwards; O5 runs again at the go-live commit; go-live follows as soon as these pass.
> - **Backup** (`<data root>/backups/pre_macos_27.3.1_20261223/`): the database dump (read back in full), the artifacts (every file's SHA-256 equal to its source's), the environment (`.venv`, Python, `libomp`), the git history and the agents' files. It is on the same drive as the originals, and `.env` is not in it.
> - **Done:** `gridcast o2-repeat --point-only` on 27.2.1: C, CQR and v2 pass on the copies (plan §4, step 6).
> - **Done, 2026-12-24:** macOS 27.3.1 (26C91) installed; the worker and the watcher came back after the restart. `gridcast o2-repeat` in full: C, QR, CQR and v2 pass, nothing differs (plan §4, step 6).
> - **Order from here:** the settings (the user) and the restart test → the full test suites → O5 again → `gridcast live-backfill` → the worker in `full` mode.

> **Update, 2026-12-23 (step 5: monitoring, 5a to 5e; all of M7 so far is in PR #8, branch `m7-step5-monitoring`):**
> - **The PR's automated review found two faults in step 4's recovery code** (a GFS run stored in part, an interrupted save of the CQR states); both are fixed (plan §4, end of step 5).
> - **The user chose every recommendation** (plan §1, "Decided in step 5"): `alert_rate`, `drift`, `weather_stale` and `retrain_overdue` were re-specified, because the planned rules would have fired on healthy data (spike §9).
> - **Built** (plan §4, step 5): the daily metrics and their limits (`gridcast monitor-limits`), the alarms (migration 0013, the worker's `monitor` step), the host watcher (`gridcast monitor-notify`, `make notify-install`), `make monitor-status`, the alarms and daily metrics in the API and on the Monitoring page, and the self-test (`gridcast monitor-selftest`).
> - **O5:** passed at `fca470a` (`<data root>/live/selftest/20261222T150806Z_fca470a.json`).
> - **For the user, before `make live-install`:** `make migrate` on the main database (0011 → 0013; the installer refuses without it). Then `make live-install` and `make notify-install`, from the worktree or after its branch is merged. macOS shows `osascript`'s notifications under Script Editor: allow them there, or none will appear although the command succeeds.
> - **To put back to the user before go-live:** the alert-rate limits. They use each detector's full scored history, so 2022's energy crisis widens the price detectors' limits, and the rule fires on none of the holdout's days. A later start would tighten them (spike §9).
> - **Next:** step 6, go-live, starting with its question round.

> **Update, 2026-12-21 (step 4a: the feeds worker; local, not pushed):**
> - **Built:** `gridcast live-worker` (feeds only), `gridcast live-status`, migration 0011 (`live_ticks`), the GFS handover and the 6-hour refetch, `scripts/live/` and `make live-worktree`, `live-install`, `live-uninstall`, `live-status`, `live-logs` (plan §4, step 4a).
> - **A trial tick** against the emptied test database with the real sources: every step ok, 745 s from empty.
> - **For the user:** `make live-install` starts the feeds agent from the worktree (`make live-worktree` creates it at a commit). Its first metadata read fixes the GFS handover for good (`gfs_run_listings` is insert-only), so the worker is not run against the main database before that.
> - **Next:** step 4b onwards: the cycle (migration 0012, the filtered loader, the forecast, CQR, the price baselines, publishing to `post`), then v2 live, the backfill command, retrains, the API and the dashboard.

> **Update, 2026-12-21 (step 4's question round; local, not pushed):**
> - **The user chose every recommendation** (plan §1, "Decided in step 4"):
>   - **feeds first:** in step 4 the launchd worker starts with the feeds only (dispatch, GFS by the live rule, ERA5) and publishes nothing; GFS runs usable under 8 h before its first metadata read stay the backfill's. At go-live, `gridcast live-backfill` runs once from the go-live commit, then the cycles start and open L;
>   - **v2 once over the backfill,** with a test that it equals runs at a sample of backfilled issue times;
>   - **live events published when closed** (append-only); each cycle stores its interval scores, p-values and tiers.
> - **A default, not asked:** retrains run as a child process of the worker, which keeps serving meanwhile.
> - **Next: build step 4,** tested on a copy of the database; the user installs the feeds agent (`make live-install`) when it is ready.

> **Update, 2026-12-20 (step 3 done: the 2026-11-01 retrain is stored; local, not pushed):**
> - `gridcast live-retrain 2026-11-01` stored C and QR as `model_runs` 115 and 116 in the live model batch, both `success`; ERA5 covered the cutoff; check `qr_point_refit` passed at the 48 issue times of 1 Nov 2026. 77 min on the host (C 19 min, QR 58 min), peak 4.64 GB. Nothing was scored. Details in plan §4, step 3.
> - Then: step 4, starting with its question round (above).

> **Update, 2026-12-20 (step 3: O2 passed; local, not pushed):**
> - **Built:** `src/gridcast/live/cqr.py` (the incremental CQR driver, 3a), `live/continuation.py` (C and QR at a retrain, the 2026-08-01 refit's checks, scheduled retrains, the live model batch, 3b), `live/streams.py` (the CQR replay and v2's continuous run with their checks, 3c); commands `gridcast live-continuity`, `live-continuity-streams`, `live-retrain DAY`.
> - **O2 passed in full on the host** (plan §4, step 3): the 2026-08-01 refit equals `holdout_main` (C) and run 92 (QR), records, forecasts and model files; the continuous CQR equals runs 86 and 97, selection scores included; v2 equals runs 106 and 108. Live model batch `cd74f5ca-97f4-4f4f-a015-7e889cb00f49` (`model_runs` 111–114); the CQR states are under `models/<batch>/cqr_lgbm_C/`.
> - **Then running:** `gridcast live-retrain 2026-11-01` (log `<data root>/interim/m7_step3_o2/live_retrain_20261101.log`); its result is in the update above.

> **Update, 2026-12-20 (step 3's question round: the worker moves to the host; local, not pushed):**
> - **A probe before the round** ([`docs/m7_spike.md`](../m7_spike.md) §8; `scripts/spikes/m7/retrain_probe.py --dump`, `stream_parity.py`), in a container built from the API image (Linux, the same `uv.lock`) and on the host:
>   - the 2026-08-01 C refit in the container gave `holdout_main`'s trees, choices and fold forecasts, but its early-stopping MAEs differed in the last digits, and differed again between two container runs;
>   - CQR reproduced runs 86 and 97 exactly in both;
>   - v2 in the container kept its tiers, events and month models, but its scores differed in the last bits (about 1,000 p-values changed); on the host it equals runs 106 and 108 in full.
> - **The user chose the recommendation:** the worker (cycles and retrains) runs **on the host** under launchd, from a git worktree pinned at the go-live commit; Postgres, the API and the dashboard stay in Compose. O2 and O1's batch rerun run on the host. Plan §1 ("Decided in step 3"), §2.3, §2.6, §4 step 4, §5, §6.
> - **Also found:** the served models (LightGBM C and the three baselines) give the same mask as M2's nine models on all 19,768,320 stored pairs, so post-holdout intervals need no A, D or ridge forecasts. The M4 run records hold absolute host paths.
> - **Next: step 3's build** (on the host): the C and QR continuation (the 2026-08-01 refit checked against `holdout_main` and run 92; the 2026-11-01 retrain stored as a new batch), the CQR replay through the incremental driver checked against runs 86 and 97 with its state saved at 30 Sep 2026, and v2's continuous run checked against runs 106 and 108.

> **Update, 2026-12-19 (step 2 done: the data layers and the backfill; local, not pushed):**
> - **Commits 2a–2e:** migration 0010 and the `live:` config with the guard; the market and supply loaders; the weather loaders; the official loader and the layer's data checks; the CLI (`gridcast ingest-received`, `refetch-era5`, `ingest-official`, `dq-received`; `make ingest-received`, `ingest-official MONTHS=…`, `dq-received`).
> - **On the main database:**
>   - migration 0010 is applied (7,110 GFS rows moved to the fetch log; a dump taken before is in `<data root>/backups/`);
>   - the backfill runs to 19 Dec 01:55 NEM: market rows have no gap from 1 Oct; 313 GFS runs at 8 h; ERA5 to 12 Dec 23:00 UTC;
>   - MMSDM October and November 2026 are loaded as official.
> - **What the checks found:** no failure. GFS and ERA5 refetches equal the stored values. As received against official, only `price_status` differs (171 intervals, NOT FIRM → FIRM). Milestone 1's checks are unchanged except the intended `daily_report_days` 288 → 0. Details: plan §4 step 2, "Outcome".
> - **Changed from the plan:** `live_cycles` and `monitor_alarms` move to step 4 (migration 0011), with the cycle that writes them.
> - **The live weather rule** (`gfs_run_listings`, `meta_30min`) is built and tested but has not run: it needs step 4's worker. Until then, `gridcast ingest-received` tops the layer up.
> - **Next: step 3 (the continuation, O2),** question round first if needed.

> **Update, 2026-12-19 (step 2's question round; local, not pushed):**
> - **Found:** M2 had already stored post-holdout rows: GFS for the runs 30 Sep 12Z → 30 Oct 12Z UTC (7,110 rows, fetched 8 Nov, labelled `run_init` + 6 h), ERA5 for October, and market and generation for 1 Oct NEM (the daily archive).
> - **The user chose every recommendation:** the GFS layers meet at the run initialised 30 Sep 12Z (no holdout issue time can read it; every earlier run is usable under 8 h by P's first issue time); M2's 7,110 GFS rows of those runs move to a fetch log and the backfill refetches them at 8 h; M2's market, generation and ERA5 rows stay as the layer's first rows; `weather_forecasts` gains `availability_rule`; every other fetch of a stored weather key is kept in full in `weather_forecast_fetches` / `weather_observation_fetches`. Plan §1 ("Decided in step 2") and §2.2.
> - **Next:** build step 2 (migration 0010, the loaders, the checks, the backfill ingestion).

> **Update, 2026-12-19 (the second poll, and the weather rule re-asked; local, not pushed):**
> - **The second poll** (15 Dec 05:10 → 17 Dec 05:20 UTC, 290 polls, no gap over 11 min) brought the timed switches to 12: +5.84 to +8.34 h after initialisation, median 6.93 h; no run changed afterwards. **Both domains' metadata listed 2 of the 12 runs one poll before the switch** (15 Dec 00Z, 16 Dec 06Z), so the 2026-12-15 rule was unsafe; the first poll's "never before" did not hold. [`docs/m7_spike.md`](../m7_spike.md) §2.1.
> - `weather_poll.py analyze` gained a check of candidate rules on the timed runs (safe / unknown / fill-in seen). Storing at the listing: 6 / 4 / 2; 30 minutes after: 12 / 0 / 0 (median 7.75 h, max 8.84 h); a fixed 9 h: 12 / 0 / 0.
> - **Third question round (the user chose every recommendation):** live, a run is stored **30 minutes after both domains' metadata list it**; the backfill stays at 8 h. Recorded in plan §1, §2.1, §4 and §6, and spike §6.
> - **Next: step 2 (data)**, question round first. The open points are those of the 2026-12-15 update below.

> **Update, 2026-12-15 (step 1 finished: the live weather rule; local, not pushed):**
> - **The poll** (14 Dec 01:07 → 20:10 UTC, 116 polls every 10 min; [`docs/m7_spike.md`](../m7_spike.md) §2.1). The Previous Runs API switched to 13 Dec 18Z, 14 Dec 00Z, 06Z and 12Z at +7.50, +8.00, +7.50 and +6.17 h after initialisation, and no run changed afterwards. `ncep_gfs025`'s metadata listed each run at the switch's poll or 0.50–0.83 h after, never before; `ncep_gfs013`'s alone listed two runs early. The metadata's `last_run_availability_time` is backdated. With the seven snapshots: at its 6-hour mark, every one of seven runs still served the fill-in (2,846 of 31,320 stored values changed later).
> - `weather_poll.py analyze` was rewritten: it now tracks each run's value changes and separates the run's own switch from fill-in updates. The first version printed misleading rows for runs that had not switched.
> - **Second question round (the user chose every recommendation again).** Live, a run is stored once both GFS domains' metadata list it (checked every 5 min, never before `run_init` + 6 h), with `available_at` = the time of that check. The backfill assumes 8 h. A note on M2's 6-hour assumption goes into the README at step 8. A second 48-hour poll runs, and a live alarm `weather_revised` fires on a refetch that differs. Recorded in plan §1 ("Decided in step 1"), §2.1, §2.5, §3.1, §4 and §6.
> - **Running in the background:** the second poll, 15 Dec 05:10 → 17 Dec 05:30 UTC, into the same folder. It is this session's process and stops if the session ends; if so, rerun `uv run python scripts/spikes/m7/weather_poll.py poll --until 2026-12-17T05:30`. When it ends, run `analyze`, add the result to `docs/m7_spike.md` §2.1, and re-ask the rule if any run switched after both domains' metadata listed it.
> - **Next: step 2 (data).** Run a question round first. Open points: where M2's rows and the as-received rows meet (issue times up to 30 Sep 2026 23:30 NEM keep M2's rows for O2, and no backfilled issue time may read a 6-hour row); how the live and backfill weather rows are labelled; where refetches and revisions are kept.

> **Update, 2026-12-14 (step 1, the spike; local, not pushed):**
> - **Measurements:** [`docs/m7_spike.md`](../m7_spike.md), scripts in `scripts/spikes/m7/`. No post-holdout score; only equality counts on post-holdout rows.
>   - Current reports = daily archive (12 Dec 2026: 288 intervals, every column; inner zips byte-identical).
>   - Whole CQR rerun 611.8 s (5.88 GB); whole v2 rerun 61.8 s (5.54 GB); one cycle's forecast 4.5 s (1.74 GB). Both streams' development parts reproduced exactly.
>   - A C retrain (2026-08-01) took 708 s at a 4.84 GB peak and reproduced `holdout_main` exactly. It was not run in the Docker VM (3.83 GiB in all).
> - **Question round: the user chose every recommendation.** Docker Desktop goes to 16 GB and 8 CPUs, and everything stays in Compose. v2 reruns in full once per issue time. Retrains wait for ERA5 up to the cutoff (about 5–6 days) and run the frozen code unchanged; ERA5 joins the as-received layer. CQR gets the incremental driver (plan §2.1's rule).
> - **Found:**
>   - the frozen main set's shared rows (A, C, D) tie retrains to ERA5;
>   - the daily archive appears at about 01:00 NEM two days after the day;
>   - **the 6-hour weather rule fails live:** at run init + 6 h 02 min, the Previous Runs API still served the fill-in for all three runs checked.
> - **Running in the background** (this session's processes; they stop if the session ends):
>   - `weather_poll.py poll` every 10 min until 14 Dec 20:00 UTC → `<data root>/interim/m7_spike/weather_poll/`;
>   - one more `weather_rule.py fetch` at 14 Dec 06:02 UTC.
> - **The user's action:** raise Docker Desktop to 16 GB of memory and 8 CPUs (Settings → Resources), before step 2's containers are built. This restarts Docker, and with it the database, API and dashboard containers.
> - **Next:** `weather_poll.py analyze` after 20:00 UTC, then a question round on the live weather rule (e.g. wait for the metadata's availability of both domains, or a measured constant), and whether the M2/M3 disclosures need a note on the optimistic 6 h. Then step 2 (data).

> **Update, 2026-12-13 (M7 planned; branch `m7-live-monitoring` from `main` at `06bac23`; local, not pushed):**
> - **Three question rounds; the user chose every recommendation except the alarms,** which also go to macOS notifications. The decisions are in plan §1 and the criteria in §3. Both were fixed before any post-holdout forecast existed.
> - **In short:** the frozen M2–M4 recipes run live every 30 minutes on this Mac in Compose (C, CQR intervals, price baselines, v2 detectors), published through the API and the dashboard. There is a backfill from 1 Oct 2026, and automatic quarterly retrains. The period 1 Oct 2026 → 28 Feb 2027 is judged once, after MMSDM February 2027 is published, on O1–O6 (operations) and S1, S2, U1, U2, A1 (accuracy, re-applied). There is a 7-day burn-in before the timeliness clock starts.
> - **Nothing post-holdout was looked at** beyond NEMWeb's listings and 12 GFS temperatures (plan §3.3).
> - **Facts that shape step 1:**
>   - the Docker VM has 4 GB and 4 CPUs (the Mac has 24 GB and 12 cores), so a retrain may not fit in the worker container;
>   - the 2026-11-01 retrain is already due;
>   - the Previous Runs API fills `_previous_day1` for runs not yet published.
> - **Not ours:** a container named `roo_jobs_postgres` was restarting in Docker at planning time. It belongs to another project; leave it alone.
> - **Next: step 1, the spike** (plan §4). No post-holdout score; a question round if a measurement changes a decision (where retrains run, rerun or incremental).
