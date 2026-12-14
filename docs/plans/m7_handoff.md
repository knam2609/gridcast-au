# M7 handoff: start here

Read this, then [`m7_plan.md`](m7_plan.md). For the M6 history, see [`m6_handoff.md`](m6_handoff.md) and [`m6_plan.md`](m6_plan.md).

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
