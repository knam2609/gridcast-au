# M7 handoff: start here

Read this, then [`m7_plan.md`](m7_plan.md). For the M6 history, see [`m6_handoff.md`](m6_handoff.md) and [`m6_plan.md`](m6_plan.md).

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
