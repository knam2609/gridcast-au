# M7 step 1: spike (live feeds, rerun cost, retrains)

Run on 2026-12-13, after the M7 plan and **before any post-holdout forecast, score or model existed**. §8 was added in step 3 (2026-12-19/20), before step 3's question round: the same kind of measurement, on where the worker runs. The scripts are in [`scripts/spikes/m7/`](../scripts/spikes/m7/); every number below is copied from their output (commands in §7). The spike is informal: nothing it measured is a criterion of [`plans/m7_plan.md`](plans/m7_plan.md) §3.

**What post-holdout data was touched.** Dispatch rows of 11 Dec 2026 were compared for equality: only the counts of equal and differing values were printed, no value. The weather snapshots were compared the same way. ERA5's last available hour was read. No post-holdout demand, price, forecast or score was printed or looked at.

**Where.** On the host (the Mac: 12 cores, 24 GB), in the project's uv environment, with the database in Compose. The Docker VM has 4,109,201,408 bytes (3.83 GiB) and 4 CPUs (`docker info`); at the time it held the database (871 MiB), the API (779 MiB) and the dashboard (70 MiB).

All times are UTC unless marked NEM (UTC+10, no daylight saving).

## Summary

| Question (plan §4, step 1) | Answer | Consequence |
|---|---|---|
| 1. Do the current reports equal the daily archive? | **Yes.** On the whole of 12 Dec 2026 (288 intervals) and on 11 Dec from 14:30 NEM (115), **every column of `market_intervals` and `generation_intervals` is equal**, and the daily archive's inner zips are **byte-identical** to the current files (288 of 288, 115 of 115) | One source for the whole period, as planned |
| 2. Is a weather row stored by the rule equal to the same row fetched later? | **No.** At its 6-hour mark, the Previous Runs API still served, for each of seven runs, the values it fills in before a run is published; 2,846 of 31,320 later comparisons differ, all of them rows first fetched at the mark. Two 10-minute polls (14–17 Dec) timed 12 switches at **+5.84 to +8.34 h** (median 6.93 h); no run changed afterwards. Both GFS domains' metadata listed 2 of the 12 runs one poll before the switch | The rule cannot store at the mark. **Decided (2026-12-15, re-asked 2026-12-19):** live, a run is stored 30 minutes after both GFS domains' metadata list it (safe for 12 of 12 timed runs); the backfill assumes 8 h; a refetch 6 h later alarms on any difference (§6) |
| 3a. A whole CQR rerun at today's length | **611.8 s** for the three levels in turn, over 55,536 issue times (to 30 Sep 2026); peak memory 5.88 GB. Its development part equals the stored CQR batch exactly | Over the 10-minute budget by itself: **an incremental driver** (plan §2.1's rule) |
| 3b. A whole v2 rerun | **61.8 s** (9.7 s inputs, 52.1 s detection) over 525,888 intervals; peak memory 5.54 GB. Its development part equals run 106 exactly | Within the time budget: under §2.1's rule, every cycle can rerun it. Its memory exceeds the whole Docker VM |
| 3c. One cycle's forecast | **4.5 s** warm (8.1 s cold): the feature context 0.6 s, weather and builder 3.2 s, C and QR well under 1 s; peak memory 1.74 GB. C equals `holdout_main`'s stored forecast bit for bit | Small next to the budget |
| 4. A retrain's memory and time | A frozen-recipe LightGBM C retrain (2026-08-01) on the host: **708 s, peak 4.84 GB**. It reproduces `holdout_main`'s fit records and fold forecasts exactly. QR: 51–67 min per retrain on the host (planning logs) | It **cannot fit in the Docker VM** (3.83 GiB in all), so it was not run there |
| (found) Retrains need ERA5 | The frozen walk-forward trains C, and QR, on the rows **every variant of the main set (A, C, D) can use**. D's features are ERA5 at the target, so a live retrain would lose its last days of rows until ERA5 covers its cutoff (in the backtests, ERA5 was complete and the mask removed nothing). Open-Meteo's ERA5 ended at 7 Dec 2026 23:00 when read at 13 Dec 04:49 (about 5 d 6 h behind) | The as-received layer needs ERA5 (the plan lists only dispatch and GFS). A live retrain can start **about 5–6 days** after its date, not "an hour or more" (plan §1) |
| (found) When NEMWeb publishes | Each current file was listed 1–5 minutes **before** its interval ended. The daily archive of NEM day *D* was listed at about **01:02 NEM on *D* + 2** (12 days seen) | The interval ending at *o* is stored before *o*. A gap longer than about 47 hours waits for the archive (plan §2.1 and §6 say "the day after") |

## 1. Current reports against the daily archive

[`dispatch_parity.py`](../scripts/spikes/m7/dispatch_parity.py) `download` saved the listing of `Reports/Current/DispatchIS_Reports/` and cached its 576 files (intervals ending 11 Dec 2026 14:30 → 13 Dec 14:25 NEM; 9 min 43 s at the client's 1 s between requests). `compare` parses a day's daily archive and the cached current files of the same NEM day with the M1 and M4 parsers, and compares every column at every interval present in both.

**12 Dec 2026** (the whole day; its daily archive was published on 14 Dec at about 01:00 NEM, and the current files were cached on 13 Dec while listed):

| Table | Intervals or rows in both | Only current | Only daily | Differing values |
|---|---|---|---|---|
| `market_intervals` (VIC1) | 288 intervals | 0 | 0 | 0 in each of the seven columns below |
| `generation_intervals` (VIC1) | 1,152 rows | 0 | 0 | 0 in each of the four columns below |

All 288 inner zips of the 12 Dec archive are byte-identical (SHA-256) to the cached current files.

**11 Dec 2026** (the daily archive's newest day when the files were cached; the current files start at 14:30 NEM):

| Table | Intervals or rows in both | Only current | Only daily | Differing values |
|---|---|---|---|---|
| `market_intervals` (VIC1) | 115 intervals | 0 | 173 (the morning, before the current files start) | 0 in each of `total_demand_mw`, `rrp_aud_mwh`, `net_interchange_mw`, `available_generation_mw`, `apc_flag_bits`, `market_suspended_flag`, `price_status` |
| `generation_intervals` (VIC1) | 460 rows | 0 | 692 | 0 in each of `cleared_mw`, `uigf_mw`, `available_mw`, `load_mw` |

The daily archive is a zip of the five-minute zips: 288 inner zips, 115 of them with the name of a cached current file, and **all 115 byte-identical** (SHA-256).

**When files are listed** (NEMWeb's listing gives the time to the minute, NEM): each current file's listed time minus its interval's end was −5 min for 377 files, −4 for 140, −3 for 41, −2 for 16 and −1 for 2. The dispatch run for an interval is published near its start. The daily archives of 30 Nov → 11 Dec 2026 were each listed at 01:01–01:04 NEM two days after the day.

## 2. The weather storage rule

[`weather_rule.py`](../scripts/spikes/m7/weather_rule.py) `fetch` took a snapshot of the five sites (every frozen variable, both offsets, valid dates two days back to two days ahead) on 13 Dec 2026 at 04:20, then just after each GFS run became usable under the frozen 6-hour rule: 06:02, 07:30, 12:02, 18:02, 14 Dec 00:02 and 06:02 (seven snapshots). `compare` takes, per (site, offset, valid hour, variable), the value of the first snapshot in which the row was usable (`available_at` no later than the fetch) and compares it with every later snapshot.

**Rows stored by the rule change later.** 6,840 keys were first stored usable; their 31,320 later comparisons hold 2,846 differences and no missing value:

| Offset | Variable | Comparisons | Equal | Different |
|---|---|---|---|---|
| 1 | `apparent_temperature` | 2,250 | 1,957 | 293 |
| 1 | `cloud_cover` | 2,250 | 2,194 | 56 |
| 1 | `relative_humidity_2m` | 2,250 | 1,991 | 259 |
| 1 | `shortwave_radiation` | 2,250 | 2,073 | 177 |
| 1 | `temperature_2m` | 2,250 | 1,961 | 289 |
| 1 | `wind_speed_10m` | 2,250 | 1,937 | 313 |
| 2 | `apparent_temperature` | 2,970 | 2,668 | 302 |
| 2 | `cloud_cover` | 2,970 | 2,878 | 92 |
| 2 | `relative_humidity_2m` | 2,970 | 2,705 | 265 |
| 2 | `shortwave_radiation` | 2,970 | 2,771 | 199 |
| 2 | `temperature_2m` | 2,970 | 2,690 | 280 |
| 2 | `wind_speed_10m` | 2,970 | 2,649 | 321 |

**Every differing row was first stored 0.034 h (2 minutes) after its `available_at`**, by the snapshots taken right at the 6-hour mark. Per run, the share of a snapshot's values that equal the newest snapshot's (`compare`, part 3; counts only):

| GFS run | 13 Dec 04:20 | 06:02 | 07:30 | 12:02 | 18:02 | 14 Dec 00:02 |
|---|---|---|---|---|---|---|
| 12 Dec 12Z (usable from 12 Dec 18:00) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 12 Dec 18Z (usable from 13 Dec 00:00) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 13 Dec 00Z (usable from 06:00) | 0.203 | **0.203** | 1.000 | 1.000 | 1.000 | 1.000 |
| 13 Dec 06Z (usable from 12:00) | 0.308 | 0.308 | 0.353 | **0.353** | 1.000 | 1.000 |
| 13 Dec 12Z (usable from 18:00) | 0.336 | 0.336 | 0.375 | 0.375 | **0.383** | 1.000 |
| 13 Dec 18Z (usable from 14 Dec 00:00) | 0.206 | 0.206 | 0.181 | 0.181 | 0.172 | **0.256** |

At the mark (bold), each run's values were still not the run's own: the API had not switched to the run, and served the values it fills in for an unpublished run. (The 14 Dec 00Z run is left out of the table: at the newest snapshot, its own mark, it had not switched either, so the reference is itself a fill-in.)

**Why the planning assumption fails.** M2 set the 6-hour delay from one metadata read of the `ncep_gfs013` domain, a run available 5.39–5.49 h after initialisation (`docs/m2_data_spike.md` §3). `gfs_seamless` blends `ncep_gfs013` and `ncep_gfs025`, and the Previous Runs API is a separate service. On 14 Dec at 01:07 the metadata showed `ncep_gfs013`'s 13 Dec 18Z run available 5.45 h after initialisation, and `ncep_gfs025`'s newest run still 13 Dec 12Z, available 6.31 h after; its 18Z run was 7.1 h old and not yet available.

**Values served before a run is usable** (the fill-in seen in planning) differ from the run's own values 3,854 times in 5,940 comparisons.

### 2.1 When the API switches: two polls

[`weather_poll.py`](../scripts/spikes/m7/weather_poll.py) `poll` fetched the Melbourne site (every frozen variable and offset) and both domains' metadata (`api.open-meteo.com/data/<domain>/static/meta.json`) every 10 minutes, in two polls: 14 Dec 01:07 → 20:00 plus once at 20:10 (116 polls), and 15 Dec 05:10 → 17 Dec 05:20 (290 polls). Neither has a gap longer than 11 minutes; the nine hours between them leave the 14 Dec 18Z run's switch untimed. `analyze` lists, per run, the polls at which its values changed. Before a run is published, its values follow the newest published run, so they change whenever an earlier run switches; a run's **own** switch is its first change, at or after its initialisation, that the previous run does not share. Within one poll the data is fetched first, then the metadata.

| GFS run | Last poll with the old values | First poll with the run's own | Later changes (hours polled after) | `ncep_gfs013` metadata first showed the run | `ncep_gfs025` metadata first showed the run | Both, minus the switch |
|---|---|---|---|---|---|---|
| 13 Dec 18Z | +7.33 h | **+7.50 h** | 0 (75.84 h) | +7.13 h (the first poll) | +8.00 h | +0.50 h |
| 14 Dec 00Z | +7.83 h | **+8.00 h** | 0 (69.34 h) | +6.17 h | +8.00 h | 0.00 h |
| 14 Dec 06Z | +7.33 h | **+7.50 h** | 0 (63.84 h) | +5.67 h | +7.50 h | 0.00 h |
| 14 Dec 12Z | +6.00 h | **+6.17 h** | 0 (59.18 h) | +5.50 h | +7.00 h | +0.83 h |
| 14 Dec 18Z (between the polls) | +2.18 h | +11.18 h | 0 (48.17 h) | +11.18 h | +11.18 h | not timed |
| 15 Dec 00Z | +6.84 h | **+7.01 h** | 0 (46.33 h) | +5.68 h | +6.84 h | **−0.17 h** |
| 15 Dec 06Z | +6.01 h | **+6.18 h** | 0 (41.17 h) | +5.51 h | +6.18 h | 0.00 h |
| 15 Dec 12Z | +6.68 h | **+6.84 h** | 0 (34.50 h) | +5.51 h | +8.18 h | +1.33 h |
| 15 Dec 18Z | +7.01 h | **+7.18 h** | 0 (28.17 h) | +5.68 h | +7.51 h | +0.33 h |
| 16 Dec 00Z | +8.18 h | **+8.34 h** | 0 (21.00 h) | +5.68 h | +8.34 h | 0.00 h |
| 16 Dec 06Z | +6.01 h | **+6.18 h** | 0 (17.17 h) | +5.51 h | +6.01 h | **−0.17 h** |
| 16 Dec 12Z | +5.84 h | **+6.01 h** | 0 (11.33 h) | +5.68 h | +6.84 h | +0.83 h |
| 16 Dec 18Z | +5.68 h | **+5.84 h** | 0 (5.50 h) | +5.51 h | +6.34 h | +0.50 h |

Hours are after the run's initialisation. The 17 Dec 00Z run had not switched when the second poll ended (+5.34 h).

- **Twelve switches timed to one poll:** from +5.84 h to +8.34 h after initialisation, median 6.93 h (first poll with the run's own values). One came before the 6-hour mark (16 Dec 18Z), and one after 8 hours (16 Dec 00Z).
- **With the snapshots:** 13 Dec 00Z switched between +6.03 h and +7.50 h, 06Z and 12Z between +6.03 h and +12.03 h. At the last check no later than 2 minutes after its 6-hour mark, every one of the seven runs from 13 Dec 00Z to 14 Dec 12Z still served the fill-in.
- **Settled:** no run's values changed again after its own switch, over 5.50 to 75.84 hours polled after it.
- **Both domains' metadata do not mark the switch.** Of the 12 timed runs, both domains listed 2 **before** the switch: for 15 Dec 00Z and 16 Dec 06Z, a poll saw both list the run while the data fetched just before still held the old values, and the run's own came at the next poll. Both listed 4 at the same poll as the switch (the order within those 10 minutes is unknown) and 6 after it. (The first poll alone, on 14 Dec, suggested "never before".)
- **The `ncep_gfs013` metadata alone listed all 12 before the switch.**
- **The metadata's `last_run_availability_time` is backdated** and cannot serve as `available_at`. Against the first poll that showed each run:

| GFS run | `ncep_gfs013` claimed | first seen | `ncep_gfs025` claimed | first seen |
|---|---|---|---|---|
| 13 Dec 18Z | +5.45 h | +7.13 h (the first poll) | +6.34 h | +8.00 h |
| 14 Dec 00Z | +5.51 h | +6.17 h | +5.74 h | +8.00 h |
| 14 Dec 06Z | +5.46 h | +5.67 h | +5.54 h | +7.50 h |
| 14 Dec 12Z | +5.43 h | +5.50 h | +6.24 h | +7.00 h |
| 14 Dec 18Z | +5.44 h | +11.18 h (between the polls) | +6.33 h | +11.18 h (between the polls) |
| 15 Dec 00Z | +5.51 h | +5.68 h | +5.60 h | +6.84 h |
| 15 Dec 06Z | +5.45 h | +5.51 h | +5.54 h | +6.18 h |
| 15 Dec 12Z | +5.44 h | +5.51 h | +6.34 h | +8.18 h |
| 15 Dec 18Z | +5.51 h | +5.68 h | +6.30 h | +7.51 h |
| 16 Dec 00Z | +5.54 h | +5.68 h | +5.93 h | +8.34 h |
| 16 Dec 06Z | +5.45 h | +5.51 h | +5.71 h | +6.01 h |
| 16 Dec 12Z | +5.51 h | +5.68 h | +6.32 h | +6.84 h |
| 16 Dec 18Z | +5.42 h | +5.51 h | +6.13 h | +6.34 h |

**Candidate rules on the 12 timed runs** (`analyze`, part 3). A rule is *safe* for a run if, even at its earliest, the API had already switched. It *stores the fill-in* if a poll saw the rule allow storing while the API still served the old values. Otherwise the order fell inside one poll interval (*unknown*). For the metadata rules, the listing came after the poll before both domains listed the run, and by the poll that saw it. The hours are when a poll saw the rule allow storing:

| Rule | Safe | Unknown | Fill-in seen | Median | Max |
|---|---|---|---|---|---|
| Fixed 6 h (frozen) | 1 | 2 | 9 | 6.00 h | 6.00 h |
| Fixed 8 h | 11 | 0 | 1 | 8.00 h | 8.00 h |
| Fixed 9 h | 12 | 0 | 0 | 9.00 h | 9.00 h |
| Both domains' metadata | 6 | 4 | 2 | 7.25 h | 8.34 h |
| Both domains' metadata + 20 min | 10 | 2 | 0 | 7.58 h | 8.68 h |
| Both domains' metadata + 30 min | 12 | 0 | 0 | 7.75 h | 8.84 h |

The first poll (four runs) led to the rule "both domains' metadata"; the second poll found it unsafe for 2 of 12, and the rule was re-asked (§6).

**What it means for the milestones already scored.** M2's headline, and M3's intervals built on it, assumed every run usable 6 hours after its initialisation; live, the 12 timed runs switched 5.84–8.34 h after, and the frozen 6 h was safe for 1 of them. M2 measured the cost of an 8-hour delay on the holdout ([`reports/m2_holdout.md`](../reports/m2_holdout.md), *Publication-delay sensitivity*): LightGBM C's pooled MAE 314.1 MW against 312.0, the same up to the 6 h lead and higher beyond it (for example 347.4 against 344.7 MW at 24 h). M3 has no such sensitivity.

### 2.2 Step 6: two live runs stored too early, and a third poll

**Found on 2026-12-25,** by the `weather_revised` alarm, before go-live. The feeds worker had used step 1's rule (30 minutes after both domains' metadata list the run, never before +6 h) since 22 Dec. By 28 Dec 03:29 UTC, 21 of its runs had their 6-hour refetch. 19 equalled it in all 60 rows. Two differed in all 60:

| GFS run | Both domains listed it | Stored | Refetched | Rows that differ |
|---|---|---|---|---|
| 24 Dec 18Z | +6.09 h | +6.59 h | +12.68 h | 60 of 60 |
| 25 Dec 00Z | +5.76 h | +6.26 h | +12.34 h | 60 of 60 |

- **Most likely the fill-in was stored, before the API had switched.** The refetched values stayed equal to the API's (Melbourne, 296 polls, 25 Dec 13:20 to 26 Dec 13:55 UTC), so these runs changed once and then settled. The raw responses were not kept, so the fill-in itself cannot be shown.
- **When the two runs switched is not known:** only that it was between the storing and the refetch.
- No run had been published from; the rows were the feeds' only.

**The third poll** ran every 5 minutes from 25 Dec 13:20 to 27 Dec 13:57 UTC (585 polls, no gap over 5 minutes 1 second), in a folder of its own:

| GFS run | Last poll with the old values | First poll with the run's own | Both domains listed it | Listing minus the switch |
|---|---|---|---|---|
| 25 Dec 12Z | +6.10 h | **+6.18 h** | +7.01 h | +0.83 h |
| 25 Dec 18Z | +6.76 h | **+6.85 h** | +7.01 h | +0.17 h |
| 26 Dec 00Z | +6.35 h | **+6.43 h** | +6.10 h | **−0.33 h** |
| 26 Dec 06Z | +5.76 h | **+5.85 h** | +7.10 h | +1.25 h |
| 26 Dec 12Z | +5.79 h | **+5.87 h** | +7.12 h | +1.25 h |
| 26 Dec 18Z | +5.87 h | **+5.96 h** | +7.62 h | +1.67 h |
| 27 Dec 00Z | +6.46 h | **+6.54 h** | +6.54 h | 0.00 h |
| 27 Dec 06Z | +6.54 h | **+6.62 h**, the rest at +6.71 h | +7.71 h | +1.08 h |

- **All three polls time 20 switches,** from +5.84 h to +8.34 h. The listing came before the switch for 3 of them, by up to 0.33 h; for the two runs stored too early, by more than 0.5 h.
- **A run can be published in two parts.** 27 Dec 06Z changed again one poll after its switch, and 25 Dec 12Z's second part showed one poll later in the next run's fill-in.
- **`analyze` was corrected for this:** it took that second part for 25 Dec 18Z's own switch, at +0.26 h. A run's own switch is now looked for from 3 h after its initialisation, and a rule is safe only after the run's last change. The first two polls' tables do not change.
- **Candidate rules on the 20 timed runs:** 30 minutes after both listings is safe for all 20, yet it failed on two runs that no poll timed. A 9-hour minimum is also safe for all 20, by at least 0.66 h. For the two bad runs it is not shown to be enough; 13 h would be.

## 3. Rerunning the frozen streams

[`stream_reruns.py`](../scripts/spikes/m7/stream_reruns.py) runs the frozen code over the longest stored inputs, the continuous runs of the M3 and M4 holdouts, which end on 30 Sep 2026. At the judgment a live run will be about five months longer.

**CQR** (`stream_reruns.py cqr`): the frozen CQR worker of the M3 holdout (`intervals.holdout.run_task`) on the joined point and QR inputs, one level after another. 55,536 issue times, 31 Jul 2023 14:00 → 30 Sep 2026 13:30 (1 Aug 2023 → 30 Sep 2026 NEM).

| | |
|---|---|
| Levels 50, 80 and 95, in turn | 611.8 s in all (level 95: 185.6 s) |
| Peak memory (the process) | 5.88 GB |
| Development part against the stored CQR batch (run 86) | bounds equal, selections equal |

**v2** (`stream_reruns.py v2`): the joined inputs of the M4 holdout (`anomalies.holdout.load_inputs`), then `detect` with the v2 recipe and the holdout split. 525,888 intervals, 30 Sep 2021 14:05 → 30 Sep 2026 14:00.

| | |
|---|---|
| Inputs (market series and the joined QR band) | 9.7 s |
| Detection over the whole series | 52.1 s |
| Peak memory | 5.54 GB |
| Development part against run 106 | intervals equal (420,768 rows), month models equal (47), events equal (994) |

**One cycle's forecast** ([`cycle_timing.py`](../scripts/spikes/m7/cycle_timing.py)): the issue time 30 Sep 2026 23:30 NEM, the holdout's last, with the models of the 2026-08-01 retrain (`holdout_main` for C, run 92 for QR). Three runs; the median, in seconds:

| Part | First run | Median of three |
|---|---|---|
| Feature context (the whole market series, `load_context`) | 3.17 | 0.60 |
| Weather inputs and the builder (`load_feature_builder`) | 4.28 | 3.24 |
| 288 feature rows | 0.03 | 0.03 |
| C: four boosters loaded, 288 leads predicted | 0.02 | 0.02 |
| QR: 24 boosters loaded, then predicted (raw boosters) | 0.58 | 0.58 |

Peak memory 1.74 GB. The C forecast equals `holdout_main`'s stored forecast for that issue time bit for bit (288 leads, 288 complete rows). The price baselines and the rearrangement were not timed (a few array operations).

## 4. Retrains

[`retrain_probe.py`](../scripts/spikes/m7/retrain_probe.py) mirrors `run_walk_forward` for one retrain, **2026-08-01** (the last the holdout used), and the LightGBM C spec only: the samples of A, C and D, their shared rows, then per lead band the frozen grid's 16 candidates (4 target forms × 2 objectives × 2 leaf counts), each early-stopped, and the winner refitted. Then the fold's issue times are forecast. On the host, LightGBM on all cores (`num_threads: 0`):

| Phase | Seconds | Peak memory so far |
|---|---|---|
| Feature context, weather and builder | 3.6 | 0.86 GB |
| Samples of A, C and D: 8,100,768 rows × 26 C features; 8,005,408 usable by all three | 1.0 | 4.41 GB |
| Band 1–6 (166,794 rows) | 349.8 | 4.41 GB |
| Band 7–24 (500,371 rows) | 97.9 | 4.41 GB |
| Band 25–72 (1,334,235 rows) | 74.7 | 4.41 GB |
| Band 73–288 (6,001,752 rows) | 180.4 | 4.84 GB |
| Fold forecast (2,928 issue times) | 0.9 | |
| **Total** | **708.3** (708.8 wall; 1,970.7 s user and 788.5 s system CPU) | **4.84 GB** (`/usr/bin/time -l`: 4,837,933,056 bytes) |

- **It reproduces `holdout_main` exactly:** the four fit records equal the stored ones (the fields M2's reproduction compares), and the fold's forecasts equal the stored forecasts bit for bit (2,928 issue times). This previews O2 for C; step 3 runs the real check, QR included.
- **It cannot run in the Docker VM as it is:** its peak, 4.84 GB, is above the VM's whole memory (3.83 GiB), before the database and the API (1.7 GB together) are counted. It was therefore not run inside the VM; a run there would only show the kill. Its time inside a VM with fewer CPUs was not measured.
- **QR** (not run here): its walk-forward builds the same three samples (peak 4.41 GB here) and keeps C's, then fits six quantiles per band over its grid. From the logs of run 92 (planning, plan §1), a QR retrain took 51–67 minutes on the host, once 2.8 hours.

## 5. Retrains need ERA5

The frozen walk-forward (`forecasting.walkforward.run_walk_forward`, M2) fits the main set's variants A, C and D together and trains each on the rows **every** variant can use (`shared_usable`; m2_plan.md §2.4, "shared rows"). The QR walk-forward (`intervals.quantile.run_qr_walk_forward`) uses the same group and must reproduce the point fit's rows. D's features are ERA5 at the target time, so a training row whose target lacks ERA5 drops out for C too.

- **In the backtests this never bit:** at the 2026-08-01 retrain, the rows usable by C alone are 8,005,408, the same as those usable by all three (§4). ERA5 was complete up to every cutoff.
- **Live, it would:** a retrain run at its date would find no ERA5 for the last 5 days or so before its cutoff, and the frozen code would drop those rows, so C would train on fewer rows than any backtest retrain did. The frozen recipe gives the backtests' kind of fit only once ERA5 covers the cutoff.
- **ERA5 is about 5 days late.** On 13 Dec 2026 at 04:49, Open-Meteo's ERA5 (`models=era5`, Melbourne) had values up to 7 Dec 2026 23:00, for `temperature_2m` and `shortwave_radiation` alike.
- So a live retrain with the frozen recipe can start about 5–6 days after its date, once ERA5 covers its cutoff. Until then the previous quarter's models keep serving: about 250–290 issue times per retrain, against "an hour or more" in plan §1.
- **The live data needs ERA5.** The plan's as-received layer holds the dispatch reports and the GFS rows only. M2's feature loader also refuses to run without observations (`load_weather_inputs`), although C's own features do not use them.
- ERA5 also gives the event evidence's retrospective temperature (`era5_temp`, M4); it is late there by design.

## 6. Consequences for the plan

Decided in the step 1 question round (2026-12-14; the user chose every recommendation), recorded in [`plans/m7_plan.md`](plans/m7_plan.md) §1:

- **Where:** Docker Desktop raised to 16 GB and 8 CPUs; the worker and the retrains stay in Compose (§3, §4).
- **v2:** a full rerun of the frozen code once per issue time (§3).
- **CQR:** the incremental driver, by plan §2.1's rule (§3).
- **Retrains:** wait for ERA5 up to the cutoff, then run the frozen code unchanged; ERA5 joins the as-received layer (§5).
- **Corrected in the plan:** the daily archive's publication time (§1), the retrain delay (§5).

Decided in a second question round, on the weather rule after the poll (2026-12-15; the user chose every recommendation again):

- **Live:** every 5 minutes the worker reads both GFS domains' metadata; a run is fetched and stored once both list it, never before `run_init` + 6 h, and its `available_at` is the time of that check (§2.1). Rejected: a fixed 9-hour delay (a late run would be stored as fill-in, silently); the later of the metadata and 8 h. **Re-asked after the second poll** (below).
- **Backfill:** rows are stored with `available_at` = `run_init` + 8 h, the typical live switch and M2's tested sensitivity setting, so the backfilled half of the judged period is not flattered by the 6 h. The live delay per run is reported beside it. Rejected: the frozen 6 h.
- **Disclosure:** a note in the README's M2 section at M7's README step (plan step 8), citing M2's 8-hour sensitivity and this section; the M7 report says it too. The frozen reports are unchanged.
- **More evidence:** the second 48-hour poll (§2.1), and a live alarm, `weather_revised`: each stored run is refetched about 6 h later, and any difference raises it.

Re-asked after the second poll, which found both domains' metadata listing 2 of 12 runs before the switch (2026-12-19; the user chose every recommendation):

- **Live: 30 minutes after both domains' metadata list the run** (checked every 5 minutes; never before `run_init` + 6 h; `available_at` = the time of the check that stores it). Safe for 12 of 12 timed runs; it would have stored at 7.75 h after initialisation at the median, 8.84 h at most (§2.1). Rejected: a fixed 9 hours (also safe for 12 of 12, but always 9 h, and a later run would be stored as fill-in); detecting the switch in the data (the earliest safe time, but more code, and no reference after downtime).
- **Backfill: kept at 8 h.** It is near the live rule's median (7.75 h); 1 of the 12 runs switched after 8 h (+8.34 h). Rejected: 9 h.

Re-asked in step 6, after two live runs were stored too early (2026-12-28; the user chose every recommendation; §2.2, plan §1):

- **Live: the same rule, but never before `run_init` + 9 h** (`meta_30min_9h`). Rejected: a 13-hour minimum (it covers the latest the two bad runs can have switched, with weather up to 4 h older in every forecast); detecting the switch in the data (new code, and a fixed delay still needed after downtime); the rule unchanged.
- **The two runs:** their rows move to the fetch log, and the refetched values take their place, usable from the refetch. Rejected: keeping them, disclosed.
- **Backfill: kept at 8 h,** the difference from the live part disclosed. Rejected: 9 h there too.

## 7. Re-running

```
uv run python scripts/spikes/m7/dispatch_parity.py download          # caches the listed current files
uv run python scripts/spikes/m7/dispatch_parity.py compare 2026-12-12
uv run python scripts/spikes/m7/weather_rule.py fetch                # one snapshot; repeat over a day
uv run python scripts/spikes/m7/weather_rule.py compare
uv run python scripts/spikes/m7/weather_poll.py poll --until 2026-12-14T20:00   # every 10 min
uv run python scripts/spikes/m7/weather_poll.py poll --until 2026-12-17T05:30   # the second poll
uv run python scripts/spikes/m7/weather_poll.py analyze
uv run python scripts/spikes/m7/weather_poll.py --folder weather_poll_3 poll --until 2026-12-27T14:00 --every 5  # §2.2
uv run python scripts/spikes/m7/weather_poll.py --folder weather_poll_3 analyze
uv run python scripts/spikes/m7/stream_reruns.py cqr                 # about 10 min
uv run python scripts/spikes/m7/stream_reruns.py v2                  # about 1 min
uv run python scripts/spikes/m7/cycle_timing.py
uv run python scripts/spikes/m7/retrain_probe.py
uv run python scripts/spikes/m7/stream_parity.py cqr|v2|mask         # §8, about 10 / 1 / 1 min
uv run python scripts/spikes/m7/retrain_probe.py --no-forecast --dump fits.json  # §8
uv run python scripts/spikes/m7/stream_parity.py diff-fits fits.json
```

§8's container runs used the API image on the Compose network (the data root mounted read-only, also at its host path for the M4 run records), for example:

```
docker run --rm --network gridcast-au_default -e GRIDCAST_DATABASE_URL=... -e GRIDCAST_DATA_ROOT=/data \
  -v <data root>:/data:ro -v <data root>:<data root>:ro -v "$PWD/scripts/spikes/m7:/probe:ro" \
  gridcast-api python /probe/stream_parity.py v2
```

The current reports hold about two days, so `compare` works for a day whose files were cached while listed. The database must be running (`make db-up`).

## 8. Step 3: the container against the host

Measured on 2026-12-19/20, before step 3's question round, to see whether the continuation's checks (O2) can pass where step 1 put the worker: inside a Compose container. The stored outputs being reproduced were all computed on the host (macOS, arm64). Nothing post-holdout was computed: every run below ends on 30 Sep 2026.

**Where.** *Container:* the API image (`gridcast-api`, Debian `python:3.12-slim`, linux/arm64, the same `uv.lock`, LightGBM 4.7.0), run once with `docker run` on the Compose network, the data root mounted read-only; the Docker VM has 8 CPUs and 15.35 GiB. *Host:* the project's uv environment. The Mac is an Apple M6 with 12 cores of three kinds (2 "Super", 4 Performance, 6 Efficiency).

| What | Container (Linux) | Host (macOS) |
|---|---|---|
| LightGBM C refit, 2026-08-01 (`retrain_probe.py`) | Rows, choices, every candidate's tree count, the refit trees and the fold's forecasts (2,928 issue times) **equal** `holdout_main`'s. The candidates' early-stopping MAEs **differ in the last digits**: 9, 14, 14 and 15 of 16 per band (relative 1.6e-16 to 4.3e-15) | Fit records and forecasts equal (§4) |
| The same, with 12 OpenMP threads (band h007-024) | 5 of 16 MAEs differ (relative ≤ 3.5e-16) | — |
| The same band, a second 8-thread container run | 12 of 16 differ from the stored; **6 of 16 differ from the first container run** | — |
| CQR, dev + holdout (`stream_parity.py cqr`) | Bounds equal to run 86 and run 97; the 156 selections equal; all 3,744 selection scores equal bit for bit. 674.3 s | The same, all equal. 503.9 s |
| v2, dev + holdout (`stream_parity.py v2`) | Tiers, events and month models equal. **Scores differ in the last bits:** before the holdout, D4 on 128,021 rows, D5 on 24,462, D6 on 404,753 (of 420,768); p-values on 963 (D4) and 64 (D5) rows. Over the whole run against run 108: D4 161,837, D5 45,919, D6 508,344 (of 525,888); p-values 984 and 113 | Everything equal: run 106's development part, and run 108's 525,888 intervals and 59 month models |

- **Why (likely; not isolated further).** LightGBM sums its validation metric across OpenMP threads, and the Linux wheel uses GCC's OpenMP (the image installs `libgomp1` for it), which can add the threads' partial sums in the order they finish: that fits a sum whose last bits change between two runs and with the thread count. On the host the same fits have given the same sums on every run since M2. The trees did not change: neither the histograms nor the refit (a fixed tree count, no validation set) read that sum, so only an early-stopping or selection decision within about 1e-15 of a tie could change them. v2's detectors take `arcsinh`, logarithms, square roots and a covariance estimate, whose last bits can differ between the two platforms' maths libraries; a p-value changes where two scores were within those bits. CQR adds, subtracts and compares only, and reproduces on both.
- **Timing in the container varied about fourfold between identical runs** (the C refit: 495 s, then 1,537 s; the first band 129.5 s, then 718.9 s), because the VM's 8 CPUs include some of the Mac's slow cores and OpenMP waits for the slowest thread. The host took 708 s (§4).
- **Also found.** With only the served models (LightGBM C and the three baselines), the actual's mask is the same as M2's nine-model common mask on all 19,768,320 stored pairs (`stream_parity.py mask`: run 2 14,722,560 pairs, holdout_main 5,045,760; 0 differ), so post-holdout intervals do not need A, D or ridge. The M4 run records hold the host's absolute paths (`/Volumes/BIWIN/...`), so a container must mount the data root there as well.
- **Consequence:** as written ("exactly"), O2 can pass only on the host. **Decided in step 3's question round (2026-12-20; the user chose the recommendation):** the worker, cycles and retrains, runs on the host (plan §1, "Decided in step 3").

The outputs are in `<data root>/interim/m7_step3_platform/`.

## 9. Step 5: the alarm rules on seen data

Run on 2026-12-23, before the monitoring was built: `uv run python scripts/spikes/m7/alarm_rates.py` (read-only; the development and holdout outputs, nothing after 30 Sep 2026; output in `<data root>/interim/m7_step5/alarm_rates.json`). Days on which each rule would have fired:

| Rule | Holdout | Development |
|---|---|---|
| `accuracy` (kept): 7-day MAE above the holdout's 95th percentile, 407.7 MW | 19 of 359 (11 spells); Oct–Feb 15 of 145 | 22 of 761 (9 spells); Oct–Feb 20 of 278 |
| `coverage` (kept): 7-day 80% coverage outside [64.31%, 90.38%] | 18 of 359 (11 spells); Oct–Feb 10 of 145 | 29 of 761 (13 spells); Oct–Feb 18 of 278 |
| `alert_rate`, planned: outside [0.5%, 2%] over 28 days | D1 220, D2 14, D3 156, D4 194, D5 136, D6 235 of 338; **at least one on 338 of 338** | — |
| `alert_rate`, chosen: above the detector's own 99th percentile | 0 of 338, also with limits from development alone | 1% by construction |
| `drift`, planned: 7 days against the training window, PSI ≥ 0.25 | demand 250, GFS temperature 320, price 361 of 365 | — |
| `drift`, chosen: 28 days against the same season | demand 19, temperature 19 of 365 (5% by construction) | — |

- **The alert-rate limits depend on the history they use.** The question round quoted a trial with development from October 2023 only: its limits fired on 10.1% of the holdout's days (three spells, all price volatility). Over each detector's whole scored development period, which begins in 2022, they fire on none.
- **Corrected on 2026-12-23 (step 6):** that comparison changed two things at once, the history and the sample. The 10.1% (34 days) belongs to limits from development alone. With development and holdout together, as decided, the holdout days on which at least one limit is passed, of 338, are:

  | History from | Development and holdout | Development only |
  |---|---|---|
  | 2022 (as built) | 0 | 0 |
  | January 2023 | 1 | 34 |
  | October 2023 | 0 | 34 |

  From October 2023 the price limits would be 0.0464 (level) and 0.0410 (volatility) instead of 0.0565 and 0.0505.
- **Postgres:** four of these aggregates at once, each with parallel workers, exhausted the container's 64 MB of `/dev/shm`; the metrics' queries run without parallel workers.
