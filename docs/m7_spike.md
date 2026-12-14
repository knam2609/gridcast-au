# M7 step 1: spike (live feeds, rerun cost, retrains)

Run on 2026-12-13, after the M7 plan and **before any post-holdout forecast, score or model existed**. The scripts are in [`scripts/spikes/m7/`](../scripts/spikes/m7/); every number below is copied from their output (commands in §7). The spike is informal: nothing it measured is a criterion of [`plans/m7_plan.md`](plans/m7_plan.md) §3.

**What post-holdout data was touched.** Dispatch rows of 11 Dec 2026 were compared for equality: only the counts of equal and differing values were printed, no value. The weather snapshots were compared the same way. ERA5's last available hour was read. No post-holdout demand, price, forecast or score was printed or looked at.

**Where.** On the host (the Mac: 12 cores, 24 GB), in the project's uv environment, with the database in Compose. The Docker VM has 4,109,201,408 bytes (3.83 GiB) and 4 CPUs (`docker info`); at the time it held the database (871 MiB), the API (779 MiB) and the dashboard (70 MiB).

All times are UTC unless marked NEM (UTC+10, no daylight saving).

## Summary

| Question (plan §4, step 1) | Answer | Consequence |
|---|---|---|
| 1. Do the current reports equal the daily archive? | **Yes.** On the whole of 12 Dec 2026 (288 intervals) and on 11 Dec from 14:30 NEM (115), **every column of `market_intervals` and `generation_intervals` is equal**, and the daily archive's inner zips are **byte-identical** to the current files (288 of 288, 115 of 115) | One source for the whole period, as planned |
| 2. Is a weather row stored by the rule equal to the same row fetched later? | **No.** 2 minutes after the frozen 6-hour mark, the Previous Runs API still served, for each of the three runs checked, the values it fills in before a run is published; 1,836 of 26,280 later comparisons differ, all of them rows first fetched at the mark. The 13 Dec 00Z run had switched 1.5 h after the mark; rows of runs first fetched 4.4 h and 10.4 h after it never changed | The rule cannot store at the mark. The live rule is set after a poll that measures when the API switches (§2) |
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

[`weather_rule.py`](../scripts/spikes/m7/weather_rule.py) `fetch` took a snapshot of the five sites (every frozen variable, both offsets, valid dates two days back to two days ahead) on 13 Dec 2026 at 04:20, then just after each GFS run became usable under the frozen 6-hour rule: 06:02, 07:30, 12:02, 18:02 and 14 Dec 00:02. `compare` takes, per (site, offset, valid hour, variable), the value of the first snapshot in which the row was usable (`available_at` no later than the fetch) and compares it with every later snapshot. The results below are from these six snapshots; a seventh, on 14 Dec at 06:02, is added when it exists.

**Rows stored by the rule change later.** 6,480 keys were first stored usable; their 26,280 later comparisons hold 1,836 differences and no missing value:

| Offset | Variable | Comparisons | Equal | Different |
|---|---|---|---|---|
| 1 | `apparent_temperature` | 1,890 | 1,700 | 190 |
| 1 | `cloud_cover` | 1,890 | 1,868 | 22 |
| 1 | `relative_humidity_2m` | 1,890 | 1,719 | 171 |
| 1 | `shortwave_radiation` | 1,890 | 1,766 | 124 |
| 1 | `temperature_2m` | 1,890 | 1,703 | 187 |
| 1 | `wind_speed_10m` | 1,890 | 1,690 | 200 |
| 2 | `apparent_temperature` | 2,490 | 2,297 | 193 |
| 2 | `cloud_cover` | 2,490 | 2,441 | 49 |
| 2 | `relative_humidity_2m` | 2,490 | 2,316 | 174 |
| 2 | `shortwave_radiation` | 2,490 | 2,348 | 142 |
| 2 | `temperature_2m` | 2,490 | 2,311 | 179 |
| 2 | `wind_speed_10m` | 2,490 | 2,285 | 205 |

**Every differing row was first stored 0.034 h (2 minutes) after its `available_at`**, by the snapshots taken right at the 6-hour mark. Per run, the share of a snapshot's values that equal the newest snapshot's (`compare`, part 3; counts only):

| GFS run | 13 Dec 04:20 | 06:02 | 07:30 | 12:02 | 18:02 |
|---|---|---|---|---|---|
| 12 Dec 12Z (usable from 12 Dec 18:00) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 12 Dec 18Z (usable from 13 Dec 00:00) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 13 Dec 00Z (usable from 06:00) | 0.203 | **0.203** | 1.000 | 1.000 | 1.000 |
| 13 Dec 06Z (usable from 12:00) | 0.308 | 0.308 | 0.353 | **0.353** | 1.000 |
| 13 Dec 12Z (usable from 18:00) | 0.336 | 0.336 | 0.375 | 0.375 | **0.383** |

At the mark (bold), each run's values were still those of the snapshot before: the API had not switched to the run, and served the values it fills in for an unpublished run. The 00Z run had switched by 07:30 (1.5 h after the mark).

**Why the planning assumption fails.** M2 set the 6-hour delay from one metadata read of the `ncep_gfs013` domain, a run available 5.39–5.49 h after initialisation (`docs/m2_data_spike.md` §3). `gfs_seamless` blends `ncep_gfs013` and `ncep_gfs025`, and the Previous Runs API is a separate service. On 14 Dec at 01:07 the metadata showed `ncep_gfs013`'s 13 Dec 18Z run available 5.45 h after initialisation, and `ncep_gfs025`'s newest run still 13 Dec 12Z, available 6.31 h after; its 18Z run was 7.1 h old and not yet available.

**Values served before a run is usable** (the fill-in seen in planning) differ from the run's own values 2,834 times in 4,680 comparisons.

**Next: a poll** ([`weather_poll.py`](../scripts/spikes/m7/weather_poll.py)) fetches Melbourne and both domains' metadata every 10 minutes from 14 Dec 01:07 to 20:00, and `analyze` gives, per run and variable, the last poll still serving the old value and the first serving the settled one, beside the metadata's availability. The live rule is chosen from it.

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
- **Open:** the live weather storage rule (§2), after the poll.

## 7. Re-running

```
uv run python scripts/spikes/m7/dispatch_parity.py download          # caches the listed current files
uv run python scripts/spikes/m7/dispatch_parity.py compare 2026-12-12
uv run python scripts/spikes/m7/weather_rule.py fetch                # one snapshot; repeat over a day
uv run python scripts/spikes/m7/weather_rule.py compare
uv run python scripts/spikes/m7/weather_poll.py poll --until 2026-12-14T20:00   # every 10 min
uv run python scripts/spikes/m7/weather_poll.py analyze
uv run python scripts/spikes/m7/stream_reruns.py cqr                 # about 10 min
uv run python scripts/spikes/m7/stream_reruns.py v2                  # about 1 min
uv run python scripts/spikes/m7/cycle_timing.py
uv run python scripts/spikes/m7/retrain_probe.py
```

The current reports hold about two days, so `compare` works for a day whose files were cached while listed. The database must be running (`make db-up`).
