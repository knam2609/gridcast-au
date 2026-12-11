# GridCast-AU

**Australian electricity forecasting and market intelligence, starting with Victoria.**

GridCast-AU is a production-style data-science system for Australia's National Electricity Market (NEM). It ingests official AEMO market data and archived weather forecasts into PostgreSQL, checks data quality, and evaluates 24-hour-ahead forecasts of regional **demand** and **wholesale spot price** with a leakage-safe, walk-forward backtest.

**Try it:** the [public dashboard](https://gridcast-au.streamlit.app) replays 8 two-day windows of the archive from a recorded snapshot, with no setup.

> **Status: milestones 1–6 of 7 are complete.**
> - Milestone 1 delivered a reproducible Victorian data pipeline and correctly evaluated baseline forecasts for demand and price.
> - Milestone 2 added weather-aware machine-learning forecasts of **demand**. They were judged against success criteria written before any result existed, compared with AEMO's own forecasts, and scored once on a holdout year that was set aside before the model was built.
> - Milestone 3 added **prediction intervals** for demand: conformalised quantile regression on the milestone-2 model. They were judged against pre-registered criteria, compared with AEMO's probabilistic forecasts, and scored once on the same holdout year.
> - Milestone 4 added **market anomaly detection** with a stated false-alarm rate and fact-only evidence for every alert, **SHAP explanations** of the milestone-2 demand model, and a descriptive analysis of when high and negative prices occur. The detectors were frozen before their development run. A disclosed revision of two detectors followed, and both versions were scored once on the holdout year.
> - Milestone 5 serves these results through a read-only **HTTP API**: the demand forecasts with their prediction intervals, the price baselines, the actuals and the anomaly events. On request it rebuilds any demand forecast from the stored model and explains it. Criteria written before any API code existed check that every value it serves equals the stored one exactly.
> - Milestone 6 is a **dashboard** that replays the archive as of any moment, through the API only: what was known then, with what happened afterwards in a separately labelled hindsight layer. A public snapshot, recorded from the API and checked equal to it, lets anyone open it without the stack. Criteria written before any dashboard code existed check that every value it draws equals the API's. The public app is **live** at [gridcast-au.streamlit.app](https://gridcast-au.streamlit.app).
> - A price model and live data are **not built yet**; the sections below say so explicitly.
>
> Every number in this README comes from a generated report:
> - [`reports/m1_baseline.md`](reports/m1_baseline.md): the M1 baselines.
> - [`reports/m2_demand.md`](reports/m2_demand.md): the ML development period.
> - [`reports/m2_aemo.md`](reports/m2_aemo.md): the AEMO benchmark.
> - [`reports/m2_holdout.md`](reports/m2_holdout.md): the holdout, scored once.
> - [`reports/m3_intervals.md`](reports/m3_intervals.md): prediction intervals, development period.
> - [`reports/m3_aemo.md`](reports/m3_aemo.md): intervals against AEMO's probabilistic band (development part).
> - [`reports/m3_holdout.md`](reports/m3_holdout.md): intervals on the holdout, scored once.
> - [`reports/m4_anomalies.md`](reports/m4_anomalies.md): anomaly detection, development, the pre-registered recipe (v1).
> - [`reports/m4_anomalies_v2.md`](reports/m4_anomalies_v2.md): the disclosed revision (v2), development, post hoc.
> - [`reports/m4_holdout.md`](reports/m4_holdout.md): both anomaly recipes on the holdout, scored once each.
> - [`reports/m4_explainability.md`](reports/m4_explainability.md) and [`reports/m4_explainability_holdout.md`](reports/m4_explainability_holdout.md): SHAP and price associations, development and holdout.
> - [`reports/m5_api.md`](reports/m5_api.md): the API's parity, latency and contract checks.
> - [`reports/m6_dashboard.md`](reports/m6_dashboard.md): the dashboard's fidelity, snapshot parity, no-hindsight, disclosure and failure checks.
> - [`reports/figures/m6_public_app.json`](reports/figures/m6_public_app.json): one check of the deployed public app (reported only).

---

## The problem

Electricity must be generated the moment it is consumed. In the NEM, AEMO dispatches generation every **5 minutes**, and the price in each region is set by the marginal offer needed to meet demand. Market participants decide hours ahead how to bid, hedge, charge batteries and schedule maintenance. Network operators and retailers need the same foresight.

GridCast-AU answers five questions for Victoria (`VIC1`):

1. What will electricity demand be over the next 24 hours?
2. What will wholesale prices be?
3. How uncertain are those forecasts?
4. When is the market behaving abnormally?
5. Which factors are associated with unusually high demand or price?

Milestone 1 answers the question that has to come first: **what does a forecast need to beat?** Milestone 2 answers question 1 for demand. It also tests whether the answer holds up on a year the model never saw, and how it compares with the operator's own forecast. Milestone 3 answers question 3 for demand: how wide the uncertainty is, and whether an interval's stated level can be trusted. Milestone 4 answers questions 4 and 5. It flags abnormal market intervals at a stated false-alarm rate, with the observable facts around each one. It also describes which conditions are associated with high demand and extreme prices, without claiming causes. Milestone 5 serves those answers over HTTP, so that a dashboard or another system can use them. It also shows that what it serves is exactly what was scored. Milestone 6 puts them in front of a person: a dashboard that replays any moment of the archive as it was known then, and draws only what the API serves.

## Why electricity forecasting matters

- **Demand forecasts** drive generator commitment, network operations and retail hedging. Errors cost money in both directions:
  - over-forecasting pays for capacity that isn't needed;
  - under-forecasting leaves the system scrambling for expensive fast-start supply.
- **Price** is far more volatile than demand.
  - In Victoria's data, prices ranged from the −$1,000/MWh floor to $19,070/MWh, and 20.4% of 5-minute intervals had a negative price.
  - A model that forecasts demand well does not, on that basis, forecast price well. The two are treated as **separate modelling problems**.
- **Time zones are a trap.** Victoria observes daylight saving, while the market runs on fixed UTC+10. Mishandling this silently shifts every forecast by an hour for half the year.

## Data sources

| Source | Used for | Licence / terms |
|---|---|---|
| AEMO MMSDM monthly archive (NEMWeb): `DISPATCHREGIONSUM`, `DISPATCHPRICE` | 5-minute demand and price; *(milestone 4)* wind, solar, dispatchable and battery output, and AEMO's price flags as reference events (never detector inputs) | AEMO Copyright Permissions: use with attribution |
| `holidays` Python package (VIC) | Public-holiday calendar | MIT |
| AEMC schedule of reliability settings | Price cap/floor, used only for data-quality bounds | Public |
| Open-Meteo Previous Runs (GFS) and Historical Weather (ERA5) APIs *(milestone 2)* | Hourly archived weather forecasts and reanalysis for 5 Victorian sites | CC BY 4.0, non-commercial free tier |
| ABS Regional population 2024-25 *(milestone 2)* | Population weights for the weather sites | CC BY 4.0 |
| AEMO MMSDM "all runs" archives: `PREDISPATCHREGIONSUM`, `P5MIN_REGIONSOLUTION` *(milestone 2)* | AEMO's own demand forecasts, as a **benchmark only**, never a model input | AEMO Copyright Permissions |
| NEMWeb daily dispatch reports (`DispatchIS_Reports`) *(milestone 2)* | The last day of holdout targets (1 Oct 2026), not yet in the monthly archive; loaded only after an exact match check against a month already in it | AEMO Copyright Permissions |

**How files are fetched.**
- Files come from AEMO's public file server with a project User-Agent, rate limiting, retries and a SHA-256-verified cache.
- No web pages are scraped.
- [`docs/data_sources.md`](docs/data_sources.md) gives, for each source, the URLs, schemas, timestamp conventions, measured missing-data characteristics and limitations.

> Data source: Australian Energy Market Operator (AEMO), MMS Data Model monthly archive and NEMWeb dispatch reports. © AEMO.
> Weather data by [Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0), from NOAA GFS and ECMWF ERA5. Population: Australian Bureau of Statistics, Regional population 2024-25 (CC BY 4.0).

## System architecture

```mermaid
flowchart LR
    A[NEMWeb MMSDM<br/>monthly zips] -->|list, download,<br/>sha256 cache| B[MMS CSV parser<br/>columns by name]
    N[NEMWeb daily<br/>dispatch reports] -->|after a match<br/>check| B
    B --> C[Standardise<br/>NEM time → UTC<br/>pricing run, dedup]
    C --> D[pandera<br/>schema validation]
    D -->|COPY + upsert| E[(PostgreSQL)]
    H[holidays + DST<br/>calendar] --> E
    W[Open-Meteo<br/>GFS runs + ERA5] -->|run time and<br/>availability kept| E
    P[AEMO pre-dispatch<br/>benchmark only] --> E
    E --> F[SQL data-quality<br/>checks]
    E --> G[Baseline<br/>walk-forward]
    E --> X[Features known<br/>at the issue time]
    X --> L[ML walk-forward<br/>LightGBM + ridge]
    G -->|model_runs<br/>forecast_metrics| E
    L -->|model_runs<br/>forecast_metrics| E
    G --> Q[parquet<br/>predictions]
    L --> Q
    Q --> I[Prediction intervals<br/>conformal, QR, CQR]
    I -->|model_runs<br/>forecast_metrics| E
    E --> AN[Anomaly detectors<br/>p-values, events, evidence]
    Q --> AN
    I --> AN
    AN -->|anomalies<br/>model_runs| E
    Q --> SH[TreeSHAP of the<br/>stored models]
    SH --> AN
    E --> R[Generated reports<br/>reports/*.md]
    Q --> PB[gridcast publish<br/>every row read back]
    I --> PB
    PB -->|forecasts<br/>forecast_intervals| E
    E --> API[Read-only API<br/>FastAPI in Compose]
    L -->|stored models,<br/>read-only| API
    API --> DB[Dashboard<br/>Streamlit + Plotly]
    API -->|recorded,<br/>checked equal| SN[Public snapshot<br/>8 windows]
    SN --> PA[Public app<br/>the same dashboard]
```

| Layer | Implementation |
|---|---|
| Storage | PostgreSQL 17 (Docker Compose). Schema managed by **Alembic, with migration bodies in plain SQL** (`sql/schema/`) |
| ETL | `src/gridcast/ingestion/`: NEMWeb client, streaming MMS parser, standardisation, Open-Meteo client, AEMO forecast and daily-report loaders, per-month lineage in `ingestion_runs` |
| Validation | pandera schemas (structural) + 27 SQL data-quality checks (`sql/checks/`) stored in `dq_results` |
| Features | `features/`: DST-aware local calendar, demand history known at the issue time, population-weighted weather taken from the latest forecast run published by the issue time (`weather/`). Listed in [`docs/feature_catalogue.md`](docs/feature_catalogue.md) |
| Forecasting | `forecasting/origins.py` (leakage-safe geometry), `models/baselines.py`, `models/ml.py`, `forecasting/walkforward.py` (quarterly retrains, per-retrain selection) |
| Evaluation | Metrics by lead time and segment, pre-registered success criteria, AEMO benchmark, the holdout lock (`evaluation/holdout.py`), provenance (git SHA, config hash, batch id) |
| Intervals | `intervals/`: rolling conformal calibration with exact rolling order statistics, quantile LightGBM, CQR, the half-hour recalibration for the AEMO comparison, the recipe freeze and the holdout lock (`intervals/holdout.py`) |
| Anomalies | `anomalies/`: six detectors with rolling conformal p-values (milestone 3's order statistics), the event merge, evidence and fact-only summaries, synthetic injection, the recipe freeze per version and the holdout lock (`anomalies/holdout.py`) |
| Explanations | `explainability/`: TreeSHAP of the stored milestone-2 boosters behind the E1 reproduction gate, the whole-forecast decomposition, and the price associations |
| Serving | `serving/`: `gridcast publish` loads the scored forecasts, the rearranged intervals and the price baselines into Postgres (binary COPY, migration `0009`). It reads every row back against its parquet source and records each publication |
| API | `api/`: FastAPI on uvicorn with typed pydantic responses and a read-only engine. Recompute and explain run through milestone 2's and milestone 4's own code. The OpenAPI contract is committed (`docs/openapi.json`), and `api-verify` checks the container (`Dockerfile`, Compose service `api`) |
| Dashboard | `src/gridcast/dashboard/`: Streamlit + Plotly pages that read the API and nothing else. The package imports nothing else from the project, and the public app installs only `dashboard/requirements.txt`. The replay rules are in `asof.py`. `showcase/` holds the snapshot's window rule and exporter, the V1–V5 verifier, the screenshots and the check of the deployed app |
| Tooling | uv, Python 3.12, ruff, mypy, pytest + hypothesis, structlog, typer CLI, LightGBM, scikit-learn, FastAPI, httpx, Streamlit, Plotly, Playwright (screenshots only) |

The schema keys every table by `region_id`, so adding another NEM region is a configuration change (`configs/base.yaml`), not a migration.

## Data quality

The data covers October 2021 (the start of 5-minute settlement) to September 2026: 60 monthly archives and **525,888 five-minute Victorian intervals**.

- **All fail-level checks pass:**
  - no missing intervals, duplicates, off-grid timestamps or future timestamps;
  - no intervals missing demand or price;
  - no demand outside 0–12,000 MW;
  - no price outside its financial year's cap and floor.
- **Warn-level checks report real market states rather than errors.** These include administered pricing, the June 2022 market suspension (3,214 intervals) and other price post-processing flags. They are evaluated as separate segments, not removed.
- **The strict parser caught a wrong assumption.**
  - The first full load rejected 15 months because `DISPATCHPRICE.APCFLAG` contained values such as 4, 8 and 20.
  - The documentation confirmed that `APCFLAG` is a **5-bit field**, not a yes/no flag. Its bits mean administered price, VoLL override, market cap/floor binding, manual overwrite, and loss-factor scaling.
  - Migration `0002` now stores the raw code and decodes each bit into its own column.
  - A lenient parser would have silently mislabelled those intervals.
- **AEMO's table versions changed during the period** (`DISPATCHREGIONSUM` v5 → v8 → v9). Columns are matched by name, never by position, so no code change was needed.
- **Intervention runs appear in 6 months.** The *pricing* run (`INTERVENTION = 0`) is kept for both demand and price, so the two targets stay consistent.
- **Supply data (milestone 4).** Wind and solar output, AEMO's unconstrained intermittent generation forecast (UIGF), dispatchable and battery output were re-parsed from the cached `DISPATCHREGIONSUM` files. Wind's cleared output exceeds its UIGF in 655 intervals and solar's in 33 (a warn-level check); the values are kept as published (`docs/data_sources.md` §8).
- **One more day for the holdout (milestone 2).** 1 October 2026 was loaded from NEMWeb's daily dispatch reports, because its monthly archive was not yet published. First, a whole month already in the archive was read from the daily reports and compared. September 2026 matched exactly: demand was identical at all 8,640 intervals. The details are in `docs/data_sources.md` §7.

## Forecasting methodology

**Setup:**
- Forecasts are issued every **30 minutes**.
- Each forecast covers the next **288 five-minute intervals** (24 hours).
- M1's baseline test window has 86,113 issue times in 59 monthly walk-forward folds.
- M2's ML models start in November 2022, after a year of training data, and retrain every 3 months.

**Leakage safety.** This matters more than model sophistication. At issue time *o*:
- Observed data is limited to intervals ending at or before *o* (with a configurable publication latency).
- **Calendar** attributes of the target interval are used, because they are known in advance.
- Any lag *k* applied to the target is allowed only when *k* ≥ horizon.
- Fitted components (such as median profiles) use data strictly before the issue time.
- **Weather (M2)** comes from the latest archived GFS forecast run published by *o*. Publication is assumed 6 h after the run time; 8 h is tested as a sensitivity.
  - Observed weather at the target time would leak the future, so it is used only by the **D** variant. D is an upper bound, never a forecast.

These rules are enforced in code (`assert_known`) and verified by **property-based tests**. Hypothesis replaces every value after the information cutoff with random noise, or deletes forecast runs not yet published, and each forecast or feature must stay bit-for-bit identical.

**Validation.** There is no random splitting:
- Origins are processed in chronological folds. Models are fit before each fold on data available at that time.
- **The final 12 months (Oct 2025 → Sep 2026) are a holdout.**
  - M1 reported its baselines there separately.
  - M2 froze its model configuration before looking at the holdout, then scored it **once**. `gridcast evaluate-holdout` refuses to run again for the same configuration.
- All models are scored on exactly the same (issue time, horizon) pairs. That is 24.8 million per model in M1. In M2 it is 14,436,480 in development and 5,045,760 in the holdout.

**Metrics:**
- Demand: MAE, RMSE, MAPE and bias.
- Price: MAE, RMSE, median absolute error and bias. MAPE is meaningless when prices are zero or negative.
- Results are reported by lead time and by segment.
  - Segments: evening peak, weekends, public holidays, DST-change days, "normal" market conditions, price spikes (> $300/MWh), negative prices and market intervention.
  - M2 adds hot days (≥ 35 °C) and very cloudy days.
  - Market-state and weather segments are defined by what actually happened, so they are diagnostics, not inputs a forecaster could use.

**Time handling:**
- AEMO timestamps are interval-*ending* NEM time (fixed UTC+10). They are stored as UTC `timestamptz`.
- Local Melbourne time is derived only for calendar features.
- Days when the clocks change have 276 or 300 intervals instead of 288. Tests cover the DST transitions.

## Baselines

| Target | Baseline | Forecast |
|---|---|---|
| both | Persistence | Last known value, for every horizon |
| both | Daily naive | Same interval 24 h earlier (steps back further if not yet known) |
| both | Weekly naive | Same interval 7 days earlier |
| price | 28-day median profile | Median over the previous 28 local days, by day type (working / weekend-or-holiday) × 5-minute local time slot; refreshed daily |

Together these baselines form the **baseline envelope**: the lowest error at each lead time. Any ML model must beat that envelope, not just the weakest baseline, to justify its complexity.

## Models

**Milestone 2: demand.** Gradient-boosted trees (LightGBM) and ridge regression, built as three variants that differ only in their weather inputs:

| Variant | Weather inputs | Role |
|---|---|---|
| **A** | none | Shows what weather adds |
| **C** | GFS temperature forecasts, as published by the issue time, population-weighted over 5 sites | **The headline model**: a forecast that could have been made at the time |
| **D** | ERA5 reanalysis temperature at the target time (the same features as C) | Perfect-foresight upper bound. C − D is the cost of temperature-forecast error |
| C⁺ / D⁺ | C / D plus apparent temperature, humidity, cloud cover and solar radiation | Reported, not pass/fail. These variables are archived only from 2024-01-19, so C⁺/D⁺ train on a shorter history |

**How the models are fit.**
- **Four fits per model,** one per lead band: 5 min–30 min, 35 min–2 h, 2 h 5 min–6 h and 6 h 5 min–24 h.
- **What each fit predicts** is chosen at every retrain from four target forms:
  - demand itself;
  - a correction to the same time yesterday;
  - a correction to the latest demand;
  - a correction to the latest demand plus yesterday's change.
- **Retrains every 3 months** use all data before the retrain. Settings are re-selected each time on the last 8 weeks before it:
  - target form;
  - LightGBM objective and size;
  - ridge penalty.
- **The training sample** is every 30-minute issue time, with targets staggered every 15 minutes.

**How the evaluation was protected.**
- **Pre-registered criteria.** The success criteria S1–S5 were written in [`docs/plans/m2_plan.md`](docs/plans/m2_plan.md) §3 before any ML result existed. They judge LightGBM C against the baseline envelope on identical pairs.
- **A second development run, disclosed.**
  - The first development run passed S1–S4, but it lost to persistence at 5 minutes and jumped at its only band boundary.
  - A second run with four lead bands and one more target form was then evaluated under an adoption rule written before its results. It was adopted.
  - Both runs are shown in `reports/m2_demand.md`. Because the development period was looked at twice, its numbers are slightly optimistic.
- **The freeze.** The configuration (hash `b88eae0a04e176af`) and the model and feature code were then **frozen**, before the AEMO comparison and before any holdout scoring.
- **The single holdout run.**
  - It first had to reproduce the development run's stored forecasts and fits for Aug–Sep 2025 exactly. It did, for all three evaluation sets.
  - Only then did it score the holdout.

## Uncertainty

**Milestone 3: prediction intervals for demand.** The headline is an **80% interval** (AEMO's POE90–POE10 range); 50% and 95% intervals are also reported. The method, the success criteria U1–U5 and the scoring were fixed in [`docs/plans/m3_plan.md`](docs/plans/m3_plan.md) before any interval existed.

**Methods, compared on identical (issue time, lead) pairs:**
- **Conformal intervals around a stored point forecast.** The lower and upper bounds come from separate quantiles of past signed errors, so an interval can be asymmetric and absorb a bias. They are built around LightGBM C and, as *interval baselines*, around persistence, daily naive and weekly naive.
- **Quantile LightGBM C (QR).** The milestone-2 model's features, training rows and retrain schedule, with a pinball-loss objective for six quantiles. Each quantile picks its own target form and leaf count at every retrain.
- **Conformalised quantile regression (CQR), the pre-registered headline.** The QR bounds corrected by the same rolling conformal calibration, with one score per side (Romano et al. 2019).

**How the intervals are calibrated:**
- **Past data only.** At each issue time, the calibration set for a lead holds only errors whose target was already known.
- **Settings re-selected every quarter.** 24 candidate settings run continuously: calibration windows of 4, 8, 13 or 26 weeks; per lead, or per lead and 3-hour block of the day; and adaptive conformal steps γ ∈ {0, 0.001, 0.005} (Gibbs & Candès 2021). At each quarterly retrain, the one with the best interval score over the previous 8 weeks is used for the next quarter.
- **Leakage tests.** Property tests perturb actual demand after an issue time, and forecasts issued after it, and check that every interval issued at that time is unchanged. Control tests show the checks fail when the rule is broken by one step. The reports run these tests themselves.

**How the evaluation was protected:**
- **The freeze.** The interval recipe (hash `d34273400899af69`) and its code were frozen at commit `bc5337e`, before AEMO's band was loaded for the comparison and before any holdout interval existed. Before the freeze, the frozen code had to recompute the stored development intervals exactly.
- **The single holdout run.**
  - The quantile models were first fitted over the holdout and stored without any score. Their first retrain had to reproduce the development fits exactly.
  - One locked run then built every interval over one continuous run from November 2022, so calibration windows carry across the boundary.
  - Before scoring anything, it had to reproduce all 10 stored development interval runs exactly. It did.
- **Disclosed:** the holdout year is new for intervals, but its point errors, including the winter under-forecast, were seen in milestone 2 before the interval recipe was designed.

**Scores.**
- *Coverage:* the share of actuals inside the interval.
- *Interval score* IS₈₀ = width + 10 × the distance by which the actual falls outside. It rewards a narrow interval only if the interval keeps its coverage. Lower is better.
- *Weighted interval score (WIS):* the same, combined over the three levels and the point forecast.

*Not yet built:* price intervals (they need a price model), and serving intervals through the `forecasts` table and the API (milestone 5).

## Anomaly detection

**Milestone 4: detectors with a stated false-alarm rate, and evidence instead of causes.** The detectors, their settings and the criteria were fixed in [`docs/plans/m4_plan.md`](docs/plans/m4_plan.md) before any detector code or score existed. Every score at a 5-minute interval uses only data known by that interval's end, so the same code can run live.

| # | Detector | Score |
|---|---|---|
| D1 | Unusual demand | Robust z against the same local half-hour of the previous 28 days, business days and weekends apart |
| D2 | Unexpected demand, 5–30 min ahead | How far demand falls outside milestone 3's raw 2.5–97.5% quantile band from the latest forecast, scaled by the band's width |
| D3 | Unexpected demand, day ahead | The same, against the forecast issued 23.5–24 h earlier |
| D4 | Unusual price | Robust z of asinh(price / $10) against its half-hour profile, both directions (v2: $100) |
| D5 | Volatility change | Log ratio of the last hour's price volatility to its 7-day median, both directions |
| D6 | Multivariate | An Isolation Forest on nine signed features (the detectors' own z-scores, supply and interchange), refitted each month (v2: a robust Mahalanobis distance) |

Two fixed price lines, $300 and $5,000/MWh, flag high prices whatever the recent past. Their events are counted separately.

**Calibrated alerts.**
- Each score becomes a conformal p-value against the detector's own trailing 26 weeks (52,416 intervals). It is computed with milestone 3's exact rolling order statistics.
- *Notable* means p ≤ 0.001, about 2 intervals a week per detector. *Severe* means p ≤ 0.0001.
- Alerts less than 30 minutes apart merge into one event.

**Evidence, not causes.**
- Each event carries 47 labelled facts. They cover values against their profiles, the model's forecasts and bands, AEMO's own forecasts, supply, weather and operator flags. For a demand event they also include the SHAP breakdown of the demand forecast at its peak.
- Each fact is marked *known at the time* or *retrospective*.
- A three-sentence summary is written from fixed templates. A test bans causal wording such as "because", "due to" and "driven by".

**Pre-registered criteria:**
- **A1, alert budget:** for every detector, the share of intervals at p ≤ 0.01 must lie in [0.5%, 2%], and at p ≤ 0.001 in [0.05%, 0.2%].
- **A2, reference events:** every AEMO-flagged *class-P* event is caught (price at a cap, floor or administered limit; the flags are never inputs).
- **A3, detection power:** ≥ 90% of synthetic injections detected at each detector's largest size, e.g. ±2,000 MW of demand for an hour, or $15,000/MWh for 30 minutes.
- **A4, evidence:** complete, with no banned phrase.
- **A5, causality tests:** truncating or randomising the future changes nothing, and a deliberately leaky control fails.
- **E1, SHAP:** every explanation reproduces the stored forecast.
- **A6, holdout:** scored once.

**How the evaluation was protected:**
- **Frozen before development, too.** No setting was tuned: every one was fixed in the plan. The recipe (hash `2ce8b3fc523ae81c`) was frozen before its development run, so even the development verdicts are blind.
- **A disclosed revision.** The pre-registered recipe, v1, failed three development criteria.
  - A read-only diagnosis ([`docs/m4_v1_diagnosis.md`](docs/m4_v1_diagnosis.md)) found design defects in two detectors. D4's asinh(price / $10) makes a move from −$50 to +$50 as large as a 95-fold spike. D6's Isolation Forest saturates, so a one-feature extreme can't stand out.
  - v2 changes only D4 and D6, and was frozen separately (`44abbf4b24cf6ac8`). Its development verdicts are labelled post hoc.
  - Milestones 5 and 6 serve v2. That was decided before any holdout score, so the holdout chooses nothing.
- **One holdout run per version.** Each first reproduced its own development run exactly. It then checked that its continuous run's development part equals the stored development batch, and only then scored the holdout.

**Explanations.**
- SHAP values come from LightGBM's built-in TreeSHAP on the stored milestone-2 models, never refitted.
- Each fit's anchor (e.g. the latest demand) is credited to the features it is built from, so every forecast decomposes exactly into a constant plus feature contributions.
- E1 requires each recomputed forecast to equal the stored one bit for bit.

**Price associations** are the rates of prices above $300/MWh and below $0 by same-interval conditions, with day-block bootstrap intervals. They are associations only.

## The API

**Milestone 5: serve what was scored, and check that it is.** The design and the criteria P1–P6 were fixed in [`docs/plans/m5_plan.md`](docs/plans/m5_plan.md) before any API code or measurement existed. The API adds no data and no forecast. Every value it returns was scored by a milestone report, or is an exact recomputation of one.

**What is served.** Victoria, at issue times every 30 minutes from 1 August 2023 to 30 September 2026 (NEM time): the development period, then the holdout year. Every response names its split.

| Product | Source | Served as |
|---|---|---|
| Demand forecasts | LightGBM C (milestone 2): the second development run, then the single holdout run | 288 leads per issue time, `null` where nothing was stored (286,080 development pairs, none in the holdout) |
| Demand intervals, 50%, 80% and 95% | CQR (milestone 3), with each pair's six bounds sorted so that the levels nest | Three lower and three upper bounds beside each point |
| Price | Milestone 1's baselines: persistence and the 28-day median profile | Labelled as baselines, with no intervals. Their last issue time is 00:00 on 30 September 2026 |
| Anomaly events | Recipe v2 (milestone 4), development (from 1 May 2022) and holdout | A page of events, or one event with its evidence |
| Actuals | 5-minute demand and price, with AEMO's price flags | Up to 7 days per request |

**Endpoints.** Every endpoint is a GET. Times are ISO 8601 with an offset (such as `Z`), and a time without one is rejected. `region` defaults to `VIC1`, the only region published. The interactive documentation is served at `/docs`, and the contract is committed as [`docs/openapi.json`](docs/openapi.json).

| Path | Parameters | Returns |
|---|---|---|
| `/health` | none | `status` (`ok` or `degraded`), the image's `build` (commit and dirty flag), one check per dependency, and the published ranges |
| `/v1/meta` | none | Each product's runs, batches, commits, config hashes, issue-time ranges and scored metrics by split; the disclosures; the licences and attribution |
| `/v1/forecasts/demand` | `issue_time` (30-minute grid) | `split`, the run ids and the interval method. Per lead: `target_end`, `lead_minutes`, `point_mw`, and `lo95_mw` … `hi95_mw` |
| `/v1/forecasts/demand/evolution` | `target_end` (5-minute grid) | Every forecast issued for that target in the 24 hours before it (at most 48): issue time, split, lead, point and bounds |
| `/v1/forecasts/demand/recompute` | `issue_time` | The forecast rebuilt from the stored model: `matches_stored`, `leads_differing`, `max_abs_diff_mw` and the fits used. Per lead: `recomputed_mw` beside `stored_mw` |
| `/v1/forecasts/demand/explain` | `issue_time`, optional `lead` | E1's `gate`. Per lead: `forecast_mw` = `anchor` + `base_value_mw` + the contributions, by feature (with the value the model saw) and by family |
| `/v1/forecasts/price` | `issue_time` | Both baselines per lead (`persistence_aud_mwh`, `median_profile_aud_mwh`), labelled as baselines |
| `/v1/actuals` | `start`, `end` (at most 7 days) | Per 5-minute interval: `demand_mw`, `price_aud_mwh`, the price status and AEMO's flag bits |
| `/v1/anomalies` | `start`, `end`; optional `tier`, `category`, `detector`, `limit` (at most 500, default 100), `after` | v2 events (times, tier, detectors, categories, lowest p, summary), paged with a keyset cursor (`next`) |
| `/v1/anomalies/{event_id}` | none | One event with its full evidence |

```bash
make api-up   # build and start the API container on 127.0.0.1, port GRIDCAST_API_PORT (default 8000)
curl -s http://127.0.0.1:8000/health
# 288 leads issued at 15:30 NEM time on 20 January 2026 (holdout); then the same forecast rebuilt, and lead 48 explained
curl -s 'http://127.0.0.1:8000/v1/forecasts/demand?issue_time=2026-01-20T05:30:00Z'
curl -s 'http://127.0.0.1:8000/v1/forecasts/demand/recompute?issue_time=2026-01-20T05:30:00Z'
curl -s 'http://127.0.0.1:8000/v1/forecasts/demand/explain?issue_time=2026-01-20T05:30:00Z&lead=48'
# every forecast of one target, the price baselines, one NEM day of actuals, a month's severe anomalies
curl -s 'http://127.0.0.1:8000/v1/forecasts/demand/evolution?target_end=2026-01-21T05:30:00Z'
curl -s 'http://127.0.0.1:8000/v1/forecasts/price?issue_time=2026-01-20T05:30:00Z'
curl -s 'http://127.0.0.1:8000/v1/actuals?start=2026-01-19T14:00:00Z&end=2026-01-20T14:00:00Z'
curl -s 'http://127.0.0.1:8000/v1/anomalies?start=2026-07-01T00:00:00Z&end=2026-08-01T00:00:00Z&tier=severe'
```

**How the served values stay exact.**
- **Publication.** `gridcast publish` loads the forecasts, intervals and price baselines into Postgres, one row per lead: 63,378,240 rows. It then reads every row back and compares it with its parquet source bit for bit (P1), and checks that every interval pair nests (P4). A CHECK constraint also rejects a row that does not nest.
- **Floats.** The forecasts and bounds are float32. Postgres holds them exactly (points in `forecasts`' `double precision` column, bounds as `real`). The API writes each one as the exact float64 value of the stored float32, so a client that casts back to float32 recovers the stored bits.
- **Read-only.** Every database connection is read-only (`default_transaction_read_only`), and the API has no write path.
- **Recompute** rebuilds an issue time's 288 feature rows from the database and runs the stored boosters through milestone 2's own code. Each lead must equal the stored float32, and must be `null` exactly where nothing was stored. The forecasts were made on macOS and the container runs Linux, so this is a real check for train/serve skew.
- **Explain** runs milestone 4's TreeSHAP behind E1's gate. If the decomposition does not reproduce the forecast, the explanation is withheld (a 500 carrying the gate's result) rather than served.
- **Errors.** An invalid input returns 422, a valid one with nothing published 404, and a dependency that is down 503, each as `{"detail": "<message>"}`. User input never produces a 500. Without the drive that holds the model files, the stored endpoints keep working, and recompute and explain answer 503.
- **The container** is `python:3.12-slim` with the locked dependencies, running one uvicorn worker as a non-root user. It listens on 127.0.0.1 only, has no authentication, and allows GET requests from any origin, for the dashboard (milestone 6). The image records its commit and whether the files it copies were dirty, and `/health` serves both.

**Pre-registered criteria** (judged on the Compose service, Linux arm64):
- **P1, publication parity:** every published value equals its parquet source, with every row read back. The interval hit counts recomputed from Postgres equal milestone 3's.
- **P2, API parity:** on a seeded sample, every served value equals its source. The sample is 20 issue times per retrain fold (280 in all), 280 evolution targets and 50 days of actuals, plus every v2 event, paged and by id.
- **P3, recompute parity:** at the same 280 issue times, all 288 leads rebuilt equal the stored float32, and explain passes E1's gate.
- **P4, nesting:** lo95 ≤ lo80 ≤ lo50 ≤ hi50 ≤ hi80 ≤ hi95 in every published pair.
- **P5, latency:** client-side p95 at most 100 ms for each stored endpoint (500 requests each), and at most 500 ms for recompute and for explain of all leads (200 each). Requests go one at a time from the host, in one seeded order.
- **P6, contract:** the served schema equals the committed one, and a table of invalid inputs returns its documented 4xx with a message. A property-based search over the query parameters finds no 500.

**How the check was protected.**
- `gridcast api-verify` refuses to run unless the running image is the checkout's commit and both are clean, so one commit names the whole run. Every run is kept.
- This is a software check, not a statistical holdout. A fix and a rerun would be allowed, shown beside the first run; none was needed.
- The criteria cover neither accuracy (nothing is re-scored) nor load (there is no concurrency test).

## The dashboard

**Milestone 6: show what was scored, as it was known at the time.** The design and the criteria V1–V5 were fixed in [`docs/plans/m6_plan.md`](docs/plans/m6_plan.md) before any dashboard code existed. The dashboard is a client of the milestone-5 API and of nothing else. Every value it draws is a field of an API response, and it computes no number of its own: it converts times (UTC → NEM time) and chooses which served values to show.

**Replay as of a moment *t*.** The viewer picks *t* in NEM time and steps it by 30 minutes or a day. Each page shows what was known at *t*:
- the forecast shown is the latest one issued at or before *t*;
- actuals after *t* appear only in a **hindsight layer** (grey, dashed, labelled), which one switch turns off;
- an anomaly event appears once its first interval has passed. While it is still open, it shows only "alert open since …"; its detail appears once it has closed (30 quiet minutes after its last interval);
- evidence published after an event (`retrospective`) is in the hindsight layer;
- the scorecard is labelled as whole-period hindsight.

| View | Shows |
|---|---|
| Forecast explorer | The 24-hour demand forecast issued at or before *t*, with its 50/80/95% intervals and the actuals; the two price baselines on a second chart |
| Anomaly browser | The v2 events known at *t*, on a timeline and in a table, filtered by tier, category and detector; a closed event's summary and its evidence, each item with its source and whether it was known at the time |
| Forecast explanation | The SHAP decomposition of the shown forecast at a chosen lead, by feature family and by feature, and how it adds up to the stored forecast |
| Evolution and scorecard | Every forecast of one half-hour target issued by *t*, against its issue time; the pooled metrics that `/v1/meta` serves |

Every page shows the `/v1/meta` disclosures that apply to it, word for word, the split wherever a forecast is drawn, and the data licences.

![Forecast explorer](reports/figures/m6_forecast.png)
*Forecast explorer, from the public snapshot: window 2, the holdout's highest-error day (Sun 9 Aug 2026), at 00:00 NEM. The forecast issued then, with the day's actuals in the hindsight layer.*

![Evolution and scorecard](reports/figures/m6_evolution.png)
*Evolution, at the same moment. The target is the one, of the 48 the page offers, where the forecast shown at t is furthest from the actual (13:00 NEM, 3,388.8 MW apart). The forecasts of it issued by t are drawn against their issue time; the actual is hindsight.*

![Anomaly browser](reports/figures/m6_anomalies.png)
*Anomaly browser: window 6, the holdout's largest severe event (event 2401, Wed 8 Jul 2026), at the window's last issue time (23:30 NEM). The event has closed, so its summary and evidence show. The events table is collapsed.*

![Forecast explanation](reports/figures/m6_explain.png)
*Forecast explanation, at the same moment: the forecast issued at 23:30 NEM, at the lead it opens on (its highest point).*

The screenshots come from `make dashboard-screenshots`, which serves the app from the snapshot file and photographs it with Playwright and Chrome. The moments are set by the window rule, not chosen by eye, and so are the event and the target. [`reports/figures/m6_screenshots.json`](reports/figures/m6_screenshots.json) records each image's moment, choice and commit.

**Two ways to run it.**
- **Locally, against the API.** `make dashboard-up` starts the API, then the dashboard on http://127.0.0.1:8501. Any moment from August 2023 to September 2026 can be replayed, and explanations are computed on request.
- **From the public snapshot**, without the API or the database. The public app, [gridcast-au.streamlit.app](https://gridcast-au.streamlit.app), runs on Streamlit Community Cloud from `main`. It downloads the snapshot from the [`m6-snapshot`](https://github.com/knam2609/gridcast-au/releases/tag/m6-snapshot) release and refuses it unless its SHA-256 is the one `dashboard/snapshot.json` records. To run it from a downloaded copy instead: `GRIDCAST_DASHBOARD_SOURCE=snapshot GRIDCAST_DASHBOARD_SNAPSHOT=<the file> uv run streamlit run dashboard/streamlit_app.py`.

**The public snapshot.**
- **What it holds:** 4,611 API responses (134.6 MB), recorded from the clean API image of `1136a82`. Those are every response the pages can ask for at any moment of 8 two-day windows, with explanations at every lead, plus all 1,127 v2 events.
- **The windows were chosen by a rule**, fixed before any daily error was computed (the event ranking had been seen while planning). They include each split's worst-forecast day, as [`docs/m6_snapshot_windows.md`](docs/m6_snapshot_windows.md) shows:

  | Window | Rule | Split | Day (NEM) |
  |---:|---|---|---|
  | 1 | highest-error day (MAE 1,147.4 MW) | development | Mon 16 Dec 2024 |
  | 2 | highest-error day (MAE 970.7 MW) | holdout | Sun 9 Aug 2026 |
  | 3 | median-error day | development | Wed 3 Jul 2024 |
  | 4 | median-error day (the public app opens here) | holdout | Sat 11 Apr 2026 |
  | 5 | largest severe event (event 1644, 5 detectors) | development | Tue 13 Feb 2024 |
  | 6 | largest severe event (event 2401, 4 detectors) | holdout | Wed 8 Jul 2026 |
  | 7 | highest price ($17,500.00/MWh) | development | Mon 5 Aug 2024 |
  | 8 | seeded draw | holdout | Sun 19 Oct 2025 |

- A sidebar picker lists the windows, and *t* stays inside the chosen one.
- **Its integrity:** `dashboard/snapshot.json` records the file's SHA-256, and the app refuses a file that differs.
- **What stays private:** no API or database is public, and recompute stays local. The public app installs only `dashboard/requirements.txt`: Streamlit, Plotly, httpx and tzdata, with their pinned dependencies.

**Pre-registered criteria.** `gridcast dashboard-verify` judges what Streamlit would send to the browser: chart specs, table data and text, not pixels. It judges two sets. **S** is the public snapshot: every view at each of the windows' 768 issue times, plus a seeded explanation lead per moment and every evolution target at each window's last moment. **L** is 200 seeded moments against the live API.
- **V1, fidelity:** every value handed to a chart or table equals the API field it comes from, exactly. No drawn value lacks a source field. Every lead's explanation figure is also built and checked at every S moment.
- **V2, snapshot parity:** every recorded response equals the live API's answer to the same request, and S asks for nothing the snapshot lacks.
- **V3, no hindsight:** every replay rule above holds in S and L. Unit property tests cover random moments, off-grid minutes and the split boundary.
- **V4, disclosures:** each view shows every disclosure that applies, word for word, with the split label and the licences.
- **V5, failure behaviour:** no page shows a traceback or an exception's text when the API is unreachable, answers 404, 422 or 500, or runs without its model files. A tampered snapshot is refused.

**How the check was protected.**
- `gridcast dashboard-verify` refuses unless the API and dashboard images are the checkout's clean commit.
- It also refuses unless nothing the API runs has changed since the snapshot's export. Only the dashboard's own code, the CLI and the config's `dashboard` section may differ, and a unit test shows the API imports none of them.
- Every run is kept. As in milestone 5, a fix and a rerun would be allowed, shown beside the first run; none was needed.

## Results

### The dashboard: fidelity, snapshot parity and no hindsight (milestone 6)

From [`reports/m6_dashboard.md`](reports/m6_dashboard.md): the first verification run, on 2 December 2026, against the clean API and dashboard images of `1ce85c9`.

| # | Pre-registered criterion | Result |
|---|---|---|
| V1 | Every drawn value equals its API field | **PASS**: 5,414 page states in S and L. 3,666,626 chart points and 5,672,370 table cells compared, 0 states failing. 221,184 explanation figures built, 0 problems |
| V2 | The snapshot equals the API | **PASS**: 4,611 of 4,611 recorded responses equal the live API's. S asked for 0 requests the snapshot lacks |
| V3 | No hindsight | **PASS**: 5,414 page states, 0 failing |
| V4 | Disclosures | **PASS**: 5,414 page states, 0 failing |
| V5 | Failure behaviour | **PASS**: 31 of 31 cases |

**5 of 5 criteria pass on the first verification run.** Nothing was rerun.

| View | Page states (S + L) | p50 page run, S (s) | p95 page run, S (s) | p50 page run, L (s) | p95 page run, L (s) |
|---|---:|---:|---:|---:|---:|
| Forecast explorer | 768 + 200 | 0.109 | 0.166 | 0.090 | 0.129 |
| Anomaly browser | 768 + 200 | 0.095 | 0.143 | 0.066 | 0.072 |
| Forecast explanation | 1,536 + 398 | 0.061 | 0.124 | 0.058 | 0.502 |
| Evolution and scorecard | 1,144 + 400 | 0.062 | 0.147 | 0.059 | 0.093 |

- **The public snapshot is the API, byte for byte.** Every one of the 4,611 recorded responses was requested again from the live API. All were equal, and all were byte-identical. The snapshot was recorded from the API at `1136a82`, the verification ran it at `1ce85c9`, and the gate showed that only files the API never imports had changed in between.
- **Nothing is drawn from after *t*, outside the hindsight layer.** This held at all 5,414 page states, and in all 221,184 explanation figures.
- **Every failure is a message, not a traceback.** That held against a closed port, against 404 and 422 from the real API, against 500 from a stub (the API never answers 500 to user input), and against the API restarted without its model files. In the last case the stored views still drew, and the explanation showed the API's reason. A snapshot with one byte changed was refused, both as a local file and as a download (from a mock server: the release was not published yet).
- **Pages draw fast, except a live explanation.** The median page run took 0.058–0.109 s. A live explanation, the first time an issue time is shown, waits for the API's all-lead explain request (p95 497.8 ms in L).
- **The pages were judged on the host, not in the dashboard container.** They ran under Streamlit's `AppTest`, with the same pinned Streamlit as the image. The container holds only what the public app installs, so the checks cannot run inside it. It had to be healthy, and the clean image of the same commit.

**The deployed app, checked once (reported only, not a criterion).** `make dashboard-check-public` opened the public app in a fresh headless Chrome, after a reboot of the app and with no visit in between, and then each page from the sidebar. [`reports/figures/m6_public_app.json`](reports/figures/m6_public_app.json) records the visit.
- **It loads the recorded snapshot.** The app opens only the file whose SHA-256 `dashboard/snapshot.json` records, and GitHub's own digest of the release asset is that SHA-256 (`dd0fa727a888…`).
- **All four pages drew**, with no error, warning or exception. The app opened on window 4 (the holdout's median-error day) at 00:00 NEM on Sat 11 Apr 2026, as designed.
- **The first page drew 5.9 s after the visit began, the snapshot's download included.** GitHub's download count of the asset rose from 6 to 7 within 420 s of the visit (GitHub shows downloads minutes late), and no other download is known in that time. Each page after it took 1.8–1.9 s.

### The API: parity, latency and contract (milestone 5)

From [`reports/m5_api.md`](reports/m5_api.md): the first verification run, against the Compose service on Linux (arm64), image `9e70b4277ce1`. P1 and P4 come from the publications.

| # | Pre-registered criterion | Result |
|---|---|---|
| P1 | Every published value equals its source | **PASS**: 63,378,240 rows read back over 8 publications, every value equal; interval hit counts equal milestone 3's in both splits |
| P2 | Every served value equals its source (seeded sample) | **PASS**: 0 mismatches over 564,480 demand values, 161,280 price values, 93,828 evolution values, 144,050 fields of actuals and 1,127 v2 events (paged, and by id) |
| P3 | Recompute and explain reproduce the stored forecast | **PASS**: 80,640 of 80,640 pairs recomputed equal; 280 of 280 issue times explained with the gate passed (80,382 leads) |
| P4 | The interval levels nest | **PASS**: 0 of 15,708,288 published interval pairs are not nested |
| P5 | p95 latency | **PASS**: 2.8–23.5 ms for the stored endpoints (limit 100 ms); 52.8 ms for recompute and 427.0 ms for explain (limit 500 ms) |
| P6 | The contract | **PASS**: the served schema equals `docs/openapi.json` (10 paths, each typed); 19 invalid inputs → 422 and 11 unpublished requests → 404, each with its message; 300 searched examples, no 500 |

**6 of 6 criteria pass on the first verification run.** Nothing was rerun.

| Endpoint (P5, client-side) | p50 (ms) | p95 (ms) | p99 (ms) | Max (ms) | p95 limit (ms) | Median response (KiB) |
|---|---:|---:|---:|---:|---:|---:|
| `/v1/forecasts/demand` | 5.5 | 8.5 | 16.6 | 37.0 | 100 | 71.1 |
| `/v1/forecasts/demand/evolution` | 15.2 | 23.5 | 29.1 | 37.9 | 100 | 14.5 |
| `/v1/forecasts/price` | 4.7 | 7.8 | 13.1 | 18.7 | 100 | 42.7 |
| `/v1/actuals` (one day) | 3.2 | 5.1 | 7.1 | 8.8 | 100 | 82.2 |
| `/v1/anomalies` (one month, limit 100) | 1.9 | 2.8 | 4.0 | 5.1 | 100 | 10.2 |
| `/v1/anomalies/{event_id}` | 1.8 | 3.0 | 4.8 | 14.5 | 100 | 10.3 |
| `/v1/forecasts/demand/recompute` | 43.0 | 52.8 | 85.3 | 140.1 | 500 | 44.0 |
| `/v1/forecasts/demand/explain` (all leads) | 265.9 | 427.0 | 537.8 | 605.9 | 500 | 1,031.5 |

- **Every sampled forecast was rebuilt exactly on another platform.**
  - The forecasts were computed on macOS. The container recomputed all 80,640 sampled pairs on Linux, and each equals the stored float32 bit for bit.
  - So the sample shows no train/serve skew. All 280 explanations also reproduced their forecasts within E1's tolerance.
- **The stored endpoints are fast; explain is not.** Every stored endpoint had a p95 of at most 23.5 ms, and recompute 52.8 ms. Explaining all 288 leads returns about 1 MB and had a p95 of 427.0 ms, close to its 500 ms limit (see *Failure cases*).
- **The served intervals are milestone 3's rearranged CQR.** Pooled over every lead, their 80% coverage was 79.3% in development and 79.6% in the holdout, against 79.4% and 79.7% for the pre-registered headline (`reports/m3_holdout.md`).
- **The API runs beside the database on a laptop.** After the run it held 794.9 MiB, and Postgres 317.3 MiB, in a Docker VM with 3.8 GiB. The image is 458 MB.

### Market anomalies (milestone 4)

From [`reports/m4_anomalies.md`](reports/m4_anomalies.md) and [`reports/m4_anomalies_v2.md`](reports/m4_anomalies_v2.md) (development: NEM days 1 May 2022 → 30 Sep 2025; from 1 Jun 2023 for D2 and D3), and [`reports/m4_holdout.md`](reports/m4_holdout.md) (holdout: 1 Oct 2025 → 30 Sep 2026, 105,120 intervals).

| # | Pre-registered criterion | v1, development (pre-registered) | v1, holdout | v2, development (post hoc) | v2, holdout (blind) |
|---|---|---|---|---|---|
| A1 | Alert budget (12 checks) | **FAIL**: 11 of 12; D6 0.259% at p ≤ 0.001 | **does not hold**: 10 of 12; D6 2.33% / 0.381% | **PASS**: 12 of 12 | **holds**: 12 of 12 |
| A2 | Every class-P AEMO event caught | **FAIL**: 6 of 7; missed 5 Aug 2024 ($17,500/MWh for 10 minutes) | none in the holdout | **PASS**: 7 of 7 | none in the holdout |
| A3 | ≥ 90% power at the largest injection (11 checks) | **FAIL**: 3 of 11 | **does not hold**: 3 of 11 | **FAIL**: 5 of 11 | **does not hold**: 5 of 11 |
| A4 | Complete evidence, no causal phrase | **PASS**: 1,102 events | **holds**: 195 events | **PASS**: 994 events | **holds**: 133 events |
| A5 | Causality tests | **PASS** | **holds** | **PASS** | **holds** |
| E1 | SHAP reproduces the stored forecasts | **PASS**: 422 demand peaks; 957,568 sampled pairs | **holds**: 182; 386,496 | **PASS**: 424; 957,568 | **holds**: 182; 386,496 |
| A6 | Holdout scored once | n/a | **PASS** | n/a | **PASS** |

On the holdout, A1, A3, A4, A5 and E1 were recomputed as written and reported as replication. A6 is the only holdout criterion. v1's development verdicts stand as published.

- **v2's alert budget holds in a year it never saw.**
  - At p ≤ 0.01, every v2 detector flagged between 0.80% and 1.27% of holdout intervals. At p ≤ 0.001, the shares ranged from 0.060% to 0.185%.
  - v1's Isolation Forest overshot by more on the holdout than in development: 0.381% at p ≤ 0.001, against the bound of 0.2%.
- **The revision improved both revised detectors on unseen data, though D4 is still short of the bar.** On the holdout:
  - D6 caught ±2,000 MW demand shapes in 100% of injections (v1's Isolation Forest: 3.3% and 1.4%);
  - D4 caught a 30-minute $15,000 price in 88.5% (v1: 22.4%) and a −$1,000 price in 68.5% (v1: 35.8%). That is still below the 90% bar.
- **What v2 can and cannot see (holdout injections):**
  - A short-term demand surprise: D2 caught ±500 MW in 99.8–100% of injections and ±250 MW in about two-thirds (65.5% and 67.3%).
  - A price oscillation: D5 caught ±$1,000 in 100%.
  - A multivariate shift: D6 caught ±1,000 MW in 90.7% and 89.9%.
  - A sustained shift in demand level: D1 caught ±2,000 MW for an hour in only 32.6–32.9%. Demand at the same half-hour varies that much from day to day (see *Failure cases*).
  - A day-ahead miss: D3 caught ±2,000 MW in 77.0–77.1%.
- **The calm holdout year had fewer events.** v2 raised 118 calibrated events (22 severe) in the holdout year, against 388 (76 severe) over the 41 development months. Price-line-only events numbered 606 in development and 15 in the holdout: prices above $300/MWh occurred in 4.23% of development intervals and 0.20% of holdout intervals.
- **Examples from the case studies:**
  - v2's top holdout event was the evening of 8 July 2026, flagged by D4, D6 and both price lines.
  - On 6 November 2025, demand fell from 4,546 to 2,788 MW within 5 minutes. D2 and D6 flagged it at their lowest possible p.

### Explanations: what the demand model leans on, and when prices are extreme (milestone 4)

From [`reports/m4_explainability.md`](reports/m4_explainability.md) (development) and [`reports/m4_explainability_holdout.md`](reports/m4_explainability_holdout.md) (holdout). Reported only; E1 is the one criterion, and it passes on every sampled pair.

| Mean \|SHAP\| of LightGBM C (MW), development → holdout | 5–30 min | 35 min–2 h | 2–6 h | 6–24 h |
|---|---:|---:|---:|---:|
| Demand at the issue time | 757 → 795 | 674 → 705 | 340 → 283 | 110 → 45 |
| Demand yesterday and last week | 5 → 5 | 75 → 126 | 345 → 447 | 525 → 595 |
| Calendar at the target | 48 → 51 | 238 → 230 | 324 → 297 | 243 → 214 |
| Weather at the target | 8 → 7 | 46 → 46 | 158 → 151 | 206 → 197 |

- **Recent demand carries the short-range forecast. Yesterday's and last week's demand carry the day-ahead one.** Weather moves the 6–24 h forecast by about 200 MW on average.
- **The rankings are stable across retrains.**
  - The median Spearman correlation between consecutive retrains' feature rankings is 0.96, 0.96, 0.78 and 0.94 by band in development, and 0.98, 0.93, 0.90 and 0.88 in the holdout.
  - It is lower where the model's target form changed between retrains: 0.66–0.82 in development.
- **High-demand targets (question 5, 6–24 h):**
  - For the top 5% of actual demand (above 6,818 MW in development, 7,106 MW in the holdout), the forecast sits 2,164 MW above the average target in development and 2,344 MW in the holdout.
  - The family that contributes most to that gap is demand yesterday and last week: +1,019 MW in development, +1,127 MW in the holdout.
  - In summer, weather is next: +743 MW in development, +901 MW in the holdout. In winter it adds only +231 and +251 MW.
  - These numbers describe the model's arithmetic, not the grid's physics.

| Share of 5-minute intervals (95% day-block interval) | Development | Holdout |
|---|---:|---:|
| Price above $300/MWh, all intervals | 4.23% (3.37–5.08) | 0.20% (0.07–0.38) |
| … in the top demand decile (above 6,321 MW) | 19.92% | 1.36% |
| … with high demand and low wind (terciles) | 16.44% | 1.07% |
| Price below $0/MWh, all intervals | 19.59% (18.48–20.73) | 25.87% (23.45–28.53) |
| … in the lowest demand decile (3,598 MW or less) | 79.78% | 86.36% |
| … with low demand and high wind (terciles) | 53.07% | 63.98% |

- **High prices were more frequent with high demand and low wind; negative prices with low demand and high wind.** That held in both periods. The bins are development's deciles and terciles.
- **The holdout was calm.** Prices above $300 were far rarer at every level of demand, and negative prices more common.
- **These are associations in the same 5 minutes, not causes.**

### Demand uncertainty: 80% prediction intervals (milestone 3)

From [`reports/m3_intervals.md`](reports/m3_intervals.md) (development, issue times 1 Aug 2023 → 30 Sep 2025) and [`reports/m3_holdout.md`](reports/m3_holdout.md) (holdout, 1 Oct 2025 → 30 Sep 2026, 5,045,760 scored pairs per method).

![80% coverage by lead time, holdout](reports/figures/m3_holdout_coverage_by_lead.png)

| # | Pre-registered criterion (CQR at 80%) | Development | Holdout |
|---|---|---|---|
| U1 | Pooled coverage in [78%, 82%] | **PASS**: 79.40% | **holds**: 79.69% (95% CI 78.17–81.08%) |
| U2 | Coverage in [75%, 85%] at every lead time from 5 min to 24 h | **PASS**: 288 of 288; 78.97% to 80.36% | **holds**: 288 of 288; 79.24% to 80.51% |
| U3 | Lower IS₈₀ than every baseline interval at every lead time from 2 h, and pooled | **PASS**: 265 of 265; pooled 1,248.1 vs 2,256.1 MW | **holds**: 265 of 265; pooled 1,365.2 vs 2,335.6 MW |
| U4 | Every interval leakage property test passes | **PASS**: 7 of 7 | **holds**: 11 of 11 (with step 5's half-hour tests) |
| U5 | The holdout is scored once, by the frozen recipe | n/a | **PASS** |

| Pooled over all lead times (development → holdout) | Coverage at 80% (%) | IS₈₀ (MW) | WIS (MW) |
|---|---:|---:|---:|
| **CQR on quantile LightGBM C** (headline) | 79.4 → 79.7 | 1,248.1 → 1,365.2 | 150.5 → 165.9 |
| Conformal around LightGBM C | 79.1 → 78.6 | 1,267.2 → 1,390.4 | 150.6 → 165.9 |
| Quantile LightGBM C, raw | 64.7 → 69.5 | 1,382.2 → 1,456.9 | 159.6 → 174.3 |
| Conformal around daily naive (best baseline interval) | 79.5 → 79.5 | 2,407.3 → 2,499.4 | 281.7 → 291.3 |

- **The intervals keep their stated level in a year they never saw.**
  - Pooled 80% coverage is 79.69% in the holdout, against 79.40% in development.
  - Every one of the 288 lead times stays between 79.24% and 80.51%.
  - The 50% and 95% intervals cover 49.1% and 94.1%.
- **They are much sharper than baseline intervals with the same coverage.** CQR's IS₈₀ is 45.4% below the best baseline interval's in the holdout (48.2% in development).
- **The conformal step is what makes them trustworthy.** Raw quantile LightGBM covers only 69.5% at 80% in the holdout (64.7% in development).
- **CQR's edge over simpler conformal intervals around the point forecast is small.**
  - Its IS₈₀ is lower by 25.1 MW in the holdout (95% CI 5.3 to 45.1 MW) and by 19.0 MW in development.
  - Over all three levels the two are indistinguishable: the WIS difference is +0.1 MW in the holdout (−1.2 to +1.4).
- **Monthly coverage swings more than pooled coverage.** It ranges from 75.0% (Jan 2026) to 84.1% (Nov 2025) in the holdout, and from 67.6% (Dec 2023) to 87.8% (Apr 2025) in development.
- **The winter under-forecast did not break them (a pre-registered check).**
  - For targets in Jun–Aug 2026, when milestone 2's point forecast was most biased, CQR covered 79.1% (95% CI 76.1–81.9%).
  - Its misses were close to balanced: 11.2% below and 9.7% above.

### Demand uncertainty against AEMO's probabilistic forecast (milestone 3)

From [`reports/m3_aemo.md`](reports/m3_aemo.md) (development part, Oct 2024 → Sep 2025) and the holdout report.
- AEMO's pre-dispatch PASA publishes demand with a 10%, 50% and 90% probability of exceedance (POE). Reading POE90–POE10 as an 80% band is this project's choice.
- Both are compared on 30-minute mean demand, with the run issued at the same moment. The comparison is a benchmark, not pass/fail.

![IS80 by lead time against AEMO, holdout](reports/figures/m3_holdout_aemo_is80_by_lead.png)

| 80% band, 30-minute demand | Development | Holdout |
|---|---:|---:|
| AEMO POE90–POE10: coverage | 70.9% | 69.2% |
| CQR: coverage | 80.2% | 79.5% |
| Mean width, AEMO vs CQR (MW) | 433.3 vs 961.0 | 431.4 vs 958.9 |
| IS₈₀, CQR − AEMO (MW; 95% interval from resampling whole days) | +395.8 (+348.8 to +444.4) | +327.1 (+270.0 to +386.8) |

- **AEMO's band is less than half as wide and misses more often than an 80% interval should.** In the holdout, actual demand fell below it on 15.1% of half-hours and above it on 15.7%.
- **Its interval score is still lower, because its centre is more accurate.** Milestone 2 found the same for point forecasts. CQR scores better only at the first 4 of 48 half-hour lead times, up to 2 h ahead, in both periods.
- **These are facts about the band as published, not a judgement of AEMO.** Pre-dispatch PASA assesses reserve adequacy. Its `DEMAND50` also sits above AEMO's own pre-dispatch demand forecast for unexplained reasons (`docs/m3_data_spike.md`). A band re-centred on pre-dispatch gives the same picture.

### Demand: the holdout year, scored once (milestone 2)

From [`reports/m2_holdout.md`](reports/m2_holdout.md): issue times 1 Oct 2025 → 30 Sep 2026, 5,045,760 scored pairs per model.

![Holdout MAE by lead time](reports/figures/m2_holdout_mae_by_lead.png)

| MAE (MW), holdout | 5 min | 1 h | 4 h | 12 h | 24 h | All lead times |
|---|---:|---:|---:|---:|---:|---:|
| **LightGBM C** (forecast temperature) | **39.1** | 125.4 | **283.4** | **338.6** | **344.7** | **312.0** |
| LightGBM A (no weather) | 39.2 | **124.2** | 297.4 | 376.1 | 392.0 | 343.8 |
| Ridge C | 57.7 | 153.9 | 320.2 | 381.2 | 382.1 | 349.5 |
| Persistence | 46.7 | 328.8 | 1,008.8 | 1,001.7 | 509.7 | 970.7 |
| Daily naive | 508.9 | 509.0 | 509.0 | 509.0 | 509.7 | 509.3 |
| *LightGBM D (actual temperature; an upper bound, not a forecast)* | *39.3* | *123.0* | *275.1* | *338.4* | *345.4* | *310.7* |

Bold marks the lowest MAE among the forecasts that could have been made at the time (D excluded).

| # | Pre-registered criterion (LightGBM C) | Development, Nov 2022 → Sep 2025 ([`m2_demand.md`](reports/m2_demand.md)) | Holdout, Oct 2025 → Sep 2026 |
|---|---|---|---|
| S1 | Beats the best baseline at every lead time from 2 h to 24 h | **PASS**: 265 of 265 lead times | **holds**: 265 of 265; closest at 24 h, 344.7 vs 509.7 MW |
| S2 | Beats the best baseline pooled over all lead times | **PASS**: 263.6 vs 463.0 MW | **holds**: 312.0 vs 493.9 MW |
| S3 | Weather adds value (C beats A) | **PASS**: 263.6 vs 327.0 MW | **holds**: 312.0 vs 343.8 MW |
| S4 | Perfect foresight is no worse (D ≤ C), and every leakage property test passes | **PASS**: 260.0 vs 263.6 MW; 6 of 6 tests | **holds**: 310.7 vs 312.0 MW; 6 of 6 tests |
| S5 | The holdout is scored once, by the frozen configuration | n/a | **PASS** |

On the holdout, S1–S4 were recomputed as written and reported as replication. S5 is the only holdout criterion.

- **The model beats every baseline at every lead time from 2 hours on, in both periods.** It does worse in the holdout than in development, and by more than the baselines do.
  - LightGBM C's pooled MAE rose from 263.6 to 312.0 MW (+18.4%).
  - The best baseline's rose from 463.0 to 493.9 MW (+6.7%), so the holdout year was harder for every forecast.
  - The extra loss is mostly a winter under-forecast (see *Failure cases*).
- **Weather helps most at long lead times and on hot days.**
  - In development, forecast temperature cuts the pooled MAE by 19.4%: from 2.0% in the first hour to 21.3% at 12–24 h. In the holdout, the 12–24 h gain is 11.1%, and in the first hour C is 1.3% worse than A.
  - On days reaching 35 °C in the holdout, C's MAE is 443.1 MW, against 1,024.2 MW for A and 1,251.4 MW for daily naive.
- **Perfect temperature adds little.** D's pooled MAE is 310.7 MW against C's 312.0 MW in the holdout (260.0 vs 263.6 MW in development). Error in the temperature forecast is not what limits the model.
- **More weather variables help (reported, not pass/fail).** C⁺ adds humidity, cloud cover, solar radiation and apparent temperature.
  - Holdout: pooled MAE 270.1 MW, against C's 312.0 MW.
  - Development, scored from February 2025: 243.7 against 276.9 MW.
- **The gain is not a publication-timing artefact.** Assuming every GFS run was published 8 h after its run time instead of 6 h moves the holdout pooled MAE from 312.0 to 314.1 MW. In development it moved by 1.3 MW, against a weather gain of 63.4 MW.
- **Very short lead times.** At 5 minutes, C beats persistence: 39.1 vs 46.7 MW in the holdout. The first development run did not (58.4 vs 46.9 MW). The disclosed second run, adopted under its pre-written rule, fixed this.

### Demand: against AEMO's own forecasts (milestone 2)

From [`reports/m2_aemo.md`](reports/m2_aemo.md) (development part, Oct 2024 → Sep 2025) and the holdout report. AEMO's forecasts are a benchmark, never a model input. The comparison is not pass/fail.

![AEMO vs LightGBM C, holdout](reports/figures/m2_holdout_aemo_mae_by_lead.png)

| Pooled MAE difference, LightGBM C − AEMO (MW; 95% interval from resampling whole days) | Development | Holdout |
|---|---:|---:|
| vs AEMO 30-minute pre-dispatch (run at our issue time), 30-minute means | +119.1 (+110.1 to +128.7) | +124.2 (+113.4 to +135.1) |
| vs AEMO 5-minute pre-dispatch, leads 5–55 minutes | −5.2 (−6.4 to −4.1) | −5.2 (−7.1 to −3.4) |

- **Beyond the first half-hour, AEMO's 30-minute pre-dispatch is clearly more accurate.**
  - Holdout pooled MAE: 185.7 vs 309.9 MW.
  - LightGBM C is lower at only 1 of 48 half-hourly lead times (30 minutes).
  - LightGBM D, with the actual temperature, does not close the gap either. AEMO's forecast uses information this model doesn't have; what exactly is not verified here.
- **Against AEMO's 5-minute pre-dispatch, LightGBM C is slightly more accurate.** It is lower at 9 of 11 lead times in the holdout (10 of 11 in development), and the interval excludes zero in both periods.

### Demand baselines (milestone 1)

From [`reports/m1_baseline.md`](reports/m1_baseline.md) (development period, Nov 2021 → Sep 2025 issue times, unless stated otherwise).

![Demand MAE by lead time](reports/figures/m1_demand_mae_by_horizon.png)

| MAE (MW) | 5 min | 1 h | 4 h | 12 h | 24 h | All lead times |
|---|---:|---:|---:|---:|---:|---:|
| Persistence | **46.3** | **308.1** | 948.7 | 922.3 | **467.8** | 902.7 |
| Daily naive | 467.3 | 467.9 | **467.9** | **467.9** | **467.8** | **467.8** |
| Weekly naive | 531.4 | 531.6 | 531.6 | 531.5 | 531.4 | 531.3 |

- **Persistence wins only at very short lead times** (5 min to 1 h 35 min), plus the last few minutes before 24 h, where it is almost the same forecast as daily naive.
  - From 1 h 40 min onwards, "same interval yesterday" is the best baseline.
  - That gives a pooled MAE of 467.8 MW, a MAPE of 10.4%.
- "Same interval last week" is **worse** than "same interval yesterday" (531.3 MW). Recent conditions matter more for demand than the weekly cycle does.
- In the holdout year, the daily-naive MAE is 509.1 MW.

These M1 numbers cover a longer period than M2's development period, which starts in November 2022. M2 also excludes pairs without archived weather. So M2 rescored the baselines on its own pairs, and M2's comparisons use those rescored values.

### Price baselines (milestone 1)

![Price MAE by lead time](reports/figures/m1_price_mae_by_horizon.png)

| MAE ($/MWh) | 5 min | 1 h | 4 h | 12 h | 24 h | All lead times |
|---|---:|---:|---:|---:|---:|---:|
| Persistence | **19.5** | **40.9** | 80.8 | 95.5 | 69.2 | 85.2 |
| Daily naive | 67.5 | 69.2 | 69.2 | 69.2 | 69.2 | 68.5 |
| Weekly naive | 83.1 | 85.0 | 85.0 | 85.0 | 85.0 | 84.2 |
| 28-day median profile | 61.7 | 62.7 | **62.9** | **63.3** | **63.9** | **62.9** |

- Persistence wins up to about 2.5 hours ahead; the two alternate between 2 h 25 min and 2 h 45 min. Beyond that, the 28-day median profile is best, with a pooled MAE of **$62.9/MWh**.
- That error is about the same size as the **median price itself ($60.61/MWh)**. Simple price forecasts carry little information beyond the next couple of hours.
- In price-spike intervals (> $300/MWh), even the best baseline's MAE is **$312.7/MWh**, versus $52.1/MWh under normal conditions.

## Failure cases

### The dashboard (milestone 6)

- **Where the weather archive has a gap, there is no explanation.**
  - Two of L's 200 moments (2023-12-30 20:03 and 2024-01-14 04:55 UTC) fall on issue times inside the configured gap in the GFS temperature archive (December 2023 to January 2024; see [`reports/m3_intervals.md`](reports/m3_intervals.md)).
  - The API serves their demand and price forecasts. It answers their explanation with 404 ("no stored forecast … to explain"), so the page shows that and offers no lead.
  - This is why L holds 198 seeded explanation leads for 200 moments. The report's "Warnings shown" section, added after the run and disclosed, says so.
- **The charts show the point forecast outside its own 50% interval.** This is CQR's doing (see the API's failure cases), and the forecast explorer carries a note saying so. On window 2's day the forecast line runs below its 50% band from late morning to mid-afternoon, as the screenshot shows.
- **The public app downloads 134.6 MB at a fresh start.** After a reboot, the first page drew in 5.9 s, the download included (see Results). That is one visit from one browser. An earlier check after a reboot took 11.2 s to the first page; GitHub had not yet counted downloads when it stopped waiting, so its record (in commit `ff6af05`) cannot show whether it downloaded. A wake from sleep was not measured: Community Cloud puts idle apps to sleep, and a visitor then wakes the app and waits for it to boot before the download begins.

### The API (milestone 5)

- **Explain has little headroom.**
  - It passed P5 at p95: 427.0 ms against 500 ms. But its p99 was 537.8 ms and its slowest request 605.9 ms, both above 500 ms (P5 judges only the p95).
  - Model requests run one at a time in a single worker, and no load test was run. Concurrent clients would queue behind each other; how long they would wait was not measured.
- **The point forecast is not always inside its own 50% interval.**
  - CQR's bounds come from separate quantile models, not from the point. The point lies outside the 50% interval in 19.2% of development pairs and 29.3% of holdout pairs.
  - It is mostly below the interval: in the holdout, 1,417,766 pairs fall below it and 59,029 above.
  - A chart that draws both will show this. It comes from the method, not from serving, and is reported only.

### Anomaly detection (milestone 4)

- **D1 cannot reliably see a large shift in demand level.**
  - A ±2,000 MW shift for an hour was caught in about a third of injections, in both periods: 33.2–33.4% in development and 32.6–32.9% in the holdout.
  - The diagnosis shows why. Its robust scale follows the real day-to-day spread of demand at each half-hour. Where that spread is tightest, D1 caught 78.4–83.6% of these injections; where it is widest, 0.8%.
  - That is a property of the data, not a coding fault, so D1 was not revised. Sudden changes against the forecast are D2's job.
- **D3 falls short of the bar:** 77.0–77.1% at ±2,000 MW in the holdout, and 79.6–80.4% in development.
- **v1's D4 and D6 failed for design reasons, and failed again on the holdout.**
  - D4 caught 22.4% of $15,000 injections and 35.8% of −$1,000 ones.
  - D6 caught 3.3% and 1.4% of ±2,000 MW injections, and alerted at p ≤ 0.001 on 0.381% of intervals.
  - v2 fixes most of this, but **v2's D4 is still below 90%**: 88.5% at $15,000 and 68.5% at −$1,000 in the holdout.
- **D4's power varied through the holdout year.** v2 caught a $15,000 price in 56% of injections starting in Oct–Dec 2025, and in 99% from January 2026.
  - That is consistent with the risk the plan named: an extreme period raises the next 26 weeks' thresholds.
  - It is not verified.
- **Operator flags are not always visible in the data.** The holdout's one flagged day (23 March 2026, a loss-factor flag with prices of $45–95/MWh) raised no calibrated alert; it is reported, not judged. In development, v1 missed the 5 August 2024 spike to $17,500/MWh (A2); v2 catches it, but v2 was designed after that miss was known.
- **The budget holds over the year, not month by month.** Monthly alert rates swing well outside A1's band in both directions; the holdout report plots them.

### Prediction intervals (milestone 3)

- **Hot days.**
  - On days forecast to reach 35 °C, CQR's 80% coverage was 73.1% in the holdout (95% CI 62.6–82.3%) and 71.5% in development.
  - Demand exceeded the upper bound on 22.1% and 23.9% of those pairs, against the 10% a calibrated interval allows.
  - The group is known when the forecast is issued, so this is an honest conditional failure.
- **Extreme outcomes.** These groups are defined by what happened, so their coverage is biased downwards by construction.
  - In the top 1% of actual demand intervals, coverage was 53.2% in the holdout (64.3% in development).
  - When the realised price exceeded $300/MWh, it was 46.2% (69.8%).
  - Almost all of these misses are above the interval.
- **Some months.** Holdout coverage fell to 77.7% in December 2025 and 75.0% in January 2026; the worst development month was December 2023, at 67.6%. Pooled calibration hides these swings.
- **The levels are not always nested.**
  - Each level is calibrated separately, so on 10.61% of holdout pairs (14.3% in development) a wider level's bound falls inside a narrower one's.
  - Sorting the bounds removes this at almost no cost: the WIS changes by −0.12 MW in the holdout. A service that publishes intervals should sort them.
- **Raw quantiles cross.** Before sorting, the quantile LightGBM bounds crossed on 29.2% of scored holdout pairs. Each quantile has its own model and settings.

### Demand models (milestone 2)

- **The models under-forecast in winter, worst in the holdout winter.**
  - **Size.** LightGBM C's pooled bias (forecast − actual) is −104.1 MW in the holdout, against −5.2 MW in development. By issue month it is worst in June 2026, at −307.3 MW, when daily naive's bias was −16.9 MW.
  - **Context.** July 2026 had the highest mean demand of any month in either period: 6,384.3 MW over its scored pairs. The highest development month was July 2025, at 5,941.9 MW.
  - **Not weather-forecast error.** D, given the actual temperature, is as biased (−314.8 MW in June 2026).
  - **Not specific to trees.** Ridge C, a linear model, is about as biased as LightGBM C over the whole holdout (−100.9 MW pooled).
  - **Less in the model without weather.** A's June 2026 bias is −77.7 MW, and in April–June 2026 A beats C (268.7 vs 284.0 MW).
  - **Visible in development, but not examined.** The same pattern is there: the worst development month was June 2024, at −172.6 MW. The development report showed only pooled bias, so it was not examined before the freeze.
  - **Disclosure.** The monthly view in the holdout report was added after the holdout was scored, and it says so.
  - **Cause.** Not established. One untested explanation is that winter demand at a given temperature has moved since the training years, which would hurt the weather models more than A.
- **Error jumps where lead bands meet.**
  - Each model is four fits, and MAE steps up at the band boundaries: by 42.7 MW between 2 h and 2 h 5 min in the holdout (24.0 MW in development).
  - Elsewhere, the median step between neighbouring lead times is 0.4 MW.
  - The later band's fit is weakest at its shortest leads.
- **The worst days are not always weather days.**
  - The worst holdout day, Sunday 9 August 2026 (12.8 °C maximum), had a C MAE of 1,039.1 MW at 2–24 h with a −904 MW bias. Every model failed on it: A scored 1,063.5 MW and daily naive 1,108.1 MW.
  - On the hottest days the weather inputs are what saves the forecast. On 27 January 2026 (40.5 °C), C's MAE was 686.2 MW against A's 1,885.5 MW.
- **Price-spike intervals are hard for demand as well.** In intervals whose realised price exceeded $300/MWh, C's holdout MAE is 676.5 MW, against 294.9 MW under normal conditions. This is an association in an ex-post segment, not a cause.
- **AEMO's pre-dispatch is better beyond the first half-hour,** as shown above. The pre-registered criteria compare the model with naive baselines, not with AEMO, and passing them does not make it the best available demand forecast.

### Baselines (milestone 1)

- **Price spikes dominate price error.**
  - Spikes are about 3.7% of scored pairs but have roughly 6× the normal-period MAE.
  - No point-forecast baseline anticipates them.
  - This is the main argument for the planned uncertainty and anomaly work, rather than chasing a lower average MAE.
- **The median profile is biased low** (bias −$8.9/MWh). A median ignores the right-skewed spikes that pull the mean up. It minimises absolute error but systematically under-forecasts average cost.
- **Demand errors are larger when prices are negative.**
  - The daily-naive MAE is 663.3 MW in negative-price intervals, versus 422.7 MW under normal conditions.
  - Negative prices cluster around high-solar middays, when `TOTALDEMAND` (which excludes rooftop PV) swings with solar output.
  - This is an association observed in the backtest, not an established cause.
- **Market intervention periods** (mostly the June 2022 suspension) are the one segment where weekly naive beats daily naive for demand. The sample is small (154k pairs, concentrated in a single episode), so this shouldn't be generalised.
- **The DST-change-day segment is confounded.** Those days are always Sundays in April or October, so their lower error does not isolate the one-hour misalignment of fixed 24-hour lags.
- **Pipeline failure cases found and fixed:**
  - the `APCFLAG` bit-field assumption (above);
  - a timestamp-resolution bug: pandas 3 stores datetimes in microseconds, and an early origin-grid calculation assumed nanoseconds. The unit tests caught it before any results were produced.

## Operational implications

- **For demand an hour or more ahead, use AEMO's pre-dispatch where it exists.**
  - It was more accurate than this model in both periods, by 119.1 MW pooled in development and 124.2 MW in the holdout.
  - This model's evidence is that it beats naive forecasts by a wide margin and that weather adds real value. It does not show that it beats the operator.
- **Under an hour ahead, the model is slightly better than AEMO's 5-minute pre-dispatch:** 5.2 MW lower MAE pooled in both periods. The gain is small but consistent.
- **Watch bias by season, not just pooled error.**
  - The holdout's main failure, a winter under-forecast, was already visible month by month in development.
  - An operational version needs a rolling bias monitor by season, and a review whenever demand moves outside the range of the training years.
- **The next demand model to test is C⁺.**
  - Cloud cover, solar radiation and humidity forecasts improved on temperature alone in both periods.
  - C⁺ was reported, not pre-registered, and trains on a shorter archive. It needs its own pre-registered evaluation before it replaces C.
- **Weather matters for day-ahead decisions, not the next hour.** Within the first hour, recent demand carries the forecast. At 12–24 h, and on hot days, the temperature forecast is where most of the gain comes from.
- **The demand intervals can be taken at their word, except on hot days.**
  - At 80% they covered 79.69% of the holdout, at every lead time and through the winter in which the point forecast was biased.
  - On days forecast to reach 35 °C they covered 73.1% (holdout) and 71.5% (development). Those days need a wider band or a flag.
- **AEMO's POE90–POE10 band is not an 80% interval.** Used as one, it would surprise its user more often than stated: in the holdout, actual demand was outside it on 15.1% + 15.7% of half-hours. It is narrower around a better centre, so a combined product (AEMO's centre with calibrated widths) is the obvious next experiment. It is not tested here.
- **CQR buys little over conformal intervals around the point forecast.** The simpler method has nearly the same weighted interval score and needs no quantile models (6.7 hours of fitting for the holdout alone).
- **Price: good forecasting is mostly a question of *when* the market is risky, not a better average.** Price intervals and spike probability (after a price model) and the milestone-4 anomaly flags are likely to be worth more to a trader or battery operator than a slightly lower MAE.
- **Anomaly alerts: plan around the stated rate, and know what each detector misses.**
  - v2 is the version to serve. Each of its detectors alerted at p ≤ 0.001 on 0.06–0.19% of holdout intervals, inside the pre-registered band. A monitor can therefore budget its alert volume in advance.
  - It reliably catches a short-term demand surprise against the forecast (D2), a large multivariate shift (D6) and a volatility burst (D5).
  - It often misses a sustained demand-level shift (D1) and a day-ahead miss (D3).
  - Any price at or above $300/MWh is flagged by the fixed lines by definition. D4 adds whether a price is unusual for its time of day.
- **Every alert comes with facts, not a story.** The evidence lists what was observed and what was known at the time. For a demand event it also shows what the model expected, and the SHAP breakdown of how it arrived there. It deliberately does not say why the market moved. That judgement stays with an analyst.
- **A consumer of the API can check what it is given.**
  - Every response names its split and run ids. `/v1/meta` serves the scored metrics and the disclosures beside the data.
  - Recompute rebuilds any served demand forecast from the stored model, so a forecast can be audited after the fact.
- **Review a past forecast as it was seen at the time.** The dashboard's replay keeps hindsight apart. A miss such as 9 Aug 2026 can be reviewed as a forecaster would have seen it: the forecast and its intervals, and the alerts that had closed by then. What happened next is a separate layer that can be switched off.
- **Budget for explain, not for the stored endpoints.** A dashboard can draw forecasts, intervals and anomalies on demand. An explanation of all 288 leads takes hundreds of milliseconds, and model requests are served one at a time, so it is better to request single leads (`lead=`) or cache the explanations. Neither was measured.
- **Holdout comparisons need context.**
  - Price errors are lower in the holdout year for every baseline: the median profile's MAE is $40.4/MWh versus $62.9/MWh in development. The market was calmer; no model improved.
  - For demand it went the other way: every baseline did worse in the holdout. Model comparisons must always be made against baselines evaluated on the same period.

## Limitations

- **Victoria only** so far; the schema and configuration already allow other NEM regions.
- **Historical archive only.**
  - MMSDM monthly files are published 2–6 weeks after month end.
  - The last holdout day came from NEMWeb's daily dispatch reports, after an exact match check. That is a first step towards live data.
  - A live system needs the NEMWeb `DispatchIS` current reports (a later milestone).
- **Demand definition:** `TOTALDEMAND` excludes rooftop PV, so it is not consumer consumption.
- **Final prices:** backtests use final archive prices, which may differ slightly from what was visible in real time.
- **Weather inputs are archived forecasts, with assumptions.**
  - Open-Meteo's archive of GFS runs is used with an assumed 6 h publication delay (8 h is tested).
  - The headline model uses temperature only, because the other forecast variables are archived only from 2024-01-19.
  - Open-Meteo's free tier is for non-commercial use.
- **One holdout year** is one draw of weather and demand conditions. The 2026 winter shows how much a single season can move the error.
- **Development numbers are slightly optimistic.** Two development runs looked at the same period, and the API serves the second. The holdout numbers are not optimistic in this way.
- **Intervals for demand only**, at fixed 50%, 80% and 95% levels. Price intervals need a price model.
- **The interval design was not blind.** Its candidate grid, including the adaptive steps, was designed after milestone 2's development and holdout point errors had been seen. Settings are re-selected from past data only, and the holdout was scored once, but the holdout is new for intervals only.
- **The anomaly detectors were not designed blind.**
  - They were designed after milestones 2 and 3, and the planning saw some holdout facts: the price calm, 8 July 2026, and the demand jumps of 6 and 10 November 2025.
  - v2 was designed after v1's development results, so its development verdicts are post hoc. The holdout is its only blind test.
- **Few real anomalies to judge against.**
  - A2 rests on 7 AEMO-flagged development events, and the holdout has no such event.
  - Detection power is measured on synthetic injections of fixed shapes, which real disturbances need not resemble.
- **SHAP describes the model, and the price tables describe co-occurrence.** Neither identifies a cause. Correlated inputs share SHAP credit, which is why the summaries use feature families.
- **The API is an archive, not a live service.** Nothing issued after the holdout year is served. Live data belongs to milestone 7.
- **The API is local and open.** It has no authentication or rate limiting, listens on 127.0.0.1 only, and was not load-tested. Only the dashboard's snapshot app is meant to be public; the API stays local.
- **The public dashboard is a recording.** It holds 8 two-day windows, with no recompute, and only those moments can be replayed. Its windows include failures by rule, but 8 days are not a representative sample of the archive.
- **The dashboard's checks judge what Streamlit sends, not what the browser draws.** A rendering bug in Plotly's front end would not be caught. The screenshots are checked by eye. Load, concurrency and accessibility beyond a colour-blind-safe palette and text labels were not tested.
- **Community Cloud sets some options itself,** among them usage statistics (on), whatever `.streamlit/config.toml` says. The local container sends none.
- **The served intervals are not milestone 3's headline.** They are its reported-only *CQR, rearranged* row. Sorting the bounds was added after milestone 3's step-3 results were seen.
- **Recompute and explain need the model files** on the data root. Without them, only the stored endpoints work.
- **Market cap values** for some financial years come from secondary sources. They are used only as data-quality bounds.

## Reproduction

Requirements: Docker, [uv](https://docs.astral.sh/uv/), make. On macOS, LightGBM also needs the OpenMP runtime (`brew install libomp`).

**Where data goes.**
- Downloads, interim files, models and backtest predictions go under `data/` (gitignored).
- To keep them elsewhere, such as an external drive, set `GRIDCAST_DATA_ROOT` in `.env`. The directory must exist, and the pipeline refuses to run if the drive isn't mounted.
- PostgreSQL itself stays in a Docker volume, because Postgres needs a filesystem with Unix permissions (exFAT drives don't qualify).

```bash
make setup          # uv sync; creates .env from .env.example (set a password)
make db-up          # PostgreSQL 17 via Docker Compose
make migrate        # Alembic → sql/schema/*.sql
make ingest         # Oct 2021 → Sep 2026 for VIC1 (START/END/REGIONS overridable)
make calendar       # holidays + DST days → calendar_days
make dq             # data-quality checks → dq_results
make backtest       # demand + price walk-forward backtests (baselines)
make report         # regenerates reports/m1_baseline.md and figures
make weather        # M2: Open-Meteo GFS forecasts + ERA5 for the weather sites
make backtest-ml    # M2: LightGBM + ridge walk-forward (several hours on a laptop)
make weather-ablation  # M2: weather-feature drop/add test on the stored run (~30-40 min)
make report-m2      # M2: regenerates reports/m2_demand.md (S1–S4) and figures
make ingest-aemo    # M2: AEMO 30-min and 5-min pre-dispatch archives (benchmark only)
make report-aemo    # M2: regenerates reports/m2_aemo.md (development part)
make ingest-daily   # M2: 1 Oct 2026 from NEMWeb's daily reports, after a match check on Sep 2026
make evaluate-holdout  # M2: the single holdout run (took 10 h); refuses to run twice
make report-holdout # M2: regenerates reports/m2_holdout.md and figures
make intervals-conformal   # M3: conformal intervals around the stored development forecasts (minutes)
make backtest-qr           # M3: quantile LightGBM C walk-forward, development (took 7.8 h)
make intervals-cqr         # M3: CQR on the stored quantiles (minutes)
make report-m3             # M3: regenerates reports/m3_intervals.md (U1–U4; runs the leakage tests)
make intervals-halfhour    # M3: the same recipe on 30-minute means, for the AEMO comparison
make intervals-freeze-check  # M3: checks the frozen recipe recomputes the stored development intervals (~8 min)
make ingest-aemo-poe       # M3: AEMO pre-dispatch PASA POE bands (benchmark only)
make report-m3-aemo        # M3: regenerates reports/m3_aemo.md (development part)
make backtest-qr-holdout   # M3: quantile LightGBM C over the holdout, stored unscored (took 6.7 h)
make evaluate-holdout-intervals  # M3: the single holdout interval run (15 min); refuses to run twice
make report-m3-holdout     # M3: regenerates reports/m3_holdout.md and figures
make ingest-generation     # M4: wind, solar, dispatchable and battery output from the cached DISPATCHREGIONSUM files
make anomaly-reference-events  # M4: docs/m4_reference_events.md from AEMO's price flags
make anomalies-freeze-check VERSION=2  # M4: a recipe version against its freeze record
make anomalies-dev VERSION=2           # M4: the development run (~3 min); refuses a second run
make report-m4 VERSION=2               # M4: reports/m4_anomalies(_v2).md (runs the causality tests)
make explain-dev           # M4: global SHAP sample of the development models, E1 on every pair (~11 min)
make report-m4-explain     # M4: reports/m4_explainability.md
make explain-holdout       # M4: the same for the holdout models (~5 min)
make evaluate-holdout-anomalies VERSION=2  # M4: the holdout run of one version (~7 min); refuses to run twice
make report-m4-holdout     # M4: reports/m4_holdout.md (both versions)
make report-m4-explain-holdout  # M4: reports/m4_explainability_holdout.md
make publish               # M5: forecasts, rearranged intervals and price baselines into Postgres; every row read back (P1, P4; minutes)
make publish-check         # M5: every published row checked against its parquet source again (no writes)
make api                   # M5: the API on the host, with uvicorn (development; docs at /docs)
make api-up                # M5: build and start the API container (records its commit; model files mounted read-only)
make api-smoke             # M5: /health, then recompute and explain at one issue time per split (informal)
make api-verify            # M5: P2, P3, P5 and P6 against the container (minutes); refuses unless the image is HEAD and clean
make report-m5             # M5: reports/m5_api.md from every stored verification run and the publications
make api-down              # M5: stop the API container (PostgreSQL keeps running)
make dashboard-up          # M6: start the API (make api-up), then the dashboard container on 127.0.0.1, port GRIDCAST_DASHBOARD_PORT (default 8501)
make dashboard-smoke       # M6: every page drawn inside the container against the API (informal)
make dashboard-windows     # M6: the snapshot's window rule → docs/m6_snapshot_windows.md (committed before any export)
make dashboard-snapshot    # M6: record the public snapshot from the API container into <data root>/dashboard/ (minutes)
make dashboard-verify      # M6: V1–V5 against both containers and the snapshot (~40 min); restarts the API without its model files, then restores it
make report-m6             # M6: reports/m6_dashboard.md from every stored verification run
make dashboard-screenshots # M6: the README's screenshots from the snapshot file (Playwright and Google Chrome)
make dashboard-check-public # M6: visit the deployed public app once (reported only) → reports/figures/m6_public_app.json; after a "Reboot app", it times a fresh start
make dashboard-down        # M6: stop the dashboard container
```

`make evaluate-holdout` checks before it starts, and refuses to run unless all of these hold:
- the configuration matches the frozen hash;
- the working tree is clean;
- the model and feature code is unchanged since the frozen commit;
- no holdout result exists yet for that configuration.

On a fresh database it would score the holdout once; on this one it refuses, because the holdout has been scored.

`make evaluate-holdout-intervals` refuses on the same terms, for the frozen interval recipe:
- the recipe hashes must match the freeze;
- the working tree must be clean;
- the code must be unchanged since the frozen commit;
- step 6a's unscored QR batch must exist;
- no holdout interval result may exist yet.

`make evaluate-holdout-anomalies` refuses unless the version's recipe matches its freeze, the working tree is clean, the version's development run is stored, and no holdout run exists for its hash. Before scoring, it recomputes the stored development run and requires every value to match exactly.

`make publish` refuses to write unless the working tree is clean and every source run succeeded, with the batch and model that the configuration names. It is idempotent: a second run inserts nothing and checks every row again. `make api-verify` refuses, and stores nothing, unless the running image is the checkout's commit, built from clean files, and the checkout's tracked files are clean too. Every verification run is kept under `<data root>/serving/`, and `make report-m5` shows each one.

`make dashboard-snapshot` refuses unless the API is the clean image of HEAD and the windows doc is committed and equal to the rule's output. `make dashboard-verify` refuses, and stores nothing, unless:
- the API and dashboard images are the checkout's clean commit;
- the snapshot file has the recorded SHA-256;
- no input of the API image has changed since the snapshot's export, apart from the dashboard's own code, the CLI and the config's `dashboard` section.

The README is itself an input of the API image, so since this README was written, the gate refuses a rerun against the current snapshot. A rerun would come after a fresh export, with a new file and SHA-256. Every run is kept under `<data root>/dashboard/`, and `make report-m6` shows each one.

Quality gates:

```bash
make lint typecheck test   # ruff, mypy, unit tests (incl. leakage property tests)
make test-integration      # against a dedicated *_test database
make test-host             # read-only checks on the main database and the stored models (needs the data root)
```

The backtests are deterministic: re-running them reproduces every metric exactly. Both holdout runs checked this. Before scoring anything:
- milestone 2's run reproduced the development run's stored forecasts and model fits for Aug–Sep 2025 exactly;
- milestone 3's run reproduced every stored development interval exactly;
- milestone 4's runs reproduced their development anomaly runs exactly: every per-interval value, injection, event, evidence field and summary.

Milestone 5's API, in its Linux container, recomputed every sampled forecast exactly.

Each run records its git commit, configuration and batch id in `model_runs`.

### Repository layout

```
configs/            base.yaml (regions, windows, forecast and ML setup, frozen config hash), market_limits.yaml
sql/schema/         migration bodies (plain SQL)     sql/migrations/  Alembic env + revisions
sql/checks/         data-quality queries
src/gridcast/       ingestion/ validation/ database/ features/ weather/ forecasting/ models/ evaluation/ intervals/ anomalies/ explainability/ serving/ api/ dashboard/ showcase/
tests/              unit/ (no DB), integration/ (PostgreSQL) and host/ (main database and stored models, opt-in)
docs/               data_sources.md, feature_catalogue.md, openapi.json (the API contract), m2_data_spike.md, m3_data_spike.md, m3_prescoring_spike.md, m4_reference_events.md, m4_v1_diagnosis.md, m6_snapshot_windows.md, plans/ (milestone plans)
reports/            generated milestone reports + figures
Dockerfile          the API image      docker-compose.yml, docker-compose.models.yml   PostgreSQL, the API, the dashboard, the read-only model mount
dashboard/          the dashboard's entry point (streamlit_app.py), requirements.txt (the public app's), snapshot.json (the snapshot's URL and SHA-256), its Dockerfile
.streamlit/         config.toml, the public app's Streamlit settings
```
