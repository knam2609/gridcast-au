"""Typed response models of every endpoint (m5_plan.md §2.4; P6: every endpoint has one).

Times are UTC. Float values are the stored ones: points as the float64 of their float32,
bounds as float32 read back as float64, so a client casting a value to float32 recovers the
stored bits. ``None`` (JSON ``null``) marks a pair without a stored value.
"""

from __future__ import annotations

import datetime as dt
from typing import Any, Literal

from pydantic import BaseModel, Field

Split = Literal["dev", "holdout", "post"]


class ErrorBody(BaseModel):
    """Every error response: 404 (nothing published), 422 (invalid input), 503 (unavailable)."""

    detail: str


# --------------------------------------------------------------------------- forecasts


class DemandLead(BaseModel):
    lead: int = Field(description="Lead in 5-minute steps, 1…288")
    lead_minutes: int
    target_end: dt.datetime = Field(description="End of the 5-minute target interval (UTC)")
    point_mw: float | None = Field(description="LightGBM C point forecast")
    lo95_mw: float | None
    lo80_mw: float | None
    lo50_mw: float | None
    hi50_mw: float | None
    hi80_mw: float | None
    hi95_mw: float | None


class DemandForecast(BaseModel):
    region: str
    issue_time: dt.datetime
    split: Split
    unit: Literal["MW"] = "MW"
    point_run_id: int
    interval_run_id: int
    interval_method: str
    leads: list[DemandLead]


class EvolutionItem(BaseModel):
    issue_time: dt.datetime
    split: Split
    point_run_id: int
    interval_run_id: int
    lead: int
    lead_minutes: int
    point_mw: float | None
    lo95_mw: float | None
    lo80_mw: float | None
    lo50_mw: float | None
    hi50_mw: float | None
    hi80_mw: float | None
    hi95_mw: float | None


class DemandEvolution(BaseModel):
    region: str
    target_end: dt.datetime
    unit: Literal["MW"] = "MW"
    items: list[EvolutionItem] = Field(description="Every published issue time in [T − 24 h, T)")


class FitUsed(BaseModel):
    """One stored LightGBM C fit (M2's retrain record) that forecast this issue time."""

    index: int = Field(description="Position in `fits`; leads refer to it")
    batch_id: str
    retrain: str = Field(description="NEM date of the retrain")
    first_lead: int
    last_lead: int
    target_form: str = Field(description="direct, latest, residual or anchored (M2)")
    objective: str
    num_leaves: int
    n_trees: int
    model_file: str = Field(description="Relative to the data root")
    leads_recomputed: int = Field(description="Leads of this issue time it forecast")


class RecomputeLead(BaseModel):
    lead: int
    lead_minutes: int
    target_end: dt.datetime
    recomputed_mw: float | None = Field(
        description="M2's code path on the rebuilt feature row, cast to float32 as M2 stored "
        "it; null where the row is incomplete (M2 forecast only complete rows)"
    )
    stored_mw: float | None
    matches: bool = Field(description="Both null, or equal float32 values")
    fit: int | None = Field(description="Index into `fits`; null where nothing was recomputed")


class Recompute(BaseModel):
    region: str
    issue_time: dt.datetime
    split: Split
    unit: Literal["MW"] = "MW"
    point_run_id: int
    matches_stored: bool = Field(
        description="Every lead matches: the same leads are null, the others are equal float32"
    )
    leads_stored: int
    leads_recomputed: int
    leads_differing: int
    max_abs_diff_mw: float = Field(description="Largest |recomputed − stored| (float32 values)")
    max_float64_diff_mw: float = Field(
        description="Largest |M2's float64 forecast − stored float32|, for information"
    )
    fits: list[FitUsed]
    leads: list[RecomputeLead]


class Gate(BaseModel):
    """Criterion E1's gate over the explained leads (m4_plan.md §3)."""

    n: int
    forecast_mismatches: int = Field(description="float32(recomputed) ≠ stored")
    max_forecast_diff_mw: float
    sum_failures: int = Field(description="|base value + Σ contributions − raw| > tolerance")
    max_sum_error: float
    tolerance: float
    passed: bool


class FeatureContribution(BaseModel):
    name: str
    family: str
    value: float = Field(description="The float32 feature value the model saw")
    contribution_mw: float


class FamilyContribution(BaseModel):
    family: str
    title: str
    contribution_mw: float


class Anchor(BaseModel):
    mw: float = Field(description="The target form's fixed term (0 for direct)")
    terms: list[str] = Field(description="The features it adds up, each with weight 1")


class ExplainedLead(BaseModel):
    lead: int
    lead_minutes: int
    target_end: dt.datetime
    fit: int = Field(description="Index into `fits`")
    target_form: str
    forecast_mw: float = Field(description="The stored forecast (float32)")
    forecast_float64_mw: float = Field(
        description="M2's forecast before the float32 cast: anchor + base value + Σ "
        "contributions (within the gate's tolerance)"
    )
    anchor: Anchor
    base_value_mw: float = Field(description="The booster's expected raw prediction")
    families: list[FamilyContribution]
    features: list[FeatureContribution]


class Explanation(BaseModel):
    region: str
    issue_time: dt.datetime
    split: Split
    unit: Literal["MW"] = "MW"
    point_run_id: int
    method: str
    gate: Gate
    leads_without_forecast: list[int] = Field(
        description="Requested leads with no stored forecast (not explained)"
    )
    fits: list[FitUsed]
    leads: list[ExplainedLead]


class GateFailure(BaseModel):
    """HTTP 500: E1's gate failed, so the explanations are withheld."""

    detail: str
    gate: Gate


class PriceLead(BaseModel):
    lead: int
    lead_minutes: int
    target_end: dt.datetime
    persistence_aud_mwh: float | None
    median_profile_aud_mwh: float | None


class PriceForecast(BaseModel):
    region: str
    issue_time: dt.datetime
    split: Split
    unit: Literal["AUD/MWh"] = "AUD/MWh"
    baselines: Literal[True] = True
    label: str
    persistence_run_id: int
    median_profile_run_id: int
    leads: list[PriceLead]


# --------------------------------------------------------------------------- actuals


class ActualInterval(BaseModel):
    interval_start: dt.datetime
    interval_end: dt.datetime
    demand_mw: float | None
    price_aud_mwh: float | None
    price_status: str | None
    apc_flag_bits: int = Field(description="DISPATCHPRICE.APCFLAG, a 5-bit field")
    administered_price_binding: bool
    market_cap_floor_binding: bool
    price_manually_overwritten: bool
    market_suspended: bool


class Actuals(BaseModel):
    region: str
    start: dt.datetime
    end: dt.datetime
    intervals: list[ActualInterval] = Field(
        description="5-minute intervals lying inside [start, end]: start ≤ interval start and "
        "interval end ≤ end"
    )


# --------------------------------------------------------------------------- anomalies


class AnomalySummary(BaseModel):
    event_id: int
    run_id: int
    split: Split
    first_interval_end: dt.datetime
    last_interval_end: dt.datetime
    peak_interval_end: dt.datetime
    tier: Literal["notable", "severe"]
    detectors: list[str]
    categories: list[str]
    min_p: float | None
    lines_only: bool
    summary: str


class AnomalyEvent(AnomalySummary):
    evidence: dict[str, Any] = Field(
        description="M4's evidence (dev, holdout); empty for post (live) events, whose "
        "evidence is computed once at the judgment"
    )


class AnomalyPage(BaseModel):
    region: str
    start: dt.datetime
    end: dt.datetime
    limit: int
    events: list[AnomalySummary] = Field(
        description="Events whose first interval end lies in [start, end), ordered by first "
        "interval end then event id"
    )
    next: str | None = Field(description="Pass as `after` for the next page; null at the end")


# --------------------------------------------------------------------------- health and meta


class HealthCheck(BaseModel):
    ok: bool
    detail: str


class Build(BaseModel):
    """The code this API runs."""

    git_sha: str | None = Field(description="The commit it was built from (null if unknown)")
    dirty: bool | None = Field(
        description="Its files differed from that commit (image: any change to the files it "
        "copies, untracked included; checkout: tracked files)"
    )
    source: Literal["image", "checkout", "unknown"] = Field(
        description="image: build arguments recorded by `make api-up`; checkout: git"
    )


class Health(BaseModel):
    status: Literal["ok", "degraded", "unavailable"]
    build: Build
    checks: dict[str, HealthCheck]
    demand_issue_times: tuple[dt.datetime, dt.datetime] | None
    price_issue_times: tuple[dt.datetime, dt.datetime] | None
    actuals: tuple[dt.datetime, dt.datetime] | None = Field(
        description="First and last stored interval end"
    )


class RunRef(BaseModel):
    run_id: int
    batch_id: str
    model_name: str
    git_sha: str | None
    config_hash: str | None


class MetricSet(BaseModel):
    source: str = Field(description="Where the values are stored (forecast_metrics row set)")
    n: int | None = Field(description="Scored pairs")
    values: dict[str, float | None]


class PublishedSplit(BaseModel):
    split: Split
    run: RunRef
    source_run: RunRef
    first_issue: dt.datetime
    last_issue: dt.datetime
    issue_times: int
    rows: int
    missing_pairs: int
    publication_id: int | None = Field(
        description="The publications row (dev, holdout); None for post, published by cycles"
    )
    published_at: dt.datetime | None
    metrics: MetricSet | None


class Product(BaseModel):
    product: str
    label: str
    unit: str
    kind: Literal["point", "interval"]
    baseline: bool
    endpoint: str
    splits: list[PublishedSplit]


class AnomalyRun(BaseModel):
    split: Split
    run: RunRef
    recipe_version: int
    events: int
    first_event: dt.datetime | None
    last_event: dt.datetime | None


class Disclosure(BaseModel):
    key: str
    text: str
    sources: list[str]


class Licence(BaseModel):
    data: str
    licence: str
    attribution: str


class Splits(BaseModel):
    dev: tuple[dt.datetime, dt.datetime] = Field(description="Issue times [first, holdout start)")
    holdout: tuple[dt.datetime, dt.datetime] = Field(description="Issue times [start, end)")
    post: tuple[dt.datetime, dt.datetime] | None = Field(
        default=None,
        description="Issue times [live start, last published + 30 min), growing as the live "
        "cycles publish; None before the first",
    )


class Meta(BaseModel):
    api_version: str
    region: str
    leads: int
    lead_minutes: int
    issue_every_minutes: int
    interval_levels: list[int]
    splits: Splits
    products: list[Product]
    anomalies: list[AnomalyRun]
    disclosures: list[Disclosure]
    licences: list[Licence]


# --------------------------------------------------------------------------- monitoring (M7)


class TickStep(BaseModel):
    name: str
    ok: bool
    seconds: float
    error: str | None = Field(description="The exception, when the step failed")
    detail: dict[str, Any] = Field(description="What the step did (rows stored, runs read, …)")


class Tick(BaseModel):
    tick_id: int
    mode: Literal["feeds", "full"]
    git_sha: str | None
    started_at: dt.datetime
    seconds: float
    ok: bool = Field(description="Every step succeeded")
    steps: list[TickStep]


class StepStatus(BaseModel):
    name: str
    last_at: dt.datetime = Field(description="Start of the latest tick that ran the step")
    last_ok: bool
    last_error: str | None
    last_ok_at: dt.datetime | None = Field(
        description="Start of the latest tick in which it succeeded (within 7 days)"
    )
    runs_24h: int
    failures_24h: int


class WorkerStatus(BaseModel):
    last_tick: Tick | None
    ticks_24h: int
    failed_ticks_24h: int
    steps: list[StepStatus] = Field(description="Every step run within 7 days, by name")


class FeedStatus(BaseModel):
    market_last: dt.datetime | None = Field(description="Newest dispatch interval end stored")
    generation_last: dt.datetime | None = Field(description="Newest generation interval end")
    official_last: dt.datetime | None = Field(
        description="Newest interval end of the official (next-day public) market layer"
    )
    gfs_last_run: dt.datetime | None = Field(description="Newest GFS run initialisation stored")
    gfs_available_at: dt.datetime | None = Field(description="When that run became usable")
    era5_last: dt.datetime | None = Field(
        description="Newest ERA5 hour stored at every weather site (the least of the sites')"
    )


class CycleStatus(BaseModel):
    published: int
    backfill: int
    live: int
    first_issue: dt.datetime | None
    last_issue: dt.datetime | None
    last_finished_at: dt.datetime | None
    next_issue: dt.datetime = Field(description="The next issue time to publish")
    events: int = Field(description="Post anomaly events published (closed)")
    open_events: int | None = Field(
        description="Events still open at the end of the v2 run that published the newest "
        "cycle (published once they close)"
    )
    open_events_at: dt.datetime | None = Field(description="The end of that v2 run")


class RetrainModel(BaseModel):
    model_name: str
    run_id: int
    status: str


class Retrain(BaseModel):
    label: str = Field(description="The retrain's NEM date")
    models: list[RetrainModel]


class RetrainStatus(BaseModel):
    stored: list[Retrain] = Field(description="The live retrains stored, oldest first")
    serving: str | None = Field(description="The newest retrain with both models successful")
    next_scheduled: str = Field(description="The next scheduled retrain after now")
    due: str | None = Field(description="A scheduled retrain whose date has come, not stored")


class Alarm(BaseModel):
    alarm_id: int
    kind: str
    subject: str = Field(description="The detector, input or disk it is about; '' if only one")
    title: str = Field(description="What the kind means")
    opened_at: dt.datetime
    closed_at: dt.datetime | None = Field(description="Null while it is open")
    detail: dict[str, Any] = Field(description="What the check found when it opened")
    closing: dict[str, Any] | None = Field(description="What it found when it closed")
    notify: bool = Field(description="Sent as a macOS notification (drift is only shown)")
    notified_open_at: dt.datetime | None
    notified_closed_at: dt.datetime | None


class MonitorStatus(BaseModel):
    region: str
    now: dt.datetime
    live_start: dt.datetime
    worker: WorkerStatus
    feeds: FeedStatus
    cycles: CycleStatus
    retrains: RetrainStatus
    open_alarms: list[Alarm] = Field(description="The alarms open now, oldest first")


class CycleRecord(BaseModel):
    issue_time: dt.datetime
    kind: Literal["backfill", "live"]
    retrain: str = Field(description="The live retrain that served it")
    market_last: dt.datetime = Field(description="The newest stored interval the cycle read")
    started_at: dt.datetime
    finished_at: dt.datetime
    seconds: float
    demand_rows: int = Field(description="LightGBM C rows published (≤ 288)")
    state_saved: bool
    v2_intervals: int
    v2_events: int
    git_sha: str


class Cycles(BaseModel):
    region: str
    start: dt.datetime
    end: dt.datetime
    cycles: list[CycleRecord] = Field(description="Issue times in [start, end), oldest first")


class Ticks(BaseModel):
    start: dt.datetime
    end: dt.datetime
    ticks: list[Tick] = Field(description="Ticks started in [start, end), oldest first")


class Alarms(BaseModel):
    region: str
    start: dt.datetime
    end: dt.datetime
    alarms: list[Alarm] = Field(
        description="The alarms open at some time in [start, end), oldest first"
    )


class MetricDay(BaseModel):
    day: dt.date = Field(description="The window's last NEM day")
    day_start: dt.datetime = Field(description="That day's NEM midnight")
    metric: Literal["accuracy", "coverage", "alert_rate", "drift"]
    subject: str = Field(description="The detector or input; '' for accuracy and coverage")
    value: float = Field(
        description="accuracy: 7-day pooled MAE of C (MW); coverage: 7-day coverage of the 80% "
        "interval; alert_rate: 28-day share of p ≤ 0.01; drift: PSI of 28 days against the "
        "training window's same season"
    )
    n: int | None = Field(description="Pairs or scored intervals pooled")
    lower_limit: float | None
    upper_limit: float
    breached: bool
    computed_at: dt.datetime


class MetricDays(BaseModel):
    region: str
    start: dt.datetime
    end: dt.datetime
    days: list[MetricDay] = Field(
        description="NEM days that start in [start, end), by day, metric and subject"
    )
