"""Configuration: typed YAML config + environment-variable settings.

Non-secret, versioned settings live in ``configs/*.yaml``. Connection strings and other
environment-specific values come from environment variables (or a local ``.env``).
"""

from __future__ import annotations

import datetime as dt
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_NEM = dt.timezone(dt.timedelta(hours=10))  # AEMO time (gridcast.timeutils.NEM_TZ)


class Settings(BaseSettings):
    """Environment-driven settings (prefix ``GRIDCAST_``)."""

    model_config = SettingsConfigDict(
        env_prefix="GRIDCAST_", env_file=PROJECT_ROOT / ".env", extra="ignore"
    )

    database_url: str = Field(
        default="postgresql+psycopg://gridcast:gridcast@localhost:5433/gridcast",
        description="SQLAlchemy URL of the application database.",
    )
    test_database_url: str | None = None
    config: Path = Path("configs/base.yaml")
    data_root: Path | None = Field(
        default=None,
        description="Overrides paths.data_root, e.g. a directory on an external drive.",
    )
    log_level: str = "INFO"
    log_format: Literal["console", "json"] = "console"
    # The commit the API image was built from, and whether the files it copied differed from
    # it (`make api-up` passes both as build arguments; m5_plan.md §4, step 4). Unset outside
    # the image, where /health asks git instead.
    build_git_sha: str | None = Field(default=None, pattern=r"^[0-9a-f]{40}$")
    build_dirty: bool | None = None

    @field_validator("build_git_sha", "build_dirty", mode="before")
    @classmethod
    def _empty_is_unset(cls, v: object) -> object:
        return None if v == "" else v


class PathsConfig(BaseModel):
    data_root: Path = Path("data")  # raw/interim/backtest dirs are relative to this
    raw_dir: Path
    interim_dir: Path
    backtest_dir: Path
    reports_dir: Path  # relative to the project root (reports are versioned)


class NemConfig(BaseModel):
    market_utc_offset_hours: int = 10
    dispatch_interval_minutes: int = 5
    market_limits_file: Path

    @property
    def interval(self) -> dt.timedelta:
        return dt.timedelta(minutes=self.dispatch_interval_minutes)


class RegionConfig(BaseModel):
    name: str
    state: str
    local_tz: str
    holiday_subdiv: str
    demand_plausible_mw: tuple[float, float]


class MmsdmSourceConfig(BaseModel):
    base_url: str
    user_agent: str
    request_delay_seconds: float = 1.0
    timeout_seconds: float = 180.0
    max_retries: int = 4
    tables: list[str]
    stale_after_days: int = 75


class DailyReportsConfig(BaseModel):
    """NEMWeb's daily archive of the five-minute dispatch reports (M2 step 6).

    Used only for days the monthly MMSDM archive does not have yet, after an exact match
    check against MMSDM on days present in both; requests reuse the ``mmsdm`` settings.
    """

    listing_url: str


class SourcesConfig(BaseModel):
    mmsdm: MmsdmSourceConfig
    nemweb_daily: DailyReportsConfig | None = None


class IngestionConfig(BaseModel):
    start_month: str
    end_month: str


class ForecastConfig(BaseModel):
    issue_every_minutes: int = 30
    horizon_steps: int = 288
    availability_latency_steps: int = 0


class BacktestConfig(BaseModel):
    eval_start: dt.date
    holdout_start: dt.date
    # First NEM-time day after the holdout's issue times (exclusive); the M2 holdout run
    # (`gridcast evaluate-holdout`) scores every issue time in [holdout_start, holdout_end).
    holdout_end: dt.date | None = None
    reference_model: dict[str, str]
    # M2 holdout freeze (docs/plans/m2_plan.md, step 6): the ML config hash and the commit
    # whose model and feature code produced it. A unit test fails if the config drifts.
    frozen_ml_config_hash: str | None = None
    frozen_ml_commit: str | None = None


class BaselinesConfig(BaseModel):
    median_profile_lookback_days: int = 28


class FeaturesConfig(BaseModel):
    """M2 feature builder (src/gridcast/features/, docs/feature_catalogue.md)."""

    degree_base_c: float = 18.0  # base of the cooling / heating degree features
    # Site whose temperature is also a feature on its own (besides the weighted mean).
    single_site: str = "melbourne"
    # Longer GFS publication delay for the robustness check (headline: the configured delay).
    delay_sensitivity_hours: float = 8.0


class LightGBMConfig(BaseModel):
    """Fixed LightGBM settings; the tuned ones come from ``ml.tuned_file``."""

    learning_rate: float = 0.05
    min_data_in_leaf: int = 200
    feature_fraction: float = 0.9
    max_rounds: int = 5000
    early_stopping_rounds: int = 100
    num_threads: int = 0  # 0 = OpenMP default


class RidgeConfig(BaseModel):
    max_rows: int = 500_000  # seeded subsample of the training rows
    spline_knots: int = 6


TargetForm = Literal["residual", "direct", "anchored", "latest"]


class GridConfig(BaseModel):
    """Settings searched at every retrain on its early-stopping slice (m2_plan.md §2.4)."""

    target_forms: list[TargetForm]
    lightgbm_objective: list[Literal["l2", "l1"]]
    lightgbm_num_leaves: list[int]
    ridge_alpha: list[float]


class MlConfig(BaseModel):
    """Walk-forward ML evaluation (M2). Dates are NEM-time days."""

    first_issue: dt.date  # first ML issue time: every model has >= 12 months of training data
    # First C⁺/D⁺ issue time: the first quarterly retrain with >= 12 months of the GFS
    # multi-variable archive (which starts 2024-01-19).
    plus_first_issue: dt.date
    plus_train_start: dt.date  # first C⁺/D⁺ training issue day (the archive start)
    retrain_every_months: int = 3
    early_stopping_weeks: int = 8
    sample_every_steps: int = 3  # training targets every N steps, staggered across issue times
    lead_bands: list[tuple[int, int]] = [(1, 288)]  # one fit per band (inclusive horizon steps)
    seed: int = 2609
    lightgbm: LightGBMConfig = LightGBMConfig()
    ridge: RidgeConfig = RidgeConfig()
    grid: GridConfig
    model_dir: Path = Path("models")  # under the data root

    @model_validator(mode="after")
    def _ordered(self) -> MlConfig:
        if not self.plus_train_start < self.plus_first_issue:
            raise ValueError("ml.plus_train_start must precede ml.plus_first_issue")
        if self.retrain_every_months < 1 or self.sample_every_steps < 1:
            raise ValueError("retrain_every_months and sample_every_steps must be positive")
        return self


class KnownEvent(BaseModel):
    """A local day worth showing in the failure cases whatever its rank."""

    day: dt.date
    label: str


class AemoBenchmarkConfig(BaseModel):
    """AEMO's own demand forecasts, a benchmark only (never a model input); m2_plan.md §2.6."""

    ingest_start_month: str  # YYYY-MM, archive months downloaded and loaded
    ingest_end_month: str
    first_issue: dt.date  # first NEM-time issue day compared; development ends at holdout_start
    # Data-quality bounds on publication time (LASTCHANGED) relative to the nominal run time.
    predispatch_published_within_minutes: float = 15.0  # after the run time
    p5min_published_within_minutes: float = 10.0  # before the run time


class EvaluationConfig(BaseModel):
    horizons_reported: list[int]
    peak_hours_local: tuple[int, int]
    price_spike_threshold: float
    # Weather segments (M2), from ERA5 population-weighted values on the local day.
    hot_day_max_temp_c: float = 35.0
    cloudy_day_mean_cloud_pct: float = 80.0
    daytime_hours_local: tuple[int, int] = (9, 17)
    # M2 step 4 (m2_plan.md §2.5): weather-feature drop/add test at these retrains, on
    # their early-stopping slices, flagging any feature that improves MAE by more than
    # ``ablation_flag_share`` on its own.
    weather_ablation_retrains: list[dt.date] = Field(default_factory=list)
    ablation_flag_share: float = Field(0.15, gt=0, lt=1)
    # Failure cases: the worst local days at leads 2-24 h, plus known events.
    failure_days: int = Field(10, gt=0)
    known_events: list[KnownEvent] = Field(default_factory=list)


class IntervalGridConfig(BaseModel):
    """Conformal candidate streams (m3_plan.md §2.2): the product of these, in this order."""

    window_weeks: list[int]
    groupings: list[Literal["lead", "lead_tod"]]
    aci_gammas: list[float]  # 0 = ACI off


class IntervalsConfig(BaseModel):
    """Milestone 3: prediction intervals for demand (docs/plans/m3_plan.md).

    Not part of the frozen M2 hash (``backtest.frozen_ml_config_hash``).
    """

    # First scored issue day (a quarterly retrain of ml.first_issue's schedule). Development
    # runs to backtest.holdout_start; issue times before first_issue are pre-scoring data.
    first_issue: dt.date
    levels: list[int]  # central levels, percent
    headline_level: int
    # Stored development point forecasts (M2 run 2, evaluation set "main") and the point
    # models that get conformal intervals.
    source_batch: str
    point_models: list[str]
    # Stored quantile LightGBM C batch (step 2) that CQR corrects (step 3); None until run.
    qr_batch: str | None = None
    selection_weeks: int = 8  # selection slice before each retrain (like early stopping)
    grid: IntervalGridConfig
    tod_block_starts: list[int]  # local hours starting the time-of-day blocks
    # Extreme-event groups known at the issue time: forecast (GFS, population-weighted)
    # daily maximum of the target's local day at least / at most these.
    hot_day_max_temp_c: float = 35.0
    cold_day_max_temp_c: float
    output_dir: Path = Path("intervals")  # under the data root
    # Freeze (m3_plan.md step 5), before the AEMO comparison and the holdout: the interval
    # and QR config hashes, and the commit whose recipe code (intervals.freeze.FROZEN_PATHS)
    # built the development batches. Unit tests fail if either drifts. Not hashed.
    frozen_config_hash: str | None = None
    frozen_qr_config_hash: str | None = None
    frozen_commit: str | None = None

    @model_validator(mode="after")
    def _consistent(self) -> IntervalsConfig:
        if self.headline_level not in self.levels:
            raise ValueError("intervals.headline_level must be one of intervals.levels")
        if any(not 0 < lv < 100 for lv in self.levels) or self.levels != sorted(set(self.levels)):
            raise ValueError("intervals.levels must be ascending percentages in (0, 100)")
        return self


# Hourly weather variables, in storage order. They are columns of weather_forecasts and
# weather_observations (migration 0003), so the config must list exactly these.
WEATHER_VARIABLES: tuple[str, ...] = (
    "temperature_2m",
    "apparent_temperature",
    "relative_humidity_2m",
    "cloud_cover",
    "shortwave_radiation",
    "wind_speed_10m",
)


class ReferenceEventsConfig(BaseModel):
    """AEMO-flagged reference events for criterion A2 (m4_plan.md §3.1).

    Class P: intervals with any of ``class_p_apc_bits`` set in DISPATCHPRICE.APCFLAG (the
    price was at a cap, floor or administered limit). Class O: other flagged intervals
    (``class_o_apc_bits``, or the market suspended). The flags are never detector inputs.
    """

    class_p_apc_bits: list[int]
    class_o_apc_bits: list[int]
    merge_gap_hours: float = Field(24.0, gt=0)
    alert_margin_minutes: int = Field(30, ge=0)

    @model_validator(mode="after")
    def _bits(self) -> ReferenceEventsConfig:
        bits = self.class_p_apc_bits + self.class_o_apc_bits
        if any(b not in (1, 2, 4, 8, 16) for b in bits):
            raise ValueError("APCFLAG bits must be among 1, 2, 4, 8, 16")
        if set(self.class_p_apc_bits) & set(self.class_o_apc_bits):
            raise ValueError("a bit cannot be in both class P and class O")
        if not self.class_p_apc_bits:
            raise ValueError("class P needs at least one bit")
        return self


class AnomalyPValueConfig(BaseModel):
    """Conformal p-values against a trailing window of the detector's own scores (§2.2)."""

    window_weeks: int = Field(gt=0)
    notable: float = Field(gt=0, lt=1)
    severe: float = Field(gt=0, lt=1)

    @model_validator(mode="after")
    def _order(self) -> AnomalyPValueConfig:
        if self.severe >= self.notable:
            raise ValueError("anomalies.pvalues: severe must be below notable")
        return self


class AnomalyProfileConfig(BaseModel):
    """Same-local-half-hour median and MAD over the previous days (§2.3)."""

    days: int = Field(gt=0)
    slot_minutes: int = Field(gt=0)
    mad_consistency: float = Field(gt=0)

    @field_validator("slot_minutes")
    @classmethod
    def _divides_day(cls, v: int) -> int:
        if v % 5 or (24 * 60) % v:
            raise ValueError("profile.slot_minutes must be a multiple of 5 dividing a day")
        return v


class DemandLevelConfig(BaseModel):
    floor_mw: float = Field(gt=0)


class ResidualDetectorConfig(BaseModel):
    """D2/D3: the actual outside M3's raw quantile LightGBM C band, over its width."""

    width_floor_mw: float = Field(gt=0)
    short_leads: tuple[int, int]
    dayahead_leads: tuple[int, int]
    lower_quantile: str
    upper_quantile: str
    dev_qr_batch: str
    holdout_qr_batch: str

    @field_validator("short_leads", "dayahead_leads")
    @classmethod
    def _one_issue_period(cls, v: tuple[int, int]) -> tuple[int, int]:
        # Issue times are 30 min apart: six consecutive leads give each target exactly one.
        if v[0] < 1 or v[1] - v[0] != 5:
            raise ValueError("residual leads must be six consecutive leads from 1 up")
        return v


class PriceLevelConfig(BaseModel):
    scale_aud: float = Field(gt=0)
    floor: float = Field(gt=0)


class PriceVolatilityConfig(BaseModel):
    window_intervals: int = Field(gt=0)
    baseline_days: int = Field(gt=0)
    baseline_lag_intervals: int = Field(ge=0)
    epsilon: float = Field(gt=0)


class IsolationForestConfig(BaseModel):
    n_estimators: int = Field(gt=0)
    max_samples: int = Field(gt=0)
    train_weeks: int = Field(gt=0)
    z_floor_mw: float = Field(gt=0)
    change_floor_mw: float = Field(gt=0)
    curtailment_min_uigf_mw: float = Field(gt=0)


class PriceLinesConfig(BaseModel):
    notable_aud: float
    severe_aud: float

    @model_validator(mode="after")
    def _order(self) -> PriceLinesConfig:
        if self.severe_aud <= self.notable_aud:
            raise ValueError("price_lines: severe_aud must be above notable_aud")
        return self


class AnomalyEventsConfig(BaseModel):
    merge_gap_minutes: int = Field(ge=0)


class InjectionSetting(BaseModel):
    """One detector's injections: span length and signed sizes (§2.9)."""

    minutes: int = Field(gt=0)
    sizes: list[float] = Field(min_length=1)

    @field_validator("minutes")
    @classmethod
    def _whole_intervals(cls, v: int) -> int:
        if v % 5:
            raise ValueError("injection minutes must be a multiple of 5")
        return v


class InjectionConfig(BaseModel):
    """Synthetic injection for detection power (A3, m4_plan.md §2.9)."""

    n_starts: int = Field(gt=0)
    guard_minutes: int = Field(ge=0)
    demand_level: InjectionSetting
    demand_residual_short: InjectionSetting
    demand_residual_dayahead: InjectionSetting
    price_level: InjectionSetting
    price_volatility: InjectionSetting
    isolation_forest: InjectionSetting
    flat_price_minutes: int = Field(gt=0)

    @model_validator(mode="after")
    def _shapes(self) -> InjectionConfig:
        if self.demand_residual_short.minutes != 30:
            raise ValueError("demand_residual_short injections span one issue period (30 min)")
        if any(a <= 0 for a in self.price_volatility.sizes):
            raise ValueError("price_volatility sizes are positive amplitudes")
        return self


class EvidenceConfig(BaseModel):
    """Event evidence and summaries (m4_plan.md §2.5, criterion A4)."""

    change_minutes: list[int] = Field(min_length=1)
    supply_change_minutes: int = Field(gt=0)
    banned_phrases: list[str] = Field(min_length=1)

    @field_validator("change_minutes")
    @classmethod
    def _whole_intervals(cls, v: list[int]) -> list[int]:
        if any(m <= 0 or m % 5 for m in v):
            raise ValueError("change minutes must be positive multiples of 5")
        return v


class ExplainConfig(BaseModel):
    """SHAP of the stored M2 LightGBM C boosters and the E1 gate (m4_plan.md §2.6)."""

    model: str
    variant: str
    dev_batch: str
    holdout_batch: str
    sample_pairs: int = Field(gt=0)
    sum_tolerance: float = Field(gt=0)
    output_dir: str


class CaseStudiesConfig(BaseModel):
    """Case studies chosen by a fixed rule (m4_plan.md §3.2; ties: user 2026-11-19)."""

    n: int = Field(gt=0)  # events with the lowest p from a calibrated detector
    named_days: list[dt.date]  # NEM days named in advance (development only)


class CausalityConfig(BaseModel):
    """A5 on real data (user 2026-11-19): seeded cuts of the development run."""

    real_cuts: int = Field(gt=0)


class AnomaliesConfig(BaseModel):
    """Milestone 4: market anomalies and demand-model explanations (docs/plans/m4_plan.md).

    Not part of the M2 or M3 hashes. Development ends at ``backtest.holdout_start``.
    Every detector setting is fixed in the plan's §2 (no tuning spike).
    """

    market_first_day: dt.date  # first scored NEM day for D1, D4, D5, D6 and the price lines
    residual_first_day: dt.date  # first scored NEM day for D2 and D3
    reference_events: ReferenceEventsConfig
    seed: int
    pvalues: AnomalyPValueConfig
    profile: AnomalyProfileConfig
    demand_level: DemandLevelConfig
    residual: ResidualDetectorConfig
    price_level: PriceLevelConfig
    price_volatility: PriceVolatilityConfig
    isolation_forest: IsolationForestConfig
    price_lines: PriceLinesConfig
    events: AnomalyEventsConfig
    injection: InjectionConfig
    evidence: EvidenceConfig
    explain: ExplainConfig
    cases: CaseStudiesConfig
    causality: CausalityConfig
    # Not part of the anomaly config hash: where runs are stored, and the freeze record
    # (step 4): the hash and the commit whose recipe code (anomalies.freeze.FROZEN_PATHS)
    # every scored run must use.
    output_dir: Path = Path("anomalies")  # under the data root
    frozen_config_hash: str | None = None
    frozen_commit: str | None = None


class V2PriceLevelConfig(BaseModel):
    scale_aud: float = Field(gt=0)


class RobustDistanceConfig(BaseModel):
    """M4 v2's D6: distance from the training median under a Ledoit–Wolf covariance."""

    train_weeks: int = Field(gt=0)
    min_train_rows: int = Field(gt=0)


class AnomaliesV2Config(BaseModel):
    """M4 v2 (m4_plan.md §2.10): only the settings that differ from ``anomalies`` (v1).

    Decided after v1's development verdicts, so v2's development verdicts are post hoc.
    """

    price_level: V2PriceLevelConfig  # D4's transform; D5 keeps anomalies.price_level
    robust_distance: RobustDistanceConfig  # D6
    # Not hashed: v2's freeze record.
    frozen_config_hash: str | None = None
    frozen_commit: str | None = None


class ShapReportConfig(BaseModel):
    """Global SHAP summaries (m4_plan.md §2.6; §1 "Clarified in step 5")."""

    question5_band: tuple[int, int]  # lead band (steps) of question 5: 6-24 h
    top_share: float = Field(gt=0, lt=1)  # top 5%, taken within each group
    seasons: dict[str, list[int]]  # name -> local months of the target
    weather_bin_c: float = Field(gt=0)
    weather_min_pairs: int = Field(gt=0)  # bins with fewer pairs are not drawn
    weather_range: tuple[float, float]  # quantiles drawn around the mean


class PriceAssociationsConfig(BaseModel):
    """Descriptive price associations (m4_plan.md §2.7; §1 "Clarified in step 5").

    The period is the market development period (anomalies.market_first_day to
    backtest.holdout_start). Bin edges come from development data; step 6 reuses them.
    """

    high_price: float  # P(price > high_price)
    low_price: float  # P(price < low_price)
    quantile_bins: int = Field(gt=1)  # deciles
    two_way_bins: int = Field(gt=1)  # demand tercile x wind tercile
    temperature_bin_c: float = Field(gt=0)  # fixed bins at multiples of this width
    bootstrap_resamples: int = Field(gt=0)  # day blocks (NEM days)
    ci_level: float = Field(gt=0, lt=1)
    seed_stream: int  # the bootstrap draws (anomalies.seed, seed_stream)
    few_days: int = Field(gt=0)  # figures: a bin seen on fewer NEM days is drawn hollow


class ExplainReportConfig(BaseModel):
    """M4 step 5's report settings. Reported only, and outside both anomaly hashes (they
    cover all of ``anomalies``)."""

    shap: ShapReportConfig
    associations: PriceAssociationsConfig
    report: Path = Path("reports/m4_explainability.md")


SERVING_PRODUCTS: tuple[str, ...] = (
    "demand_point",
    "demand_interval",
    "price_persistence",
    "price_median_profile",
)
SERVING_SPLITS: tuple[str, ...] = ("dev", "holdout")


class ServingSourceRun(BaseModel):
    """A stored run that ``gridcast publish`` loads; refused unless the row matches."""

    run_id: int = Field(gt=0)
    batch_id: str
    model_name: str


class ServingVerifyConfig(BaseModel):
    """Sample sizes and limits of P2, P3 and P5 (m5_plan.md §3), fixed before any measurement."""

    seed: int
    issue_times_per_fold: int = Field(gt=0)  # P2/P3: per retrain fold of each split
    evolution_targets: int = Field(gt=0)  # P2: seeded targets for /forecasts/demand/evolution
    actual_days: int = Field(gt=0)  # P2: seeded days for /actuals
    warmup_requests: int = Field(ge=0)  # P5: per endpoint, before timing
    stored_requests: int = Field(gt=0)  # P5: per stored endpoint
    model_requests: int = Field(gt=0)  # P5: recompute and explain
    stored_p95_ms: float = Field(gt=0)
    model_p95_ms: float = Field(gt=0)


class ServingSmokeConfig(BaseModel):
    """``gridcast api-smoke`` (m5_plan.md §4, step 4): informal, not P3 or P5."""

    issue_times: list[dt.datetime] = Field(min_length=1)  # UTC; recompute and explain each
    repeats: int = Field(ge=1)  # requests per endpoint and issue time (the first is cold)

    @field_validator("issue_times")
    @classmethod
    def _utc(cls, v: list[dt.datetime]) -> list[dt.datetime]:
        if any(t.utcoffset() != dt.timedelta(0) for t in v):
            raise ValueError("serving.smoke.issue_times must be UTC (end with Z)")
        return v


class ServingConfig(BaseModel):
    """Milestone 5: what the API serves (docs/plans/m5_plan.md). Outside every frozen hash."""

    # First published issue day (NEM). Development runs to backtest.holdout_start, the
    # holdout to backtest.holdout_end.
    first_issue: dt.date
    region: str
    interval_levels: list[int]  # the published bounds, percent
    interval_model: str  # model_runs name of the published (rearranged) intervals
    sources: dict[str, dict[str, ServingSourceRun]]  # product -> split -> source run
    # The served anomaly runs (recipe v2), by split; checked against anomalies_v2's freeze.
    anomaly_runs: dict[str, ServingSourceRun]
    verify: ServingVerifyConfig
    smoke: ServingSmokeConfig
    output_dir: Path = Path("serving")  # under the data root: api-verify results

    @field_validator("sources")
    @classmethod
    def _every_product_and_split(
        cls, v: dict[str, dict[str, ServingSourceRun]]
    ) -> dict[str, dict[str, ServingSourceRun]]:
        if set(v) != set(SERVING_PRODUCTS):
            raise ValueError(f"serving.sources must name exactly {list(SERVING_PRODUCTS)}")
        for product, splits in v.items():
            if set(splits) != set(SERVING_SPLITS):
                raise ValueError(f"serving.sources.{product} must name {list(SERVING_SPLITS)}")
        return v

    @field_validator("anomaly_runs")
    @classmethod
    def _every_split(cls, v: dict[str, ServingSourceRun]) -> dict[str, ServingSourceRun]:
        if set(v) != set(SERVING_SPLITS):
            raise ValueError(f"serving.anomaly_runs must name {list(SERVING_SPLITS)}")
        return v


class DashboardSnapshotConfig(BaseModel):
    """The public snapshot (m6_plan.md §2.6, step 4). Outside every frozen hash."""

    seed: int  # rule 8's draw
    opening_rule: int = Field(ge=1, le=8)  # the window the public app opens on
    windows_doc: Path  # in the repo: gridcast dashboard-windows writes it
    output_dir: Path  # under the data root: the exported files
    record: Path  # in the repo: the release asset's URL, size and SHA-256
    release_repo: str = Field(pattern=r"^[\w.-]+/[\w.-]+$")
    release_tag: str
    timeout_s: float = Field(gt=0)


class DashboardConfig(BaseModel):
    snapshot: DashboardSnapshotConfig


class WeatherVariableConfig(BaseModel):
    unit: str  # unit string Open-Meteo must report (checked on every response)
    kind: Literal["instant", "preceding_hour_mean"]
    plausible: tuple[float, float]
    # Physical range of a bounded variable (e.g. 0-100 %). Values outside it by no more than
    # weather.clip_tolerance are archive rounding artefacts: clipped on load and counted.
    clip_to: tuple[float, float] | None = None


class WeatherSiteConfig(BaseModel):
    name: str
    region_id: str
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    sua_population: dict[str, int] = Field(min_length=1)  # ABS SUA name -> ERP

    @property
    def population(self) -> int:
        return sum(self.sua_population.values())


class PopulationSourceConfig(BaseModel):
    source: str
    year: int


class ExpectedMissingConfig(BaseModel):
    """A range of valid hours (UTC, inclusive) where an archived value is known to be missing."""

    reason: str
    variables: list[str] = Field(min_length=1)
    offset_days: int
    first: dt.datetime | None  # None = from the start of the data
    last: dt.datetime

    @field_validator("first", "last")
    @classmethod
    def _tz_aware(cls, v: dt.datetime | None) -> dt.datetime | None:
        if v is not None and v.tzinfo is None:
            raise ValueError("expected_missing times must include a UTC offset")
        return v


class GfsMetaConfig(BaseModel):
    """The live GFS rule (M7 step 1): a run is stored ``wait_minutes`` after both domains'
    metadata list it, never before ``run_init + min_delay_hours``."""

    domains: list[str] = Field(min_length=1)
    url: str  # with a ``{domain}`` placeholder
    check_every_minutes: int = Field(gt=0)
    wait_minutes: int = Field(ge=0)
    min_delay_hours: float = Field(gt=0)
    timeout_seconds: float = 30.0
    # A run stored under the live rule is fetched again this long after it was stored, into
    # the fetch log; the weather_revised alarm compares the two (step 1).
    refetch_after_hours: float = Field(gt=0)


class WorkerConfig(BaseModel):
    """The live worker's loop (M7 step 4): one tick every ``tick_minutes``, on the grid,
    ``tick_offset_seconds`` after each boundary."""

    tick_minutes: int = Field(gt=0)
    tick_offset_seconds: int = Field(ge=0)
    # Steps that need not run at every tick: the daily archive (fills dispatch gaps older
    # than the current reports hold) and ERA5 (about 5 days late, daily updates).
    archive_every_minutes: int = Field(gt=0)
    era5_every_minutes: int = Field(gt=0)


class RetrainOverdueConfig(BaseModel):
    """A due retrain is overdue ``hours_after_era5`` after the stored ERA5 covers its cutoff,
    or ``days_after_date`` after its date whatever ERA5 does (step 5: retrains wait 5-6 days
    for ERA5, so the first plan's 6 hours after the date would open at every retrain)."""

    hours_after_era5: float = Field(gt=0)
    days_after_date: float = Field(gt=0)


class DiskFreeConfig(BaseModel):
    """The least free space (GB, 10^9 bytes) on the system disk and on the data root's."""

    system: float = Field(gt=0)
    data: float = Field(gt=0)


class AccuracyLimitConfig(BaseModel):
    window_days: int = Field(gt=0)
    quantile: float = Field(gt=0, lt=1)  # of the holdout's rolling values
    upper: float = Field(gt=0)  # MW


class CoverageLimitConfig(BaseModel):
    window_days: int = Field(gt=0)
    quantiles: tuple[float, float]
    lower: float = Field(gt=0, lt=1)
    upper: float = Field(gt=0, lt=1)

    @model_validator(mode="after")
    def _ordered(self) -> CoverageLimitConfig:
        if not (self.quantiles[0] < self.quantiles[1] and self.lower < self.upper):
            raise ValueError("live.monitor.coverage limits must be ordered")
        return self


class AlertRateLimitConfig(BaseModel):
    window_days: int = Field(gt=0)
    p: float = Field(gt=0, lt=1)
    quantile: float = Field(gt=0, lt=1)  # of each detector's development and holdout values
    upper: dict[str, float]  # detector -> share


class DriftLimitConfig(BaseModel):
    window_days: int = Field(gt=0)
    season_days: int = Field(gt=0, le=182)
    bins: int = Field(gt=1)
    quantile: float = Field(gt=0, lt=1)  # of the holdout's daily values
    upper: dict[str, float]  # input -> PSI


class MonitorConfig(BaseModel):
    """M7 step 5: the alarms' rules (m7_plan.md §2.5). The limits taken from the seen data are
    recomputed and compared by ``gridcast monitor-limits``."""

    dispatch_stale_minutes: int = Field(gt=0)
    weather_stale_hours: float = Field(gt=0)
    issue_late_minutes: int = Field(gt=0)
    worker_silent_minutes: int = Field(gt=0)
    retrain_overdue: RetrainOverdueConfig
    disk_free_gb: DiskFreeConfig
    accuracy: AccuracyLimitConfig
    coverage: CoverageLimitConfig
    alert_rate: AlertRateLimitConfig
    drift: DriftLimitConfig


class LiveConfig(BaseModel):
    """M7: the as-received layer after the holdout (docs/plans/m7_plan.md §2.2).

    Not part of any frozen hash. The boundaries are also written into migration 0010
    (triggers and constraints); a unit test checks the two agree.
    """

    # First NEM-time day of the post-holdout period P (its first issue time is 00:00 NEM).
    start: dt.date
    # The NEM-time day after P (exclusive): P's last issue time is 23:30 NEM the day before.
    # The live CQR's selection schedule runs to it (step 3).
    period_end: dt.date
    # The first GFS run of the as-received layer (step 2's split, plan §1).
    gfs_split_run_init: dt.datetime
    # The backfill's GFS rule: available_at = run_init + backfill_delay_hours (step 1).
    backfill_delay_hours: float = Field(gt=0)
    # The backfill stores a run only once it is this old, well past every switch timed
    # in step 1 (at most 8.34 h), so it never stores the API's fill-in.
    backfill_min_run_age_hours: float = Field(gt=0)
    # NEMWeb's current five-minute dispatch reports (about two days are listed).
    current_reports_url: str
    gfs_meta: GfsMetaConfig
    worker: WorkerConfig
    monitor: MonitorConfig

    @field_validator("gfs_split_run_init")
    @classmethod
    def _utc(cls, v: dt.datetime) -> dt.datetime:
        if v.tzinfo is None or v.utcoffset() != dt.timedelta(0):
            raise ValueError("live.gfs_split_run_init must be a UTC time")
        return v


class WeatherForecastConfig(BaseModel):
    model: str
    offsets_days: list[int] = Field(min_length=1)
    run_every_hours: int = Field(gt=0)
    publication_delay_hours: float = Field(gt=0)
    expected_missing: list[ExpectedMissingConfig] = []

    @property
    def run_every(self) -> dt.timedelta:
        return dt.timedelta(hours=self.run_every_hours)

    @property
    def publication_delay(self) -> dt.timedelta:
        return dt.timedelta(hours=self.publication_delay_hours)


class WeatherObservationConfig(BaseModel):
    model: str


class OpenMeteoConfig(BaseModel):
    previous_runs_url: str
    archive_url: str
    user_agent: str
    request_delay_seconds: float = 1.0
    timeout_seconds: float = 120.0
    max_retries: int = 6
    retry_backoff_seconds: float = 5.0  # exponential backoff base for 429/5xx/transport errors
    settle_days: int = 10


class WeatherConfig(BaseModel):
    population: PopulationSourceConfig
    sites: dict[str, WeatherSiteConfig] = Field(min_length=1)
    variables: dict[str, WeatherVariableConfig]
    clip_tolerance: float = Field(default=0.0, ge=0)
    forecasts: WeatherForecastConfig
    observations: WeatherObservationConfig
    open_meteo: OpenMeteoConfig

    @model_validator(mode="after")
    def _consistent(self) -> WeatherConfig:
        if tuple(self.variables) != WEATHER_VARIABLES:
            raise ValueError(f"weather.variables must be exactly {list(WEATHER_VARIABLES)}")
        offsets = set(self.forecasts.offsets_days)
        if min(offsets) < 1:
            raise ValueError("forecast offsets must be >= 1 day (day 0 is never available)")
        for gap in self.forecasts.expected_missing:
            unknown = set(gap.variables) - set(WEATHER_VARIABLES)
            if unknown or gap.offset_days not in offsets:
                raise ValueError(f"expected_missing entry {gap.reason!r} has unknown keys")
        return self

    def sites_for(self, region_id: str) -> dict[str, WeatherSiteConfig]:
        return {k: s for k, s in self.sites.items() if s.region_id == region_id}

    def site_weights(self, region_id: str) -> dict[str, float]:
        """Population share of each of the region's sites (sums to 1)."""
        sites = self.sites_for(region_id)
        if not sites:
            raise KeyError(f"no weather sites configured for region {region_id!r}")
        total = sum(s.population for s in sites.values())
        return {k: s.population / total for k, s in sites.items()}


class AppConfig(BaseModel):
    """Typed view of ``configs/base.yaml``."""

    project: str
    paths: PathsConfig
    nem: NemConfig
    regions: dict[str, RegionConfig]
    sources: SourcesConfig
    ingestion: IngestionConfig
    forecast: ForecastConfig
    backtest: BacktestConfig
    baselines: BaselinesConfig
    evaluation: EvaluationConfig
    weather: WeatherConfig
    features: FeaturesConfig
    ml: MlConfig
    aemo: AemoBenchmarkConfig
    intervals: IntervalsConfig
    anomalies: AnomaliesConfig
    anomalies_v2: AnomaliesV2Config
    explain_report: ExplainReportConfig
    serving: ServingConfig
    dashboard: DashboardConfig
    live: LiveConfig

    @model_validator(mode="after")
    def _weather_regions_known(self) -> AppConfig:
        unknown = {s.region_id for s in self.weather.sites.values()} - set(self.regions)
        if unknown:
            raise ValueError(f"weather sites reference unknown regions {sorted(unknown)}")
        if self.features.single_site not in self.weather.sites:
            raise ValueError(f"features.single_site {self.features.single_site!r} is not a site")
        if not self.ml.first_issue <= self.ml.plus_first_issue < self.backtest.holdout_start:
            raise ValueError("expected ml.first_issue <= ml.plus_first_issue < holdout_start")
        end = self.backtest.holdout_end
        if end is not None and end <= self.backtest.holdout_start:
            raise ValueError("expected backtest.holdout_start < backtest.holdout_end")
        expected = 1
        for lo, hi in self.ml.lead_bands:
            if lo != expected or hi < lo:
                raise ValueError("ml.lead_bands must be contiguous, ordered and start at 1")
            expected = hi + 1
        if expected != self.forecast.horizon_steps + 1:
            raise ValueError("ml.lead_bands must end at forecast.horizon_steps")
        if not self.ml.first_issue < self.intervals.first_issue < self.backtest.holdout_start:
            raise ValueError("expected ml.first_issue < intervals.first_issue < holdout_start")
        an = self.anomalies
        if not an.market_first_day < an.residual_first_day < self.backtest.holdout_start:
            raise ValueError(
                "expected anomalies.market_first_day < anomalies.residual_first_day "
                "< backtest.holdout_start"
            )
        if an.residual_first_day <= self.ml.first_issue:
            raise ValueError("anomalies.residual_first_day must follow ml.first_issue (QR warm-up)")
        sv = self.serving
        if not self.intervals.first_issue <= sv.first_issue < self.backtest.holdout_start:
            # Every served demand forecast has its intervals.
            raise ValueError(
                "expected intervals.first_issue <= serving.first_issue < backtest.holdout_start"
            )
        if self.backtest.holdout_end is None:
            raise ValueError("serving needs backtest.holdout_end (the last published day)")
        if sv.region not in self.regions:
            raise ValueError(f"serving.region {sv.region!r} is not a configured region")
        if sorted(sv.interval_levels) != sorted(self.intervals.levels):
            raise ValueError("serving.interval_levels must be the interval levels")
        self._check_live_split()
        return self

    def _check_live_split(self) -> None:
        """The run split gives every issue time its own rule (plan §1, step 2): no holdout
        issue time can read the split run under M2's delay, and the run before it is usable
        under the backfill delay by the first issue time of P."""
        live, fc = self.live, self.weather.forecasts
        if live.start != self.backtest.holdout_end:
            raise ValueError("live.start must be backtest.holdout_end")
        first_issue = dt.datetime.combine(live.start, dt.time(), tzinfo=_NEM)
        last_holdout_issue = first_issue - dt.timedelta(minutes=self.forecast.issue_every_minutes)
        split = live.gfs_split_run_init
        if split.timestamp() % fc.run_every.total_seconds():
            raise ValueError("live.gfs_split_run_init must be a GFS run time")
        if split + fc.publication_delay <= last_holdout_issue:
            raise ValueError("a holdout issue time could read the split run under M2's delay")
        before = split - fc.run_every
        if before + dt.timedelta(hours=live.backfill_delay_hours) > first_issue:
            raise ValueError("the run before the split is not usable by P's first issue time")
        if live.backfill_delay_hours < fc.publication_delay_hours:
            raise ValueError("live.backfill_delay_hours is shorter than M2's delay (leakage)")
        if live.gfs_meta.min_delay_hours < fc.publication_delay_hours:
            raise ValueError("live.gfs_meta.min_delay_hours is shorter than M2's delay")

    def resolve(self, path: Path) -> Path:
        """Resolve a config-relative path against the project root."""
        return path if path.is_absolute() else PROJECT_ROOT / path

    def data_root(self) -> Path:
        """Absolute data root. Created if it lives inside the project; otherwise it must
        already exist (an unmounted external drive fails loudly instead of silently
        writing somewhere else)."""
        root = self.resolve(self.paths.data_root)
        if not root.exists():
            if root.is_relative_to(PROJECT_ROOT):
                root.mkdir(parents=True, exist_ok=True)
            else:
                raise FileNotFoundError(
                    f"Data root {root} does not exist. If it is on an external drive, "
                    "mount the drive (or unset GRIDCAST_DATA_ROOT to use ./data)."
                )
        return root

    def data_path(self, path: Path) -> Path:
        """Resolve a data path (raw/interim/backtests) against the data root."""
        return path if path.is_absolute() else self.data_root() / path

    def region(self, region_id: str) -> RegionConfig:
        try:
            return self.regions[region_id]
        except KeyError as exc:
            raise KeyError(
                f"Region {region_id!r} is not configured; known: {sorted(self.regions)}"
            ) from exc


class PriceCapEntry(BaseModel):
    value: float
    source: str


class MarketLimits(BaseModel):
    """Market floor / per-financial-year market price cap (data-quality bounds)."""

    market_floor: float
    market_price_cap: dict[str, PriceCapEntry]

    @field_validator("market_price_cap")
    @classmethod
    def _check_fy_keys(cls, v: dict[str, PriceCapEntry]) -> dict[str, PriceCapEntry]:
        for key in v:
            start, end = key.split("-")
            if len(start) != 4 or len(end) != 2 or int(end) != (int(start) + 1) % 100:
                raise ValueError(f"Financial-year key must look like '2024-25', got {key!r}")
        return v

    def cap_for(self, day: dt.date) -> float | None:
        """Market price cap for the financial year containing ``day`` (None if unknown)."""
        start_year = day.year if day.month >= 7 else day.year - 1
        entry = self.market_price_cap.get(f"{start_year}-{(start_year + 1) % 100:02d}")
        return entry.value if entry else None


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def load_config(path: Path | None = None) -> AppConfig:
    cfg_path = path or get_settings().config
    if not cfg_path.is_absolute():
        cfg_path = PROJECT_ROOT / cfg_path
    with cfg_path.open() as fh:
        cfg = AppConfig.model_validate(yaml.safe_load(fh))
    override = get_settings().data_root
    if override is not None:
        cfg.paths.data_root = override.expanduser()
    return cfg


def load_market_limits(cfg: AppConfig) -> MarketLimits:
    with cfg.resolve(cfg.nem.market_limits_file).open() as fh:
        return MarketLimits.model_validate(yaml.safe_load(fh))
