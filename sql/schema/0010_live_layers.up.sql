-- 0010_live_layers: M7's as-received and official data layers (docs/plans/m7_plan.md §2.2,
-- and §1 "Decided in step 2").
--
-- The as-received layer is the rows stored after the M2-M4 holdout, in the existing tables:
--   market_intervals, generation_intervals  interval_end >= 2026-09-30 14:05 UTC
--                                           (the first interval of 1 Oct 2026 NEM)
--   weather_forecasts (GFS)                 run_init >= 2026-09-30 12:00 UTC: the run split
--                                           of step 2 (no holdout issue time can read it, and
--                                           every earlier run is usable under 8 h by the first
--                                           issue time of the post-holdout period)
--   weather_observations (ERA5)             valid_time >= 2026-09-30 14:00 UTC
-- A trigger refuses UPDATE and DELETE of those rows. TRUNCATE is not covered (only the test
-- database is truncated). Every other fetch of a stored weather key goes to a fetch log, and
-- the stored row never changes.
--
-- The boundaries are repeated in configs/base.yaml (live:), and a unit test checks that the
-- two agree.

-- 1. GFS rows record the availability rule they were stored under.
--    fixed_6h    M2's rows: available_at = run_init + 6 h (the frozen M2 rule)
--    fixed_8h    the M7 backfill: available_at = run_init + 8 h
--    meta_30min  live: stored 30 minutes after both GFS domains' metadata list the run,
--                available_at = the time of that check (never before run_init + 6 h)

-- M2 fetched the runs after the split on 8 Nov 2026 and labelled them fixed_6h. They move to
-- the fetch log (kept in full), and the backfill refetches those runs under fixed_8h.
CREATE TABLE weather_forecast_fetches (
    model                text NOT NULL,
    site_id              text NOT NULL REFERENCES weather_sites (site_id),
    offset_days          smallint NOT NULL CHECK (offset_days >= 1),
    valid_time           timestamptz NOT NULL,
    run_init             timestamptz NOT NULL,
    -- m2_fetch: M2's copy of a run after the split, moved here by this migration
    -- refetch:  a later fetch of a stored run (the weather_revised check, step 1)
    -- judgment: the refetch at the judgment (plan §3.1, revisions)
    purpose              text NOT NULL CHECK (purpose IN ('m2_fetch', 'refetch', 'judgment')),
    temperature_2m       double precision,
    apparent_temperature double precision,
    relative_humidity_2m double precision CHECK (relative_humidity_2m BETWEEN 0 AND 100),
    cloud_cover          double precision CHECK (cloud_cover BETWEEN 0 AND 100),
    shortwave_radiation  double precision CHECK (shortwave_radiation >= 0),
    wind_speed_10m       double precision CHECK (wind_speed_10m >= 0),
    ingestion_run_id     bigint NOT NULL REFERENCES ingestion_runs (run_id),
    fetched_at           timestamptz NOT NULL,
    PRIMARY KEY (model, site_id, offset_days, valid_time, ingestion_run_id),
    CONSTRAINT weather_forecast_fetches_hour_chk
        CHECK (date_bin('1 hour', valid_time, TIMESTAMPTZ '2000-01-01 00:00+00') = valid_time),
    CONSTRAINT weather_forecast_fetches_run_chk
        CHECK (run_init <= valid_time - make_interval(hours => 24 * offset_days))
);
CREATE INDEX weather_forecast_fetches_run_idx ON weather_forecast_fetches (model, run_init);

INSERT INTO weather_forecast_fetches (
    model, site_id, offset_days, valid_time, run_init, purpose,
    temperature_2m, apparent_temperature, relative_humidity_2m, cloud_cover,
    shortwave_radiation, wind_speed_10m, ingestion_run_id, fetched_at
)
SELECT model, site_id, offset_days, valid_time, run_init, 'm2_fetch',
       temperature_2m, apparent_temperature, relative_humidity_2m, cloud_cover,
       shortwave_radiation, wind_speed_10m, ingestion_run_id, loaded_at
FROM weather_forecasts
WHERE run_init >= TIMESTAMPTZ '2026-09-30 12:00+00';

DELETE FROM weather_forecasts WHERE run_init >= TIMESTAMPTZ '2026-09-30 12:00+00';

ALTER TABLE weather_forecasts
    ADD COLUMN availability_rule text NOT NULL DEFAULT 'fixed_6h',
    -- M7's rules are enforced here. M2's rows keep M2's own guards (validation on load and
    -- the weather_run_timing data check), which its tests exercise with deliberately wrong rows.
    ADD CONSTRAINT weather_forecasts_rule_chk CHECK (
        CASE availability_rule
            WHEN 'fixed_6h' THEN true
            WHEN 'fixed_8h' THEN available_at = run_init + interval '8 hours'
            WHEN 'meta_30min' THEN available_at >= run_init + interval '6 hours'
            ELSE false
        END
    ),
    -- M2's rule before the split, M7's rules from it on.
    ADD CONSTRAINT weather_forecasts_split_chk CHECK (
        (run_init < TIMESTAMPTZ '2026-09-30 12:00+00') = (availability_rule = 'fixed_6h')
    );
CREATE INDEX weather_forecasts_run_idx ON weather_forecasts (model, run_init);

-- 2. ERA5 refetches (preliminary values can be revised).
CREATE TABLE weather_observation_fetches (
    model                text NOT NULL,
    site_id              text NOT NULL REFERENCES weather_sites (site_id),
    valid_time           timestamptz NOT NULL,
    purpose              text NOT NULL CHECK (purpose IN ('refetch', 'judgment')),
    temperature_2m       double precision,
    apparent_temperature double precision,
    relative_humidity_2m double precision CHECK (relative_humidity_2m BETWEEN 0 AND 100),
    cloud_cover          double precision CHECK (cloud_cover BETWEEN 0 AND 100),
    shortwave_radiation  double precision CHECK (shortwave_radiation >= 0),
    wind_speed_10m       double precision CHECK (wind_speed_10m >= 0),
    ingestion_run_id     bigint NOT NULL REFERENCES ingestion_runs (run_id),
    fetched_at           timestamptz NOT NULL,
    PRIMARY KEY (model, site_id, valid_time, ingestion_run_id),
    CONSTRAINT weather_observation_fetches_hour_chk
        CHECK (date_bin('1 hour', valid_time, TIMESTAMPTZ '2000-01-01 00:00+00') = valid_time)
);

-- 3. When each GFS domain's metadata first listed a run (the live rule, and the live weather
--    delay per run that the report gives). The metadata's own availability time is
--    backdated (docs/m7_spike.md §2): kept for reference, never used as available_at.
CREATE TABLE gfs_run_listings (
    domain               text NOT NULL,                    -- e.g. 'ncep_gfs013'
    run_init             timestamptz NOT NULL,
    first_listed_at      timestamptz NOT NULL,             -- the first metadata read listing it
    claimed_available_at timestamptz,                      -- the metadata's own (backdated)
    PRIMARY KEY (domain, run_init),
    CONSTRAINT gfs_run_listings_order_chk CHECK (first_listed_at > run_init)
);

-- 4. The official layer: MMSDM's months after the holdout, for the actuals at the judgment
--    and the revision report (as received against official).
CREATE TABLE market_official (LIKE market_intervals INCLUDING ALL);
ALTER TABLE market_official
    ADD FOREIGN KEY (region_id) REFERENCES regions (region_id),
    ADD FOREIGN KEY (ingestion_run_id) REFERENCES ingestion_runs (run_id),
    ADD CONSTRAINT market_official_period_chk
        CHECK (interval_end >= TIMESTAMPTZ '2026-09-30 14:05+00');

CREATE TABLE generation_official (LIKE generation_intervals INCLUDING ALL);
ALTER TABLE generation_official
    ADD FOREIGN KEY (region_id) REFERENCES regions (region_id),
    ADD FOREIGN KEY (ingestion_run_id) REFERENCES ingestion_runs (run_id),
    ADD CONSTRAINT generation_official_period_chk
        CHECK (interval_end >= TIMESTAMPTZ '2026-09-30 14:05+00');

-- 5. Rows of the layers are never changed.
--    Arguments: the column that places a row in the protected range and the first value in
--    it (inclusive); none: every row is protected.
CREATE FUNCTION refuse_layer_change() RETURNS trigger
LANGUAGE plpgsql AS $$
DECLARE
    protected boolean;
BEGIN
    IF TG_NARGS = 0 THEN
        protected := true;
    ELSE
        protected := (to_jsonb(OLD) ->> TG_ARGV[0])::timestamptz >= TG_ARGV[1]::timestamptz;
        IF TG_OP = 'UPDATE' THEN
            protected := protected
                OR (to_jsonb(NEW) ->> TG_ARGV[0])::timestamptz >= TG_ARGV[1]::timestamptz;
        END IF;
    END IF;
    IF protected THEN
        -- (no format placeholders: the migration runner's driver would read them as its own)
        RAISE EXCEPTION USING
            MESSAGE = TG_OP || ' on ' || TG_TABLE_NAME
                      || ' refused: rows of the M7 data layers are never changed',
            HINT = 'store a later fetch in the fetch log instead (docs/plans/m7_plan.md §2.2)';
    END IF;
    IF TG_OP = 'DELETE' THEN
        RETURN OLD;
    END IF;
    RETURN NEW;
END
$$;

CREATE TRIGGER market_intervals_layer_trg
    BEFORE UPDATE OR DELETE ON market_intervals
    FOR EACH ROW EXECUTE FUNCTION refuse_layer_change('interval_end', '2026-09-30 14:05+00');
CREATE TRIGGER generation_intervals_layer_trg
    BEFORE UPDATE OR DELETE ON generation_intervals
    FOR EACH ROW EXECUTE FUNCTION refuse_layer_change('interval_end', '2026-09-30 14:05+00');
CREATE TRIGGER weather_forecasts_layer_trg
    BEFORE UPDATE OR DELETE ON weather_forecasts
    FOR EACH ROW EXECUTE FUNCTION refuse_layer_change('run_init', '2026-09-30 12:00+00');
CREATE TRIGGER weather_observations_layer_trg
    BEFORE UPDATE OR DELETE ON weather_observations
    FOR EACH ROW EXECUTE FUNCTION refuse_layer_change('valid_time', '2026-09-30 14:00+00');

CREATE TRIGGER weather_forecast_fetches_layer_trg
    BEFORE UPDATE OR DELETE ON weather_forecast_fetches
    FOR EACH ROW EXECUTE FUNCTION refuse_layer_change();
CREATE TRIGGER weather_observation_fetches_layer_trg
    BEFORE UPDATE OR DELETE ON weather_observation_fetches
    FOR EACH ROW EXECUTE FUNCTION refuse_layer_change();
CREATE TRIGGER gfs_run_listings_layer_trg
    BEFORE UPDATE OR DELETE ON gfs_run_listings
    FOR EACH ROW EXECUTE FUNCTION refuse_layer_change();
CREATE TRIGGER market_official_layer_trg
    BEFORE UPDATE OR DELETE ON market_official
    FOR EACH ROW EXECUTE FUNCTION refuse_layer_change();
CREATE TRIGGER generation_official_layer_trg
    BEFORE UPDATE OR DELETE ON generation_official
    FOR EACH ROW EXECUTE FUNCTION refuse_layer_change();
