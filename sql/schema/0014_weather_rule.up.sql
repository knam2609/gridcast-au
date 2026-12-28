-- 0014_weather_rule: the live weather rule's 9-hour minimum, and the two runs stored too
-- early under the rule before it (docs/plans/m7_plan.md §1, "Decided in step 6's second
-- question round"; docs/m7_spike.md §2.2).
--
-- Until step 6 a live run was stored 30 minutes after both GFS domains' metadata listed it,
-- never before run_init + 6 h (meta_30min). The runs 24 Dec 2026 18Z and 25 Dec 2026 00Z were
-- stored so before the API had switched to them: every stored row differs from the 6-hour
-- refetch. New rows use meta_30min_9h; the other meta_30min rows stay as they are.

-- 1. The new rule, and a purpose for the copies stored too early.
ALTER TABLE weather_forecasts
    DROP CONSTRAINT weather_forecasts_rule_chk,
    ADD CONSTRAINT weather_forecasts_rule_chk CHECK (
        CASE availability_rule
            WHEN 'fixed_6h' THEN true
            WHEN 'fixed_8h' THEN available_at = run_init + interval '8 hours'
            WHEN 'meta_30min' THEN available_at >= run_init + interval '6 hours'
            WHEN 'meta_30min_9h' THEN available_at >= run_init + interval '9 hours'
            ELSE false
        END
    );
ALTER TABLE weather_forecast_fetches
    DROP CONSTRAINT weather_forecast_fetches_purpose_check,
    -- early_fetch: a live run stored before the API had switched to it, moved here by this
    --              migration (fetched_at = the time of the check that stored it)
    ADD CONSTRAINT weather_forecast_fetches_purpose_check
        CHECK (purpose IN ('m2_fetch', 'early_fetch', 'refetch', 'judgment'));

-- 2. The two runs' rows move to the fetch log, and their refetched values take their place,
--    usable from the refetch: the first time the right values are known to have been held.
ALTER TABLE weather_forecasts DISABLE TRIGGER weather_forecasts_layer_trg;

INSERT INTO weather_forecast_fetches (
    model, site_id, offset_days, valid_time, run_init, purpose,
    temperature_2m, apparent_temperature, relative_humidity_2m, cloud_cover,
    shortwave_radiation, wind_speed_10m, ingestion_run_id, fetched_at
)
SELECT model, site_id, offset_days, valid_time, run_init, 'early_fetch',
       temperature_2m, apparent_temperature, relative_humidity_2m, cloud_cover,
       shortwave_radiation, wind_speed_10m, ingestion_run_id, available_at
FROM weather_forecasts
WHERE run_init IN (TIMESTAMPTZ '2026-12-24 18:00+00', TIMESTAMPTZ '2026-12-25 00:00+00')
  AND availability_rule = 'meta_30min';

DELETE FROM weather_forecasts
WHERE run_init IN (TIMESTAMPTZ '2026-12-24 18:00+00', TIMESTAMPTZ '2026-12-25 00:00+00')
  AND availability_rule = 'meta_30min';

INSERT INTO weather_forecasts (
    model, site_id, offset_days, valid_time, run_init, available_at,
    temperature_2m, apparent_temperature, relative_humidity_2m, cloud_cover,
    shortwave_radiation, wind_speed_10m, ingestion_run_id, availability_rule
)
SELECT r.model, r.site_id, r.offset_days, r.valid_time, r.run_init, r.fetched_at,
       r.temperature_2m, r.apparent_temperature, r.relative_humidity_2m, r.cloud_cover,
       r.shortwave_radiation, r.wind_speed_10m, r.ingestion_run_id, 'meta_30min'
FROM weather_forecast_fetches r
JOIN weather_forecast_fetches e USING (model, site_id, offset_days, valid_time)
WHERE r.purpose = 'refetch' AND e.purpose = 'early_fetch';

ALTER TABLE weather_forecasts ENABLE TRIGGER weather_forecasts_layer_trg;

-- Every row moved must have been replaced (none on a database without these runs).
DO $$
BEGIN
    IF (SELECT count(*) FROM weather_forecast_fetches WHERE purpose = 'early_fetch')
       <> (SELECT count(*) FROM weather_forecasts f
           JOIN weather_forecast_fetches e USING (model, site_id, offset_days, valid_time)
           WHERE e.purpose = 'early_fetch') THEN
        RAISE EXCEPTION USING
            MESSAGE = '0014 refused: a run stored too early has no refetch to replace it';
    END IF;
END
$$;
