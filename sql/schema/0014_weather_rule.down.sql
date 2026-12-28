-- Reverts 0014_weather_rule: puts the two runs' first copies back (loaded_at becomes the time
-- of the check that stored them), and labels later live rows with the rule before it.

ALTER TABLE weather_forecasts DISABLE TRIGGER weather_forecasts_layer_trg;
ALTER TABLE weather_forecast_fetches DISABLE TRIGGER weather_forecast_fetches_layer_trg;

DELETE FROM weather_forecasts f
USING weather_forecast_fetches e
WHERE e.purpose = 'early_fetch'
  AND (f.model, f.site_id, f.offset_days, f.valid_time)
    = (e.model, e.site_id, e.offset_days, e.valid_time);

INSERT INTO weather_forecasts (
    model, site_id, offset_days, valid_time, run_init, available_at,
    temperature_2m, apparent_temperature, relative_humidity_2m, cloud_cover,
    shortwave_radiation, wind_speed_10m, ingestion_run_id, loaded_at, availability_rule
)
SELECT model, site_id, offset_days, valid_time, run_init, fetched_at,
       temperature_2m, apparent_temperature, relative_humidity_2m, cloud_cover,
       shortwave_radiation, wind_speed_10m, ingestion_run_id, fetched_at, 'meta_30min'
FROM weather_forecast_fetches
WHERE purpose = 'early_fetch';

DELETE FROM weather_forecast_fetches WHERE purpose = 'early_fetch';
UPDATE weather_forecasts SET availability_rule = 'meta_30min'
WHERE availability_rule = 'meta_30min_9h';

ALTER TABLE weather_forecast_fetches ENABLE TRIGGER weather_forecast_fetches_layer_trg;
ALTER TABLE weather_forecasts ENABLE TRIGGER weather_forecasts_layer_trg;

ALTER TABLE weather_forecast_fetches
    DROP CONSTRAINT weather_forecast_fetches_purpose_check,
    ADD CONSTRAINT weather_forecast_fetches_purpose_check
        CHECK (purpose IN ('m2_fetch', 'refetch', 'judgment'));
ALTER TABLE weather_forecasts
    DROP CONSTRAINT weather_forecasts_rule_chk,
    ADD CONSTRAINT weather_forecasts_rule_chk CHECK (
        CASE availability_rule
            WHEN 'fixed_6h' THEN true
            WHEN 'fixed_8h' THEN available_at = run_init + interval '8 hours'
            WHEN 'meta_30min' THEN available_at >= run_init + interval '6 hours'
            ELSE false
        END
    );
