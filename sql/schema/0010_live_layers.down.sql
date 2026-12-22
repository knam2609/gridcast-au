-- Reverts 0010_live_layers: drops the triggers and the new tables, deletes the GFS rows
-- stored after the split, and puts M2's rows of those runs back (fixed 6 h).

DROP TRIGGER generation_official_layer_trg ON generation_official;
DROP TRIGGER market_official_layer_trg ON market_official;
DROP TRIGGER gfs_run_listings_layer_trg ON gfs_run_listings;
DROP TRIGGER weather_observation_fetches_layer_trg ON weather_observation_fetches;
DROP TRIGGER weather_forecast_fetches_layer_trg ON weather_forecast_fetches;
DROP TRIGGER weather_observations_layer_trg ON weather_observations;
DROP TRIGGER weather_forecasts_layer_trg ON weather_forecasts;
DROP TRIGGER generation_intervals_layer_trg ON generation_intervals;
DROP TRIGGER market_intervals_layer_trg ON market_intervals;
DROP FUNCTION refuse_layer_change();

DROP TABLE generation_official;
DROP TABLE market_official;
DROP TABLE gfs_run_listings;
DROP TABLE weather_observation_fetches;

DROP INDEX weather_forecasts_run_idx;
ALTER TABLE weather_forecasts
    DROP CONSTRAINT weather_forecasts_split_chk,
    DROP CONSTRAINT weather_forecasts_rule_chk,
    DROP COLUMN availability_rule;

DELETE FROM weather_forecasts WHERE run_init >= TIMESTAMPTZ '2026-09-30 12:00+00';
INSERT INTO weather_forecasts (
    model, site_id, offset_days, valid_time, run_init, available_at,
    temperature_2m, apparent_temperature, relative_humidity_2m, cloud_cover,
    shortwave_radiation, wind_speed_10m, ingestion_run_id, loaded_at
)
SELECT model, site_id, offset_days, valid_time, run_init, run_init + interval '6 hours',
       temperature_2m, apparent_temperature, relative_humidity_2m, cloud_cover,
       shortwave_radiation, wind_speed_10m, ingestion_run_id, fetched_at
FROM weather_forecast_fetches
WHERE purpose = 'm2_fetch';

DROP TABLE weather_forecast_fetches;
