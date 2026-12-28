-- M7: weather values fetched again (the fetch logs: M2's copy of the runs after the split,
-- the live runs stored too early (migration 0014), the 6-hour GFS refetch, ERA5 refetches, the
-- judgment) that differ from the stored rows,
-- per dataset and purpose. A key stored on one side only (with values on the other) counts
-- as differing. Reported (warn): the stored rows never change.
WITH compared AS (
    SELECT 'forecast' AS dataset, f.purpose,
           CASE WHEN t.valid_time IS NULL
                THEN num_nonnulls(f.temperature_2m, f.apparent_temperature,
                                  f.relative_humidity_2m, f.cloud_cover,
                                  f.shortwave_radiation, f.wind_speed_10m) > 0
                ELSE (f.temperature_2m, f.apparent_temperature, f.relative_humidity_2m,
                      f.cloud_cover, f.shortwave_radiation, f.wind_speed_10m)
                     IS DISTINCT FROM
                     (t.temperature_2m, t.apparent_temperature, t.relative_humidity_2m,
                      t.cloud_cover, t.shortwave_radiation, t.wind_speed_10m)
           END AS differs
    FROM weather_forecast_fetches f
    JOIN weather_sites s USING (site_id)
    LEFT JOIN weather_forecasts t USING (model, site_id, offset_days, valid_time)
    WHERE s.region_id = :region_id AND f.model = :fc_model
    UNION ALL
    SELECT 'observation', f.purpose,
           CASE WHEN t.valid_time IS NULL
                THEN num_nonnulls(f.temperature_2m, f.apparent_temperature,
                                  f.relative_humidity_2m, f.cloud_cover,
                                  f.shortwave_radiation, f.wind_speed_10m) > 0
                ELSE (f.temperature_2m, f.apparent_temperature, f.relative_humidity_2m,
                      f.cloud_cover, f.shortwave_radiation, f.wind_speed_10m)
                     IS DISTINCT FROM
                     (t.temperature_2m, t.apparent_temperature, t.relative_humidity_2m,
                      t.cloud_cover, t.shortwave_radiation, t.wind_speed_10m)
           END
    FROM weather_observation_fetches f
    JOIN weather_sites s USING (site_id)
    LEFT JOIN weather_observations t USING (model, site_id, valid_time)
    WHERE s.region_id = :region_id AND f.model = :obs_model
)
SELECT dataset, purpose, count(*) AS n_fetched, count(*) FILTER (WHERE differs) AS n_differing
FROM compared
GROUP BY dataset, purpose
HAVING count(*) FILTER (WHERE differs) > 0
ORDER BY dataset, purpose;
