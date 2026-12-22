-- M7: GFS runs of the as-received layer, from the split run to the latest stored one, that
-- are missing or incomplete: fewer stored keys than sites x offsets x hours per run. Keys
-- whose every value is missing are never stored, so a run with an archive gap shows here.
WITH expected AS (
    SELECT (SELECT count(*) FROM weather_sites WHERE region_id = :region_id)
           * cardinality(CAST(:fc_offsets AS int[]))
           * CAST(:run_every_hours AS int) AS n_keys
),
runs AS (
    SELECT generate_series(
               CAST(:gfs_split AS timestamptz),
               (SELECT max(run_init) FROM weather_forecasts WHERE model = :fc_model),
               make_interval(hours => CAST(:run_every_hours AS int))
           ) AS run_init
),
stored AS (
    SELECT f.run_init, count(*) AS n_keys, string_agg(DISTINCT f.availability_rule, ',') AS rules
    FROM weather_forecasts f
    JOIN weather_sites s USING (site_id)
    WHERE s.region_id = :region_id
      AND f.model = :fc_model
      AND f.run_init >= CAST(:gfs_split AS timestamptz)
    GROUP BY f.run_init
)
SELECT r.run_init,
       coalesce(s.n_keys, 0)                AS n_keys,
       e.n_keys                             AS expected_keys,
       e.n_keys - coalesce(s.n_keys, 0)     AS n_missing,
       s.rules
FROM runs r
CROSS JOIN expected e
LEFT JOIN stored s USING (run_init)
WHERE coalesce(s.n_keys, 0) <> e.n_keys
ORDER BY r.run_init;
