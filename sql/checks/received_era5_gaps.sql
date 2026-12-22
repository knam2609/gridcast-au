-- M7: ERA5 hours missing from the as-received layer, per site, from the layer's first hour
-- to the latest hour stored for any site of the region (ERA5 arrives about 5 days late, so
-- the window ends where the data ends), collapsed into contiguous gaps. Only complete hours
-- are stored (every variable), so a missing hour is a missing row.
WITH sites AS (
    SELECT site_id FROM weather_sites WHERE region_id = :region_id
),
bounds AS (
    SELECT CAST(:layer_first_hour AS timestamptz) AS first_hour,
           (SELECT max(o.valid_time) FROM weather_observations o
             WHERE o.model = :obs_model AND o.site_id IN (SELECT site_id FROM sites)) AS last_hour
),
expected AS (
    SELECT s.site_id, generate_series(b.first_hour, b.last_hour, interval '1 hour') AS valid_time
    FROM sites s
    CROSS JOIN bounds b
    WHERE b.last_hour >= b.first_hour
),
missing AS (
    SELECT e.site_id, e.valid_time
    FROM expected e
    LEFT JOIN weather_observations o
           ON o.model = :obs_model AND o.site_id = e.site_id AND o.valid_time = e.valid_time
    WHERE o.valid_time IS NULL
),
islands AS (
    SELECT site_id,
           valid_time,
           valid_time - (row_number() OVER (PARTITION BY site_id ORDER BY valid_time))
                        * interval '1 hour' AS grp
    FROM missing
)
SELECT site_id,
       min(valid_time) AS gap_first_hour,
       max(valid_time) AS gap_last_hour,
       count(*)        AS n_missing
FROM islands
GROUP BY site_id, grp
ORDER BY site_id, gap_first_hour;
