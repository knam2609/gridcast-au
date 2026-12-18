-- M7: missing 5-minute intervals of the as-received layer, from its first interval to the
-- latest stored one, in the market rows and each required supply kind (wind, solar,
-- dispatchable), collapsed into contiguous gaps.
WITH bounds AS (
    SELECT CAST(:layer_first_end AS timestamptz) AS first_end,
           (SELECT max(interval_end) FROM market_intervals WHERE region_id = :region_id)
               AS last_end
),
expected AS (
    SELECT generate_series(b.first_end, b.last_end, interval '5 minutes') AS interval_end
    FROM bounds b
    WHERE b.last_end >= b.first_end
),
missing AS (
    SELECT 'market' AS what, e.interval_end
    FROM expected e
    LEFT JOIN market_intervals m
           ON m.region_id = :region_id AND m.interval_end = e.interval_end
    WHERE m.interval_end IS NULL
    UNION ALL
    SELECT k.kind, e.interval_end
    FROM expected e
    CROSS JOIN (VALUES ('wind'), ('solar'), ('dispatchable')) AS k (kind)
    LEFT JOIN generation_intervals g
           ON g.region_id = :region_id AND g.kind = k.kind AND g.interval_end = e.interval_end
    WHERE g.interval_end IS NULL
),
islands AS (
    SELECT what,
           interval_end,
           interval_end
               - (row_number() OVER (PARTITION BY what ORDER BY interval_end)) * interval '5 minutes'
               AS grp
    FROM missing
)
SELECT what,
       min(interval_end) AS gap_first_interval_end,
       max(interval_end) AS gap_last_interval_end,
       count(*)          AS n_missing
FROM islands
GROUP BY what, grp
ORDER BY what, gap_first_interval_end;
