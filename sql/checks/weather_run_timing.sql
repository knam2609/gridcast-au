-- Forecast rows whose run time or availability time disagrees with their rule. Guards the
-- leakage-critical timestamps.
--   run_init = floor(valid_time - offset_days x 24 h) to the run cadence (from 00:00 UTC);
--   availability_rule (M7, migrations 0010 and 0014):
--     fixed_6h      (M2)            available_at = run_init + the M2 publication delay
--     fixed_8h      (M7 backfill)   available_at = run_init + the backfill delay
--     meta_30min_9h (M7 live)       available_at >= run_init + the live minimum delay, and
--                                   >= the wait after every GFS domain listed the run, when
--                                   each did (a run whose listing was missed is stored later,
--                                   after a later run's listing; not checked here)
--     meta_30min    (M7 live, until 28 Dec 2026)  the same with a minimum of 6 h
WITH expected AS (
    SELECT f.site_id, f.offset_days, f.valid_time, f.run_init, f.available_at,
           f.availability_rule,
           date_bin(
               make_interval(hours => CAST(:run_every_hours AS int)),
               f.valid_time - make_interval(hours => 24 * f.offset_days),
               TIMESTAMPTZ '2000-01-01 00:00+00'
           ) AS expected_run_init
    FROM weather_forecasts f
    JOIN weather_sites s USING (site_id)
    WHERE s.region_id = :region_id
      AND f.model = :fc_model
      AND f.valid_time BETWEEN CAST(:weather_first_hour AS timestamptz)
                           AND CAST(:weather_last_hour AS timestamptz)
),
listed AS (
    SELECT run_init, max(first_listed_at) AS listed_at, count(*) AS n_domains
    FROM gfs_run_listings
    WHERE domain = ANY(CAST(:gfs_domains AS text[]))
    GROUP BY run_init
),
judged AS (
    SELECT e.*,
           CASE e.availability_rule
               WHEN 'fixed_6h' THEN e.expected_run_init
                   + make_interval(secs => CAST(:publication_delay_seconds AS float8))
               WHEN 'fixed_8h' THEN e.expected_run_init
                   + make_interval(secs => CAST(:backfill_delay_seconds AS float8))
           END AS expected_available_at,
           CASE WHEN e.availability_rule IN ('meta_30min', 'meta_30min_9h') THEN greatest(
               e.expected_run_init
                   + CASE e.availability_rule
                         WHEN 'meta_30min' THEN interval '6 hours'
                         ELSE make_interval(secs => CAST(:live_min_delay_seconds AS float8))
                     END,
               CASE WHEN l.n_domains = cardinality(CAST(:gfs_domains AS text[]))
                    THEN l.listed_at + make_interval(mins => CAST(:live_wait_minutes AS int))
               END
           ) END AS earliest_available_at
    FROM expected e
    LEFT JOIN listed l ON l.run_init = e.run_init
)
SELECT site_id, offset_days, valid_time, run_init, available_at, availability_rule,
       expected_run_init, expected_available_at, earliest_available_at
FROM judged
WHERE run_init <> expected_run_init
   OR (availability_rule IN ('fixed_6h', 'fixed_8h') AND available_at <> expected_available_at)
   OR (availability_rule IN ('meta_30min', 'meta_30min_9h')
       AND available_at < earliest_available_at)
   OR availability_rule NOT IN ('fixed_6h', 'fixed_8h', 'meta_30min', 'meta_30min_9h')
ORDER BY valid_time, site_id, offset_days;
