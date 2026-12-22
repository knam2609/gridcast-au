-- 0012_live_cycles: what the live cycles publish (docs/plans/m7_plan.md §2.1, §2.2; step 4c).
--
-- The post split (issue times from live.start, 1 Oct 2026) is served beside dev and holdout:
--   * `forecasts` (LightGBM C and the two price baselines) and `forecast_intervals` (CQR,
--     rearranged) hold its rows under the post runs: model_runs rows whose
--     config ->> 'evaluation_set' is 'post', made once by `gridcast live-backfill`;
--   * `post_quantiles` holds the six sorted QR quantiles each cycle computed and whether the
--     pair was served (v2's band reads the outer two; the CQR stream read each level's pair);
--   * `post_anomaly_intervals` holds, per 5-minute interval of P, what the frozen v2 detectors
--     gave it at the cycle that first scored it (the cycle's issue time is its interval end,
--     rounded up to the half hour): each detector's score, p-value, window size and tier;
--   * `anomalies` holds the post run's v2 events, each published by the first cycle at which
--     it can no longer grow (closed: an alert-free 30 minutes after its last alert scored);
--   * `live_cycles` records every published issue time: the retrain that served it, what it
--     read, the rows it wrote, the CQR selections it made, whether the states were saved, and
--     the v2 intervals and events it published;
--   * `publications` and `anomalies` accept the split 'post'.
-- A published post row is never changed: UPDATE and DELETE are refused on all of them.

-- 1. The split.
ALTER TABLE publications DROP CONSTRAINT publications_split_check;
ALTER TABLE publications ADD CONSTRAINT publications_split_check
    CHECK (split IN ('dev', 'holdout', 'post'));
ALTER TABLE anomalies DROP CONSTRAINT anomalies_split_check;
ALTER TABLE anomalies ADD CONSTRAINT anomalies_split_check
    CHECK (split IN ('dev', 'holdout', 'post'));

-- 2. The QR quantiles of each cycle, sorted per pair (as M3 stored them).
CREATE TABLE post_quantiles (
    run_id     bigint NOT NULL REFERENCES model_runs (run_id) ON DELETE CASCADE,
    region_id  text NOT NULL REFERENCES regions (region_id),
    issue_time timestamptz NOT NULL,
    target_end timestamptz NOT NULL,
    horizon    smallint NOT NULL CHECK (horizon >= 1),
    q025       real NOT NULL,
    q100       real NOT NULL,
    q250       real NOT NULL,
    q750       real NOT NULL,
    q900       real NOT NULL,
    q975       real NOT NULL,
    -- C and M2's three demand baselines exist for the pair: CQR's mask, and (with the actual)
    -- the pairs v2's band reads.
    served     boolean NOT NULL,
    PRIMARY KEY (run_id, issue_time, target_end),
    CONSTRAINT post_quantiles_future_chk CHECK (target_end > issue_time),
    CONSTRAINT post_quantiles_sorted_chk CHECK (
        q025 <= q100 AND q100 <= q250 AND q250 <= q750 AND q750 <= q900 AND q900 <= q975
    ),
    -- As forecast_intervals: with the chain above, a NaN anywhere forces q975 = NaN.
    CONSTRAINT post_quantiles_finite_chk CHECK (
        q025 > '-Infinity'::real AND q975 < 'Infinity'::real
    )
);

-- 3. The v2 detectors' output of every interval of P, as the cycle that scored it computed it.
--    Long form, one row per detector: the six calibrated detectors of recipe v2 and the two
--    price lines (whose score and p are always NaN, window -1). NaN, not NULL, marks a missing
--    score or p-value (binary COPY carries fixed-width fields only), and -1 a missing window.
CREATE TABLE post_anomaly_intervals (
    run_id       bigint NOT NULL REFERENCES model_runs (run_id) ON DELETE CASCADE,
    region_id    text NOT NULL REFERENCES regions (region_id),
    issue_time   timestamptz NOT NULL,
    interval_end timestamptz NOT NULL,
    detector     text NOT NULL CHECK (detector IN (
                     'demand_level', 'demand_residual_short', 'demand_residual_dayahead',
                     'price_level', 'price_volatility', 'robust_distance',
                     'price_line_300', 'price_line_5000')),
    score        double precision NOT NULL,
    p            double precision NOT NULL,
    n_window     integer NOT NULL,
    tier         smallint NOT NULL CHECK (tier IN (0, 1, 2)),
    PRIMARY KEY (run_id, interval_end, detector),
    CONSTRAINT post_anomaly_intervals_cycle_chk CHECK (
        interval_end > issue_time - INTERVAL '30 minutes' AND interval_end <= issue_time
    ),
    CONSTRAINT post_anomaly_intervals_grid_chk CHECK (
        date_bin(INTERVAL '5 minutes', interval_end, TIMESTAMPTZ '2000-01-01 00:00+00')
            = interval_end
    ),
    -- Postgres orders NaN above every number and equal to itself.
    CONSTRAINT post_anomaly_intervals_p_chk CHECK (
        p = 'NaN'::float8 OR (p > 0 AND p <= 1)
    ),
    CONSTRAINT post_anomaly_intervals_window_chk CHECK (
        (p = 'NaN'::float8) = (n_window = -1) AND n_window >= -1
    ),
    CONSTRAINT post_anomaly_intervals_lines_chk CHECK (
        detector NOT IN ('price_line_300', 'price_line_5000')
        OR (score = 'NaN'::float8 AND p = 'NaN'::float8)
    )
);
CREATE INDEX post_anomaly_intervals_lookup_idx
    ON post_anomaly_intervals (region_id, detector, interval_end);

-- 4. One row per published issue time.
CREATE TABLE live_cycles (
    cycle_id    bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    region_id   text NOT NULL REFERENCES regions (region_id),
    issue_time  timestamptz NOT NULL,
    kind        text NOT NULL CHECK (kind IN ('backfill', 'live')),
    retrain     date NOT NULL,             -- the live retrain that served it
    market_last timestamptz NOT NULL,      -- the newest stored interval the cycle read
    inputs      jsonb NOT NULL,            -- the weather it read (newest runs, rules)
    rows        jsonb NOT NULL,            -- product -> {run_id, rows}
    cqr         jsonb NOT NULL,            -- {selections, state_saved}
    anomalies   jsonb NOT NULL,            -- {intervals, events, run}: v2's rows of the cycle
    checks      jsonb NOT NULL,            -- the read-back, timings
    git_sha     text NOT NULL,
    started_at  timestamptz NOT NULL,
    finished_at timestamptz NOT NULL,
    UNIQUE (region_id, issue_time),
    CONSTRAINT live_cycles_order_chk CHECK (started_at <= finished_at),
    CONSTRAINT live_cycles_read_chk CHECK (market_last >= issue_time)
);

CREATE TRIGGER live_cycles_layer_trg BEFORE UPDATE OR DELETE ON live_cycles
    FOR EACH ROW EXECUTE FUNCTION refuse_layer_change();
CREATE TRIGGER post_quantiles_layer_trg BEFORE UPDATE OR DELETE ON post_quantiles
    FOR EACH ROW EXECUTE FUNCTION refuse_layer_change();
CREATE TRIGGER post_anomaly_intervals_layer_trg BEFORE UPDATE OR DELETE ON post_anomaly_intervals
    FOR EACH ROW EXECUTE FUNCTION refuse_layer_change();

-- 5. Rows of the post runs in the serving tables are never changed either.
CREATE FUNCTION refuse_post_change() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    IF EXISTS (
        SELECT 1 FROM model_runs
        WHERE run_id = OLD.run_id AND config ->> 'evaluation_set' = 'post'
    ) THEN
        -- (no format placeholders: the migration runner's driver would read them as its own)
        RAISE EXCEPTION USING
            MESSAGE = TG_OP || ' on ' || TG_TABLE_NAME
                      || ' refused: published post rows are never changed',
            HINT = 'docs/plans/m7_plan.md §2.1: a cycle publishes once';
    END IF;
    IF TG_OP = 'DELETE' THEN
        RETURN OLD;
    END IF;
    RETURN NEW;
END
$$;

CREATE TRIGGER forecasts_post_trg BEFORE UPDATE OR DELETE ON forecasts
    FOR EACH ROW EXECUTE FUNCTION refuse_post_change();
CREATE TRIGGER forecast_intervals_post_trg BEFORE UPDATE OR DELETE ON forecast_intervals
    FOR EACH ROW EXECUTE FUNCTION refuse_post_change();
CREATE TRIGGER anomalies_post_trg BEFORE UPDATE OR DELETE ON anomalies
    FOR EACH ROW EXECUTE FUNCTION refuse_post_change();
-- A cascade from model_runs would run after the run's row is gone (and pass the checks
-- above), so a post run itself cannot be deleted.
CREATE TRIGGER model_runs_post_trg BEFORE DELETE ON model_runs
    FOR EACH ROW EXECUTE FUNCTION refuse_post_change();
