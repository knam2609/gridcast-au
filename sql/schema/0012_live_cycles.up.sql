-- 0012_live_cycles: what the live cycles publish (docs/plans/m7_plan.md §2.1, §2.2; step 4c).
--
-- The post split (issue times from live.start, 1 Oct 2026) is served beside dev and holdout:
--   * `forecasts` (LightGBM C and the two price baselines) and `forecast_intervals` (CQR,
--     rearranged) hold its rows under the post runs: model_runs rows whose
--     config ->> 'evaluation_set' is 'post', made once by `gridcast live-backfill`;
--   * `post_quantiles` holds the six sorted QR quantiles each cycle computed and whether the
--     pair was served (v2's band reads the outer two; the CQR stream read each level's pair);
--   * `live_cycles` records every published issue time: the retrain that served it, what it
--     read, the rows it wrote, the CQR selections it made and whether the states were saved;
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

-- 3. One row per published issue time.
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

-- 4. Rows of the post runs in the serving tables are never changed either.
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
