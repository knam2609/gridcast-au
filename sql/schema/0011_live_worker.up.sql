-- M7 step 4a: the live worker's ticks (docs/plans/m7_plan.md §2.1; §1, "Decided in step 4").
-- One row per tick of the worker (every 5 minutes): its mode, its commit and each step's
-- outcome. In feeds-only mode (before go-live) these rows are the worker's heartbeat; the
-- cycles get their own records with the cycle code (migration 0012). Rows are only added.

CREATE TABLE live_ticks (
    tick_id     bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    mode        text NOT NULL CHECK (mode IN ('feeds', 'full')),
    git_sha     text,
    started_at  timestamptz NOT NULL,
    finished_at timestamptz NOT NULL,
    ok          boolean NOT NULL,                  -- every step succeeded
    steps       jsonb NOT NULL,                    -- [{name, ok, seconds, detail, error}]
    CONSTRAINT live_ticks_order_chk CHECK (started_at <= finished_at)
);
CREATE INDEX live_ticks_started_idx ON live_ticks (started_at DESC);

CREATE TRIGGER live_ticks_layer_trg
    BEFORE UPDATE OR DELETE ON live_ticks
    FOR EACH ROW EXECUTE FUNCTION refuse_layer_change();
