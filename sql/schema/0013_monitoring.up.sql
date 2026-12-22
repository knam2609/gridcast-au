-- 0013_monitoring: the alarms and the daily metrics (docs/plans/m7_plan.md §2.5; step 5b).
--
--   * `monitor_days`: one row per NEM day, metric and subject (a detector, a drift input),
--     with the limits it was held against. Written once, never changed.
--   * `monitor_alarms`: one row per alarm, from its opening to its closing. While an alarm of a
--     kind and subject is open, no second one opens. A row is never deleted, and an update may
--     only fill in what was still empty: its closing and when the host watcher notified each.

CREATE TABLE monitor_days (
    region_id   text NOT NULL REFERENCES regions (region_id),
    day         date NOT NULL,                     -- the window's last NEM day
    metric      text NOT NULL CHECK (metric IN ('accuracy', 'coverage', 'alert_rate', 'drift')),
    subject     text NOT NULL DEFAULT '',          -- detector or input; '' for the forecasts
    value       double precision NOT NULL CHECK (value >= 0 AND value < 'Infinity'::float8),
    n           bigint CHECK (n > 0),              -- pairs or scored intervals pooled
    lower_limit double precision,
    upper_limit double precision NOT NULL,
    breached    boolean NOT NULL,
    git_sha     text NOT NULL,
    computed_at timestamptz NOT NULL,
    PRIMARY KEY (region_id, metric, subject, day),
    CONSTRAINT monitor_days_breached_chk CHECK (
        breached = (value > upper_limit OR (lower_limit IS NOT NULL AND value < lower_limit))
    )
);
CREATE TRIGGER monitor_days_layer_trg BEFORE UPDATE OR DELETE ON monitor_days
    FOR EACH ROW EXECUTE FUNCTION refuse_layer_change();

CREATE TABLE monitor_alarms (
    alarm_id           bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    region_id          text NOT NULL REFERENCES regions (region_id),
    kind               text NOT NULL CHECK (kind IN (
                           'dispatch_stale', 'weather_stale', 'weather_revised', 'issue_late',
                           'cycle_failed', 'retrain_overdue', 'retrain_failed', 'disk_low',
                           'worker_silent', 'accuracy', 'coverage', 'alert_rate', 'drift')),
    subject            text NOT NULL DEFAULT '',
    opened_at          timestamptz NOT NULL,
    closed_at          timestamptz,
    detail             jsonb NOT NULL,             -- what was found when it opened
    closing            jsonb,                      -- what was found when it closed
    notify             boolean NOT NULL,           -- drift is shown, never notified
    notified_open_at   timestamptz,
    notified_closed_at timestamptz,
    CONSTRAINT monitor_alarms_closing_chk CHECK ((closed_at IS NULL) = (closing IS NULL)),
    CONSTRAINT monitor_alarms_order_chk CHECK (closed_at >= opened_at),
    CONSTRAINT monitor_alarms_notified_chk CHECK (
        notify OR (notified_open_at IS NULL AND notified_closed_at IS NULL)
    )
);
CREATE UNIQUE INDEX monitor_alarms_open_idx
    ON monitor_alarms (region_id, kind, subject) WHERE closed_at IS NULL;
CREATE INDEX monitor_alarms_opened_idx ON monitor_alarms (region_id, opened_at DESC);

CREATE FUNCTION refuse_alarm_rewrite() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP = 'UPDATE'
       AND (NEW.alarm_id, NEW.region_id, NEW.kind, NEW.subject, NEW.opened_at, NEW.detail,
            NEW.notify)
           IS NOT DISTINCT FROM
           (OLD.alarm_id, OLD.region_id, OLD.kind, OLD.subject, OLD.opened_at, OLD.detail,
            OLD.notify)
       AND (OLD.closed_at IS NULL
            OR (NEW.closed_at, NEW.closing) IS NOT DISTINCT FROM (OLD.closed_at, OLD.closing))
       AND (OLD.notified_open_at IS NULL OR NEW.notified_open_at = OLD.notified_open_at)
       AND (OLD.notified_closed_at IS NULL OR NEW.notified_closed_at = OLD.notified_closed_at)
    THEN
        RETURN NEW;
    END IF;
    -- (no format placeholders: the migration runner's driver would read them as its own)
    RAISE EXCEPTION USING
        MESSAGE = TG_OP || ' on monitor_alarms refused: a recorded alarm is never rewritten',
        HINT = 'only an empty closing or notification time may be filled in';
END
$$;
CREATE TRIGGER monitor_alarms_rewrite_trg BEFORE UPDATE OR DELETE ON monitor_alarms
    FOR EACH ROW EXECUTE FUNCTION refuse_alarm_rewrite();
