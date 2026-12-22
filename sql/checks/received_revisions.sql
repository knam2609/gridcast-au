-- M7: the as-received market and supply rows against MMSDM's official rows (plan §2.2), per
-- column, over the intervals of the official months loaded so far. An interval present on
-- one side only counts under '<only received>' or '<only official>'. Reported (warn): a
-- revision is a finding about the source, never a reason to change a stored row.
WITH months AS (
    SELECT min(interval_end) AS first_end, max(interval_end) AS last_end
    FROM market_official
    WHERE region_id = :region_id
),
market AS (
    SELECT r.interval_end AS r_end, o.interval_end AS o_end,
           r.total_demand_mw AS r_demand, o.total_demand_mw AS o_demand,
           r.rrp_aud_mwh AS r_rrp, o.rrp_aud_mwh AS o_rrp,
           r.net_interchange_mw AS r_ni, o.net_interchange_mw AS o_ni,
           r.available_generation_mw AS r_avail, o.available_generation_mw AS o_avail,
           r.apc_flag_bits AS r_apc, o.apc_flag_bits AS o_apc,
           r.market_suspended_flag AS r_susp, o.market_suspended_flag AS o_susp,
           r.price_status AS r_status, o.price_status AS o_status
    FROM (SELECT * FROM market_intervals
           WHERE region_id = :region_id
             AND interval_end BETWEEN (SELECT first_end FROM months)
                                  AND (SELECT last_end FROM months)) r
    FULL JOIN (SELECT * FROM market_official WHERE region_id = :region_id) o
           ON o.interval_end = r.interval_end
),
generation AS (
    SELECT r.kind AS r_kind, o.kind AS o_kind,
           r.cleared_mw AS r_cleared, o.cleared_mw AS o_cleared,
           r.uigf_mw AS r_uigf, o.uigf_mw AS o_uigf,
           r.available_mw AS r_avail, o.available_mw AS o_avail,
           r.load_mw AS r_load, o.load_mw AS o_load
    FROM (SELECT * FROM generation_intervals
           WHERE region_id = :region_id
             AND interval_end BETWEEN (SELECT first_end FROM months)
                                  AND (SELECT last_end FROM months)) r
    FULL JOIN (SELECT * FROM generation_official WHERE region_id = :region_id) o
           ON o.interval_end = r.interval_end AND o.kind = r.kind
),
counts AS (
    SELECT 'market' AS dataset, v.col, count(*) FILTER (WHERE v.differs) AS n_differing
    FROM market m
    CROSS JOIN LATERAL (VALUES
        ('<only received>', m.o_end IS NULL),
        ('<only official>', m.r_end IS NULL),
        ('total_demand_mw', m.r_end IS NOT NULL AND m.o_end IS NOT NULL
                            AND m.r_demand IS DISTINCT FROM m.o_demand),
        ('rrp_aud_mwh', m.r_end IS NOT NULL AND m.o_end IS NOT NULL
                        AND m.r_rrp IS DISTINCT FROM m.o_rrp),
        ('net_interchange_mw', m.r_end IS NOT NULL AND m.o_end IS NOT NULL
                               AND m.r_ni IS DISTINCT FROM m.o_ni),
        ('available_generation_mw', m.r_end IS NOT NULL AND m.o_end IS NOT NULL
                                    AND m.r_avail IS DISTINCT FROM m.o_avail),
        ('apc_flag_bits', m.r_end IS NOT NULL AND m.o_end IS NOT NULL
                          AND m.r_apc IS DISTINCT FROM m.o_apc),
        ('market_suspended_flag', m.r_end IS NOT NULL AND m.o_end IS NOT NULL
                                  AND m.r_susp IS DISTINCT FROM m.o_susp),
        ('price_status', m.r_end IS NOT NULL AND m.o_end IS NOT NULL
                         AND m.r_status IS DISTINCT FROM m.o_status)
    ) AS v (col, differs)
    GROUP BY v.col
    UNION ALL
    SELECT 'generation', v.col, count(*) FILTER (WHERE v.differs)
    FROM generation g
    CROSS JOIN LATERAL (VALUES
        ('<only received>', g.o_kind IS NULL),
        ('<only official>', g.r_kind IS NULL),
        ('cleared_mw', g.r_kind IS NOT NULL AND g.o_kind IS NOT NULL
                       AND g.r_cleared IS DISTINCT FROM g.o_cleared),
        ('uigf_mw', g.r_kind IS NOT NULL AND g.o_kind IS NOT NULL
                    AND g.r_uigf IS DISTINCT FROM g.o_uigf),
        ('available_mw', g.r_kind IS NOT NULL AND g.o_kind IS NOT NULL
                         AND g.r_avail IS DISTINCT FROM g.o_avail),
        ('load_mw', g.r_kind IS NOT NULL AND g.o_kind IS NOT NULL
                    AND g.r_load IS DISTINCT FROM g.o_load)
    ) AS v (col, differs)
    GROUP BY v.col
)
SELECT dataset, col AS column_name, n_differing
FROM counts
WHERE n_differing > 0
ORDER BY dataset, column_name;
