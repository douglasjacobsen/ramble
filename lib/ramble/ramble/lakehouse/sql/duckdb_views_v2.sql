-- ramble/lakehouse/sql/duckdb_views_v2.sql  (parameterized by ${LAKEHOUSE_ROOT})
-- Canonical 7-table deduplicated views + 6 derived analytical views (RFC 002 Section 6.3).

-- ============================================================================
-- 1. Raw Append-Only Parquet Backing Views
-- ============================================================================
CREATE OR REPLACE VIEW raw_campaigns AS
SELECT * FROM read_parquet(
    '${LAKEHOUSE_ROOT}/tables/v2/campaigns/**/*.parquet',
    hive_partitioning = true, union_by_name = true
);

CREATE OR REPLACE VIEW raw_runs AS
SELECT * FROM read_parquet(
    '${LAKEHOUSE_ROOT}/tables/v2/runs/**/*.parquet',
    hive_partitioning = true, union_by_name = true
);

CREATE OR REPLACE VIEW raw_attempts AS
SELECT * FROM read_parquet(
    '${LAKEHOUSE_ROOT}/tables/v2/attempts/**/*.parquet',
    hive_partitioning = true, union_by_name = true
);

CREATE OR REPLACE VIEW raw_metrics_summary AS
SELECT * FROM read_parquet(
    '${LAKEHOUSE_ROOT}/tables/v2/metrics_summary/**/*.parquet',
    hive_partitioning = true, union_by_name = true
);

CREATE OR REPLACE VIEW raw_metrics_timeseries AS
SELECT * FROM read_parquet(
    '${LAKEHOUSE_ROOT}/tables/v2/metrics_timeseries/**/*.parquet',
    hive_partitioning = true, union_by_name = true
);

CREATE OR REPLACE VIEW raw_assertions AS
SELECT * FROM read_parquet(
    '${LAKEHOUSE_ROOT}/tables/v2/assertions/**/*.parquet',
    hive_partitioning = true, union_by_name = true
);

CREATE OR REPLACE VIEW raw_artifacts AS
SELECT * FROM read_parquet(
    '${LAKEHOUSE_ROOT}/tables/v2/artifacts/**/*.parquet',
    hive_partitioning = true, union_by_name = true
);

-- ============================================================================
-- 2. Canonical Deduplicated Table Views (Primary Public Query Surface)
-- ============================================================================
CREATE OR REPLACE VIEW campaigns AS
SELECT * EXCLUDE (_rn)
FROM (
    SELECT *, ROW_NUMBER() OVER (PARTITION BY campaign_id ORDER BY updated_at DESC) AS _rn
    FROM raw_campaigns
)
WHERE _rn = 1;

CREATE OR REPLACE VIEW runs AS
SELECT * EXCLUDE (_rn)
FROM (
    SELECT *, ROW_NUMBER() OVER (PARTITION BY campaign_id, run_id ORDER BY updated_at DESC, attempts DESC) AS _rn
    FROM raw_runs
)
WHERE _rn = 1;

CREATE OR REPLACE VIEW attempts AS
SELECT * EXCLUDE (_rn)
FROM (
    SELECT *, ROW_NUMBER() OVER (PARTITION BY campaign_id, run_id, attempt ORDER BY updated_at DESC) AS _rn
    FROM raw_attempts
)
WHERE _rn = 1;

CREATE OR REPLACE VIEW metrics_summary AS
SELECT * EXCLUDE (_rn)
FROM (
    SELECT *,
           ROW_NUMBER() OVER (
               PARTITION BY campaign_id, run_id, COALESCE(attempt, -1), metric_name, COALESCE(fom_context, ''), context, source
               ORDER BY recorded_at DESC
           ) AS _rn
    FROM raw_metrics_summary
)
WHERE _rn = 1;

CREATE OR REPLACE VIEW metrics_timeseries AS
SELECT
    schema_version, campaign_id, run_id, attempt, step, timestamp, wall_rel_sec,
    metric_name, value, unit, context, source, scope, entity_id
FROM raw_metrics_timeseries;

CREATE OR REPLACE VIEW assertions AS
SELECT * EXCLUDE (_rn)
FROM (
    SELECT *,
           ROW_NUMBER() OVER (
               PARTITION BY campaign_id, COALESCE(run_id, '__campaign__'), assertion_name
               ORDER BY evaluated_at DESC
           ) AS _rn
    FROM raw_assertions
)
WHERE _rn = 1;

CREATE OR REPLACE VIEW artifacts AS
SELECT * EXCLUDE (_rn)
FROM (
    SELECT *, ROW_NUMBER() OVER (PARTITION BY campaign_id, artifact_id ORDER BY updated_at DESC) AS _rn
    FROM raw_artifacts
)
WHERE _rn = 1;

-- ============================================================================
-- 3. Derived Analytical Views (Canonical Views)
-- ============================================================================

CREATE OR REPLACE VIEW v_active_runs AS
SELECT *
FROM runs
WHERE COALESCE(status, '') <> 'CANCELED';

CREATE OR REPLACE VIEW v_timeseries_stitched AS
SELECT * EXCLUDE (_rn)
FROM (
    SELECT
        t.*,
        ROW_NUMBER() OVER (
            PARTITION BY t.campaign_id, t.run_id, t.metric_name, t.scope,
                         COALESCE(t.entity_id, ''), COALESCE(t.step, -1),
                         CASE WHEN t.step IS NULL THEN t.timestamp ELSE TIMESTAMPTZ '1970-01-01 00:00:00+00' END
            ORDER BY t.attempt DESC, t.timestamp DESC
        ) AS _rn
    FROM metrics_timeseries t
)
WHERE _rn = 1
ORDER BY campaign_id, run_id, metric_name, step NULLS LAST, timestamp;

CREATE OR REPLACE VIEW v_latest_attempts AS
SELECT
    r.campaign_id,
    r.run_id,
    r.workload,
    r.system,
    r.status AS run_status,
    a.attempt AS latest_attempt,
    a.status AS attempt_status,
    a.scheduler_job_id,
    a.scheduler_backend,
    a.nodes,
    a.excluded_nodes,
    a.exit_code,
    a.fault_class,
    a.fault_detail,
    a.checkpoint_ref,
    a.start_ts AS attempt_start_ts,
    a.end_ts AS attempt_end_ts,
    a.wall_sec AS attempt_wall_sec
FROM runs r
LEFT JOIN (
    SELECT * EXCLUDE (_rn)
    FROM (
        SELECT *, ROW_NUMBER() OVER (PARTITION BY campaign_id, run_id ORDER BY attempt DESC) AS _rn
        FROM attempts
    )
    WHERE _rn = 1
) a USING (campaign_id, run_id);

CREATE OR REPLACE VIEW v_runs_wide AS
WITH att_agg AS (
    SELECT
        campaign_id,
        run_id,
        MAX(attempt) AS max_attempt,
        LIST(fault_class ORDER BY attempt) FILTER (WHERE fault_class IS NOT NULL) AS fault_history,
        ARG_MAX(fault_class, attempt) AS last_fault_class,
        ARG_MAX(scheduler_job_id, attempt) AS last_scheduler_job_id,
        SUM(COALESCE(queue_wait_sec, 0.0)) AS total_queue_wait_sec
    FROM attempts
    GROUP BY campaign_id, run_id
),
asrt_agg AS (
    SELECT
        campaign_id,
        run_id,
        COUNT(*) FILTER (WHERE status = 'PASS') AS pass_count,
        COUNT(*) FILTER (WHERE status = 'WARN') AS warn_count,
        COUNT(*) FILTER (WHERE status = 'FAIL') AS fail_count
    FROM assertions
    WHERE scope = 'run'
    GROUP BY campaign_id, run_id
),
met_dedup AS (
    SELECT
        campaign_id,
        run_id,
        CASE
            WHEN fom_context IS NOT NULL AND fom_context <> ''
            THEN fom_context || '.' || metric_name
            ELSE metric_name
        END AS metric_key,
        ARG_MAX(value, recorded_at) AS latest_value
    FROM metrics_summary
    WHERE value IS NOT NULL
    GROUP BY campaign_id, run_id, metric_key
),
met_agg AS (
    SELECT
        campaign_id,
        run_id,
        MAP_FROM_ENTRIES(
            LIST(STRUCT_PACK(k := metric_key, v := latest_value) ORDER BY metric_key)
                FILTER (WHERE latest_value IS NOT NULL)
        ) AS metrics_map
    FROM met_dedup
    GROUP BY campaign_id, run_id
),
ckpt_agg AS (
    SELECT
        campaign_id,
        run_id,
        COUNT(*) FILTER (WHERE role = 'checkpoint' AND status = 'ACTIVE') AS active_checkpoints,
        ARG_MAX(uri, created_at) FILTER (WHERE role = 'checkpoint' AND status = 'ACTIVE') AS latest_checkpoint_uri
    FROM artifacts
    GROUP BY campaign_id, run_id
)
SELECT
    r.*,
    CAST(r.params AS JSON) AS params_json,
    m.metrics_map,
    a.fault_history,
    a.last_fault_class,
    a.last_scheduler_job_id,
    a.total_queue_wait_sec,
    COALESCE(s.pass_count, 0) AS pass_count,
    COALESCE(s.warn_count, 0) AS warn_count,
    COALESCE(s.fail_count, 0) AS fail_count,
    COALESCE(k.active_checkpoints, 0) AS active_checkpoints,
    k.latest_checkpoint_uri
FROM runs r
LEFT JOIN met_agg  m USING (campaign_id, run_id)
LEFT JOIN att_agg  a USING (campaign_id, run_id)
LEFT JOIN asrt_agg s USING (campaign_id, run_id)
LEFT JOIN ckpt_agg k USING (campaign_id, run_id);

CREATE OR REPLACE VIEW v_artifacts_active AS
SELECT * FROM artifacts WHERE status = 'ACTIVE';

CREATE OR REPLACE VIEW v_baseline_metrics AS
SELECT
    c.campaign_id,
    c.name AS campaign_name,
    c.git_sha,
    c.tags AS campaign_tags,
    r.run_id,
    r.workload,
    r.application,
    r.system,
    r.env_hash,
    r.status AS run_status,
    r.params,
    r.tags AS run_tags,
    r.start_ts,
    r.end_ts,
    m.metric_name,
    m.value,
    m.unit,
    m.context,
    m.source,
    m.fom_context
FROM metrics_summary m
JOIN runs r USING (campaign_id, run_id)
JOIN campaigns c USING (campaign_id)
WHERE r.status = 'SUCCEEDED'
  AND m.value IS NOT NULL;

CREATE OR REPLACE VIEW v_v1_results_export AS
WITH asrt_v1 AS (
    SELECT
        campaign_id,
        run_id,
        COUNT(*) FILTER (WHERE status = 'FAIL') AS fail_count,
        COUNT(*) FILTER (WHERE status = 'PASS') AS pass_count
    FROM assertions
    WHERE scope = 'run'
    GROUP BY campaign_id, run_id
),
met_v1 AS (
    SELECT *
    FROM metrics_summary
    WHERE context IN ('fom', 'eval', 'train')
)
SELECT
    c.campaign_id,
    c.name AS workspace_name,
    r.run_id,
    COALESCE(r.experiment_name, r.run_id) AS experiment_name,
    r.application AS application_name,
    r.workload AS workload_name,
    r.system,
    r.env_hash,
    CASE
        WHEN r.status = 'SUCCEEDED' AND COALESCE(a.fail_count, 0) = 0 THEN 'SUCCESS'
        WHEN r.status IN ('FAILED', 'EARLY_STOPPED') OR COALESCE(a.fail_count, 0) > 0 THEN 'FAILED'
        WHEN r.status = 'CANCELED' THEN 'CANCELED'
        WHEN r.status = 'STAGING' THEN 'SETUP'
        ELSE 'UNRESOLVED'
    END AS ramble_status,
    r.attempts AS n_attempts,
    r.params AS ramble_variables_json,
    r.tags AS experiment_tags,
    r.start_ts,
    r.end_ts,
    r.wall_sec,
    COALESCE(m.fom_context, 'null') AS fom_context,
    m.metric_name AS fom_name,
    m.value AS fom_value_num,
    COALESCE(m.value_str, CAST(m.value AS VARCHAR)) AS fom_value,
    COALESCE(m.unit, '') AS fom_units,
    COALESCE(m.fom_type, 'MEASURE') AS fom_type,
    m.source AS fom_origin,
    m.context AS metric_context,
    CAST(c.ir_json AS JSON)->'v1_compat' AS v1_compat_json
FROM runs r
JOIN campaigns c USING (campaign_id)
LEFT JOIN asrt_v1 a USING (campaign_id, run_id)
LEFT JOIN met_v1  m USING (campaign_id, run_id);
