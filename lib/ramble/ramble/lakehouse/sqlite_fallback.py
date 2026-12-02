# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Pure-stdlib SQLite Fallback Lakehouse Catalog (`_catalog/catalog_fallback.sqlite`).

Implements ADR-15 & RFC 002 Section 6.3: mirrors all 7 canonical Lakehouse tables and
all 6 derived analytical views (`v_timeseries_stitched`, `v_latest_attempts`, `v_runs_wide`,
`v_artifacts_active`, `v_baseline_metrics`, `v_v1_results_export` with `met_v1` CTE).

Writes strictly via staging copy + atomic `os.replace()` (single-writer only; NEVER
concurrent multi-node SQLite writes).
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ramble.ir.ids import generate_ulid
from ramble.lakehouse.schemas import TABLE_COLUMNS, normalize_table_row

SQLITE_LAKEHOUSE_DDL = """\
CREATE TABLE IF NOT EXISTS raw_campaigns (
    schema_version  TEXT NOT NULL,
    campaign_id     TEXT NOT NULL,
    name            TEXT NOT NULL,
    mode            TEXT NOT NULL,
    ir_json         TEXT NOT NULL,
    state_store_uri TEXT NOT NULL,
    git_sha         TEXT,
    git_dirty       INTEGER,
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL,
    status          TEXT NOT NULL,
    tags            TEXT,
    metadata_json   TEXT
);

CREATE TABLE IF NOT EXISTS raw_runs (
    schema_version   TEXT NOT NULL,
    run_id           TEXT NOT NULL,
    parent_run_id    TEXT,
    campaign_id      TEXT NOT NULL,
    frontier_id      TEXT,
    application      TEXT,
    workload         TEXT NOT NULL,
    experiment_name  TEXT,
    system           TEXT NOT NULL,
    env_hash         TEXT NOT NULL,
    params           TEXT NOT NULL,
    status           TEXT NOT NULL,
    attempts         INTEGER NOT NULL,
    start_ts         TEXT,
    end_ts           TEXT,
    wall_sec         REAL,
    cost_usd         REAL,
    energy_kwh       REAL,
    prov_artifact_id TEXT,
    materialize_mode TEXT,
    ir_sha256        TEXT,
    tags             TEXT,
    updated_at       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS raw_attempts (
    schema_version     TEXT NOT NULL,
    campaign_id        TEXT NOT NULL,
    run_id             TEXT NOT NULL,
    attempt            INTEGER NOT NULL,
    status             TEXT NOT NULL,
    scheduler_job_id   TEXT,
    scheduler_backend  TEXT,
    nodes              TEXT,
    excluded_nodes     TEXT,
    exit_code          INTEGER,
    fault_class        TEXT,
    fault_detail       TEXT,
    start_ts           TEXT,
    end_ts             TEXT,
    queue_wait_sec     REAL,
    wall_sec           REAL,
    checkpoint_ref     TEXT,
    work_dir           TEXT,
    host_topology_hash TEXT,
    updated_at         TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS raw_metrics_summary (
    schema_version   TEXT NOT NULL,
    campaign_id      TEXT NOT NULL,
    run_id           TEXT NOT NULL,
    attempt          INTEGER,
    metric_name      TEXT NOT NULL,
    value            REAL,
    value_str        TEXT,
    unit             TEXT,
    context          TEXT NOT NULL,
    source           TEXT NOT NULL,
    fom_context      TEXT,
    fom_type         TEXT,
    higher_is_better INTEGER,
    recorded_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS raw_metrics_timeseries (
    schema_version TEXT NOT NULL,
    campaign_id    TEXT NOT NULL,
    run_id         TEXT NOT NULL,
    attempt        INTEGER NOT NULL,
    step           INTEGER,
    timestamp      TEXT NOT NULL,
    wall_rel_sec   REAL,
    metric_name    TEXT NOT NULL,
    value          REAL NOT NULL,
    unit           TEXT,
    context        TEXT NOT NULL,
    source         TEXT NOT NULL,
    scope          TEXT NOT NULL,
    entity_id      TEXT
);

CREATE TABLE IF NOT EXISTS raw_assertions (
    schema_version  TEXT NOT NULL,
    assertion_id    TEXT NOT NULL,
    run_id          TEXT,
    campaign_id     TEXT NOT NULL,
    assertion_name  TEXT NOT NULL,
    assertion_type  TEXT NOT NULL,
    scope           TEXT NOT NULL,
    status          TEXT NOT NULL,
    metric_name     TEXT,
    observed        REAL,
    expected        REAL,
    observed_str    TEXT,
    expected_str    TEXT,
    test_method     TEXT,
    p_value         REAL,
    ci_low          REAL,
    ci_high         REAL,
    effect_size     REAL,
    effect_size_pct REAL,
    sample_n        INTEGER,
    n_baseline      INTEGER,
    n_candidate     INTEGER,
    baseline_ref    TEXT,
    message         TEXT,
    evaluated_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS raw_artifacts (
    schema_version        TEXT NOT NULL,
    artifact_id           TEXT NOT NULL,
    campaign_id           TEXT NOT NULL,
    run_id                TEXT,
    attempt               INTEGER,
    name                  TEXT,
    role                  TEXT NOT NULL,
    storage_mode          TEXT NOT NULL,
    fingerprint_scheme    TEXT NOT NULL,
    sha256_or_fingerprint TEXT NOT NULL,
    uri                   TEXT NOT NULL,
    media_type            TEXT,
    size_bytes            INTEGER,
    croissant_uri         TEXT,
    retention_policy      TEXT,
    metadata              TEXT,
    status                TEXT NOT NULL,
    created_at            TEXT NOT NULL,
    pruned_at             TEXT,
    updated_at            TEXT NOT NULL
);

-- Canonical Deduplicated Views
DROP VIEW IF EXISTS campaigns;
CREATE VIEW campaigns AS
SELECT schema_version, campaign_id, name, mode, ir_json, state_store_uri,
       git_sha, git_dirty, created_at, updated_at, status, tags, metadata_json
FROM (
    SELECT *,
           ROW_NUMBER() OVER (
               PARTITION BY campaign_id ORDER BY updated_at DESC, rowid DESC
           ) AS _rn
    FROM raw_campaigns
) WHERE _rn = 1;

DROP VIEW IF EXISTS runs;
CREATE VIEW runs AS
SELECT schema_version, run_id, parent_run_id, campaign_id, frontier_id, application,
       workload, experiment_name, system, env_hash, params, status, attempts,
       start_ts, end_ts, wall_sec, cost_usd, energy_kwh, prov_artifact_id,
       materialize_mode, ir_sha256, tags, updated_at
FROM (
    SELECT *,
           ROW_NUMBER() OVER (
               PARTITION BY campaign_id, run_id
               ORDER BY updated_at DESC, attempts DESC, rowid DESC
           ) AS _rn
    FROM raw_runs
) WHERE _rn = 1;

DROP VIEW IF EXISTS attempts;
CREATE VIEW attempts AS
SELECT schema_version, campaign_id, run_id, attempt, status, scheduler_job_id,
       scheduler_backend, nodes, excluded_nodes, exit_code, fault_class, fault_detail,
       start_ts, end_ts, queue_wait_sec, wall_sec, checkpoint_ref, work_dir,
       host_topology_hash, updated_at
FROM (
    SELECT *,
           ROW_NUMBER() OVER (
               PARTITION BY campaign_id, run_id, attempt
               ORDER BY updated_at DESC, rowid DESC
           ) AS _rn
    FROM raw_attempts
) WHERE _rn = 1;

DROP VIEW IF EXISTS metrics_summary;
CREATE VIEW metrics_summary AS
SELECT schema_version, campaign_id, run_id, attempt, metric_name, value, value_str,
       unit, context, source, fom_context, fom_type, higher_is_better, recorded_at
FROM (
    SELECT *, ROW_NUMBER() OVER (
        PARTITION BY campaign_id, run_id, COALESCE(attempt, -1), metric_name,
                     COALESCE(fom_context, ''), context, source
        ORDER BY recorded_at DESC, rowid DESC
    ) AS _rn
    FROM raw_metrics_summary
) WHERE _rn = 1;

DROP VIEW IF EXISTS metrics_timeseries;
CREATE VIEW metrics_timeseries AS
SELECT schema_version, campaign_id, run_id, attempt, step, timestamp, wall_rel_sec,
       metric_name, value, unit, context, source, scope, entity_id
FROM raw_metrics_timeseries;

DROP VIEW IF EXISTS assertions;
CREATE VIEW assertions AS
SELECT schema_version, assertion_id, run_id, campaign_id, assertion_name, assertion_type,
       scope, status, metric_name, observed, expected, observed_str, expected_str,
       test_method, p_value, ci_low, ci_high, effect_size, effect_size_pct,
       sample_n, n_baseline, n_candidate, baseline_ref, message, evaluated_at
FROM (
    SELECT *, ROW_NUMBER() OVER (
        PARTITION BY campaign_id, COALESCE(run_id, '__campaign__'), assertion_name
        ORDER BY evaluated_at DESC, rowid DESC
    ) AS _rn
    FROM raw_assertions
) WHERE _rn = 1;

DROP VIEW IF EXISTS artifacts;
CREATE VIEW artifacts AS
SELECT schema_version, artifact_id, campaign_id, run_id, attempt, name, role,
       storage_mode, fingerprint_scheme, sha256_or_fingerprint, uri, media_type,
       size_bytes, croissant_uri, retention_policy, metadata, status,
       created_at, pruned_at, updated_at
FROM (
    SELECT *,
           ROW_NUMBER() OVER (
               PARTITION BY campaign_id, artifact_id ORDER BY updated_at DESC, rowid DESC
           ) AS _rn
    FROM raw_artifacts
) WHERE _rn = 1;

-- Derived Analytical Views
DROP VIEW IF EXISTS v_active_runs;
CREATE VIEW v_active_runs AS
SELECT *
FROM runs
WHERE COALESCE(status, '') <> 'CANCELED';

DROP VIEW IF EXISTS v_timeseries_stitched;
CREATE VIEW v_timeseries_stitched AS
SELECT schema_version, campaign_id, run_id, attempt, step, timestamp, wall_rel_sec,
       metric_name, value, unit, context, source, scope, entity_id
FROM (
    SELECT t.*,
           ROW_NUMBER() OVER (
               PARTITION BY t.campaign_id, t.run_id, t.metric_name, t.scope,
                            COALESCE(t.entity_id, ''), COALESCE(t.step, -1),
                            CASE
                                WHEN t.step IS NULL THEN t.timestamp
                                ELSE '1970-01-01T00:00:00Z'
                            END
               ORDER BY t.attempt DESC, t.timestamp DESC
           ) AS _rn
    FROM metrics_timeseries t
)
WHERE _rn = 1
ORDER BY campaign_id, run_id, metric_name,
         CASE WHEN step IS NULL THEN 1 ELSE 0 END, step, timestamp;

DROP VIEW IF EXISTS v_latest_attempts;
CREATE VIEW v_latest_attempts AS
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
    SELECT *
    FROM (
        SELECT *, ROW_NUMBER() OVER (PARTITION BY campaign_id, run_id ORDER BY attempt DESC) AS _rn
        FROM attempts
    ) WHERE _rn = 1
) a ON r.campaign_id = a.campaign_id AND r.run_id = a.run_id;

DROP VIEW IF EXISTS v_runs_wide;
CREATE VIEW v_runs_wide AS
WITH att_latest AS (
    SELECT campaign_id, run_id, attempt, fault_class, scheduler_job_id,
           ROW_NUMBER() OVER (PARTITION BY campaign_id, run_id ORDER BY attempt DESC) AS _rn
    FROM attempts
),
att_agg AS (
    SELECT
        a.campaign_id,
        a.run_id,
        MAX(a.attempt) AS max_attempt,
        GROUP_CONCAT(a.fault_class, ',') AS fault_history,
        (SELECT l.fault_class FROM att_latest l
          WHERE l.campaign_id = a.campaign_id
            AND l.run_id = a.run_id AND l._rn = 1) AS last_fault_class,
        (SELECT l.scheduler_job_id FROM att_latest l
          WHERE l.campaign_id = a.campaign_id
            AND l.run_id = a.run_id AND l._rn = 1) AS last_scheduler_job_id,
        SUM(COALESCE(a.queue_wait_sec, 0.0)) AS total_queue_wait_sec
    FROM attempts a
    GROUP BY a.campaign_id, a.run_id
),
asrt_agg AS (
    SELECT
        campaign_id,
        run_id,
        SUM(CASE WHEN status = 'PASS' THEN 1 ELSE 0 END) AS pass_count,
        SUM(CASE WHEN status = 'WARN' THEN 1 ELSE 0 END) AS warn_count,
        SUM(CASE WHEN status = 'FAIL' THEN 1 ELSE 0 END) AS fail_count
    FROM assertions
    WHERE scope = 'run'
    GROUP BY campaign_id, run_id
),
met_ranked AS (
    SELECT
        campaign_id,
        run_id,
        CASE
            WHEN fom_context IS NOT NULL AND fom_context <> ''
            THEN fom_context || '.' || metric_name
            ELSE metric_name
        END AS metric_key,
        value,
        ROW_NUMBER() OVER (
            PARTITION BY campaign_id, run_id,
                CASE
                    WHEN fom_context IS NOT NULL AND fom_context <> ''
                    THEN fom_context || '.' || metric_name
                    ELSE metric_name
                END
            ORDER BY recorded_at DESC
        ) AS _rn
    FROM metrics_summary
    WHERE value IS NOT NULL
),
met_agg AS (
    SELECT
        campaign_id,
        run_id,
        json_group_object(metric_key, value) AS metrics_map
    FROM met_ranked
    WHERE _rn = 1
    GROUP BY campaign_id, run_id
),
ckpt_latest AS (
    SELECT campaign_id, run_id, uri,
           ROW_NUMBER() OVER (PARTITION BY campaign_id, run_id ORDER BY created_at DESC) AS _rn
    FROM artifacts
    WHERE role = 'checkpoint' AND status = 'ACTIVE'
),
ckpt_agg AS (
    SELECT
        campaign_id,
        run_id,
        SUM(
            CASE WHEN role = 'checkpoint' AND status = 'ACTIVE' THEN 1 ELSE 0 END
        ) AS active_checkpoints,
        (SELECT c.uri FROM ckpt_latest c
          WHERE c.campaign_id = artifacts.campaign_id
            AND c.run_id = artifacts.run_id AND c._rn = 1) AS latest_checkpoint_uri
    FROM artifacts
    GROUP BY campaign_id, run_id
)
SELECT
    r.*,
    r.params AS params_json,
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
LEFT JOIN met_agg  m ON r.campaign_id = m.campaign_id AND r.run_id = m.run_id
LEFT JOIN att_agg  a ON r.campaign_id = a.campaign_id AND r.run_id = a.run_id
LEFT JOIN asrt_agg s ON r.campaign_id = s.campaign_id AND r.run_id = s.run_id
LEFT JOIN ckpt_agg k ON r.campaign_id = k.campaign_id AND r.run_id = k.run_id;

DROP VIEW IF EXISTS v_artifacts_active;
CREATE VIEW v_artifacts_active AS
SELECT * FROM artifacts WHERE status = 'ACTIVE';

DROP VIEW IF EXISTS v_baseline_metrics;
CREATE VIEW v_baseline_metrics AS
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
JOIN runs r ON m.campaign_id = r.campaign_id AND m.run_id = r.run_id
JOIN campaigns c ON m.campaign_id = c.campaign_id
WHERE r.status = 'SUCCEEDED'
  AND m.value IS NOT NULL;

DROP VIEW IF EXISTS v_v1_results_export;
CREATE VIEW v_v1_results_export AS
WITH asrt_v1 AS (
    SELECT
        campaign_id,
        run_id,
        SUM(CASE WHEN status = 'FAIL' THEN 1 ELSE 0 END) AS fail_count,
        SUM(CASE WHEN status = 'PASS' THEN 1 ELSE 0 END) AS pass_count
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
    COALESCE(m.value_str, CAST(m.value AS TEXT)) AS fom_value,
    COALESCE(m.unit, '') AS fom_units,
    COALESCE(m.fom_type, 'MEASURE') AS fom_type,
    m.source AS fom_origin,
    m.context AS metric_context,
    json_extract(c.ir_json, '$.v1_compat') AS v1_compat_json
FROM runs r
JOIN campaigns c ON r.campaign_id = c.campaign_id
LEFT JOIN asrt_v1 a ON r.campaign_id = a.campaign_id AND r.run_id = a.run_id
LEFT JOIN met_v1  m ON r.campaign_id = m.campaign_id AND r.run_id = m.run_id;
"""


def _serialize_sqlite_val(val: Any) -> Any:
    if val is None:
        return None
    if isinstance(val, datetime):
        dt = (
            val.replace(tzinfo=timezone.utc)
            if val.tzinfo is None
            else val.astimezone(timezone.utc)
        )
        # Always use fixed-width microseconds so lexicographical ORDER BY is exact in SQLite
        return dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    if isinstance(val, bool):
        return 1 if val else 0
    if isinstance(val, (dict, list, tuple)):
        return json.dumps(val, separators=(",", ":"), sort_keys=True)
    return val


class SqliteFallbackCatalog:
    """Pure-stdlib SQLite fallback catalog (`_catalog/catalog_fallback.sqlite`)."""

    def __init__(self, lakehouse_root: Path | str) -> None:
        self._root = Path(lakehouse_root).expanduser().resolve()
        self._db_path = self._root / "_catalog" / "catalog_fallback.sqlite"

    @property
    def db_path(self) -> Path:
        return self._db_path

    def exists(self) -> bool:
        return self._db_path.is_file()

    def ensure_initialized(self) -> Path:
        if self._db_path.is_file():
            return self._db_path
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        staging = self._db_path.parent / f".catalog_fallback.init.{os.getpid()}.{generate_ulid()}"
        conn = sqlite3.connect(str(staging))
        try:
            conn.executescript(SQLITE_LAKEHOUSE_DDL)
            conn.commit()
        finally:
            conn.close()
        os.replace(str(staging), str(self._db_path))
        return self._db_path

    def append_rows(
        self,
        table_name: str,
        rows: Sequence[Mapping[str, Any]],
        *,
        atomic_swap: bool = True,
    ) -> int:
        """Append rows to `raw_<table_name>` using staging copy + atomic `os.replace()`."""
        if table_name not in TABLE_COLUMNS:
            raise ValueError(f"Unknown lakehouse table: {table_name!r}")
        if not rows:
            return 0
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        cols = TABLE_COLUMNS[table_name]
        placeholders = ", ".join("?" for _ in cols)
        col_list = ", ".join(cols)
        sql = f"INSERT INTO raw_{table_name} ({col_list}) VALUES ({placeholders})"

        values = [
            tuple(_serialize_sqlite_val(normalize_table_row(table_name, r)[c]) for c in cols)
            for r in rows
        ]

        if atomic_swap:
            staging = (
                self._db_path.parent / f".catalog_fallback.stg.{os.getpid()}.{generate_ulid()}"
            )
            if self._db_path.is_file():
                shutil.copy2(str(self._db_path), str(staging))
            conn = sqlite3.connect(str(staging))
            try:
                conn.executescript(SQLITE_LAKEHOUSE_DDL)
                conn.executemany(sql, values)
                conn.commit()
            except Exception:
                conn.close()
                staging.unlink(missing_ok=True)
                raise
            else:
                conn.close()
            os.replace(str(staging), str(self._db_path))
        else:
            self.ensure_initialized()
            conn = sqlite3.connect(str(self._db_path))
            try:
                conn.executescript(SQLITE_LAKEHOUSE_DDL)
                conn.executemany(sql, values)
                conn.commit()
            finally:
                conn.close()

        return len(values)

    def open_readonly(self) -> sqlite3.Connection:
        self.ensure_initialized()
        conn = sqlite3.connect(f"file:{self._db_path}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        return conn

    def query(self, sql: str, params: Sequence[Any] = ()) -> list[dict[str, Any]]:
        conn = self.open_readonly()
        try:
            cur = conn.execute(sql, tuple(params))
            return [dict(row) for row in cur.fetchall()]
        finally:
            conn.close()

    def fetch_table_rows(
        self,
        table_or_view: str,
        *,
        campaign_id: str | None = None,
    ) -> list[dict[str, Any]]:
        if campaign_id is not None:
            return self.query(
                f"SELECT * FROM {table_or_view} WHERE campaign_id = ?",
                (campaign_id,),
            )
        return self.query(f"SELECT * FROM {table_or_view}")

    def delete_campaigns(
        self,
        campaign_ids: Sequence[str],
        *,
        atomic_swap: bool = True,
    ) -> int:
        """Delete all rows belonging to `campaign_ids` across all 7 raw tables atomically."""
        cids = [str(c) for c in campaign_ids if c]
        if not cids or not self._db_path.is_file():
            return 0

        placeholders = ", ".join("?" for _ in cids)
        total_deleted = 0

        if atomic_swap:
            staging = (
                self._db_path.parent / f".catalog_fallback.del.{os.getpid()}.{generate_ulid()}"
            )
            shutil.copy2(str(self._db_path), str(staging))
            conn = sqlite3.connect(str(staging))
            try:
                conn.executescript(SQLITE_LAKEHOUSE_DDL)
                for tname in TABLE_COLUMNS:
                    cur = conn.execute(
                        f"DELETE FROM raw_{tname} WHERE campaign_id IN ({placeholders})",
                        tuple(cids),
                    )
                    if cur.rowcount and cur.rowcount > 0:
                        total_deleted += cur.rowcount
                conn.commit()
                if total_deleted > 0:
                    # VACUUM must run outside an active transaction to reclaim freed pages.
                    prev_iso = conn.isolation_level
                    conn.isolation_level = None
                    try:
                        conn.execute("VACUUM")
                    finally:
                        conn.isolation_level = prev_iso
            except Exception:
                conn.close()
                staging.unlink(missing_ok=True)
                raise
            else:
                conn.close()
            os.replace(str(staging), str(self._db_path))
        else:
            conn = sqlite3.connect(str(self._db_path))
            try:
                conn.executescript(SQLITE_LAKEHOUSE_DDL)
                for tname in TABLE_COLUMNS:
                    cur = conn.execute(
                        f"DELETE FROM raw_{tname} WHERE campaign_id IN ({placeholders})",
                        tuple(cids),
                    )
                    if cur.rowcount and cur.rowcount > 0:
                        total_deleted += cur.rowcount
                conn.commit()
                if total_deleted > 0:
                    prev_iso = conn.isolation_level
                    conn.isolation_level = None
                    try:
                        conn.execute("VACUUM")
                    finally:
                        conn.isolation_level = prev_iso
            finally:
                conn.close()

        return total_deleted


__all__ = [
    "SQLITE_LAKEHOUSE_DDL",
    "SqliteFallbackCatalog",
]
