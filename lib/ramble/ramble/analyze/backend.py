# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Read-only analytical query backend over DuckDB with stdlib SQLite fallback (ADR-14/15)."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from ramble.ir import IR_SCHEMA_VERSION
from ramble.verify.v1_readers import validate_readonly_select_sql

CANONICAL_TABLES: tuple[str, ...] = (
    "campaigns",
    "runs",
    "attempts",
    "metrics_summary",
    "metrics_timeseries",
    "assertions",
    "artifacts",
)

CANONICAL_VIEWS: tuple[str, ...] = (
    "v_active_runs",
    "v_runs_wide",
    "v_latest_attempts",
    "v_timeseries_stitched",
    "v_artifacts_active",
    "v_baseline_metrics",
    "v_v1_results_export",
)

SchemaOrigin = Literal["lakehouse_v2", "v1_results_db", "mixed"]


def _serialize_cell(val: Any) -> Any:
    if isinstance(val, datetime):
        return val.isoformat()
    if isinstance(val, (dict, list)):
        return json.dumps(val, sort_keys=True)
    return val


@dataclass
class AnalyticalDataset:
    """In-memory canonical representation of the 7 Ramble 2.0 lakehouse tables."""

    campaigns: list[dict[str, Any]] = field(default_factory=list)
    runs: list[dict[str, Any]] = field(default_factory=list)
    attempts: list[dict[str, Any]] = field(default_factory=list)
    metrics_summary: list[dict[str, Any]] = field(default_factory=list)
    metrics_timeseries: list[dict[str, Any]] = field(default_factory=list)
    assertions: list[dict[str, Any]] = field(default_factory=list)
    artifacts: list[dict[str, Any]] = field(default_factory=list)
    schema_origin: SchemaOrigin = "lakehouse_v2"
    source_path: Path | None = None

    def table_rows(self, name: str) -> list[dict[str, Any]]:
        if name not in CANONICAL_TABLES:
            raise KeyError(f"Unknown canonical table: {name!r}")
        return list(getattr(self, name))


_TABLE_DDL_COLUMNS: dict[str, list[tuple[str, str]]] = {
    "campaigns": [
        ("schema_version", "TEXT"),
        ("campaign_id", "TEXT"),
        ("name", "TEXT"),
        ("mode", "TEXT"),
        ("ir_json", "TEXT"),
        ("state_store_uri", "TEXT"),
        ("git_sha", "TEXT"),
        ("git_dirty", "INTEGER"),
        ("created_at", "TEXT"),
        ("updated_at", "TEXT"),
        ("status", "TEXT"),
        ("tags", "TEXT"),
        ("metadata_json", "TEXT"),
    ],
    "runs": [
        ("schema_version", "TEXT"),
        ("run_id", "TEXT"),
        ("parent_run_id", "TEXT"),
        ("campaign_id", "TEXT"),
        ("frontier_id", "TEXT"),
        ("application", "TEXT"),
        ("workload", "TEXT"),
        ("experiment_name", "TEXT"),
        ("system", "TEXT"),
        ("env_hash", "TEXT"),
        ("params", "TEXT"),
        ("status", "TEXT"),
        ("attempts", "INTEGER"),
        ("start_ts", "TEXT"),
        ("end_ts", "TEXT"),
        ("wall_sec", "DOUBLE"),
        ("cost_usd", "DOUBLE"),
        ("energy_kwh", "DOUBLE"),
        ("prov_artifact_id", "TEXT"),
        ("materialize_mode", "TEXT"),
        ("ir_sha256", "TEXT"),
        ("tags", "TEXT"),
        ("updated_at", "TEXT"),
        ("source_label", "TEXT"),
    ],
    "attempts": [
        ("schema_version", "TEXT"),
        ("campaign_id", "TEXT"),
        ("run_id", "TEXT"),
        ("attempt", "INTEGER"),
        ("status", "TEXT"),
        ("scheduler_job_id", "TEXT"),
        ("scheduler_backend", "TEXT"),
        ("nodes", "TEXT"),
        ("excluded_nodes", "TEXT"),
        ("exit_code", "INTEGER"),
        ("fault_class", "TEXT"),
        ("fault_detail", "TEXT"),
        ("start_ts", "TEXT"),
        ("end_ts", "TEXT"),
        ("queue_wait_sec", "DOUBLE"),
        ("wall_sec", "DOUBLE"),
        ("checkpoint_ref", "TEXT"),
        ("work_dir", "TEXT"),
        ("host_topology_hash", "TEXT"),
        ("updated_at", "TEXT"),
    ],
    "metrics_summary": [
        ("schema_version", "TEXT"),
        ("campaign_id", "TEXT"),
        ("run_id", "TEXT"),
        ("attempt", "INTEGER"),
        ("metric_name", "TEXT"),
        ("value", "DOUBLE"),
        ("value_str", "TEXT"),
        ("unit", "TEXT"),
        ("context", "TEXT"),
        ("source", "TEXT"),
        ("fom_context", "TEXT"),
        ("fom_type", "TEXT"),
        ("higher_is_better", "INTEGER"),
        ("recorded_at", "TEXT"),
    ],
    "metrics_timeseries": [
        ("schema_version", "TEXT"),
        ("campaign_id", "TEXT"),
        ("run_id", "TEXT"),
        ("attempt", "INTEGER"),
        ("step", "BIGINT"),
        ("timestamp", "TEXT"),
        ("wall_rel_sec", "DOUBLE"),
        ("metric_name", "TEXT"),
        ("value", "DOUBLE"),
        ("unit", "TEXT"),
        ("context", "TEXT"),
        ("source", "TEXT"),
        ("scope", "TEXT"),
        ("entity_id", "TEXT"),
    ],
    "assertions": [
        ("schema_version", "TEXT"),
        ("assertion_id", "TEXT"),
        ("run_id", "TEXT"),
        ("campaign_id", "TEXT"),
        ("assertion_name", "TEXT"),
        ("assertion_type", "TEXT"),
        ("scope", "TEXT"),
        ("status", "TEXT"),
        ("metric_name", "TEXT"),
        ("observed", "DOUBLE"),
        ("expected", "DOUBLE"),
        ("observed_str", "TEXT"),
        ("expected_str", "TEXT"),
        ("test_method", "TEXT"),
        ("p_value", "DOUBLE"),
        ("ci_low", "DOUBLE"),
        ("ci_high", "DOUBLE"),
        ("effect_size", "DOUBLE"),
        ("effect_size_pct", "DOUBLE"),
        ("sample_n", "INTEGER"),
        ("n_baseline", "INTEGER"),
        ("n_candidate", "INTEGER"),
        ("baseline_ref", "TEXT"),
        ("message", "TEXT"),
        ("evaluated_at", "TEXT"),
    ],
    "artifacts": [
        ("schema_version", "TEXT"),
        ("artifact_id", "TEXT"),
        ("campaign_id", "TEXT"),
        ("run_id", "TEXT"),
        ("attempt", "INTEGER"),
        ("name", "TEXT"),
        ("role", "TEXT"),
        ("storage_mode", "TEXT"),
        ("fingerprint_scheme", "TEXT"),
        ("sha256_or_fingerprint", "TEXT"),
        ("uri", "TEXT"),
        ("media_type", "TEXT"),
        ("size_bytes", "BIGINT"),
        ("croissant_uri", "TEXT"),
        ("retention_policy", "TEXT"),
        ("metadata", "TEXT"),
        ("status", "TEXT"),
        ("created_at", "TEXT"),
        ("pruned_at", "TEXT"),
        ("updated_at", "TEXT"),
    ],
}


_COMMON_VIEWS_SQL: list[str] = [
    """
    CREATE VIEW v_active_runs AS
    SELECT *
    FROM runs
    WHERE COALESCE(status, '') <> 'CANCELED'
    """,
    """
    CREATE VIEW v_timeseries_stitched AS
    SELECT
        schema_version, campaign_id, run_id, attempt, step, timestamp, wall_rel_sec,
        metric_name, value, unit, context, source, scope, entity_id
    FROM (
        SELECT
            t.*,
            ROW_NUMBER() OVER (
                PARTITION BY t.campaign_id, t.run_id, t.metric_name, t.scope,
                             COALESCE(t.entity_id, ''),
                             CASE WHEN t.step IS NULL THEN -1 ELSE t.step END,
                             CASE WHEN t.step IS NULL THEN COALESCE(t.timestamp, '') ELSE '' END
                ORDER BY t.attempt DESC, t.timestamp DESC
            ) AS _rn
        FROM metrics_timeseries t
    )
    WHERE _rn = 1
    ORDER BY campaign_id, run_id, metric_name, step, timestamp
    """,
    """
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
            SELECT
                *,
                ROW_NUMBER() OVER (
                    PARTITION BY campaign_id, run_id ORDER BY attempt DESC
                ) AS _rn
            FROM attempts
        )
        WHERE _rn = 1
    ) a ON r.campaign_id = a.campaign_id AND r.run_id = a.run_id
    """,
    """
    CREATE VIEW v_artifacts_active AS
    SELECT * FROM artifacts WHERE status = 'ACTIVE' OR status IS NULL
    """,
    """
    CREATE VIEW v_baseline_metrics AS
    SELECT
        r.campaign_id,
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
    LEFT JOIN campaigns c ON r.campaign_id = c.campaign_id
    WHERE r.status = 'SUCCEEDED' AND m.value IS NOT NULL
    """,
]

_V_RUNS_WIDE_DUCKDB_SQL = """
    CREATE VIEW v_runs_wide AS
    WITH att_latest AS (
        SELECT
            campaign_id,
            run_id,
            attempt,
            fault_class,
            scheduler_job_id,
            ROW_NUMBER() OVER (
                PARTITION BY campaign_id, run_id ORDER BY attempt DESC
            ) AS _rn
        FROM attempts
    ),
    att_agg AS (
        SELECT
            campaign_id,
            run_id,
            MAX(attempt) AS max_attempt,
            LIST(fault_class ORDER BY attempt)
                FILTER (WHERE fault_class IS NOT NULL) AS fault_history,
            SUM(COALESCE(queue_wait_sec, 0.0)) AS total_queue_wait_sec
        FROM attempts
        GROUP BY campaign_id, run_id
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
                ORDER BY COALESCE(recorded_at, '') DESC
            ) AS _rn
        FROM metrics_summary
        WHERE value IS NOT NULL
    ),
    met_agg AS (
        SELECT
            campaign_id,
            run_id,
            MAP_FROM_ENTRIES(
                LIST(STRUCT_PACK(k := metric_key, v := value) ORDER BY metric_key)
            ) AS metrics_map
        FROM met_ranked
        WHERE _rn = 1
        GROUP BY campaign_id, run_id
    ),
    ckpt_latest AS (
        SELECT
            campaign_id,
            run_id,
            uri,
            ROW_NUMBER() OVER (
                PARTITION BY campaign_id, run_id ORDER BY COALESCE(created_at, '') DESC
            ) AS _rn
        FROM artifacts
        WHERE role = 'checkpoint' AND (status = 'ACTIVE' OR status IS NULL)
    ),
    ckpt_agg AS (
        SELECT
            campaign_id,
            run_id,
            COUNT(*) AS active_checkpoints
        FROM artifacts
        WHERE role = 'checkpoint' AND (status = 'ACTIVE' OR status IS NULL)
        GROUP BY campaign_id, run_id
    )
    SELECT
        r.*,
        m.metrics_map,
        a.fault_history,
        COALESCE(a.max_attempt, r.attempts) AS max_attempt,
        al.fault_class AS last_fault_class,
        al.scheduler_job_id AS last_scheduler_job_id,
        a.total_queue_wait_sec,
        COALESCE(s.pass_count, 0) AS pass_count,
        COALESCE(s.warn_count, 0) AS warn_count,
        COALESCE(s.fail_count, 0) AS fail_count,
        COALESCE(k.active_checkpoints, 0) AS active_checkpoints,
        kl.uri AS latest_checkpoint_uri
    FROM runs r
    LEFT JOIN met_agg m ON r.campaign_id = m.campaign_id AND r.run_id = m.run_id
    LEFT JOIN asrt_agg s ON r.campaign_id = s.campaign_id AND r.run_id = s.run_id
    LEFT JOIN att_agg a ON r.campaign_id = a.campaign_id AND r.run_id = a.run_id
    LEFT JOIN att_latest al
        ON r.campaign_id = al.campaign_id AND r.run_id = al.run_id AND al._rn = 1
    LEFT JOIN ckpt_agg k ON r.campaign_id = k.campaign_id AND r.run_id = k.run_id
    LEFT JOIN ckpt_latest kl
        ON r.campaign_id = kl.campaign_id AND r.run_id = kl.run_id AND kl._rn = 1
"""

_V_RUNS_WIDE_SQLITE_SQL = """
    CREATE VIEW v_runs_wide AS
    WITH att_latest AS (
        SELECT
            campaign_id,
            run_id,
            attempt,
            fault_class,
            scheduler_job_id,
            ROW_NUMBER() OVER (
                PARTITION BY campaign_id, run_id ORDER BY attempt DESC
            ) AS _rn
        FROM attempts
    ),
    att_agg AS (
        SELECT
            campaign_id,
            run_id,
            MAX(attempt) AS max_attempt,
            GROUP_CONCAT(fault_class, ',') AS fault_history,
            SUM(COALESCE(queue_wait_sec, 0.0)) AS total_queue_wait_sec
        FROM attempts
        GROUP BY campaign_id, run_id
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
                ORDER BY COALESCE(recorded_at, '') DESC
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
        SELECT
            campaign_id,
            run_id,
            uri,
            ROW_NUMBER() OVER (
                PARTITION BY campaign_id, run_id ORDER BY COALESCE(created_at, '') DESC
            ) AS _rn
        FROM artifacts
        WHERE role = 'checkpoint' AND (status = 'ACTIVE' OR status IS NULL)
    ),
    ckpt_agg AS (
        SELECT
            campaign_id,
            run_id,
            COUNT(*) AS active_checkpoints
        FROM artifacts
        WHERE role = 'checkpoint' AND (status = 'ACTIVE' OR status IS NULL)
        GROUP BY campaign_id, run_id
    )
    SELECT
        r.*,
        m.metrics_map,
        a.fault_history,
        COALESCE(a.max_attempt, r.attempts) AS max_attempt,
        al.fault_class AS last_fault_class,
        al.scheduler_job_id AS last_scheduler_job_id,
        a.total_queue_wait_sec,
        COALESCE(s.pass_count, 0) AS pass_count,
        COALESCE(s.warn_count, 0) AS warn_count,
        COALESCE(s.fail_count, 0) AS fail_count,
        COALESCE(k.active_checkpoints, 0) AS active_checkpoints,
        kl.uri AS latest_checkpoint_uri
    FROM runs r
    LEFT JOIN met_agg m ON r.campaign_id = m.campaign_id AND r.run_id = m.run_id
    LEFT JOIN asrt_agg s ON r.campaign_id = s.campaign_id AND r.run_id = s.run_id
    LEFT JOIN att_agg a ON r.campaign_id = a.campaign_id AND r.run_id = a.run_id
    LEFT JOIN att_latest al
        ON r.campaign_id = al.campaign_id AND r.run_id = al.run_id AND al._rn = 1
    LEFT JOIN ckpt_agg k ON r.campaign_id = k.campaign_id AND r.run_id = k.run_id
    LEFT JOIN ckpt_latest kl
        ON r.campaign_id = kl.campaign_id AND r.run_id = kl.run_id AND kl._rn = 1
"""

_V_V1_RESULTS_EXPORT_SQL = """
    CREATE VIEW v_v1_results_export AS
    WITH met_v1 AS (
        SELECT *
        FROM metrics_summary
        WHERE context IN ('fom', 'eval', 'train')
    )
    SELECT
        r.campaign_id,
        COALESCE(c.name, r.campaign_id) AS workspace_name,
        r.run_id,
        COALESCE(r.experiment_name, r.run_id) AS experiment_name,
        r.application AS application_name,
        r.workload AS workload_name,
        r.system,
        r.env_hash,
        CASE
            WHEN r.status = 'SUCCEEDED' AND COALESCE(a.fail_count, 0) = 0 THEN 'SUCCESS'
            WHEN r.status IN ('FAILED', 'EARLY_STOPPED')
                 OR COALESCE(a.fail_count, 0) > 0 THEN 'FAILED'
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
        m.context AS metric_context
    FROM runs r
    LEFT JOIN campaigns c ON r.campaign_id = c.campaign_id
    LEFT JOIN (
        SELECT campaign_id, run_id, SUM(CASE WHEN status = 'FAIL' THEN 1 ELSE 0 END) AS fail_count
        FROM assertions
        WHERE scope = 'run'
        GROUP BY campaign_id, run_id
    ) a ON r.campaign_id = a.campaign_id AND r.run_id = a.run_id
    LEFT JOIN met_v1 m ON r.campaign_id = m.campaign_id AND r.run_id = m.run_id
"""


def _ts_sort_key(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, datetime):
        if val.tzinfo is not None:
            return val.astimezone(timezone.utc).isoformat()
        return val.isoformat()
    return str(val)


def _deduplicate_lakehouse_rows(
    table_name: str, rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Deduplicate append-only Lakehouse table rows matching `ramble.lakehouse` canonical views."""
    if not rows or table_name == "metrics_timeseries":
        return rows

    best: dict[tuple[Any, ...], tuple[tuple[Any, ...], dict[str, Any]]] = {}
    for idx, row in enumerate(rows):
        if table_name == "campaigns":
            key: tuple[Any, ...] = (str(row.get("campaign_id", "")),)
            order: tuple[Any, ...] = (_ts_sort_key(row.get("updated_at")), idx)
        elif table_name == "runs":
            key = (str(row.get("campaign_id", "")), str(row.get("run_id", "")))
            att_val = row.get("attempts")
            order = (
                _ts_sort_key(row.get("updated_at")),
                int(att_val) if att_val is not None else -1,
                idx,
            )
        elif table_name == "attempts":
            key = (
                str(row.get("campaign_id", "")),
                str(row.get("run_id", "")),
                int(row.get("attempt") or 0),
            )
            order = (_ts_sort_key(row.get("updated_at")), idx)
        elif table_name == "metrics_summary":
            att_raw = row.get("attempt")
            key = (
                str(row.get("campaign_id", "")),
                str(row.get("run_id", "")),
                -1 if att_raw is None else int(att_raw),
                str(row.get("metric_name", "")),
                str(row.get("fom_context") or ""),
                str(row.get("context") or ""),
                str(row.get("source") or ""),
            )
            order = (_ts_sort_key(row.get("recorded_at")), idx)
        elif table_name == "assertions":
            rid = row.get("run_id")
            key = (
                str(row.get("campaign_id", "")),
                "__campaign__" if rid is None else str(rid),
                str(row.get("assertion_name", "")),
            )
            order = (_ts_sort_key(row.get("evaluated_at")), idx)
        elif table_name == "artifacts":
            key = (str(row.get("campaign_id", "")), str(row.get("artifact_id", "")))
            order = (_ts_sort_key(row.get("updated_at")), idx)
        else:
            return rows

        prev = best.get(key)
        if prev is None or order >= prev[0]:
            best[key] = (order, row)

    return [entry[1] for entry in best.values()]


def load_dataset_from_path(source: Path) -> AnalyticalDataset:
    """Load AnalyticalDataset from a Parquet lakehouse, workspace dir, or SQLite fallback."""
    lakehouse_root = source
    if (source / ".ramble" / "lakehouse").is_dir():
        lakehouse_root = source / ".ramble" / "lakehouse"

    ds = AnalyticalDataset(schema_origin="lakehouse_v2", source_path=lakehouse_root)

    # 1. Try Parquet tables under tables/v2/<table> (honoring _manifest.json active file list)
    v2_dir = lakehouse_root / "tables" / "v2"
    parquet_loaded = False
    if v2_dir.is_dir():
        try:
            import pyarrow.parquet as pq

            for tbl in CANONICAL_TABLES:
                tdir = v2_dir / tbl
                if not tdir.is_dir():
                    continue
                manifest_path = tdir / "_manifest.json"
                if manifest_path.is_file():
                    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                    manifest_files = manifest.get("files", [])
                    files = [
                        tdir / str(rel) for rel in manifest_files if (tdir / str(rel)).is_file()
                    ]
                    parquet_loaded = True
                else:
                    files = sorted(tdir.rglob("*.parquet"))
                rows: list[dict[str, Any]] = []
                for pf in files:
                    table = pq.read_table(pf)
                    rows.extend(table.to_pylist())
                if rows:
                    setattr(ds, tbl, _deduplicate_lakehouse_rows(tbl, rows))
                    parquet_loaded = True
        except ImportError:
            pass

    if parquet_loaded:
        return ds

    # 2. Try SQLite fallback catalog (`_catalog/catalog_fallback.sqlite` or direct .sqlite file)
    sqlite_candidates = [
        source if source.is_file() and source.suffix in (".sqlite", ".db") else None,
        lakehouse_root / "_catalog" / "catalog_fallback.sqlite",
        source / "catalog_fallback.sqlite",
        source / "index.sqlite",
    ]
    for cand in sqlite_candidates:
        if cand is not None and cand.is_file():
            conn = sqlite3.connect(f"file:{cand}?mode=ro", uri=True)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA query_only = ON")
            try:
                existing = {
                    str(r[0])
                    for r in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type IN ('table', 'view')"
                    ).fetchall()
                }
                for tbl in CANONICAL_TABLES:
                    if tbl in existing:
                        rows = [dict(r) for r in conn.execute(f"SELECT * FROM {tbl}").fetchall()]
                        setattr(ds, tbl, rows)
            finally:
                conn.close()
            return ds

    return ds


class QueryEngine:
    """Read-only SQL execution engine over DuckDB with automatic stdlib SQLite fallback."""

    def __init__(
        self,
        dataset: AnalyticalDataset,
        *,
        prefer_duckdb: bool = True,
    ) -> None:
        self.dataset = dataset
        self.engine_name: Literal["duckdb", "sqlite"] = "sqlite"
        self._conn: Any = None
        if prefer_duckdb:
            try:
                import duckdb

                self._conn = duckdb.connect(":memory:")
                self.engine_name = "duckdb"
                self._populate_duckdb()
                return
            except ImportError:
                pass
        self._conn = sqlite3.connect(":memory:", check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self.engine_name = "sqlite"
        self._populate_sqlite()

    def _populate_duckdb(self) -> None:
        for tbl, cols in _TABLE_DDL_COLUMNS.items():
            col_defs = ", ".join(f"{name} {dtype}" for name, dtype in cols)
            self._conn.execute(f"CREATE TABLE {tbl} ({col_defs})")
            rows = getattr(self.dataset, tbl)
            if rows:
                col_names = [name for name, _ in cols]
                placeholders = ", ".join(["?"] * len(col_names))
                batch = [
                    tuple(
                        _serialize_cell(
                            r.get(c, IR_SCHEMA_VERSION if c == "schema_version" else None)
                        )
                        for c in col_names
                    )
                    for r in rows
                ]
                self._conn.executemany(
                    f"INSERT INTO {tbl} ({', '.join(col_names)}) VALUES ({placeholders})",
                    batch,
                )
        for view_sql in (*_COMMON_VIEWS_SQL, _V_RUNS_WIDE_DUCKDB_SQL, _V_V1_RESULTS_EXPORT_SQL):
            self._conn.execute(view_sql)

    def _populate_sqlite(self) -> None:
        type_map = {"DOUBLE": "REAL", "BIGINT": "INTEGER"}
        for tbl, cols in _TABLE_DDL_COLUMNS.items():
            col_defs = ", ".join(f"{name} {type_map.get(dtype, dtype)}" for name, dtype in cols)
            self._conn.execute(f"CREATE TABLE {tbl} ({col_defs})")
            rows = getattr(self.dataset, tbl)
            if rows:
                col_names = [name for name, _ in cols]
                placeholders = ", ".join(["?"] * len(col_names))
                batch = [
                    tuple(
                        _serialize_cell(
                            r.get(c, IR_SCHEMA_VERSION if c == "schema_version" else None)
                        )
                        for c in col_names
                    )
                    for r in rows
                ]
                self._conn.executemany(
                    f"INSERT INTO {tbl} ({', '.join(col_names)}) VALUES ({placeholders})",
                    batch,
                )
        for view_sql in (*_COMMON_VIEWS_SQL, _V_RUNS_WIDE_SQLITE_SQL, _V_V1_RESULTS_EXPORT_SQL):
            self._conn.execute(view_sql)
        # Lock SQLite connection to strictly read-only after populating views
        self._conn.execute("PRAGMA query_only = ON")

    def execute_readonly(
        self,
        sql: str,
        params: Mapping[str, Any] | Sequence[Any] | None = None,
    ) -> tuple[list[str], list[dict[str, Any]]]:
        """Execute a validated read-only SELECT/WITH SQL statement."""
        safe_sql = validate_readonly_select_sql(sql)
        if self.engine_name == "duckdb":
            rel = (
                self._conn.execute(safe_sql, params)
                if params is not None
                else self._conn.execute(safe_sql)
            )
            cols = [desc[0] for desc in rel.description]
            raw_rows = rel.fetchall()
            return cols, [dict(zip(cols, row)) for row in raw_rows]
        cur = (
            self._conn.execute(safe_sql, params)
            if params is not None
            else self._conn.execute(safe_sql)
        )
        cols = [desc[0] for desc in cur.description] if cur.description else []
        return cols, [dict(r) for r in cur.fetchall()]

    def fetch_table_records(self, table_or_view: str) -> tuple[list[str], list[dict[str, Any]]]:
        allowed = set(CANONICAL_TABLES) | set(CANONICAL_VIEWS)
        if table_or_view not in allowed:
            raise ValueError(
                f"Unknown table or view '{table_or_view}'. Expected one of {sorted(allowed)}"
            )
        return self.execute_readonly(f"SELECT * FROM {table_or_view}")

    def fetch_arrow(self, table_or_view: str) -> Any:
        try:
            import pyarrow as pa
        except ImportError as exc:
            raise ImportError(
                "to_arrow() requires optional dependency 'pyarrow'. "
                "Install with: pip install 'ramble[lakehouse]'"
            ) from exc

        allowed = set(CANONICAL_TABLES) | set(CANONICAL_VIEWS)
        if table_or_view not in allowed:
            raise ValueError(f"Unknown table or view: {table_or_view!r}")
        if self.engine_name == "duckdb":
            res = self._conn.execute(f"SELECT * FROM {table_or_view}")
            if hasattr(res, "fetch_arrow_table"):
                return res.fetch_arrow_table()
            if hasattr(res, "arrow"):
                return res.arrow()
        cols, rows = self.fetch_table_records(table_or_view)
        if not rows:
            return pa.table({c: pa.array([], type=pa.string()) for c in cols})
        return pa.Table.from_pylist(rows)

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None


__all__ = [
    "CANONICAL_TABLES",
    "CANONICAL_VIEWS",
    "SchemaOrigin",
    "AnalyticalDataset",
    "load_dataset_from_path",
    "QueryEngine",
]
