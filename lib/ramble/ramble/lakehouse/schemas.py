# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Canonical 7-table Apache Arrow / Parquet schemas & metadata for `ramble.lakehouse`.

Implements RFC 002 Section 6.2. Imports `pyarrow` gracefully so pure-stdlib SQLite
fallback mode (ADR-15) functions cleanly when `ramble[lakehouse]` is not installed.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any

from ramble.ir.types import IR_SCHEMA_VERSION
from ramble.state.models import parse_utc_iso, utc_now

SCHEMA_VERSION: str = IR_SCHEMA_VERSION

TABLE_NAMES: tuple[str, ...] = (
    "campaigns",
    "runs",
    "attempts",
    "metrics_summary",
    "metrics_timeseries",
    "assertions",
    "artifacts",
)

VIEW_NAMES: tuple[str, ...] = (
    "v_active_runs",
    "v_timeseries_stitched",
    "v_latest_attempts",
    "v_runs_wide",
    "v_artifacts_active",
    "v_baseline_metrics",
    "v_v1_results_export",
)

LOW_CARDINALITY_STRING_COLUMNS: frozenset[str] = frozenset(
    {
        "schema_version",
        "mode",
        "status",
        "system",
        "workload",
        "application",
        "scheduler_backend",
        "fault_class",
        "metric_name",
        "unit",
        "context",
        "source",
        "fom_context",
        "fom_type",
        "scope",
        "assertion_type",
        "test_method",
        "role",
        "storage_mode",
        "fingerprint_scheme",
        "materialize_mode",
    }
)

# Canonical ordered column definitions (pure Python, independent of pyarrow)
TABLE_COLUMNS: dict[str, tuple[str, ...]] = {
    "campaigns": (
        "schema_version",
        "campaign_id",
        "name",
        "mode",
        "ir_json",
        "state_store_uri",
        "git_sha",
        "git_dirty",
        "created_at",
        "updated_at",
        "status",
        "tags",
        "metadata_json",
    ),
    "runs": (
        "schema_version",
        "run_id",
        "parent_run_id",
        "campaign_id",
        "frontier_id",
        "application",
        "workload",
        "experiment_name",
        "system",
        "env_hash",
        "params",
        "status",
        "attempts",
        "start_ts",
        "end_ts",
        "wall_sec",
        "cost_usd",
        "energy_kwh",
        "prov_artifact_id",
        "materialize_mode",
        "ir_sha256",
        "tags",
        "updated_at",
    ),
    "attempts": (
        "schema_version",
        "campaign_id",
        "run_id",
        "attempt",
        "status",
        "scheduler_job_id",
        "scheduler_backend",
        "nodes",
        "excluded_nodes",
        "exit_code",
        "fault_class",
        "fault_detail",
        "start_ts",
        "end_ts",
        "queue_wait_sec",
        "wall_sec",
        "checkpoint_ref",
        "work_dir",
        "host_topology_hash",
        "updated_at",
    ),
    "metrics_summary": (
        "schema_version",
        "campaign_id",
        "run_id",
        "attempt",
        "metric_name",
        "value",
        "value_str",
        "unit",
        "context",
        "source",
        "fom_context",
        "fom_type",
        "higher_is_better",
        "recorded_at",
    ),
    "metrics_timeseries": (
        "schema_version",
        "campaign_id",
        "run_id",
        "attempt",
        "step",
        "timestamp",
        "wall_rel_sec",
        "metric_name",
        "value",
        "unit",
        "context",
        "source",
        "scope",
        "entity_id",
    ),
    "assertions": (
        "schema_version",
        "assertion_id",
        "run_id",
        "campaign_id",
        "assertion_name",
        "assertion_type",
        "scope",
        "status",
        "metric_name",
        "observed",
        "expected",
        "observed_str",
        "expected_str",
        "test_method",
        "p_value",
        "ci_low",
        "ci_high",
        "effect_size",
        "effect_size_pct",
        "sample_n",
        "n_baseline",
        "n_candidate",
        "baseline_ref",
        "message",
        "evaluated_at",
    ),
    "artifacts": (
        "schema_version",
        "artifact_id",
        "campaign_id",
        "run_id",
        "attempt",
        "name",
        "role",
        "storage_mode",
        "fingerprint_scheme",
        "sha256_or_fingerprint",
        "uri",
        "media_type",
        "size_bytes",
        "croissant_uri",
        "retention_policy",
        "metadata",
        "status",
        "created_at",
        "pruned_at",
        "updated_at",
    ),
}

# Exact DuckDB SQL types for generating typed empty views when a table has 0 Parquet files yet
DUCKDB_COLUMN_TYPES: dict[str, tuple[tuple[str, str], ...]] = {
    "campaigns": (
        ("schema_version", "VARCHAR"),
        ("campaign_id", "VARCHAR"),
        ("name", "VARCHAR"),
        ("mode", "VARCHAR"),
        ("ir_json", "VARCHAR"),
        ("state_store_uri", "VARCHAR"),
        ("git_sha", "VARCHAR"),
        ("git_dirty", "BOOLEAN"),
        ("created_at", "TIMESTAMPTZ"),
        ("updated_at", "TIMESTAMPTZ"),
        ("status", "VARCHAR"),
        ("tags", "MAP(VARCHAR, VARCHAR)"),
        ("metadata_json", "VARCHAR"),
    ),
    "runs": (
        ("schema_version", "VARCHAR"),
        ("run_id", "VARCHAR"),
        ("parent_run_id", "VARCHAR"),
        ("campaign_id", "VARCHAR"),
        ("frontier_id", "VARCHAR"),
        ("application", "VARCHAR"),
        ("workload", "VARCHAR"),
        ("experiment_name", "VARCHAR"),
        ("system", "VARCHAR"),
        ("env_hash", "VARCHAR"),
        ("params", "VARCHAR"),
        ("status", "VARCHAR"),
        ("attempts", "INTEGER"),
        ("start_ts", "TIMESTAMPTZ"),
        ("end_ts", "TIMESTAMPTZ"),
        ("wall_sec", "DOUBLE"),
        ("cost_usd", "DOUBLE"),
        ("energy_kwh", "DOUBLE"),
        ("prov_artifact_id", "VARCHAR"),
        ("materialize_mode", "VARCHAR"),
        ("ir_sha256", "VARCHAR"),
        ("tags", "MAP(VARCHAR, VARCHAR)"),
        ("updated_at", "TIMESTAMPTZ"),
    ),
    "attempts": (
        ("schema_version", "VARCHAR"),
        ("campaign_id", "VARCHAR"),
        ("run_id", "VARCHAR"),
        ("attempt", "INTEGER"),
        ("status", "VARCHAR"),
        ("scheduler_job_id", "VARCHAR"),
        ("scheduler_backend", "VARCHAR"),
        ("nodes", "VARCHAR[]"),
        ("excluded_nodes", "VARCHAR[]"),
        ("exit_code", "INTEGER"),
        ("fault_class", "VARCHAR"),
        ("fault_detail", "VARCHAR"),
        ("start_ts", "TIMESTAMPTZ"),
        ("end_ts", "TIMESTAMPTZ"),
        ("queue_wait_sec", "DOUBLE"),
        ("wall_sec", "DOUBLE"),
        ("checkpoint_ref", "VARCHAR"),
        ("work_dir", "VARCHAR"),
        ("host_topology_hash", "VARCHAR"),
        ("updated_at", "TIMESTAMPTZ"),
    ),
    "metrics_summary": (
        ("schema_version", "VARCHAR"),
        ("campaign_id", "VARCHAR"),
        ("run_id", "VARCHAR"),
        ("attempt", "INTEGER"),
        ("metric_name", "VARCHAR"),
        ("value", "DOUBLE"),
        ("value_str", "VARCHAR"),
        ("unit", "VARCHAR"),
        ("context", "VARCHAR"),
        ("source", "VARCHAR"),
        ("fom_context", "VARCHAR"),
        ("fom_type", "VARCHAR"),
        ("higher_is_better", "BOOLEAN"),
        ("recorded_at", "TIMESTAMPTZ"),
    ),
    "metrics_timeseries": (
        ("schema_version", "VARCHAR"),
        ("campaign_id", "VARCHAR"),
        ("run_id", "VARCHAR"),
        ("attempt", "INTEGER"),
        ("step", "BIGINT"),
        ("timestamp", "TIMESTAMPTZ"),
        ("wall_rel_sec", "DOUBLE"),
        ("metric_name", "VARCHAR"),
        ("value", "DOUBLE"),
        ("unit", "VARCHAR"),
        ("context", "VARCHAR"),
        ("source", "VARCHAR"),
        ("scope", "VARCHAR"),
        ("entity_id", "VARCHAR"),
    ),
    "assertions": (
        ("schema_version", "VARCHAR"),
        ("assertion_id", "VARCHAR"),
        ("run_id", "VARCHAR"),
        ("campaign_id", "VARCHAR"),
        ("assertion_name", "VARCHAR"),
        ("assertion_type", "VARCHAR"),
        ("scope", "VARCHAR"),
        ("status", "VARCHAR"),
        ("metric_name", "VARCHAR"),
        ("observed", "DOUBLE"),
        ("expected", "DOUBLE"),
        ("observed_str", "VARCHAR"),
        ("expected_str", "VARCHAR"),
        ("test_method", "VARCHAR"),
        ("p_value", "DOUBLE"),
        ("ci_low", "DOUBLE"),
        ("ci_high", "DOUBLE"),
        ("effect_size", "DOUBLE"),
        ("effect_size_pct", "DOUBLE"),
        ("sample_n", "INTEGER"),
        ("n_baseline", "INTEGER"),
        ("n_candidate", "INTEGER"),
        ("baseline_ref", "VARCHAR"),
        ("message", "VARCHAR"),
        ("evaluated_at", "TIMESTAMPTZ"),
    ),
    "artifacts": (
        ("schema_version", "VARCHAR"),
        ("artifact_id", "VARCHAR"),
        ("campaign_id", "VARCHAR"),
        ("run_id", "VARCHAR"),
        ("attempt", "INTEGER"),
        ("name", "VARCHAR"),
        ("role", "VARCHAR"),
        ("storage_mode", "VARCHAR"),
        ("fingerprint_scheme", "VARCHAR"),
        ("sha256_or_fingerprint", "VARCHAR"),
        ("uri", "VARCHAR"),
        ("media_type", "VARCHAR"),
        ("size_bytes", "BIGINT"),
        ("croissant_uri", "VARCHAR"),
        ("retention_policy", "VARCHAR"),
        ("metadata", "VARCHAR"),
        ("status", "VARCHAR"),
        ("created_at", "TIMESTAMPTZ"),
        ("pruned_at", "TIMESTAMPTZ"),
        ("updated_at", "TIMESTAMPTZ"),
    ),
}

_TIMESTAMP_COLUMNS: frozenset[str] = frozenset(
    {
        "created_at",
        "updated_at",
        "start_ts",
        "end_ts",
        "recorded_at",
        "timestamp",
        "evaluated_at",
        "pruned_at",
    }
)

_JSON_STRING_COLUMNS: frozenset[str] = frozenset(
    {
        "ir_json",
        "metadata_json",
        "params",
        "retention_policy",
        "metadata",
    }
)

_MAP_COLUMNS: frozenset[str] = frozenset({"tags"})
_LIST_COLUMNS: frozenset[str] = frozenset({"nodes", "excluded_nodes"})


def has_pyarrow() -> bool:
    """Return True if `pyarrow` is importable in the current environment."""
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        return False
    return True


def has_duckdb() -> bool:
    """Return True if `duckdb` is importable in the current environment."""
    try:
        import duckdb  # noqa: F401
    except ImportError:
        return False
    return True


def run_bucket(run_id: str) -> str:
    """Compute Lustre-safe 256-way hex bucket (`00`..`ff`) for high-scale timeseries."""
    return hashlib.sha256(run_id.encode("utf-8")).hexdigest()[:2]


def _coerce_ts(val: Any) -> datetime | None:
    if val is None:
        return None
    if isinstance(val, datetime):
        if val.tzinfo is None:
            return val.replace(tzinfo=timezone.utc)
        return val.astimezone(timezone.utc)
    return parse_utc_iso(str(val))


def _coerce_json_str(val: Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, str):
        return val
    return json.dumps(val, separators=(",", ":"), sort_keys=True)


def _coerce_tags_dict(val: Any) -> dict[str, str] | None:
    if val is None:
        return None
    if isinstance(val, str):
        parsed = json.loads(val)
        return {str(k): str(v) for k, v in parsed.items()} if isinstance(parsed, Mapping) else {}
    if isinstance(val, Mapping):
        return {str(k): str(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        out: dict[str, str] = {}
        for item in val:
            if isinstance(item, (list, tuple)) and len(item) == 2:
                out[str(item[0])] = str(item[1])
            else:
                out[str(item)] = "true"
        return out
    return None


def _coerce_str_list(val: Any) -> list[str] | None:
    if val is None:
        return None
    if isinstance(val, str):
        parsed = json.loads(val)
        return [str(x) for x in parsed] if isinstance(parsed, list) else [val]
    return [str(x) for x in val]


def normalize_table_row(table_name: str, row: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize a dictionary into canonical Python types matching `table_name` schema."""
    if table_name not in TABLE_COLUMNS:
        raise ValueError(f"Unknown lakehouse table: {table_name!r}")
    now = utc_now()
    out: dict[str, Any] = {}
    for col in TABLE_COLUMNS[table_name]:
        val = row.get(col)
        if col == "schema_version":
            out[col] = str(val or SCHEMA_VERSION)
        elif col in _TIMESTAMP_COLUMNS:
            ts = _coerce_ts(val)
            if ts is None and col in (
                "created_at",
                "updated_at",
                "recorded_at",
                "timestamp",
                "evaluated_at",
            ):
                ts = now
            out[col] = ts
        elif col in _JSON_STRING_COLUMNS:
            if col == "params" and val is None:
                out[col] = "{}"
            elif col == "ir_json" and val is None:
                out[col] = "{}"
            else:
                out[col] = _coerce_json_str(val)
        elif col in _MAP_COLUMNS:
            out[col] = _coerce_tags_dict(val)
        elif col in _LIST_COLUMNS:
            out[col] = _coerce_str_list(val)
        elif col == "attempts" and table_name == "runs":
            out[col] = int(val) if val is not None else 0
        elif col in ("git_dirty", "higher_is_better"):
            out[col] = bool(val) if val is not None else None
        else:
            out[col] = val
    return out


# Optional PyArrow schemas (RFC 002 Section 6.2)
try:
    import pyarrow as pa

    UTC_TS: Any = pa.timestamp("us", tz="UTC")
    JSON_META: dict[bytes, bytes] = {b"ARROW:extension:name": b"arrow.json"}

    CAMPAIGNS_SCHEMA: Any = pa.schema(
        [
            pa.field("schema_version", pa.string(), nullable=False),
            pa.field("campaign_id", pa.string(), nullable=False),
            pa.field("name", pa.string(), nullable=False),
            pa.field("mode", pa.string(), nullable=False),
            pa.field("ir_json", pa.string(), nullable=False, metadata=JSON_META),
            pa.field("state_store_uri", pa.string(), nullable=False),
            pa.field("git_sha", pa.string(), nullable=True),
            pa.field("git_dirty", pa.bool_(), nullable=True),
            pa.field("created_at", UTC_TS, nullable=False),
            pa.field("updated_at", UTC_TS, nullable=False),
            pa.field("status", pa.string(), nullable=False),
            pa.field("tags", pa.map_(pa.string(), pa.string()), nullable=True),
            pa.field("metadata_json", pa.string(), nullable=True, metadata=JSON_META),
        ],
        metadata={b"ramble.schema_version": b"2.0.0", b"ramble.table": b"campaigns"},
    )

    RUNS_SCHEMA: Any = pa.schema(
        [
            pa.field("schema_version", pa.string(), nullable=False),
            pa.field("run_id", pa.string(), nullable=False),
            pa.field("parent_run_id", pa.string(), nullable=True),
            pa.field("campaign_id", pa.string(), nullable=False),
            pa.field("frontier_id", pa.string(), nullable=True),
            pa.field("application", pa.string(), nullable=True),
            pa.field("workload", pa.string(), nullable=False),
            pa.field("experiment_name", pa.string(), nullable=True),
            pa.field("system", pa.string(), nullable=False),
            pa.field("env_hash", pa.string(), nullable=False),
            pa.field("params", pa.string(), nullable=False, metadata=JSON_META),
            pa.field("status", pa.string(), nullable=False),
            pa.field("attempts", pa.int32(), nullable=False),
            pa.field("start_ts", UTC_TS, nullable=True),
            pa.field("end_ts", UTC_TS, nullable=True),
            pa.field("wall_sec", pa.float64(), nullable=True),
            pa.field("cost_usd", pa.float64(), nullable=True),
            pa.field("energy_kwh", pa.float64(), nullable=True),
            pa.field("prov_artifact_id", pa.string(), nullable=True),
            pa.field("materialize_mode", pa.string(), nullable=True),
            pa.field("ir_sha256", pa.string(), nullable=True),
            pa.field("tags", pa.map_(pa.string(), pa.string()), nullable=True),
            pa.field("updated_at", UTC_TS, nullable=False),
        ],
        metadata={b"ramble.schema_version": b"2.0.0", b"ramble.table": b"runs"},
    )

    ATTEMPTS_SCHEMA: Any = pa.schema(
        [
            pa.field("schema_version", pa.string(), nullable=False),
            pa.field("campaign_id", pa.string(), nullable=False),
            pa.field("run_id", pa.string(), nullable=False),
            pa.field("attempt", pa.int32(), nullable=False),
            pa.field("status", pa.string(), nullable=False),
            pa.field("scheduler_job_id", pa.string(), nullable=True),
            pa.field("scheduler_backend", pa.string(), nullable=True),
            pa.field("nodes", pa.list_(pa.string()), nullable=True),
            pa.field("excluded_nodes", pa.list_(pa.string()), nullable=True),
            pa.field("exit_code", pa.int32(), nullable=True),
            pa.field("fault_class", pa.string(), nullable=True),
            pa.field("fault_detail", pa.string(), nullable=True),
            pa.field("start_ts", UTC_TS, nullable=True),
            pa.field("end_ts", UTC_TS, nullable=True),
            pa.field("queue_wait_sec", pa.float64(), nullable=True),
            pa.field("wall_sec", pa.float64(), nullable=True),
            pa.field("checkpoint_ref", pa.string(), nullable=True),
            pa.field("work_dir", pa.string(), nullable=True),
            pa.field("host_topology_hash", pa.string(), nullable=True),
            pa.field("updated_at", UTC_TS, nullable=False),
        ],
        metadata={b"ramble.schema_version": b"2.0.0", b"ramble.table": b"attempts"},
    )

    METRICS_SUMMARY_SCHEMA: Any = pa.schema(
        [
            pa.field("schema_version", pa.string(), nullable=False),
            pa.field("campaign_id", pa.string(), nullable=False),
            pa.field("run_id", pa.string(), nullable=False),
            pa.field("attempt", pa.int32(), nullable=True),
            pa.field("metric_name", pa.string(), nullable=False),
            pa.field("value", pa.float64(), nullable=True),
            pa.field("value_str", pa.string(), nullable=True),
            pa.field("unit", pa.string(), nullable=True),
            pa.field("context", pa.string(), nullable=False),
            pa.field("source", pa.string(), nullable=False),
            pa.field("fom_context", pa.string(), nullable=True),
            pa.field("fom_type", pa.string(), nullable=True),
            pa.field("higher_is_better", pa.bool_(), nullable=True),
            pa.field("recorded_at", UTC_TS, nullable=False),
        ],
        metadata={b"ramble.schema_version": b"2.0.0", b"ramble.table": b"metrics_summary"},
    )

    METRICS_TIMESERIES_SCHEMA: Any = pa.schema(
        [
            pa.field("schema_version", pa.string(), nullable=False),
            pa.field("campaign_id", pa.string(), nullable=False),
            pa.field("run_id", pa.string(), nullable=False),
            pa.field("attempt", pa.int32(), nullable=False),
            pa.field("step", pa.int64(), nullable=True),
            pa.field("timestamp", UTC_TS, nullable=False),
            pa.field("wall_rel_sec", pa.float64(), nullable=True),
            pa.field("metric_name", pa.string(), nullable=False),
            pa.field("value", pa.float64(), nullable=False),
            pa.field("unit", pa.string(), nullable=True),
            pa.field("context", pa.string(), nullable=False),
            pa.field("source", pa.string(), nullable=False),
            pa.field("scope", pa.string(), nullable=False),
            pa.field("entity_id", pa.string(), nullable=True),
        ],
        metadata={b"ramble.schema_version": b"2.0.0", b"ramble.table": b"metrics_timeseries"},
    )

    ASSERTIONS_SCHEMA: Any = pa.schema(
        [
            pa.field("schema_version", pa.string(), nullable=False),
            pa.field("assertion_id", pa.string(), nullable=False),
            pa.field("run_id", pa.string(), nullable=True),
            pa.field("campaign_id", pa.string(), nullable=False),
            pa.field("assertion_name", pa.string(), nullable=False),
            pa.field("assertion_type", pa.string(), nullable=False),
            pa.field("scope", pa.string(), nullable=False),
            pa.field("status", pa.string(), nullable=False),
            pa.field("metric_name", pa.string(), nullable=True),
            pa.field("observed", pa.float64(), nullable=True),
            pa.field("expected", pa.float64(), nullable=True),
            pa.field("observed_str", pa.string(), nullable=True),
            pa.field("expected_str", pa.string(), nullable=True),
            pa.field("test_method", pa.string(), nullable=True),
            pa.field("p_value", pa.float64(), nullable=True),
            pa.field("ci_low", pa.float64(), nullable=True),
            pa.field("ci_high", pa.float64(), nullable=True),
            pa.field("effect_size", pa.float64(), nullable=True),
            pa.field("effect_size_pct", pa.float64(), nullable=True),
            pa.field("sample_n", pa.int32(), nullable=True),
            pa.field("n_baseline", pa.int32(), nullable=True),
            pa.field("n_candidate", pa.int32(), nullable=True),
            pa.field("baseline_ref", pa.string(), nullable=True),
            pa.field("message", pa.string(), nullable=True),
            pa.field("evaluated_at", UTC_TS, nullable=False),
        ],
        metadata={b"ramble.schema_version": b"2.0.0", b"ramble.table": b"assertions"},
    )

    ARTIFACTS_SCHEMA: Any = pa.schema(
        [
            pa.field("schema_version", pa.string(), nullable=False),
            pa.field("artifact_id", pa.string(), nullable=False),
            pa.field("campaign_id", pa.string(), nullable=False),
            pa.field("run_id", pa.string(), nullable=True),
            pa.field("attempt", pa.int32(), nullable=True),
            pa.field("name", pa.string(), nullable=True),
            pa.field("role", pa.string(), nullable=False),
            pa.field("storage_mode", pa.string(), nullable=False),
            pa.field("fingerprint_scheme", pa.string(), nullable=False),
            pa.field("sha256_or_fingerprint", pa.string(), nullable=False),
            pa.field("uri", pa.string(), nullable=False),
            pa.field("media_type", pa.string(), nullable=True),
            pa.field("size_bytes", pa.int64(), nullable=True),
            pa.field("croissant_uri", pa.string(), nullable=True),
            pa.field("retention_policy", pa.string(), nullable=True, metadata=JSON_META),
            pa.field("metadata", pa.string(), nullable=True, metadata=JSON_META),
            pa.field("status", pa.string(), nullable=False),
            pa.field("created_at", UTC_TS, nullable=False),
            pa.field("pruned_at", UTC_TS, nullable=True),
            pa.field("updated_at", UTC_TS, nullable=False),
        ],
        metadata={b"ramble.schema_version": b"2.0.0", b"ramble.table": b"artifacts"},
    )

    ALL_TABLE_SCHEMAS: dict[str, Any] = {
        "campaigns": CAMPAIGNS_SCHEMA,
        "runs": RUNS_SCHEMA,
        "attempts": ATTEMPTS_SCHEMA,
        "metrics_summary": METRICS_SUMMARY_SCHEMA,
        "metrics_timeseries": METRICS_TIMESERIES_SCHEMA,
        "assertions": ASSERTIONS_SCHEMA,
        "artifacts": ARTIFACTS_SCHEMA,
    }
except ImportError:  # pragma: no cover - stdlib-only environment
    UTC_TS = None
    JSON_META = {b"ARROW:extension:name": b"arrow.json"}
    CAMPAIGNS_SCHEMA = None
    RUNS_SCHEMA = None
    ATTEMPTS_SCHEMA = None
    METRICS_SUMMARY_SCHEMA = None
    METRICS_TIMESERIES_SCHEMA = None
    ASSERTIONS_SCHEMA = None
    ARTIFACTS_SCHEMA = None
    ALL_TABLE_SCHEMAS = {}


__all__ = [
    "SCHEMA_VERSION",
    "TABLE_NAMES",
    "VIEW_NAMES",
    "LOW_CARDINALITY_STRING_COLUMNS",
    "TABLE_COLUMNS",
    "DUCKDB_COLUMN_TYPES",
    "UTC_TS",
    "JSON_META",
    "CAMPAIGNS_SCHEMA",
    "RUNS_SCHEMA",
    "ATTEMPTS_SCHEMA",
    "METRICS_SUMMARY_SCHEMA",
    "METRICS_TIMESERIES_SCHEMA",
    "ASSERTIONS_SCHEMA",
    "ARTIFACTS_SCHEMA",
    "ALL_TABLE_SCHEMAS",
    "has_pyarrow",
    "has_duckdb",
    "run_bucket",
    "normalize_table_row",
]
