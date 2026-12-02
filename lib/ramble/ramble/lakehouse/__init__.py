# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Ramble 2.0 Unified Arrow/Parquet + DuckDB Result Lakehouse & Dual Materialization.

Supports both `ramble[lakehouse]` (`pyarrow` + `duckdb`) and air-gapped pure-stdlib
SQLite fallback (`_catalog/catalog_fallback.sqlite`, ADR-15), plus deterministic
zero-schema-change v1 results projection (`v1_export.project_v1_results`).
"""

from __future__ import annotations

from ramble.lakehouse.analyze_ingest import (
    extract_foms_from_experiment,
    ingest_v1_results_to_lakehouse,
    render_v1_results_files,
    render_v1_results_text,
)
from ramble.lakehouse.duckdb_catalog import (
    DUCKDB_VIEWS_SQL_PATH,
    LakehouseCatalog,
    duckdb_query_dicts,
    open_catalog,
)
from ramble.lakehouse.inventory_store import (
    DEFAULT_INVENTORY_FILENAME,
    INVENTORY_INDEX_FILENAME,
    INVENTORY_INDEX_SCHEMA_VERSION,
    CatalogCASInventoryStore,
    is_lazy_inventory_workspace,
)
from ramble.lakehouse.materializer import (
    DEFAULT_SCRATCH_ROOT_PRIORITY,
    MaterializationConfig,
    finalize_attempt_scratch,
    materialize_frontier_eager,
    materialize_frontier_lazy,
    materialize_run_on_demand,
    render_execute_experiment_script,
    resolve_experiment_run_dir,
    resolve_materialization_mode,
    resolve_scratch_root,
    stage_attempt_scratch,
)
from ramble.lakehouse.schemas import (
    ALL_TABLE_SCHEMAS,
    ARTIFACTS_SCHEMA,
    ASSERTIONS_SCHEMA,
    ATTEMPTS_SCHEMA,
    CAMPAIGNS_SCHEMA,
    DUCKDB_COLUMN_TYPES,
    LOW_CARDINALITY_STRING_COLUMNS,
    METRICS_SUMMARY_SCHEMA,
    METRICS_TIMESERIES_SCHEMA,
    RUNS_SCHEMA,
    SCHEMA_VERSION,
    TABLE_COLUMNS,
    TABLE_NAMES,
    VIEW_NAMES,
    has_duckdb,
    has_pyarrow,
    normalize_table_row,
    run_bucket,
)
from ramble.lakehouse.sqlite_fallback import (
    SQLITE_LAKEHOUSE_DDL,
    SqliteFallbackCatalog,
)
from ramble.lakehouse.v1_export import V1ResultsPayload, project_v1_results
from ramble.lakehouse.writer import (
    DEFAULT_COMPACTION_GC_GRACE_SEC,
    DEFAULT_HIGH_SCALE_RUN_THRESHOLD,
    LakehouseWriter,
    clean_materialized_dirs,
    prune_superseded_staging,
    retire_superseded_staging_campaigns,
)

__all__ = [
    # Schemas
    "SCHEMA_VERSION",
    "TABLE_NAMES",
    "VIEW_NAMES",
    "LOW_CARDINALITY_STRING_COLUMNS",
    "TABLE_COLUMNS",
    "DUCKDB_COLUMN_TYPES",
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
    # Writer & Compactor
    "DEFAULT_HIGH_SCALE_RUN_THRESHOLD",
    "DEFAULT_COMPACTION_GC_GRACE_SEC",
    "LakehouseWriter",
    "retire_superseded_staging_campaigns",
    "prune_superseded_staging",
    "clean_materialized_dirs",
    # DuckDB & SQLite Catalogs
    "DUCKDB_VIEWS_SQL_PATH",
    "duckdb_query_dicts",
    "open_catalog",
    "LakehouseCatalog",
    "SQLITE_LAKEHOUSE_DDL",
    "SqliteFallbackCatalog",
    # Tier A v1 Export & Analysis Ingestion
    "V1ResultsPayload",
    "project_v1_results",
    "extract_foms_from_experiment",
    "ingest_v1_results_to_lakehouse",
    "render_v1_results_text",
    "render_v1_results_files",
    # Catalog/CAS Inventory Store (Lazy Workspaces)
    "INVENTORY_INDEX_SCHEMA_VERSION",
    "INVENTORY_INDEX_FILENAME",
    "DEFAULT_INVENTORY_FILENAME",
    "is_lazy_inventory_workspace",
    "CatalogCASInventoryStore",
    # Dual Materialization (ADR-06)
    "DEFAULT_SCRATCH_ROOT_PRIORITY",
    "MaterializationConfig",
    "resolve_materialization_mode",
    "resolve_scratch_root",
    "resolve_experiment_run_dir",
    "render_execute_experiment_script",
    "materialize_frontier_eager",
    "materialize_frontier_lazy",
    "stage_attempt_scratch",
    "finalize_attempt_scratch",
    "materialize_run_on_demand",
]
