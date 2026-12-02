# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""DuckDB catalog & unified Lakehouse query surface with stdlib SQLite fallback.

Implements RFC 002 Section 6.3: opens an in-memory or persistent DuckDB catalog over
the 7 Parquet tables and binds all 7 canonical deduplicated views + all 6 derived
analytical views (`v_timeseries_stitched`, `v_latest_attempts`, `v_runs_wide`,
`v_artifacts_active`, `v_baseline_metrics`, `v_v1_results_export`).
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from ramble.lakehouse.schemas import DUCKDB_COLUMN_TYPES, TABLE_NAMES, has_duckdb
from ramble.lakehouse.sqlite_fallback import SqliteFallbackCatalog

DUCKDB_VIEWS_SQL_PATH: Path = Path(__file__).resolve().parent / "sql" / "duckdb_views_v2.sql"


def _has_parquet_files(lakehouse_root: Path, table_name: str) -> bool:
    tdir = lakehouse_root / "tables" / "v2" / table_name
    if not tdir.exists():
        return False
    return any(tdir.rglob("*.parquet"))


def _empty_raw_view_sql(table_name: str) -> str:
    cols = ", ".join(
        f"CAST(NULL AS {dtype}) AS {col}" for col, dtype in DUCKDB_COLUMN_TYPES[table_name]
    )
    return f"CREATE OR REPLACE VIEW raw_{table_name} AS SELECT {cols} WHERE FALSE;"


def _split_sql_statements(sql_text: str) -> list[str]:
    stmts: list[str] = []
    buf: list[str] = []
    for line in sql_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("--"):
            continue
        buf.append(line)
        if stripped.endswith(";"):
            stmts.append("\n".join(buf))
            buf = []
    if buf:
        stmts.append("\n".join(buf))
    return stmts


def _has_mixed_hive_partitions(lakehouse_root: Path, table_name: str) -> bool:
    """Return True if Parquet files under `table_name` mix different Hive partition key sets
    (e.g., standard `run_id=` and high-scale `run_bucket=` partitions in `metrics_timeseries`)."""
    tdir = lakehouse_root / "tables" / "v2" / table_name
    if not tdir.exists():
        return False
    seen_key_sets: set[tuple[str, ...]] = set()
    for pfile in tdir.rglob("*.parquet"):
        rel_parts = pfile.relative_to(tdir).parts[:-1]
        keys = tuple(p.split("=", 1)[0] for p in rel_parts if "=" in p)
        seen_key_sets.add(keys)
        if len(seen_key_sets) > 1:
            return True
    return False


def duckdb_query_dicts(
    conn: Any,
    sql: str,
    params: Sequence[Any] = (),
) -> list[dict[str, Any]]:
    """Execute a DuckDB SQL query and return list of dicts without requiring `pytz`."""
    try:
        import pyarrow as pa

        rel = conn.sql(sql, params=list(params)) if params else conn.sql(sql)
        tbl = rel.to_arrow_table()
        map_cols = {f.name for f in tbl.schema if pa.types.is_map(f.type)}
        rows: list[dict[str, Any]] = tbl.to_pylist()
        if map_cols:
            for row in rows:
                for col in map_cols:
                    val = row.get(col)
                    if isinstance(val, list):
                        row[col] = {str(k): v for k, v in val}
        return rows
    except ImportError:
        rel = conn.execute(sql, list(params)) if params else conn.execute(sql)
        cols = [d[0] for d in (rel.description or ())]
        return [dict(zip(cols, row)) for row in rel.fetchall()]


def open_catalog(
    lakehouse_root: Path | str,
    *,
    persist_catalog: bool = False,
    read_only: bool = False,
) -> Any:
    """Open a DuckDB connection with all 7 canonical tables & 6 derived views registered."""
    try:
        import duckdb
    except ImportError as exc:
        raise ImportError(
            "DuckDB catalog requires `duckdb` "
            "(install ramble[lakehouse] or use SqliteFallbackCatalog)"
        ) from exc

    root = Path(lakehouse_root).expanduser().resolve()
    if persist_catalog:
        db_path = root / "_catalog" / "catalog.duckdb"
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = duckdb.connect(str(db_path), read_only=read_only)
    else:
        conn = duckdb.connect(":memory:")

    conn.execute("SET TimeZone = 'UTC'")

    if read_only and persist_catalog:
        return conn

    raw_sql = DUCKDB_VIEWS_SQL_PATH.read_text(encoding="utf-8")
    rendered_sql = raw_sql.replace("${LAKEHOUSE_ROOT}", root.as_posix().replace("'", "''"))
    statements = _split_sql_statements(rendered_sql)

    for stmt in statements:
        # For raw_<table> views, substitute typed empty view when 0 Parquet files exist,
        # or disable hive_partitioning when mixed partition keys (run_id=/run_bucket=) exist.
        substituted = False
        for tname in TABLE_NAMES:
            marker = f"CREATE OR REPLACE VIEW raw_{tname} AS"
            if stmt.lstrip().startswith(marker):
                if not _has_parquet_files(root, tname):
                    conn.execute(_empty_raw_view_sql(tname))
                    substituted = True
                elif _has_mixed_hive_partitions(root, tname):
                    conn.execute(
                        stmt.replace("hive_partitioning = true", "hive_partitioning = false")
                    )
                    substituted = True
                break
        if not substituted:
            conn.execute(stmt)

    return conn


class LakehouseCatalog:
    """Unified read facade selecting DuckDB over Parquet or stdlib SQLite fallback."""

    def __init__(
        self,
        lakehouse_root: Path | str,
        *,
        prefer_duckdb: bool = True,
    ) -> None:
        self._root = Path(lakehouse_root).expanduser().resolve()
        self._prefer_duckdb = prefer_duckdb
        self._sqlite = SqliteFallbackCatalog(self._root)
        self._session_depth: int = 0
        self._session_backend: str | None = None
        self._session_conn: Any | None = None

    @property
    def root(self) -> Path:
        return self._root

    def backend_name(self) -> str:
        has_any_parquet = any(_has_parquet_files(self._root, t) for t in TABLE_NAMES)
        if self._prefer_duckdb and has_duckdb() and has_any_parquet:
            return "duckdb"
        if self._sqlite.exists():
            return "sqlite"
        if self._prefer_duckdb and has_duckdb():
            return "duckdb"
        return "sqlite"

    @contextmanager
    def session(self) -> Iterator[LakehouseCatalog]:
        """Reuse one opened read-only catalog connection across multiple queries.

        Nestable. Outside a session, each `query()` opens and closes a fresh connection
        so concurrent appends remain immediately visible.
        """
        if self._session_depth == 0:
            backend = self.backend_name()
            if backend == "duckdb":
                self._session_conn = open_catalog(self._root)
            else:
                self._session_conn = self._sqlite.open_readonly()
            self._session_backend = backend
        self._session_depth += 1
        try:
            yield self
        finally:
            self._session_depth -= 1
            if self._session_depth == 0:
                conn = self._session_conn
                self._session_conn = None
                self._session_backend = None
                if conn is not None:
                    conn.close()

    def query(self, sql: str, params: Sequence[Any] = ()) -> list[dict[str, Any]]:
        """Execute a read-only SQL query and return list of column->value dicts."""
        if self._session_conn is not None:
            if self._session_backend == "duckdb":
                return duckdb_query_dicts(self._session_conn, sql, params)
            cur = self._session_conn.execute(sql, tuple(params))
            return [dict(row) for row in cur.fetchall()]
        if self.backend_name() == "duckdb":
            conn = open_catalog(self._root)
            try:
                return duckdb_query_dicts(conn, sql, params)
            finally:
                conn.close()
        return self._sqlite.query(sql, params)


__all__ = [
    "DUCKDB_VIEWS_SQL_PATH",
    "duckdb_query_dicts",
    "open_catalog",
    "LakehouseCatalog",
]
