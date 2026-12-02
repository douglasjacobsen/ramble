# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Read-only V1ResultsReader protocol & implementations (JSON, SQLite/SQL, BigQuery).

Normative Tier A Contract (RFC 004 Section 4.4 / RFC 002 Section 6.6):
Implementations MUST NEVER issue DDL, ALTER, INSERT, UPDATE, or DELETE statements
against historical Ramble v1 results databases.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from ramble.ir import IR_SCHEMA_VERSION

_FORBIDDEN_SQL_TOKENS = re.compile(
    r"\b(DROP|DELETE|INSERT|UPDATE|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|DETACH|"
    r"MERGE|GRANT|REVOKE|COPY|EXPORT|PRAGMA|EXEC|EXECUTE|CALL|UNION|INTO)\b",
    re.IGNORECASE,
)
_SAFE_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.\-]*$")


class UnsafeQueryError(ValueError):
    """Raised when a baseline query predicate or SQL statement violates read-only safety."""


def validate_safe_predicate(predicate: str | None) -> str | None:
    """Reject DDL/DML/subquery/comment injection in user baseline query predicates."""
    if predicate is None:
        return None
    stripped = predicate.strip()
    if not stripped:
        return None
    if ";" in stripped or "--" in stripped or "/*" in stripped or "*/" in stripped:
        raise UnsafeQueryError(f"Forbidden SQL delimiter/comment in predicate: {predicate!r}")
    if _FORBIDDEN_SQL_TOKENS.search(stripped):
        raise UnsafeQueryError(f"Forbidden SQL keyword in read-only predicate: {predicate!r}")
    if re.search(r"\bSELECT\b", stripped, re.IGNORECASE):
        raise UnsafeQueryError(f"Subqueries are disallowed in predicate: {predicate!r}")
    return stripped


def validate_readonly_select_sql(sql: str) -> str:
    """Assert that a complete SQL query is strictly read-only SELECT (zero DDL/DML)."""
    cleaned = sql.strip().rstrip(";").strip()
    if not cleaned:
        raise UnsafeQueryError("Empty SQL query")
    if ";" in cleaned or "--" in cleaned or "/*" in cleaned or "*/" in cleaned:
        raise UnsafeQueryError("Multiple statements or comments disallowed in read-only query")
    if not re.match(r"^(SELECT|WITH)\b", cleaned, re.IGNORECASE):
        raise UnsafeQueryError(f"Only SELECT/WITH queries are allowed, got: {cleaned[:40]!r}")
    if _FORBIDDEN_SQL_TOKENS.search(cleaned):
        raise UnsafeQueryError(f"Forbidden write/DDL keyword in SQL: {cleaned!r}")
    return cleaned


def _validate_identifier(ident: str) -> str:
    if not _SAFE_IDENT_RE.match(ident):
        raise UnsafeQueryError(f"Unsafe SQL identifier: {ident!r}")
    return ident


def _parse_literal(raw: str) -> Any:
    s = raw.strip()
    if (s.startswith("'") and s.endswith("'")) or (s.startswith('"') and s.endswith('"')):
        return s[1:-1]
    low = s.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low == "null" or low == "none":
        return None
    try:
        if "." in s or "e" in low:
            return float(s)
        return int(s)
    except ValueError:
        return s


def _resolve_field(
    row: Mapping[str, Any], key: str, column_map: Mapping[str, str] | None = None
) -> Any:
    mapped = column_map.get(key, key) if column_map else key
    if mapped in row:
        return row[mapped]
    if key in row:
        return row[key]
    if mapped.startswith("params."):
        sub = mapped[len("params.") :]
        params = row.get("params")
        if isinstance(params, str):
            try:
                params = json.loads(params)
            except json.JSONDecodeError:
                params = {}
        if isinstance(params, Mapping) and sub in params:
            return params[sub]
    if key.startswith("params."):
        sub = key[len("params.") :]
        params = row.get("params")
        if isinstance(params, str):
            try:
                params = json.loads(params)
            except json.JSONDecodeError:
                params = {}
        if isinstance(params, Mapping) and sub in params:
            return params[sub]
        if sub in row:
            return row[sub]
    return None


def evaluate_safe_predicate(
    row: Mapping[str, Any],
    predicate: str | None,
    column_map: Mapping[str, str] | None = None,
) -> bool:
    """Evaluate a validated read-only SQL WHERE predicate against a Python row dict."""
    cleaned = validate_safe_predicate(predicate)
    if cleaned is None:
        return True

    # Support OR clauses of AND clauses of atomic comparisons
    or_parts = re.split(r"\s+OR\s+", cleaned, flags=re.IGNORECASE)
    for or_clause in or_parts:
        and_parts = re.split(r"\s+AND\s+", or_clause.strip(), flags=re.IGNORECASE)
        and_ok = True
        for atom in and_parts:
            a = atom.strip().strip("()")
            if not a:
                continue
            negate = False
            if re.match(r"^NOT\s+", a, re.IGNORECASE):
                negate = True
                a = re.sub(r"^NOT\s+", "", a, count=1, flags=re.IGNORECASE).strip()

            m_null = re.match(
                r"^([A-Za-z_][A-Za-z0-9_.\-]*)\s+IS\s+(NOT\s+)?NULL$", a, re.IGNORECASE
            )
            if m_null:
                val = _resolve_field(row, m_null.group(1), column_map)
                res = (val is not None) if m_null.group(2) else (val is None)
            else:
                m_in = re.match(
                    r"^([A-Za-z_][A-Za-z0-9_.\-]*)\s+(NOT\s+)?IN\s*\(([^)]*)\)$",
                    a,
                    re.IGNORECASE,
                )
                if m_in:
                    val = _resolve_field(row, m_in.group(1), column_map)
                    items = [_parse_literal(p) for p in m_in.group(3).split(",") if p.strip()]
                    res = (val not in items) if m_in.group(2) else (val in items)
                else:
                    m_cmp = re.match(
                        r"^([A-Za-z_][A-Za-z0-9_.\-]*)\s*(=|!=|<>|<=|>=|<|>|LIKE)\s*(.+)$",
                        a,
                        re.IGNORECASE,
                    )
                    if not m_cmp:
                        raise UnsafeQueryError(f"Unsupported predicate clause: {atom!r}")
                    lhs = _resolve_field(row, m_cmp.group(1), column_map)
                    op = m_cmp.group(2).upper()
                    rhs = _parse_literal(m_cmp.group(3))
                    if lhs is None:
                        res = False
                    elif op == "=":
                        res = lhs == rhs or str(lhs) == str(rhs)
                    elif op in ("!=", "<>"):
                        res = lhs != rhs and str(lhs) != str(rhs)
                    elif op == "LIKE":
                        pat = "^" + re.escape(str(rhs)).replace("%", ".*").replace("_", ".") + "$"
                        res = bool(re.match(pat, str(lhs)))
                    else:
                        try:
                            lf, rf = float(lhs), float(rhs)
                            if op == "<":
                                res = lf < rf
                            elif op == "<=":
                                res = lf <= rf
                            elif op == ">":
                                res = lf > rf
                            else:
                                res = lf >= rf
                        except (TypeError, ValueError):
                            res = False
            if negate:
                res = not res
            if not res:
                and_ok = False
                break
        if and_ok:
            return True
    return False


def _normalize_v1_status(raw: Any) -> str:
    s = str(raw or "UNKNOWN").upper()
    if s in ("SUCCESS", "SUCCEEDED"):
        return "SUCCEEDED"
    if s in ("FAILED", "FAILURE", "ERROR"):
        return "FAILED"
    if s in ("CANCELLED", "CANCELED"):
        return "CANCELED"
    if s == "TIMEOUT":
        return "WALLTIME_LIMIT"
    return s


def _to_float_or_none(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return float(val)
    try:
        return float(str(val).strip())
    except (ValueError, TypeError):
        return None


def _records_to_arrow(records: Sequence[Mapping[str, Any]]) -> Any:
    """Convert canonical v1-projected run records to PyArrow Table (or list if pyarrow absent)."""
    try:
        import pyarrow as pa
    except ImportError:
        return list(records)

    if not records:
        return pa.table(
            {
                "schema_version": pa.array([], type=pa.string()),
                "campaign_id": pa.array([], type=pa.string()),
                "run_id": pa.array([], type=pa.string()),
                "application": pa.array([], type=pa.string()),
                "workload": pa.array([], type=pa.string()),
                "system": pa.array([], type=pa.string()),
                "env_hash": pa.array([], type=pa.string()),
                "status": pa.array([], type=pa.string()),
                "params": pa.array([], type=pa.string()),
                "metrics_json": pa.array([], type=pa.string()),
                "end_ts": pa.array([], type=pa.string()),
            }
        )

    cols: dict[str, list[Any]] = {
        "schema_version": [],
        "campaign_id": [],
        "run_id": [],
        "application": [],
        "workload": [],
        "system": [],
        "env_hash": [],
        "status": [],
        "params": [],
        "metrics_json": [],
        "end_ts": [],
    }
    for r in records:
        cols["schema_version"].append(str(r.get("schema_version", IR_SCHEMA_VERSION)))
        cols["campaign_id"].append(str(r.get("campaign_id", "v1_results_db")))
        cols["run_id"].append(str(r.get("run_id", "")))
        cols["application"].append(str(r.get("application", "")))
        cols["workload"].append(str(r.get("workload", "")))
        cols["system"].append(str(r.get("system", "v1_unknown")))
        cols["env_hash"].append(str(r.get("env_hash", "sha256:" + "0" * 64)))
        cols["status"].append(str(r.get("status", "SUCCEEDED")))
        params = r.get("params", {})
        cols["params"].append(
            params if isinstance(params, str) else json.dumps(params, sort_keys=True)
        )
        metrics = r.get("metrics", {})
        cols["metrics_json"].append(
            metrics if isinstance(metrics, str) else json.dumps(metrics, sort_keys=True)
        )
        cols["end_ts"].append(str(r.get("end_ts", "")))
    return pa.table(cols)


@runtime_checkable
class V1ResultsReader(Protocol):
    """Read-only adapter projecting unchanged v1 results DB rows into Ramble 2.0 records."""

    reader_kind: str

    def query_baseline_samples(
        self,
        *,
        uri: str,
        table: str | None,
        metric: str,
        group_by: Sequence[str],
        query: str | None = None,
        rolling_last: int | None = None,
        column_map: dict[str, str] | None = None,
    ) -> dict[tuple[Any, ...], list[float]]:
        """Query grouped baseline metric samples strictly read-only."""

    def read_runs_arrow(
        self,
        *,
        uri: str,
        table: str | None = None,
        where: str | None = None,
        column_map: dict[str, str] | None = None,
        limit: int | None = None,
    ) -> Any:
        """Read projected runs as PyArrow table."""

    def read_runs_records(
        self,
        *,
        uri: str,
        table: str | None = None,
        where: str | None = None,
        column_map: dict[str, str] | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Read projected runs as Python dicts."""


def _group_samples_from_records(
    records: Sequence[Mapping[str, Any]],
    *,
    metric: str,
    group_by: Sequence[str],
    query: str | None = None,
    rolling_last: int | None = None,
    column_map: Mapping[str, str] | None = None,
) -> dict[tuple[Any, ...], list[float]]:
    filtered = [r for r in records if evaluate_safe_predicate(r, query, column_map)]
    # Sort newest first if timestamps present so rolling_last keeps most recent
    filtered.sort(key=lambda r: str(r.get("end_ts", r.get("timestamp", ""))), reverse=True)

    grouped: dict[tuple[Any, ...], list[float]] = {}
    for rec in filtered:
        metrics = rec.get("metrics", {})
        val_raw = metrics.get(metric) if isinstance(metrics, Mapping) else None
        if val_raw is None:
            val_raw = _resolve_field(rec, metric, column_map)
        val = _to_float_or_none(val_raw)
        if val is None:
            continue
        gkey = tuple(_resolve_field(rec, gk, column_map) for gk in group_by)
        bucket = grouped.setdefault(gkey, [])
        if rolling_last is None or len(bucket) < rolling_last:
            bucket.append(val)
    return grouped


# ---------------------------------------------------------------------------
# 1. JsonV1ResultsReader (`json_v1`)
# ---------------------------------------------------------------------------


class JsonV1ResultsReader:
    """Strictly read-only reader for Ramble v1 `results.latest.json` archives."""

    reader_kind = "json_v1"

    def _parse_file(
        self, uri: str, column_map: Mapping[str, str] | None = None
    ) -> list[dict[str, Any]]:
        path_str = uri[len("file://") :] if uri.startswith("file://") else uri
        raw = json.loads(Path(path_str).read_text(encoding="utf-8"))
        exps = raw.get("experiments", []) if isinstance(raw, Mapping) else raw
        records: list[dict[str, Any]] = []
        for idx, exp in enumerate(exps):
            if not isinstance(exp, Mapping):
                continue
            variables = dict(
                exp.get("RAMBLE_VARIABLES") or exp.get("variables") or exp.get("params") or {}
            )
            # Extract FOMs from v1 CONTEXTS structure or flat metrics dict
            metrics: dict[str, float] = {}
            metrics_units: dict[str, str] = {}
            for ctx in exp.get("CONTEXTS", ()):
                if not isinstance(ctx, Mapping):
                    continue
                for fom in ctx.get("foms", ()):
                    if not isinstance(fom, Mapping):
                        continue
                    fname = str(fom.get("name", ""))
                    fval = _to_float_or_none(fom.get("value"))
                    if fname and fval is not None:
                        metrics[fname] = fval
                        if fom.get("units"):
                            metrics_units[fname] = str(fom["units"])
            if isinstance(exp.get("metrics"), Mapping):
                for mk, mv in exp["metrics"].items():
                    fv = _to_float_or_none(mv)
                    if fv is not None:
                        metrics[str(mk)] = fv

            app_name = str(
                exp.get("application_name")
                or variables.get("application_name")
                or exp.get("application")
                or "unknown"
            )
            wl_name = str(
                exp.get("workload_name")
                or variables.get("workload_name")
                or exp.get("workload")
                or "unknown"
            )
            # Propagate common numeric variables cleanly
            for vkey in ("n_nodes", "processes_per_node", "n_ranks", "n_threads", "ppn"):
                if vkey in exp and vkey not in variables:
                    variables[vkey] = exp[vkey]
                elif vkey in variables:
                    try:
                        variables[vkey] = int(variables[vkey])
                    except (ValueError, TypeError):
                        pass

            raw_status = (
                exp.get("EXPERIMENT_STATUS")
                or exp.get("RAMBLE_STATUS")
                or exp.get("status")
                or "SUCCESS"
            )
            rec: dict[str, Any] = {
                "schema_version": IR_SCHEMA_VERSION,
                "campaign_id": str(
                    exp.get("workspace_name") or variables.get("workspace_name") or "v1_json"
                ),
                "run_id": str(exp.get("name") or exp.get("run_id") or f"v1_exp_{idx}"),
                "experiment_name": str(exp.get("name") or f"v1_exp_{idx}"),
                "application": app_name,
                "application_name": app_name,
                "workload": (
                    f"{app_name}.{wl_name}"
                    if "." not in wl_name and app_name != "unknown"
                    else wl_name
                ),
                "workload_name": wl_name,
                "system": str(
                    exp.get("system")
                    or exp.get("cluster")
                    or variables.get("system")
                    or exp.get("node_type")
                    or "v1_local"
                ),
                "env_hash": str(exp.get("env_hash") or "sha256:" + "0" * 64),
                "status": _normalize_v1_status(raw_status),
                "v1_status": str(raw_status),
                "params": variables,
                "metrics": metrics,
                "metrics_units": metrics_units,
                "end_ts": str(exp.get("timestamp") or exp.get("end_ts") or ""),
                "wall_sec": _to_float_or_none(exp.get("wall_sec")),
                "cost_usd": _to_float_or_none(exp.get("cost_usd")),
                "energy_kwh": _to_float_or_none(exp.get("energy_kwh")),
            }
            # Preserve any extra top-level columns for column_map / predicates
            for k, v in exp.items():
                if k not in rec and not isinstance(v, (list, dict)):
                    rec[k] = v
            records.append(rec)
        return records

    def read_runs_records(
        self,
        *,
        uri: str,
        table: str | None = None,
        where: str | None = None,
        column_map: dict[str, str] | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        recs = self._parse_file(uri, column_map)
        filtered = [r for r in recs if evaluate_safe_predicate(r, where, column_map)]
        return filtered[:limit] if limit is not None else filtered

    def read_runs_arrow(
        self,
        *,
        uri: str,
        table: str | None = None,
        where: str | None = None,
        column_map: dict[str, str] | None = None,
        limit: int | None = None,
    ) -> Any:
        return _records_to_arrow(
            self.read_runs_records(
                uri=uri, table=table, where=where, column_map=column_map, limit=limit
            )
        )

    def query_baseline_samples(
        self,
        *,
        uri: str,
        table: str | None,
        metric: str,
        group_by: Sequence[str],
        query: str | None = None,
        rolling_last: int | None = None,
        column_map: dict[str, str] | None = None,
    ) -> dict[tuple[Any, ...], list[float]]:
        recs = self._parse_file(uri, column_map)
        return _group_samples_from_records(
            recs,
            metric=metric,
            group_by=group_by,
            query=query,
            rolling_last=rolling_last,
            column_map=column_map,
        )


# ---------------------------------------------------------------------------
# 2. SqlV1ResultsReader (`sql_v1`) — Strictly Read-Only SQLite / SQL Adapter
# ---------------------------------------------------------------------------


class SqlV1ResultsReader:
    """Strictly read-only SQLite/SQL reader for Ramble v1 `SQLiteUploader` or custom SQL DBs.

    Opens SQLite databases with ``mode=ro`` AND executes ``PRAGMA query_only = ON``
    so no write or DDL can ever occur.
    """

    reader_kind = "sql_v1"

    def __init__(
        self,
        *,
        connection_factory: Callable[[str], Any] | None = None,
    ) -> None:
        self._connection_factory = connection_factory

    def _open_readonly(self, uri: str) -> sqlite3.Connection:
        if self._connection_factory is not None:
            return self._connection_factory(uri)
        path_str = uri
        for prefix in ("sqlite:///", "sqlite://", "file://"):
            if path_str.startswith(prefix):
                path_str = path_str[len(prefix) :]
                break
        conn = sqlite3.connect(f"file:{path_str}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only = ON")
        return conn

    def _load_records(
        self,
        uri: str,
        table: str | None = None,
        column_map: Mapping[str, str] | None = None,
    ) -> list[dict[str, Any]]:
        conn = self._open_readonly(uri)
        try:
            cur = conn.cursor()
            tables = {
                str(r[0])
                for r in cur.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            exp_table = _validate_identifier(table or "experiments")
            if exp_table not in tables:
                raise ValueError(f"Table '{exp_table}' not found in v1 SQL database '{uri}'")

            # Load experiments table via strict SELECT
            exp_sql = validate_readonly_select_sql(f"SELECT * FROM {exp_table}")
            exp_rows = [dict(r) for r in cur.execute(exp_sql).fetchall()]

            # Join Ramble v1 `foms` table if present
            foms_by_exp_id: dict[Any, dict[str, float]] = {}
            foms_by_exp_name: dict[str, dict[str, float]] = {}
            if "foms" in tables:
                fom_sql = validate_readonly_select_sql("SELECT * FROM foms")
                for frow in cur.execute(fom_sql).fetchall():
                    fd = dict(frow)
                    fname = str(fd.get("name", ""))
                    fval = _to_float_or_none(fd.get("value"))
                    if not fname or fval is None:
                        continue
                    if fd.get("experiment_id") is not None:
                        foms_by_exp_id.setdefault(fd["experiment_id"], {})[fname] = fval
                    if fd.get("experiment_name"):
                        foms_by_exp_name.setdefault(str(fd["experiment_name"]), {})[fname] = fval

            records: list[dict[str, Any]] = []
            for idx, erow in enumerate(exp_rows):
                params: dict[str, Any] = {}
                raw_data = erow.get("data")
                if isinstance(raw_data, str) and raw_data.strip().startswith("{"):
                    try:
                        parsed = json.loads(raw_data)
                        if isinstance(parsed.get("RAMBLE_VARIABLES"), Mapping):
                            params.update(parsed["RAMBLE_VARIABLES"])
                    except json.JSONDecodeError:
                        pass
                for col in ("n_nodes", "processes_per_node", "n_ranks", "n_threads"):
                    if col in erow and erow[col] is not None:
                        params[col] = erow[col]
                if "processes_per_node" in params and "ppn" not in params:
                    params["ppn"] = params["processes_per_node"]

                metrics: dict[str, float] = {}
                eid = erow.get("id")
                ename = str(erow.get("name") or f"v1_row_{idx}")
                if eid in foms_by_exp_id:
                    metrics.update(foms_by_exp_id[eid])
                elif ename in foms_by_exp_name:
                    metrics.update(foms_by_exp_name[ename])

                # Also allow flat metric columns via column_map or numeric columns
                if column_map and "metric_value" in column_map and "metric_name" in erow:
                    mv = _to_float_or_none(erow.get(column_map["metric_value"]))
                    if mv is not None:
                        metrics[str(erow["metric_name"])] = mv

                app_name = str(
                    erow.get("application_name") or erow.get("application") or "unknown"
                )
                wl_name = str(erow.get("workload_name") or erow.get("workload") or "unknown")
                rec: dict[str, Any] = dict(erow)
                rec.update(
                    {
                        "schema_version": IR_SCHEMA_VERSION,
                        "campaign_id": str(erow.get("workspace_name") or "v1_sql"),
                        "run_id": ename,
                        "experiment_name": ename,
                        "application": app_name,
                        "application_name": app_name,
                        "workload": (
                            f"{app_name}.{wl_name}"
                            if "." not in wl_name and app_name != "unknown"
                            else wl_name
                        ),
                        "workload_name": wl_name,
                        "system": str(
                            erow.get("system")
                            or erow.get("cluster")
                            or erow.get("node_type")
                            or "v1_sql"
                        ),
                        "env_hash": str(erow.get("env_hash") or "sha256:" + "0" * 64),
                        "status": _normalize_v1_status(erow.get("status", "SUCCESS")),
                        "v1_status": str(erow.get("status", "SUCCESS")),
                        "params": params,
                        "metrics": metrics,
                        "end_ts": str(erow.get("timestamp") or erow.get("end_ts") or ""),
                    }
                )
                records.append(rec)
            return records
        finally:
            conn.close()

    def read_runs_records(
        self,
        *,
        uri: str,
        table: str | None = None,
        where: str | None = None,
        column_map: dict[str, str] | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        recs = self._load_records(uri, table=table, column_map=column_map)
        filtered = [r for r in recs if evaluate_safe_predicate(r, where, column_map)]
        return filtered[:limit] if limit is not None else filtered

    def read_runs_arrow(
        self,
        *,
        uri: str,
        table: str | None = None,
        where: str | None = None,
        column_map: dict[str, str] | None = None,
        limit: int | None = None,
    ) -> Any:
        return _records_to_arrow(
            self.read_runs_records(
                uri=uri, table=table, where=where, column_map=column_map, limit=limit
            )
        )

    def query_baseline_samples(
        self,
        *,
        uri: str,
        table: str | None,
        metric: str,
        group_by: Sequence[str],
        query: str | None = None,
        rolling_last: int | None = None,
        column_map: dict[str, str] | None = None,
    ) -> dict[tuple[Any, ...], list[float]]:
        recs = self._load_records(uri, table=table, column_map=column_map)
        return _group_samples_from_records(
            recs,
            metric=metric,
            group_by=group_by,
            query=query,
            rolling_last=rolling_last,
            column_map=column_map,
        )


# ---------------------------------------------------------------------------
# 3. BigQueryV1ResultsReader (`bigquery_v1`) — Strictly Read-Only SELECT
# ---------------------------------------------------------------------------


class BigQueryV1ResultsReader:
    """Read-only BigQuery reader for unchanged Ramble v1 results datasets (`bq://proj.dataset`).

    Accepts a pluggable `query_executor` (for testing or custom clients) or lazily
    instantiates `google.cloud.bigquery.Client` (`ramble[cloud]`). Every executed SQL
    statement passes `validate_readonly_select_sql` guaranteeing zero DDL or writes.
    """

    reader_kind = "bigquery_v1"

    def __init__(
        self,
        *,
        client: Any = None,
        query_executor: Callable[[str], Sequence[Mapping[str, Any]]] | None = None,
    ) -> None:
        self._client = client
        self._query_executor = query_executor
        self.executed_queries: list[str] = []

    def _parse_bq_uri(self, uri: str, table: str | None) -> tuple[str, str]:
        cleaned = uri[len("bq://") :] if uri.startswith("bq://") else uri
        cleaned = cleaned.strip("/")
        parts = cleaned.split(".")
        if len(parts) == 3:
            return f"{parts[0]}.{parts[1]}", _validate_identifier(parts[2])
        if len(parts) == 2:
            tbl = _validate_identifier(table or "experiments")
            return f"{parts[0]}.{parts[1]}", tbl
        raise ValueError(f"Expected BigQuery URI 'bq://project.dataset[.table]', got {uri!r}")

    def _run_readonly_sql(self, sql: str) -> list[dict[str, Any]]:
        safe_sql = validate_readonly_select_sql(sql)
        self.executed_queries.append(safe_sql)
        if self._query_executor is not None:
            return [dict(r) for r in self._query_executor(safe_sql)]
        if self._client is None:
            try:
                from google.cloud import bigquery  # type: ignore[import-not-found]
            except ImportError as exc:
                raise ImportError(
                    "BigQueryV1ResultsReader requires 'google-cloud-bigquery'. "
                    "Install with: pip install 'ramble[cloud]'"
                ) from exc
            self._client = bigquery.Client()
        job = self._client.query(safe_sql)
        return [dict(row) for row in job.result()]

    def read_runs_records(
        self,
        *,
        uri: str,
        table: str | None = None,
        where: str | None = None,
        column_map: dict[str, str] | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        dataset_fqn, tbl = self._parse_bq_uri(uri, table)
        safe_where = validate_safe_predicate(where)
        sql = f"SELECT * FROM `{dataset_fqn}.{tbl}`"
        if safe_where:
            sql += f" WHERE {safe_where}"
        if limit is not None:
            sql += f" LIMIT {int(limit)}"
        rows = self._run_readonly_sql(sql)
        records: list[dict[str, Any]] = []
        for idx, row in enumerate(rows):
            params: dict[str, Any] = {}
            for col in ("n_nodes", "processes_per_node", "n_ranks", "n_threads"):
                if col in row and row[col] is not None:
                    params[col] = row[col]
            if isinstance(row.get("params"), Mapping):
                params.update(row["params"])
            metrics: dict[str, float] = {}
            if isinstance(row.get("metrics"), Mapping):
                for mk, mv in row["metrics"].items():
                    fv = _to_float_or_none(mv)
                    if fv is not None:
                        metrics[str(mk)] = fv
            elif row.get("fom_name") is not None and row.get("fom_value") is not None:
                fv = _to_float_or_none(row["fom_value"])
                if fv is not None:
                    metrics[str(row["fom_name"])] = fv
            if column_map and "metric_value" in column_map:
                mv = _to_float_or_none(row.get(column_map["metric_value"]))
                mname = str(row.get(column_map.get("metric_name", "fom_name"), "metric"))
                if mv is not None:
                    metrics[mname] = mv

            app_name = str(row.get("application_name") or row.get("application") or "unknown")
            wl_name = str(row.get("workload_name") or row.get("workload") or "unknown")
            rec = dict(row)
            rec.update(
                {
                    "schema_version": IR_SCHEMA_VERSION,
                    "campaign_id": str(row.get("workspace_name") or dataset_fqn),
                    "run_id": str(row.get("name") or row.get("run_id") or f"bq_row_{idx}"),
                    "application": app_name,
                    "workload": (
                        f"{app_name}.{wl_name}"
                        if "." not in wl_name and app_name != "unknown"
                        else wl_name
                    ),
                    "system": str(
                        row.get("system")
                        or row.get("cluster")
                        or row.get("node_type")
                        or "bigquery_v1"
                    ),
                    "env_hash": str(row.get("env_hash") or "sha256:" + "0" * 64),
                    "status": _normalize_v1_status(row.get("status", "SUCCESS")),
                    "params": params,
                    "metrics": metrics,
                    "end_ts": str(row.get("timestamp") or row.get("end_ts") or ""),
                }
            )
            records.append(rec)
        return records

    def read_runs_arrow(
        self,
        *,
        uri: str,
        table: str | None = None,
        where: str | None = None,
        column_map: dict[str, str] | None = None,
        limit: int | None = None,
    ) -> Any:
        return _records_to_arrow(
            self.read_runs_records(
                uri=uri, table=table, where=where, column_map=column_map, limit=limit
            )
        )

    def query_baseline_samples(
        self,
        *,
        uri: str,
        table: str | None,
        metric: str,
        group_by: Sequence[str],
        query: str | None = None,
        rolling_last: int | None = None,
        column_map: dict[str, str] | None = None,
    ) -> dict[tuple[Any, ...], list[float]]:
        recs = self.read_runs_records(uri=uri, table=table, where=query, column_map=column_map)
        return _group_samples_from_records(
            recs,
            metric=metric,
            group_by=group_by,
            query=None,  # already applied safely in WHERE
            rolling_last=rolling_last,
            column_map=column_map,
        )


# ---------------------------------------------------------------------------
# Reader Registry
# ---------------------------------------------------------------------------

_BUILTIN_V1_READERS: dict[str, V1ResultsReader] = {
    "json_v1": JsonV1ResultsReader(),
    "sql_v1": SqlV1ResultsReader(),
    "bigquery_v1": BigQueryV1ResultsReader(),
}


def register_v1_results_reader(kind: str, reader: V1ResultsReader) -> None:
    _BUILTIN_V1_READERS[kind] = reader


def get_v1_results_reader(
    kind: str,
    overrides: Mapping[str, V1ResultsReader] | None = None,
) -> V1ResultsReader:
    if overrides and kind in overrides:
        return overrides[kind]
    if kind in _BUILTIN_V1_READERS:
        return _BUILTIN_V1_READERS[kind]
    raise KeyError(
        f"Unknown V1ResultsReader '{kind}'. Registered readers: {sorted(_BUILTIN_V1_READERS)}"
    )


__all__ = [
    "UnsafeQueryError",
    "validate_safe_predicate",
    "validate_readonly_select_sql",
    "evaluate_safe_predicate",
    "V1ResultsReader",
    "JsonV1ResultsReader",
    "SqlV1ResultsReader",
    "BigQueryV1ResultsReader",
    "register_v1_results_reader",
    "get_v1_results_reader",
]
