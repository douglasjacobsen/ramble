# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Deterministic Lakehouse -> Ramble v1 Results Projection (Tier A Zero-Schema-Change Contract).

Implements RFC 002 Section 6.6:
- `V1ResultsPayload` & `project_v1_results()` project identically from DuckDB
  (`v_v1_results_export`) OR pure-stdlib SQLite fallback (`_catalog/catalog_fallback.sqlite`)
  into Ramble v1's exact `results.latest.json` / `ramble.uploader.format_data()` format.
- Guarantees ZERO external v1 Results DB schema changes (`experiments`, `foms`, `metadata`,
  `experiments_metadata`, `software` with `additionalProperties: False`).
- Preserves hardware-only runs (runs with no `fom`/`eval`/`train` summary metrics still appear
  with `CONTEXTS: []` via the `met_v1` CTE).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ramble.lakehouse.duckdb_catalog import LakehouseCatalog, duckdb_query_dicts, open_catalog
from ramble.lakehouse.schemas import TABLE_NAMES, has_duckdb
from ramble.lakehouse.sqlite_fallback import SqliteFallbackCatalog

_VALID_V1_FOM_TYPES: frozenset[str] = frozenset(
    {"THROUGHPUT", "TIME", "MEASURE", "CATEGORY", "INFO", "UNDEFINED"}
)


def _parse_json_maybe(val: Any) -> Any:
    if val is None:
        return None
    if isinstance(val, (dict, list)):
        return val
    if isinstance(val, str):
        text = val.strip()
        if not text:
            return None
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return None
    return None


def _coerce_int(val: Any, default: int = 1) -> int:
    if val is None or isinstance(val, bool):
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _format_context_display_name(context_name: str) -> str:
    if context_name == "null":
        return "default (null) context"
    return f"{context_name} context"


def _normalize_fom_value(value_str: Any, value_num: Any) -> str:
    if value_str is not None:
        # Ensure identical float string formatting between DuckDB and SQLite when
        # value_str came from SQL CAST(value AS VARCHAR/TEXT)
        if value_num is not None:
            try:
                parsed = float(value_str)
                if parsed == float(value_num) and str(value_str).strip() in (
                    str(float(value_num)),
                    str(int(float(value_num))) if float(value_num).is_integer() else "",
                ):
                    return str(float(value_num))
            except (TypeError, ValueError):
                pass
        return str(value_str)
    if value_num is not None:
        return str(float(value_num))
    return ""


def _normalize_tags(raw_tags: Any) -> list[str]:
    parsed = _parse_json_maybe(raw_tags) if isinstance(raw_tags, str) else raw_tags
    if isinstance(parsed, Mapping):
        out: list[str] = []
        for k in sorted(parsed.keys()):
            v = parsed[k]
            if v in (True, "true", "True", "1", ""):
                out.append(str(k))
            else:
                out.append(f"{k}={v}")
        return out
    if isinstance(parsed, list):
        return sorted(str(x) for x in parsed)
    return []


def _normalize_software(raw_software: Any) -> dict[str, list[dict[str, str]]]:
    if not isinstance(raw_software, Mapping):
        return {}
    out: dict[str, list[dict[str, str]]] = {}
    for pkg_mgr in sorted(raw_software.keys()):
        pkgs = raw_software[pkg_mgr]
        if not isinstance(pkgs, list):
            continue
        cleaned: list[dict[str, str]] = []
        for pkg in pkgs:
            if not isinstance(pkg, Mapping) or not pkg.get("name"):
                continue
            cleaned.append(
                {
                    "name": str(pkg["name"]),
                    "version": str(pkg.get("version") or ""),
                    "compiler": str(pkg.get("compiler") or ""),
                    "compiler_version": str(pkg.get("compiler_version") or ""),
                    "target": str(pkg.get("target") or ""),
                    "variants": str(pkg.get("variants") or ""),
                }
            )
        if cleaned:
            out[str(pkg_mgr)] = cleaned
    return out


@dataclass(frozen=True, slots=True)
class V1ResultsPayload:
    """Exact Ramble v1 `results.latest.json` / `ramble.uploader` payload (RFC 002 Sec 6.6)."""

    experiments: list[dict[str, Any]]
    workspace_name: str
    workspace_hash: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    ramble_version: str = "2.0.0"

    def to_v1_dict(self) -> dict[str, Any]:
        """Serialize to Ramble v1 results dict consumed by `ramble.uploader.format_data()`."""
        ws_hash = (
            self.workspace_hash
            or hashlib.sha256(self.workspace_name.encode("utf-8")).hexdigest()[:16]
        )
        payload: dict[str, Any] = {
            "workspace_name": self.workspace_name,
            "workspace_hash": ws_hash,
            "ramble_version": self.ramble_version,
            "experiments": self.experiments,
        }
        if self.metadata:
            payload["metadata"] = dict(self.metadata)
        return payload


def _build_payload_from_rows(
    export_rows: list[dict[str, Any]],
    campaign_ir_map: Mapping[str, dict[str, Any]],
    *,
    campaign_rows: Sequence[Mapping[str, Any]] = (),
) -> V1ResultsPayload:
    if not export_rows:
        if campaign_rows:
            camp0 = min(
                campaign_rows,
                key=lambda r: str(r.get("campaign_id") or ""),
            )
            ws_name = str(camp0.get("name") or "ramble_workspace")
            cid0 = str(camp0.get("campaign_id") or "")
            ir0 = campaign_ir_map.get(cid0, {})
            v1_c0 = ir0.get("v1_compat") if isinstance(ir0.get("v1_compat"), Mapping) else {}
            if not isinstance(v1_c0, Mapping):
                v1_c0 = {}
            ws_hash0 = str(
                v1_c0.get("workspace_hash")
                or hashlib.sha256(f"{ws_name}:{cid0}".encode("utf-8")).hexdigest()[:16]
            )
            ws_meta0: dict[str, Any] = {}
            if isinstance(v1_c0.get("benchpark_metadata"), Mapping):
                for k, v in sorted(v1_c0["benchpark_metadata"].items()):
                    ws_meta0[str(k)] = str(v)
            return V1ResultsPayload(
                experiments=[],
                workspace_name=ws_name,
                workspace_hash=ws_hash0,
                metadata=ws_meta0,
                ramble_version="2.0.0",
            )
        return V1ResultsPayload(
            experiments=[],
            workspace_name="unknown",
            workspace_hash=hashlib.sha256(b"unknown").hexdigest()[:16],
        )

    # Sort deterministically so DuckDB and SQLite fallback produce byte-identical JSON
    export_rows = sorted(
        export_rows,
        key=lambda r: (
            str(r.get("campaign_id") or ""),
            str(r.get("run_id") or ""),
            str(r.get("fom_context") or "null"),
            str(r.get("fom_name") or ""),
            str(r.get("fom_origin") or ""),
            str(r.get("fom_units") or ""),
        ),
    )

    first = export_rows[0]
    workspace_name = str(first.get("workspace_name") or "ramble_workspace")
    first_cid = str(first.get("campaign_id") or "")
    first_ir = campaign_ir_map.get(first_cid, {})
    first_v1_compat = _parse_json_maybe(first.get("v1_compat_json")) or (
        first_ir.get("v1_compat") if isinstance(first_ir.get("v1_compat"), Mapping) else {}
    )
    if not isinstance(first_v1_compat, Mapping):
        first_v1_compat = {}

    ws_hash = str(
        first_v1_compat.get("workspace_hash")
        or hashlib.sha256(f"{workspace_name}:{first_cid}".encode("utf-8")).hexdigest()[:16]
    )
    ws_metadata: dict[str, Any] = {}
    if isinstance(first_v1_compat.get("benchpark_metadata"), Mapping):
        for k, v in sorted(first_v1_compat["benchpark_metadata"].items()):
            ws_metadata[str(k)] = str(v)

    # Group rows by (campaign_id, run_id)
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in export_rows:
        key = (str(row["campaign_id"]), str(row["run_id"]))
        grouped.setdefault(key, []).append(row)

    experiments: list[dict[str, Any]] = []
    for (cid, rid), rows in sorted(grouped.items()):
        head = rows[0]
        exp_ws_name = str(head.get("workspace_name") or workspace_name)
        exp_name = str(head.get("experiment_name") or rid)
        workload_name = str(head.get("workload_name") or "unknown")
        application_name = str(head.get("application_name") or workload_name)
        status = str(head.get("ramble_status") or "UNRESOLVED")
        n_attempts = _coerce_int(head.get("n_attempts"), default=1)

        params_raw = _parse_json_maybe(head.get("ramble_variables_json"))
        params: dict[str, Any] = dict(params_raw) if isinstance(params_raw, Mapping) else {}

        # Extract resource integers required by ramble.uploader.Experiment
        n_nodes = _coerce_int(params.get("n_nodes"), default=1)
        processes_per_node = _coerce_int(params.get("processes_per_node"), default=1)
        n_ranks = _coerce_int(params.get("n_ranks"), default=n_nodes * processes_per_node)
        n_threads = _coerce_int(params.get("n_threads"), default=1)

        ramble_vars: dict[str, Any] = dict(sorted(params.items()))
        ramble_vars["workspace_name"] = exp_ws_name
        ramble_vars.setdefault("n_nodes", n_nodes)
        ramble_vars.setdefault("processes_per_node", processes_per_node)
        ramble_vars.setdefault("n_ranks", n_ranks)
        ramble_vars.setdefault("n_threads", n_threads)

        # Extract optional v1 SOFTWARE inventory from campaign IR / v1_compat
        v1_compat = _parse_json_maybe(head.get("v1_compat_json")) or {}
        if not isinstance(v1_compat, Mapping):
            v1_compat = {}
        camp_ir = campaign_ir_map.get(cid, {})
        sw_by_exp = v1_compat.get("software_by_experiment")
        if isinstance(sw_by_exp, Mapping) and exp_name in sw_by_exp:
            software_src = sw_by_exp[exp_name]
        else:
            software_src = v1_compat.get("software")
        if software_src is None and isinstance(camp_ir, Mapping):
            for ir_exp in camp_ir.get("experiments", []) or []:
                if isinstance(ir_exp, Mapping) and ir_exp.get("run_id") == rid:
                    exp_v1 = ir_exp.get("v1_compat")
                    if isinstance(exp_v1, Mapping) and exp_v1.get("software"):
                        software_src = exp_v1["software"]
                    break
        software = _normalize_software(software_src)

        # Group FOMs by fom_context (hw-only runs have fom_name is None -> CONTEXTS=[])
        contexts_map: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            fom_name = row.get("fom_name")
            if fom_name is None:
                continue
            ctx_name = str(row.get("fom_context") or "null")
            fom_type_raw = str(row.get("fom_type") or "MEASURE").upper()
            fom_type = fom_type_raw if fom_type_raw in _VALID_V1_FOM_TYPES else "MEASURE"
            origin_raw = str(row.get("fom_origin") or "application")
            is_app_origin = origin_raw in (
                "regex",
                "sdk",
                "parser",
                "application",
                application_name,
            )
            fom_entry = {
                "name": str(fom_name),
                "value": _normalize_fom_value(row.get("fom_value"), row.get("fom_value_num")),
                "units": str(row.get("fom_units") or ""),
                "origin": application_name if is_app_origin else origin_raw,
                "origin_type": "application" if is_app_origin else "modifier",
                "fom_type": fom_type,
            }
            contexts_map.setdefault(ctx_name, []).append(fom_entry)

        contexts_list = [
            {
                "name": ctx_name,
                "display_name": _format_context_display_name(ctx_name),
                "foms": foms,
            }
            for ctx_name, foms in sorted(contexts_map.items())
        ]

        exp_dict: dict[str, Any] = {
            "name": exp_name,
            "application_name": application_name,
            "workload_name": workload_name,
            "RAMBLE_STATUS": status,
            "EXPERIMENT_STATUS": status,
            "N_REPEATS": n_attempts,
            "n_nodes": n_nodes,
            "processes_per_node": processes_per_node,
            "n_ranks": n_ranks,
            "n_threads": n_threads,
            "CONTEXTS": contexts_list,
            "SOFTWARE": software,
            "RAMBLE_VARIABLES": ramble_vars,
            "RAMBLE_RAW_VARIABLES": dict(ramble_vars),
            "TAGS": _normalize_tags(head.get("experiment_tags")),
        }
        experiments.append(exp_dict)

    return V1ResultsPayload(
        experiments=experiments,
        workspace_name=workspace_name,
        workspace_hash=ws_hash,
        metadata=ws_metadata,
        ramble_version="2.0.0",
    )


def project_v1_results(
    lakehouse_root: Path | str,
    *,
    campaign_id: str | None = None,
    run_ids: Sequence[str] | None = None,
    prefer_duckdb: bool = True,
) -> V1ResultsPayload:
    """Deterministically project Lakehouse state into Ramble v1 results format.

    Produces identical `V1ResultsPayload` dicts across both DuckDB (`v_v1_results_export`)
    and pure-stdlib SQLite fallback (`_catalog/catalog_fallback.sqlite`).

    When `run_ids` is provided, projects ONLY rows whose `run_id` is in `run_ids` while
    preserving the campaign's `workspace_name`, `workspace_hash`, and `metadata` even if
    the filtered set is empty.
    """
    root = Path(lakehouse_root).expanduser().resolve()
    catalog = LakehouseCatalog(root, prefer_duckdb=prefer_duckdb)
    allowed_run_ids: set[str] | None = (
        {str(rid) for rid in run_ids} if run_ids is not None else None
    )
    use_duckdb = (
        prefer_duckdb
        and has_duckdb()
        and any(
            (root / "tables" / "v2" / t).exists()
            and any((root / "tables" / "v2" / t).rglob("*.parquet"))
            for t in TABLE_NAMES
        )
    )

    if use_duckdb:
        conn = open_catalog(root)
        try:
            if campaign_id is not None:
                c_rows = duckdb_query_dicts(
                    conn,
                    "SELECT campaign_id, name, ir_json FROM campaigns WHERE campaign_id = ?",
                    (campaign_id,),
                )
                export_rows = (
                    []
                    if allowed_run_ids is not None and not allowed_run_ids
                    else duckdb_query_dicts(
                        conn,
                        "SELECT * FROM v_v1_results_export WHERE campaign_id = ?",
                        (campaign_id,),
                    )
                )
            else:
                c_rows = duckdb_query_dicts(
                    conn, "SELECT campaign_id, name, ir_json FROM campaigns"
                )
                export_rows = (
                    []
                    if allowed_run_ids is not None and not allowed_run_ids
                    else duckdb_query_dicts(conn, "SELECT * FROM v_v1_results_export")
                )
        finally:
            conn.close()
        if allowed_run_ids is not None:
            export_rows = [r for r in export_rows if str(r.get("run_id") or "") in allowed_run_ids]
        campaign_ir_map = {
            str(r["campaign_id"]): (_parse_json_maybe(r.get("ir_json")) or {}) for r in c_rows
        }
        return _build_payload_from_rows(export_rows, campaign_ir_map, campaign_rows=c_rows)

    sqlite_cat = SqliteFallbackCatalog(root)
    if sqlite_cat.exists():
        if campaign_id is not None:
            c_rows_dict = sqlite_cat.query(
                "SELECT campaign_id, name, ir_json FROM campaigns WHERE campaign_id = ?",
                (campaign_id,),
            )
            export_rows = (
                []
                if allowed_run_ids is not None and not allowed_run_ids
                else sqlite_cat.query(
                    "SELECT * FROM v_v1_results_export WHERE campaign_id = ?",
                    (campaign_id,),
                )
            )
        else:
            c_rows_dict = sqlite_cat.query("SELECT campaign_id, name, ir_json FROM campaigns")
            export_rows = (
                []
                if allowed_run_ids is not None and not allowed_run_ids
                else sqlite_cat.query("SELECT * FROM v_v1_results_export")
            )
        if allowed_run_ids is not None:
            export_rows = [r for r in export_rows if str(r.get("run_id") or "") in allowed_run_ids]
        campaign_ir_map = {
            str(r["campaign_id"]): (_parse_json_maybe(r.get("ir_json")) or {}) for r in c_rows_dict
        }
        return _build_payload_from_rows(export_rows, campaign_ir_map, campaign_rows=c_rows_dict)

    # Empty catalog fallback
    del catalog
    return _build_payload_from_rows([], {})


__all__ = ["V1ResultsPayload", "project_v1_results"]
