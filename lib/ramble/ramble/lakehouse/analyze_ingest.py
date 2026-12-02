# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Lakehouse FOM extraction, v1 results mirroring, and v1 results file rendering.

Provides the Lakehouse primitives supporting `ramble on --where` and
`ramble workspace analyze` (both lazy v2 and classic eager v1 workspaces):
- `extract_foms_from_experiment`: evaluates `ExperimentIR` regex extractors (+ optional
  `extra_foms`) against log text and emits `metrics_summary`-ready rows (including an
  optional `context="runtime"` `wall_sec` row excluded from v1 FOMs by `met_v1`).
- `ingest_v1_results_to_lakehouse`: mirrors a classic Ramble v1 `ws.results` dict
  cleanly and idempotently into `.ramble/lakehouse/` (`campaigns`, `runs`,
  `metrics_summary`), preserving active `campaign_id` and existing `run_id`s.
- `render_v1_results_files` / `render_v1_results_text`: renders Ramble v1-compatible
  `results.<YYYYMMDD-HHMMSS>.<ext>` and `results.latest.<ext>` (`txt`, `json`, `yaml`).

Hard ADR-15 rule: Python 3.10+ stdlib imports at module top (optional YAML dumper
imported lazily inside `render_v1_results_files`).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from ramble.ir.ids import derive_static_run_id
from ramble.ir.models import ExperimentIR
from ramble.lakehouse.duckdb_catalog import LakehouseCatalog
from ramble.lakehouse.schemas import SCHEMA_VERSION
from ramble.lakehouse.sqlite_fallback import SqliteFallbackCatalog
from ramble.lakehouse.v1_export import V1ResultsPayload
from ramble.lakehouse.writer import (
    LakehouseWriter,
    _as_utc_dt,
    _discover_active_campaign_id,
    _has_any_parquet,
)
from ramble.state.models import utc_now

_VALID_V1_FOM_TYPES: frozenset[str] = frozenset(
    {"THROUGHPUT", "TIME", "MEASURE", "CATEGORY", "INFO", "UNDEFINED"}
)

_V1_STATUS_TO_V2: dict[str, str] = {
    "SUCCESS": "SUCCEEDED",
    "SUCCEEDED": "SUCCEEDED",
    "FAILED": "FAILED",
    "SETUP": "STAGING",
    "STAGING": "STAGING",
    "CANCELED": "CANCELED",
    "CANCELLED": "CANCELED",
    "RUNNING": "RUNNING",
    "EARLY_STOPPED": "EARLY_STOPPED",
}

_FORMAT_EXTENSIONS: dict[str, tuple[str, str]] = {
    "text": ("text", "txt"),
    "txt": ("text", "txt"),
    "json": ("json", "json"),
    "yaml": ("yaml", "yaml"),
    "yml": ("yaml", "yaml"),
}


def _normalize_fom_type(raw: Any) -> str:
    if raw is None:
        return "MEASURE"
    text = getattr(raw, "name", str(raw))
    upper = str(text).strip().upper()
    if "." in upper:
        upper = upper.rsplit(".", 1)[-1]
    return upper if upper in _VALID_V1_FOM_TYPES else "MEASURE"


def _default_higher_is_better(fom_type: str, explicit: bool | None) -> bool | None:
    if explicit is not None:
        return bool(explicit)
    if fom_type == "THROUGHPUT":
        return True
    if fom_type == "TIME":
        return False
    return None


def _parse_finite_float(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def _deterministic_campaign_id(workspace_name: str, workspace_hash: str) -> str:
    """Derive a deterministic RFC 9562 UUIDv7 matching `CAMPAIGN_ID_RE`."""
    digest = hashlib.sha256(f"ramble-v1-results:{workspace_name}:{workspace_hash}".encode("utf-8"))
    raw_int = int.from_bytes(digest.digest()[:16], "big")
    # Set RFC 9562 version=7 and variant=0b10
    raw_int = (raw_int & ~(0xF << 76)) | (0x7 << 76)
    raw_int = (raw_int & ~(0x3 << 62)) | (0x2 << 62)
    return str(uuid.UUID(int=raw_int))


@dataclass(frozen=True, slots=True)
class _CompiledFomSpec:
    name: str
    pattern: re.Pattern[str]
    group_name: str | int | None
    unit: str
    fom_type: str
    higher_is_better: bool | None
    context_name: str | None
    context_pattern: re.Pattern[str] | None
    context_format: str | None
    source: str
    context: str


def _compile_regex_safe(raw_pattern: str | None) -> re.Pattern[str] | None:
    if not raw_pattern:
        return None
    try:
        return re.compile(str(raw_pattern))
    except re.error:
        return None


def _build_compiled_specs(
    exp: ExperimentIR,
    extra_foms: Sequence[Mapping[str, Any]],
) -> list[_CompiledFomSpec]:
    specs: list[_CompiledFomSpec] = []

    raw_extractors = list(getattr(exp.workload, "metric_extractors", ()) or ())
    # Support duck-typed `.foms` attribute if provided by custom test objects
    raw_foms_attr = getattr(exp.workload, "foms", ()) or ()
    for ext in (*raw_extractors, *raw_foms_attr):
        if isinstance(ext, Mapping):
            extra_foms = [*extra_foms, ext]
            continue
        src = str(getattr(ext, "source", "regex") or "regex")
        if src != "regex":
            continue
        pat_str = getattr(ext, "pattern", None) or getattr(ext, "regex", None)
        compiled = _compile_regex_safe(pat_str)
        if compiled is None:
            continue
        fom_type = _normalize_fom_type(getattr(ext, "fom_type", "MEASURE"))
        hib = _default_higher_is_better(fom_type, getattr(ext, "higher_is_better", None))
        ctx_pat = _compile_regex_safe(
            getattr(ext, "fom_context_regex", None) or getattr(ext, "context_regex", None)
        )
        ctx_name = getattr(ext, "fom_context_name", None) or getattr(ext, "context_name", None)
        params = getattr(ext, "params", None)
        ctx_fmt = (
            str(params["context_format"])
            if isinstance(params, Mapping) and params.get("context_format")
            else None
        )
        specs.append(
            _CompiledFomSpec(
                name=str(getattr(ext, "name", "")),
                pattern=compiled,
                group_name=getattr(ext, "group_name", None) or getattr(ext, "group", None),
                unit=str(getattr(ext, "unit", None) or getattr(ext, "units", None) or ""),
                fom_type=fom_type,
                higher_is_better=hib,
                context_name=str(ctx_name) if ctx_name else None,
                context_pattern=ctx_pat,
                context_format=ctx_fmt,
                source=src,
                context=str(getattr(ext, "context", "fom") or "fom"),
            )
        )

    for item in extra_foms:
        if not isinstance(item, Mapping):
            continue
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        pat_raw = item.get("regex") if item.get("regex") is not None else item.get("pattern")
        compiled = _compile_regex_safe(str(pat_raw) if pat_raw is not None else None)
        if compiled is None:
            continue
        fom_type = _normalize_fom_type(item.get("fom_type", "MEASURE"))
        raw_hib = item.get("higher_is_better")
        hib = _default_higher_is_better(fom_type, bool(raw_hib) if raw_hib is not None else None)
        ctx_re_raw = item.get("context_regex") or item.get("fom_context_regex")
        ctx_pat = _compile_regex_safe(str(ctx_re_raw) if ctx_re_raw else None)
        ctx_name_raw = item.get("context_name") or item.get("fom_context_name")
        ctx_fmt_raw = item.get("context_format") or item.get("output_format")
        grp_raw = item.get("group") if item.get("group") is not None else item.get("group_name")
        grp: str | int | None
        if isinstance(grp_raw, bool) or grp_raw is None:
            grp = None
        elif isinstance(grp_raw, str):
            grp = grp_raw.strip() or None
        elif isinstance(grp_raw, int):
            grp = grp_raw
        else:
            grp = None
        unit_raw = item.get("units") if item.get("units") is not None else item.get("unit")
        origin_raw = item.get("origin") if item.get("origin") is not None else item.get("source")
        origin_type_raw = str(item.get("origin_type") or "").strip().lower()
        origin_str = str(origin_raw).strip() if origin_raw is not None else ""
        if origin_type_raw == "application" or origin_str in (
            "",
            "application",
            "regex",
            exp.workload.application,
        ):
            resolved_source = "regex"
        else:
            resolved_source = origin_str
        cat_raw = item.get("category") if item.get("category") is not None else item.get("context")
        specs.append(
            _CompiledFomSpec(
                name=name,
                pattern=compiled,
                group_name=grp,
                unit=str(unit_raw or ""),
                fom_type=fom_type,
                higher_is_better=hib,
                context_name=str(ctx_name_raw) if ctx_name_raw else None,
                context_pattern=ctx_pat,
                context_format=str(ctx_fmt_raw) if ctx_fmt_raw else None,
                source=resolved_source,
                context=str(cat_raw or "fom"),
            )
        )

    return specs


def _extract_group_value(match: re.Match[str], group_name: str | int | None) -> str:
    if group_name is not None:
        try:
            val = match.group(group_name)
            if val is not None:
                return str(val).strip()
        except (IndexError, KeyError):
            pass
    gd = match.groupdict()
    if gd:
        for val in gd.values():
            if val is not None:
                return str(val).strip()
    groups = match.groups()
    if groups:
        for val in groups:
            if val is not None:
                return str(val).strip()
    return str(match.group(0)).strip()


def _format_context_match(spec: _CompiledFomSpec, match: re.Match[str]) -> str:
    gd = match.groupdict()
    if spec.context_format and gd:
        try:
            return spec.context_format.format(**gd).strip()
        except (KeyError, ValueError, IndexError):
            pass
    if gd:
        non_empty = [str(v).strip() for v in gd.values() if v is not None and str(v).strip()]
        if len(non_empty) == 1:
            return non_empty[0]
        if non_empty:
            return " ".join(non_empty)
    groups = [str(g).strip() for g in match.groups() if g is not None and str(g).strip()]
    if groups:
        return " ".join(groups)
    return spec.context_name or match.group(0).strip() or "null"


def extract_foms_from_experiment(
    exp: ExperimentIR,
    log_text: str,
    *,
    attempt: int = 1,
    wall_sec: float | None = None,
    exit_code: int | None = None,
    extra_foms: Sequence[Mapping[str, Any]] = (),
) -> list[dict[str, Any]]:
    """Evaluate `ExperimentIR` FOM regex extractors against `log_text`.

    Returns `metrics_summary` rows ready for `LakehouseWriter.append_rows("metrics_summary", ...)`.
    Numeric values populate both `value` (float) and `value_str` (str); non-numeric values
    populate `value=None` and `value_str`. When `wall_sec is not None`, also emits a
    `context="runtime"` `wall_sec` row excluded from v1 FOM export by `met_v1`.
    """
    del exit_code  # Exit status is recorded on `attempts`; FOMs still parse from log_text.
    now = utc_now()
    specs = _build_compiled_specs(exp, extra_foms)

    # Track per-spec active context as we scan lines top-to-bottom
    active_contexts: list[str] = [spec.context_name or "null" for spec in specs]
    extracted: dict[tuple[str, str, str, str], dict[str, Any]] = {}

    if log_text and specs:
        for line in log_text.splitlines():
            for idx, spec in enumerate(specs):
                if spec.context_pattern is not None:
                    ctx_m = spec.context_pattern.search(line)
                    if ctx_m is not None:
                        active_contexts[idx] = _format_context_match(spec, ctx_m)

                fom_m = spec.pattern.search(line)
                if fom_m is None:
                    continue
                val_str = _extract_group_value(fom_m, spec.group_name)
                if not val_str:
                    continue
                num_val = _parse_finite_float(val_str)
                fom_ctx = active_contexts[idx] or "null"
                dedup_key = (spec.name, fom_ctx, spec.context, spec.source)
                extracted[dedup_key] = {
                    "schema_version": SCHEMA_VERSION,
                    "campaign_id": exp.campaign_id,
                    "run_id": exp.run_id,
                    "attempt": int(attempt),
                    "metric_name": spec.name,
                    "value": num_val,
                    "value_str": val_str,
                    "unit": spec.unit,
                    "context": spec.context,
                    "source": spec.source,
                    "fom_context": fom_ctx,
                    "fom_type": spec.fom_type,
                    "higher_is_better": spec.higher_is_better,
                    "recorded_at": now,
                }

    rows = list(extracted.values())

    wall_num = _parse_finite_float(wall_sec)
    if wall_num is not None:
        rows.append(
            {
                "schema_version": SCHEMA_VERSION,
                "campaign_id": exp.campaign_id,
                "run_id": exp.run_id,
                "attempt": int(attempt),
                "metric_name": "wall_sec",
                "value": wall_num,
                "value_str": str(wall_num),
                "unit": "s",
                "context": "runtime",
                "source": "ramble",
                "fom_context": "null",
                "fom_type": "TIME",
                "higher_is_better": False,
                "recorded_at": now,
            }
        )

    return rows


def _extract_software_map(raw_software: Any) -> dict[str, list[dict[str, str]]]:
    if not isinstance(raw_software, Mapping):
        return {}
    out: dict[str, list[dict[str, str]]] = {}
    for pkg_mgr, pkgs in raw_software.items():
        if not isinstance(pkgs, Sequence) or isinstance(pkgs, (str, bytes)):
            continue
        entries: list[dict[str, str]] = []
        for pkg in pkgs:
            if isinstance(pkg, Mapping):
                name = pkg.get("name")
                if not name:
                    continue
                entries.append(
                    {
                        "name": str(name),
                        "version": str(pkg.get("version") or ""),
                        "compiler": str(pkg.get("compiler") or ""),
                        "compiler_version": str(pkg.get("compiler_version") or ""),
                        "target": str(pkg.get("target") or ""),
                        "variants": str(pkg.get("variants") or ""),
                    }
                )
            elif hasattr(pkg, "to_dict") and callable(pkg.to_dict):
                d = pkg.to_dict()
                if isinstance(d, Mapping) and d.get("name"):
                    entries.append(
                        {
                            "name": str(d["name"]),
                            "version": str(d.get("version") or ""),
                            "compiler": str(d.get("compiler") or ""),
                            "compiler_version": str(d.get("compiler_version") or ""),
                            "target": str(d.get("target") or ""),
                            "variants": str(d.get("variants") or ""),
                        }
                    )
            elif hasattr(pkg, "name") and getattr(pkg, "name", None):
                entries.append(
                    {
                        "name": str(pkg.name),
                        "version": str(getattr(pkg, "version", "") or ""),
                        "compiler": str(getattr(pkg, "compiler", "") or ""),
                        "compiler_version": str(getattr(pkg, "compiler_version", "") or ""),
                        "target": str(getattr(pkg, "target", "") or ""),
                        "variants": str(getattr(pkg, "variants", "") or ""),
                    }
                )
        if entries:
            out[str(pkg_mgr)] = entries
    return out


def _sanitize_json_params(raw_vars: Any, exp: Mapping[str, Any]) -> dict[str, Any]:
    params: dict[str, Any] = {}
    if isinstance(raw_vars, Mapping):
        for k, v in raw_vars.items():
            if isinstance(v, (str, int, float, bool)) or v is None:
                params[str(k)] = v
            else:
                params[str(k)] = str(v)
    for res_key in ("n_nodes", "processes_per_node", "n_ranks", "n_threads"):
        if res_key in exp and exp[res_key] is not None and res_key not in params:
            try:
                params[res_key] = int(exp[res_key])
            except (TypeError, ValueError):
                params[res_key] = exp[res_key]
    return params


def _tags_to_map(raw_tags: Any) -> dict[str, str] | None:
    if raw_tags is None:
        return None
    if isinstance(raw_tags, Mapping):
        return {str(k): str(v) for k, v in raw_tags.items()}
    if isinstance(raw_tags, Sequence) and not isinstance(raw_tags, (str, bytes)):
        out: dict[str, str] = {}
        for item in raw_tags:
            text = str(item)
            if "=" in text:
                k, v = text.split("=", 1)
                out[k] = v
            elif text:
                out[text] = "true"
        return out or None
    return None


def _derive_campaign_status(statuses: Sequence[str]) -> str:
    if not statuses:
        return "STAGING"
    upper = [s.upper() for s in statuses]
    if any(s == "RUNNING" for s in upper):
        return "RUNNING"
    if all(s == "SUCCEEDED" for s in upper):
        return "SUCCEEDED"
    if any(s == "FAILED" for s in upper):
        return "FAILED"
    if all(s == "STAGING" for s in upper):
        return "STAGING"
    if any(s == "SUCCEEDED" for s in upper):
        return "SUCCEEDED"
    return "UNKNOWN"


def ingest_v1_results_to_lakehouse(
    lakehouse_root: Path | str,
    v1_results: Mapping[str, Any],
    *,
    workspace_root: Path | str | None = None,
    campaign_id: str | None = None,
    force_sqlite_only: bool = False,
) -> dict[str, Any]:
    """Mirror a Ramble v1 `ws.results` dict cleanly and idempotently into `.ramble/lakehouse/`.

    Preserves active `campaign_id` (from `.ramble/ir/campaign.ir.json` when omitted) and
    existing `run_id`s for matching `experiment_name`s in that campaign so lazy/hybrid
    workspaces never accumulate duplicate run rows.
    """
    lh_root = Path(lakehouse_root).expanduser().resolve()
    ws_root: Path | None = (
        Path(workspace_root).expanduser().resolve()
        if workspace_root is not None
        else (lh_root.parent.parent if lh_root.parent.name == ".ramble" else None)
    )

    ws_name = str(
        v1_results.get("workspace_name") or (ws_root.name if ws_root else "ramble_workspace")
    )
    ws_hash = str(
        v1_results.get("workspace_hash")
        or hashlib.sha256(ws_name.encode("utf-8")).hexdigest()[:16]
    )
    resolved_cid = (
        str(campaign_id)
        if campaign_id
        else (
            _discover_active_campaign_id(lh_root, workspace_root=ws_root)
            or _deterministic_campaign_id(ws_name, ws_hash)
        )
    )

    has_parquet = _has_any_parquet(lh_root)
    has_sqlite = SqliteFallbackCatalog(lh_root).exists()

    existing_camp: dict[str, Any] | None = None
    existing_runs_by_name: dict[str, dict[str, Any]] = {}
    existing_ts: list[datetime] = []

    if has_parquet or has_sqlite:
        cat = LakehouseCatalog(lh_root, prefer_duckdb=(not force_sqlite_only))
        with cat.session():
            c_rows = cat.query("SELECT * FROM campaigns WHERE campaign_id = ?", (resolved_cid,))
            if c_rows:
                existing_camp = c_rows[0]
                cts = _as_utc_dt(existing_camp.get("updated_at"))
                if cts is not None:
                    existing_ts.append(cts)
            r_rows = cat.query("SELECT * FROM runs WHERE campaign_id = ?", (resolved_cid,))
            for rr in r_rows:
                ename = str(rr.get("experiment_name") or "")
                if ename:
                    existing_runs_by_name[ename] = rr
                rts = _as_utc_dt(rr.get("updated_at"))
                if rts is not None:
                    existing_ts.append(rts)
            m_rows = cat.query(
                "SELECT MAX(recorded_at) AS max_ts FROM metrics_summary WHERE campaign_id = ?",
                (resolved_cid,),
            )
            if m_rows:
                mts = _as_utc_dt(m_rows[0].get("max_ts"))
                if mts is not None:
                    existing_ts.append(mts)

    now = utc_now()
    write_ts = max(now, max(existing_ts) + timedelta(seconds=1)) if existing_ts else now

    raw_experiments = v1_results.get("experiments") or []
    exp_list = [e for e in raw_experiments if isinstance(e, Mapping)]

    # Merge v1_compat metadata (workspace_hash, benchpark_metadata, software) into campaign ir_json
    camp_ir_dict: dict[str, Any] = {}
    if existing_camp is not None and existing_camp.get("ir_json"):
        try:
            parsed_ir = json.loads(str(existing_camp["ir_json"]))
            if isinstance(parsed_ir, dict):
                camp_ir_dict = parsed_ir
        except json.JSONDecodeError:
            camp_ir_dict = {}

    v1_compat_existing = camp_ir_dict.get("v1_compat")
    v1_compat: dict[str, Any] = (
        dict(v1_compat_existing) if isinstance(v1_compat_existing, Mapping) else {}
    )
    v1_compat["workspace_hash"] = ws_hash

    raw_meta = v1_results.get("metadata")
    if isinstance(raw_meta, Mapping) and raw_meta:
        v1_compat["benchpark_metadata"] = {str(k): str(v) for k, v in sorted(raw_meta.items())}

    # Collect per-experiment and merged SOFTWARE maps for lossless v1_compat round-trip
    sw_by_exp_existing = v1_compat.get("software_by_experiment")
    sw_by_exp: dict[str, dict[str, list[dict[str, str]]]] = (
        dict(sw_by_exp_existing) if isinstance(sw_by_exp_existing, Mapping) else {}
    )
    merged_software: dict[str, list[dict[str, str]]] = {}
    for exp in exp_list:
        ename = str(exp.get("name") or "")
        sw = _extract_software_map(exp.get("SOFTWARE"))
        if ename and "SOFTWARE" in exp:
            sw_by_exp[ename] = sw
        for mgr, pkgs in sw.items():
            existing_pkgs = merged_software.setdefault(mgr, [])
            seen_names = {
                (p["name"], p["version"], p["compiler"], p["variants"]) for p in existing_pkgs
            }
            for p in pkgs:
                sig = (p["name"], p["version"], p["compiler"], p["variants"])
                if sig not in seen_names:
                    existing_pkgs.append(p)
                    seen_names.add(sig)
    if sw_by_exp:
        v1_compat["software_by_experiment"] = sw_by_exp
    if merged_software:
        v1_compat["software"] = merged_software

    camp_ir_dict.setdefault("schema_version", SCHEMA_VERSION)
    camp_ir_dict["campaign_id"] = resolved_cid
    camp_ir_dict["v1_compat"] = v1_compat

    run_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    run_statuses: list[str] = []

    for exp in exp_list:
        exp_name = str(exp.get("name") or "")
        if not exp_name:
            continue
        app_name = str(exp.get("application_name") or exp.get("workload_name") or "unknown")
        wl_name = str(exp.get("workload_name") or app_name)
        raw_status = str(exp.get("RAMBLE_STATUS") or exp.get("EXPERIMENT_STATUS") or "").upper()
        v2_status = _V1_STATUS_TO_V2.get(raw_status, "UNKNOWN")
        run_statuses.append(v2_status)

        prev = existing_runs_by_name.get(exp_name)
        run_id = (
            str(prev["run_id"])
            if prev is not None and prev.get("run_id")
            else derive_static_run_id(resolved_cid, exp_name)
        )

        params = _sanitize_json_params(exp.get("RAMBLE_VARIABLES"), exp)
        tags_map = _tags_to_map(exp.get("TAGS"))
        if tags_map is None and prev is not None:
            tags_map = prev.get("tags")

        prev_attempts = int(prev.get("attempts") or 0) if prev is not None else 0
        if prev_attempts > 0:
            attempts_val = prev_attempts
        elif v2_status in ("SUCCEEDED", "FAILED", "EARLY_STOPPED"):
            attempts_val = 1
        else:
            attempts_val = 0

        env_hash = (
            str(prev["env_hash"])
            if prev is not None and prev.get("env_hash")
            else (
                "sha256:"
                + hashlib.sha256(f"{app_name}:{wl_name}:{ws_hash}".encode("utf-8")).hexdigest()
            )
        )
        system_name = (
            str(prev["system"])
            if prev is not None and prev.get("system")
            else str(params.get("system") or "local")
        )

        run_row: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "run_id": run_id,
            "parent_run_id": prev.get("parent_run_id") if prev is not None else None,
            "campaign_id": resolved_cid,
            "frontier_id": prev.get("frontier_id") if prev is not None else None,
            "application": app_name,
            "workload": wl_name,
            "experiment_name": exp_name,
            "system": system_name,
            "env_hash": env_hash,
            "params": params,
            "status": v2_status,
            "attempts": attempts_val,
            "start_ts": prev.get("start_ts") if prev is not None else None,
            "end_ts": prev.get("end_ts") if prev is not None else None,
            "wall_sec": prev.get("wall_sec") if prev is not None else None,
            "cost_usd": prev.get("cost_usd") if prev is not None else None,
            "energy_kwh": prev.get("energy_kwh") if prev is not None else None,
            "prov_artifact_id": prev.get("prov_artifact_id") if prev is not None else None,
            "materialize_mode": (prev.get("materialize_mode") if prev is not None else "eager"),
            "ir_sha256": prev.get("ir_sha256") if prev is not None else None,
            "tags": tags_map,
            "updated_at": write_ts,
        }
        run_rows.append(run_row)

        fom_attempt = attempts_val if attempts_val > 0 else 1
        for ctx in exp.get("CONTEXTS") or ():
            if not isinstance(ctx, Mapping):
                continue
            ctx_name = str(ctx.get("name") or "null")
            for fom in ctx.get("foms") or ():
                if not isinstance(fom, Mapping):
                    continue
                fom_name = str(fom.get("name") or "").strip()
                if not fom_name:
                    continue
                raw_val = fom.get("value")
                val_str = str(raw_val) if raw_val is not None else None
                val_num = _parse_finite_float(raw_val)
                unit = str(
                    fom.get("units") if fom.get("units") is not None else fom.get("unit") or ""
                )
                fom_type = _normalize_fom_type(fom.get("fom_type", "MEASURE"))
                origin_type = str(fom.get("origin_type") or "application")
                origin_val = str(fom.get("origin") or "regex")
                source = (
                    "regex"
                    if origin_type == "application" or origin_val == app_name
                    else origin_val
                )
                metric_rows.append(
                    {
                        "schema_version": SCHEMA_VERSION,
                        "campaign_id": resolved_cid,
                        "run_id": run_id,
                        "attempt": fom_attempt,
                        "metric_name": fom_name,
                        "value": val_num,
                        "value_str": val_str,
                        "unit": unit,
                        "context": "fom",
                        "source": source,
                        "fom_context": ctx_name,
                        "fom_type": fom_type,
                        "higher_is_better": _default_higher_is_better(fom_type, None),
                        "recorded_at": write_ts,
                    }
                )

    camp_status = _derive_campaign_status(run_statuses)
    state_uri = (
        str(existing_camp["state_store_uri"])
        if existing_camp is not None and existing_camp.get("state_store_uri")
        else (f"file://{ws_root / '.ramble' / 'state'}" if ws_root else f"file://{lh_root}")
    )
    camp_row: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "campaign_id": resolved_cid,
        "name": ws_name,
        "mode": (
            str(existing_camp.get("mode") or "matrix") if existing_camp is not None else "matrix"
        ),
        "ir_json": json.dumps(camp_ir_dict, sort_keys=True),
        "state_store_uri": state_uri,
        "git_sha": existing_camp.get("git_sha") if existing_camp is not None else None,
        "git_dirty": existing_camp.get("git_dirty") if existing_camp is not None else None,
        "created_at": (existing_camp.get("created_at") if existing_camp is not None else write_ts),
        "updated_at": write_ts,
        "status": camp_status,
        "tags": existing_camp.get("tags") if existing_camp is not None else None,
        "metadata_json": (
            existing_camp.get("metadata_json") if existing_camp is not None else None
        ),
    }

    writer = LakehouseWriter(
        lh_root,
        mirror_sqlite_fallback=(not force_sqlite_only and has_sqlite),
        force_sqlite_only=force_sqlite_only,
    )
    writer.append_rows("campaigns", [camp_row])
    if run_rows:
        writer.append_rows("runs", run_rows)
    if metric_rows:
        writer.append_rows("metrics_summary", metric_rows)

    return {
        "campaign_id": resolved_cid,
        "runs_ingested": len(run_rows),
        "metrics_ingested": len(metric_rows),
    }


def render_v1_results_text(payload: V1ResultsPayload) -> str:
    """Render a `V1ResultsPayload` in Ramble v1's human-readable `results.latest.txt` format."""
    v1_dict = payload.to_v1_dict()
    ws_name = str(v1_dict.get("workspace_name") or payload.workspace_name)
    ws_hash = str(v1_dict.get("workspace_hash") or "")
    lines: list[str] = [f"From Workspace: {ws_name} (hash: {ws_hash})"]

    experiments = v1_dict.get("experiments") or []
    if not experiments:
        lines.append("No experiments found.")
        return "\n".join(lines) + "\n"

    for exp in experiments:
        exp_name = str(exp.get("name") or "")
        status = str(exp.get("RAMBLE_STATUS") or "UNRESOLVED")
        lines.append(f"Experiment {exp_name} figures of merit:")
        lines.append(f"  Status = {status}")
        if "TAGS" in exp:
            lines.append(f"  Tags = {exp['TAGS']}")

        for ctx in exp.get("CONTEXTS") or ():
            display_name = str(ctx.get("display_name") or ctx.get("name") or "default context")
            lines.append(f"  {display_name} figures of merit:")
            for fom in ctx.get("foms") or ():
                fname = str(fom.get("name") or "")
                if str(fom.get("origin_type") or "") == "modifier" and fom.get("origin"):
                    fname = f"modifier::{fom['origin']}::{fname}"
                val = str(fom.get("value") if fom.get("value") is not None else "")
                units = str(fom.get("units") or "")
                rendered = f"{fname} = {val} {units}".rstrip()
                lines.append(f"    {rendered}")

        software = exp.get("SOFTWARE")
        if isinstance(software, Mapping) and software:
            lines.append("  Software definitions:")
            for mgr, pkgs in sorted(software.items()):
                lines.append(f"    {mgr} packages:")
                if not pkgs:
                    lines.append("      None")
                    continue
                seen_text: set[str] = set()
                for pkg in pkgs:
                    if not isinstance(pkg, Mapping):
                        continue
                    pname = str(pkg.get("name") or "")
                    pver = str(pkg.get("version") or "")
                    pvar = str(pkg.get("variants") or "")
                    entry = f"{pname}@{pver}" if pver else pname
                    if pvar:
                        entry = f"{entry} {pvar}"
                    if entry and entry not in seen_text:
                        lines.append(f"      {entry}")
                        seen_text.add(entry)

    return "\n".join(lines) + "\n"


def _dump_yaml_text(data: Mapping[str, Any]) -> str:
    try:
        import yaml

        return str(yaml.safe_dump(dict(data), sort_keys=True, default_flow_style=False))
    except ImportError:
        pass
    try:
        import spack.util.spack_yaml as syaml

        return str(syaml.dump(dict(data), default_flow_style=False))
    except ImportError:
        pass
    # Pure-stdlib YAML 1.2 compatible fallback (JSON is a valid YAML 1.2 subset)
    return json.dumps(dict(data), indent=2, sort_keys=True) + "\n"


def _link_or_copy_latest(target_file: Path, latest_file: Path) -> None:
    if latest_file.exists() or latest_file.is_symlink():
        latest_file.unlink()
    try:
        os.symlink(target_file.name, str(latest_file))
    except OSError:
        shutil.copy2(str(target_file), str(latest_file))


def render_v1_results_files(
    payload: V1ResultsPayload,
    output_dir: Path | str,
    *,
    output_formats: Sequence[str] = ("text",),
    print_results: bool = False,
) -> list[Path]:
    """Write Ramble v1-compatible `results.<YYYYMMDD-HHMMSS>.<ext>` and `results.latest.<ext>`.

    Supported formats: `"text"` (`txt`), `"json"` (`json`), `"yaml"` (`yaml`).
    When `print_results=True`, prints the rendered text summary to stdout.
    Returns the list of `results.latest.<ext>` paths written.
    """
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_formats: Sequence[str] = (
        (output_formats,) if isinstance(output_formats, str) else output_formats
    )
    normalized_formats: list[tuple[str, str]] = []
    seen_canonical: set[str] = set()
    for raw_fmt in raw_formats:
        key = str(raw_fmt).strip().lower()
        if key not in _FORMAT_EXTENSIONS:
            raise ValueError(
                f"Unsupported results output format {raw_fmt!r}; "
                "expected 'text', 'json', or 'yaml'"
            )
        canonical, ext = _FORMAT_EXTENSIONS[key]
        if canonical not in seen_canonical:
            normalized_formats.append((canonical, ext))
            seen_canonical.add(canonical)

    stamp = utc_now().strftime("%Y%m%d-%H%M%S")
    v1_dict = payload.to_v1_dict()
    text_rendered: str | None = None
    written_latest: list[Path] = []

    for canonical, ext in normalized_formats:
        ts_path = out_dir / f"results.{stamp}.{ext}"
        latest_path = out_dir / f"results.latest.{ext}"
        if canonical == "text":
            if text_rendered is None:
                text_rendered = render_v1_results_text(payload)
            content = text_rendered
        elif canonical == "json":
            content = json.dumps(v1_dict, indent=2, sort_keys=True) + "\n"
        else:
            content = _dump_yaml_text(v1_dict)

        ts_path.write_text(content, encoding="utf-8")
        _link_or_copy_latest(ts_path, latest_path)
        written_latest.append(latest_path)

    if print_results:
        if text_rendered is None:
            text_rendered = render_v1_results_text(payload)
        print(text_rendered, end="")

    return written_latest


__all__ = [
    "extract_foms_from_experiment",
    "ingest_v1_results_to_lakehouse",
    "render_v1_results_text",
    "render_v1_results_files",
]
