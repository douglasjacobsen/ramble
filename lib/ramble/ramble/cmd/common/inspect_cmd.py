# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Implementation helper for `ramble workspace inspect`."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import ramble.workspace
from ramble.cmd.common import arguments
from ramble.cmd.common.filter_eval import (
    CompiledFilterExpr,
    LazyCASIRCache,
    build_base_run_ctx,
    coerce_scalar,
    compile_filter_expr,
    enrich_ctx_from_ir,
    extract_tags_from_value,
    filter_lakehouse_runs_with_ctx,
    has_any_filter_args,
    parse_params_dict,
    resolve_filters,
    safe_dir_name,
    strip_experiment_parts,
)
from ramble.cmd.common.run_resolver import (
    load_scoped_runs,
    resolve_cas_root,
    resolve_lakehouse_root,
    resolve_run_target,
)
from ramble.util.logger import logger

# Re-exports kept for backwards compatibility with internal callers/tests.
_CompiledFilterExpr = CompiledFilterExpr
_LazyCASIRCache = LazyCASIRCache
_build_base_run_ctx = build_base_run_ctx
_coerce_scalar = coerce_scalar
_enrich_ctx_from_ir = enrich_ctx_from_ir
_extract_tags_from_value = extract_tags_from_value
_parse_params_dict = parse_params_dict
_resolve_filters = resolve_filters
_safe_dir_name = safe_dir_name
_strip_experiment_parts = strip_experiment_parts

__all__ = [
    "compile_filter_expr",
    "run_inspect",
    "setup_inspect_parser",
]


def setup_inspect_parser(subparser):
    subparser.add_argument(
        "target",
        nargs="?",
        default=None,
        help=(
            "run_id, experiment_name, unique run_id prefix in a Result Lakehouse, "
            "or path to an ExperimentIR/CampaignIR JSON file "
            "(optional when using --where / filter flags)"
        ),
    )
    arguments.add_common_arguments(
        subparser,
        [
            "where",
            "exclude_where",
            "filter_tags",
            "filter_group",
            "exclude_filter_group",
        ],
    )
    subparser.add_argument(
        "-l",
        "--lakehouse",
        default=None,
        help="path to lakehouse directory (default: active workspace .ramble/lakehouse or .)",
    )
    subparser.add_argument(
        "--cas-root",
        dest="cas_root",
        default=None,
        help="path to artifact CAS root directory (auto-detected under lakehouse if omitted)",
    )
    subparser.add_argument(
        "--materialize",
        action="store_true",
        default=False,
        help="reconstruct an inspectable run directory on demand from Lakehouse + CAS",
    )
    subparser.add_argument(
        "--dest",
        default=None,
        help=(
            "destination directory for --materialize (defaults to "
            "<workspace>/experiments/<app>/<workload>/<exp>/ inside a workspace, "
            "or .ramble/inspected/<run_id>_a<attempt> otherwise; for multi-run "
            "filters, each run is written to a unique subdirectory under --dest)"
        ),
    )
    subparser.add_argument(
        "--dry-run",
        dest="dry_run",
        action="store_true",
        default=False,
        help="preview matched runs and destination directories without writing files",
    )
    subparser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="maximum number of matching runs to display or materialize",
    )
    subparser.add_argument(
        "--attempt",
        type=int,
        default=None,
        help="specific attempt number to inspect or materialize",
    )
    subparser.add_argument(
        "--include-artifacts",
        dest="include_artifacts",
        choices=["cas", "all", "none"],
        default="cas",
        help="artifact hydration mode for --materialize (default: cas)",
    )
    subparser.add_argument(
        "--verify-hashes",
        dest="verify_hashes",
        action="store_true",
        default=False,
        help="verify SHA-256 digests while materializing CAS artifacts",
    )
    subparser.add_argument(
        "--no-duckdb",
        dest="no_duckdb",
        action="store_true",
        default=False,
        help="force SQLite fallback catalog instead of DuckDB",
    )
    subparser.add_argument(
        "--campaign-id",
        dest="campaign_id",
        default=None,
        help="restrict target/filter resolution to a specific campaign_id",
    )
    subparser.add_argument(
        "--all-campaigns",
        dest="all_campaigns",
        action="store_true",
        default=False,
        help="search across all campaigns (including retired/canceled historical staging runs)",
    )
    subparser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        default=False,
        help="emit structured JSON output",
    )


def _matches_target_pattern(target: str, row: Dict[str, Any]) -> bool:
    rid = str(row.get("run_id") or "")
    raw_name = str(row.get("experiment_name") or "")
    _, _, leaf, namespace = strip_experiment_parts(
        row.get("application"),
        row.get("workload"),
        raw_name,
        rid,
    )
    return (
        rid == target
        or raw_name == target
        or leaf == target
        or namespace == target
        or rid.startswith(target)
        or raw_name.startswith(target)
        or namespace.startswith(target)
        or leaf.startswith(target)
    )


def _inspect_ir_file(path: Path, as_json: bool) -> int:
    from ramble.ir import CampaignIR, load_ir

    ir_obj = load_ir(path)
    if as_json:
        print(json.dumps(ir_obj.to_dict(), indent=2, sort_keys=True))
        return 0

    if isinstance(ir_obj, CampaignIR):
        print(f"CampaignIR: {ir_obj.campaign_id} ({ir_obj.name})")
        print(f"  schema_version : {ir_obj.schema_version}")
        print(f"  mode           : {ir_obj.mode.value}")
        print(f"  materialize    : {ir_obj.materialize.value}")
        print(f"  ir_hash        : {ir_obj.ir_hash}")
        print(f"  systems        : {', '.join(sorted(ir_obj.systems.keys()))}")
        print(f"  experiments    : {len(ir_obj.experiments)}")
        for exp in ir_obj.experiments[:20]:
            print(
                f"    - {exp.run_id}  name={exp.name}  system={exp.system.name}  "
                f"env_hash={exp.env_hash[:19]}"
            )
        return 0

    print(f"ExperimentIR: {ir_obj.run_id} ({ir_obj.name})")
    print(f"  campaign_id          : {ir_obj.campaign_id}")
    print(f"  workload             : {ir_obj.workload.application}.{ir_obj.workload.name}")
    print(f"  system               : {ir_obj.system.name}")
    print(f"  env_hash             : {ir_obj.env_hash}")
    print(f"  experiment_spec_hash : {ir_obj.experiment_spec_hash}")
    print(f"  modifiers            : {[m.name for m in ir_obj.modifiers]}")
    print(f"  assertions           : {[a.name for a in ir_obj.assertions]}")
    return 0


def _resolve_active_workspace_for_lakehouse(lh_root: Path) -> Optional[Path]:
    """Return active workspace root iff `lh_root` belongs to that live workspace."""
    ws = ramble.workspace.active_workspace()
    if ws is None:
        return None
    ws_root = Path(ws.root).expanduser().resolve()
    if lh_root == ws_root / ".ramble" / "lakehouse":
        return ws_root
    try:
        rel_lh = lh_root.relative_to(ws_root)
    except ValueError:
        return None
    if rel_lh.parts and rel_lh.parts[0] == "archive":
        return None
    return ws_root


def _plan_multi_dest_dirs(
    matched_rows: Sequence[Dict[str, Any]],
    *,
    dest_opt: Optional[str],
    active_ws_root: Optional[Path],
    lh_root: Path,
    attempt_opt: Optional[int],
) -> List[Path]:
    """Compute collision-free materialization destination directories for each matched run."""
    parts_list: List[Tuple[str, str, str]] = []
    name_counts: Dict[Tuple[str, str, str], int] = {}
    for row in matched_rows:
        rid = str(row.get("run_id") or "")
        app_raw, wl_raw, leaf, _ = strip_experiment_parts(
            row.get("application"),
            row.get("workload"),
            row.get("experiment_name"),
            rid,
        )
        key = (safe_dir_name(app_raw), safe_dir_name(wl_raw), safe_dir_name(leaf))
        parts_list.append(key)
        name_counts[key] = name_counts.get(key, 0) + 1

    base_dir = Path(dest_opt).expanduser().resolve() if dest_opt else None
    used: Set[Path] = set()
    planned: List[Path] = []
    for row, key in zip(matched_rows, parts_list):
        rid = str(row.get("run_id") or "")
        cid = str(row.get("campaign_id") or "")
        att = attempt_opt if attempt_opt is not None else int(row.get("attempts") or 0)
        safe_rid = safe_dir_name(rid)
        app_dir, wl_dir, leaf_dir = key
        is_dup = name_counts[key] > 1

        if base_dir is not None:
            cand = (
                base_dir / f"{safe_rid}_a{att}"
                if is_dup
                else base_dir / app_dir / wl_dir / leaf_dir
            )
        elif active_ws_root is not None:
            if is_dup:
                cand = (active_ws_root / ".ramble" / "inspected" / f"{safe_rid}_a{att}").resolve()
            else:
                cand = (active_ws_root / "experiments" / app_dir / wl_dir / leaf_dir).resolve()
        else:
            cand = (lh_root.parent / "inspected" / f"{safe_rid}_a{att}").resolve()

        if cand in used:
            cid_tag = safe_dir_name(cid[:8]) if cid else "dup"
            cand = cand.parent / f"{cand.name}_{cid_tag}"
        idx = 2
        while cand in used:
            cand = cand.parent / f"{cand.name}_{idx}"
            idx += 1
        used.add(cand)
        planned.append(cand)
    return planned


def _compute_single_dry_run_dest(
    run_row: Dict[str, Any],
    *,
    dest_opt: Optional[str],
    active_ws_root: Optional[Path],
    lh_root: Path,
    attempt_opt: Optional[int],
) -> Path:
    if dest_opt:
        return Path(dest_opt).expanduser().resolve()
    rid = str(run_row.get("run_id") or "")
    att = attempt_opt if attempt_opt is not None else int(run_row.get("attempts") or 0)
    if active_ws_root is not None:
        app_raw, wl_raw, leaf, _ = strip_experiment_parts(
            run_row.get("application"),
            run_row.get("workload"),
            run_row.get("experiment_name"),
            rid,
        )
        return (
            active_ws_root
            / "experiments"
            / safe_dir_name(app_raw)
            / safe_dir_name(wl_raw)
            / safe_dir_name(leaf)
        ).resolve()
    return (lh_root.parent / "inspected" / f"{safe_dir_name(rid)}_a{att}").resolve()


def _run_filtered_inspect(
    args: Any,
    lh_root: Path,
    cas_root: Path,
    catalog: Any,
    prefer_duckdb: bool,
) -> int:
    from ramble.artifacts import HybridArtifactRegistry
    from ramble.lakehouse import materialize_run_on_demand

    all_campaigns = bool(getattr(args, "all_campaigns", False))
    cid_opt = getattr(args, "campaign_id", None)
    dry_run = bool(getattr(args, "dry_run", False))
    limit = getattr(args, "limit", None)
    if limit is not None and limit < 0:
        logger.die("--limit must be a non-negative integer")

    with catalog.session():
        scoped_rows = load_scoped_runs(
            lh_root,
            campaign_id=cid_opt,
            all_campaigns=all_campaigns,
            prefer_duckdb=prefer_duckdb,
            catalog=catalog,
        )
        if args.target is not None:
            scoped_rows = [r for r in scoped_rows if _matches_target_pattern(args.target, r)]

        paired_unsorted = filter_lakehouse_runs_with_ctx(
            scoped_rows,
            args,
            catalog=catalog,
            cas_root=cas_root,
        )

        paired = sorted(
            paired_unsorted,
            key=lambda item: (
                str(item[1].get("experiment_namespace") or ""),
                str(item[0].get("run_id") or ""),
                str(item[0].get("campaign_id") or ""),
            ),
        )
        total_matched = len(paired)
        if limit is not None:
            paired = paired[:limit]

        selected_rows = [p[0] for p in paired]
        selected_ctxs = [p[1] for p in paired]

        if not selected_rows:
            if args.as_json:
                print(
                    json.dumps(
                        {
                            "dry_run": dry_run,
                            "lakehouse": str(lh_root),
                            "matched_count": 0,
                            "materialize": bool(args.materialize),
                            "materialized_dirs": [],
                            "runs": [],
                            "total_matched": total_matched,
                        },
                        indent=2,
                        sort_keys=True,
                    )
                )
            else:
                print("No matching runs found.")
            return 0

        if args.materialize:
            active_ws_root = _resolve_active_workspace_for_lakehouse(lh_root)
            planned_dests = _plan_multi_dest_dirs(
                selected_rows,
                dest_opt=args.dest,
                active_ws_root=active_ws_root,
                lh_root=lh_root,
                attempt_opt=args.attempt,
            )

            if dry_run:
                entries: List[Dict[str, Any]] = []
                for row, ctx, dest in zip(selected_rows, selected_ctxs, planned_dests):
                    entries.append(
                        {
                            "campaign_id": row.get("campaign_id"),
                            "experiment_name": ctx["experiment_name"],
                            "experiment_namespace": ctx["experiment_namespace"],
                            "materialized_dir": str(dest),
                            "params": parse_params_dict(row.get("params")),
                            "run_id": row.get("run_id"),
                            "status": row.get("status"),
                        }
                    )
                if args.as_json:
                    print(
                        json.dumps(
                            {
                                "dry_run": True,
                                "lakehouse": str(lh_root),
                                "matched_count": len(entries),
                                "materialize": True,
                                "materialized_dirs": [str(d) for d in planned_dests],
                                "runs": entries,
                                "total_matched": total_matched,
                            },
                            indent=2,
                            sort_keys=True,
                            default=str,
                        )
                    )
                else:
                    suffix = (
                        f" (showing {len(entries)} due to --limit {limit})"
                        if total_matched > len(entries)
                        else ""
                    )
                    print(f"[dry-run] Would materialize {total_matched} matching run(s){suffix}:")
                    for e in entries:
                        print(
                            f"  - {e['run_id']} ({e['experiment_namespace']}) "
                            f"-> {e['materialized_dir']}"
                        )
                return 0

            registry = HybridArtifactRegistry(cas_root=cas_root)
            results: List[Dict[str, Any]] = []
            mat_dirs: List[str] = []
            for row, ctx, dest in zip(selected_rows, selected_ctxs, planned_dests):
                rid = str(row["run_id"])
                try:
                    dest_dir = materialize_run_on_demand(
                        lh_root,
                        registry,
                        rid,
                        dest_dir=dest,
                        attempt=args.attempt,
                        include_artifacts=args.include_artifacts,
                        verify_hashes=args.verify_hashes,
                        prefer_duckdb=prefer_duckdb,
                        workspace_root=active_ws_root,
                        catalog=catalog,
                    )
                except (FileNotFoundError, ValueError) as exc:
                    logger.die(str(exc))

                manifest_path = dest_dir / "RECONSTRUCTED_MANIFEST.json"
                manifest: Dict[str, Any] = {}
                if manifest_path.is_file():
                    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                mat_dirs.append(str(dest_dir))
                results.append(
                    {
                        "campaign_id": row.get("campaign_id"),
                        "experiment_name": ctx["experiment_name"],
                        "experiment_namespace": ctx["experiment_namespace"],
                        "manifest": manifest,
                        "materialized_dir": str(dest_dir),
                        "run_id": rid,
                        "status": row.get("status"),
                    }
                )

            if args.as_json:
                print(
                    json.dumps(
                        {
                            "dry_run": False,
                            "lakehouse": str(lh_root),
                            "matched_count": len(results),
                            "materialize": True,
                            "materialized_dirs": mat_dirs,
                            "runs": results,
                            "total_matched": total_matched,
                        },
                        indent=2,
                        sort_keys=True,
                        default=str,
                    )
                )
            else:
                suffix = (
                    f" (of {total_matched} matched due to --limit {limit})"
                    if total_matched > len(results)
                    else ""
                )
                print(f"Materialized {len(results)} run(s){suffix}:")
                for res in results:
                    print(
                        f"  - {res['run_id']} ({res['experiment_namespace']}) "
                        f"-> {res['materialized_dir']}"
                    )
            return 0

        # Metadata-only filtered list
        meta_entries: List[Dict[str, Any]] = []
        for row, ctx in zip(selected_rows, selected_ctxs):
            meta_entries.append(
                {
                    "application": ctx["application_name"],
                    "attempts": int(row.get("attempts") or 0),
                    "campaign_id": row.get("campaign_id"),
                    "env_hash": row.get("env_hash"),
                    "experiment_name": ctx["experiment_name"],
                    "experiment_namespace": ctx["experiment_namespace"],
                    "materialize_mode": row.get("materialize_mode"),
                    "params": parse_params_dict(row.get("params")),
                    "run_id": row.get("run_id"),
                    "status": row.get("status"),
                    "system": row.get("system"),
                    "workload": ctx["workload_name"],
                }
            )
        if args.as_json:
            print(
                json.dumps(
                    {
                        "dry_run": dry_run,
                        "lakehouse": str(lh_root),
                        "matched_count": len(meta_entries),
                        "materialize": False,
                        "runs": meta_entries,
                        "total_matched": total_matched,
                    },
                    indent=2,
                    sort_keys=True,
                    default=str,
                )
            )
            return 0

        display_cap = len(meta_entries) if limit is not None else min(len(meta_entries), 50)
        suffix = (
            f" (showing {len(meta_entries)} due to --limit {limit})"
            if total_matched > len(meta_entries)
            else ""
        )
        print(f"Matched {total_matched} run(s){suffix}:")
        for item in meta_entries[:display_cap]:
            params_str = json.dumps(item["params"], sort_keys=True) if item["params"] else "{}"
            print(
                f"  - {item['run_id']}  [{item['status']}]  "
                f"{item['experiment_namespace']}  params={params_str}"
            )
        if len(meta_entries) > display_cap:
            remaining = len(meta_entries) - display_cap
            print(f"  ... and {remaining} more (pass --limit or --json to view all)")
        return 0


def run_inspect(args) -> int:
    has_filter = has_any_filter_args(args, include_env_filter_group=(args.target is None))

    if args.target is None and not has_filter:
        logger.die(
            "ramble workspace inspect requires a target "
            "(run_id, experiment_name, prefix, or IR file) or a filter flag "
            "(--where, --exclude-where, --filter-tags, --filter-group, "
            "--exclude-filter-group)."
        )

    if args.target is not None and not has_filter:
        target_path = Path(args.target)
        if target_path.is_file() and not args.materialize:
            return _inspect_ir_file(target_path, args.as_json)

    from ramble.artifacts import HybridArtifactRegistry
    from ramble.lakehouse import LakehouseCatalog, materialize_run_on_demand

    lh_root = resolve_lakehouse_root(args.lakehouse)
    prefer_duckdb = not args.no_duckdb
    cas_root = resolve_cas_root(lh_root, args.cas_root)
    catalog = LakehouseCatalog(lh_root, prefer_duckdb=prefer_duckdb)

    if has_filter:
        return _run_filtered_inspect(args, lh_root, cas_root, catalog, prefer_duckdb)

    with catalog.session():
        resolved_run_id = resolve_run_target(
            args.target,
            lh_root,
            campaign_id=getattr(args, "campaign_id", None),
            all_campaigns=bool(getattr(args, "all_campaigns", False)),
            prefer_duckdb=prefer_duckdb,
            catalog=catalog,
        )

        if args.materialize:
            active_ws_root = _resolve_active_workspace_for_lakehouse(lh_root)
            if getattr(args, "dry_run", False):
                run_rows = catalog.query("SELECT * FROM runs WHERE run_id = ?", (resolved_run_id,))
                if not run_rows:
                    logger.die(f"Run {resolved_run_id!r} not found in lakehouse at {lh_root}")
                planned_dest = _compute_single_dry_run_dest(
                    run_rows[0],
                    dest_opt=args.dest,
                    active_ws_root=active_ws_root,
                    lh_root=lh_root,
                    attempt_opt=args.attempt,
                )
                if args.as_json:
                    print(
                        json.dumps(
                            {
                                "dry_run": True,
                                "materialized_dir": str(planned_dest),
                                "run_id": resolved_run_id,
                            },
                            indent=2,
                            sort_keys=True,
                        )
                    )
                else:
                    print(f"[dry-run] Would materialize run {resolved_run_id} to: {planned_dest}")
                return 0

            registry = HybridArtifactRegistry(cas_root=cas_root)
            try:
                dest_dir = materialize_run_on_demand(
                    lh_root,
                    registry,
                    resolved_run_id,
                    dest_dir=args.dest,
                    attempt=args.attempt,
                    include_artifacts=args.include_artifacts,
                    verify_hashes=args.verify_hashes,
                    prefer_duckdb=prefer_duckdb,
                    workspace_root=active_ws_root,
                    catalog=catalog,
                )
            except (FileNotFoundError, ValueError) as exc:
                logger.die(str(exc))

            manifest_path = dest_dir / "RECONSTRUCTED_MANIFEST.json"
            manifest: Dict[str, Any] = {}
            if manifest_path.is_file():
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if args.as_json:
                print(
                    json.dumps(
                        {"materialized_dir": str(dest_dir), "manifest": manifest},
                        indent=2,
                        sort_keys=True,
                    )
                )
            else:
                print(f"Materialized run {resolved_run_id} to: {dest_dir}")
                print(f"  attempt        : {manifest.get('attempt')}")
                print(f"  env_hash       : {manifest.get('env_hash')}")
                print(f"  hydrated_files : {len(manifest.get('hydrated_files', []))}")
                print(f"  manifest       : {manifest_path}")
            return 0

        run_rows = catalog.query("SELECT * FROM runs WHERE run_id = ?", (resolved_run_id,))
        if not run_rows:
            logger.die(f"Run {resolved_run_id!r} not found in lakehouse at {lh_root}")
        run_row = run_rows[0]
        cid = str(run_row["campaign_id"])
        att_rows = catalog.query(
            "SELECT * FROM attempts WHERE campaign_id = ? AND run_id = ? ORDER BY attempt ASC",
            (cid, resolved_run_id),
        )
        met_rows = catalog.query(
            "SELECT * FROM metrics_summary WHERE campaign_id = ? AND run_id = ?",
            (cid, resolved_run_id),
        )
        art_rows = catalog.query(
            "SELECT * FROM artifacts WHERE campaign_id = ? AND run_id = ?",
            (cid, resolved_run_id),
        )
        asrt_rows = catalog.query(
            "SELECT * FROM assertions WHERE campaign_id = ? AND run_id = ?",
            (cid, resolved_run_id),
        )

    payload = {
        "run": run_row,
        "attempts": att_rows,
        "metrics_summary": met_rows,
        "artifacts": art_rows,
        "assertions": asrt_rows,
    }
    if args.as_json:
        print(json.dumps(payload, indent=2, sort_keys=True, default=str))
        return 0

    run_label = run_row.get("experiment_name") or run_row.get("workload")
    print(f"Run: {run_row.get('run_id')} ({run_label})")
    print(f"  campaign_id : {cid}")
    print(f"  workload    : {run_row.get('workload')}")
    print(f"  system      : {run_row.get('system')}")
    print(f"  status      : {run_row.get('status')}")
    print(f"  env_hash    : {run_row.get('env_hash')}")
    print(f"  attempts    : {len(att_rows) or run_row.get('attempts')}")
    print(f"  metrics     : {len(met_rows)}")
    for m in met_rows[:15]:
        print(f"    - {m.get('metric_name')}: {m.get('value')} {m.get('unit') or ''}".rstrip())
    print(f"  artifacts   : {len(art_rows)}")
    print(f"  assertions  : {len(asrt_rows)}")
    return 0
