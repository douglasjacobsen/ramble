# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Helper for `ramble workspace analyze` (v1 eager + Ramble 2.0 lazy + `--verify`)."""

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import ramble.cmd
import ramble.config
import ramble.filters
import ramble.pipeline
from ramble.cmd.common.filter_eval import (
    filter_lakehouse_runs_with_ctx,
    has_any_filter_args,
    parse_params_dict,
    safe_dir_name,
    strip_experiment_parts,
)
from ramble.cmd.common.info_cmd import detect_lazy_workspace_mode
from ramble.cmd.common.run_resolver import (
    load_scoped_runs,
    resolve_active_campaign_id,
    resolve_cas_root,
)
from ramble.util.logger import logger

_RECONSTRUCTED_MANIFEST_NAME = "RECONSTRUCTED_MANIFEST.json"


def _has_eager_experiment_dirs(ws_root: Path) -> bool:
    """Return True if `<ws>/experiments/` contains any non-manifested eager run directory."""
    exp_root = ws_root / "experiments"
    if not exp_root.is_dir():
        return False
    for app_dir in exp_root.iterdir():
        if not app_dir.is_dir():
            continue
        for wl_dir in app_dir.iterdir():
            if not wl_dir.is_dir():
                continue
            for exp_dir in wl_dir.iterdir():
                if exp_dir.is_dir() and not (exp_dir / _RECONSTRUCTED_MANIFEST_NAME).is_file():
                    return True
    return False


def _should_use_lazy_analyze(ws_root: Path) -> bool:
    """Select Path A (lazy/Lakehouse) vs Path B (classic eager v1 AnalyzePipeline)."""
    if detect_lazy_workspace_mode(ws_root) in ("lazy", "ephemeral"):
        return True
    lh_root = ws_root / ".ramble" / "lakehouse"
    return bool(lh_root.is_dir() and not _has_eager_experiment_dirs(ws_root))


def _load_campaign_ir(
    ws_root: Path,
    catalog: Any,
    cid: Optional[str],
) -> Any:
    from ramble.ir import CampaignIR, load_ir, loads_ir
    from ramble.ir.compat import compile_workspace

    staged_ir = ws_root / ".ramble" / "ir" / "campaign.ir.json"
    if staged_ir.is_file():
        try:
            loaded = load_ir(staged_ir)
            if isinstance(loaded, CampaignIR) and (cid is None or loaded.campaign_id == cid):
                return loaded
        except Exception:
            pass

    if catalog is not None:
        try:
            query_sql = (
                "SELECT campaign_id, ir_json FROM campaigns WHERE campaign_id = ?"
                if cid is not None
                else "SELECT campaign_id, ir_json FROM campaigns"
            )
            params: Tuple[Any, ...] = (cid,) if cid is not None else ()
            for row in catalog.query(query_sql, params):
                raw_json = row.get("ir_json")
                if raw_json and raw_json != "{}":
                    try:
                        parsed = loads_ir(str(raw_json))
                        if isinstance(parsed, CampaignIR):
                            return parsed
                    except Exception:
                        continue
        except Exception:
            pass

    try:
        return compile_workspace(ws_root, campaign_id=cid)
    except Exception:
        return None


def _discover_v1_app_extra_foms(exp: Any) -> List[Dict[str, Any]]:
    """Fallback: read static regex FOM specs from v1 ApplicationBase if IR has none."""
    if getattr(exp.workload, "metric_extractors", ()):
        return []
    app_name = getattr(exp.workload, "application", "") or ""
    if not app_name:
        return []
    try:
        import ramble.repository

        app_cls = ramble.repository.get(app_name, ramble.repository.ObjectTypes.applications)
    except Exception:
        return []

    foms_map = getattr(app_cls, "figures_of_merit", None) or {}
    contexts_map = getattr(app_cls, "figure_of_merit_contexts", None) or {}
    out: List[Dict[str, Any]] = []
    for fom_name, fom_def in foms_map.items():
        if not isinstance(fom_def, dict):
            continue
        regex = fom_def.get("regex")
        if not regex:
            continue
        ctx_regex = None
        ctx_names = fom_def.get("contexts")
        if isinstance(ctx_names, (list, tuple)) and ctx_names:
            first_ctx = contexts_map.get(ctx_names[0])
            if isinstance(first_ctx, dict):
                ctx_regex = first_ctx.get("regex")
        raw_ft = fom_def.get("fom_type")
        ft_str = str(getattr(raw_ft, "name", raw_ft or "UNDEFINED"))
        out.append(
            {
                "name": str(fom_name),
                "regex": str(regex),
                "group": fom_def.get("group_name") or fom_def.get("fom_group"),
                "units": str(fom_def.get("units") or ""),
                "fom_type": ft_str,
                "context_regex": ctx_regex,
                "origin": app_name,
            }
        )
    return out


def _locate_run_log(
    row: Dict[str, Any],
    art_rows_for_run: Sequence[Dict[str, Any]],
    registry: Any,
    ws_root: Path,
) -> Tuple[Optional[str], Optional[Path]]:
    """Return `(log_text, log_file_path)` from CAS log artifacts or existing disk log."""
    from ramble.artifacts.cas import normalize_sha256_hex

    # Prefer latest attempt's `stdout.log` (or any `role == 'log'`) stored in CAS
    log_arts = [
        a
        for a in art_rows_for_run
        if str(a.get("role") or "").lower() == "log"
        and str(a.get("storage_mode") or "").lower() == "cas"
    ]
    if log_arts:
        log_arts.sort(
            key=lambda a: (
                1 if str(a.get("name") or "") == "stdout.log" else 0,
                int(a.get("attempt") or 0),
            ),
            reverse=True,
        )
        for art in log_arts:
            sha = art.get("sha256_or_fingerprint")
            if not sha:
                continue
            try:
                digest = normalize_sha256_hex(str(sha))
            except ValueError:
                continue
            if registry.cas.exists(digest):
                blob_path = registry.cas.path_for(digest)
                try:
                    return blob_path.read_text(encoding="utf-8", errors="replace"), blob_path
                except OSError:
                    continue

    # Fallback: already-existing on-disk experiment log (never creates any directories)
    rid = str(row.get("run_id") or "")
    app_raw, wl_raw, leaf, _ = strip_experiment_parts(
        row.get("application"),
        row.get("workload"),
        row.get("experiment_name"),
        rid,
    )
    cand_dir = (
        ws_root
        / "experiments"
        / safe_dir_name(app_raw)
        / safe_dir_name(wl_raw)
        / safe_dir_name(leaf)
    )
    if cand_dir.is_dir():
        for fname in (f"{safe_dir_name(leaf)}.out", "stdout.log"):
            fpath = cand_dir / fname
            if fpath.is_file():
                try:
                    return fpath.read_text(encoding="utf-8", errors="replace"), fpath
                except OSError:
                    pass
    return None, None


def _build_runs_data_for_verify(
    analysis: Any,
    *,
    matched_run_ids: Optional[Set[str]] = None,
) -> List[Dict[str, Any]]:
    runs = analysis.to_records("runs")
    mets = analysis.to_records("metrics_summary")
    met_by_run: Dict[str, Dict[Any, Any]] = {}
    for m in mets:
        rid = str(m.get("run_id") or "")
        if not rid:
            continue
        mname = str(m.get("metric_name") or "")
        if not mname:
            continue
        val = m.get("value")
        val_str = m.get("value_str")
        chosen = float(val) if val is not None else val_str
        if chosen is not None:
            bucket = met_by_run.setdefault(rid, {})
            bucket[mname] = chosen
            fctx = m.get("fom_context")
            if fctx:
                bucket[(str(fctx), mname)] = chosen

    enriched: List[Dict[str, Any]] = []
    for r in runs:
        rid = str(r.get("run_id") or "")
        if not rid:
            continue
        if matched_run_ids is not None and rid not in matched_run_ids:
            continue
        enriched.append(
            {
                "run_id": rid,
                "campaign_id": r.get("campaign_id"),
                "experiment_name": r.get("experiment_name"),
                "workload": r.get("workload"),
                "system": r.get("system"),
                "env_hash": r.get("env_hash"),
                "status": r.get("status"),
                "params": parse_params_dict(r.get("params")),
                "metrics": met_by_run.get(rid, {}),
                "wall_sec": r.get("wall_sec"),
                "cost_usd": r.get("cost_usd"),
                "energy_kwh": r.get("energy_kwh"),
            }
        )
    return enriched


def _run_verify_gate(
    args: Any,
    *,
    lh_root: Path,
    camp_ir: Any,
    cid: Optional[str],
    matched_run_ids: Optional[Set[str]],
    log_file_by_run: Dict[str, str],
    run_dir_by_run: Dict[str, Path],
    prefer_duckdb: bool,
    write_lakehouse: bool,
) -> int:
    from ramble.analyze import load
    from ramble.campaign.contracts import TERMINAL_RUN_STATUSES
    from ramble.lakehouse import LakehouseWriter
    from ramble.verify import (
        BigQueryV1ResultsReader,
        JsonV1ResultsReader,
        SqlV1ResultsReader,
        VerificationConfigError,
        VerificationContext,
        VerificationEngine,
        VerificationExitCode,
        compute_exit_code,
        format_json_report,
        format_junit_xml,
        format_markdown_report,
        format_sarif_json,
    )

    if cid is None and camp_ir is not None:
        cid = camp_ir.campaign_id
    if cid is None:
        print("Verification configuration error: could not determine campaign_id")
        return int(VerificationExitCode.CONFIG_ERROR)

    runs_data: List[Dict[str, Any]] = []
    baseline_rows: List[Dict[str, Any]] = []
    if lh_root.is_dir():
        analysis = load(lh_root, campaign_id=cid, prefer_duckdb=prefer_duckdb)
        try:
            runs_data = _build_runs_data_for_verify(analysis, matched_run_ids=matched_run_ids)
            baseline_rows = analysis.to_records("v_baseline_metrics")
        finally:
            analysis.close()

    terminal_statuses = {s.value for s in TERMINAL_RUN_STATUSES}
    allow_incomplete = bool(getattr(args, "allow_incomplete", False))
    strict = bool(getattr(args, "strict", False))
    campaign_incomplete = False
    if not allow_incomplete and runs_data:
        for r in runs_data:
            st = str(r.get("status") or "").upper()
            if st not in terminal_statuses:
                campaign_incomplete = True
                break

    v1_readers = {
        "json_v1": JsonV1ResultsReader(),
        "sql_v1": SqlV1ResultsReader(),
        "bigquery_v1": BigQueryV1ResultsReader(),
    }
    baseline_dir = (
        Path(args.baseline_dir).expanduser().resolve()
        if getattr(args, "baseline_dir", None)
        else None
    )
    engine = VerificationEngine()

    if campaign_incomplete:
        exit_code = int(VerificationExitCode.CAMPAIGN_INCOMPLETE)
        all_results: List[Any] = []
    else:
        all_results = []
        try:
            if camp_ir is not None:
                runs_by_id = {str(r["run_id"]): r for r in runs_data}
                runs_by_name = {
                    str(r.get("experiment_name") or ""): r
                    for r in runs_data
                    if r.get("experiment_name")
                }
                terminal_run_ids = {
                    str(r["run_id"])
                    for r in runs_data
                    if str(r.get("status") or "").upper() in terminal_statuses
                }

                for exp in camp_ir.experiments:
                    if not exp.assertions:
                        continue
                    if matched_run_ids is not None and exp.run_id not in matched_run_ids:
                        continue
                    rdata = runs_by_id.get(exp.run_id) or runs_by_name.get(exp.name) or {}
                    effective_rid = str(rdata.get("run_id") or exp.run_id)
                    if (
                        allow_incomplete
                        and terminal_run_ids
                        and effective_rid not in terminal_run_ids
                    ):
                        continue
                    run_metrics = dict(rdata.get("metrics") or {})
                    run_vars = dict(rdata.get("params") or {})
                    for k, v in (getattr(exp.workload, "variables", None) or {}).items():
                        run_vars.setdefault(str(k), v)
                    log_path_str = log_file_by_run.get(effective_rid) or log_file_by_run.get(
                        exp.run_id
                    )
                    if log_path_str:
                        run_vars["log_file"] = log_path_str
                    rdir = run_dir_by_run.get(effective_rid) or run_dir_by_run.get(exp.run_id)
                    run_ctx = VerificationContext(
                        campaign_id=cid,
                        run_id=effective_rid,
                        experiment=exp,
                        run_dir=rdir,
                        metrics_summary=run_metrics,
                        runs_data=[rdata] if rdata else [],
                        lakehouse_baseline_rows=baseline_rows,
                        system_profiles=dict(camp_ir.systems),
                        v1_readers=v1_readers,
                        baseline_dir=baseline_dir,
                        variables=run_vars,
                    )
                    all_results.extend(engine.verify_run(cid, effective_rid, exp, ctx=run_ctx))

                if camp_ir.campaign_assertions:
                    eval_runs_data = (
                        [
                            r
                            for r in runs_data
                            if str(r.get("status") or "").upper() in terminal_statuses
                        ]
                        if (allow_incomplete and terminal_run_ids)
                        else runs_data
                    )
                    camp_ctx = VerificationContext(
                        campaign_id=cid,
                        runs_data=eval_runs_data,
                        lakehouse_baseline_rows=baseline_rows,
                        system_profiles=dict(camp_ir.systems),
                        v1_readers=v1_readers,
                        baseline_dir=baseline_dir,
                    )
                    all_results.extend(engine.verify_campaign(cid, camp_ir, ctx=camp_ctx))
            exit_code = compute_exit_code(all_results, strict=strict)
        except VerificationConfigError as exc:
            print(f"Verification configuration error: {exc}")
            return int(VerificationExitCode.CONFIG_ERROR)

    if write_lakehouse and lh_root.is_dir() and all_results:
        writer = LakehouseWriter(lh_root, force_sqlite_only=not prefer_duckdb)
        writer.append_rows("assertions", [r.to_lakehouse_row() for r in all_results])

    verify_fmt = getattr(args, "verify_format", "markdown") or "markdown"
    camp_name = camp_ir.name if camp_ir is not None else ""
    env_hash = (
        camp_ir.experiments[0].env_hash if (camp_ir is not None and camp_ir.experiments) else ""
    )
    if verify_fmt == "junit":
        rendered = format_junit_xml(
            all_results,
            campaign_id=cid,
            campaign_name=camp_name,
            env_hash=env_hash,
        )
    elif verify_fmt == "sarif":
        rendered = format_sarif_json(all_results, campaign_id=cid)
    elif verify_fmt == "json":
        rendered = format_json_report(
            all_results,
            campaign_id=cid,
            exit_code=exit_code,
            metadata={"campaign_incomplete": campaign_incomplete, "strict": strict},
        )
    else:
        rendered = format_markdown_report(
            all_results,
            campaign_id=cid,
            campaign_name=camp_name,
            env_hash=env_hash,
        )

    verify_out = getattr(args, "verify_output", None)
    if verify_out:
        out_path = Path(verify_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="" if rendered.endswith("\n") else "\n")

    return exit_code


def _run_lazy_analyze(ws: Any, ws_root: Path, args: Any) -> int:
    from ramble.artifacts import HybridArtifactRegistry
    from ramble.lakehouse import (
        LakehouseCatalog,
        LakehouseWriter,
        extract_foms_from_experiment,
        project_v1_results,
        render_v1_results_files,
    )
    from ramble.verify import VerificationExitCode

    lh_root = ws_root / ".ramble" / "lakehouse"
    prefer_duckdb = not bool(getattr(args, "no_duckdb", False))
    no_lakehouse = bool(getattr(args, "no_lakehouse", False))
    do_verify = bool(getattr(args, "verify", False))

    if args.dry_run:
        print(f"[dry-run] Would analyze Ramble 2.0 lazy workspace {ws.name} from {lh_root}")
        return 0

    if not lh_root.is_dir():
        if do_verify:
            print(
                "Verification configuration error: no Ramble 2.0 lakehouse found at "
                f"{lh_root}; run `ramble workspace setup` and `ramble on` first."
            )
            return int(VerificationExitCode.CONFIG_ERROR)
        logger.die(
            f"No Ramble 2.0 lakehouse found at {lh_root}; "
            "run `ramble workspace setup` and `ramble on` first."
        )

    cas_root = resolve_cas_root(lh_root)
    catalog = LakehouseCatalog(lh_root, prefer_duckdb=prefer_duckdb)
    registry = HybridArtifactRegistry(cas_root=cas_root)
    cid_opt = getattr(args, "campaign_id", None)
    has_filters = has_any_filter_args(args, include_env_filter_group=True)

    log_file_by_run: Dict[str, str] = {}
    run_dir_by_run: Dict[str, Path] = {}
    new_metrics_rows: List[Dict[str, Any]] = []

    with catalog.session():
        cid = cid_opt or resolve_active_campaign_id(lh_root)
        scoped_rows = load_scoped_runs(
            lh_root,
            campaign_id=cid,
            prefer_duckdb=prefer_duckdb,
            catalog=catalog,
        )
        if cid is None and scoped_rows:
            cid = str(scoped_rows[0].get("campaign_id") or "")

        camp_ir = _load_campaign_ir(ws_root, catalog, cid)
        exp_by_id = {exp.run_id: exp for exp in camp_ir.experiments} if camp_ir is not None else {}

        matched_pairs = filter_lakehouse_runs_with_ctx(
            scoped_rows,
            args,
            ws=ws,
            catalog=catalog,
            cas_root=cas_root,
        )
        matched_rows = [row for row, _ in matched_pairs]
        matched_run_ids = [str(row["run_id"]) for row in matched_rows]

        # Inspect existing metrics_summary and log artifacts once for idempotent FOM extraction
        existing_metric_keys: Dict[str, Set[Tuple[str, str, str]]] = {}
        arts_by_run: Dict[str, List[Dict[str, Any]]] = {}
        if cid is not None:
            for mrow in catalog.query(
                "SELECT run_id, metric_name, fom_context, context "
                "FROM metrics_summary WHERE campaign_id = ?",
                (cid,),
            ):
                m_rid = str(mrow.get("run_id") or "")
                existing_metric_keys.setdefault(m_rid, set()).add(
                    (
                        str(mrow.get("metric_name") or ""),
                        str(mrow.get("fom_context") or "null"),
                        str(mrow.get("context") or "fom"),
                    )
                )
            for arow in catalog.query(
                "SELECT run_id, attempt, role, name, sha256_or_fingerprint, uri, storage_mode "
                "FROM artifacts WHERE campaign_id = ?",
                (cid,),
            ):
                a_rid = str(arow.get("run_id") or "")
                if a_rid:
                    arts_by_run.setdefault(a_rid, []).append(arow)

        executed_statuses = {"SUCCEEDED", "FAILED", "TIMED_OUT", "EARLY_STOPPED"}
        for row in matched_rows:
            rid = str(row["run_id"])
            status = str(row.get("status") or "").upper()
            attempts = int(row.get("attempts") or 0)
            if status not in executed_statuses and attempts <= 0:
                continue

            log_text, log_path = _locate_run_log(row, arts_by_run.get(rid, ()), registry, ws_root)
            if log_path is not None:
                log_file_by_run[rid] = str(log_path)
                if log_path.parent.parent != cas_root:
                    run_dir_by_run[rid] = log_path.parent

            exp = exp_by_id.get(rid)
            if exp is not None and log_text is not None:
                extra_foms = _discover_v1_app_extra_foms(exp)
                extracted = extract_foms_from_experiment(
                    exp,
                    log_text,
                    attempt=max(1, attempts),
                    wall_sec=row.get("wall_sec"),
                    extra_foms=extra_foms,
                )
                seen_keys = existing_metric_keys.setdefault(rid, set())
                for mrow in extracted:
                    key = (
                        str(mrow.get("metric_name") or ""),
                        str(mrow.get("fom_context") or "null"),
                        str(mrow.get("context") or "fom"),
                    )
                    if key not in seen_keys:
                        seen_keys.add(key)
                        new_metrics_rows.append(mrow)

    if new_metrics_rows and not no_lakehouse:
        writer = LakehouseWriter(lh_root, force_sqlite_only=not prefer_duckdb)
        writer.append_rows("metrics_summary", new_metrics_rows)

    payload = project_v1_results(
        lh_root,
        campaign_id=cid,
        run_ids=matched_run_ids if has_filters else None,
        prefer_duckdb=prefer_duckdb,
    )

    output_formats = list(getattr(args, "output_formats", None) or ["text"])
    render_v1_results_files(
        payload,
        ws_root,
        output_formats=output_formats,
        print_results=bool(getattr(args, "print_results", False)),
    )

    if getattr(args, "upload", False):
        import ramble.uploader

        ramble.uploader.upload_results(payload.to_v1_dict())

    if do_verify:
        return _run_verify_gate(
            args,
            lh_root=lh_root,
            camp_ir=camp_ir,
            cid=cid,
            matched_run_ids=set(matched_run_ids) if has_filters else None,
            log_file_by_run=log_file_by_run,
            run_dir_by_run=run_dir_by_run,
            prefer_duckdb=prefer_duckdb,
            write_lakehouse=not no_lakehouse,
        )

    return 0


def _collect_eager_log_paths(
    ws: Any,
    ws_root: Path,
    camp_ir: Any,
) -> Tuple[Dict[str, str], Dict[str, Path]]:
    """Map run_ids (and experiment names) to eager experiment log files & directories."""
    log_file_by_run: Dict[str, str] = {}
    run_dir_by_run: Dict[str, Path] = {}

    v1_results = getattr(ws, "results", None) or {}
    v1_exps_by_name: Dict[str, Dict[str, Any]] = {}
    raw_exps = v1_results.get("experiments") if isinstance(v1_results, dict) else None
    if isinstance(raw_exps, list):
        for entry in raw_exps:
            if isinstance(entry, dict) and entry.get("name"):
                v1_exps_by_name[str(entry["name"])] = entry
    elif isinstance(raw_exps, dict):
        for ename, entry in raw_exps.items():
            if isinstance(entry, dict):
                v1_exps_by_name[str(ename)] = entry

    exps = camp_ir.experiments if camp_ir is not None else ()
    for exp in exps:
        rid = str(exp.run_id)
        entry = v1_exps_by_name.get(exp.name)
        if entry is not None:
            rvars = entry.get("RAMBLE_VARIABLES") or {}
            if isinstance(rvars, dict):
                if rvars.get("log_file"):
                    log_file_by_run[rid] = str(rvars["log_file"])
                if rvars.get("experiment_run_dir"):
                    run_dir_by_run[rid] = Path(str(rvars["experiment_run_dir"]))
        if rid not in log_file_by_run:
            app_raw, wl_raw, leaf, _ = strip_experiment_parts(
                exp.workload.application,
                exp.workload.name,
                exp.name,
                rid,
            )
            edir = (
                ws_root
                / "experiments"
                / safe_dir_name(app_raw)
                / safe_dir_name(wl_raw)
                / safe_dir_name(leaf)
            )
            if edir.is_dir():
                run_dir_by_run[rid] = edir
                cand = edir / f"{safe_dir_name(leaf)}.out"
                if cand.is_file():
                    log_file_by_run[rid] = str(cand)
    return log_file_by_run, run_dir_by_run


def _run_eager_v1_analyze(
    ws: Any,
    ws_root: Path,
    args: Any,
    workspace_run_pipeline: Callable[..., Any],
) -> int:
    current_pipeline = ramble.pipeline.pipelines.analyze
    ws.repeat_success_strict = ramble.config.get("config:repeat_success_strict")

    filters = ramble.filters.Filters.from_args(args)

    if args.fom_origin_types:
        fom_origin_types = [item for sublist in args.fom_origin_types for item in sublist]
    else:
        fom_origin_types = None

    pipeline_cls = ramble.pipeline.pipeline_class(current_pipeline)

    logger.debug("Analyzing workspace")
    pipeline = pipeline_cls(
        ws,
        filters,
        output_formats=args.output_formats,
        upload=args.upload,
        print_results=args.print_results,
        summary_only=args.summary_only,
        fom_origin_types=fom_origin_types,
    )

    with ws.read_transaction():
        workspace_run_pipeline(args, pipeline)

    lh_root = ws_root / ".ramble" / "lakehouse"
    do_verify = bool(getattr(args, "verify", False))
    no_lakehouse = bool(getattr(args, "no_lakehouse", False))
    prefer_duckdb = not bool(getattr(args, "no_duckdb", False))

    # Classic eager v1 workspace with no `.ramble/lakehouse` and no `--verify`: zero side effects!
    if args.dry_run or (not lh_root.is_dir() and not do_verify):
        return 0

    cid: Optional[str] = getattr(args, "campaign_id", None)
    if not no_lakehouse and getattr(ws, "results", None):
        from ramble.lakehouse import ingest_v1_results_to_lakehouse

        summary = ingest_v1_results_to_lakehouse(
            lh_root,
            ws.results,
            workspace_root=ws_root,
            campaign_id=cid,
            force_sqlite_only=not prefer_duckdb,
        )
        if cid is None and summary.get("campaign_id"):
            cid = str(summary["campaign_id"])

    if not do_verify:
        return 0

    from ramble.lakehouse import LakehouseCatalog

    catalog = LakehouseCatalog(lh_root, prefer_duckdb=prefer_duckdb) if lh_root.is_dir() else None
    camp_ir = _load_campaign_ir(ws_root, catalog, cid)
    log_file_by_run, run_dir_by_run = _collect_eager_log_paths(ws, ws_root, camp_ir)

    return _run_verify_gate(
        args,
        lh_root=lh_root,
        camp_ir=camp_ir,
        cid=cid,
        matched_run_ids=None,
        log_file_by_run=log_file_by_run,
        run_dir_by_run=run_dir_by_run,
        prefer_duckdb=prefer_duckdb,
        write_lakehouse=not no_lakehouse,
    )


def run_workspace_analyze(args: Any, workspace_run_pipeline: Callable[..., Any]) -> int:
    """Entry point for `ramble workspace analyze` (dispatches lazy v2 vs classic eager v1)."""
    ws = ramble.cmd.require_active_workspace("workspace analyze", args.dry_run)
    ws_root = Path(ws.root).expanduser().resolve()

    if _should_use_lazy_analyze(ws_root):
        return _run_lazy_analyze(ws, ws_root, args)

    return _run_eager_v1_analyze(ws, ws_root, args, workspace_run_pipeline)
