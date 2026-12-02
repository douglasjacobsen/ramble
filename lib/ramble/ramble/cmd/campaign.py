# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import ramble.cmd
import ramble.cmd.common
import ramble.workspace
from ramble.cmd.common.run_resolver import (
    discover_default_lakehouse_root,
    resolve_active_campaign_id,
    resolve_lakehouse_root,
)
from ramble.util.logger import logger

description = "compile, advance, inspect status, verify, and export Ramble 2.0 campaigns"
section = "campaigns"
level = "short"

subcommands = [
    "compile",
    "advance",
    "status",
    "verify",
    "export",
]


def campaign_compile_setup_parser(subparser):
    """compile a Ramble v1 workspace or YAML file into canonical CampaignIR"""
    subparser.add_argument(
        "source",
        nargs="?",
        default=None,
        help="path to a Ramble workspace directory or YAML file (default: active workspace)",
    )
    subparser.add_argument(
        "--ir-dump",
        "-o",
        "--output",
        dest="ir_dump",
        default=None,
        help="write compiled canonical CampaignIR JSON to PATH (or '-' for stdout)",
    )
    subparser.add_argument(
        "--strict-compat",
        dest="strict_compat",
        action="store_true",
        default=False,
        help="promote Ramble v1 compatibility deprecation warnings to errors",
    )
    subparser.add_argument(
        "--campaign-id",
        dest="campaign_id",
        default=None,
        help="optional explicit campaign UUIDv7/ULID",
    )
    subparser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        default=False,
        help="print compiled canonical CampaignIR JSON to stdout",
    )


def _compile_source(source: Optional[str], args: Any) -> Any:
    from ramble.ir.compat import compile_workspace, compile_yaml

    if source is not None:
        src_path = Path(source).expanduser().resolve()
        if src_path.is_dir():
            return compile_workspace(
                src_path,
                campaign_id=args.campaign_id,
                strict_compat=args.strict_compat,
            )
        if src_path.is_file():
            return compile_yaml(
                src_path,
                campaign_id=args.campaign_id,
                strict_compat=args.strict_compat,
            )
        logger.die(f"Compile source does not exist: {src_path}")

    ws = ramble.workspace.active_workspace()
    ws_path = ws.root if ws is not None else ramble.cmd.find_workspace_path(args)
    if not ws_path:
        logger.die(
            "ramble campaign compile requires a workspace/YAML path or an active Ramble workspace"
        )
    return compile_workspace(
        Path(ws_path),
        campaign_id=args.campaign_id,
        strict_compat=args.strict_compat,
    )


def campaign_compile(args):
    """compile a Ramble v1 workspace or YAML file into canonical CampaignIR"""
    from ramble.ir import dump_ir, dumps_ir

    campaign_ir = _compile_source(args.source, args)

    if args.ir_dump:
        if args.ir_dump == "-":
            print(dumps_ir(campaign_ir))
            return 0
        out = dump_ir(campaign_ir, Path(args.ir_dump))
        print(f"Wrote CampaignIR to {out}")

    if args.as_json:
        print(dumps_ir(campaign_ir))
        return 0

    print(
        f"Compiled campaign {campaign_ir.campaign_id} ({campaign_ir.name}): "
        f"mode={campaign_ir.mode.value} experiments={len(campaign_ir.experiments)} "
        f"systems={len(campaign_ir.systems)} ir_hash={campaign_ir.ir_hash[:19]}"
    )
    return 0


def campaign_advance_setup_parser(subparser):
    """execute one fenced, idempotent CampaignController advance step"""
    subparser.add_argument(
        "ir_path",
        help="path to a compiled CampaignIR JSON file or YAML file",
    )
    subparser.add_argument(
        "--state-store",
        dest="state_store",
        default=None,
        help="override StateStore URI (defaults to CampaignIR.state_store_uri)",
    )
    subparser.add_argument(
        "--caller-id",
        dest="caller_id",
        default=None,
        help="lease owner identifier (default: cli:<pid>)",
    )
    subparser.add_argument(
        "--lease-ttl",
        dest="lease_ttl",
        type=float,
        default=90.0,
        help="controller lease TTL in seconds (default: 90.0)",
    )
    subparser.add_argument(
        "--release-human-gate",
        dest="release_human_gate",
        action="store_true",
        default=False,
        help="release a pending human review gate",
    )
    subparser.add_argument(
        "--no-dispatch",
        dest="no_dispatch",
        action="store_true",
        default=False,
        help="reconcile state without dispatching new frontiers",
    )
    subparser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        default=False,
        help="emit AdvanceResult as JSON",
    )


def _load_campaign_ir_any(path: Path) -> Any:
    from ramble.ir import CampaignIR, load_ir
    from ramble.ir.compat import compile_workspace, compile_yaml

    if path.is_dir():
        return compile_workspace(path)
    if path.suffix.lower() in (".yaml", ".yml"):
        return compile_yaml(path)
    loaded = load_ir(path)
    if not isinstance(loaded, CampaignIR):
        logger.die(f"Expected CampaignIR in {path}, got {type(loaded).__name__}")
    return loaded


def campaign_advance(args):
    """execute one fenced, idempotent CampaignController advance step"""
    from ramble.campaign import CampaignController
    from ramble.state import open_state_store

    src_path = Path(args.ir_path).expanduser().resolve()
    if not src_path.exists():
        logger.die(f"Campaign IR/YAML path not found: {src_path}")
    campaign_ir = _load_campaign_ir_any(src_path)

    store_uri = args.state_store or campaign_ir.state_store_uri
    store = open_state_store(store_uri)
    controller = CampaignController(campaign_ir, store)
    caller_id = args.caller_id or f"cli-advance:{os.getpid()}"
    res = controller.advance(
        caller_id=caller_id,
        lease_ttl_sec=args.lease_ttl,
        release_human_gate=args.release_human_gate,
        allow_dispatch=not args.no_dispatch,
    )
    payload = {
        "campaign_id": campaign_ir.campaign_id,
        "outcome": res.outcome,
        "events_processed": res.events_processed,
        "frontiers_dispatched": list(res.frontiers_dispatched),
        "early_stops_issued": list(res.early_stops_issued),
        "retries_scheduled": list(res.retries_scheduled),
    }
    if args.as_json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(
            f"Campaign {campaign_ir.campaign_id}: outcome={res.outcome} "
            f"events={res.events_processed} frontiers={len(res.frontiers_dispatched)} "
            f"early_stops={len(res.early_stops_issued)} retries={len(res.retries_scheduled)}"
        )
    return 0


def campaign_status_setup_parser(subparser):
    """show campaign and per-run execution status from StateStore or Lakehouse"""
    subparser.add_argument(
        "campaign_id",
        nargs="?",
        default=None,
        help="campaign_id to inspect (auto-detected if omitted)",
    )
    subparser.add_argument(
        "--state-store",
        dest="state_store",
        default=None,
        help="StateStore URI or directory path",
    )
    subparser.add_argument(
        "-l",
        "--lakehouse",
        default=None,
        help=(
            "optional Result Lakehouse or workspace directory "
            "(default: active workspace .ramble/lakehouse)"
        ),
    )
    subparser.add_argument(
        "--ir",
        dest="ir_path",
        default=None,
        help="optional CampaignIR JSON path to infer campaign_id and state_store_uri",
    )
    subparser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        default=False,
        help="emit status summary as JSON",
    )


def campaign_status(args):
    """show campaign and per-run execution status from StateStore or Lakehouse"""
    from ramble.analyze import load
    from ramble.state import open_state_store

    cid = args.campaign_id
    store_uri = args.state_store
    if args.ir_path:
        camp_ir = _load_campaign_ir_any(Path(args.ir_path).expanduser().resolve())
        cid = cid or camp_ir.campaign_id
        store_uri = store_uri or camp_ir.state_store_uri

    if store_uri:
        store = open_state_store(store_uri)
        if cid is None:
            root = getattr(store, "root_path", None) or getattr(store, "root", None)
            if root is not None and (Path(root) / "campaigns").is_dir():
                cands = sorted(p.name for p in (Path(root) / "campaigns").iterdir() if p.is_dir())
                if cands:
                    cid = cands[-1]
        if cid is None:
            logger.die("No campaign_id provided and none found in state store")
        snap = store.get_campaign_snapshot(cid)
        if snap is None:
            logger.die(f"No snapshot found for campaign_id={cid!r} in {store_uri}")
        counts: Dict[str, int] = {}
        runs_list: List[Dict[str, Any]] = []
        for rid in sorted(snap.runs.keys()):
            rsnap = snap.runs[rid]
            st = rsnap.status.value if hasattr(rsnap.status, "value") else str(rsnap.status)
            counts[st] = counts.get(st, 0) + 1
            runs_list.append(
                {
                    "run_id": rid,
                    "status": st,
                    "attempt": rsnap.current_attempt,
                    "system": rsnap.system,
                    "workload": rsnap.workload,
                }
            )
        payload = {
            "campaign_id": snap.campaign_id,
            "name": snap.name,
            "mode": snap.mode,
            "status_counts": counts,
            "runs": runs_list,
        }
        if args.as_json:
            print(json.dumps(payload, indent=2, sort_keys=True))
        else:
            print(f"Campaign {snap.campaign_id} ({snap.name}) mode={snap.mode}")
            print(f"  status_counts: {counts}")
            for r in runs_list:
                print(
                    f"  - {r['run_id']}  status={r['status']}  attempt={r['attempt']}  "
                    f"system={r['system']}"
                )
        return 0

    lh_root: Optional[Path] = (
        resolve_lakehouse_root(args.lakehouse)
        if args.lakehouse
        else discover_default_lakehouse_root()
    )
    if lh_root is not None:
        if cid is None:
            cid = resolve_active_campaign_id(lh_root)
        analysis = load(lh_root, campaign_id=cid)
        try:
            runs = analysis.to_records("runs")
            counts = {}
            for r in runs:
                st = str(r.get("status", "UNKNOWN"))
                counts[st] = counts.get(st, 0) + 1
            payload = {
                "campaign_id": cid or (runs[0].get("campaign_id") if runs else None),
                "total_runs": len(runs),
                "status_counts": counts,
                "runs": [
                    {
                        "run_id": r.get("run_id"),
                        "status": r.get("status"),
                        "system": r.get("system"),
                        "workload": r.get("workload"),
                    }
                    for r in runs
                ],
            }
            if args.as_json:
                print(json.dumps(payload, indent=2, sort_keys=True))
            else:
                print(f"Campaign {payload['campaign_id']}: runs={len(runs)} counts={counts}")
            return 0
        finally:
            analysis.close()

    logger.die("ramble campaign status requires --state-store, --lakehouse, or --ir")


def campaign_verify_setup_parser(subparser):
    """evaluate run & campaign assertions and emit CI reports with exit codes 0..4"""
    subparser.add_argument(
        "source",
        nargs="?",
        default=None,
        help="path to CampaignIR JSON, YAML file, or lakehouse directory",
    )
    subparser.add_argument(
        "-l",
        "--lakehouse",
        default=None,
        help=(
            "path to Result Lakehouse or workspace directory "
            "(default: active workspace .ramble/lakehouse)"
        ),
    )
    subparser.add_argument(
        "--campaign-id",
        dest="campaign_id",
        default=None,
        help="campaign_id to verify (inferred from IR or lakehouse if omitted)",
    )
    subparser.add_argument(
        "--baseline-dir",
        dest="baseline_dir",
        default=None,
        help="directory for Git-backed baseline JSON files",
    )
    subparser.add_argument(
        "--format",
        dest="report_format",
        choices=["markdown", "junit", "sarif", "json"],
        default="markdown",
        help="CI output report format (default: markdown)",
    )
    subparser.add_argument(
        "-o",
        "--output",
        default=None,
        help="optional file path to write the formatted report",
    )
    subparser.add_argument(
        "--strict",
        action="store_true",
        default=False,
        help="treat WARN assertions as non-zero exit code 2 (STRICT_WARN)",
    )
    subparser.add_argument(
        "--allow-incomplete",
        dest="allow_incomplete",
        action="store_true",
        default=False,
        help="evaluate available runs even if campaign has non-terminal or infra-failed runs",
    )
    subparser.add_argument(
        "--write-lakehouse",
        dest="write_lakehouse",
        action="store_true",
        default=False,
        help="append AssertionResult rows to the lakehouse assertions table",
    )
    subparser.add_argument(
        "--no-duckdb",
        dest="no_duckdb",
        action="store_true",
        default=False,
        help="force SQLite fallback query engine instead of DuckDB",
    )


def _build_runs_data_from_analysis(analysis: Any) -> List[Dict[str, Any]]:
    runs = analysis.to_records("runs")
    mets = analysis.to_records("metrics_summary")
    met_by_run: Dict[str, Dict[str, Any]] = {}
    for m in mets:
        rid = str(m.get("run_id"))
        mname = str(m.get("metric_name"))
        val = m.get("value")
        if val is not None:
            met_by_run.setdefault(rid, {})[mname] = float(val)
        elif m.get("value_str") is not None:
            met_by_run.setdefault(rid, {})[mname] = str(m.get("value_str"))

    enriched: List[Dict[str, Any]] = []
    for r in runs:
        rid = str(r.get("run_id"))
        raw_params = r.get("params")
        if isinstance(raw_params, str):
            try:
                params = json.loads(raw_params)
            except ValueError:
                params = {}
        elif isinstance(raw_params, dict):
            params = dict(raw_params)
        else:
            params = {}
        enriched.append(
            {
                "run_id": rid,
                "campaign_id": r.get("campaign_id"),
                "application": r.get("application"),
                "workload": r.get("workload"),
                "experiment_name": r.get("experiment_name"),
                "system": r.get("system"),
                "env_hash": r.get("env_hash"),
                "status": r.get("status"),
                "params": params,
                "metrics": met_by_run.get(rid, {}),
                "wall_sec": r.get("wall_sec"),
                "cost_usd": r.get("cost_usd"),
                "energy_kwh": r.get("energy_kwh"),
            }
        )
    return enriched


def campaign_verify(args):
    """evaluate run & campaign assertions and emit CI reports with exit codes 0..4"""
    from ramble.analyze import load
    from ramble.campaign.contracts import TERMINAL_RUN_STATUSES
    from ramble.ir import CampaignIR, loads_ir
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

    camp_ir: Any = None
    lh_path: Optional[Path] = resolve_lakehouse_root(args.lakehouse) if args.lakehouse else None

    if args.source:
        src = Path(args.source).expanduser().resolve()
        if src.is_file():
            try:
                camp_ir = _load_campaign_ir_any(src)
            except Exception as exc:
                print(f"Verification configuration error: {exc}")
                return int(VerificationExitCode.CONFIG_ERROR)
        elif src.is_dir():
            if (src / "configs" / "ramble.yaml").is_file() and lh_path is not None:
                camp_ir = _load_campaign_ir_any(src)
            elif lh_path is None:
                lh_path = resolve_lakehouse_root(str(src))
        else:
            print(f"Verification configuration error: source not found: {src}")
            return int(VerificationExitCode.CONFIG_ERROR)

    if lh_path is None:
        lh_path = discover_default_lakehouse_root()

    cid = (
        args.campaign_id
        or (camp_ir.campaign_id if camp_ir is not None else None)
        or (resolve_active_campaign_id(lh_path) if lh_path is not None else None)
    )
    runs_data: List[Dict[str, Any]] = []
    baseline_rows: List[Dict[str, Any]] = []
    campaign_incomplete = False
    analysis: Any = None

    if lh_path is not None:
        analysis = load(lh_path, campaign_id=cid, prefer_duckdb=not args.no_duckdb)
        try:
            runs_data = _build_runs_data_from_analysis(analysis)
            baseline_rows = analysis.to_records("v_baseline_metrics")
            if camp_ir is None:
                camps = analysis.to_records("campaigns")
                for c in camps:
                    if cid is not None and c.get("campaign_id") != cid:
                        continue
                    ir_str = c.get("ir_json")
                    if ir_str and ir_str != "{}":
                        try:
                            loaded = loads_ir(str(ir_str))
                            if isinstance(loaded, CampaignIR):
                                camp_ir = loaded
                                cid = camp_ir.campaign_id
                                break
                        except Exception:
                            pass
            if cid is None and runs_data:
                cid = str(runs_data[0].get("campaign_id"))
        finally:
            analysis.close()

    if cid is None:
        print("Verification configuration error: could not determine campaign_id")
        return int(VerificationExitCode.CONFIG_ERROR)

    terminal_statuses = {s.value for s in TERMINAL_RUN_STATUSES}
    if not args.allow_incomplete and runs_data:
        for r in runs_data:
            st = str(r.get("status", "")).upper()
            if st not in terminal_statuses:
                campaign_incomplete = True
                break

    v1_readers = {
        "json_v1": JsonV1ResultsReader(),
        "sql_v1": SqlV1ResultsReader(),
        "bigquery_v1": BigQueryV1ResultsReader(),
    }
    baseline_dir = Path(args.baseline_dir).expanduser().resolve() if args.baseline_dir else None
    engine = VerificationEngine()

    if campaign_incomplete:
        exit_code = int(VerificationExitCode.CAMPAIGN_INCOMPLETE)
        all_results: List[Any] = []
    else:
        all_results = []
        try:
            if camp_ir is not None:
                runs_by_id = {str(r.get("run_id")): r for r in runs_data}
                for exp in camp_ir.experiments:
                    if not exp.assertions:
                        continue
                    rdata = runs_by_id.get(exp.run_id, {})
                    run_metrics = dict(rdata.get("metrics") or {})
                    run_ctx = VerificationContext(
                        campaign_id=cid,
                        run_id=exp.run_id,
                        experiment=exp,
                        metrics_summary=run_metrics,
                        runs_data=[rdata] if rdata else [],
                        lakehouse_baseline_rows=baseline_rows,
                        system_profiles=dict(camp_ir.systems),
                        v1_readers=v1_readers,
                        baseline_dir=baseline_dir,
                        variables=dict(rdata.get("params") or {}),
                    )
                    all_results.extend(engine.verify_run(cid, exp.run_id, exp, ctx=run_ctx))

                if camp_ir.campaign_assertions:
                    camp_ctx = VerificationContext(
                        campaign_id=cid,
                        runs_data=runs_data,
                        lakehouse_baseline_rows=baseline_rows,
                        system_profiles=dict(camp_ir.systems),
                        v1_readers=v1_readers,
                        baseline_dir=baseline_dir,
                    )
                    all_results.extend(engine.verify_campaign(cid, camp_ir, ctx=camp_ctx))
            exit_code = compute_exit_code(all_results, strict=args.strict)
        except VerificationConfigError as exc:
            print(f"Verification configuration error: {exc}")
            return int(VerificationExitCode.CONFIG_ERROR)

    if args.write_lakehouse and lh_path is not None and all_results:
        writer = LakehouseWriter(lh_path)
        writer.append_rows("assertions", [r.to_lakehouse_row() for r in all_results])

    camp_name = camp_ir.name if camp_ir is not None else ""
    env_hash = (
        camp_ir.experiments[0].env_hash if (camp_ir is not None and camp_ir.experiments) else ""
    )
    if args.report_format == "junit":
        rendered = format_junit_xml(
            all_results,
            campaign_id=cid,
            campaign_name=camp_name,
            env_hash=env_hash,
        )
    elif args.report_format == "sarif":
        rendered = format_sarif_json(all_results, campaign_id=cid)
    elif args.report_format == "json":
        rendered = format_json_report(
            all_results,
            campaign_id=cid,
            exit_code=exit_code,
            metadata={"campaign_incomplete": campaign_incomplete, "strict": args.strict},
        )
    else:
        rendered = format_markdown_report(
            all_results,
            campaign_id=cid,
            campaign_name=camp_name,
            env_hash=env_hash,
        )

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="" if rendered.endswith("\n") else "\n")

    return exit_code


def campaign_export_setup_parser(subparser):
    """export a campaign or run as lossless reproducible YAML, IR JSON, or bundle"""
    from ramble.cmd.common.export_cmd import setup_export_parser

    setup_export_parser(subparser)


def campaign_export(args):
    """export a campaign or run as lossless reproducible YAML, IR JSON, or bundle"""
    from ramble.cmd.common.export_cmd import run_export

    return run_export(args)


subcommand_functions: Dict[str, Callable] = {}


def setup_parser(subparser):
    ramble.cmd.common.setup_subcommands_from_prefix(
        subparser=subparser,
        dest="campaign_command",
        subcommands=subcommands,
        prefix="campaign",
        globals_dict=globals(),
        subcommand_functions=subcommand_functions,
    )


def campaign(parser, args):
    if not args.campaign_command:
        parser.print_help()
        return 1
    action = subcommand_functions[args.campaign_command]
    return action(args)
