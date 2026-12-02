# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import ramble.cmd
import ramble.config
import ramble.filters
import ramble.pipeline
import ramble.workspace
from ramble.cmd.common import arguments
from ramble.util.logger import logger

description = '"And now\'s the time, the time is now" (execute workspace or inline experiments)'
section = "workspaces"
level = "short"

_SAFE_LOG_RE = re.compile(r"[^A-Za-z0-9._-]+")


def setup_parser(subparser):
    # --- Classic Ramble v1 workspace execution flags (100% preserved) ---
    subparser.add_argument(
        "--executor",
        metavar="executor",
        dest="executor",
        help="execution template for each experiment",
        required=False,
    )

    subparser.add_argument(
        "--enable-per-experiment-prints",
        action="store_true",
        dest="per_experiment_prints_on",
        help="Enable per experiment prints (phases and log paths).",
    )

    subparser.add_argument(
        "--suppress-run-header",
        action="store_true",
        dest="run_header_off",
        help="Disable the logger header.",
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

    # --- Ramble 2.0 Tier 1 inline / YAML execution & dual materialization flags ---
    subparser.add_argument(
        "-f",
        "--file",
        dest="yaml_file",
        default=None,
        help="compile and run a Tier 1 inline YAML file instead of an active workspace",
    )
    subparser.add_argument(
        "--materialize",
        choices=["auto", "eager", "lazy", "ephemeral"],
        default=None,
        help=(
            "dual materialization mode for active-workspace or inline execution "
            "(auto, eager, lazy, ephemeral)"
        ),
    )
    subparser.add_argument(
        "--workdir",
        default=None,
        help="working/catalog root directory (default: active workspace or .)",
    )
    subparser.add_argument(
        "--scratch-root",
        dest="scratch_root",
        default=None,
        help="optional scratch root directory override for lazy/ephemeral execution",
    )
    subparser.add_argument(
        "--system",
        default="local",
        help="target system profile name for inline/v2 runs (default: local)",
    )
    subparser.add_argument(
        "--mod",
        dest="mods",
        action="append",
        default=[],
        help="modifier specification for inline/v2 runs (repeatable, e.g. --mod dcgm_telemetry)",
    )
    subparser.add_argument(
        "--var",
        "--param",
        dest="vars",
        action="append",
        default=[],
        help="parameter or sweep variable for inline/v2 runs (key=val or key=v1,v2; repeatable)",
    )
    subparser.add_argument(
        "--preset",
        default=None,
        help="curated environment stack preset (e.g. container-uv, spack-python)",
    )
    subparser.add_argument(
        "--container",
        default=None,
        help="container image URI for container-based inline/v2 runs",
    )
    subparser.add_argument(
        "--uv-lock",
        dest="uv_lock",
        default=None,
        help="path to uv.lock file for Python environment layer",
    )
    subparser.add_argument(
        "--nodes",
        type=int,
        default=1,
        help="number of compute nodes per experiment for inline/v2 runs (default: 1)",
    )
    subparser.add_argument(
        "--ranks-per-node",
        dest="ranks_per_node",
        type=int,
        default=1,
        help="MPI ranks per node for inline/v2 runs (default: 1)",
    )
    subparser.add_argument(
        "--gpus",
        type=int,
        default=0,
        help="GPUs per node for inline/v2 runs (default: 0)",
    )
    subparser.add_argument(
        "--walltime",
        default=None,
        help="walltime limit for inline/v2 runs (e.g. 01:00:00 or seconds)",
    )
    subparser.add_argument(
        "--retry-attempts",
        dest="retry_attempts",
        type=int,
        default=1,
        help="maximum retry attempts for inline/v2 runs (default: 1)",
    )
    subparser.add_argument(
        "--walltime-chain",
        dest="walltime_chain",
        action="store_true",
        default=False,
        help="enable automatic walltime checkpoint chaining for inline/v2 runs",
    )
    subparser.add_argument(
        "--state-store",
        dest="state_store",
        default=None,
        help="StateStore URI or path for inline/v2 runs (default: <workdir>/.ramble/state)",
    )
    subparser.add_argument(
        "--name",
        default=None,
        help="optional campaign/workload name for inline/v2 runs",
    )
    subparser.add_argument(
        "--dry-run",
        dest="dry_run",
        action="store_true",
        default=False,
        help="compile CampaignIR and display execution plan without dispatching",
    )
    subparser.add_argument(
        "--ir-dump",
        dest="ir_dump",
        default=None,
        help="write compiled canonical CampaignIR JSON to PATH (or '-' for stdout)",
    )
    subparser.add_argument(
        "--no-duckdb",
        dest="no_duckdb",
        action="store_true",
        default=False,
        help="force SQLite fallback lakehouse writer/catalog instead of Parquet/DuckDB",
    )
    subparser.add_argument(
        "inline_command",
        nargs=argparse.REMAINDER,
        help="optional inline command to execute via `ramble on -- <cmd>` (precede with '--')",
    )


def ramble_on(args):
    current_pipeline = ramble.pipeline.pipelines.execute
    ws = ramble.cmd.require_active_workspace(cmd_name="on")

    executor = args.executor if args.executor else "{batch_submit}"

    filters = ramble.filters.Filters.from_args(args)

    debug = ramble.config.get("config:debug")
    suppress_per_experiment_prints = not debug and not args.per_experiment_prints_on
    suppress_run_header = not debug and args.run_header_off

    pipeline_cls = ramble.pipeline.pipeline_class(current_pipeline)
    pipeline = pipeline_cls(
        ws,
        filters,
        executor=executor,
        suppress_per_experiment_prints=suppress_per_experiment_prints,
        suppress_run_header=suppress_run_header,
    )

    with ws.read_transaction():
        pipeline.run()


def _format_exec_command(exp: Any) -> str:
    if not exp.workload.executables:
        return ""
    parts: List[str] = []
    for exe in exp.workload.executables:
        if exe.argv:
            parts.append(" ".join(exe.argv))
        elif exe.shell_template:
            parts.append(exe.shell_template)
    return " && ".join(parts)


def _safe_log_stem(name: str) -> str:
    cleaned = _SAFE_LOG_RE.sub("_", name.strip())
    return cleaned[:120] if cleaned else "experiment"


def _collect_redirected_output(run_dir: Path, stem: str) -> str:
    """Read output captured by `execute_experiment`'s `{log_file}` redirection, if any."""
    candidates: List[Path] = []
    preferred = run_dir / f"{stem}.out"
    if preferred.is_file():
        candidates.append(preferred)
    candidates.extend(
        out_file
        for out_file in sorted(run_dir.glob("*.out"))
        if out_file != preferred and out_file.is_file()
    )
    chunks: List[str] = []
    for path in candidates:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if text:
            chunks.append(text)
    return "".join(chunks)


_EPHEMERAL_LOG_MAX_BYTES = 1_048_576


def _build_run_tags_map(exp: Any) -> Optional[Dict[str, str]]:
    tags_map: Dict[str, str] = (
        {str(k): str(v) for k, v in exp.tags.items()} if getattr(exp, "tags", None) else {}
    )
    seen_vals = set(tags_map.values())
    for wl_tag in getattr(exp.workload, "tags", ()) or ():
        tag_str = str(wl_tag)
        if tag_str not in seen_vals:
            seen_vals.add(tag_str)
            tags_map[f"wl_tag_{len(tags_map)}"] = tag_str
    return tags_map or None


def _load_existing_campaign_runs(
    lakehouse_root: Path,
    campaign_id: str,
    *,
    prefer_duckdb: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """Return latest deduplicated `runs` rows for `campaign_id` if lakehouse exists."""
    if not lakehouse_root.is_dir():
        return {}
    from ramble.lakehouse import LakehouseCatalog

    try:
        catalog = LakehouseCatalog(lakehouse_root, prefer_duckdb=prefer_duckdb)
        rows = catalog.query(
            "SELECT run_id, status, attempts, updated_at FROM runs WHERE campaign_id = ?",
            (campaign_id,),
        )
    except Exception:
        return {}

    latest: Dict[str, Tuple[str, int, Dict[str, Any]]] = {}
    for idx, row in enumerate(rows):
        rid = str(row.get("run_id") or "")
        if not rid:
            continue
        ts = str(row.get("updated_at") or "")
        prev = latest.get(rid)
        if prev is None or (ts, idx) >= (prev[0], prev[1]):
            latest[rid] = (ts, idx, dict(row))
    return {rid: entry[2] for rid, entry in latest.items()}


def _execute_v2_local(
    campaign_ir: Any,
    effective_mode: Any,
    workdir: Path,
    args: Any,
    *,
    selected_experiments: Optional[List[Any]] = None,
) -> int:
    import dataclasses
    import tempfile

    from ramble.artifacts import ArtifactRole, HybridArtifactRegistry
    from ramble.artifacts.cas import normalize_sha256_hex
    from ramble.campaign import CampaignController, LocalPushDispatcher
    from ramble.campaign.contracts import TERMINAL_RUN_STATUSES
    from ramble.ir import MaterializationMode, dumps_ir
    from ramble.lakehouse import (
        LakehouseWriter,
        extract_foms_from_experiment,
        finalize_attempt_scratch,
        materialize_frontier_eager,
        materialize_frontier_lazy,
        resolve_scratch_root,
        stage_attempt_scratch,
    )
    from ramble.state import EventType, StateEvent, generate_ulid, open_state_store, utc_now

    ramble_dir = workdir / ".ramble"
    cas_root = ramble_dir / "cas"
    lakehouse_root = ramble_dir / "lakehouse"
    state_uri = args.state_store or str(ramble_dir / "state")

    exec_exps = (
        list(selected_experiments)
        if selected_experiments is not None
        else list(campaign_ir.experiments)
    )
    total_exps = len(campaign_ir.experiments)
    is_subset = len(exec_exps) < total_exps
    exec_campaign_ir = (
        dataclasses.replace(campaign_ir, experiments=tuple(exec_exps))
        if is_subset
        else campaign_ir
    )

    existing_runs = _load_existing_campaign_runs(
        lakehouse_root,
        campaign_ir.campaign_id,
        prefer_duckdb=not args.no_duckdb,
    )

    store = open_state_store(state_uri)
    registry = HybridArtifactRegistry(cas_root=cas_root, state_store=store)
    writer = LakehouseWriter(lakehouse_root, force_sqlite_only=args.no_duckdb)

    exp_by_id = {exp.run_id: exp for exp in campaign_ir.experiments}
    selected_ids = {exp.run_id for exp in exec_exps}
    ir_sha_by_run: Dict[str, str] = {}
    eager_dirs: Dict[str, Path] = {}
    scratch_root: Optional[Path] = None

    if effective_mode == MaterializationMode.EAGER:
        eager_dirs = materialize_frontier_eager(workdir, exec_campaign_ir)
        for exp in campaign_ir.experiments:
            if exp.run_id in selected_ids or exp.run_id not in existing_runs:
                digest, _, _ = registry.cas.put(dumps_ir(exp).encode("utf-8"))
                ir_sha_by_run[exp.run_id] = f"sha256:{digest}"
    else:
        dispatch_manifest = ramble_dir / "frontiers" / "dispatch_F0.json"
        if is_subset and dispatch_manifest.is_file():
            for exp in campaign_ir.experiments:
                if exp.run_id in selected_ids or exp.run_id not in existing_runs:
                    digest, _, _ = registry.cas.put(dumps_ir(exp).encode("utf-8"))
                    ir_sha_by_run[exp.run_id] = f"sha256:{digest}"
        else:
            ir_refs = materialize_frontier_lazy(
                workdir,
                registry,
                campaign_ir,
                frontier_id="F0",
                mode=effective_mode,
            )
            for rid, ref in ir_refs.items():
                ir_sha_by_run[rid] = f"sha256:{normalize_sha256_hex(ref)}"
        if args.scratch_root:
            scratch_root = Path(args.scratch_root).expanduser().resolve()
            scratch_root.mkdir(parents=True, exist_ok=True)
        else:
            scratch_root = resolve_scratch_root()

    camp_start = utc_now()
    attempt_counts: Dict[str, int] = {
        rid: int(row.get("attempts") or 0) for rid, row in existing_runs.items()
    }
    run_rows_by_id: Dict[str, Dict[str, Any]] = {}
    attempt_rows: List[Dict[str, Any]] = []
    artifact_rows: List[Dict[str, Any]] = []
    metrics_rows: List[Dict[str, Any]] = []
    run_results_summary: List[Dict[str, Any]] = []
    event_seq = 0
    pid = os.getpid()

    # Stage any unselected experiments not yet recorded in Lakehouse so none are lost.
    unstaged_run_rows: List[Dict[str, Any]] = []
    for exp in campaign_ir.experiments:
        if exp.run_id in selected_ids or exp.run_id in existing_runs:
            continue
        params_dict = exp.params.to_dict() if hasattr(exp.params, "to_dict") else dict(exp.params)
        unstaged_run_rows.append(
            {
                "run_id": exp.run_id,
                "campaign_id": campaign_ir.campaign_id,
                "application": exp.workload.application,
                "workload": exp.workload.name,
                "experiment_name": exp.name,
                "system": exp.system.name,
                "env_hash": exp.env_hash,
                "params": params_dict,
                "status": "STAGING",
                "attempts": 0,
                "materialize_mode": effective_mode.value,
                "ir_sha256": ir_sha_by_run.get(exp.run_id),
                "tags": _build_run_tags_map(exp),
                "updated_at": camp_start,
            }
        )

    use_isolated_controller_store = is_subset or bool(existing_runs)
    temp_ctrl_dir: Any = (
        tempfile.TemporaryDirectory(prefix="ramble_on_ctrl_")
        if use_isolated_controller_store
        else None
    )
    controller_store = open_state_store(temp_ctrl_dir.name) if temp_ctrl_dir is not None else store

    def _emit_state_event(ev: Any) -> None:
        controller_store.append_event(ev)
        if controller_store is not store:
            store.append_event(ev)

    def _local_runner(frontier: Any, run_id: str, plan: Any) -> str:
        nonlocal event_seq
        exp = exp_by_id[run_id]
        attempt = attempt_counts.get(run_id, 0) + 1
        attempt_counts[run_id] = attempt
        job_id = f"local-on-{run_id[:8]}-a{attempt}"

        start_ts = utc_now()
        event_seq += 1
        _emit_state_event(
            StateEvent(
                event_id=generate_ulid(),
                event_type=EventType.RUN_STARTED,
                campaign_id=campaign_ir.campaign_id,
                run_id=run_id,
                attempt=attempt,
                producer_id=f"cli-on:{pid}",
                producer_seq=event_seq,
                timestamp_utc=start_ts,
                payload={"scheduler_job_id": job_id, "system": exp.system.name},
            )
        )

        bundle_rec: Any = None
        if effective_mode == MaterializationMode.EAGER:
            exec_dir = eager_dirs[run_id]
            script_path = exec_dir / "execute_experiment"
            proc = subprocess.run(
                [str(script_path)],
                cwd=str(exec_dir),
                capture_output=True,
                text=True,
                check=False,
            )
            stem = _safe_log_stem(exp.name)
            redirected_out = _collect_redirected_output(exec_dir, stem)
            effective_stdout = proc.stdout if proc.stdout else redirected_out
            out_path = exec_dir / f"{stem}.out"
            if proc.stdout or not out_path.is_file():
                out_path.write_text(effective_stdout, encoding="utf-8")
            (exec_dir / f"{stem}.err").write_text(proc.stderr, encoding="utf-8")
            if effective_stdout:
                sys.stdout.write(effective_stdout)
            if proc.stderr:
                sys.stderr.write(proc.stderr)
            work_dir_str = str(exec_dir)
        else:
            assert scratch_root is not None
            scratch_dir = stage_attempt_scratch(
                scratch_root,
                campaign_ir.campaign_id,
                run_id,
                attempt,
                exp,
                artifact_registry=registry,
                workspace_root=workdir,
            )
            script_path = scratch_dir / "execute_experiment"
            work_dir_str = str(scratch_dir)
            proc = subprocess.run(
                [str(script_path)],
                cwd=str(scratch_dir),
                capture_output=True,
                text=True,
                check=False,
            )
            stem = _safe_log_stem(exp.name)
            redirected_out = _collect_redirected_output(scratch_dir, stem)
            effective_stdout = proc.stdout if proc.stdout else redirected_out
            effective_stderr = (
                proc.stderr if proc.stderr else (redirected_out if proc.returncode != 0 else "")
            )
            (scratch_dir / "stdout.log").write_text(effective_stdout, encoding="utf-8")
            (scratch_dir / "stderr.log").write_text(effective_stderr, encoding="utf-8")
            if effective_stdout:
                sys.stdout.write(effective_stdout)
            if proc.stderr:
                sys.stderr.write(proc.stderr)

            # Persist attempt logs to CAS BEFORE finalize_attempt_scratch removes scratch.
            stdout_bytes = effective_stdout.encode("utf-8")
            if (
                effective_mode == MaterializationMode.EPHEMERAL
                and len(stdout_bytes) > _EPHEMERAL_LOG_MAX_BYTES
            ):
                stdout_bytes = stdout_bytes[-_EPHEMERAL_LOG_MAX_BYTES:]
            stdout_rec = registry.put_cas(
                stdout_bytes,
                campaign_id=campaign_ir.campaign_id,
                run_id=run_id,
                attempt=attempt,
                role=ArtifactRole.LOG,
                name="stdout.log",
                media_type="text/plain",
            )
            artifact_rows.append(stdout_rec.to_lakehouse_row())

            if effective_stderr:
                stderr_bytes = effective_stderr.encode("utf-8")
                if (
                    effective_mode == MaterializationMode.EPHEMERAL
                    and len(stderr_bytes) > _EPHEMERAL_LOG_MAX_BYTES
                ):
                    stderr_bytes = stderr_bytes[-_EPHEMERAL_LOG_MAX_BYTES:]
                stderr_rec = registry.put_cas(
                    stderr_bytes,
                    campaign_id=campaign_ir.campaign_id,
                    run_id=run_id,
                    attempt=attempt,
                    role=ArtifactRole.LOG,
                    name="stderr.log",
                    media_type="text/plain",
                )
                artifact_rows.append(stderr_rec.to_lakehouse_row())

            bundle_rec = finalize_attempt_scratch(
                scratch_dir,
                mode=effective_mode,
                exit_code=proc.returncode,
                artifact_registry=registry,
                campaign_id=campaign_ir.campaign_id,
                run_id=run_id,
                attempt=attempt,
            )
            if bundle_rec is not None:
                artifact_rows.append(bundle_rec.to_lakehouse_row())

        end_ts = utc_now()
        wall_sec = max(0.0, (end_ts - start_ts).total_seconds())
        status_str = "SUCCEEDED" if proc.returncode == 0 else "FAILED"

        extracted_metrics = extract_foms_from_experiment(
            exp,
            effective_stdout,
            attempt=attempt,
            wall_sec=wall_sec,
            exit_code=proc.returncode,
        )
        if extracted_metrics:
            metrics_rows.extend(extracted_metrics)

        event_seq += 1
        _emit_state_event(
            StateEvent(
                event_id=generate_ulid(),
                event_type=EventType.ATTEMPT_FINISHED,
                campaign_id=campaign_ir.campaign_id,
                run_id=run_id,
                attempt=attempt,
                producer_id=f"cli-on:{pid}",
                producer_seq=event_seq,
                timestamp_utc=end_ts,
                payload={"exit_code": proc.returncode, "status": status_str},
            )
        )

        params_dict = exp.params.to_dict() if hasattr(exp.params, "to_dict") else dict(exp.params)
        run_rows_by_id[run_id] = {
            "run_id": run_id,
            "campaign_id": campaign_ir.campaign_id,
            "application": exp.workload.application,
            "workload": exp.workload.name,
            "experiment_name": exp.name,
            "system": exp.system.name,
            "env_hash": exp.env_hash,
            "params": params_dict,
            "status": status_str,
            "attempts": attempt,
            "start_ts": start_ts,
            "end_ts": end_ts,
            "wall_sec": wall_sec,
            "materialize_mode": effective_mode.value,
            "ir_sha256": ir_sha_by_run[run_id],
            "tags": _build_run_tags_map(exp),
            "updated_at": end_ts,
        }
        attempt_rows.append(
            {
                "campaign_id": campaign_ir.campaign_id,
                "run_id": run_id,
                "attempt": attempt,
                "status": status_str,
                "scheduler_job_id": job_id,
                "scheduler_backend": "local",
                "exit_code": proc.returncode,
                "start_ts": start_ts,
                "end_ts": end_ts,
                "wall_sec": wall_sec,
                "work_dir": work_dir_str,
                "updated_at": end_ts,
            }
        )
        run_results_summary.append(
            {
                "run_id": run_id,
                "status": status_str,
                "exit_code": proc.returncode,
                "params": params_dict,
                "eager_dir": str(eager_dirs[run_id]) if run_id in eager_dirs else None,
                "failure_bundle": bundle_rec.name if bundle_rec is not None else None,
            }
        )
        return job_id

    try:
        dispatcher = LocalPushDispatcher(runner=_local_runner)
        controller = CampaignController(
            exec_campaign_ir,
            controller_store,
            default_dispatcher=dispatcher,
            workspace_root=workdir,
        )
        caller_id = f"cli-on:{pid}"
        res = controller.advance(caller_id=caller_id)
        max_steps = max(2, int(args.retry_attempts) + 2)
        for _ in range(max_steps):
            if res.outcome in ("COMPLETED", "FAILED_TERMINAL", "NO_OP", "LEASE_HELD"):
                break
            res = controller.advance(caller_id=caller_id)
    finally:
        if temp_ctrl_dir is not None:
            temp_ctrl_dir.cleanup()

    camp_end = utc_now()
    n_failed = sum(1 for r in run_rows_by_id.values() if r["status"] != "SUCCEEDED")
    n_succeeded = len(run_rows_by_id) - n_failed

    terminal_statuses = {s.value for s in TERMINAL_RUN_STATUSES}
    combined_statuses: Dict[str, str] = {}
    for exp in campaign_ir.experiments:
        rid = exp.run_id
        if rid in run_rows_by_id:
            combined_statuses[rid] = str(run_rows_by_id[rid]["status"]).upper()
        elif rid in existing_runs:
            combined_statuses[rid] = str(existing_runs[rid].get("status") or "STAGING").upper()
        else:
            combined_statuses[rid] = "STAGING"

    if any(st not in terminal_statuses for st in combined_statuses.values()):
        campaign_status = "RUNNING"
    elif any(st != "SUCCEEDED" for st in combined_statuses.values()):
        campaign_status = "FAILED"
    else:
        campaign_status = "SUCCEEDED"

    writer.append_rows(
        "campaigns",
        [
            {
                "campaign_id": campaign_ir.campaign_id,
                "name": campaign_ir.name,
                "mode": campaign_ir.mode.value,
                "ir_json": dumps_ir(campaign_ir),
                "state_store_uri": state_uri,
                "created_at": camp_start,
                "updated_at": camp_end,
                "status": campaign_status,
            }
        ],
    )
    all_run_writes = unstaged_run_rows + list(run_rows_by_id.values())
    if all_run_writes:
        writer.append_rows("runs", all_run_writes)
    if attempt_rows:
        writer.append_rows("attempts", attempt_rows)
    if artifact_rows:
        writer.append_rows("artifacts", artifact_rows)
    if metrics_rows:
        writer.append_rows("metrics_summary", metrics_rows)

    subset_note = f" selected={len(exec_exps)}/{total_exps}" if is_subset else ""
    print(
        f"Campaign {campaign_ir.campaign_id} ({campaign_ir.name}): "
        f"materialize={effective_mode.value} outcome={res.outcome}{subset_note} "
        f"succeeded={n_succeeded} failed={n_failed}"
    )
    print(f"  lakehouse : {lakehouse_root}")
    print(f"  cas       : {cas_root}")
    display_results = (
        run_results_summary[:10] if len(run_results_summary) > 20 else run_results_summary
    )
    is_ws = (workdir / "configs" / "ramble.yaml").is_file()
    for entry in display_results:
        rid = entry["run_id"]
        if entry["eager_dir"]:
            loc_hint = f"dir={entry['eager_dir']}"
        else:
            bundle_note = (
                f" failure_bundle={entry['failure_bundle']}" if entry["failure_bundle"] else ""
            )
            if is_ws:
                loc_hint = (
                    f"inspect: ramble -D {workdir} workspace inspect {rid} "
                    f"--materialize --verify-hashes{bundle_note}"
                )
            else:
                loc_hint = (
                    f"inspect: ramble workspace inspect {rid} --lakehouse {lakehouse_root} "
                    f"--materialize --verify-hashes{bundle_note}"
                )
        print(
            f"  - {rid} [{entry['status']}] exit={entry['exit_code']} "
            f"params={entry['params']} ({loc_hint})"
        )
    if len(run_results_summary) > len(display_results):
        print(f"  ... and {len(run_results_summary) - len(display_results)} more")

    return 0 if n_failed == 0 else 1


def _run_v2_on(args: Any, cmd_tokens: List[str]) -> int:
    import dataclasses

    from ramble.ir import compute_ir_hash, dump_ir, dumps_ir
    from ramble.ir.inline import build_cli_run_campaign, compile_inline_yaml
    from ramble.lakehouse import resolve_materialization_mode
    from ramble.state import open_state_store

    workdir = Path(args.workdir or ".").expanduser().resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    default_state = args.state_store or str(workdir / ".ramble" / "state")

    mode_setting: Any
    if args.yaml_file:
        yaml_path = Path(args.yaml_file).expanduser().resolve()
        if not yaml_path.is_file():
            logger.die(f"Inline YAML file not found: {yaml_path}")
        campaign_ir = compile_inline_yaml(yaml_path)
        mode_setting = (
            args.materialize if args.materialize is not None else campaign_ir.materialize
        )
    else:
        initial_mat = (
            args.materialize if args.materialize in ("eager", "lazy", "ephemeral") else "lazy"
        )
        campaign_ir = build_cli_run_campaign(
            cmd_tokens,
            system=args.system,
            preset=args.preset,
            container=args.container,
            uv_lock=args.uv_lock,
            mods=args.mods,
            params=args.vars,
            nodes=args.nodes,
            ranks_per_node=args.ranks_per_node,
            gpus=args.gpus,
            walltime=args.walltime,
            retry_attempts=args.retry_attempts,
            walltime_chain=args.walltime_chain,
            state_store=default_state,
            materialize=initial_mat,
            campaign_name=args.name,
            base_dir=workdir,
        )
        mode_setting = args.materialize if args.materialize is not None else "auto"

    effective_mode = resolve_materialization_mode(
        mode_setting,
        campaign_ir.mode,
        len(campaign_ir.experiments),
    )
    if effective_mode != campaign_ir.materialize:
        campaign_ir = dataclasses.replace(campaign_ir, materialize=effective_mode)
        campaign_ir = dataclasses.replace(campaign_ir, ir_hash=compute_ir_hash(campaign_ir))

    from ramble.cmd.common.filter_eval import filter_campaign_experiments, has_any_filter_args

    if args.ir_dump:
        if args.ir_dump == "-":
            print(dumps_ir(campaign_ir))
        else:
            out_path = dump_ir(campaign_ir, Path(args.ir_dump))
            print(f"Wrote CampaignIR to {out_path}")

    has_filters = has_any_filter_args(args, include_env_filter_group=True)
    if has_filters:
        existing_map = _load_existing_campaign_runs(
            workdir / ".ramble" / "lakehouse",
            campaign_ir.campaign_id,
            prefer_duckdb=not args.no_duckdb,
        )
        status_by_id = {rid: str(r.get("status") or "STAGING") for rid, r in existing_map.items()}
        selected_exps = filter_campaign_experiments(
            campaign_ir, args, run_status_by_id=status_by_id
        )
    else:
        selected_exps = list(campaign_ir.experiments)

    total_exps = len(campaign_ir.experiments)
    if has_filters and not selected_exps:
        print(f"0 of {total_exps} experiments matched filters; nothing to run.")
        return 0

    if args.dry_run:
        shown_count = len(selected_exps)
        display_exps = selected_exps[:10] if shown_count > 20 else selected_exps
        filter_note = (
            f" matched {shown_count} of {total_exps} experiments"
            if has_filters
            else f" experiments={total_exps}"
        )
        print(
            f"[dry-run] campaign_id={campaign_ir.campaign_id} name={campaign_ir.name} "
            f"mode={campaign_ir.mode.value} materialize={effective_mode.value}{filter_note}"
        )
        for exp in display_exps:
            params_dict = (
                exp.params.to_dict() if hasattr(exp.params, "to_dict") else dict(exp.params)
            )
            cmd_str = _format_exec_command(exp)
            print(
                f"  - run_id={exp.run_id} name={exp.name} system={exp.system.name} "
                f"env_hash={exp.env_hash[:19]} params={params_dict} cmd={cmd_str!r}"
            )
        if shown_count > len(display_exps):
            print(f"  ... and {shown_count - len(display_exps)} more")
        return 0

    if all(exp.system.workflow_manager == "local" for exp in selected_exps):
        return _execute_v2_local(
            campaign_ir,
            effective_mode,
            workdir,
            args,
            selected_experiments=selected_exps,
        )

    from ramble.campaign import CampaignController

    exec_camp_ir = (
        dataclasses.replace(campaign_ir, experiments=tuple(selected_exps))
        if len(selected_exps) < total_exps
        else campaign_ir
    )
    store = open_state_store(args.state_store or campaign_ir.state_store_uri)
    controller = CampaignController(exec_camp_ir, store, workspace_root=workdir)
    res = controller.advance(caller_id=f"cli-on:{os.getpid()}")
    print(
        f"Campaign {campaign_ir.campaign_id} ({campaign_ir.name}): "
        f"materialize={effective_mode.value} outcome={res.outcome} "
        f"frontiers_dispatched={len(res.frontiers_dispatched)}"
    )
    return 0


def _has_explicit_v2_flags(args: Any) -> bool:
    return bool(
        args.materialize is not None
        or args.dry_run
        or args.ir_dump is not None
        or args.state_store is not None
        or args.scratch_root is not None
        or args.no_duckdb
        or args.workdir is not None
        or args.system != "local"
        or args.nodes != 1
        or args.ranks_per_node != 1
        or args.gpus != 0
        or args.preset is not None
        or args.container is not None
        or args.uv_lock is not None
        or args.mods
        or args.vars
        or args.name is not None
        or args.walltime is not None
        or args.walltime_chain
        or args.retry_attempts != 1
    )


def _staged_lazy_mode(ws_root: Path) -> Optional[str]:
    staged = ws_root / ".ramble" / "ir" / "campaign.ir.json"
    if not staged.is_file():
        return None
    try:
        raw = json.loads(staged.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if isinstance(raw, dict) and raw.get("materialize") in ("lazy", "ephemeral"):
        return str(raw["materialize"])
    return None


def _run_v2_active_workspace(args: Any) -> int:
    import dataclasses

    from ramble.ir import CampaignIR, compute_ir_hash, dump_ir, dumps_ir, load_ir
    from ramble.ir.compat import compile_workspace
    from ramble.lakehouse import resolve_materialization_mode
    from ramble.state import open_state_store

    ws = ramble.cmd.require_active_workspace(cmd_name="on", dry_run=bool(args.dry_run))
    ws_root = Path(ws.root).expanduser().resolve()
    workdir = Path(args.workdir).expanduser().resolve() if args.workdir else ws_root
    workdir.mkdir(parents=True, exist_ok=True)

    staged_ir_path = ws_root / ".ramble" / "ir" / "campaign.ir.json"
    staged_mode = _staged_lazy_mode(ws_root)
    cfg_path = ws_root / "configs" / "ramble.yaml"
    campaign_ir: Any = None
    loaded_from_staged = False

    if staged_ir_path.is_file():
        cfg_mtime = cfg_path.stat().st_mtime if cfg_path.is_file() else 0.0
        if staged_ir_path.stat().st_mtime >= cfg_mtime:
            try:
                loaded = load_ir(staged_ir_path)
                if isinstance(loaded, CampaignIR):
                    campaign_ir = loaded
                    loaded_from_staged = True
            except Exception:
                campaign_ir = None

    if campaign_ir is None:
        campaign_ir = compile_workspace(ws_root)

    cfg_materialize = ramble.config.get("config:materialize", default="eager")
    mode_setting: Any
    if args.materialize is not None:
        mode_setting = args.materialize
    elif loaded_from_staged:
        mode_setting = campaign_ir.materialize
    elif staged_mode is not None:
        mode_setting = staged_mode
    elif cfg_materialize in ("lazy", "ephemeral", "auto"):
        mode_setting = cfg_materialize
    else:
        mode_setting = "auto"

    effective_mode = resolve_materialization_mode(
        mode_setting,
        campaign_ir.mode,
        len(campaign_ir.experiments),
    )
    if effective_mode != campaign_ir.materialize:
        campaign_ir = dataclasses.replace(campaign_ir, materialize=effective_mode)
        campaign_ir = dataclasses.replace(campaign_ir, ir_hash=compute_ir_hash(campaign_ir))

    from ramble.cmd.common.filter_eval import filter_campaign_experiments, has_any_filter_args

    if args.ir_dump:
        if args.ir_dump == "-":
            print(dumps_ir(campaign_ir))
        else:
            out_path = dump_ir(campaign_ir, Path(args.ir_dump))
            print(f"Wrote CampaignIR to {out_path}")

    has_filters = has_any_filter_args(args, include_env_filter_group=True)
    if has_filters:
        existing_map = _load_existing_campaign_runs(
            workdir / ".ramble" / "lakehouse",
            campaign_ir.campaign_id,
            prefer_duckdb=not args.no_duckdb,
        )
        status_by_id = {rid: str(r.get("status") or "STAGING") for rid, r in existing_map.items()}
        selected_exps = filter_campaign_experiments(
            campaign_ir, args, ws=ws, run_status_by_id=status_by_id
        )
    else:
        selected_exps = list(campaign_ir.experiments)

    total_exps = len(campaign_ir.experiments)
    if has_filters and not selected_exps:
        print(f"0 of {total_exps} experiments matched filters; nothing to run.")
        return 0

    if args.dry_run:
        shown_count = len(selected_exps)
        display_exps = selected_exps[:10] if shown_count > 20 else selected_exps
        filter_note = (
            f" matched {shown_count} of {total_exps} experiments"
            if has_filters
            else f" experiments={total_exps}"
        )
        print(
            f"[dry-run] campaign_id={campaign_ir.campaign_id} name={campaign_ir.name} "
            f"mode={campaign_ir.mode.value} materialize={effective_mode.value}{filter_note}"
        )
        for exp in display_exps:
            params_dict = (
                exp.params.to_dict() if hasattr(exp.params, "to_dict") else dict(exp.params)
            )
            cmd_str = _format_exec_command(exp)
            print(
                f"  - run_id={exp.run_id} name={exp.name} system={exp.system.name} "
                f"env_hash={exp.env_hash[:19]} params={params_dict} cmd={cmd_str!r}"
            )
        if shown_count > len(display_exps):
            print(f"  ... and {shown_count - len(display_exps)} more")
        return 0

    ir_store_path = workdir / ".ramble" / "ir" / "campaign.ir.json"
    ir_store_path.parent.mkdir(parents=True, exist_ok=True)
    dump_ir(campaign_ir, ir_store_path)

    if all(exp.system.workflow_manager == "local" for exp in selected_exps):
        return _execute_v2_local(
            campaign_ir,
            effective_mode,
            workdir,
            args,
            selected_experiments=selected_exps,
        )

    from ramble.campaign import CampaignController

    exec_camp_ir = (
        dataclasses.replace(campaign_ir, experiments=tuple(selected_exps))
        if len(selected_exps) < total_exps
        else campaign_ir
    )
    state_uri = args.state_store or str(workdir / ".ramble" / "state")
    store = open_state_store(state_uri)
    controller = CampaignController(exec_camp_ir, store, workspace_root=workdir)
    res = controller.advance(caller_id=f"cli-on:{os.getpid()}")
    print(
        f"Campaign {campaign_ir.campaign_id} ({campaign_ir.name}): "
        f"materialize={effective_mode.value} outcome={res.outcome} "
        f"frontiers_dispatched={len(res.frontiers_dispatched)}"
    )
    return 0


def on(parser, args):
    """Execute workspace experiments (v1) or ad-hoc inline/YAML/v2 workspace experiments."""
    cmd_tokens: List[str] = list(args.inline_command or [])
    if cmd_tokens and cmd_tokens[0] == "--":
        cmd_tokens = cmd_tokens[1:]

    if cmd_tokens or args.yaml_file:
        return _run_v2_on(args, cmd_tokens)

    if _has_explicit_v2_flags(args):
        return _run_v2_active_workspace(args)

    ws = ramble.workspace.active_workspace()
    cfg_materialize = ramble.config.get("config:materialize", default="eager")
    if ws is not None and (
        _staged_lazy_mode(Path(ws.root)) is not None or cfg_materialize in ("lazy", "ephemeral")
    ):
        return _run_v2_active_workspace(args)

    ramble_on(args)
    return 0
