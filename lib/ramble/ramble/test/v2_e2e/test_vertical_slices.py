# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""End-to-End Vertical-Slice & CLI Integration Tests for Ramble 2.0.

Covers:
  - Packaging & Entry-Point Integrity (`pyproject.toml` extras + all 79 entry points)
  - Slice A: HPC v1 `ramble.yaml` + Zero Results-DB Schema Change (SQLiteUploader + verify)
  - Slice B: AI/ML Tier 3 SDK Async HPO + ASHA + Pull Relay + Lakehouse + Export Round-Trip
  - Slice C: Comprehensive CLI Smoke Suite via `RambleCommand` across all Ramble 2.0 commands
    (including unified `ramble on`)
"""

from __future__ import annotations

import dataclasses
import importlib
import json
import os
import re
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import jsonschema

import ramble.analyze as ra
import ramble.cmd
import ramble.paths
import ramble.sdk as r
import ramble.workspace
from ramble.artifacts import ArtifactRole, HybridArtifactRegistry
from ramble.campaign import (
    AshaPruner,
    AsyncHpoPolicy,
    CampaignController,
    LocalPushDispatcher,
    RandomSearcher,
    RelayTrustPolicy,
    RelayWorker,
)
from ramble.ir import (
    SCHEMA_PATH,
    AssertionIR,
    AssertionKind,
    AssertionScope,
    AssertionSeverity,
    BaselineSourceKind,
    CampaignIR,
    CampaignMode,
    DispatchMode,
    ExperimentIR,
    MaterializationMode,
    PolicySpecIR,
    RunStatus,
    StatTestKind,
    compute_experiment_spec_hash,
    compute_ir_hash,
    compute_plan_hash,
    dump_ir,
    dumps_ir,
    generate_ulid,
    load_ir,
    loads_ir,
)
from ramble.ir.compat import compile_yaml
from ramble.lakehouse import (
    LakehouseCatalog,
    LakehouseWriter,
    project_v1_results,
    render_execute_experiment_script,
)
from ramble.main import RambleCommand
from ramble.plugins import ALL_PLUGIN_GROUPS, BUILTIN_ENTRY_POINTS, PluginRegistry
from ramble.schema.db import db_schema_version
from ramble.state import EventType, FileStateStore, StateEvent, utc_now
from ramble.track.sinks.v1_uploader import V1UploaderSink
from ramble.verify import (
    SqlV1ResultsReader,
    VerificationContext,
    VerificationEngine,
    VerificationExitCode,
    format_json_report,
    format_junit_xml,
    format_markdown_report,
    format_sarif_json,
)

# ---------------------------------------------------------------------------
# 0. Packaging & Entry-Point Integrity
# ---------------------------------------------------------------------------


def test_pyproject_extras_and_all_79_entry_points_resolve() -> None:
    """Every extra and every single `ramble.*` entry point in `pyproject.toml` imports cleanly."""
    pyproject_path = Path(ramble.paths.prefix) / "pyproject.toml"
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))

    # Verify additive optional-dependencies extras
    extras = data["project"]["optional-dependencies"]
    expected_extras = {
        "lakehouse",
        "otel",
        "hpo",
        "workflows",
        "cloud",
        "analysis",
        "ui",
        "all",
    }
    assert expected_extras.issubset(set(extras.keys()))

    # Verify all 10 entry-point groups match canonical BUILTIN_ENTRY_POINTS
    ep_groups = data["project"]["entry-points"]
    assert tuple(ep_groups.keys()) == ALL_PLUGIN_GROUPS

    resolved_count = 0
    for group_name, entries in ep_groups.items():
        assert entries == dict(BUILTIN_ENTRY_POINTS[group_name]), f"Mismatch in {group_name}"
        for ep_name, target in entries.items():
            assert ":" in target, f"Malformed entry point {group_name}/{ep_name}: {target}"
            mod_name, attr_path = target.split(":", 1)
            obj: Any = importlib.import_module(mod_name)
            for part in attr_path.split("."):
                obj = getattr(obj, part)
            assert obj is not None, f"Resolved None for {group_name}/{ep_name}"
            resolved_count += 1

    assert resolved_count == 79
    report = PluginRegistry().doctor()
    assert report.healthy
    assert tuple(report.groups.keys()) == ALL_PLUGIN_GROUPS


# ---------------------------------------------------------------------------
# 1. Slice A: HPC v1 `ramble.yaml` + Zero Results-DB Schema Change
# ---------------------------------------------------------------------------


def test_slice_a_hpc_v1_yaml_compile_lakehouse_v1_sqlite_and_verify(tmp_path: Path) -> None:
    """End-to-end Tier A compatibility slice:

    Real v1 `ramble.yaml` workspace (matrices, zips, modifier, `success_criteria`,
    `upload: {type: SQLite}`) -> `ramble campaign compile` -> local execution +
    `LakehouseWriter` ingestion -> `v_v1_results_export` + `V1UploaderSink` ->
    real unchanged Ramble v1 `SQLiteUploader` -> `ramble.analyze.load_v1_results()`
    + `ramble.verify` baseline check against the unchanged v1 SQLite DB!
    """
    v1_sqlite_path = tmp_path / "unchanged_v1_results.sqlite"
    ws_dir = tmp_path / "ws_hpc_v1"
    ws = ramble.workspace.Workspace(str(ws_dir))
    ws.write()

    ramble_yaml = f"""
ramble:
  variants:
    package_manager: user-managed
    workflow_manager: user-managed
  variables:
    mpi_command: "mpirun -n {{n_ranks}}"
    batch_submit: "{{execute_experiment}}"
    processes_per_node: 4
    n_threads: 1
  config:
    upload:
      type: SQLite
      uri: "{v1_sqlite_path.as_posix()}"
      push_failed: false
  modifiers:
    - name: exit-code
      mode: auto
  applications:
    hostname:
      workloads:
        local:
          experiments:
            sim_n{{n_nodes}}_{{cfg}}:
              variables:
                n_nodes: [1, 2]
                cfg: ["fast", "accurate"]
                iters: [100, 200]
              zips:
                profile:
                  - cfg
                  - iters
              matrices:
                - - n_nodes
                  - profile
              exclude:
                where:
                  - "{{n_nodes}} == 2 and '{{cfg}}' == 'fast'"
              success_criteria:
                - name: has_hostname_output
                  mode: string
                  match: ".*"
                  file: "{{log_file}}"
"""
    (ws_dir / "configs" / "ramble.yaml").write_text(ramble_yaml, encoding="utf-8")

    # 1. Verify exact FQN parity against real Ramble v1 ExperimentSet
    with ws:
        ws._re_read()
        exp_set = ws.build_experiment_set(die_on_validate_error=False, check_environments=False)
        v1_fqns = [fqn for fqn, _, _ in exp_set.all_experiments()]
    assert len(v1_fqns) == 3  # 2x2 minus 1 excluded

    # 2. Compile via `ramble campaign compile` CLI
    ir_path = tmp_path / "compiled_campaign.ir.json"
    campaign_cmd = RambleCommand("campaign")
    compile_out = campaign_cmd("compile", str(ws_dir), "--ir-dump", str(ir_path))
    assert "experiments=3" in compile_out
    assert ir_path.is_file()

    camp_ir = load_ir(ir_path)
    assert isinstance(camp_ir, CampaignIR)
    ir_fqns = [e.v1_compat.experiment_fqn for e in camp_ir.experiments if e.v1_compat is not None]
    assert ir_fqns == v1_fqns
    assert camp_ir.v1_compat is not None
    assert camp_ir.v1_compat.v1_upload_config["type"] == "SQLite"
    assert camp_ir.v1_compat.v1_upload_config["uri"] == v1_sqlite_path.as_posix()
    assert any(m.name == "exit-code" for m in camp_ir.global_modifiers)
    assert all(
        any(
            a.name == "has_hostname_output" and a.kind == AssertionKind.STRING
            for a in e.assertions
        )
        for e in camp_ir.experiments
    )

    # Validate compiled IR against Draft 2020-12 JSON Schema
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator(schema, format_checker=jsonschema.FormatChecker()).validate(
        camp_ir.to_dict()
    )

    # 3. Execute locally through CampaignController + FileStateStore
    state_dir = tmp_path / "state_slice_a"
    store = FileStateStore(state_dir)
    executed_ids: list[str] = []

    def _run_local(frontier: Any, run_id: str, plan: Any) -> str:
        executed_ids.append(run_id)
        store.append_event(
            StateEvent(
                event_id=generate_ulid(),
                event_type=EventType.RUN_STARTED,
                campaign_id=camp_ir.campaign_id,
                run_id=run_id,
                attempt=1,
                producer_id="slice_a_exec",
                producer_seq=len(executed_ids) * 2 - 1,
                timestamp_utc=utc_now(),
                payload={"scheduler_job_id": f"local-{len(executed_ids)}"},
            )
        )
        store.append_event(
            StateEvent(
                event_id=generate_ulid(),
                event_type=EventType.ATTEMPT_FINISHED,
                campaign_id=camp_ir.campaign_id,
                run_id=run_id,
                attempt=1,
                producer_id="slice_a_exec",
                producer_seq=len(executed_ids) * 2,
                timestamp_utc=utc_now(),
                payload={"exit_code": 0},
            )
        )
        return f"local-{len(executed_ids)}"

    ctrl = CampaignController(
        camp_ir,
        store,
        default_dispatcher=LocalPushDispatcher(runner=_run_local),
    )
    res0 = ctrl.advance(caller_id="slice_a_ctrl")
    assert res0.outcome == "PROGRESSED"
    res1 = ctrl.advance(caller_id="slice_a_ctrl")
    assert res1.outcome == "COMPLETED"
    assert len(executed_ids) == 3

    # 4. Ingest campaign, runs, attempts, and metrics (FOM + hw) into Parquet Lakehouse
    lh_root = tmp_path / "lakehouse_slice_a"
    writer = LakehouseWriter(lh_root)
    t0 = datetime(2026, 11, 19, 15, 0, 0, tzinfo=timezone.utc)

    # Embed v1_compat workspace_hash so v1 uploader gets clean metadata
    camp_doc = camp_ir.to_dict()
    camp_doc.setdefault("v1_compat", {})["workspace_hash"] = "ws_slice_a_hash_001"
    writer.append_rows(
        "campaigns",
        [
            {
                "campaign_id": camp_ir.campaign_id,
                "name": camp_ir.name,
                "mode": camp_ir.mode.value,
                "ir_json": json.dumps(camp_doc, sort_keys=True),
                "state_store_uri": f"file://{state_dir.as_posix()}",
                "created_at": t0,
                "updated_at": t0 + timedelta(minutes=5),
                "status": "SUCCEEDED",
            }
        ],
    )

    fom_values = [1000.0, 1002.0, 998.0]
    run_rows = []
    att_rows = []
    met_rows = []
    for idx, (exp, throughput) in enumerate(zip(camp_ir.experiments, fom_values), start=1):
        params_d: dict[str, Any] = (
            exp.params.to_dict() if hasattr(exp.params, "to_dict") else dict(exp.params)
        )
        params_d.setdefault("processes_per_node", 4)
        params_d.setdefault("n_ranks", int(params_d.get("n_nodes", 1)) * 4)
        params_d.setdefault("n_threads", 1)
        run_rows.append(
            {
                "run_id": exp.run_id,
                "campaign_id": camp_ir.campaign_id,
                "application": exp.workload.application,
                "workload": exp.workload.name,
                "experiment_name": exp.name,
                "system": exp.system.name,
                "env_hash": exp.env_hash,
                "params": params_d,
                "status": "SUCCEEDED",
                "attempts": 1,
                "start_ts": t0,
                "end_ts": t0 + timedelta(seconds=30 * idx),
                "wall_sec": 30.0 * idx,
                "materialize_mode": "eager",
                "updated_at": t0 + timedelta(seconds=30 * idx),
            }
        )
        att_rows.append(
            {
                "campaign_id": camp_ir.campaign_id,
                "run_id": exp.run_id,
                "attempt": 1,
                "status": "SUCCEEDED",
                "scheduler_backend": "local",
                "exit_code": 0,
                "start_ts": t0,
                "end_ts": t0 + timedelta(seconds=30 * idx),
                "wall_sec": 30.0 * idx,
                "updated_at": t0 + timedelta(seconds=30 * idx),
            }
        )
        met_rows.append(
            {
                "campaign_id": camp_ir.campaign_id,
                "run_id": exp.run_id,
                "attempt": 1,
                "metric_name": "throughput_ops",
                "value": throughput,
                "unit": "ops/s",
                "context": "fom",
                "source": "regex",
                "fom_context": "null",
                "fom_type": "THROUGHPUT",
                "higher_is_better": True,
                "recorded_at": t0 + timedelta(seconds=30 * idx),
            }
        )
        # Hardware metric must be filtered out of v_v1_results_export!
        met_rows.append(
            {
                "campaign_id": camp_ir.campaign_id,
                "run_id": exp.run_id,
                "attempt": 1,
                "metric_name": "dcgm_gpu_power_w",
                "value": 410.0,
                "unit": "W",
                "context": "hw",
                "source": "dcgm",
                "recorded_at": t0 + timedelta(seconds=30 * idx),
            }
        )

    writer.append_rows("runs", run_rows)
    writer.append_rows("attempts", att_rows)
    writer.append_rows("metrics_summary", met_rows)

    # 5. Project via v_v1_results_export & upload via V1UploaderSink -> real SQLiteUploader!
    payload = project_v1_results(lh_root, campaign_id=camp_ir.campaign_id)
    assert len(payload.experiments) == 3

    sink = V1UploaderSink()
    sink.initialize(
        {
            "lakehouse_root": str(lh_root),
            "campaign_id": camp_ir.campaign_id,
            "uploader_type": camp_ir.v1_compat.v1_upload_config["type"],
            "uri": camp_ir.v1_compat.v1_upload_config["uri"],
            "create_tables": True,
        }
    )
    sink.export_and_upload()
    assert sink.uploaded_count == 3
    assert v1_sqlite_path.is_file()

    # Verify ZERO results-DB schema changes directly via sqlite3
    conn = sqlite3.connect(str(v1_sqlite_path))
    try:
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        assert tables == {
            "experiments",
            "foms",
            "metadata",
            "experiments_metadata",
            "software",
        }
        meta = dict(conn.execute("SELECT key, value FROM metadata").fetchall())
        assert meta["db_schema_version"] == db_schema_version

        exp_rows_db = conn.execute("SELECT name, status FROM experiments").fetchall()
        assert len(exp_rows_db) == 3
        assert all(st == "SUCCESS" for _, st in exp_rows_db)

        fom_rows_db = conn.execute("SELECT name, value, unit FROM foms").fetchall()
        assert len(fom_rows_db) == 3
        assert all(name == "throughput_ops" and unit == "ops/s" for name, _, unit in fom_rows_db)
        assert not any(name == "dcgm_gpu_power_w" for name, _, _ in fom_rows_db)
    finally:
        conn.close()

    # 6. Read unchanged v1 SQLite DB via ramble.analyze.load_v1_results()
    v1_analysis = ra.load_v1_results(str(v1_sqlite_path), reader="sql_v1")
    try:
        assert v1_analysis.schema_origin == "v1_results_db"
        v1_runs = v1_analysis.to_records("v_runs_wide")
        assert len(v1_runs) == 3
        v1_mets = v1_analysis.to_records("metrics_summary")
        assert len(v1_mets) == 3
        assert sorted(float(m["value"]) for m in v1_mets) == [998.0, 1000.0, 1002.0]
    finally:
        v1_analysis.close()

    # 7. Run ramble.verify BaselineCompareEvaluator directly against the unchanged v1 SQLite DB!
    engine = VerificationEngine()
    a_v1_baseline = AssertionIR(
        name="v1_sqlite_throughput_gate",
        kind=AssertionKind.BASELINE_COMPARE,
        scope=AssertionScope.CAMPAIGN,
        target_metric="throughput_ops",
        direction="higher_is_better",
        baseline_source=BaselineSourceKind.V1_RESULTS_DB,
        baseline_ref=str(v1_sqlite_path),
        stat_test=StatTestKind.PCT_TOLERANCE,
        pct_tolerance=5.0,
        params={"v1_reader": "sql_v1", "group_by": ["workload"]},
    )

    # Non-regressed candidate -> PASS
    ctx_pass = VerificationContext(
        campaign_id="cand_ok",
        runs_data=[
            {
                "run_id": f"c_{i}",
                "workload": "hostname.local",
                "status": "SUCCEEDED",
                "params": {"n_nodes": 1},
                "metrics": {"throughput_ops": val},
            }
            for i, val in enumerate([995.0, 1005.0, 1001.0])
        ],
        v1_readers={"sql_v1": SqlV1ResultsReader()},
    )
    res_pass = engine.evaluate_assertion(a_v1_baseline, ctx_pass)
    assert len(res_pass) == 1
    assert res_pass[0].status == "PASS"

    # Regressed candidate (-15%) -> FAIL
    ctx_fail = VerificationContext(
        campaign_id="cand_regressed",
        runs_data=[
            {
                "run_id": f"r_{i}",
                "workload": "hostname.local",
                "status": "SUCCEEDED",
                "params": {"n_nodes": 1},
                "metrics": {"throughput_ops": val},
            }
            for i, val in enumerate([850.0, 845.0, 855.0])
        ],
        v1_readers={"sql_v1": SqlV1ResultsReader()},
    )
    res_fail = engine.evaluate_assertion(a_v1_baseline, ctx_fail)
    assert len(res_fail) == 1
    assert res_fail[0].status == "FAIL"
    assert res_fail[0].baseline_ref is not None and "v1_results_db:" in res_fail[0].baseline_ref


# ---------------------------------------------------------------------------
# 2. Slice B: AI/ML Tier 3 SDK + Async HPO + ASHA + Pull Relay + Export Round-Trip
# ---------------------------------------------------------------------------


def test_slice_b_sdk_async_hpo_asha_pull_relay_verify_analyze_and_export_roundtrip(
    tmp_path: Path,
) -> None:
    """End-to-end AI/ML Tier 3 vertical slice:

    `ramble.sdk` workload/env/system -> `AsyncHpoPolicy` + `AshaPruner` ->
    `CampaignController` + `FileStateStore` (shared) <-> `RelayWorker` <->
    `FileStateStore` (cluster-local) -> `LakehouseWriter` -> `ramble.verify`
    (statistical + scaling) + `ramble.analyze` (scaling/pareto/diff) +
    `ramble export` -> `compile_yaml()` lossless round-trip invariant!
    """
    uv_lock = tmp_path / "uv.lock"
    uv_lock.write_text("version = 1\n", encoding="utf-8")

    # 1. Author Tier 3 stack & template experiment via real `ramble.sdk`
    train_env = r.env(
        preset="container-uv",
        container="ghcr.io/org/llm-train@sha256:" + "d" * 64,
        uv_lock=uv_lock,
        base_dir=tmp_path,
    )
    hpc_sys = r.system(
        "cluster_h100",
        workflow_manager="slurm",
        dispatch_mode=DispatchMode.PULL_RELAY,
    )

    @r.workload(name="llm_pretrain", use_mpi=True)
    def train_wl(lr: float = 1e-3, bs: int = 32) -> list[str]:
        return ["torchrun", "train.py", f"--lr={lr}", f"--bs={bs}"]

    sdk_camp = r.Campaign(
        name="llm_hpo_asha_relay",
        state_store=str(tmp_path / "shared_state"),
        materialize=MaterializationMode.LAZY,
        system=hpc_sys,
        environment=train_env,
        modifiers=[r.mod("dcgm_telemetry")],
        assertions=[
            r.assert_invariant("strong_scaling_gate", expr="scaling_efficiency >= 0.75"),
        ],
        retry_policy=r.retry(max_attempts=3, walltime_chaining=True),
        tags={"domain": "ai_ml", "slice": "B"},
    )

    # Emit one template ExperimentIR cleanly via the SDK Campaign builder
    sdk_camp.add(
        train_wl,
        params={"lr": 1e-3, "bs": 32},
        resources=r.resources(nodes=2, ranks_per_node=4, gpus_per_node=4),
        name="hpo_template",
    )
    template_ir = sdk_camp.compile_ir().experiments[0]
    cid = sdk_camp.campaign_id
    camp_ir = CampaignIR(
        campaign_id=cid,
        name=sdk_camp.name,
        mode=CampaignMode.POLICY,
        state_store_uri=sdk_camp.state_store_uri,
        materialize=MaterializationMode.LAZY,
        systems={hpc_sys.name: hpc_sys},
        shared_environments={train_env.stack_id: train_env},
        policy=PolicySpecIR(driver="random", max_trials=6, max_concurrency=4),
        campaign_assertions=(
            AssertionIR(
                name="scaling_eff_gate",
                kind=AssertionKind.CAMPAIGN_INVARIANT,
                scope=AssertionScope.CAMPAIGN,
                target_metric="tokens_per_sec",
                params={
                    "invariant": "scaling_efficiency",
                    "scale_param": "params.n_nodes",
                    "min_efficiency": 0.75,
                    "higher_is_better": True,
                },
            ),
        ),
    )
    camp_ir = dataclasses.replace(camp_ir, ir_hash=compute_ir_hash(camp_ir))

    # 2. Wire AsyncHpoPolicy + AshaPruner + CampaignController + FileStateStore + RelayWorker
    shared_store = FileStateStore(tmp_path / "shared_state")
    local_store = FileStateStore(tmp_path / "local_cluster_state")

    searcher = RandomSearcher(seed=17)
    pruner = AshaPruner(
        metric="val_loss",
        mode="min",
        min_resource=200,
        max_resource=800,
        reduction_factor=2,
        min_trials_at_rung=4,
    )
    policy = AsyncHpoPolicy(
        template_experiment=template_ir,
        searcher=searcher,
        search_space={
            "lr": {"type": "float", "low": 1e-4, "high": 1e-2, "log": True},
            "bs": {"type": "categorical", "choices": [32, 64]},
        },
        objectives=[{"metric": "val_loss", "direction": "minimize"}],
        max_trials=6,
        max_concurrency=4,
        seed=17,
        pruner=pruner,
    )

    ctrl = CampaignController(camp_ir, shared_store, policy=policy)
    relay_disp = LocalPushDispatcher()
    relay = RelayWorker(
        system=hpc_sys.name,
        shared_store=shared_store,
        local_store=local_store,
        work_root=tmp_path / "relay_work",
        local_dispatcher=relay_disp,
        trust_policy=RelayTrustPolicy(allowed_campaign_ids=frozenset({cid})),
    )

    seq_counter = 0

    def _emit_local(
        ev_type: EventType,
        run_id: str,
        payload: dict[str, Any],
        attempt: int = 1,
    ) -> None:
        nonlocal seq_counter
        seq_counter += 1
        local_store.append_event(
            StateEvent(
                event_id=generate_ulid(),
                event_type=ev_type,
                campaign_id=cid,
                run_id=run_id,
                attempt=attempt,
                producer_id="compute_node:0",
                producer_seq=seq_counter,
                timestamp_utc=utc_now(),
                payload=payload,
            )
        )

    try:
        # F_0: Controller publishes 4 initial trials to shared_store for pull_relay
        adv0 = ctrl.advance(caller_id="ctrl_hpo")
        assert adv0.outcome == "PROGRESSED"
        assert len(adv0.frontiers_dispatched) == 1

        # Relay claims F_0 and submits 4 trials locally
        tick0 = relay.run_once([cid])
        assert tick0.heartbeat_emitted
        assert len(tick0.claimed_frontier_ids) == 1
        assert len(tick0.submitted_runs) == 4
        initial_runs = sorted(tick0.submitted_runs)

        # Compute nodes emit RUN_STARTED + rung-1 (step=200) val_loss; 4th trial is worst!
        rung1_losses = [2.10, 2.05, 2.18, 3.65]
        for rid, loss in zip(initial_runs, rung1_losses):
            _emit_local(EventType.RUN_STARTED, rid, {"system": hpc_sys.name})
            _emit_local(
                EventType.METRIC_STEP,
                rid,
                {"step": 200, "metrics": {"val_loss": loss}},
            )

        # Relay forwards outbox events -> shared_store
        tick1 = relay.run_once([cid])
        assert tick1.outbox_events_forwarded == 8

        # Controller runs ASHA -> issues early-stop for worst trial!
        adv1 = ctrl.advance(caller_id="ctrl_hpo")
        pruned_rid = initial_runs[3]
        assert adv1.early_stops_issued == (pruned_rid,)

        # Relay handles inbox EARLY_STOP_REQUESTED -> cancels local job & writes signal
        tick2 = relay.run_once([cid])
        assert tick2.inbox_signals_handled == 1
        assert len(relay_disp.canceled_calls) == 1

        # Pruned trial exits cleanly with early_stopped=True -> forwarded via relay
        _emit_local(
            EventType.ATTEMPT_FINISHED,
            pruned_rid,
            {"exit_code": 143, "early_stopped": True},
        )
        tick3 = relay.run_once([cid])
        assert tick3.outbox_events_forwarded == 1

        # Controller marks pruned trial EARLY_STOPPED (no retry!) & immediately refills F_1
        adv2 = ctrl.advance(caller_id="ctrl_hpo")
        assert adv2.retries_scheduled == ()
        assert len(adv2.frontiers_dispatched) == 1

        # Drive remaining trials (including F_1 and F_2) to completion via relay
        final_losses: dict[str, float] = {pruned_rid: 3.65}
        for _ in range(10):
            relay.run_once([cid])
            snap = shared_store.get_campaign_snapshot(cid)
            assert snap is not None
            active_rids = [
                rid
                for rid, rsnap in sorted(snap.runs.items())
                if rsnap.status in (RunStatus.QUEUED, RunStatus.RUNNING, RunStatus.PENDING)
            ]
            if not active_rids:
                break
            for idx_a, rid in enumerate(active_rids):
                if snap.runs[rid].status == RunStatus.QUEUED:
                    _emit_local(EventType.RUN_STARTED, rid, {"system": hpc_sys.name})
                loss_val = round(1.50 + 0.12 * idx_a, 4)
                final_losses[rid] = loss_val
                _emit_local(
                    EventType.METRIC_STEP,
                    rid,
                    {"step": 800, "metrics": {"val_loss": loss_val}},
                )
                _emit_local(
                    EventType.ATTEMPT_FINISHED,
                    rid,
                    {"exit_code": 0, "metrics": {"val_loss": loss_val}},
                )
            relay.run_once([cid])
            adv_loop = ctrl.advance(caller_id="ctrl_hpo")
            if adv_loop.outcome == "COMPLETED":
                break

        final_snap = shared_store.get_campaign_snapshot(cid)
        assert final_snap is not None
        assert len(final_snap.runs) == 6
        assert final_snap.runs[pruned_rid].status == RunStatus.EARLY_STOPPED
        succeeded_rids = [
            rid for rid, rs in sorted(final_snap.runs.items()) if rs.status == RunStatus.SUCCEEDED
        ]
        assert len(succeeded_rids) == 5
    finally:
        relay.close()

    # 3. Persist completed HPO trials + scaling metrics & CAS ExperimentIR into Lakehouse
    lh_root = tmp_path / "lakehouse_slice_b"
    cas_root = lh_root / "artifacts_cas"
    writer = LakehouseWriter(lh_root)
    registry = HybridArtifactRegistry(cas_root=cas_root)
    t0 = datetime(2026, 11, 19, 16, 0, 0, tzinfo=timezone.utc)

    # Build materialized ExperimentIR objects for all 6 runs (assigning n_nodes for scaling checks)
    node_schedule = [2, 4, 8, 2, 4]
    exp_irs: dict[str, Any] = {}
    run_rows = []
    att_rows = []
    met_rows = []
    ts_rows = []

    best_rid = min(succeeded_rids, key=lambda x: final_losses[x])
    for idx, rid in enumerate(sorted(final_snap.runs.keys())):
        rsnap = final_snap.runs[rid]
        st_str = rsnap.status.value
        is_ok = rsnap.status == RunStatus.SUCCEEDED
        n_nodes = node_schedule[succeeded_rids.index(rid)] if is_ok else 2
        lr_val = round(0.0005 * (idx + 1), 6)
        updated_plan = (
            dataclasses.replace(template_ir.execution_plan, run_id=rid)
            if template_ir.execution_plan is not None
            else None
        )
        if updated_plan is not None:
            updated_plan = dataclasses.replace(
                updated_plan, plan_hash=compute_plan_hash(updated_plan)
            )
        exp_ir = dataclasses.replace(
            template_ir,
            run_id=rid,
            name=f"llm_pretrain.{rid[:8]}",
            params={"lr": lr_val, "bs": 32 if idx % 2 == 0 else 64, "n_nodes": n_nodes},
            execution_plan=updated_plan,
        )
        exp_ir = dataclasses.replace(
            exp_ir, experiment_spec_hash=compute_experiment_spec_hash(exp_ir)
        )
        exp_irs[rid] = exp_ir
        ir_bytes = dumps_ir(exp_ir).encode("utf-8")
        ir_sha, _, _ = registry.cas.put(ir_bytes)

        loss_val = final_losses.get(rid, 2.0)
        # Good strong scaling: tokens_per_sec scales ~0.95x per doubling of n_nodes
        tps = 1000.0 * n_nodes * (1.0 - 0.02 * (n_nodes - 2))
        wall_sec = 400.0 / n_nodes

        run_rows.append(
            {
                "run_id": rid,
                "campaign_id": cid,
                "application": exp_ir.workload.application,
                "workload": exp_ir.workload.name,
                "experiment_name": exp_ir.name,
                "system": hpc_sys.name,
                "env_hash": exp_ir.env_hash,
                "params": dict(exp_ir.params),
                "status": st_str,
                "attempts": 1,
                "start_ts": t0,
                "end_ts": t0 + timedelta(seconds=wall_sec),
                "wall_sec": wall_sec,
                "cost_usd": round(wall_sec * n_nodes * 0.02, 2),
                "energy_kwh": round(wall_sec * n_nodes * 0.005, 3),
                "materialize_mode": "lazy",
                "ir_sha256": f"sha256:{ir_sha}",
                "updated_at": t0 + timedelta(seconds=wall_sec),
            }
        )
        att_rows.append(
            {
                "campaign_id": cid,
                "run_id": rid,
                "attempt": 1,
                "status": st_str,
                "scheduler_backend": "slurm",
                "exit_code": 0 if is_ok else 143,
                "start_ts": t0,
                "end_ts": t0 + timedelta(seconds=wall_sec),
                "wall_sec": wall_sec,
                "updated_at": t0 + timedelta(seconds=wall_sec),
            }
        )
        met_rows.extend(
            [
                {
                    "campaign_id": cid,
                    "run_id": rid,
                    "attempt": 1,
                    "metric_name": "val_loss",
                    "value": loss_val,
                    "unit": "",
                    "context": "eval",
                    "source": "sdk",
                    "higher_is_better": False,
                    "recorded_at": t0 + timedelta(seconds=wall_sec),
                },
                {
                    "campaign_id": cid,
                    "run_id": rid,
                    "attempt": 1,
                    "metric_name": "tokens_per_sec",
                    "value": tps,
                    "unit": "tok/s",
                    "context": "fom",
                    "source": "sdk",
                    "higher_is_better": True,
                    "recorded_at": t0 + timedelta(seconds=wall_sec),
                },
            ]
        )
        for step_num, step_loss in (
            (200, loss_val + 0.4),
            (500, loss_val + 0.15),
            (800, loss_val),
        ):
            ts_rows.append(
                {
                    "campaign_id": cid,
                    "run_id": rid,
                    "attempt": 1,
                    "step": step_num,
                    "timestamp": t0 + timedelta(seconds=step_num / 10.0),
                    "wall_rel_sec": step_num / 10.0,
                    "metric_name": "val_loss",
                    "value": step_loss,
                    "unit": "",
                    "context": "train",
                    "source": "sdk",
                    "scope": "global",
                }
            )

    camp_with_exps = dataclasses.replace(camp_ir, experiments=tuple(exp_irs.values()))
    writer.append_rows(
        "campaigns",
        [
            {
                "campaign_id": cid,
                "name": camp_ir.name,
                "mode": camp_ir.mode.value,
                "ir_json": dumps_ir(camp_with_exps),
                "state_store_uri": camp_ir.state_store_uri,
                "created_at": t0,
                "updated_at": t0 + timedelta(minutes=10),
                "status": "SUCCEEDED",
            }
        ],
    )
    writer.append_rows("runs", run_rows)
    writer.append_rows("attempts", att_rows)
    writer.append_rows("metrics_summary", met_rows)
    writer.append_rows("metrics_timeseries", ts_rows)

    # 4. Run `ramble.verify` (statistical baseline + campaign scaling invariant) + all 4 CI reports
    baseline_file = tmp_path / "baselines" / "llm_baseline.json"
    baseline_file.parent.mkdir(parents=True, exist_ok=True)
    baseline_file.write_text(
        json.dumps(
            {
                "schema_version": "2.0.0",
                "system": hpc_sys.name,
                "env_hash": template_ir.env_hash,
                "entries": [
                    {
                        "workload": "llm_pretrain",
                        "params": {},
                        "metrics": {
                            "val_loss": {
                                "values": [1.95, 2.02, 1.98, 2.01, 1.97],
                                "mean": 1.986,
                                "std": 0.028,
                                "n": 5,
                            }
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    verify_assertions = [
        AssertionIR(
            name="val_loss_stat_gate",
            kind=AssertionKind.BASELINE_COMPARE,
            scope=AssertionScope.CAMPAIGN,
            target_metric="val_loss",
            direction="lower_is_better",
            baseline_source=BaselineSourceKind.GIT_FILE,
            baseline_ref=str(baseline_file),
            stat_test=StatTestKind.WELCH_T,
            pct_tolerance=5.0,
            params={"group_by": ["workload"]},
        ),
        camp_ir.campaign_assertions[0],
    ]

    analysis = ra.load(lh_root, campaign_id=cid)
    try:
        runs_for_verify = [
            {
                "run_id": r_row["run_id"],
                "workload": r_row["workload"],
                "system": r_row["system"],
                "env_hash": r_row["env_hash"],
                "status": r_row["status"],
                "params": r_row["params"],
                "metrics": {
                    m["metric_name"]: m["value"]
                    for m in met_rows
                    if m["run_id"] == r_row["run_id"]
                },
            }
            for r_row in run_rows
        ]
        v_engine = VerificationEngine()
        v_ctx = VerificationContext(
            campaign_id=cid,
            runs_data=runs_for_verify,
            system_profiles={hpc_sys.name: hpc_sys},
        )
        code, v_results, err_msg = v_engine.run_ci_gate(verify_assertions, v_ctx)
        assert err_msg is None
        assert code == int(VerificationExitCode.OK)
        assert len(v_results) >= 2
        assert all(res.status == "PASS" for res in v_results)

        # Persist assertions to Lakehouse & validate JUnit XML + SARIF + Markdown + JSON formatters
        writer.append_rows("assertions", [res.to_lakehouse_row() for res in v_results])
        junit_xml = format_junit_xml(v_results, campaign_id=cid, campaign_name=camp_ir.name)
        ET.fromstring(junit_xml)
        sarif_doc = json.loads(format_sarif_json(v_results, campaign_id=cid))
        assert sarif_doc["version"] == "2.1.0"
        md_doc = format_markdown_report(v_results, campaign_id=cid, campaign_name=camp_ir.name)
        assert "**PASS**" in md_doc
        json_doc = json.loads(format_json_report(v_results, campaign_id=cid, exit_code=code))
        assert json_doc["exit_code"] == 0

        # 5. Run `ramble.analyze` (scaling_efficiency, pareto_frontier, 5-axis diff_runs)
        scaling_rows = analysis.scaling_efficiency(
            metric="tokens_per_sec",
            scale_param="n_nodes",
            mode="strong",
            higher_is_better=True,
        )
        assert len(scaling_rows) >= 3
        pareto = analysis.pareto_frontier(
            "cost_usd", "val_loss", minimize_x=True, maximize_y=False
        )
        assert len(pareto.frontier_run_ids) >= 1

        diff_rep = ra.diff_runs(analysis, succeeded_rids[0], succeeded_rids[1])
        assert diff_rep.run_a == succeeded_rids[0]
        assert diff_rep.run_b == succeeded_rids[1]
        diff_dict = diff_rep.to_dict()
        for axis_key in (
            "ir_and_params",
            "environment",
            "hardware",
            "metrics_and_curves",
            "assertions_and_artifacts",
        ):
            assert axis_key in diff_dict
    finally:
        analysis.close()

    # 6. Export best run via `ramble workspace export` CLI & assert lossless round-trip!
    ws_cmd = RambleCommand("workspace")
    exported_yaml = tmp_path / "best_hpo_run.yaml"
    ws_cmd(
        "export",
        best_rid,
        "--lakehouse",
        str(lh_root),
        "--cas-root",
        str(cas_root),
        "--format",
        "yaml",
        "-o",
        str(exported_yaml),
    )
    assert exported_yaml.is_file()

    recompiled_camp = compile_yaml(exported_yaml)
    assert len(recompiled_camp.experiments) == 1
    recompiled_exp = recompiled_camp.experiments[0]
    original_best = exp_irs[best_rid]
    assert recompiled_exp.env_hash == original_best.env_hash
    assert recompiled_exp.experiment_spec_hash == original_best.experiment_spec_hash

    # Also verify RO-Crate bundle export via CLI
    bundle_dir = tmp_path / "best_bundle"
    ws_cmd(
        "export",
        best_rid,
        "--lakehouse",
        str(lh_root),
        "--cas-root",
        str(cas_root),
        "--format",
        "bundle",
        "-o",
        str(bundle_dir),
    )
    assert (bundle_dir / "ramble.yaml").is_file()
    assert (bundle_dir / "experiment.ir.json").is_file()
    assert (bundle_dir / "ro-crate-metadata.json").is_file()


# ---------------------------------------------------------------------------
# 3. Slice C: Comprehensive CLI Smoke Suite via `RambleCommand`
# ---------------------------------------------------------------------------


def test_slice_c_cli_smoke_all_v2_commands(tmp_path: Path, capsys: Any) -> None:
    """Exercise all Ramble 2.0 CLI commands (including unified `ramble on`) via `RambleCommand`."""
    # 1. `ramble plugins list --doctor` & `--json`
    plugins_cmd = RambleCommand("plugins")
    doctor_out = plugins_cmd("list", "--doctor")
    assert "Ramble 2.0 Plugin Registry & Doctor Report" in doctor_out
    assert "Status: HEALTHY" in doctor_out
    assert "[ramble.state_stores]" in doctor_out
    assert "[ramble.drivers]" in doctor_out

    plugins_json = json.loads(plugins_cmd("list", "--doctor", "--json"))
    assert plugins_json["healthy"] is True
    assert len(plugins_json["groups"]) == 10

    # 2. `ramble on --dry-run` (Tier 1 sweep + --ir-dump) AND live local `ramble on`
    on_cmd = RambleCommand("on")
    ir_dump = tmp_path / "tier1_on.ir.json"
    dry_out = on_cmd(
        "--dry-run",
        "--workdir",
        str(tmp_path / "on_dry_wd"),
        "--system",
        "local",
        "--mod",
        "dcgm_telemetry",
        "--var",
        "lr=1e-3,3e-4",
        "--ir-dump",
        str(ir_dump),
        "--",
        "echo",
        "train",
        "{lr}",
    )
    assert "[dry-run]" in dry_out
    assert "experiments=2" in dry_out
    assert ir_dump.is_file()
    dumped_camp = load_ir(ir_dump)
    assert isinstance(dumped_camp, CampaignIR)
    assert len(dumped_camp.experiments) == 2

    live_wd = tmp_path / "live_on_wd"
    live_out = on_cmd("--workdir", str(live_wd), "--", "echo", "ramble_v2_live_ok")
    assert "ramble_v2_live_ok" in live_out
    assert "failed=0" in live_out
    assert (live_wd / ".ramble" / "lakehouse").is_dir()

    # 3. `ramble campaign compile`, `advance`, `status`, `verify` (exit codes 0/1/2/4), `export`
    inline_yaml = tmp_path / "sweep.yaml"
    inline_yaml.write_text(
        """
ramble:
  name: cli_smoke_camp
  system: local
  workloads:
    smoke:
      command: "echo value={x}"
      matrix:
        x: [10, 20]
""",
        encoding="utf-8",
    )
    camp_ir_path = tmp_path / "smoke.ir.json"
    campaign_cmd = RambleCommand("campaign")
    comp_out = campaign_cmd("compile", str(inline_yaml), "--ir-dump", str(camp_ir_path))
    assert "experiments=2" in comp_out
    smoke_camp = load_ir(camp_ir_path)
    assert isinstance(smoke_camp, CampaignIR)

    adv_state = tmp_path / "smoke_state"
    adv_out = campaign_cmd("advance", str(camp_ir_path), "--state-store", str(adv_state), "--json")
    adv_payload = json.loads(adv_out)
    assert adv_payload["outcome"] == "PROGRESSED"
    assert len(adv_payload["frontiers_dispatched"]) == 1

    status_out = campaign_cmd("status", "--state-store", str(adv_state), "--json")
    status_payload = json.loads(status_out)
    assert status_payload["campaign_id"] == smoke_camp.campaign_id
    assert len(status_payload["runs"]) == 2

    # Build Lakehouse + CAS for verify, query, diff, inspect, export, watch, ui
    lh_root = tmp_path / "cli_lakehouse"
    cas_root = lh_root / "artifacts_cas"
    writer = LakehouseWriter(lh_root)
    registry = HybridArtifactRegistry(cas_root=cas_root)
    t0 = datetime(2026, 11, 19, 17, 0, 0, tzinfo=timezone.utc)

    r0_exp, r1_exp = smoke_camp.experiments[0], smoke_camp.experiments[1]
    sha0, _, _ = registry.cas.put(dumps_ir(r0_exp).encode("utf-8"))
    sha1, _, _ = registry.cas.put(dumps_ir(r1_exp).encode("utf-8"))

    # Add WARN & FAIL assertions to test verify exit codes 0, 2 (--strict), and 1 (FAIL)
    camp_verify_ok = dataclasses.replace(
        smoke_camp,
        campaign_assertions=(
            AssertionIR(
                name="warn_only_invariant",
                kind=AssertionKind.CAMPAIGN_INVARIANT,
                scope=AssertionScope.CAMPAIGN,
                severity=AssertionSeverity.WARN,
                target_metric="score",
                params={"invariant": "variance_cap", "max_cv": 0.01, "min_seeds": 2},
            ),
        ),
    )
    camp_verify_ok_path = tmp_path / "verify_warn.ir.json"
    dump_ir(camp_verify_ok, camp_verify_ok_path)

    camp_verify_fail = dataclasses.replace(
        smoke_camp,
        campaign_assertions=(
            AssertionIR(
                name="fail_invariant",
                kind=AssertionKind.CAMPAIGN_INVARIANT,
                scope=AssertionScope.CAMPAIGN,
                severity=AssertionSeverity.FAIL,
                target_metric="score",
                params={"invariant": "variance_cap", "max_cv": 0.01, "min_seeds": 2},
            ),
        ),
    )
    camp_verify_fail_path = tmp_path / "verify_fail.ir.json"
    dump_ir(camp_verify_fail, camp_verify_fail_path)

    writer.append_rows(
        "campaigns",
        [
            {
                "campaign_id": smoke_camp.campaign_id,
                "name": smoke_camp.name,
                "mode": smoke_camp.mode.value,
                "ir_json": dumps_ir(smoke_camp),
                "state_store_uri": f"file://{adv_state.as_posix()}",
                "created_at": t0,
                "updated_at": t0 + timedelta(seconds=60),
                "status": "SUCCEEDED",
            }
        ],
    )
    writer.append_rows(
        "runs",
        [
            {
                "run_id": r0_exp.run_id,
                "campaign_id": smoke_camp.campaign_id,
                "application": r0_exp.workload.application,
                "workload": r0_exp.workload.name,
                "experiment_name": r0_exp.name,
                "system": r0_exp.system.name,
                "env_hash": r0_exp.env_hash,
                "params": dict(r0_exp.params),
                "status": "SUCCEEDED",
                "attempts": 1,
                "start_ts": t0,
                "end_ts": t0 + timedelta(seconds=10),
                "wall_sec": 10.0,
                "ir_sha256": f"sha256:{sha0}",
                "updated_at": t0 + timedelta(seconds=10),
            },
            {
                "run_id": r1_exp.run_id,
                "campaign_id": smoke_camp.campaign_id,
                "application": r1_exp.workload.application,
                "workload": r1_exp.workload.name,
                "experiment_name": r1_exp.name,
                "system": r1_exp.system.name,
                "env_hash": r1_exp.env_hash,
                "params": dict(r1_exp.params),
                "status": "SUCCEEDED",
                "attempts": 1,
                "start_ts": t0,
                "end_ts": t0 + timedelta(seconds=12),
                "wall_sec": 12.0,
                "ir_sha256": f"sha256:{sha1}",
                "updated_at": t0 + timedelta(seconds=12),
            },
        ],
    )
    writer.append_rows(
        "attempts",
        [
            {
                "campaign_id": smoke_camp.campaign_id,
                "run_id": r0_exp.run_id,
                "attempt": 1,
                "status": "SUCCEEDED",
                "exit_code": 0,
                "wall_sec": 10.0,
                "updated_at": t0 + timedelta(seconds=10),
            },
            {
                "campaign_id": smoke_camp.campaign_id,
                "run_id": r1_exp.run_id,
                "attempt": 1,
                "status": "SUCCEEDED",
                "exit_code": 0,
                "wall_sec": 12.0,
                "updated_at": t0 + timedelta(seconds=12),
            },
        ],
    )
    writer.append_rows(
        "metrics_summary",
        [
            {
                "campaign_id": smoke_camp.campaign_id,
                "run_id": r0_exp.run_id,
                "attempt": 1,
                "metric_name": "score",
                "value": 100.0,
                "context": "fom",
                "source": "sdk",
                "recorded_at": t0 + timedelta(seconds=10),
            },
            {
                "campaign_id": smoke_camp.campaign_id,
                "run_id": r1_exp.run_id,
                "attempt": 1,
                "metric_name": "score",
                "value": 200.0,
                "context": "fom",
                "source": "sdk",
                "recorded_at": t0 + timedelta(seconds=12),
            },
        ],
    )

    # `ramble campaign verify` exit codes: 0 (WARN non-strict), 2 (WARN --strict), 1 (FAIL)
    junit_out = campaign_cmd(
        "verify",
        str(camp_verify_ok_path),
        "--lakehouse",
        str(lh_root),
        "--format",
        "junit",
    )
    assert "<testsuites" in junit_out
    assert campaign_cmd.returncode == int(VerificationExitCode.OK)

    sarif_out = campaign_cmd(
        "verify",
        str(camp_verify_ok_path),
        "--lakehouse",
        str(lh_root),
        "--format",
        "sarif",
        "--strict",
        fail_on_error=False,
    )
    assert campaign_cmd.returncode == int(VerificationExitCode.STRICT_WARN)
    assert json.loads(sarif_out)["version"] == "2.1.0"

    md_fail_out = campaign_cmd(
        "verify",
        str(camp_verify_fail_path),
        "--lakehouse",
        str(lh_root),
        "--format",
        "markdown",
        "--write-lakehouse",
        fail_on_error=False,
    )
    assert campaign_cmd.returncode == int(VerificationExitCode.ASSERTION_FAIL)
    assert "**FAIL**" in md_fail_out

    # Verify exit code 3 (CONFIG_ERROR) and exit code 4 (CAMPAIGN_INCOMPLETE) via CLI
    campaign_cmd(
        "verify",
        str(tmp_path / "does_not_exist.ir.json"),
        fail_on_error=False,
    )
    assert campaign_cmd.returncode == int(VerificationExitCode.CONFIG_ERROR)

    for non_term_status in ("RUNNING", "STAGING", "VERIFYING", "RESUMING", "HW_FAULT"):
        incomplete_lh = tmp_path / f"incomplete_lh_{non_term_status.lower()}"
        inc_writer = LakehouseWriter(incomplete_lh)
        inc_writer.append_rows(
            "runs",
            [
                {
                    "run_id": r0_exp.run_id,
                    "campaign_id": smoke_camp.campaign_id,
                    "workload": r0_exp.workload.name,
                    "system": r0_exp.system.name,
                    "env_hash": r0_exp.env_hash,
                    "params": {},
                    "status": non_term_status,
                    "attempts": 1,
                    "updated_at": t0,
                }
            ],
        )
        campaign_cmd(
            "verify",
            str(camp_verify_ok_path),
            "--lakehouse",
            str(incomplete_lh),
            fail_on_error=False,
        )
        assert campaign_cmd.returncode == int(
            VerificationExitCode.CAMPAIGN_INCOMPLETE
        ), f"Expected exit code 4 for status={non_term_status}, got {campaign_cmd.returncode}"

    # Verify assertions were persisted to lakehouse via `--write-lakehouse`
    cat = LakehouseCatalog(lh_root)
    assert len(cat.query("SELECT * FROM assertions")) >= 1

    # 4. `ramble workspace query` (table, json, csv + read-only guard)
    ws_cmd = RambleCommand("workspace")
    q_table = ws_cmd(
        "query",
        "SELECT run_id, status FROM v_runs_wide ORDER BY run_id",
        "--lakehouse",
        str(lh_root),
        "--format",
        "table",
    )
    assert r0_exp.run_id in q_table
    q_json = json.loads(
        ws_cmd(
            "query",
            "SELECT run_id, status FROM v_runs_wide ORDER BY run_id",
            "--lakehouse",
            str(lh_root),
            "--format",
            "json",
        )
    )
    assert len(q_json) == 2
    q_csv = ws_cmd(
        "query",
        "SELECT run_id, status FROM v_runs_wide ORDER BY run_id",
        "--lakehouse",
        str(lh_root),
        "--format",
        "csv",
    )
    assert "run_id,status" in q_csv

    # Mutating SQL rejected
    ws_cmd("query", "DROP TABLE runs", "--lakehouse", str(lh_root), fail_on_error=False)
    assert ws_cmd.returncode != 0

    # 5. `ramble diff` (5-axis diff in text, markdown, json)
    diff_cmd = RambleCommand("diff")
    d_text = diff_cmd(r0_exp.run_id, r1_exp.run_id, "--lakehouse", str(lh_root))
    assert r0_exp.run_id in d_text
    d_json = json.loads(
        diff_cmd(r0_exp.run_id, r1_exp.run_id, "--lakehouse", str(lh_root), "--format", "json")
    )
    assert d_json["run_a"] == r0_exp.run_id
    assert d_json["run_b"] == r1_exp.run_id

    # 6. `ramble workspace inspect` (IR summary + Lakehouse run + `--materialize` lazy staging!)
    insp_ir_out = ws_cmd("inspect", str(camp_ir_path))
    assert smoke_camp.campaign_id in insp_ir_out

    insp_run_out = ws_cmd("inspect", r0_exp.run_id, "--lakehouse", str(lh_root), "--json")
    assert json.loads(insp_run_out)["run"]["run_id"] == r0_exp.run_id

    mat_dest = tmp_path / "materialized_r0"
    mat_out = ws_cmd(
        "inspect",
        r0_exp.run_id,
        "--lakehouse",
        str(lh_root),
        "--cas-root",
        str(cas_root),
        "--materialize",
        "--dest",
        str(mat_dest),
        "--verify-hashes",
        "--json",
    )
    mat_payload = json.loads(mat_out)
    assert Path(mat_payload["materialized_dir"]) == mat_dest.resolve()
    assert (mat_dest / "execute_experiment").is_file()
    assert (mat_dest / "experiment_ir.json").is_file()
    assert (mat_dest / "RECONSTRUCTED_MANIFEST.json").is_file()
    assert mat_payload["manifest"]["verified_hashes"]["experiment_ir.json"] is True

    # 7. `ramble workspace export` and `ramble campaign export`
    exp_yaml_out = tmp_path / "cli_exported.yaml"
    ws_cmd(
        "export",
        str(camp_ir_path),
        "--run-id",
        r0_exp.run_id,
        "--format",
        "yaml",
        "-o",
        str(exp_yaml_out),
    )
    assert exp_yaml_out.is_file()
    recompiled = compile_yaml(exp_yaml_out).experiments[0]
    assert recompiled.env_hash == r0_exp.env_hash
    assert recompiled.experiment_spec_hash == r0_exp.experiment_spec_hash

    camp_exp_ir = campaign_cmd("export", str(camp_ir_path), "--format", "ir")
    assert isinstance(loads_ir(camp_exp_ir), CampaignIR)

    # 8. `ramble workspace watch --once` (StateStore AND Lakehouse modes)
    w_store_out = ws_cmd("watch", "--state-store", str(adv_state), "--once")
    assert "Ramble Watch" in w_store_out
    assert smoke_camp.campaign_id[:12] in w_store_out

    w_lh_out = ws_cmd("watch", "--lakehouse", str(lh_root), "--metric", "score", "--once")
    assert "Ramble Watch" in w_lh_out
    assert "OK:2" in w_lh_out

    # 9. `ramble relay --help` AND live single-tick `ramble relay --once`
    import ramble.main

    relay_cmd = RambleCommand("relay")
    capsys.readouterr()
    assert ramble.main.main(argv=["relay", "--help"]) == 0
    relay_help = capsys.readouterr().out
    assert "--system" in relay_help
    assert "--state-store" in relay_help
    assert "--once" in relay_help

    relay_out = relay_cmd(
        "--system",
        "local",
        "--state-store",
        str(adv_state),
        "--work-root",
        str(tmp_path / "cli_relay_work"),
        "--once",
        "--json",
    )
    relay_payload = json.loads(relay_out)
    assert relay_payload["heartbeat_emitted"] is True

    # 10. `ramble ui --help`, live `--smoke-check`, AND verify real HTTP health endpoint
    ui_cmd = RambleCommand("ui")
    capsys.readouterr()
    assert ramble.main.main(argv=["ui", "--help"]) == 0
    ui_help = capsys.readouterr().out
    assert "--host" in ui_help
    assert "--port" in ui_help
    assert "--unix-socket" in ui_help

    ui_smoke = ui_cmd(str(lh_root), "--host", "127.0.0.1", "--port", "0", "--smoke-check")
    assert "http://127.0.0.1:" in ui_smoke
    assert "token=" in ui_smoke

    # Verify live authenticated GET /api/health
    ui_analysis = ra.load(lh_root)
    try:
        with ra.RambleUIServer(ui_analysis, host="127.0.0.1", port=0) as srv:
            req = urllib.request.Request(
                f"http://127.0.0.1:{srv.port}/api/health",
                headers={"Authorization": f"Bearer {srv.token}"},
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                health = json.loads(resp.read().decode("utf-8"))
                assert health["status"] == "ok"
                assert health["read_only"] is True
    finally:
        ui_analysis.close()

    # Verify non-loopback bind refusal and --unix-socket smoke check
    ui_cmd(str(lh_root), "--host", "0.0.0.0", "--port", "0", "--smoke-check", fail_on_error=False)
    assert ui_cmd.returncode != 0

    with tempfile.TemporaryDirectory(dir="/tmp", prefix="rmb_") as short_dir:
        sock_path = Path(short_dir) / "ui.sock"
        ui_sock_out = ui_cmd(str(lh_root), "--unix-socket", str(sock_path), "--smoke-check")
        assert "unix://" in ui_sock_out


def test_cli_lazy_imports_and_completion_registration() -> None:
    """v2 CLI modules (including unified `on`) stay lazy and registered in bash completions."""
    v2_cmds = (
        "campaign",
        "diff",
        "on",
        "plugins",
        "relay",
        "ui",
    )
    removed_top_level = ("run", "inspect", "export", "query", "watch")
    all_cmds = set(ramble.cmd.all_commands())
    for old_cmd in removed_top_level:
        assert old_cmd not in all_cmds, f"standalone {old_cmd!r} command must not be top-level"
    for c in v2_cmds:
        assert c in all_cmds, f"Command {c!r} missing from ramble.cmd.all_commands()"

    comp_path = Path(ramble.paths.share_path) / "ramble-completion.bash"
    comp_text = comp_path.read_text(encoding="utf-8")
    for old_cmd in removed_top_level:
        assert f"_ramble_{old_cmd}()" not in comp_text
    for sub in ("clean", "export", "inspect", "query", "watch"):
        assert (
            f"_ramble_workspace_{sub}()" in comp_text
        ), f"Completion function _ramble_workspace_{sub}() missing"
    for c in v2_cmds:
        assert f"_ramble_{c}()" in comp_text, f"Completion function _ramble_{c}() missing"

    # Verify `bin/ramble on --help`, `workspace <subcmd> --help`, and rejection of removed cmds
    on_help = _run_bin_ramble("on", "--help", cwd=Path(ramble.paths.prefix))
    assert on_help.returncode == 0, f"{on_help.stdout}\n{on_help.stderr}"
    assert "--materialize {auto,eager,lazy,ephemeral}" in on_help.stdout
    assert "active-workspace or inline" in on_help.stdout

    ws_insp_help = _run_bin_ramble("workspace", "inspect", "--help", cwd=Path(ramble.paths.prefix))
    assert ws_insp_help.returncode == 0, f"{ws_insp_help.stdout}\n{ws_insp_help.stderr}"
    for flag in (
        "--where",
        "--exclude-where",
        "--filter-tags",
        "--filter-group",
        "--exclude-filter-group",
        "--dry-run",
        "--limit",
        "--materialize",
        "--verify-hashes",
    ):
        assert flag in ws_insp_help.stdout, f"Missing {flag} in workspace inspect --help"

    ws_clean_help = _run_bin_ramble("workspace", "clean", "--help", cwd=Path(ramble.paths.prefix))
    assert ws_clean_help.returncode == 0, f"{ws_clean_help.stdout}\n{ws_clean_help.stderr}"
    assert "--staging" in ws_clean_help.stdout
    assert "--materialized" in ws_clean_help.stdout
    assert "--experiments" in ws_clean_help.stdout
    assert "--all" in ws_clean_help.stdout
    assert "--dry-run" in ws_clean_help.stdout

    ws_exp_help = _run_bin_ramble("workspace", "export", "--help", cwd=Path(ramble.paths.prefix))
    assert ws_exp_help.returncode == 0, f"{ws_exp_help.stdout}\n{ws_exp_help.stderr}"
    assert "--format" in ws_exp_help.stdout

    ws_query_help = _run_bin_ramble("workspace", "query", "--help", cwd=Path(ramble.paths.prefix))
    assert ws_query_help.returncode == 0, f"{ws_query_help.stdout}\n{ws_query_help.stderr}"
    assert "--sql-file" in ws_query_help.stdout

    ws_watch_help = _run_bin_ramble("workspace", "watch", "--help", cwd=Path(ramble.paths.prefix))
    assert ws_watch_help.returncode == 0, f"{ws_watch_help.stdout}\n{ws_watch_help.stderr}"
    assert "--once" in ws_watch_help.stdout

    ws_analyze_help = _run_bin_ramble(
        "workspace", "analyze", "--help", cwd=Path(ramble.paths.prefix)
    )
    assert ws_analyze_help.returncode == 0, f"{ws_analyze_help.stdout}\n{ws_analyze_help.stderr}"
    for flag in (
        "--verify",
        "--verify-format",
        "--verify-output",
        "--strict",
        "--allow-incomplete",
        "--baseline-dir",
        "--no-lakehouse",
        "--no-duckdb",
        "--campaign-id",
    ):
        assert flag in ws_analyze_help.stdout, f"Missing {flag} in workspace analyze --help"

    for old_cmd in removed_top_level:
        bad = _run_bin_ramble(old_cmd, "--help", cwd=Path(ramble.paths.prefix))
        assert bad.returncode != 0, f"Expected non-zero exit for removed `ramble {old_cmd}`"
        assert f"Command {old_cmd} does not exist" in (bad.stdout + bad.stderr)

    # Importing CLI command modules in a fresh process must NOT eagerly import v2 heavy deps
    extra_mods = (
        "ramble.cmd.workspace",
        "ramble.cmd.clean",
        "ramble.cmd.common.analyze_cmd",
        "ramble.cmd.common.export_cmd",
        "ramble.cmd.common.filter_eval",
        "ramble.cmd.common.info_cmd",
        "ramble.cmd.common.inspect_cmd",
        "ramble.cmd.common.query_cmd",
        "ramble.cmd.common.run_resolver",
        "ramble.cmd.common.watch_cmd",
    )
    probe = (
        "import importlib, sys; "
        f"cmds = {v2_cmds!r}; "
        f"extra = {extra_mods!r}; "
        "[importlib.import_module(f'ramble.cmd.{c}') for c in cmds]; "
        "[importlib.import_module(m) for m in extra]; "
        "forbidden = ('duckdb', 'pyarrow', 'scipy', 'ramble.ir', 'ramble.state', "
        "'ramble.lakehouse', 'ramble.campaign', 'ramble.verify', 'ramble.analyze', "
        "'ramble.plugins'); "
        "loaded = [m for m in forbidden if m in sys.modules]; "
        "assert not loaded, f'Eagerly imported: {loaded}'"
    )
    lib_path = Path(ramble.paths.lib_path)
    ext_path = lib_path / "external"
    env = {"PYTHONPATH": f"{lib_path}:{ext_path}"}
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"Lazy import check failed:\n{proc.stderr}\n{proc.stdout}"


def _run_bin_ramble(
    *args: str,
    cwd: Path,
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["RAMBLE_PYTHON"] = sys.executable
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [ramble.paths.ramble_script, *args],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_ramble_on_eager_lazy_ephemeral_and_v1_compat(tmp_path: Path) -> None:
    """Real `bin/ramble on` subprocess E2E for eager, lazy, ephemeral, and classic v1 workspace."""
    # --- 1. Eager mode via real `bin/ramble on` ---
    eager_wd = tmp_path / "eager_wd"
    eager_proc = _run_bin_ramble(
        "on",
        "--materialize",
        "eager",
        "--workdir",
        str(eager_wd),
        "--var",
        "lr=1e-4,3e-4",
        "--",
        "echo",
        "lr={lr}",
        cwd=tmp_path,
    )
    assert eager_proc.returncode == 0, f"{eager_proc.stdout}\n{eager_proc.stderr}"
    assert "materialize=eager" in eager_proc.stdout
    assert "succeeded=2 failed=0" in eager_proc.stdout
    assert "lr=0.0001" in eager_proc.stdout
    assert "lr=0.0003" in eager_proc.stdout

    eager_scripts = sorted((eager_wd / "experiments").rglob("execute_experiment"))
    assert len(eager_scripts) == 2
    eager_irs = sorted((eager_wd / "experiments").rglob("experiment_ir.json"))
    assert len(eager_irs) == 2
    eager_outs = sorted((eager_wd / "experiments").rglob("*.out"))
    assert len(eager_outs) == 2

    eager_lh = eager_wd / ".ramble" / "lakehouse"
    eager_cat = LakehouseCatalog(eager_lh)
    eager_runs = eager_cat.query(
        "SELECT run_id, status, materialize_mode FROM runs ORDER BY run_id"
    )
    assert len(eager_runs) == 2
    assert all(r["status"] == "SUCCEEDED" and r["materialize_mode"] == "eager" for r in eager_runs)

    # Verify `workspace query`, `diff`, and `workspace export` work immediately on the lakehouse
    q_proc = _run_bin_ramble(
        "workspace",
        "query",
        "SELECT run_id, status FROM v_runs_wide ORDER BY run_id",
        "--lakehouse",
        str(eager_lh),
        "--format",
        "json",
        cwd=tmp_path,
    )
    assert q_proc.returncode == 0, q_proc.stderr
    assert len(json.loads(q_proc.stdout)) == 2

    r0_id, r1_id = eager_runs[0]["run_id"], eager_runs[1]["run_id"]
    diff_proc = _run_bin_ramble(
        "diff",
        r0_id,
        r1_id,
        "--lakehouse",
        str(eager_lh),
        "--format",
        "json",
        cwd=tmp_path,
    )
    assert diff_proc.returncode == 0, diff_proc.stderr
    assert json.loads(diff_proc.stdout)["run_a"] == r0_id

    exp_yaml = tmp_path / "eager_repro.yaml"
    exp_proc = _run_bin_ramble(
        "workspace",
        "export",
        r0_id,
        "--lakehouse",
        str(eager_lh),
        "--format",
        "yaml",
        "-o",
        str(exp_yaml),
        cwd=tmp_path,
    )
    assert exp_proc.returncode == 0, exp_proc.stderr
    assert exp_yaml.is_file()

    # --- 2. Lazy mode via real `bin/ramble on` -> `ramble inspect --materialize` ---
    lazy_wd = tmp_path / "lazy_wd"
    lazy_scratch = tmp_path / "lazy_scratch"
    lazy_proc = _run_bin_ramble(
        "on",
        "--materialize",
        "lazy",
        "--workdir",
        str(lazy_wd),
        "--scratch-root",
        str(lazy_scratch),
        "--var",
        "lr=1e-4,3e-4",
        "--",
        "echo",
        "lr={lr}",
        cwd=tmp_path,
    )
    assert lazy_proc.returncode == 0, f"{lazy_proc.stdout}\n{lazy_proc.stderr}"
    assert "materialize=lazy" in lazy_proc.stdout
    assert "succeeded=2 failed=0" in lazy_proc.stdout
    assert not (lazy_wd / "experiments").exists(), "lazy mode must create zero experiments/ dirs"
    assert (lazy_wd / ".ramble" / "cas").is_dir()
    assert (lazy_wd / ".ramble" / "frontiers" / "dispatch_F0.json").is_file()
    # Attempt scratch directories must be cleaned up
    assert list(lazy_scratch.rglob("execute_experiment")) == []

    lazy_lh = lazy_wd / ".ramble" / "lakehouse"
    lazy_cat = LakehouseCatalog(lazy_lh)
    lazy_runs = lazy_cat.query("SELECT run_id, status, materialize_mode FROM runs ORDER BY run_id")
    assert len(lazy_runs) == 2
    assert all(r["status"] == "SUCCEEDED" and r["materialize_mode"] == "lazy" for r in lazy_runs)

    target_lazy_rid = lazy_runs[0]["run_id"]
    recon_dir = tmp_path / "reconstructed_lazy"
    insp_proc = _run_bin_ramble(
        "workspace",
        "inspect",
        target_lazy_rid,
        "--lakehouse",
        str(lazy_lh),
        "--materialize",
        "--dest",
        str(recon_dir),
        "--verify-hashes",
        "--json",
        cwd=tmp_path,
    )
    assert insp_proc.returncode == 0, f"{insp_proc.stdout}\n{insp_proc.stderr}"
    insp_payload = json.loads(insp_proc.stdout)
    assert insp_payload["manifest"]["verified_hashes"]["experiment_ir.json"] is True
    recon_script = (recon_dir / "execute_experiment").read_text(encoding="utf-8")
    recon_ir = load_ir(recon_dir / "experiment_ir.json")
    assert isinstance(recon_ir, ExperimentIR)
    assert recon_script == render_execute_experiment_script(recon_ir, target_dir=recon_dir)

    # --- 3. Ephemeral failure mode via real `bin/ramble on` -> CAS failure bundle ---
    eph_wd = tmp_path / "eph_wd"
    eph_scratch = tmp_path / "eph_scratch"
    eph_proc = _run_bin_ramble(
        "on",
        "--materialize",
        "ephemeral",
        "--workdir",
        str(eph_wd),
        "--scratch-root",
        str(eph_scratch),
        "--",
        "bash",
        "-c",
        "echo fail >&2; exit 1",
        cwd=tmp_path,
    )
    assert eph_proc.returncode == 1, f"{eph_proc.stdout}\n{eph_proc.stderr}"
    assert "materialize=ephemeral" in eph_proc.stdout
    assert "failed=1" in eph_proc.stdout
    assert not (eph_wd / "experiments").exists()
    assert list(eph_scratch.rglob("execute_experiment")) == []

    eph_lh = eph_wd / ".ramble" / "lakehouse"
    eph_cat = LakehouseCatalog(eph_lh)
    eph_runs = eph_cat.query("SELECT run_id, status, materialize_mode FROM runs")
    assert len(eph_runs) == 1
    assert eph_runs[0]["status"] == "FAILED"
    assert eph_runs[0]["materialize_mode"] == "ephemeral"

    eph_arts = eph_cat.query("SELECT artifact_id, name, role, storage_mode FROM artifacts")
    eph_bundles = [a for a in eph_arts if str(a["name"]).endswith(".tar.gz")]
    eph_logs = [a for a in eph_arts if str(a["role"]).lower() == "log"]
    assert len(eph_bundles) == 1
    assert eph_bundles[0]["storage_mode"] == "cas"
    assert any(a["name"] == "stderr.log" and a["storage_mode"] == "cas" for a in eph_logs)

    eph_recon = tmp_path / "reconstructed_eph"
    eph_insp = _run_bin_ramble(
        "workspace",
        "inspect",
        eph_runs[0]["run_id"],
        "--lakehouse",
        str(eph_lh),
        "--materialize",
        "--dest",
        str(eph_recon),
        "--verify-hashes",
        cwd=tmp_path,
    )
    assert eph_insp.returncode == 0, f"{eph_insp.stdout}\n{eph_insp.stderr}"
    tarballs = list((eph_recon / "artifacts").glob("failure_bundle_*.tar.gz"))
    assert len(tarballs) == 1
    with tarfile.open(tarballs[0], "r:gz") as tf:
        names = tf.getnames()
        assert "stderr.log" in names
        stderr_member = tf.extractfile("stderr.log")
        assert stderr_member is not None
        assert "fail" in stderr_member.read().decode("utf-8")

    # --- 4. Classic v1 `ramble on` inside an active v1 workspace still works identically ---
    v1_ws_dir = tmp_path / "classic_v1_ws"
    v1_ws = ramble.workspace.Workspace(str(v1_ws_dir))
    v1_ws.write()
    (v1_ws_dir / "configs" / "ramble.yaml").write_text(
        """
ramble:
  variants:
    package_manager: user-managed
    workflow_manager: user-managed
  variables:
    mpi_command: ""
    batch_submit: "{execute_experiment}"
    processes_per_node: 1
    n_nodes: 1
  applications:
    hostname:
      workloads:
        local:
          experiments:
            v1_smoke: {}
""",
        encoding="utf-8",
    )
    setup_proc = _run_bin_ramble("-D", str(v1_ws_dir), "workspace", "setup", cwd=tmp_path)
    assert setup_proc.returncode == 0, f"{setup_proc.stdout}\n{setup_proc.stderr}"
    v1_on_proc = _run_bin_ramble("-D", str(v1_ws_dir), "on", cwd=tmp_path)
    assert v1_on_proc.returncode == 0, f"{v1_on_proc.stdout}\n{v1_on_proc.stderr}"
    v1_exp_dir = v1_ws_dir / "experiments" / "hostname" / "local" / "v1_smoke"
    assert (v1_exp_dir / "v1_smoke.out").is_file()


def _make_fake_spack_env(tmp_path: Path) -> dict[str, str]:
    """Provide a lightweight offline `spack` prefix on PATH for deterministic bootstrap tests."""
    spack_root = tmp_path / "fake_spack"
    fake_bin = spack_root / "bin"
    fake_bin.mkdir(parents=True, exist_ok=True)
    spack_shim = fake_bin / "spack"
    if not spack_shim.exists():
        spack_shim.write_text("#!/bin/sh\necho '1.2.2'\n", encoding="utf-8")
        spack_shim.chmod(0o755)
    spack_init = spack_root / "lib" / "spack" / "spack" / "__init__.py"
    spack_init.parent.mkdir(parents=True, exist_ok=True)
    if not spack_init.exists():
        spack_init.write_text('spack_version = "1.2.2"\n', encoding="utf-8")
    setup_env = spack_root / "share" / "spack" / "setup-env.sh"
    setup_env.parent.mkdir(parents=True, exist_ok=True)
    if not setup_env.exists():
        setup_env.write_text("#!/bin/sh\n", encoding="utf-8")
    return {"PATH": f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}"}


def test_active_workspace_gromacs_lazy_setup_on_dry_run_and_inspect(tmp_path: Path) -> None:
    """User gromacs repro: bootstrap -> on --materialize lazy --dry-run -> setup -> inspect."""
    ws_dir = tmp_path / "gromacs_ws"
    spack_env = _make_fake_spack_env(tmp_path)
    for cmd in (
        ("workspace", "create", "-d", str(ws_dir)),
        (
            "-D",
            str(ws_dir),
            "workspace",
            "manage",
            "experiments",
            "gromacs",
            "--wf",
            "water_bare",
            "-V",
            "package_manager=spack",
            "-v",
            "n_nodes=1",
            "-v",
            "n_ranks=2",
        ),
        ("-D", str(ws_dir), "workspace", "bootstrap"),
    ):
        proc = _run_bin_ramble(*cmd, cwd=tmp_path, extra_env=spack_env)
        assert proc.returncode == 0, f"{cmd}:\n{proc.stdout}\n{proc.stderr}"

    # Snapshot experiments/ after v1 `workspace bootstrap` (no execute_experiment generated yet)
    exp_tree_after_bootstrap = sorted((ws_dir / "experiments").rglob("*"))
    assert list((ws_dir / "experiments").rglob("execute_experiment")) == []

    # 1. `ramble -D <ws> on --materialize lazy --dry-run` works with ZERO new experiments/ files!
    dry_proc = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "on",
        "--materialize",
        "lazy",
        "--dry-run",
        cwd=tmp_path,
    )
    assert dry_proc.returncode == 0, f"{dry_proc.stdout}\n{dry_proc.stderr}"
    assert "[dry-run]" in dry_proc.stdout
    assert "materialize=lazy" in dry_proc.stdout
    assert "gromacs.water_bare.generated" in dry_proc.stdout
    assert sorted((ws_dir / "experiments").rglob("*")) == exp_tree_after_bootstrap
    assert list((ws_dir / "experiments").rglob("execute_experiment")) == []

    # 2. `ramble -D <ws> workspace setup --materialize lazy` stages CAS + manifest + Lakehouse
    setup_proc = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "workspace",
        "setup",
        "--materialize",
        "lazy",
        cwd=tmp_path,
    )
    assert setup_proc.returncode == 0, f"{setup_proc.stdout}\n{setup_proc.stderr}"
    assert "materialize=lazy" in setup_proc.stdout
    assert sorted((ws_dir / "experiments").rglob("*")) == exp_tree_after_bootstrap
    assert list((ws_dir / "experiments").rglob("execute_experiment")) == []
    assert (ws_dir / ".ramble" / "ir" / "campaign.ir.json").is_file()
    assert (ws_dir / ".ramble" / "cas").is_dir()
    assert (ws_dir / ".ramble" / "frontiers" / "dispatch_F0.json").is_file()

    lh_root = ws_dir / ".ramble" / "lakehouse"
    cat = LakehouseCatalog(lh_root)
    rows = cat.query("SELECT run_id, status, materialize_mode FROM runs")
    assert len(rows) == 1
    assert rows[0]["status"] == "STAGING"
    assert rows[0]["materialize_mode"] == "lazy"
    run_id = rows[0]["run_id"]

    # 3. `ramble -D <ws> workspace inspect <run_id> --materialize --verify-hashes`
    recon_dir = tmp_path / "gromacs_recon"
    insp_proc = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "workspace",
        "inspect",
        run_id,
        "--lakehouse",
        str(lh_root),
        "--materialize",
        "--dest",
        str(recon_dir),
        "--verify-hashes",
        "--json",
        cwd=tmp_path,
    )
    assert insp_proc.returncode == 0, f"{insp_proc.stdout}\n{insp_proc.stderr}"
    payload = json.loads(insp_proc.stdout)
    assert payload["manifest"]["verified_hashes"]["experiment_ir.json"] is True
    recon_ir = load_ir(recon_dir / "experiment_ir.json")
    assert isinstance(recon_ir, ExperimentIR)
    assert (recon_dir / "execute_experiment").read_text(
        encoding="utf-8"
    ) == render_execute_experiment_script(recon_ir, target_dir=recon_dir, workspace_root=ws_dir)


def test_active_workspace_hostname_lazy_setup_on_execute_and_inspect(tmp_path: Path) -> None:
    """Runnable active workspace: workspace setup --materialize lazy -> on -> inspect."""
    ws_dir = tmp_path / "hostname_lazy_ws"
    ws = ramble.workspace.Workspace(str(ws_dir))
    ws.write()
    (ws_dir / "configs" / "ramble.yaml").write_text(
        """
ramble:
  variants:
    package_manager: user-managed
    workflow_manager: user-managed
  variables:
    mpi_command: ""
    batch_submit: "{execute_experiment}"
    processes_per_node: 1
    n_nodes: 1
  applications:
    hostname:
      workloads:
        local:
          experiments:
            lazy_host: {}
""",
        encoding="utf-8",
    )

    # 0. `workspace setup --materialize lazy --dry-run` must not write `.ramble/`
    dry_setup = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "workspace",
        "setup",
        "--materialize",
        "lazy",
        "--dry-run",
        cwd=tmp_path,
    )
    assert dry_setup.returncode == 0, f"{dry_setup.stdout}\n{dry_setup.stderr}"
    assert "[dry-run]" in dry_setup.stdout
    assert "materialize=lazy" in dry_setup.stdout
    assert not (ws_dir / ".ramble").exists()

    # 1. Stage in lazy mode via `workspace setup --materialize lazy`
    setup_proc = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "workspace",
        "setup",
        "--materialize",
        "lazy",
        cwd=tmp_path,
    )
    assert setup_proc.returncode == 0, f"{setup_proc.stdout}\n{setup_proc.stderr}"
    assert list((ws_dir / "experiments").iterdir()) == []

    lh_root = ws_dir / ".ramble" / "lakehouse"
    staged_rows = LakehouseCatalog(lh_root).query("SELECT run_id, status FROM runs")
    assert len(staged_rows) == 1
    assert staged_rows[0]["status"] == "STAGING"
    run_id = staged_rows[0]["run_id"]

    # 2. Run plain `ramble -D <ws> on` with ZERO v2 flags (auto-detects staged lazy campaign!)
    scratch_dir = tmp_path / "hostname_scratch"
    on_proc = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "on",
        cwd=tmp_path,
        extra_env={"RAMBLE_SCRATCH": str(scratch_dir)},
    )
    assert on_proc.returncode == 0, f"{on_proc.stdout}\n{on_proc.stderr}"
    assert "materialize=lazy" in on_proc.stdout
    assert "succeeded=1 failed=0" in on_proc.stdout
    assert list((ws_dir / "experiments").iterdir()) == []
    assert list(scratch_dir.rglob("execute_experiment")) == []

    # Verify same run_id is now deduplicated to SUCCEEDED in Lakehouse
    done_rows = LakehouseCatalog(lh_root).query(
        "SELECT run_id, status, attempts, materialize_mode FROM runs"
    )
    assert len(done_rows) == 1
    assert done_rows[0]["run_id"] == run_id
    assert done_rows[0]["status"] == "SUCCEEDED"
    assert done_rows[0]["attempts"] == 1
    assert done_rows[0]["materialize_mode"] == "lazy"

    # 3. `ramble -D <ws> workspace inspect <run_id> --materialize --verify-hashes` (auto lakehouse)
    recon_dir = tmp_path / "hostname_recon"
    insp_proc = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "workspace",
        "inspect",
        run_id,
        "--materialize",
        "--dest",
        str(recon_dir),
        "--verify-hashes",
        "--json",
        cwd=tmp_path,
    )
    assert insp_proc.returncode == 0, f"{insp_proc.stdout}\n{insp_proc.stderr}"
    payload = json.loads(insp_proc.stdout)
    assert payload["manifest"]["verified_hashes"]["experiment_ir.json"] is True
    recon_ir = load_ir(recon_dir / "experiment_ir.json")
    assert isinstance(recon_ir, ExperimentIR)
    assert (recon_dir / "execute_experiment").read_text(
        encoding="utf-8"
    ) == render_execute_experiment_script(recon_ir, target_dir=recon_dir, workspace_root=ws_dir)

    # 4. Also verify `workspace setup --materialize eager` on a sibling workspace
    eager_ws_dir = tmp_path / "hostname_eager_ws"
    eager_ws = ramble.workspace.Workspace(str(eager_ws_dir))
    eager_ws.write()
    (eager_ws_dir / "configs" / "ramble.yaml").write_text(
        (ws_dir / "configs" / "ramble.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    eager_setup = _run_bin_ramble(
        "-D",
        str(eager_ws_dir),
        "workspace",
        "setup",
        "--materialize",
        "eager",
        cwd=tmp_path,
    )
    assert eager_setup.returncode == 0, f"{eager_setup.stdout}\n{eager_setup.stderr}"
    assert "materialize=eager" in eager_setup.stdout
    assert len(list((eager_ws_dir / "experiments").rglob("execute_experiment"))) == 1


def test_lazy_gromacs_zero_experiments_inventory_and_archive_roundtrip(tmp_path: Path) -> None:
    """Full lazy lifecycle: create -> manage -> bootstrap -> setup -> inspect -> archive."""
    from ramble.util import hashing as ramble_hashing

    ws_dir = tmp_path / "gromacs_lazy_zero_ws"
    spack_env = _make_fake_spack_env(tmp_path)
    for cmd in (
        ("workspace", "create", "-d", str(ws_dir), "--materialize", "lazy"),
        (
            "-D",
            str(ws_dir),
            "workspace",
            "manage",
            "experiments",
            "gromacs",
            "--wf",
            "water_bare",
            "-V",
            "package_manager=spack",
            "-v",
            "n_nodes=1",
            "-v",
            "n_ranks=2",
        ),
        ("-D", str(ws_dir), "workspace", "bootstrap"),
    ):
        proc = _run_bin_ramble(*cmd, cwd=tmp_path, extra_env=spack_env)
        assert proc.returncode == 0, f"{cmd}:\n{proc.stdout}\n{proc.stderr}"

    # 1. Zero `experiments/` dir / zero `ramble_app_inventory.json` under `experiments/`!
    assert not (ws_dir / "experiments").exists()
    inv_index_path = ws_dir / ".ramble" / "inventory_index.json"
    assert inv_index_path.is_file()
    assert (ws_dir / ".ramble" / "cas").is_dir()

    inv_index = json.loads(inv_index_path.read_text(encoding="utf-8"))
    exp_entry = inv_index["experiments"]["gromacs.water_bare.generated"]
    assert len(exp_entry["experiment_hash"]) == 64
    assert len(exp_entry["cas_digest"]) == 64

    # 2. `workspace setup --materialize lazy` stages IR/CAS/frontiers/lakehouse with 0 experiments/
    setup_proc = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "workspace",
        "setup",
        "--materialize",
        "lazy",
        cwd=tmp_path,
    )
    assert setup_proc.returncode == 0, f"{setup_proc.stdout}\n{setup_proc.stderr}"
    assert not (ws_dir / "experiments").exists()
    assert (ws_dir / ".ramble" / "ir" / "campaign.ir.json").is_file()
    assert (ws_dir / ".ramble" / "frontiers" / "dispatch_F0.json").is_file()

    lh_root = ws_dir / ".ramble" / "lakehouse"
    rows = LakehouseCatalog(lh_root).query("SELECT run_id, campaign_id FROM runs")
    assert len(rows) == 1
    run_id = rows[0]["run_id"]
    campaign_id = rows[0]["campaign_id"]
    assert re.fullmatch(r"gromacs\.water_bare\.generated-[0-9a-f]{8}", run_id), run_id

    # 3. `ramble workspace inspect` works by unambiguous experiment_name AND by run_id
    recon_dir = tmp_path / "gromacs_lazy_recon"
    insp_proc = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "workspace",
        "inspect",
        "gromacs.water_bare.generated",
        "--materialize",
        "--dest",
        str(recon_dir),
        "--verify-hashes",
        "--json",
        cwd=tmp_path,
    )
    assert insp_proc.returncode == 0, f"{insp_proc.stdout}\n{insp_proc.stderr}"
    payload = json.loads(insp_proc.stdout)
    assert payload["manifest"]["run_id"] == run_id
    assert payload["manifest"]["verified_hashes"]["experiment_ir.json"] is True
    assert payload["manifest"]["verified_hashes"]["ramble_app_inventory.json"] is True
    assert "ramble_app_inventory.json" in payload["manifest"]["hydrated_files"]
    hydrated_inv_path = recon_dir / "ramble_app_inventory.json"
    assert hydrated_inv_path.is_file()
    hydrated_inv = json.loads(hydrated_inv_path.read_text(encoding="utf-8"))
    assert ramble_hashing.hash_json(hydrated_inv) == exp_entry["experiment_hash"]

    # 4. Seed external reference artifact, symlink, transient files, and secrets before archiving
    external_blob = tmp_path / "external_multi_tb_dataset.bin"
    external_marker = "EXTERNAL_REFERENCE_DO_NOT_COPY_MARKER_987654"
    external_blob.write_text(external_marker, encoding="utf-8")

    reg = HybridArtifactRegistry(cas_root=ws_dir / ".ramble" / "cas")
    ref_rec = reg.register_reference(
        str(external_blob),
        campaign_id=campaign_id,
        run_id=run_id,
        attempt=0,
        role=ArtifactRole.CHECKPOINT,
        name=external_blob.name,
    )
    LakehouseWriter(lh_root).append_rows("artifacts", [ref_rec.to_lakehouse_row()])

    state_dir = ws_dir / ".ramble" / "state"
    (state_dir / "leases").mkdir(parents=True, exist_ok=True)
    (state_dir / "leases" / "controller.json").write_text('{"lease": 1}', encoding="utf-8")
    (state_dir / "state.lock").write_text("locked", encoding="utf-8")
    (state_dir / "partial.tmp").write_text("tmp", encoding="utf-8")
    (state_dir / "events.jsonl").write_text('{"seq": 1}\n', encoding="utf-8")
    (state_dir / "secrets").mkdir(parents=True, exist_ok=True)
    (state_dir / "secrets" / "token.txt").write_text("SECRET_TOKEN", encoding="utf-8")
    (state_dir / "creds.secret").write_text("SECRET_KEY", encoding="utf-8")
    os.symlink(external_blob, ws_dir / ".ramble" / "cas" / "external_ref_link")
    # Also seed a dangling symlink in bootstrapped_utilities to test `_copy_tree` resilience
    util_dir = ws_dir / "shared" / "bootstrapped_utilities" / "spack"
    util_dir.mkdir(parents=True, exist_ok=True)
    os.symlink(tmp_path / "nonexistent_target", util_dir / "dangling.svg")

    # 5. `ramble -D <ws> workspace archive` archives `.ramble/` cleanly with 0 experiments/ stubs
    arch_proc = _run_bin_ramble(
        "-D", str(ws_dir), "workspace", "archive", cwd=tmp_path, extra_env=spack_env
    )
    assert arch_proc.returncode == 0, f"{arch_proc.stdout}\n{arch_proc.stderr}"
    assert not (ws_dir / "experiments").exists()

    archive_root = (ws_dir / "archive" / "archive.latest").resolve()
    assert archive_root.is_dir()
    assert not (archive_root / "experiments").exists()

    arch_ramble = archive_root / ".ramble"
    assert (arch_ramble / "ir" / "campaign.ir.json").is_file()
    assert (arch_ramble / "frontiers" / "dispatch_F0.json").is_file()
    assert (arch_ramble / "lakehouse").is_dir()
    assert (arch_ramble / "cas").is_dir()
    assert (arch_ramble / "inventory_index.json").is_file()
    assert (arch_ramble / "state" / "events.jsonl").is_file()

    # Transient locks/leases/tmp, secrets (by default), and external symlinks/refs excluded
    assert not (arch_ramble / "state" / "leases").exists()
    assert not (arch_ramble / "state" / "state.lock").exists()
    assert not (arch_ramble / "state" / "partial.tmp").exists()
    assert not (arch_ramble / "state" / "secrets").exists()
    assert not (arch_ramble / "state" / "creds.secret").exists()
    assert not (arch_ramble / "cas" / "external_ref_link").exists()
    for p in archive_root.rglob("*"):
        if p.is_file() and p.name == external_blob.name:
            raise AssertionError(f"External reference file was copied into archive: {p}")

    # 6. `ramble workspace inspect` works directly from the archive without original workspace!
    arch_recon_dir = tmp_path / "gromacs_archive_recon"
    arch_insp = _run_bin_ramble(
        "workspace",
        "inspect",
        run_id,
        "--lakehouse",
        str(arch_ramble / "lakehouse"),
        "--materialize",
        "--dest",
        str(arch_recon_dir),
        "--verify-hashes",
        "--json",
        cwd=tmp_path,
    )
    assert arch_insp.returncode == 0, f"{arch_insp.stdout}\n{arch_insp.stderr}"
    arch_payload = json.loads(arch_insp.stdout)
    assert arch_payload["manifest"]["verified_hashes"]["experiment_ir.json"] is True
    assert arch_payload["manifest"]["verified_hashes"]["ramble_app_inventory.json"] is True
    assert (arch_recon_dir / "execute_experiment").is_file()
    assert (arch_recon_dir / "ramble_app_inventory.json").is_file()

    # 6b. Inspecting archive without `--dest` uses `.ramble/inspected/` (NOT archive/experiments/)
    arch_default_insp = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "workspace",
        "inspect",
        run_id,
        "--lakehouse",
        str(arch_ramble / "lakehouse"),
        "--materialize",
        "--verify-hashes",
        "--json",
        cwd=tmp_path,
    )
    assert (
        arch_default_insp.returncode == 0
    ), f"{arch_default_insp.stdout}\n{arch_default_insp.stderr}"
    arch_default_dir = Path(json.loads(arch_default_insp.stdout)["materialized_dir"]).resolve()
    assert arch_default_dir.parent == (arch_ramble / "inspected").resolve()
    assert not (archive_root / "experiments").exists()
    assert not (ws_dir / "experiments").exists()

    # 7. `workspace archive --include-secrets` includes secret files under `.ramble/`
    arch_sec = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "workspace",
        "archive",
        "--include-secrets",
        "--prefix",
        "with-secrets",
        cwd=tmp_path,
        extra_env=spack_env,
    )
    assert arch_sec.returncode == 0, f"{arch_sec.stdout}\n{arch_sec.stderr}"
    sec_root = (ws_dir / "archive" / "archive.latest").resolve()
    assert (sec_root / ".ramble" / "state" / "secrets" / "token.txt").is_file()
    assert (sec_root / ".ramble" / "state" / "creds.secret").is_file()

    # 8. `ramble -D <ws> workspace inspect <exp_name> --materialize` (NO `--dest`) defaults to
    #    `<ws>/experiments/<app>/<workload>/<exp_leaf>/`!
    default_mat = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "workspace",
        "inspect",
        "gromacs.water_bare.generated",
        "--materialize",
        "--verify-hashes",
        "--json",
        cwd=tmp_path,
    )
    assert default_mat.returncode == 0, f"{default_mat.stdout}\n{default_mat.stderr}"
    default_payload = json.loads(default_mat.stdout)
    expected_exp_dir = (ws_dir / "experiments" / "gromacs" / "water_bare" / "generated").resolve()
    assert Path(default_payload["materialized_dir"]).resolve() == expected_exp_dir
    for fname in (
        "execute_experiment",
        "experiment_ir.json",
        "ramble_app_inventory.json",
        "RECONSTRUCTED_MANIFEST.json",
    ):
        assert (expected_exp_dir / fname).is_file(), f"Missing {fname} in {expected_exp_dir}"
    assert default_payload["manifest"]["verified_hashes"]["experiment_ir.json"] is True
    assert default_payload["manifest"]["verified_hashes"]["ramble_app_inventory.json"] is True


def test_lazy_inventory_hash_parity_drift_and_compact_workspace_hash(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """Lazy Catalog/CAS inventory matches eager experiment_hash/workspace_hash & detects drift."""
    import ramble.filters
    import ramble.pipeline

    ws_yaml = """
ramble:
  variants:
    package_manager: user-managed
    workflow_manager: user-managed
  variables:
    mpi_command: ""
    batch_submit: "{execute_experiment}"
    processes_per_node: 1
    n_nodes: 1
  applications:
    hostname:
      workloads:
        local:
          experiments:
            parity_exp:
              variables:
                custom_tag: "v1"
"""
    eager_ws = tmp_path / "eager_parity_ws"
    lazy_ws = tmp_path / "lazy_parity_ws"
    for d in (eager_ws, lazy_ws):
        w = ramble.workspace.Workspace(str(d))
        w.write()
        (d / "configs" / "ramble.yaml").write_text(ws_yaml, encoding="utf-8")

    # Eager bootstrap writes experiments/.../ramble_inventory.json
    e_proc = _run_bin_ramble("-D", str(eager_ws), "workspace", "bootstrap", cwd=tmp_path)
    assert e_proc.returncode == 0, f"{e_proc.stdout}\n{e_proc.stderr}"
    eager_inv = (
        eager_ws
        / "experiments"
        / "hostname"
        / "local"
        / "parity_exp"
        / ramble.workspace.INVENTORY_FILE_NAME
    )
    assert eager_inv.is_file()

    # Lazy bootstrap (`--materialize lazy`) writes .ramble/inventory_index.json + .ramble/cas/
    l_proc = _run_bin_ramble(
        "-D",
        str(lazy_ws),
        "workspace",
        "bootstrap",
        "--materialize",
        "lazy",
        cwd=tmp_path,
    )
    assert l_proc.returncode == 0, f"{l_proc.stdout}\n{l_proc.stderr}"
    assert list((lazy_ws / "experiments").iterdir()) == []
    assert (lazy_ws / ".ramble" / "inventory_index.json").is_file()

    # Exact byte-identical experiment_hash and workspace_hash!
    hash_fname = ramble.workspace.Workspace.hash_file_name
    inv_fname = ramble.workspace.Workspace.inventory_file_name
    eager_ws_hash = (eager_ws / hash_fname).read_text(encoding="utf-8").strip()
    lazy_ws_hash = (lazy_ws / hash_fname).read_text(encoding="utf-8").strip()
    assert lazy_ws_hash == eager_ws_hash

    eager_ws_inv = json.loads((eager_ws / inv_fname).read_text(encoding="utf-8"))
    lazy_idx = json.loads(
        (lazy_ws / ".ramble" / "inventory_index.json").read_text(encoding="utf-8")
    )
    assert (
        lazy_idx["experiments"]["hostname.local.parity_exp"]["experiment_hash"]
        == eager_ws_inv["experiments"][0]["digest"]
    )

    # Drift detection in lazy mode fails cleanly without --overwrite-inventories
    (lazy_ws / "configs" / "ramble.yaml").write_text(
        ws_yaml.replace('custom_tag: "v1"', 'custom_tag: "v2"'),
        encoding="utf-8",
    )
    drift_proc = _run_bin_ramble("-D", str(lazy_ws), "workspace", "bootstrap", cwd=tmp_path)
    assert drift_proc.returncode != 0
    assert "Mismatch on experiment hash" in (drift_proc.stdout + drift_proc.stderr)

    # Global --overwrite-inventories cleanly updates the Catalog/CAS inventory
    ow_proc = _run_bin_ramble(
        "--overwrite-inventories",
        "-D",
        str(lazy_ws),
        "workspace",
        "bootstrap",
        cwd=tmp_path,
    )
    assert ow_proc.returncode == 0, f"{ow_proc.stdout}\n{ow_proc.stderr}"
    assert list((lazy_ws / "experiments").iterdir()) == []
    updated_idx = json.loads(
        (lazy_ws / ".ramble" / "inventory_index.json").read_text(encoding="utf-8")
    )
    assert (
        updated_idx["experiments"]["hostname.local.parity_exp"]["experiment_hash"]
        != lazy_idx["experiments"]["hostname.local.parity_exp"]["experiment_hash"]
    )

    # Compact `ramble_inventory.json` mode for huge lazy workspaces preserves identical hash
    with ramble.workspace.Workspace(str(lazy_ws)) as ws_full:
        full_pipe = ramble.pipeline.BootstrapPipeline(ws_full, ramble.filters.Filters())
        full_pipe.force_inventory = True
        full_pipe._construct_experiment_hashes()
        full_pipe._construct_workspace_hash()
        full_hash_after_v2 = ws_full.workspace_hash

    monkeypatch.setattr(ramble.pipeline.Pipeline, "_COMPACT_LAZY_INVENTORY_THRESHOLD", 0)
    with ramble.workspace.Workspace(str(lazy_ws)) as ws_obj:
        pipe = ramble.pipeline.BootstrapPipeline(ws_obj, ramble.filters.Filters())
        pipe.force_inventory = True
        pipe._construct_experiment_hashes()
        pipe._construct_workspace_hash()
        assert ws_obj.workspace_hash == full_hash_after_v2

        compact_doc = json.loads((lazy_ws / inv_fname).read_text(encoding="utf-8"))
        assert len(compact_doc["experiments"]) == 1
        assert "contents" not in compact_doc["experiments"][0]
        assert len(compact_doc["experiments"][0]["cas_digest"]) == 64

        # Re-reading compact ramble_inventory.json preserves exact same workspace_hash
        pipe2 = ramble.pipeline.BootstrapPipeline(ws_obj, ramble.filters.Filters())
        pipe2.force_inventory = False
        pipe2._construct_workspace_hash()
        assert ws_obj.workspace_hash == full_hash_after_v2


def test_readable_run_ids_and_cli_target_resolution(tmp_path: Path) -> None:
    """Readable `<slug>-<8hex>` run_ids + inspect/export/diff name & prefix resolution."""
    from ramble.ir.validate import RUN_ID_RE

    ws_dir = tmp_path / "readable_ids_ws"
    ws = ramble.workspace.Workspace(str(ws_dir))
    ws.write()
    (ws_dir / "configs" / "ramble.yaml").write_text(
        """
ramble:
  config:
    materialize: lazy
  variants:
    package_manager: user-managed
    workflow_manager: user-managed
  variables:
    mpi_command: ""
    batch_submit: "{execute_experiment}"
    processes_per_node: 1
    n_nodes: 1
  applications:
    hostname:
      workloads:
        local:
          experiments:
            alpha:
              variables:
                tag: "a"
            beta:
              variables:
                tag: "b"
""",
        encoding="utf-8",
    )

    setup_proc = _run_bin_ramble("-D", str(ws_dir), "workspace", "setup", cwd=tmp_path)
    assert setup_proc.returncode == 0, f"{setup_proc.stdout}\n{setup_proc.stderr}"

    scratch_dir = tmp_path / "readable_scratch"
    on_proc = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "on",
        cwd=tmp_path,
        extra_env={"RAMBLE_SCRATCH": str(scratch_dir)},
    )
    assert on_proc.returncode == 0, f"{on_proc.stdout}\n{on_proc.stderr}"

    lh_root = ws_dir / ".ramble" / "lakehouse"
    rows = LakehouseCatalog(lh_root).query(
        "SELECT run_id, experiment_name, campaign_id FROM runs ORDER BY experiment_name ASC"
    )
    assert len(rows) == 2
    by_name = {r["experiment_name"]: r["run_id"] for r in rows}
    alpha_id = by_name["hostname.local.alpha"]
    beta_id = by_name["hostname.local.beta"]

    assert re.fullmatch(r"hostname\.local\.alpha-[0-9a-f]{8}", alpha_id), alpha_id
    assert re.fullmatch(r"hostname\.local\.beta-[0-9a-f]{8}", beta_id), beta_id
    assert RUN_ID_RE.match(alpha_id)
    assert RUN_ID_RE.match(beta_id)

    # 1. `ramble workspace inspect` resolves full run_id, experiment_name, and unique prefix
    for target in (alpha_id, "hostname.local.alpha", "hostname.local.a"):
        proc = _run_bin_ramble(
            "-D", str(ws_dir), "workspace", "inspect", target, "--json", cwd=tmp_path
        )
        assert proc.returncode == 0, f"{target}: {proc.stdout}\n{proc.stderr}"
        assert json.loads(proc.stdout)["run"]["run_id"] == alpha_id

    # Materialize by experiment_name directly (no -<8hex> needed)
    mat_dir = tmp_path / "alpha_mat"
    mat_proc = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "workspace",
        "inspect",
        "hostname.local.alpha",
        "--materialize",
        "--dest",
        str(mat_dir),
        "--verify-hashes",
        "--json",
        cwd=tmp_path,
    )
    assert mat_proc.returncode == 0, f"{mat_proc.stdout}\n{mat_proc.stderr}"
    assert json.loads(mat_proc.stdout)["manifest"]["run_id"] == alpha_id
    assert (mat_dir / "execute_experiment").is_file()

    # 2. `ramble workspace export` resolves unambiguous experiment_name and unique prefix
    exp_by_name = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "workspace",
        "export",
        "hostname.local.alpha",
        "--format",
        "ir",
        cwd=tmp_path,
    )
    assert exp_by_name.returncode == 0, f"{exp_by_name.stdout}\n{exp_by_name.stderr}"
    assert json.loads(exp_by_name.stdout)["run_id"] == alpha_id

    exp_by_prefix = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "workspace",
        "export",
        "hostname.local.b",
        "--format",
        "ir",
        cwd=tmp_path,
    )
    assert exp_by_prefix.returncode == 0, f"{exp_by_prefix.stdout}\n{exp_by_prefix.stderr}"
    assert json.loads(exp_by_prefix.stdout)["run_id"] == beta_id

    # 3. `ramble diff` resolves unambiguous experiment_names and unique prefixes
    diff_by_name = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "diff",
        "hostname.local.alpha",
        "hostname.local.beta",
        "--format",
        "json",
        cwd=tmp_path,
    )
    assert diff_by_name.returncode == 0, f"{diff_by_name.stdout}\n{diff_by_name.stderr}"
    diff_doc = json.loads(diff_by_name.stdout)
    assert diff_doc["run_a"] == alpha_id
    assert diff_doc["run_b"] == beta_id

    diff_by_prefix = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "diff",
        "hostname.local.a",
        "hostname.local.b",
        "--format",
        "json",
        cwd=tmp_path,
    )
    assert diff_by_prefix.returncode == 0, f"{diff_by_prefix.stdout}\n{diff_by_prefix.stderr}"
    diff_doc2 = json.loads(diff_by_prefix.stdout)
    assert diff_doc2["run_a"] == alpha_id
    assert diff_doc2["run_b"] == beta_id

    # 4. Ambiguous prefix prints both candidate run_ids cleanly and exits non-zero
    for cli_args in (
        ("-D", str(ws_dir), "workspace", "inspect", "hostname.local."),
        ("-D", str(ws_dir), "workspace", "export", "hostname.local."),
        ("-D", str(ws_dir), "diff", "hostname.local.", "hostname.local.beta"),
    ):
        amb = _run_bin_ramble(*cli_args, cwd=tmp_path)
        assert amb.returncode != 0
        combined = amb.stdout + amb.stderr
        assert "Ambiguous" in combined
        assert alpha_id in combined
        assert beta_id in combined

    # 5. Active-campaign default scoping + `--all-campaigns` ambiguity across two campaigns
    setup2 = _run_bin_ramble("-D", str(ws_dir), "workspace", "setup", cwd=tmp_path)
    assert setup2.returncode == 0, f"{setup2.stdout}\n{setup2.stderr}"
    alpha_rows = LakehouseCatalog(lh_root).query(
        "SELECT run_id, campaign_id FROM runs WHERE experiment_name = 'hostname.local.alpha' "
        "ORDER BY run_id"
    )
    assert len(alpha_rows) == 2
    alpha_ids = [r["run_id"] for r in alpha_rows]
    assert alpha_ids[0] != alpha_ids[1]
    active_cid = json.loads(
        (ws_dir / ".ramble" / "ir" / "campaign.ir.json").read_text(encoding="utf-8")
    )["campaign_id"]
    active_alpha_id = next(r["run_id"] for r in alpha_rows if r["campaign_id"] == active_cid)
    older_alpha_id = next(r["run_id"] for r in alpha_rows if r["campaign_id"] != active_cid)

    # Default (active-campaign scoped) resolves active campaign unambiguously without hash suffix
    active_ok = _run_bin_ramble(
        "-D", str(ws_dir), "workspace", "inspect", "hostname.local.alpha", "--json", cwd=tmp_path
    )
    assert active_ok.returncode == 0, f"{active_ok.stdout}\n{active_ok.stderr}"
    assert json.loads(active_ok.stdout)["run"]["run_id"] == active_alpha_id

    # `--all-campaigns` exposes ambiguity across both campaigns and lists both run_ids
    amb_name = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "workspace",
        "inspect",
        "hostname.local.alpha",
        "--all-campaigns",
        cwd=tmp_path,
    )
    assert amb_name.returncode != 0
    amb_out = amb_name.stdout + amb_name.stderr
    assert "Ambiguous experiment name" in amb_out
    assert alpha_ids[0] in amb_out
    assert alpha_ids[1] in amb_out

    # Exact historical run_id (from executed non-CANCELED campaign) still resolves unambiguously
    exact_ok = _run_bin_ramble(
        "-D", str(ws_dir), "workspace", "inspect", older_alpha_id, "--json", cwd=tmp_path
    )
    assert exact_ok.returncode == 0, f"{exact_ok.stdout}\n{exact_ok.stderr}"
    assert json.loads(exact_ok.stdout)["run"]["run_id"] == older_alpha_id


def test_gromacs_range_matrix_repeats_expansion_and_materialized_script(tmp_path: Path) -> None:
    """User gromacs range()/matrix/repeats/env_vars expansion + lazy materialize script check."""
    ws_dir = tmp_path / "gromacs_range_ws"
    spack_env = _make_fake_spack_env(tmp_path)

    create_proc = _run_bin_ramble(
        "workspace", "create", "-d", str(ws_dir), "--materialize", "lazy", cwd=tmp_path
    )
    assert create_proc.returncode == 0, f"{create_proc.stdout}\n{create_proc.stderr}"

    (ws_dir / "configs" / "ramble.yaml").write_text(
        """
ramble:
  env_vars:
    set:
      OMP_NUM_THREADS: '{n_threads}'
  variants:
    package_manager: user-managed
    workflow_manager: user-managed
  variables:
    mpi_command: "mpirun -n {n_ranks}"
    batch_submit: "{execute_experiment}"
    processes_per_node: 1
  config:
    materialize: lazy
    n_repeats: 2
  applications:
    gromacs:
      workloads:
        water_bare:
          experiments:
            tests-{n_nodes}-{processes_per_node}:
              variables:
                gromacs_path: "/not/a/path"
                n_nodes: [1, 2]
                n_ranks: '{processes_per_node}*{n_nodes}'
                processes_per_node: 'range(1, 5)'
              matrix:
              - n_nodes
              - processes_per_node
  software:
    packages: {}
    environments: {}
""",
        encoding="utf-8",
    )

    # 1. Batched lazy `workspace bootstrap` + `workspace setup --materialize lazy`
    boot_proc = _run_bin_ramble(
        "-D", str(ws_dir), "workspace", "bootstrap", cwd=tmp_path, extra_env=spack_env
    )
    assert boot_proc.returncode == 0, f"{boot_proc.stdout}\n{boot_proc.stderr}"
    assert not (ws_dir / "experiments").exists()
    inv_index = json.loads(
        (ws_dir / ".ramble" / "inventory_index.json").read_text(encoding="utf-8")
    )
    assert len(inv_index["experiments"]) == 16

    setup_proc = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "workspace",
        "setup",
        "--materialize",
        "lazy",
        cwd=tmp_path,
        extra_env=spack_env,
    )
    assert setup_proc.returncode == 0, f"{setup_proc.stdout}\n{setup_proc.stderr}"
    assert "experiments=16" in setup_proc.stdout
    assert not (ws_dir / "experiments").exists()

    lh_root = ws_dir / ".ramble" / "lakehouse"
    rows = LakehouseCatalog(lh_root).query(
        "SELECT run_id, experiment_name, params FROM runs ORDER BY experiment_name ASC"
    )
    assert len(rows) == 16
    exp_names = {r["experiment_name"] for r in rows}
    assert "gromacs.water_bare.tests-2-4.1" in exp_names
    assert all("range(" not in name for name in exp_names)

    # 2. `ramble -D <ws> workspace inspect gromacs.water_bare.tests-2-4.1 --materialize`
    #    (NO `--lakehouse`, NO `--dest`) materializes into
    #    `<ws>/experiments/gromacs/water_bare/tests-2-4.1`
    insp_proc = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "workspace",
        "inspect",
        "gromacs.water_bare.tests-2-4.1",
        "--materialize",
        "--verify-hashes",
        "--json",
        cwd=tmp_path,
        extra_env=spack_env,
    )
    assert insp_proc.returncode == 0, f"{insp_proc.stdout}\n{insp_proc.stderr}"
    payload = json.loads(insp_proc.stdout)
    expected_dir = (ws_dir / "experiments" / "gromacs" / "water_bare" / "tests-2-4.1").resolve()
    assert Path(payload["materialized_dir"]).resolve() == expected_dir
    assert payload["manifest"]["verified_hashes"]["experiment_ir.json"] is True
    assert payload["manifest"]["verified_hashes"]["ramble_app_inventory.json"] is True

    script_text = (expected_dir / "execute_experiment").read_text(encoding="utf-8")
    assert "RAMBLE_PARAM_N_NODES=2" in script_text
    assert "RAMBLE_PARAM_PROCESSES_PER_NODE=4" in script_text
    assert "range(1, 5)" not in script_text
    assert "export OMP_NUM_THREADS=1" in script_text
    assert "gmx" in script_text and "--version" in script_text
    assert "grompp" in script_text
    assert "mdrun" in script_text

    forbidden_tokens = (
        "{gmx}",
        "{grompp}",
        "{mdrun}",
        "{type}",
        "{dlb}",
        "{nsteps}",
        "{input_path}",
        "{notunepme}",
        "{verbose}",
        "{resetstep}",
        "{additional_args}",
        "{n_threads}",
        "{experiment_run_dir}",
        "{log_file}",
    )
    for tok in forbidden_tokens:
        assert tok not in script_text, f"Unexpanded token {tok!r} in:\n{script_text}"

    # 3. Verify concise stdout truncation (>20 experiments prints first 10 + `... and N more`)
    large_ws = tmp_path / "gromacs_large_summary_ws"
    large_create = _run_bin_ramble(
        "workspace", "create", "-d", str(large_ws), "--materialize", "lazy", cwd=tmp_path
    )
    assert large_create.returncode == 0
    (large_ws / "configs" / "ramble.yaml").write_text(
        (ws_dir / "configs" / "ramble.yaml")
        .read_text(encoding="utf-8")
        .replace("n_repeats: 2", "n_repeats: 3"),
        encoding="utf-8",
    )
    large_dry = _run_bin_ramble(
        "-D",
        str(large_ws),
        "workspace",
        "setup",
        "--materialize",
        "lazy",
        "--dry-run",
        cwd=tmp_path,
        extra_env=spack_env,
    )
    assert large_dry.returncode == 0, f"{large_dry.stdout}\n{large_dry.stderr}"
    assert "experiments=24" in large_dry.stdout
    assert "... and 14 more" in large_dry.stdout


def test_superseded_staging_retirement_scoping_and_clean_staging(tmp_path: Path) -> None:
    """Re-setup retires prior STAGING, scopes inspect/export/diff/watch, and prunes cleanly."""
    ws_dir = tmp_path / "staging_retire_ws"
    create_proc = _run_bin_ramble(
        "workspace", "create", "-d", str(ws_dir), "--materialize", "lazy", cwd=tmp_path
    )
    assert create_proc.returncode == 0, f"{create_proc.stdout}\n{create_proc.stderr}"

    def _write_cfg(tag_val: str) -> None:
        (ws_dir / "configs" / "ramble.yaml").write_text(
            f"""
ramble:
  config:
    materialize: lazy
  variants:
    package_manager: user-managed
    workflow_manager: user-managed
  variables:
    mpi_command: ""
    batch_submit: "{{execute_experiment}}"
    processes_per_node: 1
    n_nodes: 1
  applications:
    hostname:
      workloads:
        local:
          experiments:
            my_exp:
              variables:
                rev_tag: "{tag_val}"
""",
            encoding="utf-8",
        )

    def _current_cid() -> str:
        return str(
            json.loads(
                (ws_dir / ".ramble" / "ir" / "campaign.ir.json").read_text(encoding="utf-8")
            )["campaign_id"]
        )

    lh_root = ws_dir / ".ramble" / "lakehouse"
    scratch_dir = tmp_path / "retire_scratch"

    # 0. Executed campaign (SUCCEEDED) must NEVER be retired or pruned!
    _write_cfg("executed_v0")
    s0 = _run_bin_ramble("-D", str(ws_dir), "workspace", "setup", cwd=tmp_path)
    assert s0.returncode == 0, f"{s0.stdout}\n{s0.stderr}"
    cid0 = _current_cid()
    on0 = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "on",
        cwd=tmp_path,
        extra_env={"RAMBLE_SCRATCH": str(scratch_dir)},
    )
    assert on0.returncode == 0, f"{on0.stdout}\n{on0.stderr}"
    rid0 = LakehouseCatalog(lh_root).query(
        "SELECT run_id FROM runs WHERE campaign_id = ?", (cid0,)
    )[0]["run_id"]

    # 1. Setup 1 (un-executed STAGING)
    _write_cfg("staging_v1")
    s1 = _run_bin_ramble("-D", str(ws_dir), "workspace", "setup", cwd=tmp_path)
    assert s1.returncode == 0, f"{s1.stdout}\n{s1.stderr}"
    cid1 = _current_cid()
    assert cid1 != cid0
    rid1 = LakehouseCatalog(lh_root).query(
        "SELECT run_id FROM runs WHERE campaign_id = ?", (cid1,)
    )[0]["run_id"]

    # 2. Setup 2 (after editing ramble.yaml) automatically retires Setup 1 as CANCELED!
    _write_cfg("staging_v2")
    s2 = _run_bin_ramble("-D", str(ws_dir), "workspace", "setup", cwd=tmp_path)
    assert s2.returncode == 0, f"{s2.stdout}\n{s2.stderr}"
    assert "retired" in s2.stdout.lower()
    assert cid1 in s2.stdout
    cid2 = _current_cid()
    assert cid2 not in (cid0, cid1)
    rid2 = LakehouseCatalog(lh_root).query(
        "SELECT run_id FROM runs WHERE campaign_id = ?", (cid2,)
    )[0]["run_id"]

    # `v_active_runs` excludes retired cid1 while keeping cid0 (SUCCEEDED) and cid2 (STAGING)
    active_rows = LakehouseCatalog(lh_root).query(
        "SELECT campaign_id, run_id, status FROM v_active_runs"
    )
    active_cids = {r["campaign_id"] for r in active_rows}
    assert cid0 in active_cids
    assert cid2 in active_cids
    assert cid1 not in active_cids

    # 3. `ramble -D <ws> workspace inspect <exp_name> --materialize` (no --lakehouse / --dest)
    #    unambiguously resolves Setup 2 into `<ws>/experiments/hostname/local/my_exp`
    insp2 = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "workspace",
        "inspect",
        "hostname.local.my_exp",
        "--materialize",
        "--verify-hashes",
        "--json",
        cwd=tmp_path,
    )
    assert insp2.returncode == 0, f"{insp2.stdout}\n{insp2.stderr}"
    insp2_payload = json.loads(insp2.stdout)
    assert insp2_payload["manifest"]["run_id"] == rid2
    expected_mat_dir = (ws_dir / "experiments" / "hostname" / "local" / "my_exp").resolve()
    assert Path(insp2_payload["materialized_dir"]).resolve() == expected_mat_dir
    recon_ir2 = load_ir(expected_mat_dir / "experiment_ir.json")
    assert isinstance(recon_ir2, ExperimentIR)
    assert recon_ir2.workload.variables.get("rev_tag") == "staging_v2"

    # Retired cid1 run is hidden by default, but reachable with `--all-campaigns`
    insp1_default = _run_bin_ramble(
        "-D", str(ws_dir), "workspace", "inspect", rid1, "--json", cwd=tmp_path
    )
    assert insp1_default.returncode != 0
    insp1_all = _run_bin_ramble(
        "-D", str(ws_dir), "workspace", "inspect", rid1, "--all-campaigns", "--json", cwd=tmp_path
    )
    assert insp1_all.returncode == 0, f"{insp1_all.stdout}\n{insp1_all.stderr}"
    assert json.loads(insp1_all.stdout)["run"]["status"] == "CANCELED"

    # Active-workspace default `--lakehouse`: `workspace query`, `diff`, `workspace export`,
    # `workspace watch`, `ui`, `campaign status`, and `campaign verify` work without `--lakehouse`!
    q_proc = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "workspace",
        "query",
        "SELECT run_id, status FROM v_active_runs ORDER BY run_id",
        "--format",
        "json",
        cwd=tmp_path,
    )
    assert q_proc.returncode == 0, f"{q_proc.stdout}\n{q_proc.stderr}"
    q_rows = json.loads(q_proc.stdout)
    q_rids = {r["run_id"] for r in q_rows}
    assert rid0 in q_rids
    assert rid2 in q_rids
    assert rid1 not in q_rids

    exp_active = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "workspace",
        "export",
        "hostname.local.my_exp",
        "--format",
        "ir",
        cwd=tmp_path,
    )
    assert exp_active.returncode == 0, f"{exp_active.stdout}\n{exp_active.stderr}"
    assert json.loads(exp_active.stdout)["run_id"] == rid2

    exp_hist = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "workspace",
        "export",
        rid1,
        "--all-campaigns",
        "--format",
        "ir",
        cwd=tmp_path,
    )
    assert exp_hist.returncode == 0, f"{exp_hist.stdout}\n{exp_hist.stderr}"
    assert json.loads(exp_hist.stdout)["run_id"] == rid1

    diff_proc = _run_bin_ramble(
        "-D", str(ws_dir), "diff", "hostname.local.my_exp", rid0, "--format", "json", cwd=tmp_path
    )
    assert diff_proc.returncode == 0, f"{diff_proc.stdout}\n{diff_proc.stderr}"
    diff_doc = json.loads(diff_proc.stdout)
    assert diff_doc["run_a"] == rid2
    assert diff_doc["run_b"] == rid0

    watch_proc = _run_bin_ramble(
        "-D", str(ws_dir), "workspace", "watch", "--once", "--plain", cwd=tmp_path
    )
    assert watch_proc.returncode == 0, f"{watch_proc.stdout}\n{watch_proc.stderr}"
    assert cid2[:12] in watch_proc.stdout
    assert "runs:1" in watch_proc.stdout

    ui_proc = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "ui",
        "--host",
        "127.0.0.1",
        "--port",
        "0",
        "--smoke-check",
        cwd=tmp_path,
    )
    assert ui_proc.returncode == 0, f"{ui_proc.stdout}\n{ui_proc.stderr}"
    assert "http://127.0.0.1:" in ui_proc.stdout

    camp_status = _run_bin_ramble("-D", str(ws_dir), "campaign", "status", "--json", cwd=tmp_path)
    assert camp_status.returncode == 0, f"{camp_status.stdout}\n{camp_status.stderr}"
    assert json.loads(camp_status.stdout)["campaign_id"] == cid2

    # `campaign verify` resolves active workspace lakehouse + active cid2 (STAGING -> exit 1)
    camp_verify = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "campaign",
        "verify",
        "--allow-incomplete",
        "--format",
        "json",
        cwd=tmp_path,
    )
    assert camp_verify.returncode == 1, f"{camp_verify.stdout}\n{camp_verify.stderr}"
    assert json.loads(camp_verify.stdout)["campaign_id"] == cid2

    # 4. `ramble -D <ws> workspace clean --dry-run` & live `workspace clean` (NO `--lakehouse`)
    runs_table_dir = lh_root / "tables" / "v2" / "runs"
    clean_dry = _run_bin_ramble(
        "-D", str(ws_dir), "workspace", "clean", "--dry-run", "--json", cwd=tmp_path
    )
    assert clean_dry.returncode == 0, f"{clean_dry.stdout}\n{clean_dry.stderr}"
    clean_dry_doc = json.loads(clean_dry.stdout)
    assert cid1 in clean_dry_doc["pruned_campaigns"]
    assert clean_dry_doc["dry_run"] is True
    assert (runs_table_dir / f"campaign_id={cid1}").is_dir()

    clean_live = _run_bin_ramble("-D", str(ws_dir), "workspace", "clean", cwd=tmp_path)
    assert clean_live.returncode == 0, f"{clean_live.stdout}\n{clean_live.stderr}"
    assert cid1 in clean_live.stdout
    assert not (runs_table_dir / f"campaign_id={cid1}").exists()
    assert (runs_table_dir / f"campaign_id={cid2}").is_dir()
    assert (runs_table_dir / f"campaign_id={cid0}").is_dir()

    # 5. `workspace setup --materialize lazy --clean-staging` retires & prunes Setup 2 in one shot
    #    while preserving executed Campaign 0 intact!
    _write_cfg("staging_v3")
    s3 = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "workspace",
        "setup",
        "--materialize",
        "lazy",
        "--clean-staging",
        cwd=tmp_path,
    )
    assert s3.returncode == 0, f"{s3.stdout}\n{s3.stderr}"
    cid3 = _current_cid()
    assert "pruned" in s3.stdout.lower()
    assert "workspace inspect" in s3.stdout
    assert not (runs_table_dir / f"campaign_id={cid2}").exists()
    assert (runs_table_dir / f"campaign_id={cid3}").is_dir()
    assert (runs_table_dir / f"campaign_id={cid0}").is_dir()

    # Executed Campaign 0 is still intact and inspectable!
    insp0 = _run_bin_ramble(
        "-D", str(ws_dir), "workspace", "inspect", rid0, "--json", cwd=tmp_path
    )
    assert insp0.returncode == 0, f"{insp0.stdout}\n{insp0.stderr}"
    assert json.loads(insp0.stdout)["run"]["status"] == "SUCCEEDED"
    # Setup 3 with --clean-staging ALSO pruned Setup 2's stale reconstructed directory!
    assert not expected_mat_dir.exists()
    assert not (ws_dir / "experiments").exists()


def test_workspace_clean_modes_materialized_experiments_and_all(tmp_path: Path) -> None:
    """Verify `workspace clean` default/stale, --materialized, --experiments, and --all modes."""
    ws_dir = tmp_path / "clean_modes_ws"
    create_proc = _run_bin_ramble(
        "workspace", "create", "-d", str(ws_dir), "--materialize", "lazy", cwd=tmp_path
    )
    assert create_proc.returncode == 0, f"{create_proc.stdout}\n{create_proc.stderr}"

    def _write_cfg(tag_val: str) -> None:
        (ws_dir / "configs" / "ramble.yaml").write_text(
            f"""
ramble:
  config:
    materialize: lazy
  variants:
    package_manager: user-managed
    workflow_manager: user-managed
  variables:
    mpi_command: ""
    batch_submit: "{{execute_experiment}}"
    processes_per_node: 1
    n_nodes: 1
  applications:
    hostname:
      workloads:
        local:
          experiments:
            demo:
              variables:
                rev_tag: "{tag_val}"
""",
            encoding="utf-8",
        )

    def _current_cid() -> str:
        return str(
            json.loads(
                (ws_dir / ".ramble" / "ir" / "campaign.ir.json").read_text(encoding="utf-8")
            )["campaign_id"]
        )

    lh_root = ws_dir / ".ramble" / "lakehouse"
    runs_table_dir = lh_root / "tables" / "v2" / "runs"
    scratch_dir = tmp_path / "clean_modes_scratch"

    # Seed sentinel preserved workspace dirs (inputs/, software/, archive/)
    inputs_marker = ws_dir / "inputs" / "keep.txt"
    inputs_marker.parent.mkdir(parents=True, exist_ok=True)
    inputs_marker.write_text("keep-input", encoding="utf-8")
    software_marker = ws_dir / "software" / "keep.txt"
    software_marker.parent.mkdir(parents=True, exist_ok=True)
    software_marker.write_text("keep-software", encoding="utf-8")
    archive_marker = ws_dir / "archive" / "keep.txt"
    archive_marker.parent.mkdir(parents=True, exist_ok=True)
    archive_marker.write_text("keep-archive", encoding="utf-8")

    # 1. Run and succeed campaign 0 (must ALWAYS remain in lakehouse)
    _write_cfg("exec_v0")
    assert _run_bin_ramble("-D", str(ws_dir), "workspace", "setup", cwd=tmp_path).returncode == 0
    cid0 = _current_cid()
    on0 = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "on",
        cwd=tmp_path,
        extra_env={"RAMBLE_SCRATCH": str(scratch_dir)},
    )
    assert on0.returncode == 0, f"{on0.stdout}\n{on0.stderr}"

    # 2. Stage campaign 1 (un-executed) and materialize it into BOTH experiments/ and
    #    .ramble/inspected/ so both stale paths exist once superseded.
    _write_cfg("stage_v1")
    assert _run_bin_ramble("-D", str(ws_dir), "workspace", "setup", cwd=tmp_path).returncode == 0
    cid1 = _current_cid()
    stale_exp_dir = ws_dir / "experiments" / "hostname" / "local" / "stale_v1"
    m1 = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "workspace",
        "inspect",
        "hostname.local.demo",
        "--materialize",
        "--dest",
        str(stale_exp_dir),
        cwd=tmp_path,
    )
    assert m1.returncode == 0, f"{m1.stdout}\n{m1.stderr}"
    assert (stale_exp_dir / "RECONSTRUCTED_MANIFEST.json").is_file()

    stale_insp_dir = ws_dir / ".ramble" / "inspected" / "stale_v1_run"
    m1_insp = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "workspace",
        "inspect",
        "hostname.local.demo",
        "--materialize",
        "--dest",
        str(stale_insp_dir),
        cwd=tmp_path,
    )
    assert m1_insp.returncode == 0, f"{m1_insp.stdout}\n{m1_insp.stderr}"

    # Also seed an already-orphaned dir whose campaign_id does not exist anywhere in lakehouse
    orphan_dir = ws_dir / "experiments" / "hostname" / "local" / "orphan_dir"
    orphan_dir.mkdir(parents=True, exist_ok=True)
    (orphan_dir / "RECONSTRUCTED_MANIFEST.json").write_text(
        json.dumps({"campaign_id": "00000000-0000-7000-8000-000000000000", "run_id": "old-1"}),
        encoding="utf-8",
    )

    # 3. Stage campaign 2 (active) -> retires campaign 1!
    _write_cfg("stage_v2")
    assert _run_bin_ramble("-D", str(ws_dir), "workspace", "setup", cwd=tmp_path).returncode == 0
    cid2 = _current_cid()

    # Dry-run default `workspace clean` reports BOTH cid1 AND the stale/orphan dirs without delete
    dry_default = _run_bin_ramble(
        "-D", str(ws_dir), "workspace", "clean", "--dry-run", "--json", cwd=tmp_path
    )
    assert dry_default.returncode == 0, f"{dry_default.stdout}\n{dry_default.stderr}"
    dry_doc = json.loads(dry_default.stdout)
    assert cid1 in dry_doc["pruned_campaigns"]
    assert dry_doc["dry_run"] is True
    assert dry_doc["removed_dir_count"] == 3
    removed_set = {Path(p).resolve() for p in dry_doc["removed_dirs"]}
    assert stale_exp_dir.resolve() in removed_set
    assert stale_insp_dir.resolve() in removed_set
    assert orphan_dir.resolve() in removed_set
    assert stale_exp_dir.is_dir() and stale_insp_dir.is_dir() and orphan_dir.is_dir()

    # Live default `workspace clean` removes cid1, all 3 stale/orphan dirs, AND empty parents!
    live_default = _run_bin_ramble("-D", str(ws_dir), "workspace", "clean", cwd=tmp_path)
    assert live_default.returncode == 0, f"{live_default.stdout}\n{live_default.stderr}"
    assert cid1 in live_default.stdout
    assert str(stale_exp_dir.resolve()) in live_default.stdout
    assert not (runs_table_dir / f"campaign_id={cid1}").exists()
    assert not stale_exp_dir.exists()
    assert not stale_insp_dir.exists()
    assert not orphan_dir.exists()
    assert not (ws_dir / "experiments").exists()
    assert not (ws_dir / ".ramble" / "inspected").exists()

    # 4. Materialize active cid2 AND create an un-manifested eager dir under experiments/
    mat_active = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "workspace",
        "inspect",
        "hostname.local.demo",
        "--materialize",
        cwd=tmp_path,
    )
    assert mat_active.returncode == 0, f"{mat_active.stdout}\n{mat_active.stderr}"
    active_exp_dir = ws_dir / "experiments" / "hostname" / "local" / "demo"
    assert (active_exp_dir / "RECONSTRUCTED_MANIFEST.json").is_file()

    eager_dir = ws_dir / "experiments" / "custom_eager" / "run1"
    eager_dir.mkdir(parents=True, exist_ok=True)
    (eager_dir / "notes.txt").write_text("hand-crafted eager run", encoding="utf-8")

    # Running plain `workspace clean` now should keep active reconstructed dir AND print tip!
    noop_clean = _run_bin_ramble("-D", str(ws_dir), "workspace", "clean", cwd=tmp_path)
    assert noop_clean.returncode == 0, f"{noop_clean.stdout}\n{noop_clean.stderr}"
    assert active_exp_dir.is_dir()
    assert "--materialized" in noop_clean.stdout
    assert "--experiments" in noop_clean.stdout

    # `--materialized` removes active reconstructed dir while preserving eager non-manifest dir!
    clean_mat = _run_bin_ramble(
        "-D", str(ws_dir), "workspace", "clean", "--materialized", "--json", cwd=tmp_path
    )
    assert clean_mat.returncode == 0, f"{clean_mat.stdout}\n{clean_mat.stderr}"
    mat_doc = json.loads(clean_mat.stdout)
    assert active_exp_dir.resolve() in {Path(p).resolve() for p in mat_doc["removed_dirs"]}
    assert not active_exp_dir.exists()
    assert (eager_dir / "notes.txt").is_file()

    # External symlink inside `experiments/` must NEVER delete the external target!
    ext_target_dir = tmp_path / "external_keep_dir"
    ext_target_dir.mkdir()
    ext_marker = ext_target_dir / "do_not_delete.txt"
    ext_marker.write_text("safe", encoding="utf-8")
    os.symlink(ext_target_dir, ws_dir / "experiments" / "ext_link")

    # `--experiments` wipes all of `experiments/` (including eager dir) while sparing ext target
    clean_exp = _run_bin_ramble(
        "-D", str(ws_dir), "workspace", "clean", "--experiments", cwd=tmp_path
    )
    assert clean_exp.returncode == 0, f"{clean_exp.stdout}\n{clean_exp.stderr}"
    assert not (ws_dir / "experiments").exists()
    assert ext_marker.is_file()

    # 5. `--all` removes superseded staging, active materialized dirs, AND eager experiments/
    #    while preserving configs/, .ramble/ir/, active & executed campaigns, inputs/software.
    _write_cfg("stage_v3")
    assert _run_bin_ramble("-D", str(ws_dir), "workspace", "setup", cwd=tmp_path).returncode == 0
    cid3 = _current_cid()
    assert (
        _run_bin_ramble(
            "-D",
            str(ws_dir),
            "workspace",
            "inspect",
            "hostname.local.demo",
            "--materialize",
            cwd=tmp_path,
        ).returncode
        == 0
    )
    insp_active = ws_dir / ".ramble" / "inspected" / "active_check"
    assert (
        _run_bin_ramble(
            "-D",
            str(ws_dir),
            "workspace",
            "inspect",
            "hostname.local.demo",
            "--materialize",
            "--dest",
            str(insp_active),
            cwd=tmp_path,
        ).returncode
        == 0
    )
    eager2 = ws_dir / "experiments" / "eager2"
    eager2.mkdir(parents=True, exist_ok=True)
    (eager2 / "f.txt").write_text("x", encoding="utf-8")

    clean_all = _run_bin_ramble(
        "-D", str(ws_dir), "workspace", "clean", "--all", "--json", cwd=tmp_path
    )
    assert clean_all.returncode == 0, f"{clean_all.stdout}\n{clean_all.stderr}"
    all_doc = json.loads(clean_all.stdout)
    assert cid2 in all_doc["pruned_campaigns"]
    assert all_doc["removed_dir_count"] >= 3
    assert not (runs_table_dir / f"campaign_id={cid2}").exists()
    assert not (ws_dir / "experiments").exists()
    assert not (ws_dir / ".ramble" / "inspected").exists()
    # Critical workspace state MUST remain intact!
    assert (ws_dir / "configs" / "ramble.yaml").is_file()
    assert (ws_dir / ".ramble" / "ir" / "campaign.ir.json").is_file()
    assert (runs_table_dir / f"campaign_id={cid3}").is_dir()
    assert (runs_table_dir / f"campaign_id={cid0}").is_dir()
    assert inputs_marker.is_file()
    assert software_marker.is_file()
    assert archive_marker.is_file()


def test_workspace_inspect_where_filters_and_multi_materialize(tmp_path: Path) -> None:
    """Selective `workspace inspect` via `--where`, `--exclude-where`, tags, groups, and limit."""
    ws_dir = tmp_path / "inspect_where_ws"
    spack_env = _make_fake_spack_env(tmp_path)

    create_proc = _run_bin_ramble(
        "workspace", "create", "-d", str(ws_dir), "--materialize", "lazy", cwd=tmp_path
    )
    assert create_proc.returncode == 0, f"{create_proc.stdout}\n{create_proc.stderr}"

    (ws_dir / "configs" / "ramble.yaml").write_text(
        """
ramble:
  env_vars:
    set:
      OMP_NUM_THREADS: '{n_threads}'
  variants:
    package_manager: user-managed
    workflow_manager: user-managed
  variables:
    mpi_command: "mpirun -n {n_ranks}"
    batch_submit: "{execute_experiment}"
    processes_per_node: 1
    custom_cohort: "default_cohort"
  config:
    materialize: lazy
    n_repeats: 2
  filter_groups:
    two_node_small:
      where:
      - "{n_nodes} == 2"
      - "{processes_per_node} <= 2"
    exclude_ppn1:
      where:
      - "{processes_per_node} == 1"
  applications:
    gromacs:
      workloads:
        water_bare:
          experiments:
            tests-{n_nodes}-{processes_per_node}:
              tags:
              - scaling
              variables:
                gromacs_path: "/not/a/path"
                custom_cohort: "matrix_alpha"
                n_nodes: [1, 2]
                n_ranks: '{processes_per_node}*{n_nodes}'
                processes_per_node: 'range(1, 5)'
              matrix:
              - n_nodes
              - processes_per_node
            smoke_single:
              tags:
              - smoke
              - fast
              variables:
                gromacs_path: "/not/a/path"
                custom_cohort: "smoke_beta"
                n_nodes: 4
                processes_per_node: 2
                n_ranks: 8
  software:
    packages: {}
    environments: {}
""",
        encoding="utf-8",
    )

    boot1 = _run_bin_ramble(
        "-D", str(ws_dir), "workspace", "bootstrap", cwd=tmp_path, extra_env=spack_env
    )
    assert boot1.returncode == 0, f"{boot1.stdout}\n{boot1.stderr}"

    setup1 = _run_bin_ramble(
        "-D", str(ws_dir), "workspace", "setup", cwd=tmp_path, extra_env=spack_env
    )
    assert setup1.returncode == 0, f"{setup1.stdout}\n{setup1.stderr}"
    assert not (ws_dir / "experiments").exists()

    # Missing both target and any filter fails cleanly with usage guidance
    no_args = _run_bin_ramble("-D", str(ws_dir), "workspace", "inspect", cwd=tmp_path)
    assert no_args.returncode != 0
    assert "--where" in (no_args.stdout + no_args.stderr)

    # 1. Metadata-only `--where` (both `{var}` and bare identifier syntax, plus `--json`)
    w_meta = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "workspace",
        "inspect",
        "--where",
        "{n_nodes} == 2 and {processes_per_node} <= 2",
        "--json",
        cwd=tmp_path,
    )
    assert w_meta.returncode == 0, f"{w_meta.stdout}\n{w_meta.stderr}"
    meta_doc = json.loads(w_meta.stdout)
    assert meta_doc["total_matched"] == 4
    assert meta_doc["matched_count"] == 4
    assert meta_doc["materialize"] is False
    expected_leafs = {
        "tests-2-1.1",
        "tests-2-1.2",
        "tests-2-2.1",
        "tests-2-2.2",
    }
    assert {r["experiment_name"] for r in meta_doc["runs"]} == expected_leafs
    assert not (ws_dir / "experiments").exists()

    # Bare identifier syntax without `{...}` yields identical matches
    bare_meta = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "workspace",
        "inspect",
        "--where",
        "n_nodes == 2 and processes_per_node <= 2 and status == 'STAGING'",
        "--json",
        cwd=tmp_path,
    )
    assert bare_meta.returncode == 0, f"{bare_meta.stdout}\n{bare_meta.stderr}"
    assert {r["experiment_name"] for r in json.loads(bare_meta.stdout)["runs"]} == expected_leafs

    # 2. `--where ... --materialize --dry-run` creates ZERO experiment directories
    dry_mat = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "workspace",
        "inspect",
        "--where",
        "{n_nodes} == 2 and {processes_per_node} <= 2",
        "--materialize",
        "--dry-run",
        "--json",
        cwd=tmp_path,
    )
    assert dry_mat.returncode == 0, f"{dry_mat.stdout}\n{dry_mat.stderr}"
    dry_doc = json.loads(dry_mat.stdout)
    assert dry_doc["dry_run"] is True
    assert dry_doc["matched_count"] == 4
    assert len(dry_doc["materialized_dirs"]) == 4
    assert not (ws_dir / "experiments").exists()

    # 3. Live `--where ... --materialize --verify-hashes` materializes ONLY matched 4 runs!
    live_mat = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "workspace",
        "inspect",
        "--where",
        "{n_nodes} == 2 and {processes_per_node} <= 2",
        "--materialize",
        "--verify-hashes",
        "--json",
        cwd=tmp_path,
    )
    assert live_mat.returncode == 0, f"{live_mat.stdout}\n{live_mat.stderr}"
    live_doc = json.loads(live_mat.stdout)
    assert live_doc["dry_run"] is False
    assert live_doc["matched_count"] == 4
    base_exp_dir = ws_dir / "experiments" / "gromacs" / "water_bare"
    actual_leafs = {p.name for p in base_exp_dir.iterdir() if p.is_dir()}
    assert actual_leafs == expected_leafs
    for leaf in expected_leafs:
        ldir = base_exp_dir / leaf
        assert (ldir / "execute_experiment").is_file()
        assert (ldir / "experiment_ir.json").is_file()
        assert (ldir / "RECONSTRUCTED_MANIFEST.json").is_file()
        manifest = json.loads((ldir / "RECONSTRUCTED_MANIFEST.json").read_text(encoding="utf-8"))
        assert manifest["verified_hashes"]["experiment_ir.json"] is True
        assert manifest["verified_hashes"]["ramble_app_inventory.json"] is True

    # 4. `--exclude-where` (exclusion overrides inclusion)
    excl_proc = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "workspace",
        "inspect",
        "--where",
        "{n_nodes} == 2 and {processes_per_node} <= 2",
        "--exclude-where",
        "{repeat_index} == 2",
        "--json",
        cwd=tmp_path,
    )
    assert excl_proc.returncode == 0, f"{excl_proc.stdout}\n{excl_proc.stderr}"
    assert {r["experiment_name"] for r in json.loads(excl_proc.stdout)["runs"]} == {
        "tests-2-1.1",
        "tests-2-2.1",
    }

    # 5. `{experiment_name}` (unquoted + quoted), `{experiment_namespace}`, string method
    for expr in (
        "{experiment_name} == 'tests-2-1.1'",
        "'{experiment_name}' == 'tests-2-1.1'",
        "{experiment_namespace} == 'gromacs.water_bare.tests-2-1.1'",
        "'tests-2-1.1' in {experiment_name}",
        "{experiment_name}.startswith('tests-2-1.1')",
    ):
        p = _run_bin_ramble(
            "-D", str(ws_dir), "workspace", "inspect", "--where", expr, "--json", cwd=tmp_path
        )
        assert p.returncode == 0, f"{expr}: {p.stdout}\n{p.stderr}"
        names = [r["experiment_name"] for r in json.loads(p.stdout)["runs"]]
        assert names == ["tests-2-1.1"], f"{expr} -> {names}"

    # 6. `{n_ranks} == 8` (matches matrix tests-2-4.{1,2} AND single smoke_single.{1,2}!)
    ranks_proc = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "workspace",
        "inspect",
        "--where",
        "{n_ranks} == 8",
        "--json",
        cwd=tmp_path,
    )
    assert ranks_proc.returncode == 0, f"{ranks_proc.stdout}\n{ranks_proc.stderr}"
    assert {r["experiment_name"] for r in json.loads(ranks_proc.stdout)["runs"]} == {
        "tests-2-4.1",
        "tests-2-4.2",
        "smoke_single.1",
        "smoke_single.2",
    }

    # 7. Lazy CAS ExperimentIR variable lookup (custom_cohort NOT in `runs.params`!)
    cas_var_proc = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "workspace",
        "inspect",
        "--where",
        "{custom_cohort} == 'smoke_beta'",
        "--json",
        cwd=tmp_path,
    )
    assert cas_var_proc.returncode == 0, f"{cas_var_proc.stdout}\n{cas_var_proc.stderr}"
    assert {r["experiment_name"] for r in json.loads(cas_var_proc.stdout)["runs"]} == {
        "smoke_single.1",
        "smoke_single.2",
    }

    # 8. `--filter-tags` (AND semantics: must contain ALL specified tags)
    tag_proc = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "workspace",
        "inspect",
        "--filter-tags",
        "smoke",
        "fast",
        "--json",
        cwd=tmp_path,
    )
    assert tag_proc.returncode == 0, f"{tag_proc.stdout}\n{tag_proc.stderr}"
    assert {r["experiment_name"] for r in json.loads(tag_proc.stdout)["runs"]} == {
        "smoke_single.1",
        "smoke_single.2",
    }

    # 9. `--filter-group` & `--exclude-filter-group` read workspace `filter_groups` config
    fg_proc = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "workspace",
        "inspect",
        "--fg",
        "two_node_small",
        "--efg",
        "exclude_ppn1",
        "--json",
        cwd=tmp_path,
    )
    assert fg_proc.returncode == 0, f"{fg_proc.stdout}\n{fg_proc.stderr}"
    assert {r["experiment_name"] for r in json.loads(fg_proc.stdout)["runs"]} == {
        "tests-2-2.1",
        "tests-2-2.2",
    }

    # 10. Combined `target` prefix + `--where`
    combo_proc = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "workspace",
        "inspect",
        "gromacs.water_bare.tests-2-",
        "--where",
        "{repeat_index} == 1",
        "--json",
        cwd=tmp_path,
    )
    assert combo_proc.returncode == 0, f"{combo_proc.stdout}\n{combo_proc.stderr}"
    assert {r["experiment_name"] for r in json.loads(combo_proc.stdout)["runs"]} == {
        "tests-2-1.1",
        "tests-2-2.1",
        "tests-2-3.1",
        "tests-2-4.1",
    }

    # 11. `--limit` caps matched output & materialization while recording total_matched
    lim_dest = tmp_path / "limited_dest"
    lim_proc = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "workspace",
        "inspect",
        "--where",
        "{n_nodes} == 2",
        "--limit",
        "2",
        "--materialize",
        "--dest",
        str(lim_dest),
        "--json",
        cwd=tmp_path,
    )
    assert lim_proc.returncode == 0, f"{lim_proc.stdout}\n{lim_proc.stderr}"
    lim_doc = json.loads(lim_proc.stdout)
    assert lim_doc["total_matched"] == 8
    assert lim_doc["matched_count"] == 2
    assert len(set(lim_doc["materialized_dirs"])) == 2
    for d in lim_doc["materialized_dirs"]:
        dp = Path(d)
        assert dp.is_dir() and lim_dest.resolve() in dp.parents
        assert (dp / "execute_experiment").is_file()

    # 12. Duplicate experiment names under `--all-campaigns` into `--dest` NEVER collide!
    setup2 = _run_bin_ramble(
        "-D", str(ws_dir), "workspace", "setup", cwd=tmp_path, extra_env=spack_env
    )
    assert setup2.returncode == 0, f"{setup2.stdout}\n{setup2.stderr}"
    dup_dest = tmp_path / "all_camps_dest"
    dup_proc = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "workspace",
        "inspect",
        "--all-campaigns",
        "--where",
        "{experiment_name} == 'tests-2-1.1'",
        "--materialize",
        "--dest",
        str(dup_dest),
        "--json",
        cwd=tmp_path,
    )
    assert dup_proc.returncode == 0, f"{dup_proc.stdout}\n{dup_proc.stderr}"
    dup_doc = json.loads(dup_proc.stdout)
    assert dup_doc["matched_count"] == 2
    assert len(set(dup_doc["materialized_dirs"])) == 2
    for d in dup_doc["materialized_dirs"]:
        assert (Path(d) / "execute_experiment").is_file()

    # 13. Zero matches exits cleanly with status 0
    zero_text = _run_bin_ramble(
        "-D", str(ws_dir), "workspace", "inspect", "--where", "{n_nodes} == 999", cwd=tmp_path
    )
    assert zero_text.returncode == 0, f"{zero_text.stdout}\n{zero_text.stderr}"
    assert "No matching runs found." in zero_text.stdout
    zero_json = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "workspace",
        "inspect",
        "--where",
        "{n_nodes} == 999",
        "--json",
        cwd=tmp_path,
    )
    assert zero_json.returncode == 0
    z_doc = json.loads(zero_json.stdout)
    assert z_doc["matched_count"] == 0 and z_doc["runs"] == []

    # 14. Unsafe expressions rejected cleanly by AST validator
    for bad_expr in (
        "__import__('os').system('echo pwn')",
        "{experiment_name}.__class__",
        "open('/etc/passwd')",
    ):
        bad = _run_bin_ramble(
            "-D", str(ws_dir), "workspace", "inspect", "--where", bad_expr, cwd=tmp_path
        )
        assert bad.returncode != 0, f"Unsafe expr unexpectedly succeeded: {bad_expr!r}"

    # 15. Backwards-compatible single-run JSON shape preserved (`{"run": ...}`)
    single = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "workspace",
        "inspect",
        "gromacs.water_bare.tests-2-1.1",
        "--json",
        cwd=tmp_path,
    )
    assert single.returncode == 0, f"{single.stdout}\n{single.stderr}"
    single_doc = json.loads(single.stdout)
    assert {"run", "attempts", "metrics_summary", "artifacts", "assertions"}.issubset(
        single_doc.keys()
    )


def test_ramble_on_lazy_where_subset_execution_logs_and_foms(tmp_path: Path) -> None:
    """`ramble on --where` executes only matched runs, persists CAS logs/FOMs, preserves IR."""
    ws_dir = tmp_path / "on_where_lazy_ws"
    scratch_dir = tmp_path / "on_where_scratch"
    create_proc = _run_bin_ramble(
        "workspace", "create", "-d", str(ws_dir), "--materialize", "lazy", cwd=tmp_path
    )
    assert create_proc.returncode == 0, f"{create_proc.stdout}\n{create_proc.stderr}"

    (ws_dir / "configs" / "ramble.yaml").write_text(
        """
ramble:
  config:
    materialize: lazy
  variants:
    package_manager: user-managed
    workflow_manager: user-managed
  variables:
    mpi_command: ""
    batch_submit: "{execute_experiment}"
    processes_per_node: 1
    n_nodes: 1
  applications:
    hostname:
      workloads:
        local:
          experiments:
            host_n{n_nodes}_p{processes_per_node}:
              variables:
                n_nodes: [1, 2]
                processes_per_node: [1, 2]
              matrix:
              - n_nodes
              - processes_per_node
""",
        encoding="utf-8",
    )

    setup_proc = _run_bin_ramble("-D", str(ws_dir), "workspace", "setup", cwd=tmp_path)
    assert setup_proc.returncode == 0, f"{setup_proc.stdout}\n{setup_proc.stderr}"
    assert not (ws_dir / "experiments").exists()

    ir_path = ws_dir / ".ramble" / "ir" / "campaign.ir.json"
    orig_ir = json.loads(ir_path.read_text(encoding="utf-8"))
    cid = orig_ir["campaign_id"]
    assert len(orig_ir["experiments"]) == 4

    # 1. Zero-match filter exits 0 without executing or mutating anything
    zero_on = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "on",
        "--where",
        "{n_nodes} == 99",
        cwd=tmp_path,
        extra_env={"RAMBLE_SCRATCH": str(scratch_dir)},
    )
    assert zero_on.returncode == 0, f"{zero_on.stdout}\n{zero_on.stderr}"
    assert "0 of 4 experiments matched filters" in zero_on.stdout

    # 2. `--dry-run` with `--where` previews ONLY the 2 matched runs
    dry_on = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "on",
        "--where",
        "{n_nodes} == 1",
        "--dry-run",
        cwd=tmp_path,
    )
    assert dry_on.returncode == 0, f"{dry_on.stdout}\n{dry_on.stderr}"
    assert "matched 2 of 4 experiments" in dry_on.stdout
    assert "host_n1_p1" in dry_on.stdout
    assert "host_n1_p2" in dry_on.stdout
    assert "host_n2_p1" not in dry_on.stdout

    # 3. Live `on --where "{n_nodes} == 1"` runs ONLY matched 2 runs
    live_on = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "on",
        "--where",
        "{n_nodes} == 1",
        cwd=tmp_path,
        extra_env={"RAMBLE_SCRATCH": str(scratch_dir)},
    )
    assert live_on.returncode == 0, f"{live_on.stdout}\n{live_on.stderr}"
    assert "selected=2/4" in live_on.stdout
    assert "succeeded=2 failed=0" in live_on.stdout
    assert not (ws_dir / "experiments").exists()

    # Full 4-experiment CampaignIR is preserved on disk
    after_ir = json.loads(ir_path.read_text(encoding="utf-8"))
    assert after_ir["campaign_id"] == cid
    assert len(after_ir["experiments"]) == 4

    lh_root = ws_dir / ".ramble" / "lakehouse"
    cat = LakehouseCatalog(lh_root)
    runs = cat.query(
        "SELECT run_id, experiment_name, status, attempts FROM runs WHERE campaign_id = ?",
        (cid,),
    )
    by_name = {r["experiment_name"]: r for r in runs}
    assert len(by_name) == 4
    assert by_name["hostname.local.host_n1_p1"]["status"] == "SUCCEEDED"
    assert by_name["hostname.local.host_n1_p2"]["status"] == "SUCCEEDED"
    assert by_name["hostname.local.host_n2_p1"]["status"] == "STAGING"
    assert by_name["hostname.local.host_n2_p2"]["status"] == "STAGING"

    # Campaign status is RUNNING while unselected runs remain STAGING
    camp_rows = cat.query("SELECT status FROM campaigns WHERE campaign_id = ?", (cid,))
    assert camp_rows[-1]["status"] == "RUNNING"

    # CAS `stdout.log` artifacts AND Lakehouse `metrics_summary` captured for both executed runs!
    arts = cat.query(
        "SELECT run_id, name, role, storage_mode FROM artifacts WHERE campaign_id = ?", (cid,)
    )
    stdout_rids = {a["run_id"] for a in arts if a["name"] == "stdout.log" and a["role"] == "log"}
    assert stdout_rids == {
        by_name["hostname.local.host_n1_p1"]["run_id"],
        by_name["hostname.local.host_n1_p2"]["run_id"],
    }
    mets = cat.query(
        "SELECT run_id, metric_name, context FROM metrics_summary WHERE campaign_id = ?", (cid,)
    )
    assert any(m["metric_name"] == "possible hostname" and m["context"] == "fom" for m in mets)
    assert any(m["metric_name"] == "wall_sec" and m["context"] == "runtime" for m in mets)

    # 4. Second wave `--where "{status} == 'STAGING'"` completes remaining 2 runs -> SUCCEEDED!
    wave2 = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "on",
        "--where",
        "{status} == 'STAGING'",
        cwd=tmp_path,
        extra_env={"RAMBLE_SCRATCH": str(scratch_dir)},
    )
    assert wave2.returncode == 0, f"{wave2.stdout}\n{wave2.stderr}"
    assert "selected=2/4" in wave2.stdout
    assert "succeeded=2 failed=0" in wave2.stdout
    camp_rows2 = cat.query("SELECT status FROM campaigns WHERE campaign_id = ?", (cid,))
    assert camp_rows2[-1]["status"] == "SUCCEEDED"
    assert not (ws_dir / "experiments").exists()


def test_workspace_analyze_lazy_where_upload_and_verify_gates(tmp_path: Path) -> None:
    """Lazy `workspace analyze`: `--where`, text/json/yaml, v1 SQLite upload, `--verify` 0..4."""
    import sqlite3

    ws_dir = tmp_path / "analyze_lazy_ws"
    scratch_dir = tmp_path / "analyze_lazy_scratch"
    v1_sqlite_db = tmp_path / "v1_results_upload.db"

    create_proc = _run_bin_ramble(
        "workspace", "create", "-d", str(ws_dir), "--materialize", "lazy", cwd=tmp_path
    )
    assert create_proc.returncode == 0, f"{create_proc.stdout}\n{create_proc.stderr}"

    (ws_dir / "configs" / "ramble.yaml").write_text(
        f"""
ramble:
  config:
    materialize: lazy
    upload:
      type: SQLite
      uri: "{v1_sqlite_db}"
  variants:
    package_manager: user-managed
    workflow_manager: user-managed
  variables:
    mpi_command: ""
    batch_submit: "{{execute_experiment}}"
    processes_per_node: 1
    n_nodes: 1
  applications:
    hostname:
      workloads:
        local:
          experiments:
            pass_a: {{}}
            pass_b: {{}}
            pending_c: {{}}
""",
        encoding="utf-8",
    )

    assert _run_bin_ramble("-D", str(ws_dir), "workspace", "setup", cwd=tmp_path).returncode == 0
    on_proc = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "on",
        "--where",
        "{experiment_name} != 'pending_c'",
        cwd=tmp_path,
        extra_env={"RAMBLE_SCRATCH": str(scratch_dir)},
    )
    assert on_proc.returncode == 0, f"{on_proc.stdout}\n{on_proc.stderr}"
    assert not (ws_dir / "experiments").exists()

    # Initialize empty v1 SQLite results DB using real `ramble data create-db`
    create_db = _run_bin_ramble("-D", str(ws_dir), "data", "create-db", cwd=tmp_path)
    assert create_db.returncode == 0, f"{create_db.stdout}\n{create_db.stderr}"

    # 1. Filtered `workspace analyze` (-f text json yaml -p --upload) with ZERO experiments/ dirs
    ana_proc = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "workspace",
        "analyze",
        "--where",
        "{experiment_name} == 'pass_a'",
        "-f",
        "text",
        "json",
        "yaml",
        "-p",
        "--upload",
        cwd=tmp_path,
    )
    assert ana_proc.returncode == 0, f"{ana_proc.stdout}\n{ana_proc.stderr}"
    assert not (ws_dir / "experiments").exists()
    assert (ws_dir / "results.latest.txt").is_file()
    assert (ws_dir / "results.latest.json").is_file()
    assert (ws_dir / "results.latest.yaml").is_file()
    assert "pass_a" in ana_proc.stdout
    assert "pass_b" not in ana_proc.stdout

    res_json = json.loads((ws_dir / "results.latest.json").read_text(encoding="utf-8"))
    assert len(res_json["experiments"]) == 1
    assert res_json["experiments"][0]["name"] == "hostname.local.pass_a"
    assert res_json["experiments"][0]["RAMBLE_STATUS"] == "SUCCESS"
    foms_out = [
        f["name"]
        for c in res_json["experiments"][0].get("CONTEXTS", [])
        for f in c.get("foms", [])
    ]
    assert "possible hostname" in foms_out

    # Verify unchanged v1 SQLiteUploader DB received the uploaded experiment & FOM rows!
    assert v1_sqlite_db.is_file()
    with sqlite3.connect(str(v1_sqlite_db)) as conn:
        exp_cnt = conn.execute("SELECT COUNT(*) FROM experiments").fetchone()[0]
        fom_cnt = conn.execute("SELECT COUNT(*) FROM foms").fetchone()[0]
    assert exp_cnt == 1
    assert fom_cnt >= 1

    # 2. `--verify` without `--allow-incomplete` returns exit code 4 (CAMPAIGN_INCOMPLETE)
    ver_inc = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "workspace",
        "analyze",
        "--verify",
        "--verify-format",
        "json",
        cwd=tmp_path,
    )
    assert ver_inc.returncode == int(VerificationExitCode.CAMPAIGN_INCOMPLETE), (
        f"Expected CAMPAIGN_INCOMPLETE (4), got {ver_inc.returncode}: "
        f"{ver_inc.stdout}\n{ver_inc.stderr}"
    )

    # 3. `--verify --allow-incomplete --verify-format junit` exits 0 & writes assertions table
    junit_out = tmp_path / "verify_lazy.xml"
    ver_ok = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "workspace",
        "analyze",
        "--verify",
        "--allow-incomplete",
        "--verify-format",
        "junit",
        "--verify-output",
        str(junit_out),
        cwd=tmp_path,
    )
    assert ver_ok.returncode == int(VerificationExitCode.OK), f"{ver_ok.stdout}\n{ver_ok.stderr}"
    assert junit_out.is_file()
    assert "<testsuite" in junit_out.read_text(encoding="utf-8")

    lh_root = ws_dir / ".ramble" / "lakehouse"
    asrt_rows = LakehouseCatalog(lh_root).query("SELECT assertion_name, status FROM assertions")
    assert len(asrt_rows) >= 2
    assert all(r["status"] == "PASS" for r in asrt_rows)

    # 4. `--verify` with WARN (`--strict` -> exit 2 vs non-strict -> exit 0) & FAIL (-> exit 1)
    import dataclasses

    from ramble.ir import (
        AssertionIR,
        AssertionKind,
        AssertionScope,
        AssertionSeverity,
        compute_ir_hash,
        dump_ir,
    )

    ir_path = ws_dir / ".ramble" / "ir" / "campaign.ir.json"
    loaded_camp = load_ir(ir_path)
    assert isinstance(loaded_camp, CampaignIR)
    warn_asrt = AssertionIR(
        name="warn_never_matches",
        kind=AssertionKind.STRING,
        scope=AssertionScope.RUN,
        severity=AssertionSeverity.WARN,
        match_regex="NEVER_PRESENT_TOKEN_99999",
        file_path="{log_file}",
    )
    updated_exps = list(loaded_camp.experiments)
    target_idx = next(i for i, e in enumerate(updated_exps) if e.name.endswith("pass_a"))
    updated_exps[target_idx] = dataclasses.replace(
        updated_exps[target_idx],
        assertions=tuple(updated_exps[target_idx].assertions) + (warn_asrt,),
    )
    warn_camp = dataclasses.replace(loaded_camp, experiments=tuple(updated_exps))
    warn_camp = dataclasses.replace(warn_camp, ir_hash=compute_ir_hash(warn_camp))
    dump_ir(warn_camp, ir_path)

    ver_warn_loose = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "workspace",
        "analyze",
        "--verify",
        "--allow-incomplete",
        "--verify-format",
        "markdown",
        cwd=tmp_path,
    )
    assert ver_warn_loose.returncode == int(VerificationExitCode.OK)
    assert "warn_never_matches" in ver_warn_loose.stdout
    assert "**WARN**" in ver_warn_loose.stdout

    ver_warn_strict = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "workspace",
        "analyze",
        "--verify",
        "--allow-incomplete",
        "--strict",
        "--verify-format",
        "markdown",
        cwd=tmp_path,
    )
    assert ver_warn_strict.returncode == int(VerificationExitCode.STRICT_WARN)

    fail_asrt = dataclasses.replace(warn_asrt, severity=AssertionSeverity.FAIL)
    updated_exps[target_idx] = dataclasses.replace(
        loaded_camp.experiments[target_idx],
        assertions=tuple(loaded_camp.experiments[target_idx].assertions) + (fail_asrt,),
    )
    fail_camp = dataclasses.replace(loaded_camp, experiments=tuple(updated_exps))
    fail_camp = dataclasses.replace(fail_camp, ir_hash=compute_ir_hash(fail_camp))
    dump_ir(fail_camp, ir_path)
    ver_fail = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "workspace",
        "analyze",
        "--verify",
        "--allow-incomplete",
        "--verify-format",
        "markdown",
        cwd=tmp_path,
    )
    assert ver_fail.returncode == int(VerificationExitCode.ASSERTION_FAIL)
    assert "warn_never_matches" in ver_fail.stdout
    assert "**FAIL**" in ver_fail.stdout
    assert not (ws_dir / "experiments").exists()


def test_workspace_analyze_eager_v1_unchanged_and_verify_mirror(tmp_path: Path) -> None:
    """Classic eager `workspace analyze` creates 0 `.ramble/` files; `--verify` mirrors & gates."""
    ws_dir = tmp_path / "eager_v1_analyze_ws"
    ws = ramble.workspace.Workspace(str(ws_dir))
    ws.write()
    (ws_dir / "configs" / "ramble.yaml").write_text(
        """
ramble:
  variants:
    package_manager: user-managed
    workflow_manager: user-managed
  variables:
    mpi_command: ""
    batch_submit: "{execute_experiment}"
    processes_per_node: 1
    n_nodes: 1
  applications:
    hostname:
      workloads:
        local:
          experiments:
            classic_host: {}
""",
        encoding="utf-8",
    )

    assert _run_bin_ramble("-D", str(ws_dir), "workspace", "setup", cwd=tmp_path).returncode == 0
    assert _run_bin_ramble("-D", str(ws_dir), "on", cwd=tmp_path).returncode == 0

    # Classic `workspace analyze` without `.ramble/` or `--verify` creates ZERO `.ramble/` files!
    v1_ana = _run_bin_ramble(
        "-D", str(ws_dir), "workspace", "analyze", "-f", "text", "json", cwd=tmp_path
    )
    assert v1_ana.returncode == 0, f"{v1_ana.stdout}\n{v1_ana.stderr}"
    assert not (ws_dir / ".ramble").exists()
    assert (ws_dir / "results.latest.json").is_file()

    # Enabling `--verify` on classic eager workspace mirrors into `.ramble/lakehouse` & verifies!
    v1_ver = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "workspace",
        "analyze",
        "--verify",
        "--verify-format",
        "json",
        cwd=tmp_path,
    )
    assert v1_ver.returncode == int(VerificationExitCode.OK), f"{v1_ver.stdout}\n{v1_ver.stderr}"
    assert (ws_dir / ".ramble" / "lakehouse").is_dir()
    cat = LakehouseCatalog(ws_dir / ".ramble" / "lakehouse")
    assert len(cat.query("SELECT run_id FROM runs")) == 1
    assert len(cat.query("SELECT assertion_name, status FROM assertions")) >= 1


def test_workspace_info_lazy_fast_lakehouse_filters_tags_and_templates(tmp_path: Path) -> None:
    """`workspace info` on lazy workspaces uses fast Lakehouse summary with 0 experiments/ dirs."""
    ws_dir = tmp_path / "info_lazy_ws"
    scratch_dir = tmp_path / "info_lazy_scratch"
    create_proc = _run_bin_ramble(
        "workspace", "create", "-d", str(ws_dir), "--materialize", "lazy", cwd=tmp_path
    )
    assert create_proc.returncode == 0, f"{create_proc.stdout}\n{create_proc.stderr}"

    (ws_dir / "configs" / "custom_note.tpl").write_text(
        "hello {experiment_name}\n", encoding="utf-8"
    )
    (ws_dir / "configs" / "ramble.yaml").write_text(
        """
ramble:
  config:
    materialize: lazy
  variants:
    package_manager: user-managed
    workflow_manager: user-managed
  variables:
    mpi_command: ""
    batch_submit: "{execute_experiment}"
    processes_per_node: 1
    n_nodes: 1
  applications:
    hostname:
      workloads:
        local:
          experiments:
            host_n{n_nodes}_p{processes_per_node}:
              tags:
              - scaling
              - fast_info
              variables:
                n_nodes: [1, 2]
                processes_per_node: [1, 2]
              matrix:
              - n_nodes
              - processes_per_node
""",
        encoding="utf-8",
    )

    assert _run_bin_ramble("-D", str(ws_dir), "workspace", "setup", cwd=tmp_path).returncode == 0
    assert (
        _run_bin_ramble(
            "-D",
            str(ws_dir),
            "on",
            "--where",
            "{n_nodes} == 1",
            cwd=tmp_path,
            extra_env={"RAMBLE_SCRATCH": str(scratch_dir)},
        ).returncode
        == 0
    )

    # 1. Default fast Lakehouse `workspace info` shows mixed STAGING + SUCCEEDED status
    info_all = _run_bin_ramble("-D", str(ws_dir), "workspace", "info", cwd=tmp_path)
    assert info_all.returncode == 0, f"{info_all.stdout}\n{info_all.stderr}"
    assert "Materialization: lazy (Ramble 2.0)" in info_all.stdout
    assert "total=4" in info_all.stdout
    assert "STAGING=2" in info_all.stdout
    assert "SUCCEEDED=2" in info_all.stdout
    assert "host_n1_p1" in info_all.stdout
    assert "host_n2_p2" in info_all.stdout
    assert not (ws_dir / "experiments").exists()

    # 2. Filtered `workspace info --where ... --tags --templates`
    info_filt = _run_bin_ramble(
        "-D",
        str(ws_dir),
        "workspace",
        "info",
        "--where",
        "{status} == 'SUCCEEDED'",
        "--tags",
        "--templates",
        cwd=tmp_path,
    )
    assert info_filt.returncode == 0, f"{info_filt.stdout}\n{info_filt.stderr}"
    assert "matched=2" in info_filt.stdout
    assert "custom_note" in info_filt.stdout
    assert "fast_info" in info_filt.stdout
    assert "host_n1_p1" in info_filt.stdout
    assert "host_n2_p1" not in info_filt.stdout
    assert not (ws_dir / "experiments").exists()

    # 3. Deep v1 flag (`--software`) prints Ramble 2.0 header + v1 detail with 0 experiments/ dirs
    info_sw = _run_bin_ramble("-D", str(ws_dir), "workspace", "info", "--software", cwd=tmp_path)
    assert info_sw.returncode == 0, f"{info_sw.stdout}\n{info_sw.stderr}"
    assert "Materialization: lazy (Ramble 2.0)" in info_sw.stdout
    assert not (ws_dir / "experiments").exists()
