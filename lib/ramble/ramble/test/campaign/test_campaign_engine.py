# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Unit tests for `ramble.campaign` (ADR-03, ADR-04, ADR-05)."""

from __future__ import annotations

import json
import threading
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from ramble.campaign import (
    ArtifactBinding,
    AshaPruner,
    AsyncHpoPolicy,
    CampaignController,
    CampaignGraph,
    CloudBatchPushDispatcher,
    ComputeNodeSubmissionError,
    EventType,
    FluxPilotAdapter,
    Frontier,
    GridSearcher,
    InMemoryStateStore,
    KubernetesPushDispatcher,
    LocalPilotExecutor,
    LocalPushDispatcher,
    PilotDriver,
    RandomSearcher,
    RelayTrustError,
    RelayTrustPolicy,
    RelayWorker,
    RunNode,
    SchedulerChainedDriver,
    SlurmPushDispatcher,
    StaleFencingTokenError,
    StateEvent,
    StaticDagPolicy,
    StaticMatrixPolicy,
    WatchDriver,
    WorkflowContext,
    WorkflowCoroutinePolicy,
    compute_frontier_idempotency_key,
    format_ramble_job_comment,
    parse_ramble_job_comment,
    sanitize_k8s_name,
)
from ramble.ir import (
    ArtifactRefIR,
    ArtifactRole,
    CampaignIR,
    CampaignMode,
    DependencyEdgeIR,
    DispatchMode,
    EnvironmentStackIR,
    ExecutableIR,
    ExecutionPlanIR,
    ExperimentIR,
    FaultClass,
    LayerIR,
    LayerKind,
    MaterializationMode,
    MountSpecIR,
    OuterLauncherIR,
    PolicySpecIR,
    ResourceRequestIR,
    RetryPolicyIR,
    RunStatus,
    StorageMode,
    SystemProfileIR,
    WorkloadIR,
    compute_env_hash,
    generate_uuidv7,
)

# ---------------------------------------------------------------------------
# Helpers to construct valid CampaignIR / ExperimentIR fixtures
# ---------------------------------------------------------------------------


def _make_env(stack_id: str = "spack_std", pkg: str = "lammps@2024") -> EnvironmentStackIR:
    layer = LayerIR(
        name="spack",
        kind=LayerKind.SPACK,
        namespace="spack",
        order_index=0,
        spec={"packages": [pkg]},
    )
    placeholder = EnvironmentStackIR(
        stack_id=stack_id, layers=(layer,), env_hash="sha256:" + "0" * 64
    )
    return replace(placeholder, env_hash=compute_env_hash(placeholder))


def _make_system(
    name: str = "local_sys",
    wm: str = "local",
    dispatch_mode: DispatchMode = DispatchMode.DIRECT_PUSH,
    can_submit_from_compute: bool = True,
) -> SystemProfileIR:
    return SystemProfileIR(
        name=name,
        workflow_manager=wm,
        dispatch_mode=dispatch_mode,
        can_submit_from_compute=can_submit_from_compute,
    )


def _make_experiment(
    campaign_id: str,
    run_id: str,
    *,
    system: SystemProfileIR | None = None,
    env: EnvironmentStackIR | None = None,
    params: dict[str, Any] | None = None,
    stage_name: str | None = None,
    inputs: tuple[ArtifactRefIR, ...] = (),
    retry_policy: RetryPolicyIR | None = None,
    workload_name: str = "lj",
) -> ExperimentIR:
    sys_p = system or _make_system()
    env_s = env or _make_env()
    wl = WorkloadIR(
        name=workload_name,
        application="lammps",
        authoring_tier=2,
        executables=(ExecutableIR(name="run", argv=("echo", "ok")),),
        inputs=inputs,
    )
    return ExperimentIR(
        campaign_id=campaign_id,
        run_id=run_id,
        name=run_id,
        workload=wl,
        system=sys_p,
        environment=env_s,
        env_hash=env_s.env_hash,
        resources=ResourceRequestIR(nodes=1, ranks_per_node=1),
        params=params or {},
        retry_policy=retry_policy or RetryPolicyIR(),
        stage_name=stage_name,
    )


def _emit(
    store: InMemoryStateStore,
    campaign_id: str,
    event_type: EventType,
    *,
    run_id: str | None = None,
    attempt: int | None = None,
    payload: dict[str, Any] | None = None,
    seq: int = 1,
    producer_id: str = "compute:node0",
) -> StateEvent:
    return store.append_event(
        StateEvent(
            event_id=generate_uuidv7(),
            campaign_id=campaign_id,
            event_type=event_type,
            timestamp_utc=datetime.now(timezone.utc),
            producer_id=producer_id,
            producer_seq=seq,
            run_id=run_id,
            attempt=attempt,
            payload=payload or {},
        )
    )


# ---------------------------------------------------------------------------
# 1. Static Matrix Parity (F_0 = 100%, Hoisting, Human Review Gate)
# ---------------------------------------------------------------------------


class _CountingHoist:
    def __init__(self) -> None:
        self.env_calls: list[tuple[str, str]] = []
        self.input_calls: list[tuple[str, str]] = []

    def deploy_software(self, target_system: str, env_stack: EnvironmentStackIR) -> list[str]:
        self.env_calls.append((target_system, env_stack.env_hash))
        return [f"lock_{env_stack.stack_id}"]

    def stage_input(self, target_system: str, artifact: ArtifactRefIR) -> ArtifactRefIR:
        self.input_calls.append((target_system, artifact.artifact_id))
        return artifact


class _CountingMaterializer:
    def __init__(self, workspace_root: Path) -> None:
        from ramble.campaign.controller import _DefaultMaterializer

        self._inner = _DefaultMaterializer(workspace_root)
        self.calls: list[str] = []

    def materialize_frontier(
        self, frontier: Frontier, mode: MaterializationMode
    ) -> dict[str, Any]:
        self.calls.append(frontier.frontier_id)
        return self._inner.materialize_frontier(frontier, mode)


def test_static_matrix_parity_hoisting_and_human_gate(tmp_path: Path) -> None:
    import hashlib

    cid = generate_uuidv7()
    env = _make_env()
    sys_p = _make_system("slurm_hpc", "slurm")
    shared_inp = ArtifactRefIR(
        artifact_id="lammps_lj_in",
        role=ArtifactRole.INPUT,
        storage_mode=StorageMode.CAS,
        uri="file:///inputs/lj.tar.gz",
    )
    exps = tuple(
        _make_experiment(
            cid,
            f"lj_n{n}_r{r}",
            system=sys_p,
            env=env,
            params={"n_nodes": n, "repeat": r},
            inputs=(shared_inp,),
        )
        for n in (1, 2, 4)
        for r in (1, 2)
    )
    camp = CampaignIR(
        campaign_id=cid,
        name="lammps_matrix",
        mode=CampaignMode.MATRIX,
        materialize=MaterializationMode.EAGER,
        systems={sys_p.name: sys_p},
        shared_environments={env.stack_id: env},
        shared_inputs=(shared_inp,),
        experiments=exps,
    )

    store = InMemoryStateStore()
    hoist = _CountingHoist()
    mat = _CountingMaterializer(tmp_path)
    disp = LocalPushDispatcher()
    ctrl = CampaignController(
        camp,
        store,
        policy=StaticMatrixPolicy(pause_for_review=True),
        default_dispatcher=disp,
        env_hoist=hoist,
        input_stager=hoist,
        materializer=mat,
        workspace_root=tmp_path,
    )

    # Step 1: `ramble workspace setup` -> hoists once, stages 100% into F_0, pauses at human gate
    res_setup = ctrl.advance(caller_id="setup-1", release_human_gate=False)
    assert res_setup.outcome == "AWAITING_HUMAN_GATE"
    assert res_setup.frontiers_dispatched == ()
    assert len(hoist.env_calls) == 1
    assert len(hoist.input_calls) == 1
    assert len(mat.calls) == 1

    # Eager workspace scripts created for all 6 experiments
    for exp in exps:
        script = tmp_path / "experiments" / "lammps" / "lj" / exp.name / "execute_experiment"
        assert script.exists()

    # Human edits one staged execute_experiment script during the review window
    edited_script = (
        tmp_path / "experiments" / "lammps" / "lj" / exps[0].name / "execute_experiment"
    )
    edited_text = edited_script.read_text(encoding="utf-8") + "\n# human review patch\n"
    edited_script.write_text(edited_text, encoding="utf-8")
    expected_sha = f"sha256:{hashlib.sha256(edited_text.encode('utf-8')).hexdigest()}"

    # Calling advance again without release_human_gate stays cleanly paused
    res_still_paused = ctrl.advance(caller_id="setup-2", release_human_gate=False)
    assert res_still_paused.outcome == "AWAITING_HUMAN_GATE"
    assert len(mat.calls) == 1

    # Step 2: `ramble on` releases human gate -> dispatches single F_0 with all 6 runs
    # Uses a fresh controller instance to verify staged_plans checkpoint restoration too!
    ctrl_on = CampaignController(
        camp,
        store,
        policy=StaticMatrixPolicy(pause_for_review=True),
        default_dispatcher=disp,
        env_hoist=hoist,
        input_stager=hoist,
        materializer=mat,
        workspace_root=tmp_path,
    )
    res_on = ctrl_on.advance(caller_id="on-1", release_human_gate=True)
    assert res_on.outcome == "PROGRESSED"
    assert len(res_on.frontiers_dispatched) == 1
    assert len(hoist.env_calls) == 1  # Still hoisted only once!
    assert len(mat.calls) == 1  # Never re-materialized after human gate release!
    assert "# human review patch" in edited_script.read_text(encoding="utf-8")

    # Verify the dirty human script edit digest was captured in provenance events
    all_events, _ = store.read_events_since(cid, cursor=None)
    assert any(
        ev.event_type == EventType.ARTIFACT_REGISTERED
        and ev.run_id == exps[0].run_id
        and ev.payload.get("sha256_or_fingerprint") == expected_sha
        for ev in all_events
    )

    # Complete all 6 runs
    for idx, exp in enumerate(exps, start=1):
        _emit(store, cid, EventType.RUN_STARTED, run_id=exp.run_id, attempt=1, seq=idx * 2 - 1)
        _emit(
            store,
            cid,
            EventType.ATTEMPT_FINISHED,
            run_id=exp.run_id,
            attempt=1,
            payload={"exit_code": 0},
            seq=idx * 2,
        )

    res_done = ctrl.advance(caller_id="analyze-1")
    assert res_done.outcome == "COMPLETED"
    snap = store.get_campaign_snapshot(cid)
    assert snap is not None
    assert snap.status == RunStatus.SUCCEEDED
    assert all(r.status == RunStatus.SUCCEEDED for r in snap.runs.values())


# ---------------------------------------------------------------------------
# 2. Multi-Stage DAG, Cycle Detection, ArtifactBinding, and allow_partial
# ---------------------------------------------------------------------------


def test_campaign_graph_cycle_detection_and_allow_partial() -> None:
    cid = generate_uuidv7()
    g = CampaignGraph(cid, failure_policy="allow_partial")
    n_a = RunNode("mesh_a", _make_experiment(cid, "mesh_a", stage_name="mesh"))
    n_b = RunNode("mesh_b", _make_experiment(cid, "mesh_b", stage_name="mesh"))
    n_req = RunNode("req_base", _make_experiment(cid, "req_base", stage_name="mesh"))
    g.add_node(n_a)
    g.add_node(n_b)
    g.add_node(n_req)

    # Fan-in reduce node with optional bindings on mesh_a/mesh_b and required binding on req_base
    n_reduce = RunNode(
        "train_gnn",
        _make_experiment(cid, "train_gnn", stage_name="train"),
        depends_on=("mesh_a", "mesh_b", "req_base"),
        input_bindings=(
            ArtifactBinding(
                "meshes", ("mesh_a", "mesh_b"), "input", selector="all", required=False
            ),
            ArtifactBinding("base_cfg", ("req_base",), "input", selector="latest", required=True),
        ),
    )
    g.add_node(n_reduce)

    # Adding cycle train_gnn -> mesh_a must raise ValueError
    with pytest.raises(ValueError, match="Cycle detected"):
        g.add_edge("train_gnn", "mesh_a")

    # Under allow_partial: mesh_a succeeds, mesh_b fails, req_base succeeds -> train_gnn is ready!
    n_a.status = RunStatus.SUCCEEDED
    n_b.status = RunStatus.FAILED
    n_req.status = RunStatus.SUCCEEDED
    assert g.propagate_upstream_failures() == []
    ready = g.ready_nodes()
    assert [n.run_id for n in ready] == ["train_gnn"]

    # If required dependency fails instead, downstream node is CANCELED
    g2 = CampaignGraph(cid, failure_policy="allow_partial")
    r1 = RunNode("r1", _make_experiment(cid, "r1"))
    r2 = RunNode(
        "r2",
        _make_experiment(cid, "r2"),
        depends_on=("r1",),
        input_bindings=(ArtifactBinding("cfg", ("r1",), "input", required=True),),
    )
    g2.add_node(r1)
    g2.add_node(r2)
    r1.status = RunStatus.FAILED
    assert g2.propagate_upstream_failures() == ["r2"]
    assert r2.status == RunStatus.CANCELED


def test_multistage_dag_end_to_end_with_artifact_bindings() -> None:
    cid = generate_uuidv7()
    env = _make_env()
    sys_p = _make_system("cluster_a", "slurm")
    e_mesh = _make_experiment(cid, "mesh_0", system=sys_p, env=env, stage_name="mesh")
    e_sim1 = _make_experiment(cid, "sim_1", system=sys_p, env=env, stage_name="sim")
    e_sim2 = _make_experiment(cid, "sim_2", system=sys_p, env=env, stage_name="sim")
    e_train = _make_experiment(cid, "train_gnn", system=sys_p, env=env, stage_name="train")

    camp = CampaignIR(
        campaign_id=cid,
        name="cfd_gnn_dag",
        mode=CampaignMode.DAG,
        systems={sys_p.name: sys_p},
        experiments=(e_mesh, e_sim1, e_sim2, e_train),
        dependency_edges=(
            DependencyEdgeIR("mesh_0", "sim_1", artifact_bindings={"mesh_file": "input:latest"}),
            DependencyEdgeIR("mesh_0", "sim_2", artifact_bindings={"mesh_file": "input:latest"}),
            DependencyEdgeIR("sim_1", "train_gnn", artifact_bindings={"flow_fields": "model:all"}),
            DependencyEdgeIR("sim_2", "train_gnn", artifact_bindings={"flow_fields": "model:all"}),
        ),
    )

    store = InMemoryStateStore()
    dispatched_exps: dict[str, ExperimentIR] = {}

    def _capture_runner(frontier: Any, rid: str, plan: Any) -> str:
        exp = next(e for e in frontier.experiments if e.run_id == rid)
        dispatched_exps[rid] = exp
        return f"jid-{rid}"

    ctrl = CampaignController(
        camp,
        store,
        policy=StaticDagPolicy(),
        default_dispatcher=LocalPushDispatcher(runner=_capture_runner),
    )

    # Wave 0: only mesh_0 is ready
    r0 = ctrl.advance(caller_id="c1")
    assert r0.outcome == "PROGRESSED"
    assert set(dispatched_exps.keys()) == {"mesh_0"}

    # mesh_0 registers output artifact and succeeds
    _emit(store, cid, EventType.RUN_STARTED, run_id="mesh_0", attempt=1, seq=1)
    _emit(
        store,
        cid,
        EventType.ARTIFACT_REGISTERED,
        run_id="mesh_0",
        attempt=1,
        payload={
            "artifact_id": "mesh_art_0",
            "role": "input",
            "storage_mode": "reference",
            "uri": "gs://bucket/mesh_0.tar",
        },
        seq=2,
    )
    _emit(
        store,
        cid,
        EventType.ATTEMPT_FINISHED,
        run_id="mesh_0",
        attempt=1,
        payload={"exit_code": 0},
        seq=3,
    )

    # Wave 1: sim_1 & sim_2 launch with bound mesh_file
    r1 = ctrl.advance(caller_id="c1")
    assert r1.outcome == "PROGRESSED"
    assert {"sim_1", "sim_2"}.issubset(dispatched_exps.keys())
    assert dispatched_exps["sim_1"].params["mesh_file"] == "gs://bucket/mesh_0.tar"

    # sim_1 & sim_2 complete with model artifacts
    for idx, srid in enumerate(("sim_1", "sim_2"), start=1):
        _emit(store, cid, EventType.RUN_STARTED, run_id=srid, attempt=1, seq=10 + idx * 3)
        _emit(
            store,
            cid,
            EventType.ARTIFACT_REGISTERED,
            run_id=srid,
            attempt=1,
            payload={
                "artifact_id": f"flow_{srid}",
                "role": "model",
                "storage_mode": "reference",
                "uri": f"gs://bucket/{srid}_flow.h5",
            },
            seq=11 + idx * 3,
        )
        _emit(
            store,
            cid,
            EventType.ATTEMPT_FINISHED,
            run_id=srid,
            attempt=1,
            payload={"exit_code": 0},
            seq=12 + idx * 3,
        )

    # Wave 2: train_gnn launches with fan-in list of both flow fields
    r2 = ctrl.advance(caller_id="c1")
    assert r2.outcome == "PROGRESSED"
    assert "train_gnn" in dispatched_exps
    flow_fields = dispatched_exps["train_gnn"].params["flow_fields"]
    assert isinstance(flow_fields, (list, tuple))
    assert sorted(str(x) for x in flow_fields) == [
        "gs://bucket/sim_1_flow.h5",
        "gs://bucket/sim_2_flow.h5",
    ]

    _emit(store, cid, EventType.RUN_STARTED, run_id="train_gnn", attempt=1, seq=50)
    _emit(
        store,
        cid,
        EventType.ATTEMPT_FINISHED,
        run_id="train_gnn",
        attempt=1,
        payload={"exit_code": 0},
        seq=51,
    )
    r3 = ctrl.advance(caller_id="c1")
    assert r3.outcome == "COMPLETED"


# ---------------------------------------------------------------------------
# 3. Async HPO + ASHA Early Stopping (Zero Straggler Blocking, 0 Retries)
# ---------------------------------------------------------------------------


def test_async_hpo_asha_early_stopping_and_immediate_refill() -> None:
    cid = generate_uuidv7()
    env = _make_env()
    sys_p = _make_system("gke_h200", "k8s")
    template = _make_experiment(
        cid,
        "tmpl",
        system=sys_p,
        env=env,
        retry_policy=RetryPolicyIR(max_attempts=3),
    )
    camp = CampaignIR(
        campaign_id=cid,
        name="hpo_asha",
        mode=CampaignMode.POLICY,
        materialize=MaterializationMode.LAZY,
        systems={sys_p.name: sys_p},
        policy=PolicySpecIR(driver="random", max_trials=6, max_concurrency=4),
    )

    searcher = RandomSearcher(seed=42)
    pruner = AshaPruner(
        metric="val_loss",
        mode="min",
        min_resource=200,
        max_resource=800,
        reduction_factor=2,
        min_trials_at_rung=4,
    )
    policy = AsyncHpoPolicy(
        template_experiment=template,
        searcher=searcher,
        search_space={
            "lr": {"type": "float", "low": 1e-4, "high": 1e-2, "log": True},
            "bs": {"type": "categorical", "choices": [32, 64]},
        },
        objectives=[{"metric": "val_loss", "direction": "minimize"}],
        max_trials=6,
        max_concurrency=4,
        seed=42,
        pruner=pruner,
    )

    store = InMemoryStateStore()
    disp = LocalPushDispatcher()
    ctrl = CampaignController(camp, store, policy=policy, default_dispatcher=disp)

    # F_0 spawns 4 initial trials with human-readable `<name>-t<04d>-<8hex>` run_ids
    import re

    from ramble.ir import RUN_ID_RE

    r0 = ctrl.advance(caller_id="hpo-1")
    assert r0.outcome == "PROGRESSED"
    snap0 = store.get_campaign_snapshot(cid)
    assert snap0 is not None
    initial_runs = sorted(snap0.runs.keys())
    assert len(initial_runs) == 4
    for idx, rid in enumerate(initial_runs, start=1):
        assert RUN_ID_RE.match(rid)
        assert re.match(rf"^tmpl-t{idx:04d}-[0-9a-f]{{8}}$", rid), f"Unexpected HPO run_id: {rid}"

    # All 4 start running and emit step=200 metrics; trial_00003 is worst -> ASHA prunes it!
    losses = [2.41, 2.38, 2.50, 3.40]
    for i, (rid, loss) in enumerate(zip(initial_runs, losses), start=1):
        _emit(store, cid, EventType.RUN_STARTED, run_id=rid, attempt=1, seq=i * 2 - 1)
        _emit(
            store,
            cid,
            EventType.METRIC_STEP,
            run_id=rid,
            attempt=1,
            payload={"step": 200, "metrics": {"val_loss": loss}},
            seq=i * 2,
        )

    r1 = ctrl.advance(caller_id="hpo-1")
    assert r1.early_stops_issued == (initial_runs[3],)
    assert len(disp.canceled_calls) == 1

    # Pruned trial exits -> marked EARLY_STOPPED (no retry) and spawns trial_00004 immediately
    _emit(
        store,
        cid,
        EventType.ATTEMPT_FINISHED,
        run_id=initial_runs[3],
        attempt=1,
        payload={"exit_code": 143, "early_stopped": True},
        seq=20,
    )
    r2 = ctrl.advance(caller_id="hpo-1")
    assert r2.retries_scheduled == ()
    assert len(r2.frontiers_dispatched) == 1

    snap2 = store.get_campaign_snapshot(cid)
    assert snap2 is not None
    assert snap2.runs[initial_runs[3]].status == RunStatus.EARLY_STOPPED
    assert len(snap2.runs) == 5  # trial_00004 spawned while 0..2 still running!

    # Complete remaining trials until budget=6 finishes
    for step_idx in range(10):
        snap = store.get_campaign_snapshot(cid)
        assert snap is not None
        active = [
            (rid, rsnap.current_attempt)
            for rid, rsnap in snap.runs.items()
            if rsnap.status in (RunStatus.QUEUED, RunStatus.RUNNING)
        ]
        if not active:
            break
        for j, (rid, att) in enumerate(active):
            _emit(
                store,
                cid,
                EventType.RUN_STARTED,
                run_id=rid,
                attempt=att,
                seq=100 + step_idx * 10 + j * 2,
            )
            _emit(
                store,
                cid,
                EventType.METRIC_SUMMARY,
                run_id=rid,
                attempt=att,
                payload={"metric_name": "val_loss", "value": 1.5},
                seq=101 + step_idx * 10 + j * 2,
            )
            _emit(
                store,
                cid,
                EventType.ATTEMPT_FINISHED,
                run_id=rid,
                attempt=att,
                payload={"exit_code": 0},
                seq=200 + step_idx * 10 + j,
            )
        res = ctrl.advance(caller_id="hpo-1")
        if res.outcome == "COMPLETED":
            break

    final_snap = store.get_campaign_snapshot(cid)
    assert final_snap is not None
    assert final_snap.status == RunStatus.SUCCEEDED
    assert len(final_snap.runs) == 6


def test_grid_searcher_deterministic_checkpoint() -> None:
    s1 = GridSearcher()
    s1.configure({"a": [1, 2], "b": ["x", "y"]}, [], seed=None)
    batch1 = s1.ask(2)
    state = s1.dump_state()

    s2 = GridSearcher()
    s2.configure({"a": [1, 2], "b": ["x", "y"]}, [], seed=None)
    s2.load_state(state)
    batch2 = s2.ask(5)
    assert len(batch1) == 2
    assert len(batch2) == 2
    assert {tuple(sorted(p.items())) for _, p in batch1 + batch2} == {
        (("a", 1), ("b", "x")),
        (("a", 1), ("b", "y")),
        (("a", 2), ("b", "x")),
        (("a", 2), ("b", "y")),
    }


# ---------------------------------------------------------------------------
# 4. WorkflowCoroutinePolicy Deterministic Replay Across Restart
# ---------------------------------------------------------------------------


def test_workflow_coroutine_policy_deterministic_replay() -> None:
    cid = generate_uuidv7()
    tmpl = _make_experiment(cid, "tmpl")
    camp = CampaignIR(
        campaign_id=cid,
        name="active_learning",
        mode=CampaignMode.POLICY,
        policy=PolicySpecIR(driver="workflow_coroutine", max_concurrency=4),
    )

    def al_workflow(wf: WorkflowContext) -> float:
        train0 = wf.submit(tmpl, {"round": 0}, stage_name="train")
        sims = wf.map(tmpl, [{"pt": i} for i in range(3)], stage_name="sim")
        return train0.metrics.get("loss", 0.0) + sum(s.metrics.get("score", 0.0) for s in sims)

    store = InMemoryStateStore()
    disp = LocalPushDispatcher()
    ctrl = CampaignController(
        camp, store, policy=WorkflowCoroutinePolicy(al_workflow), default_dispatcher=disp
    )

    # Round 1: submits train0 with deterministic human-readable `train-t0001-<8hex>` run_id
    import re

    from ramble.ir import RUN_ID_RE

    ctrl.advance(caller_id="w1")
    snap = store.get_campaign_snapshot(cid)
    assert snap is not None and len(snap.runs) == 1
    train_rid = next(iter(snap.runs))
    assert RUN_ID_RE.match(train_rid)
    assert re.match(r"^train-t0001-[0-9a-f]{8}$", train_rid), f"Unexpected wf run_id: {train_rid}"

    _emit(store, cid, EventType.RUN_STARTED, run_id=train_rid, attempt=1, seq=1)
    _emit(
        store,
        cid,
        EventType.METRIC_SUMMARY,
        run_id=train_rid,
        attempt=1,
        payload={"metric_name": "loss", "value": 0.5},
        seq=2,
    )
    _emit(
        store,
        cid,
        EventType.ATTEMPT_FINISHED,
        run_id=train_rid,
        attempt=1,
        payload={"exit_code": 0},
        seq=3,
    )

    # Simulate fresh controller restart on a brand new instance (zero pickle!)
    pol2 = WorkflowCoroutinePolicy(al_workflow)
    ctrl2 = CampaignController(camp, store, policy=pol2, default_dispatcher=disp)
    ctrl2.advance(caller_id="w2")

    snap2 = store.get_campaign_snapshot(cid)
    assert snap2 is not None and len(snap2.runs) == 4  # train0 + 3 sim runs
    sim_rids = sorted(r for r in snap2.runs if r != train_rid)
    for map_idx, srid in enumerate(sim_rids):
        assert RUN_ID_RE.match(srid)
        assert re.match(
            rf"^sim\.{map_idx}-t{map_idx + 2:04d}-[0-9a-f]{{8}}$", srid
        ), f"Unexpected map run_id: {srid}"
    for idx, srid in enumerate(sim_rids, start=1):
        _emit(store, cid, EventType.RUN_STARTED, run_id=srid, attempt=1, seq=10 + idx)
        _emit(
            store,
            cid,
            EventType.METRIC_SUMMARY,
            run_id=srid,
            attempt=1,
            payload={"metric_name": "score", "value": 1.0},
            seq=20 + idx,
        )
        _emit(
            store,
            cid,
            EventType.ATTEMPT_FINISHED,
            run_id=srid,
            attempt=1,
            payload={"exit_code": 0},
            seq=30 + idx,
        )

    res = ctrl2.advance(caller_id="w2")
    assert res.outcome == "COMPLETED"
    assert pol2.return_value == pytest.approx(3.5)


# ---------------------------------------------------------------------------
# 5. Fenced Idempotent advance(), Retries with not_before_ts, and Stale Token Guard
# ---------------------------------------------------------------------------


def test_fenced_advance_contention_idempotency_and_retry_backoff() -> None:
    cid = generate_uuidv7()
    retry_pol = RetryPolicyIR(
        max_attempts=3,
        backoff_initial_sec=30.0,
        backoff_multiplier=2.0,
        jitter_ratio=0.0,
        exclude_faulty_nodes=True,
    )
    exp = _make_experiment(cid, "r_fault", retry_policy=retry_pol)
    camp = CampaignIR(
        campaign_id=cid, name="fault_test", mode=CampaignMode.MATRIX, experiments=(exp,)
    )

    fake_now = [datetime(2026, 11, 19, 12, 0, 0, tzinfo=timezone.utc)]
    store = InMemoryStateStore()
    disp = LocalPushDispatcher()
    ctrl = CampaignController(camp, store, default_dispatcher=disp, clock=lambda: fake_now[0])

    # Lease contention: active external lease causes fast LEASE_HELD return
    ext_lease = store.try_acquire_lease(cid, "controller", "other-owner", ttl_sec=60.0)
    assert ext_lease is not None
    assert ctrl.advance(caller_id="contender").outcome == "LEASE_HELD"
    store.release_lease(ext_lease)

    # Stale fencing token write rejected by StateStore
    lease_new = store.try_acquire_lease(cid, "controller", "owner-2", ttl_sec=60.0)
    assert lease_new is not None and lease_new.fencing_token > ext_lease.fencing_token
    with pytest.raises(StaleFencingTokenError):
        store.append_event(
            StateEvent(
                event_id=generate_uuidv7(),
                campaign_id=cid,
                event_type=EventType.CONTROLLER_CHECKPOINT,
                timestamp_utc=fake_now[0],
                producer_id="zombie",
                producer_seq=1,
                fencing_token=ext_lease.fencing_token,
            )
        )
    store.release_lease(lease_new)

    # Normal dispatch of attempt 1
    r0 = ctrl.advance(caller_id="c1")
    assert len(r0.frontiers_dispatched) == 1

    # Simulate GPU_XID fault on bad node gpu-042
    _emit(store, cid, EventType.RUN_STARTED, run_id="r_fault", attempt=1, seq=1)
    _emit(
        store,
        cid,
        EventType.ATTEMPT_FINISHED,
        run_id="r_fault",
        attempt=1,
        payload={
            "exit_code": 1,
            "fault_class": FaultClass.GPU_XID.value,
            "fault_nodes": ["gpu-042"],
        },
        seq=2,
    )
    r_retry = ctrl.advance(caller_id="c1")
    assert r_retry.retries_scheduled == ("r_fault",)
    # Backoff window (30s) has NOT elapsed -> attempt 2 is NOT dispatched yet
    assert r_retry.frontiers_dispatched == ()

    fake_now[0] += timedelta(seconds=10)
    assert ctrl.advance(caller_id="c1").frontiers_dispatched == ()

    # Advance clock past 30s -> attempt 2 dispatches with gpu-042 excluded!
    fake_now[0] += timedelta(seconds=25)
    r_disp2 = ctrl.advance(caller_id="c1")
    assert len(r_disp2.frontiers_dispatched) == 1

    # Verify idempotency key determinism
    k1 = compute_frontier_idempotency_key(cid, 0, {"r_fault": 1})
    k2 = compute_frontier_idempotency_key(cid, 0, {"r_fault": 1})
    k3 = compute_frontier_idempotency_key(cid, 0, {"r_fault": 2})
    assert k1 == k2 and k1 != k3


def test_concurrent_advance_threads_no_double_dispatch() -> None:
    cid = generate_uuidv7()
    exp = _make_experiment(cid, "r_race")
    camp = CampaignIR(campaign_id=cid, name="race", mode=CampaignMode.MATRIX, experiments=(exp,))
    store = InMemoryStateStore()
    dispatch_count = [0]
    count_lock = threading.Lock()

    def _counting_runner(frontier: Any, rid: str, plan: Any) -> str:
        with count_lock:
            dispatch_count[0] += 1
        return f"job-{dispatch_count[0]}"

    disp = LocalPushDispatcher(runner=_counting_runner)
    outcomes: list[str] = []
    out_lock = threading.Lock()

    def _worker(idx: int) -> None:
        c = CampaignController(camp, store, default_dispatcher=disp)
        res = c.advance(caller_id=f"epilogue-{idx}")
        with out_lock:
            outcomes.append(res.outcome)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert dispatch_count[0] == 1
    assert any(o == "PROGRESSED" for o in outcomes)


# ---------------------------------------------------------------------------
# 6. Drivers (Watch, Scheduler-Chained, Pilot) & Dispatchers (Slurm/K8s/Cloud)
# ---------------------------------------------------------------------------


def test_drivers_and_dispatchers() -> None:
    cid = generate_uuidv7()
    sys_no_sub = _make_system("restricted_hpc", "slurm", can_submit_from_compute=False)
    exp = _make_experiment(cid, "r1", system=sys_no_sub)
    camp = CampaignIR(
        campaign_id=cid,
        name="drv_test",
        mode=CampaignMode.MATRIX,
        systems={sys_no_sub.name: sys_no_sub},
        experiments=(exp,),
    )
    store = InMemoryStateStore()
    ctrl = CampaignController(camp, store)

    # SchedulerChainedDriver rejects can_submit_from_compute=False unless delegated
    chained_strict = SchedulerChainedDriver(scheduler="slurm")
    with pytest.raises(ComputeNodeSubmissionError):
        chained_strict.run(ctrl, caller_id="c1")

    chained_ok = SchedulerChainedDriver(
        scheduler="slurm",
        continuation_partition="short",
        fallback_delegate="slurmrestd",
        submit_continuation_fn=lambda spec: f"cont-{spec.comment}",
    )
    res_c = chained_ok.run(ctrl, caller_id="c1")
    assert res_c.outcome == "PROGRESSED"
    assert len(chained_ok.submitted_continuations) == 1
    cont_spec = chained_ok.submitted_continuations[0][0]
    assert any("--dependency=afterany:" in a for a in cont_spec.argv)
    assert "--partition=short" in cont_spec.argv

    # PilotDriver with LocalPilotExecutor runs campaign to COMPLETED via sub-10ms callback
    cid2 = generate_uuidv7()
    exp2 = _make_experiment(cid2, "p1")
    camp2 = CampaignIR(
        campaign_id=cid2, name="pilot_test", mode=CampaignMode.MATRIX, experiments=(exp2,)
    )
    store2 = InMemoryStateStore()
    ctrl2 = CampaignController(camp2, store2)
    pilot = PilotDriver(LocalPilotExecutor(task_runner=lambda rid, att, plan: 0))
    res_p = pilot.run(ctrl2, caller_id="pilot-0")
    assert res_p.outcome == "COMPLETED"

    # WatchDriver stops cleanly on completion
    cid3 = generate_uuidv7()
    exp3 = _make_experiment(cid3, "w1")
    camp3 = CampaignIR(
        campaign_id=cid3, name="watch_test", mode=CampaignMode.MATRIX, experiments=(exp3,)
    )
    store3 = InMemoryStateStore()
    ctrl3 = CampaignController(camp3, store3)
    watch = WatchDriver(min_poll_sec=0.01, max_poll_sec=0.05, max_iterations=2)
    res_w = watch.run(ctrl3, caller_id="watch-0")
    assert res_w.outcome in ("PROGRESSED", "NO_OP")

    # Dispatcher helpers & adapters
    comment = format_ramble_job_comment(cid, "r1", 2)
    assert parse_ramble_job_comment(comment) == (cid, "r1", 2)

    k8s_name = sanitize_k8s_name(cid, "Run_With_CAPS_123", 1)
    assert len(k8s_name) <= 63
    assert k8s_name == k8s_name.lower()

    k8s_disp = KubernetesPushDispatcher(namespace="ml-exp")
    assert k8s_disp.translate_pod_condition_to_fault("OOMKilled") == FaultClass.OOM
    assert k8s_disp.translate_pod_condition_to_fault("Preempted") == FaultClass.PREEMPTED

    slurm_cmds: list[tuple[str, ...]] = []

    def _fake_slurm_cmd(argv: Any) -> str:
        slurm_cmds.append(tuple(argv))
        return "99102"

    slurm_disp = SlurmPushDispatcher(cmd_runner=_fake_slurm_cmd)
    slurm_disp.cancel(["99102"], graceful=True, signal="USR1")
    assert slurm_cmds[-1] == ("scancel", "--signal=USR1", "99102")

    cb_disp = CloudBatchPushDispatcher(provider="gcp_batch")
    assert cb_disp.dispatcher_name == "cloud_batch"

    flux_adapter = FluxPilotAdapter()
    plan = ExecutionPlanIR(
        run_id="r1",
        attempt=1,
        outer_launcher=OuterLauncherIR(backend="flux", excluded_nodes=("node-bad-1",)),
    )
    jspec = flux_adapter.build_jobspec(
        cid, "r1", 1, plan, nodes=2, cores_per_node=8, gpus_per_node=4
    )
    assert jspec["attributes"]["user"]["ramble_run_id"] == "r1"
    assert "constraints" in jspec["attributes"]["system"]


# ---------------------------------------------------------------------------
# 7. Pull Relay (`RelayWorker`): Claim, Trust Policy, Job Adoption, Outbox/Inbox
# ---------------------------------------------------------------------------


def test_relay_worker_claim_adoption_and_outbox_inbox(tmp_path: Path) -> None:
    cid = generate_uuidv7()
    env = _make_env("hpc_spack")
    hpc_sys = _make_system("frontier_ornl", "slurm", dispatch_mode=DispatchMode.PULL_RELAY)
    e1 = _make_experiment(cid, "sim_a", system=hpc_sys, env=env)
    e2 = _make_experiment(cid, "sim_b", system=hpc_sys, env=env)
    camp = CampaignIR(
        campaign_id=cid,
        name="multi_cluster_relay",
        mode=CampaignMode.MATRIX,
        systems={hpc_sys.name: hpc_sys},
        experiments=(e1, e2),
    )

    shared_store = InMemoryStateStore("gs://shared-bucket/state")
    local_store = InMemoryStateStore(f"file://{tmp_path}/.ramble/state")
    ctrl = CampaignController(camp, shared_store)

    # Controller publishes frontier to shared_store for pull_relay target
    r0 = ctrl.advance(caller_id="laptop")
    assert len(r0.frontiers_dispatched) == 1

    # Trust policy rejects unauthorized workload
    bad_policy = RelayTrustPolicy(allowed_workloads=frozenset({"other_workload"}))
    relay_reject = RelayWorker(
        system="frontier_ornl",
        shared_store=shared_store,
        local_store=local_store,
        work_root=tmp_path / "relay_rej",
        trust_policy=bad_policy,
    )
    with pytest.raises(RelayTrustError):
        relay_reject.poll_and_claim_once(cid)
    relay_reject.close()

    # Simulate claim expiry so second healthy relay can claim; pretend sim_a is already in squeue!
    # Re-reset frontier to PENDING for clean second claim
    snap = shared_store.get_campaign_snapshot(cid)
    assert snap is not None
    fid = next(iter(snap.frontiers))
    from ramble.campaign.contracts import FrontierStatus

    shared_store.mark_frontier_status(cid, fid, FrontierStatus.PENDING)

    local_disp = LocalPushDispatcher()
    hoist = _CountingHoist()
    relay = RelayWorker(
        system="frontier_ornl",
        shared_store=shared_store,
        local_store=local_store,
        work_root=tmp_path / "relay_ok",
        local_dispatcher=local_disp,
        env_hoist=hoist,
        scheduler_discovery_fn=lambda: {(cid, "sim_a", 1): "slurm-adopted-777"},
        trust_policy=RelayTrustPolicy(allowed_campaign_ids=frozenset({cid})),
    )

    tick = relay.run_once([cid])
    assert tick.heartbeat_emitted
    assert tick.claimed_frontier_ids == [fid]
    # sim_a was ADOPTED from live squeue, ONLY sim_b was newly submitted!
    assert tick.adopted_runs == ["sim_a"]
    assert tick.submitted_runs == ["sim_b"]
    assert len(hoist.env_calls) == 1
    assert len(shared_store.list_relay_heartbeats("frontier_ornl")) == 1

    # Air-gapped compute node writes events + exportable artifact to local_store
    out_file = tmp_path / "flow_a.h5"
    out_file.write_bytes(b"HDF5-mock-bytes")
    _emit(local_store, cid, EventType.RUN_STARTED, run_id="sim_a", attempt=1, seq=1)
    _emit(
        local_store,
        cid,
        EventType.ARTIFACT_REGISTERED,
        run_id="sim_a",
        attempt=1,
        payload={
            "artifact_id": "flow_a",
            "role": "model",
            "local_path": str(out_file),
            "export_to_shared": True,
        },
        seq=2,
    )
    _emit(
        local_store,
        cid,
        EventType.ATTEMPT_FINISHED,
        run_id="sim_a",
        attempt=1,
        payload={"exit_code": 0},
        seq=3,
    )

    # Controller requests early stop on sim_b -> Inbox bridges to Lustre signal + scancel
    _emit(
        shared_store,
        cid,
        EventType.EARLY_STOP_REQUESTED,
        run_id="sim_b",
        attempt=1,
        payload={"reason": "asha_rung_1"},
        seq=99,
        producer_id="ctrl:laptop",
    )

    tick2 = relay.run_once([cid])
    assert tick2.outbox_events_forwarded == 3
    assert tick2.artifacts_exported == 1
    assert tick2.inbox_signals_handled == 1

    sig_file = (
        tmp_path
        / "relay_ok"
        / ".ramble"
        / "state"
        / "campaigns"
        / cid
        / "signals"
        / "early_stop_sim_b.json"
    )
    assert sig_file.exists()
    assert json.loads(sig_file.read_text(encoding="utf-8"))["reason"] == "asha_rung_1"
    assert len(local_disp.canceled_calls) == 1

    # Also verify trust policy catches bind-mount escape
    escape_layer = LayerIR(
        name="bad_mount",
        kind=LayerKind.CONTAINER,
        namespace="container",
        order_index=0,
        mounts=(MountSpecIR(source="/etc/shadow", target="/mnt/x", read_only=True),),
    )
    escape_tmp = EnvironmentStackIR(
        stack_id="bad",
        layers=(escape_layer,),
        env_hash="sha256:" + "0" * 64,
    )
    escape_env = replace(escape_tmp, env_hash=compute_env_hash(escape_tmp))
    bad_exp = _make_experiment(cid, "bad_mnt", env=escape_env)
    strict_root_policy = RelayTrustPolicy(allowed_work_root=tmp_path / "relay_ok")
    with pytest.raises(RelayTrustError):
        strict_root_policy.validate_experiments(cid, [bad_exp])
    relay.close()


# ---------------------------------------------------------------------------
# 8. Live Cross-Package Integration with Tier 1 FileStateStore & VerificationEngine
# ---------------------------------------------------------------------------


def test_live_file_state_store_and_verification_engine_integration(tmp_path: Path) -> None:
    from ramble.state import FileStateStore
    from ramble.verify import VerificationEngine

    cid = generate_uuidv7()
    log_path = tmp_path / "r_live.out"
    log_path.write_text("Simulation converged\n", encoding="utf-8")

    from ramble.ir import AssertionIR, AssertionKind

    exp = replace(
        _make_experiment(cid, "r_live"),
        assertions=(
            AssertionIR(
                name="converged",
                kind=AssertionKind.STRING,
                match_regex="Simulation converged",
                file_path=str(log_path),
            ),
        ),
    )
    camp = CampaignIR(
        campaign_id=cid,
        name="live_file_store",
        mode=CampaignMode.MATRIX,
        state_store_uri=f"file://{tmp_path / '.ramble' / 'state'}",
        experiments=(exp,),
    )

    store = FileStateStore(tmp_path / ".ramble" / "state")
    verifier = VerificationEngine()
    ctrl = CampaignController(camp, store, verifier=verifier)

    r0 = ctrl.advance(caller_id="live-1")
    assert r0.outcome == "PROGRESSED"
    assert len(r0.frontiers_dispatched) == 1

    # Compute node writes Tier 1 lock-free events to FileStateStore
    store.append_event(
        StateEvent(
            event_id=generate_uuidv7(),
            campaign_id=cid,
            event_type=EventType.RUN_STARTED,
            timestamp_utc=datetime.now(timezone.utc),
            producer_id="compute:n0",
            producer_seq=1,
            run_id="r_live",
            attempt=1,
        )
    )
    store.append_event(
        StateEvent(
            event_id=generate_uuidv7(),
            campaign_id=cid,
            event_type=EventType.ATTEMPT_FINISHED,
            timestamp_utc=datetime.now(timezone.utc),
            producer_id="compute:n0",
            producer_seq=2,
            run_id="r_live",
            attempt=1,
            payload={"exit_code": 0},
        )
    )

    # Fresh controller instance resumes cleanly from Tier 1 FileStateStore snapshot + shard cursor
    ctrl2 = CampaignController(camp, store, verifier=verifier)
    r1 = ctrl2.advance(caller_id="live-2")
    assert r1.outcome == "COMPLETED"
    snap = store.get_campaign_snapshot(cid)
    assert snap is not None
    assert snap.status == RunStatus.SUCCEEDED
    assert snap.runs["r_live"].status == RunStatus.SUCCEEDED


# ---------------------------------------------------------------------------
# 9. Cross-Package Built-In Plugin Entry-Point Verification (ramble.plugins)
# ---------------------------------------------------------------------------


def test_all_rfc004_builtin_plugin_entry_points_load() -> None:
    from ramble.campaign.drivers.epilogue import EpilogueDriver
    from ramble.plugins import PluginRegistry

    reg = PluginRegistry(entry_points_provider=lambda _g: ())
    listed = reg.list_plugins()

    rfc004_groups = (
        "ramble.searchers",
        "ramble.assertions",
        "ramble.analyzers",
        "ramble.drivers",
    )
    loaded_count = 0
    for grp in rfc004_groups:
        assert listed[grp], f"Expected built-in plugins in group {grp}"
        for desc in listed[grp]:
            obj = reg.load(grp, desc.name)
            assert obj is not None, f"Failed to load {grp}:{desc.name}"
            loaded_count += 1

    assert loaded_count == 28

    # Exercise EpilogueDriver single-shot advance
    cid = generate_uuidv7()
    exp = _make_experiment(cid, "epi_run")
    camp = CampaignIR(
        campaign_id=cid,
        name="epi_camp",
        mode=CampaignMode.MATRIX,
        experiments=(exp,),
    )
    store = InMemoryStateStore()
    ctrl = CampaignController(camp, store)
    res = EpilogueDriver().run(ctrl, caller_id="job-epilogue-1")
    assert res.outcome == "PROGRESSED"
    assert len(res.frontiers_dispatched) == 1


# ---------------------------------------------------------------------------
# 10. Crash Recovery Before First Checkpoint, Wave-2 Idempotency & Early-Stop Fencing
# ---------------------------------------------------------------------------


def test_crash_recovery_before_first_checkpoint_and_wave2_nested_idempotency_key(
    tmp_path: Path,
) -> None:
    from ramble.campaign.contracts import FrontierAssignment, FrontierStatus
    from ramble.state import FileStateStore

    # Case A: Crash after CAMPAIGN_CREATED + RUN_REGISTERED and BEFORE first CONTROLLER_CHECKPOINT
    store_a = FileStateStore(tmp_path / "state_a")
    cid_a = generate_uuidv7()
    exp_a = _make_experiment(cid_a, "r1")
    camp_a = CampaignIR(
        campaign_id=cid_a,
        name="crash_before_ckpt",
        mode=CampaignMode.MATRIX,
        experiments=(exp_a,),
    )
    lease_a = store_a.try_acquire_lease(cid_a, "controller", "crashed-ctrl", ttl_sec=60.0)
    assert lease_a is not None
    store_a.append_event(
        StateEvent(
            event_id=generate_uuidv7(),
            campaign_id=cid_a,
            event_type=EventType.CAMPAIGN_CREATED,
            timestamp_utc=datetime.now(timezone.utc),
            producer_id="crashed-ctrl",
            producer_seq=1,
            fencing_token=lease_a.fencing_token,
            payload={"name": camp_a.name, "mode": "matrix"},
        )
    )
    store_a.append_event(
        StateEvent(
            event_id=generate_uuidv7(),
            campaign_id=cid_a,
            event_type=EventType.RUN_REGISTERED,
            timestamp_utc=datetime.now(timezone.utc),
            producer_id="crashed-ctrl",
            producer_seq=2,
            run_id="r1",
            attempt=None,
            fencing_token=lease_a.fencing_token,
            payload={"workload": "lj", "system": "local_sys", "env_hash": exp_a.env_hash},
        )
    )
    store_a.release_lease(lease_a)

    disp_a = LocalPushDispatcher()
    ctrl_a = CampaignController(camp_a, store_a, default_dispatcher=disp_a)
    res_a = ctrl_a.advance(caller_id="recover-a")
    assert res_a.outcome == "PROGRESSED"
    assert len(res_a.frontiers_dispatched) == 1
    assert len(disp_a._jobs) == 1
    snap_a = store_a.get_campaign_snapshot(cid_a)
    assert snap_a is not None
    assert snap_a.status != RunStatus.SUCCEEDED
    assert snap_a.runs["r1"].status == RunStatus.QUEUED

    # Case B: Crash after publish_frontier(F0) (nested metadata.idempotency_key) & BEFORE
    # RUN_QUEUED and BEFORE first CONTROLLER_CHECKPOINT -> ZERO double-dispatch, NOT COMPLETED
    store_b = FileStateStore(tmp_path / "state_b")
    cid_b = generate_uuidv7()
    exp_b = _make_experiment(cid_b, "r1")
    camp_b = CampaignIR(
        campaign_id=cid_b,
        name="crash_after_publish_before_ckpt",
        mode=CampaignMode.MATRIX,
        experiments=(exp_b,),
    )
    lease_b = store_b.try_acquire_lease(cid_b, "controller", "crashed-ctrl-b", ttl_sec=60.0)
    assert lease_b is not None
    store_b.append_event(
        StateEvent(
            event_id=generate_uuidv7(),
            campaign_id=cid_b,
            event_type=EventType.CAMPAIGN_CREATED,
            timestamp_utc=datetime.now(timezone.utc),
            producer_id="crashed-ctrl-b",
            producer_seq=1,
            fencing_token=lease_b.fencing_token,
            payload={"name": camp_b.name, "mode": "matrix"},
        )
    )
    store_b.append_event(
        StateEvent(
            event_id=generate_uuidv7(),
            campaign_id=cid_b,
            event_type=EventType.RUN_REGISTERED,
            timestamp_utc=datetime.now(timezone.utc),
            producer_id="crashed-ctrl-b",
            producer_seq=2,
            run_id="r1",
            attempt=None,
            fencing_token=lease_b.fencing_token,
            payload={"workload": "lj", "system": "local_sys", "env_hash": exp_b.env_hash},
        )
    )
    ikey_b = compute_frontier_idempotency_key(cid_b, 0, {"r1": 1})
    store_b.publish_frontier(
        FrontierAssignment(
            frontier_id=f"{cid_b}:f00000:local_sys",
            campaign_id=cid_b,
            frontier_seq=0,
            target_system="local_sys",
            dispatch_mode="direct_push",
            fencing_token=lease_b.fencing_token,
            run_ids=("r1",),
            experiment_ir_refs={"r1": "inline:r1"},
            status=FrontierStatus.DISPATCHED,
            metadata={"idempotency_key": ikey_b, "attempts": {"r1": 1}, "job_ids": {"r1": "j1"}},
        ),
        lease=lease_b,
    )
    store_b.release_lease(lease_b)

    disp_b = LocalPushDispatcher()
    ctrl_b = CampaignController(camp_b, store_b, default_dispatcher=disp_b)
    res_b = ctrl_b.advance(caller_id="recover-b")
    assert res_b.outcome == "PROGRESSED"
    assert res_b.frontiers_dispatched == ()
    assert len(disp_b._jobs) == 0  # Zero double-dispatch!
    snap_b = store_b.get_campaign_snapshot(cid_b)
    assert snap_b is not None
    assert snap_b.status != RunStatus.SUCCEEDED

    # Case C: Wave-2 DAG crash after Wave-1 CONTROLLER_CHECKPOINT + Wave-2 publish_frontier
    # (with FileStateStore nesting idempotency_key under payload["metadata"]["idempotency_key"])
    store_c = FileStateStore(tmp_path / "state_c")
    cid_c = generate_uuidv7()
    e1 = _make_experiment(cid_c, "s1", stage_name="stage1")
    e2 = _make_experiment(cid_c, "s2", stage_name="stage2")
    camp_c = CampaignIR(
        campaign_id=cid_c,
        name="wave2_crash_dag",
        mode=CampaignMode.DAG,
        experiments=(e1, e2),
        dependency_edges=(DependencyEdgeIR(upstream_run_id="s1", downstream_run_id="s2"),),
    )
    disp_c = LocalPushDispatcher()
    ctrl_c1 = CampaignController(
        camp_c, store_c, policy=StaticDagPolicy(), default_dispatcher=disp_c
    )
    r_w1 = ctrl_c1.advance(caller_id="dag-1")
    assert r_w1.outcome == "PROGRESSED"
    assert len(disp_c._jobs) == 1

    # Stage 1 succeeds; simulate crashed controller publishing Wave-2 F1 without checkpoint
    store_c.append_event(
        StateEvent(
            event_id=generate_uuidv7(),
            campaign_id=cid_c,
            event_type=EventType.RUN_STARTED,
            timestamp_utc=datetime.now(timezone.utc),
            producer_id="compute:s1",
            producer_seq=1,
            run_id="s1",
            attempt=1,
        )
    )
    store_c.append_event(
        StateEvent(
            event_id=generate_uuidv7(),
            campaign_id=cid_c,
            event_type=EventType.ATTEMPT_FINISHED,
            timestamp_utc=datetime.now(timezone.utc),
            producer_id="compute:s1",
            producer_seq=2,
            run_id="s1",
            attempt=1,
            payload={"exit_code": 0},
        )
    )
    lease_c = store_c.try_acquire_lease(cid_c, "controller", "crashed-w2", ttl_sec=60.0)
    assert lease_c is not None
    ikey_w2 = compute_frontier_idempotency_key(cid_c, 1, {"s2": 1})
    store_c.publish_frontier(
        FrontierAssignment(
            frontier_id=f"{cid_c}:f00001:local_sys",
            campaign_id=cid_c,
            frontier_seq=1,
            target_system="local_sys",
            dispatch_mode="direct_push",
            fencing_token=lease_c.fencing_token,
            run_ids=("s2",),
            experiment_ir_refs={"s2": "inline:s2"},
            status=FrontierStatus.DISPATCHED,
            metadata={"idempotency_key": ikey_w2, "attempts": {"s2": 1}, "job_ids": {"s2": "j2"}},
        ),
        lease=lease_c,
    )
    store_c.release_lease(lease_c)

    disp_c2 = LocalPushDispatcher()
    ctrl_c2 = CampaignController(
        camp_c, store_c, policy=StaticDagPolicy(), default_dispatcher=disp_c2
    )
    r_w2 = ctrl_c2.advance(caller_id="dag-2")
    assert r_w2.outcome == "PROGRESSED"
    assert r_w2.frontiers_dispatched == ()
    assert len(disp_c2._jobs) == 0  # Wave 2 must NOT be double-dispatched!

    # Now s2 completes -> campaign finishes cleanly
    store_c.append_event(
        StateEvent(
            event_id=generate_uuidv7(),
            campaign_id=cid_c,
            event_type=EventType.RUN_STARTED,
            timestamp_utc=datetime.now(timezone.utc),
            producer_id="compute:s2",
            producer_seq=1,
            run_id="s2",
            attempt=1,
        )
    )
    store_c.append_event(
        StateEvent(
            event_id=generate_uuidv7(),
            campaign_id=cid_c,
            event_type=EventType.ATTEMPT_FINISHED,
            timestamp_utc=datetime.now(timezone.utc),
            producer_id="compute:s2",
            producer_seq=2,
            run_id="s2",
            attempt=1,
            payload={"exit_code": 0},
        )
    )
    r_done = ctrl_c2.advance(caller_id="dag-3")
    assert r_done.outcome == "COMPLETED"


def test_early_stop_ack_emits_fenced_run_early_stopped(tmp_path: Path) -> None:
    from ramble.state import FileStateStore

    store = FileStateStore(tmp_path / "state_es")
    cid = generate_uuidv7()
    exp = _make_experiment(cid, "r_es")
    camp = CampaignIR(
        campaign_id=cid,
        name="es_fencing",
        mode=CampaignMode.MATRIX,
        experiments=(exp,),
    )
    ctrl = CampaignController(camp, store)
    r0 = ctrl.advance(caller_id="es-1")
    assert r0.outcome == "PROGRESSED"

    store.append_event(
        StateEvent(
            event_id=generate_uuidv7(),
            campaign_id=cid,
            event_type=EventType.RUN_STARTED,
            timestamp_utc=datetime.now(timezone.utc),
            producer_id="compute:r_es",
            producer_seq=1,
            run_id="r_es",
            attempt=1,
        )
    )
    store.append_event(
        StateEvent(
            event_id=generate_uuidv7(),
            campaign_id=cid,
            event_type=EventType.EARLY_STOP_ACK,
            timestamp_utc=datetime.now(timezone.utc),
            producer_id="compute:r_es",
            producer_seq=2,
            run_id="r_es",
            attempt=1,
            payload={"checkpoint_ref": "file:///ckpt/final"},
        )
    )

    r1 = ctrl.advance(caller_id="es-2")
    assert r1.outcome == "COMPLETED"

    events, _ = store.read_events_since(cid, cursor=None)
    es_events = [ev for ev in events if ev.event_type == EventType.RUN_EARLY_STOPPED]
    assert len(es_events) == 1
    assert es_events[0].fencing_token is not None
    assert es_events[0].fencing_token >= 2
