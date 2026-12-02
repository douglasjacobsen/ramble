# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Fenced, idempotent CampaignController with hoisted prep and reactive advance() (ADR-03/04)."""

from __future__ import annotations

import hashlib
import json
import os
import random
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

from ramble.campaign.contracts import (
    SCHEMA_VERSION,
    AttemptDecision,
    CampaignSnapshot,
    EnvironmentHoistProtocol,
    EventCursor,
    EventType,
    FrontierAssignment,
    FrontierStatus,
    InputStageProtocol,
    LakehouseHookProtocol,
    Lease,
    LeaseConflictError,
    MaterializerProtocol,
    ProvenanceHookProtocol,
    RunVerifierProtocol,
    StaleFencingTokenError,
    StateEvent,
    StateStoreProtocol,
    is_terminal_status,
)
from ramble.campaign.dispatch import LocalPushDispatcher, PushDispatcher
from ramble.campaign.graph import (
    CampaignGraph,
    DispatchStrategy,
    EarlyStopDecision,
    FailurePolicy,
    Frontier,
    MetricsDelta,
    RunNode,
    compute_frontier_idempotency_key,
    resolve_artifact_bindings,
)
from ramble.campaign.policies import (
    CampaignPolicy,
    StaticDagPolicy,
    StaticMatrixPolicy,
)
from ramble.ir import (
    ArtifactRefIR,
    ArtifactRole,
    CampaignIR,
    CampaignMode,
    DispatchMode,
    EnvironmentStackIR,
    ExecutionPlanIR,
    ExperimentIR,
    FaultClass,
    MaterializationMode,
    OuterLauncherIR,
    RunStatus,
    StorageMode,
    canonical_dumps,
    generate_uuidv7,
)

AdvanceOutcome = Literal[
    "PROGRESSED",
    "NO_OP",
    "AWAITING_HUMAN_GATE",
    "LEASE_HELD",
    "COMPLETED",
    "FAILED_TERMINAL",
]


@dataclass(frozen=True)
class AdvanceResult:
    """Structured result returned by `CampaignController.advance()`."""

    outcome: AdvanceOutcome
    events_processed: int = 0
    frontiers_dispatched: tuple[str, ...] = ()
    early_stops_issued: tuple[str, ...] = ()
    retries_scheduled: tuple[str, ...] = ()
    cursor: EventCursor | None = None


class LeaseRenewer:
    """Background daemon thread renewing a controller lease every `ttl_sec / 3`."""

    def __init__(
        self,
        state_store: StateStoreProtocol,
        lease: Lease,
        *,
        interval_sec: float,
    ) -> None:
        self._state_store = state_store
        self._lease = lease
        self._interval = max(0.05, interval_sec)
        self._stop_event = threading.Event()
        self.lease_lost = threading.Event()
        self.last_error: Exception | None = None
        self._thread = threading.Thread(
            target=self._run,
            name=f"ramble-lease-renewer-{lease.campaign_id[:8]}",
            daemon=True,
        )

    @property
    def current_lease(self) -> Lease:
        return self._lease

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def check_alive(self) -> None:
        if self.lease_lost.is_set():
            raise self.last_error or LeaseConflictError("Controller lease lost during advance()")

    def _run(self) -> None:
        while not self._stop_event.wait(self._interval):
            try:
                self._lease = self._state_store.renew_lease(self._lease)
            except (LeaseConflictError, StaleFencingTokenError) as exc:
                self.last_error = exc
                self.lease_lost.set()
                return
            except Exception as exc:  # pragma: no cover - defensive
                self.last_error = exc
                self.lease_lost.set()
                return


class _DefaultLakehouseHook:
    def compact_run(self, campaign_id: str, run_id: str) -> None:
        return None

    def compact_incremental(self, campaign_id: str) -> None:
        return None

    def write_assertions(self, results: Sequence[Any]) -> None:
        return None


class _DefaultProvenanceHook:
    def seal_campaign_rocrate(self, campaign_id: str) -> str | None:
        return None


class _DefaultEnvironmentHoist:
    def deploy_software(
        self,
        target_system: str,
        env_stack: EnvironmentStackIR,
    ) -> list[str]:
        return [a.artifact_id for a in env_stack.lock_artifacts]


class _DefaultInputStage:
    def stage_input(self, target_system: str, artifact: ArtifactRefIR) -> ArtifactRefIR:
        return artifact


class _DefaultMaterializer:
    def __init__(self, workspace_root: Path | None = None) -> None:
        self.workspace_root = workspace_root

    def materialize_frontier(
        self,
        frontier: Frontier,
        mode: MaterializationMode,
    ) -> dict[str, ExecutionPlanIR]:
        plans: dict[str, ExecutionPlanIR] = {}
        for exp in frontier.experiments:
            att = frontier.attempts.get(exp.run_id, 1)
            work_dir = "."
            if self.workspace_root is not None and mode == MaterializationMode.EAGER:
                exp_dir = (
                    self.workspace_root
                    / "experiments"
                    / exp.workload.application
                    / exp.workload.name
                    / exp.name
                )
                exp_dir.mkdir(parents=True, exist_ok=True)
                script = exp_dir / "execute_experiment"
                if not script.exists():
                    lines = ["#!/usr/bin/env bash", "set -euo pipefail"]
                    for exe in exp.workload.executables:
                        if exe.shell_template:
                            lines.append(exe.shell_template)
                        elif exe.argv:
                            lines.append(" ".join(exe.argv))
                    script.write_text("\n".join(lines) + "\n", encoding="utf-8")
                work_dir = str(exp_dir)
            if exp.execution_plan is not None:
                plans[exp.run_id] = replace(
                    exp.execution_plan,
                    attempt=att,
                    working_dir=work_dir if work_dir != "." else exp.execution_plan.working_dir,
                )
            else:
                plans[exp.run_id] = ExecutionPlanIR(
                    run_id=exp.run_id,
                    attempt=att,
                    outer_launcher=OuterLauncherIR(
                        backend=exp.system.workflow_manager,
                    ),
                    working_dir=work_dir,
                )
        return plans


class _DefaultVerifier:
    def verify_run(
        self,
        campaign_id: str,
        run_id: str,
        experiment: ExperimentIR,
    ) -> list[Any]:
        return []

    def verify_campaign(
        self,
        campaign_id: str,
        campaign_ir: CampaignIR,
    ) -> list[Any]:
        return []


class DefaultFaultEvaluator:
    """Pure-Python RFC 003 RetryPolicyIR evaluator for ATTEMPT_FINISHED events."""

    def __init__(self, *, rng_seed: int | None = None) -> None:
        self._rng = random.Random(rng_seed)

    def _classify_fault(
        self, payload: Mapping[str, Any]
    ) -> tuple[FaultClass, tuple[str, ...], str]:
        raw_fc = payload.get("fault_class")
        bad_nodes = tuple(
            str(n) for n in payload.get("fault_nodes", payload.get("suspect_nodes", ()))
        )
        if raw_fc is not None:
            return FaultClass(str(raw_fc)), bad_nodes, str(payload.get("fault_detail", raw_fc))

        signal_caught = str(payload.get("signal", "")).upper()
        sched_state = str(payload.get("scheduler_state", "")).upper()
        exit_code = payload.get("exit_code")
        stderr = str(payload.get("stderr_tail", ""))

        if sched_state in ("TIMEOUT", "DEADLINEEXCEEDED") or signal_caught == "USR1":
            return (
                FaultClass.WALLTIME_LIMIT,
                (),
                f"Walltime limit (signal={signal_caught or sched_state})",
            )
        if (
            sched_state in ("PREEMPTED", "EVICTED", "EVICTEDDUEPREEMPTION")
            or signal_caught == "TERM"
        ):
            return FaultClass.PREEMPTED, (), f"Preempted ({sched_state or signal_caught})"
        if "Xid" in stderr or "DCGM_FR_XID" in stderr:
            return FaultClass.GPU_XID, bad_nodes, "GPU XID hardware error"
        if "NCCL" in stderr or "ProcessGroupNCCL" in stderr:
            return FaultClass.NCCL_TIMEOUT, bad_nodes, "NCCL collective timeout"
        if sched_state in ("NODE_FAIL", "NODELOST", "NODENOTREADY"):
            return FaultClass.NODE_UNREACHABLE, bad_nodes, f"Node unreachable ({sched_state})"
        if (
            sched_state in ("OUT_OF_MEMORY", "OOMKILLED")
            or exit_code == 137
            or "OutOfMemory" in stderr
        ):
            return FaultClass.OOM, (), "Out of memory"
        if exit_code is not None and int(exit_code) != 0:
            return FaultClass.APP_ERROR, (), f"Application error (exit_code={exit_code})"
        return FaultClass.UNKNOWN, (), "Unknown attempt failure"

    def evaluate(self, node: RunNode, event: StateEvent) -> AttemptDecision:
        payload = event.payload
        exit_code = payload.get("exit_code", 0)
        signal_caught = str(payload.get("signal", "")).upper()
        has_explicit_fault = payload.get("fault_class") is not None
        sched_state = str(payload.get("scheduler_state", "")).upper()

        # Clean completion with zero exit and no fault/pre-walltime signal -> VERIFY
        if (
            not has_explicit_fault
            and exit_code == 0
            and signal_caught == ""
            and sched_state in ("", "COMPLETED", "SUCCEEDED")
        ):
            return AttemptDecision(action="VERIFY", detail="Clean exit")

        fault_class, bad_nodes, detail = self._classify_fault(payload)
        policy = node.experiment.retry_policy

        if (
            fault_class in policy.non_retryable_faults
            or fault_class not in policy.retryable_faults
        ):
            return AttemptDecision(
                action="FAIL",
                fault_class=fault_class,
                bad_nodes=bad_nodes,
                detail=f"Non-retryable fault: {detail}",
            )

        if node.current_attempt >= policy.max_attempts:
            return AttemptDecision(
                action="FAIL",
                fault_class=fault_class,
                bad_nodes=bad_nodes,
                detail=f"max_attempts ({policy.max_attempts}) reached: {detail}",
            )

        if fault_class == FaultClass.WALLTIME_LIMIT:
            if not policy.walltime_chaining or node.walltime_chains >= policy.max_walltime_chains:
                return AttemptDecision(
                    action="FAIL",
                    fault_class=fault_class,
                    detail="Walltime chaining disabled or budget exhausted",
                )
            return AttemptDecision(
                action="RETRY",
                fault_class=fault_class,
                bad_nodes=(),
                backoff_sec=0.0,
                detail=detail,
                is_walltime_chain=True,
            )

        ext = policy.extensions.get("ramble.execution.faults", {})
        max_infra_raw = (
            ext.get("max_infra_retries", policy.max_attempts)
            if isinstance(ext, Mapping)
            else policy.max_attempts
        )
        max_infra = (
            int(max_infra_raw) if isinstance(max_infra_raw, (int, float)) else policy.max_attempts
        )
        if node.infra_retries >= max_infra:
            return AttemptDecision(
                action="FAIL",
                fault_class=fault_class,
                bad_nodes=bad_nodes,
                detail=f"max_infra_retries ({max_infra}) exhausted: {detail}",
            )

        base_delay = min(
            policy.backoff_max_sec,
            policy.backoff_initial_sec * (policy.backoff_multiplier**node.infra_retries),
        )
        jitter = policy.jitter_ratio
        factor = self._rng.uniform(1.0 - jitter, 1.0 + jitter) if jitter > 0.0 else 1.0
        delay = max(0.0, base_delay * factor)
        exclude = bad_nodes if policy.exclude_faulty_nodes else ()
        return AttemptDecision(
            action="RETRY",
            fault_class=fault_class,
            bad_nodes=exclude,
            backoff_sec=delay,
            detail=detail,
            is_walltime_chain=False,
        )


def _default_policy_for_campaign(campaign_ir: CampaignIR) -> CampaignPolicy:
    if campaign_ir.mode == CampaignMode.DAG:
        return StaticDagPolicy()
    return StaticMatrixPolicy()


class CampaignController:
    """Two-scope Frontier-Batched Campaign Controller with fenced idempotent advance()."""

    def __init__(
        self,
        campaign_ir: CampaignIR,
        state_store: StateStoreProtocol,
        *,
        policy: CampaignPolicy | None = None,
        dispatchers: Mapping[str, PushDispatcher] | None = None,
        default_dispatcher: PushDispatcher | None = None,
        lakehouse: LakehouseHookProtocol | None = None,
        provenance: ProvenanceHookProtocol | None = None,
        verifier: RunVerifierProtocol | None = None,
        env_hoist: EnvironmentHoistProtocol | None = None,
        input_stager: InputStageProtocol | None = None,
        materializer: MaterializerProtocol | None = None,
        fault_evaluator: Callable[[RunNode, StateEvent], AttemptDecision] | None = None,
        failure_policy: FailurePolicy = "continue_independent",
        workspace_root: Path | str | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.campaign_ir = campaign_ir
        self.campaign_id = campaign_ir.campaign_id
        self.state_store = state_store
        self.policy: CampaignPolicy = policy or _default_policy_for_campaign(campaign_ir)
        self._dispatchers: dict[str, PushDispatcher] = dict(dispatchers or {})
        self._default_dispatcher: PushDispatcher = default_dispatcher or LocalPushDispatcher()
        self.lakehouse: LakehouseHookProtocol = lakehouse or _DefaultLakehouseHook()
        self.provenance: ProvenanceHookProtocol = provenance or _DefaultProvenanceHook()
        self.verifier: RunVerifierProtocol = verifier or _DefaultVerifier()
        self.env_hoist: EnvironmentHoistProtocol = env_hoist or _DefaultEnvironmentHoist()
        self.input_stager: InputStageProtocol = input_stager or _DefaultInputStage()
        ws_path = Path(workspace_root) if workspace_root is not None else None
        self.workspace_root = ws_path
        self.materializer: MaterializerProtocol = materializer or _DefaultMaterializer(ws_path)
        self._default_fault_eval = DefaultFaultEvaluator()
        self._fault_evaluator = fault_evaluator or self._default_fault_eval.evaluate
        self.failure_policy: FailurePolicy = failure_policy
        self._clock = clock or (lambda: datetime.now(timezone.utc))

        self._producer_id = f"ctrl:{os.getpid()}:{generate_uuidv7()[:8]}"
        self._producer_seq = 0
        self._frontier_seq = 0
        self._ready_envs: set[tuple[str, str]] = set()
        self._staged_inputs: set[tuple[str, str]] = set()
        self._artifacts_by_run: dict[str, list[ArtifactRefIR]] = {}
        self._metrics_by_run: dict[str, dict[str, float]] = {}
        self._job_ids: dict[str, str] = {}  # run_id -> active scheduler_job_id
        self._early_stop_requested: set[str] = set()
        self._staged_plans: dict[str, dict[str, ExecutionPlanIR]] = {}

    def _dispatcher_for_system(self, system_name: str) -> PushDispatcher:
        return self._dispatchers.get(system_name, self._default_dispatcher)

    def _system_dispatch_mode(self, system_name: str, graph: CampaignGraph) -> DispatchMode:
        sys_prof = self.campaign_ir.systems.get(system_name)
        if sys_prof is not None:
            return sys_prof.dispatch_mode
        for node in graph.nodes():
            if node.experiment.system.name == system_name:
                return node.experiment.system.dispatch_mode
        return DispatchMode.DIRECT_PUSH

    def _make_event(
        self,
        event_type: EventType,
        *,
        run_id: str | None = None,
        attempt: int | None = None,
        payload: dict[str, Any] | None = None,
        fencing_token: int | None = None,
    ) -> StateEvent:
        """Construct a schema-valid RFC 002 StateEvent (attempt=None for non-attempt events)."""
        self._producer_seq += 1
        return StateEvent(
            event_id=generate_uuidv7(),
            campaign_id=self.campaign_id,
            event_type=event_type,
            timestamp_utc=self._clock(),
            producer_id=self._producer_id,
            producer_seq=self._producer_seq,
            run_id=run_id,
            attempt=attempt,
            fencing_token=fencing_token,
            payload=payload or {},
        )

    def _save_checkpoint(
        self,
        graph: CampaignGraph,
        next_cursor: EventCursor,
        dispatched_keys: set[str],
        staged_frontiers: list[Frontier],
        lease: Lease,
    ) -> None:
        self.state_store.append_event(
            self._make_event(
                EventType.CONTROLLER_CHECKPOINT,
                payload={
                    "cursor_token": next_cursor.token,
                    "cursor_store_seq": next_cursor.store_seq,
                    "cursor_shard_watermarks": dict(next_cursor.shard_watermarks),
                    "policy_state": self.policy.dump_state(),
                    "dispatched_idempotency_keys": sorted(dispatched_keys),
                    "staged_frontiers": [f.to_dict() for f in staged_frontiers],
                    "staged_plans": {
                        fid: {rid: plan.to_dict() for rid, plan in plans.items()}
                        for fid, plans in self._staged_plans.items()
                    },
                    "graph_state": graph.dump_state(),
                    "frontier_seq": self._frontier_seq,
                    "ready_envs": sorted([list(pair) for pair in self._ready_envs]),
                    "staged_inputs": sorted([list(pair) for pair in self._staged_inputs]),
                    "job_ids": dict(self._job_ids),
                    "early_stop_requested": sorted(self._early_stop_requested),
                    "artifacts_by_run": {
                        rid: [a.to_dict() for a in arts]
                        for rid, arts in self._artifacts_by_run.items()
                    },
                    "metrics_by_run": {rid: dict(md) for rid, md in self._metrics_by_run.items()},
                },
                fencing_token=lease.fencing_token,
            )
        )

    def _restore_graph(
        self,
        ckpt: CampaignSnapshot | None,
        ctrl_state: Mapping[str, Any],
    ) -> CampaignGraph:
        if ctrl_state.get("graph_state"):
            graph = CampaignGraph.restore_state(ctrl_state["graph_state"])
        else:
            graph = CampaignGraph(self.campaign_id, failure_policy=self.failure_policy)

        self._frontier_seq = int(ctrl_state.get("frontier_seq", 0))
        self._ready_envs = {
            (str(pair[0]), str(pair[1])) for pair in ctrl_state.get("ready_envs", ())
        }
        self._staged_inputs = {
            (str(pair[0]), str(pair[1])) for pair in ctrl_state.get("staged_inputs", ())
        }
        self._job_ids = {str(k): str(v) for k, v in ctrl_state.get("job_ids", {}).items()}
        self._early_stop_requested = {str(x) for x in ctrl_state.get("early_stop_requested", ())}
        self._artifacts_by_run = {
            str(rid): [ArtifactRefIR.from_dict(a) for a in arts]
            for rid, arts in ctrl_state.get("artifacts_by_run", {}).items()
        }
        self._metrics_by_run = {
            str(rid): {str(mk): float(mv) for mk, mv in md.items()}
            for rid, md in ctrl_state.get("metrics_by_run", {}).items()
        }
        self._staged_plans = {
            str(fid): {str(rid): ExecutionPlanIR.from_dict(pdict) for rid, pdict in pmap.items()}
            for fid, pmap in ctrl_state.get("staged_plans", {}).items()
        }
        return graph

    # ------------------------------------------------------------------
    # Phase A: Campaign-Scope Hoisted Preparation (deploy_software / get_inputs)
    # ------------------------------------------------------------------

    def _run_campaign_hoisted_prep(self, lease: Lease) -> None:
        """Hoist static EnvironmentStacks and shared input ArtifactRefs once per system."""
        self.state_store.append_event(
            self._make_event(
                EventType.CAMPAIGN_CREATED,
                payload={
                    "name": self.campaign_ir.name,
                    "mode": self.campaign_ir.mode.value,
                    "state_store_uri": self.campaign_ir.state_store_uri,
                },
                fencing_token=lease.fencing_token,
            )
        )

        # Deduplicate static (system_name, env_hash) -> EnvironmentStackIR
        env_targets: dict[tuple[str, str], tuple[DispatchMode, EnvironmentStackIR]] = {}
        for exp in self.campaign_ir.experiments:
            key = (exp.system.name, exp.environment.env_hash)
            env_targets.setdefault(key, (exp.system.dispatch_mode, exp.environment))

        for sys_name, sys_prof in self.campaign_ir.systems.items():
            for env_stack in self.campaign_ir.shared_environments.values():
                key = (sys_name, env_stack.env_hash)
                env_targets.setdefault(key, (sys_prof.dispatch_mode, env_stack))

        for (sys_name, env_hash), (dmode, env_stack) in sorted(env_targets.items()):
            if (sys_name, env_hash) in self._ready_envs:
                continue
            if dmode == DispatchMode.DIRECT_PUSH:
                lock_ids = self.env_hoist.deploy_software(sys_name, env_stack)
                self._ready_envs.add((sys_name, env_hash))
                self.state_store.append_event(
                    self._make_event(
                        EventType.ENV_READY,
                        payload={
                            "system": sys_name,
                            "env_hash": env_hash,
                            "lock_artifact_ids": list(lock_ids),
                        },
                        fencing_token=lease.fencing_token,
                    )
                )
            # For PULL_RELAY systems, PREPARE_ENV is bundled into the first FrontierAssignment

        # Deduplicate static (system_name, artifact_id) -> ArtifactRefIR(role=INPUT)
        input_targets: dict[tuple[str, str], tuple[DispatchMode, ArtifactRefIR]] = {}
        for exp in self.campaign_ir.experiments:
            for art in exp.workload.inputs:
                if art.role == ArtifactRole.INPUT:
                    key = (exp.system.name, art.artifact_id)
                    input_targets.setdefault(key, (exp.system.dispatch_mode, art))
            for art in self.campaign_ir.shared_inputs:
                if art.role == ArtifactRole.INPUT:
                    key = (exp.system.name, art.artifact_id)
                    input_targets.setdefault(key, (exp.system.dispatch_mode, art))

        for (sys_name, art_id), (dmode, art) in sorted(input_targets.items()):
            if (sys_name, art_id) in self._staged_inputs:
                continue
            if dmode == DispatchMode.DIRECT_PUSH:
                self.input_stager.stage_input(sys_name, art)
                self._staged_inputs.add((sys_name, art_id))

    def _ensure_frontier_envs_ready(
        self,
        frontier: Frontier,
        dispatch_mode: DispatchMode,
        lease: Lease,
    ) -> list[dict[str, Any]]:
        """Handle dynamic env_hash cache misses (Push builds inline; Relay gets directives)."""
        prepare_directives: list[dict[str, Any]] = []
        seen_hashes: set[str] = set()
        for exp in frontier.experiments:
            eh = exp.environment.env_hash
            if eh in seen_hashes:
                continue
            seen_hashes.add(eh)
            pair = (frontier.target_system, eh)
            if pair in self._ready_envs:
                continue
            if dispatch_mode == DispatchMode.DIRECT_PUSH:
                lock_ids = self.env_hoist.deploy_software(frontier.target_system, exp.environment)
                self._ready_envs.add(pair)
                self.state_store.append_event(
                    self._make_event(
                        EventType.ENV_READY,
                        payload={
                            "system": frontier.target_system,
                            "env_hash": eh,
                            "lock_artifact_ids": list(lock_ids),
                        },
                        fencing_token=lease.fencing_token,
                    )
                )
            else:
                prepare_directives.append(
                    {
                        "action": "PREPARE_ENV",
                        "system": frontier.target_system,
                        "env_hash": eh,
                        "environment": exp.environment.to_dict(),
                    }
                )
        return prepare_directives

    # ------------------------------------------------------------------
    # Event Folding & Metrics Extraction
    # ------------------------------------------------------------------

    def _extract_metrics_delta(self, events: Sequence[StateEvent]) -> MetricsDelta:
        completed_summaries: dict[str, dict[str, float]] = {}
        latest_steps: dict[str, list[tuple[int, dict[str, float]]]] = {}
        for ev in events:
            if ev.run_id is None:
                continue
            et = EventType(ev.event_type)
            if et == EventType.METRIC_SUMMARY:
                if "metric_name" in ev.payload and isinstance(
                    ev.payload.get("value"), (int, float)
                ):
                    mname = str(ev.payload["metric_name"])
                    val = float(ev.payload["value"])
                    completed_summaries.setdefault(ev.run_id, {})[mname] = val
                    self._metrics_by_run.setdefault(ev.run_id, {})[mname] = val
                elif isinstance(ev.payload.get("metrics"), Mapping):
                    for mk, mv in ev.payload["metrics"].items():
                        if isinstance(mv, (int, float)):
                            completed_summaries.setdefault(ev.run_id, {})[str(mk)] = float(mv)
                            self._metrics_by_run.setdefault(ev.run_id, {})[str(mk)] = float(mv)
            elif et == EventType.METRIC_STEP:
                step = int(ev.payload.get("step", 0))
                raw_m = ev.payload.get("metrics", {})
                if isinstance(raw_m, Mapping):
                    parsed = {
                        str(k): float(v) for k, v in raw_m.items() if isinstance(v, (int, float))
                    }
                    latest_steps.setdefault(ev.run_id, []).append((step, parsed))
                    self._metrics_by_run.setdefault(ev.run_id, {}).update(parsed)
        return MetricsDelta(
            completed_summaries=completed_summaries,
            latest_steps=latest_steps,
        )

    def _apply_event_to_graph(
        self,
        graph: CampaignGraph,
        ev: StateEvent,
        *,
        fencing_token: int | None = None,
    ) -> None:
        et = EventType(ev.event_type)
        if et == EventType.ENV_READY:
            sys_name = ev.payload.get("system")
            env_hash = ev.payload.get("env_hash")
            if sys_name and env_hash:
                self._ready_envs.add((str(sys_name), str(env_hash)))
            return

        if ev.run_id is None or ev.run_id not in graph:
            return
        node = graph.get_node(ev.run_id)

        if et == EventType.ARTIFACT_REGISTERED:
            art_raw = ev.payload.get("artifact")
            if isinstance(art_raw, Mapping):
                art = ArtifactRefIR.from_dict(art_raw)
            else:
                art = ArtifactRefIR(
                    artifact_id=str(ev.payload.get("artifact_id", generate_uuidv7())),
                    role=ArtifactRole(ev.payload.get("role", ArtifactRole.INPUT.value)),
                    storage_mode=StorageMode(
                        ev.payload.get("storage_mode", StorageMode.REFERENCE.value)
                    ),
                    uri=str(ev.payload.get("uri", "")),
                    sha256_or_fingerprint=ev.payload.get("sha256_or_fingerprint"),
                    attempt=ev.attempt,
                )
            self._artifacts_by_run.setdefault(ev.run_id, []).append(art)
            if art.role == ArtifactRole.CHECKPOINT:
                node.latest_checkpoint_ref = art
            return

        if et == EventType.CHECKPOINT_SAVED:
            art = ArtifactRefIR(
                artifact_id=str(ev.payload.get("artifact_id", generate_uuidv7())),
                role=ArtifactRole.CHECKPOINT,
                storage_mode=StorageMode.REFERENCE,
                uri=str(ev.payload.get("uri", "")),
                sha256_or_fingerprint=ev.payload.get("fingerprint"),
                attempt=ev.attempt,
            )
            node.latest_checkpoint_ref = art
            if "step" in ev.payload and ev.payload["step"] is not None:
                node.last_checkpoint_step = max(node.last_checkpoint_step, int(ev.payload["step"]))
            self._artifacts_by_run.setdefault(ev.run_id, []).append(art)
            return

        # Terminal immutability: never regress a terminal node
        if is_terminal_status(node.status):
            return

        # Monotonic intra-attempt progression guard: late/out-of-order RUN_STAGING,
        # RUN_QUEUED, or RUN_STARTED for the same (or older) attempt must never regress
        # a node that has already advanced to RUNNING / VERIFYING / fault / RESUMING.
        same_or_older_attempt = ev.attempt is not None and ev.attempt <= node.current_attempt
        if et == EventType.RUN_STAGING:
            if node.status in (RunStatus.PENDING, RunStatus.RESUMING):
                node.status = RunStatus.STAGING
        elif et == EventType.RUN_QUEUED:
            if ev.payload.get("scheduler_job_id"):
                self._job_ids[node.run_id] = str(ev.payload["scheduler_job_id"])
            if ev.attempt is not None and ev.attempt > node.current_attempt:
                node.current_attempt = ev.attempt
                node.status = RunStatus.QUEUED
            elif not same_or_older_attempt or node.status in (
                RunStatus.PENDING,
                RunStatus.STAGING,
                RunStatus.RESUMING,
            ):
                node.status = RunStatus.QUEUED
        elif et == EventType.RUN_STARTED:
            if ev.attempt is not None and ev.attempt > node.current_attempt:
                node.current_attempt = ev.attempt
                node.status = RunStatus.RUNNING
            elif not same_or_older_attempt or node.status in (
                RunStatus.PENDING,
                RunStatus.STAGING,
                RunStatus.QUEUED,
                RunStatus.RESUMING,
            ):
                node.status = RunStatus.RUNNING
        elif et == EventType.RUN_EARLY_STOPPED:
            node.status = RunStatus.EARLY_STOPPED
        elif et == EventType.RUN_CANCELED:
            node.status = RunStatus.CANCELED
        elif et == EventType.RUN_COMPLETED:
            node.status = RunStatus.SUCCEEDED
        elif et == EventType.RUN_FAILED:
            node.status = RunStatus.FAILED
        elif et == EventType.EARLY_STOP_ACK:
            node.status = RunStatus.EARLY_STOPPED
            self.state_store.append_event(
                self._make_event(
                    EventType.RUN_EARLY_STOPPED,
                    run_id=node.run_id,
                    attempt=ev.attempt or (node.current_attempt or None),
                    payload={"reason": "early_stop_acknowledged"},
                    fencing_token=fencing_token,
                )
            )

    def _apply_frontier_published(
        self,
        graph: CampaignGraph,
        *,
        frontier_seq: Any,
        dispatch_mode: str,
        run_ids: Sequence[Any],
        metadata: Mapping[str, Any],
        dispatched_keys: set[str],
        top_idempotency_key: Any = None,
    ) -> None:
        """Fold a published frontier into idempotency keys, frontier_seq, and node states."""
        ikey = top_idempotency_key or metadata.get("idempotency_key")
        if ikey:
            dispatched_keys.add(str(ikey))
        fseq_int: int | None = None
        if frontier_seq is not None:
            fseq_int = int(frontier_seq)
            if fseq_int >= self._frontier_seq:
                self._frontier_seq = fseq_int + 1

        attempts_raw = metadata.get("attempts")
        job_ids_raw = metadata.get("job_ids")
        target_status = RunStatus.STAGING if dispatch_mode == "pull_relay" else RunStatus.QUEUED
        for raw_rid in run_ids:
            rid = str(raw_rid)
            if rid not in graph:
                continue
            node = graph.get_node(rid)
            if isinstance(job_ids_raw, Mapping) and job_ids_raw.get(rid):
                self._job_ids[rid] = str(job_ids_raw[rid])
            if is_terminal_status(node.status):
                continue
            att = (
                int(attempts_raw[rid])
                if isinstance(attempts_raw, Mapping) and rid in attempts_raw
                else max(node.current_attempt, 1)
            )
            if att > node.current_attempt or node.status == RunStatus.PENDING:
                node.current_attempt = max(node.current_attempt, att)
                if fseq_int is not None:
                    node.frontier_seq = fseq_int
                node.status = target_status
                node.not_before_ts = None

    def _register_new_nodes(
        self,
        graph: CampaignGraph,
        nodes: Sequence[RunNode],
        lease: Lease,
        *,
        already_registered: set[str] | None = None,
    ) -> None:
        known = already_registered or set()
        for node in nodes:
            if node.run_id not in graph:
                graph.add_node(node)
            if node.run_id in known:
                continue
            self.state_store.append_event(
                self._make_event(
                    EventType.RUN_REGISTERED,
                    run_id=node.run_id,
                    attempt=None,
                    payload={
                        "workload": node.experiment.workload.name,
                        "system": node.experiment.system.name,
                        "env_hash": node.experiment.env_hash,
                        "parent_run_id": node.parent_run_id,
                        "params": dict(node.experiment.params),
                    },
                    fencing_token=lease.fencing_token,
                )
            )

    # ------------------------------------------------------------------
    # Frontier Construction, Staging & Dispatch
    # ------------------------------------------------------------------

    def _build_frontiers(
        self,
        graph: CampaignGraph,
        ready: Sequence[RunNode],
        *,
        require_human_gate: bool,
    ) -> list[Frontier]:
        grouped: dict[tuple[str, str | None], list[RunNode]] = {}
        for node in ready:
            stage_key = None if self.campaign_ir.mode == CampaignMode.MATRIX else node.stage_id
            grouped.setdefault((node.experiment.system.name, stage_key), []).append(node)

        frontiers: list[Frontier] = []
        for (target_system, stage_id), nodes in sorted(
            grouped.items(), key=lambda kv: (kv[0][0], kv[0][1] or "")
        ):
            nodes.sort(key=lambda n: (-n.priority, n.run_id))
            fseq = self._frontier_seq
            self._frontier_seq += 1

            attempts: dict[str, int] = {}
            resolved_exps: list[ExperimentIR] = []
            env_hashes: set[str] = set()
            for node in nodes:
                next_att = node.current_attempt + 1
                attempts[node.run_id] = next_att
                resolved = resolve_artifact_bindings(
                    node, self._artifacts_by_run, self._metrics_by_run
                )
                node.resolved_experiment = resolved
                resolved_exps.append(resolved)
                env_hashes.add(resolved.env_hash)

            idem_key = compute_frontier_idempotency_key(self.campaign_id, fseq, attempts)
            strategy: DispatchStrategy = (
                "bulk_array"
                if len(nodes) > 1
                and self.campaign_ir.mode in (CampaignMode.MATRIX, CampaignMode.DAG)
                else "individual"
            )
            frontiers.append(
                Frontier(
                    schema_version=SCHEMA_VERSION,
                    frontier_id=f"{self.campaign_id}:f{fseq:05d}:{target_system}",
                    campaign_id=self.campaign_id,
                    frontier_seq=fseq,
                    mode=self.campaign_ir.mode.value,  # type: ignore[arg-type]
                    target_system=target_system,
                    run_ids=tuple(n.run_id for n in nodes),
                    attempts=attempts,
                    experiments=tuple(resolved_exps),
                    env_hashes=frozenset(env_hashes),
                    dispatch_strategy=strategy,
                    idempotency_key=idem_key,
                    require_human_gate=require_human_gate,
                    stage_id=stage_id,
                    created_at_ns=time.time_ns(),
                )
            )
        return frontiers

    def _materialize_frontier(self, frontier: Frontier) -> dict[str, ExecutionPlanIR]:
        return self.materializer.materialize_frontier(frontier, self.campaign_ir.materialize)

    def _dispatch_frontier(
        self,
        graph: CampaignGraph,
        frontier: Frontier,
        lease: Lease,
        *,
        already_materialized: bool,
    ) -> None:
        dmode = self._system_dispatch_mode(frontier.target_system, graph)
        prepare_envs = self._ensure_frontier_envs_ready(frontier, dmode, lease)

        # Check for manual script edits during human review window
        if already_materialized and self.workspace_root is not None:
            self._record_dirty_script_patches_if_any(frontier, lease)

        if dmode == DispatchMode.PULL_RELAY:
            self._staged_plans.pop(frontier.frontier_id, None)
            ir_refs = {exp.run_id: canonical_dumps(exp.to_dict()) for exp in frontier.experiments}
            assignment = FrontierAssignment(
                frontier_id=frontier.frontier_id,
                campaign_id=self.campaign_id,
                frontier_seq=frontier.frontier_seq,
                target_system=frontier.target_system,
                dispatch_mode="pull_relay",
                fencing_token=lease.fencing_token,
                run_ids=frontier.run_ids,
                experiment_ir_refs=ir_refs,
                status=FrontierStatus.PENDING,
                metadata={
                    "idempotency_key": frontier.idempotency_key,
                    "attempts": dict(frontier.attempts),
                    "prepare_envs": prepare_envs,
                    "dispatch_strategy": frontier.dispatch_strategy,
                },
            )
            self.state_store.publish_frontier(assignment, lease=lease)
            for rid in frontier.run_ids:
                node = graph.get_node(rid)
                node.frontier_seq = frontier.frontier_seq
                node.current_attempt = frontier.attempts[rid]
                node.status = RunStatus.STAGING
                node.not_before_ts = None
            return

        # Direct Push path: never re-materialize staged frontiers (preserves human script edits)
        if already_materialized:
            plans = self._staged_plans.pop(frontier.frontier_id, None) or {
                exp.run_id: (
                    replace(exp.execution_plan, attempt=frontier.attempts.get(exp.run_id, 1))
                    if exp.execution_plan is not None
                    else ExecutionPlanIR(
                        run_id=exp.run_id,
                        attempt=frontier.attempts.get(exp.run_id, 1),
                        outer_launcher=OuterLauncherIR(
                            backend=exp.system.workflow_manager,
                        ),
                    )
                )
                for exp in frontier.experiments
            }
        else:
            plans = self._materialize_frontier(frontier)
        # Inject accumulated excluded_nodes and resume_checkpoint_ref into each plan
        patched_plans: dict[str, ExecutionPlanIR] = {}
        for rid, plan in plans.items():
            node = graph.get_node(rid)
            launcher = replace(
                plan.outer_launcher,
                excluded_nodes=tuple(
                    sorted(set(plan.outer_launcher.excluded_nodes) | set(node.excluded_nodes))
                ),
            )
            patched_plans[rid] = replace(
                plan,
                attempt=frontier.attempts[rid],
                outer_launcher=launcher,
                resume_checkpoint_ref=node.latest_checkpoint_ref or plan.resume_checkpoint_ref,
            )

        dispatcher = self._dispatcher_for_system(frontier.target_system)
        job_ids = dispatcher.dispatch(frontier, patched_plans)

        assignment = FrontierAssignment(
            frontier_id=frontier.frontier_id,
            campaign_id=self.campaign_id,
            frontier_seq=frontier.frontier_seq,
            target_system=frontier.target_system,
            dispatch_mode="direct_push",
            fencing_token=lease.fencing_token,
            run_ids=frontier.run_ids,
            experiment_ir_refs={
                exp.run_id: f"inline:{exp.run_id}" for exp in frontier.experiments
            },
            status=FrontierStatus.DISPATCHED,
            metadata={
                "idempotency_key": frontier.idempotency_key,
                "attempts": dict(frontier.attempts),
                "job_ids": dict(job_ids),
            },
        )
        self.state_store.publish_frontier(assignment, lease=lease)

        for rid in frontier.run_ids:
            node = graph.get_node(rid)
            att = frontier.attempts[rid]
            node.frontier_seq = frontier.frontier_seq
            node.current_attempt = att
            node.status = RunStatus.QUEUED
            node.not_before_ts = None
            jid = job_ids.get(rid, f"job-{rid}-a{att}")
            self._job_ids[rid] = jid
            self.state_store.append_event(
                self._make_event(
                    EventType.RUN_QUEUED,
                    run_id=rid,
                    attempt=att,
                    payload={
                        "scheduler_job_id": jid,
                        "scheduler_backend": dispatcher.dispatcher_name,
                        "excluded_nodes": list(node.excluded_nodes),
                    },
                    fencing_token=lease.fencing_token,
                )
            )

    def _record_dirty_script_patches_if_any(self, frontier: Frontier, lease: Lease) -> None:
        assert self.workspace_root is not None
        for exp in frontier.experiments:
            script = (
                self.workspace_root
                / "experiments"
                / exp.workload.application
                / exp.workload.name
                / exp.name
                / "execute_experiment"
            )
            if script.exists():
                digest = hashlib.sha256(script.read_bytes()).hexdigest()
                self.state_store.append_event(
                    self._make_event(
                        EventType.ARTIFACT_REGISTERED,
                        run_id=exp.run_id,
                        attempt=frontier.attempts.get(exp.run_id, 1),
                        payload={
                            "artifact_id": f"script_sha_{exp.run_id}_{digest[:8]}",
                            "role": ArtifactRole.LOG.value,
                            "storage_mode": StorageMode.REFERENCE.value,
                            "uri": f"file://{script}",
                            "sha256_or_fingerprint": f"sha256:{digest}",
                        },
                        fencing_token=lease.fencing_token,
                    )
                )

    def _issue_early_stop(
        self,
        graph: CampaignGraph,
        decision: EarlyStopDecision,
        lease: Lease,
    ) -> bool:
        if decision.run_id in self._early_stop_requested:
            return False
        if decision.run_id not in graph:
            return False
        node = graph.get_node(decision.run_id)
        if is_terminal_status(node.status):
            return False
        self._early_stop_requested.add(decision.run_id)
        self.state_store.append_event(
            self._make_event(
                EventType.EARLY_STOP_REQUESTED,
                run_id=decision.run_id,
                attempt=decision.attempt,
                payload={
                    "reason": decision.reason,
                    "graceful": decision.graceful,
                    "grace_period_sec": decision.grace_period_sec,
                    "policy_name": self.policy.policy_name,
                },
                fencing_token=lease.fencing_token,
            )
        )
        # Layer 1 cooperative signal file if workspace_root is configured
        if self.workspace_root is not None:
            sig_dir = (
                self.workspace_root
                / ".ramble"
                / "state"
                / "campaigns"
                / self.campaign_id
                / "signals"
            )
            sig_dir.mkdir(parents=True, exist_ok=True)
            sig_path = sig_dir / f"early_stop_{decision.run_id}.json"
            sig_path.write_text(
                json.dumps(
                    {
                        "run_id": decision.run_id,
                        "attempt": decision.attempt,
                        "reason": decision.reason,
                        "grace_period_sec": decision.grace_period_sec,
                    }
                ),
                encoding="utf-8",
            )
        # Layer 2 graceful OS signal via Direct Push dispatcher
        dmode = self._system_dispatch_mode(node.experiment.system.name, graph)
        jid = self._job_ids.get(decision.run_id)
        if dmode == DispatchMode.DIRECT_PUSH and jid is not None:
            dispatcher = self._dispatcher_for_system(node.experiment.system.name)
            dispatcher.cancel([jid], graceful=decision.graceful, signal="USR1")
        return True

    def _issue_cancel(self, graph: CampaignGraph, run_id: str, lease: Lease) -> None:
        if run_id not in graph:
            return
        node = graph.get_node(run_id)
        if is_terminal_status(node.status):
            return
        node.status = RunStatus.CANCELED
        dmode = self._system_dispatch_mode(node.experiment.system.name, graph)
        jid = self._job_ids.get(run_id)
        if dmode == DispatchMode.DIRECT_PUSH and jid is not None:
            dispatcher = self._dispatcher_for_system(node.experiment.system.name)
            dispatcher.cancel([jid], graceful=False, signal="TERM")
        self.state_store.append_event(
            self._make_event(
                EventType.RUN_CANCELED,
                run_id=run_id,
                attempt=node.current_attempt if node.current_attempt >= 1 else None,
                payload={"reason": "policy_canceled"},
                fencing_token=lease.fencing_token,
            )
        )

    # ------------------------------------------------------------------
    # Main Fenced Idempotent Advance Loop (RFC 004 Section 3.1)
    # ------------------------------------------------------------------

    def advance(
        self,
        *,
        caller_id: str,
        lease_ttl_sec: float = 90.0,
        release_human_gate: bool = False,
        allow_dispatch: bool = True,
    ) -> AdvanceResult:
        """Execute one fenced, idempotent campaign progression step."""
        # Step 1: Acquire exclusive fenced lease (non-blocking)
        lease = self.state_store.try_acquire_lease(
            campaign_id=self.campaign_id,
            lease_name="controller",
            owner_id=caller_id,
            ttl_sec=lease_ttl_sec,
        )
        if lease is None:
            return AdvanceResult(outcome="LEASE_HELD")

        renewer = LeaseRenewer(self.state_store, lease, interval_sec=lease_ttl_sec / 3.0)
        renewer.start()
        try:
            # Step 2: Rehydrate deterministic state from snapshot + controller_state
            ckpt = self.state_store.get_campaign_snapshot(self.campaign_id)
            ctrl_state: dict[str, Any] = dict(ckpt.controller_state) if ckpt is not None else {}
            has_checkpoint = ckpt is not None and bool(ctrl_state.get("graph_state"))
            cursor: EventCursor | None = None
            if has_checkpoint and ckpt is not None:
                if ctrl_state.get("cursor_token") is not None:
                    cursor = EventCursor(
                        token=str(ctrl_state["cursor_token"]),
                        store_seq=ctrl_state.get("cursor_store_seq"),
                        shard_watermarks={
                            str(k): str(v)
                            for k, v in ctrl_state.get("cursor_shard_watermarks", {}).items()
                        },
                    )
                else:
                    cursor = ckpt.cursor
            graph = self._restore_graph(ckpt, ctrl_state if has_checkpoint else {})
            if has_checkpoint:
                self.policy.load_state(ctrl_state.get("policy_state", {}))
            dispatched_keys: set[str] = (
                set(ctrl_state.get("dispatched_idempotency_keys", ())) if has_checkpoint else set()
            )
            staged_frontiers: list[Frontier] = (
                [Frontier.from_dict(d) for d in ctrl_state.get("staged_frontiers", ())]
                if has_checkpoint
                else []
            )

            init_pause_for_review = False
            if ckpt is None:
                self._run_campaign_hoisted_prep(lease)
                init_dec = self.policy.initialize(self.campaign_ir, graph)
                init_pause_for_review = init_dec.pause_for_review
                self._register_new_nodes(graph, init_dec.new_nodes, lease)
            elif not has_checkpoint:
                # Crash recovery after CAMPAIGN_CREATED and before first CONTROLLER_CHECKPOINT:
                # replay from cursor=None and re-seed policy/graph without duplicating events.
                init_dec = self.policy.initialize(self.campaign_ir, graph)
                init_pause_for_review = init_dec.pause_for_review
                self._register_new_nodes(
                    graph,
                    init_dec.new_nodes,
                    lease,
                    already_registered=set(ckpt.runs.keys()),
                )

            if ckpt is not None:
                for fa in ckpt.frontiers.values():
                    ikey = fa.metadata.get("idempotency_key")
                    if ikey:
                        dispatched_keys.add(str(ikey))

            renewer.check_alive()

            # Step 3: Read & fold all StateEvents causally after `cursor`
            new_events, next_cursor = self.state_store.read_events_since(
                self.campaign_id, cursor=cursor
            )
            metrics_delta = self._extract_metrics_delta(new_events)
            early_stops: list[EarlyStopDecision] = []
            retries_scheduled: list[str] = []
            now_utc = self._clock()

            for ev in new_events:
                self._apply_event_to_graph(graph, ev, fencing_token=lease.fencing_token)
                et = EventType(ev.event_type)
                if et == EventType.FRONTIER_PUBLISHED:
                    meta_raw = ev.payload.get("metadata")
                    self._apply_frontier_published(
                        graph,
                        frontier_seq=ev.payload.get("frontier_seq"),
                        dispatch_mode=str(ev.payload.get("dispatch_mode", "direct_push")),
                        run_ids=ev.payload.get("run_ids", ()),
                        metadata=meta_raw if isinstance(meta_raw, Mapping) else {},
                        dispatched_keys=dispatched_keys,
                        top_idempotency_key=ev.payload.get("idempotency_key"),
                    )

                # 3a. Live mid-run early-stop evaluation
                if et == EventType.METRIC_STEP and ev.run_id is not None and ev.run_id in graph:
                    node = graph.get_node(ev.run_id)
                    if node.status == RunStatus.RUNNING and ev.attempt is not None:
                        es = self.policy.on_mid_run_metric(
                            ev.run_id,
                            ev.attempt,
                            int(ev.payload.get("step", 0)),
                            dict(ev.payload.get("metrics", {})),
                            graph,
                        )
                        if es is not None:
                            early_stops.append(es)

                # 3b. Attempt completion -> FaultClassifier + RetryPolicyIR
                elif (
                    et == EventType.ATTEMPT_FINISHED
                    and ev.run_id is not None
                    and ev.run_id in graph
                ):
                    node = graph.get_node(ev.run_id)
                    if node.status in (RunStatus.EARLY_STOPPED, RunStatus.CANCELED):
                        continue
                    if (
                        ev.payload.get("early_stopped")
                        or node.run_id in self._early_stop_requested
                    ):
                        node.status = RunStatus.EARLY_STOPPED
                        self.state_store.append_event(
                            self._make_event(
                                EventType.RUN_EARLY_STOPPED,
                                run_id=node.run_id,
                                attempt=node.current_attempt or ev.attempt,
                                payload={"reason": "early_stopped"},
                                fencing_token=lease.fencing_token,
                            )
                        )
                        continue

                    decision = self._fault_evaluator(node, ev)
                    if decision.fault_class is not None:
                        self.state_store.append_event(
                            self._make_event(
                                EventType.FAULT_CLASSIFIED,
                                run_id=node.run_id,
                                attempt=node.current_attempt or ev.attempt,
                                payload={
                                    "fault_class": decision.fault_class.value,
                                    "exit_code": ev.payload.get("exit_code"),
                                    "fault_nodes": list(decision.bad_nodes),
                                    "fault_detail": decision.detail,
                                },
                                fencing_token=lease.fencing_token,
                            )
                        )

                    if decision.action == "RETRY":
                        node.status = RunStatus.RESUMING
                        if decision.is_walltime_chain:
                            node.walltime_chains += 1
                        else:
                            node.infra_retries += 1
                        node.excluded_nodes = tuple(
                            sorted(set(node.excluded_nodes) | set(decision.bad_nodes))
                        )
                        node.not_before_ts = (
                            now_utc + timedelta(seconds=decision.backoff_sec)
                            if decision.backoff_sec > 0.0
                            else None
                        )
                        self.state_store.append_event(
                            self._make_event(
                                EventType.RUN_RESUMING,
                                run_id=node.run_id,
                                attempt=node.current_attempt or ev.attempt,
                                payload={
                                    "next_attempt": node.current_attempt + 1,
                                    "not_before_utc": (
                                        node.not_before_ts.isoformat()
                                        if node.not_before_ts is not None
                                        else None
                                    ),
                                    "excluded_nodes": list(node.excluded_nodes),
                                    "resume_checkpoint_ref": (
                                        node.latest_checkpoint_ref.artifact_id
                                        if node.latest_checkpoint_ref is not None
                                        else None
                                    ),
                                },
                                fencing_token=lease.fencing_token,
                            )
                        )
                        retries_scheduled.append(node.run_id)
                    elif decision.action == "VERIFY":
                        node.status = RunStatus.VERIFYING
                        exp_for_ver = node.resolved_experiment or node.experiment
                        self.state_store.append_event(
                            self._make_event(
                                EventType.RUN_VERIFYING,
                                run_id=node.run_id,
                                attempt=node.current_attempt or ev.attempt,
                                payload={"assertion_count": len(exp_for_ver.assertions)},
                                fencing_token=lease.fencing_token,
                            )
                        )
                    else:
                        node.status = RunStatus.FAILED
                        self.state_store.append_event(
                            self._make_event(
                                EventType.RUN_FAILED,
                                run_id=node.run_id,
                                attempt=node.current_attempt or ev.attempt,
                                payload={
                                    "fault_class": (
                                        decision.fault_class.value
                                        if decision.fault_class is not None
                                        else None
                                    ),
                                    "reason": decision.detail,
                                    "final_attempt": node.current_attempt,
                                },
                                fencing_token=lease.fencing_token,
                            )
                        )

            if ckpt is not None:
                for fa in ckpt.frontiers.values():
                    if fa.metadata.get("idempotency_key"):
                        self._apply_frontier_published(
                            graph,
                            frontier_seq=fa.frontier_seq,
                            dispatch_mode=fa.dispatch_mode,
                            run_ids=fa.run_ids,
                            metadata=fa.metadata,
                            dispatched_keys=dispatched_keys,
                        )

            renewer.check_alive()

            # Step 4: Execute run-scope verification for runs in VERIFYING state
            for node in graph.nodes_in_status(RunStatus.VERIFYING):
                self.lakehouse.compact_run(self.campaign_id, node.run_id)
                exp_for_ver = node.resolved_experiment or node.experiment
                ver_results = self.verifier.verify_run(self.campaign_id, node.run_id, exp_for_ver)
                if ver_results:
                    self.lakehouse.write_assertions(ver_results)
                for res in ver_results:
                    self.state_store.append_event(
                        self._make_event(
                            EventType.ASSERTION_RECORDED,
                            run_id=node.run_id,
                            attempt=node.current_attempt or 1,
                            payload={
                                "assertion_name": getattr(res, "assertion_name", "unknown"),
                                "status": getattr(res, "status", "PASS"),
                            },
                            fencing_token=lease.fencing_token,
                        )
                    )
                passed = all(getattr(r, "status", "PASS") != "FAIL" for r in ver_results)
                node.status = RunStatus.SUCCEEDED if passed else RunStatus.FAILED
                terminal_ev = EventType.RUN_COMPLETED if passed else EventType.RUN_FAILED
                self.state_store.append_event(
                    self._make_event(
                        terminal_ev,
                        run_id=node.run_id,
                        attempt=node.current_attempt or 1,
                        payload={
                            "failed_assertions": [
                                getattr(r, "assertion_name", "unknown")
                                for r in ver_results
                                if getattr(r, "status", "PASS") == "FAIL"
                            ]
                        },
                        fencing_token=lease.fencing_token,
                    )
                )

            # Step 5: Propagate upstream failures to blocked downstream DAG nodes
            for canceled_id in graph.propagate_upstream_failures():
                self.state_store.append_event(
                    self._make_event(
                        EventType.RUN_CANCELED,
                        run_id=canceled_id,
                        attempt=None,
                        payload={"canceled_by": caller_id, "reason": "upstream_dependency_failed"},
                        fencing_token=lease.fencing_token,
                    )
                )

            # Step 6: Step policy & collect new nodes / early-stops / cancellations
            pol_dec = self.policy.step(self.campaign_ir, graph, new_events, metrics_delta)
            self._register_new_nodes(graph, pol_dec.new_nodes, lease)
            early_stops.extend(pol_dec.early_stops)
            pause_requested = init_pause_for_review or pol_dec.pause_for_review

            # Step 7: Propagate Early-Stop & Cancel signals (idempotent)
            issued_es: list[str] = [
                es.run_id for es in early_stops if self._issue_early_stop(graph, es, lease)
            ]
            for cid in pol_dec.cancel_run_ids:
                self._issue_cancel(graph, cid, lease)

            renewer.check_alive()

            # Step 8: Resume already-staged frontiers OR build/stage/dispatch ready frontiers
            dispatched_ids: list[str] = []
            if staged_frontiers:
                if not release_human_gate or not allow_dispatch:
                    self._save_checkpoint(
                        graph, next_cursor, dispatched_keys, staged_frontiers, lease
                    )
                    return AdvanceResult(
                        outcome="AWAITING_HUMAN_GATE",
                        events_processed=len(new_events),
                        cursor=next_cursor,
                    )
                for frontier in staged_frontiers:
                    if frontier.idempotency_key not in dispatched_keys:
                        self._dispatch_frontier(graph, frontier, lease, already_materialized=True)
                        dispatched_keys.add(frontier.idempotency_key)
                        dispatched_ids.append(frontier.frontier_id)
                staged_frontiers = []

            ready = graph.ready_nodes(now=now_utc)
            if ready:
                require_gate = pause_requested and not release_human_gate
                frontiers = self._build_frontiers(graph, ready, require_human_gate=require_gate)
                if require_gate or not allow_dispatch:
                    newly_staged: list[Frontier] = []
                    for frontier in frontiers:
                        if frontier.idempotency_key in dispatched_keys:
                            continue
                        self._staged_plans[frontier.frontier_id] = self._materialize_frontier(
                            frontier
                        )
                        for rid in frontier.run_ids:
                            graph.get_node(rid).status = RunStatus.STAGING
                        self.state_store.append_event(
                            self._make_event(
                                EventType.FRONTIER_STAGED,
                                run_id=None,
                                attempt=None,
                                payload={
                                    "frontier_id": frontier.frontier_id,
                                    "frontier_seq": frontier.frontier_seq,
                                    "target_system": frontier.target_system,
                                    "run_ids": list(frontier.run_ids),
                                    "idempotency_key": frontier.idempotency_key,
                                },
                                fencing_token=lease.fencing_token,
                            )
                        )
                        newly_staged.append(frontier)
                    staged_frontiers.extend(newly_staged)
                    self._save_checkpoint(
                        graph, next_cursor, dispatched_keys, staged_frontiers, lease
                    )
                    return AdvanceResult(
                        outcome="AWAITING_HUMAN_GATE",
                        events_processed=len(new_events),
                        cursor=next_cursor,
                    )

                for frontier in frontiers:
                    if frontier.idempotency_key in dispatched_keys:
                        continue
                    self._dispatch_frontier(graph, frontier, lease, already_materialized=False)
                    dispatched_keys.add(frontier.idempotency_key)
                    dispatched_ids.append(frontier.frontier_id)

            # Step 9: Compact lakehouse batch & check terminal completion
            self.lakehouse.compact_incremental(self.campaign_id)
            if pol_dec.done and graph.all_terminal():
                camp_assertions = self.verifier.verify_campaign(self.campaign_id, self.campaign_ir)
                if camp_assertions:
                    self.lakehouse.write_assertions(camp_assertions)
                self.provenance.seal_campaign_rocrate(self.campaign_id)
                any_run_failed = any(n.status == RunStatus.FAILED for n in graph.nodes())
                assertions_ok = all(
                    getattr(a, "status", "PASS") != "FAIL" for a in camp_assertions
                )
                final_status = "SUCCEEDED" if (assertions_ok and not any_run_failed) else "FAILED"
                self.state_store.append_event(
                    self._make_event(
                        EventType.CAMPAIGN_COMPLETED,
                        run_id=None,
                        attempt=None,
                        payload={"status": final_status},
                        fencing_token=lease.fencing_token,
                    )
                )
                self._save_checkpoint(graph, next_cursor, dispatched_keys, staged_frontiers, lease)
                return AdvanceResult(
                    outcome="COMPLETED" if final_status == "SUCCEEDED" else "FAILED_TERMINAL",
                    events_processed=len(new_events),
                    frontiers_dispatched=tuple(dispatched_ids),
                    early_stops_issued=tuple(issued_es),
                    retries_scheduled=tuple(retries_scheduled),
                    cursor=next_cursor,
                )

            self._save_checkpoint(graph, next_cursor, dispatched_keys, staged_frontiers, lease)
            outcome: AdvanceOutcome = (
                "PROGRESSED"
                if (new_events or dispatched_ids or issued_es or retries_scheduled)
                else "NO_OP"
            )
            return AdvanceResult(
                outcome=outcome,
                events_processed=len(new_events),
                frontiers_dispatched=tuple(dispatched_ids),
                early_stops_issued=tuple(issued_es),
                retries_scheduled=tuple(retries_scheduled),
                cursor=next_cursor,
            )
        finally:
            renewer.stop()
            self.state_store.release_lease(renewer.current_lease)


__all__ = [
    "AdvanceOutcome",
    "AdvanceResult",
    "LeaseRenewer",
    "DefaultFaultEvaluator",
    "CampaignController",
]
