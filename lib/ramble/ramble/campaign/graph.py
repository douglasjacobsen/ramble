# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Incremental CampaignGraph, Frontier model, and ArtifactBinding resolution (ADR-03)."""

from __future__ import annotations

import fnmatch
import hashlib
import operator
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Any, Literal

from ramble.campaign.contracts import (
    SCHEMA_VERSION,
    is_terminal_status,
)
from ramble.ir import (
    ArtifactRefIR,
    ExperimentIR,
    RunStatus,
    canonical_dumps,
)

CampaignModeStr = Literal["matrix", "dag", "policy"]
DispatchStrategy = Literal["bulk_array", "jobset", "pilot_subtask", "individual"]
FailurePolicy = Literal["fail_fast", "continue_independent", "allow_partial"]


def compute_frontier_idempotency_key(
    campaign_id: str,
    frontier_seq: int,
    attempts: Mapping[str, int],
) -> str:
    """Compute deterministic RFC 004 frontier idempotency key.

    Formula: sha256(canonical_json([campaign_id, frontier_seq, sorted((run_id, attempt))]))
    """
    payload = [
        campaign_id,
        int(frontier_seq),
        [[rid, int(att)] for rid, att in sorted(attempts.items())],
    ]
    digest = hashlib.sha256(canonical_dumps(payload).encode("utf-8")).hexdigest()
    return f"sha256:{digest}"


@dataclass(frozen=True)
class ArtifactBinding:
    """Late-bound input reference resolved from upstream run artifact(s) when deps succeed."""

    input_key: str
    source_run_ids: tuple[str, ...]
    role: str
    selector: str = "latest"
    required: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_key": self.input_key,
            "source_run_ids": list(self.source_run_ids),
            "role": self.role,
            "selector": self.selector,
            "required": self.required,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ArtifactBinding:
        return cls(
            input_key=str(data["input_key"]),
            source_run_ids=tuple(str(r) for r in data.get("source_run_ids", ())),
            role=str(data["role"]),
            selector=str(data.get("selector", "latest")),
            required=bool(data.get("required", True)),
        )


@dataclass
class RunNode:
    """Mutable execution vertex in CampaignGraph representing one logical run_id."""

    run_id: str
    experiment: ExperimentIR
    stage_id: str | None = None
    depends_on: tuple[str, ...] = ()
    input_bindings: tuple[ArtifactBinding, ...] = ()
    parent_run_id: str | None = None
    status: RunStatus = RunStatus.PENDING
    current_attempt: int = 0
    frontier_seq: int | None = None
    priority: int = 0
    excluded_nodes: tuple[str, ...] = ()
    latest_checkpoint_ref: ArtifactRefIR | None = None
    not_before_ts: datetime | None = None
    resolved_experiment: ExperimentIR | None = None
    tags: dict[str, str] = field(default_factory=dict)
    walltime_chains: int = 0
    infra_retries: int = 0
    last_checkpoint_step: int = -1

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "experiment": self.experiment.to_dict(),
            "stage_id": self.stage_id,
            "depends_on": list(self.depends_on),
            "input_bindings": [b.to_dict() for b in self.input_bindings],
            "parent_run_id": self.parent_run_id,
            "status": self.status.value,
            "current_attempt": self.current_attempt,
            "frontier_seq": self.frontier_seq,
            "priority": self.priority,
            "excluded_nodes": list(self.excluded_nodes),
            "latest_checkpoint_ref": (
                self.latest_checkpoint_ref.to_dict()
                if self.latest_checkpoint_ref is not None
                else None
            ),
            "not_before_ts": (
                self.not_before_ts.isoformat() if self.not_before_ts is not None else None
            ),
            "resolved_experiment": (
                self.resolved_experiment.to_dict()
                if self.resolved_experiment is not None
                else None
            ),
            "tags": dict(self.tags),
            "walltime_chains": self.walltime_chains,
            "infra_retries": self.infra_retries,
            "last_checkpoint_step": self.last_checkpoint_step,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RunNode:
        not_before_raw = data.get("not_before_ts")
        not_before = datetime.fromisoformat(not_before_raw) if not_before_raw else None
        ckpt_raw = data.get("latest_checkpoint_ref")
        resolved_raw = data.get("resolved_experiment")
        return cls(
            run_id=str(data["run_id"]),
            experiment=ExperimentIR.from_dict(data["experiment"]),
            stage_id=data.get("stage_id"),
            depends_on=tuple(str(d) for d in data.get("depends_on", ())),
            input_bindings=tuple(
                ArtifactBinding.from_dict(b) for b in data.get("input_bindings", ())
            ),
            parent_run_id=data.get("parent_run_id"),
            status=RunStatus(data.get("status", RunStatus.PENDING.value)),
            current_attempt=int(data.get("current_attempt", 0)),
            frontier_seq=data.get("frontier_seq"),
            priority=int(data.get("priority", 0)),
            excluded_nodes=tuple(str(n) for n in data.get("excluded_nodes", ())),
            latest_checkpoint_ref=(
                ArtifactRefIR.from_dict(ckpt_raw) if ckpt_raw is not None else None
            ),
            not_before_ts=not_before,
            resolved_experiment=(
                ExperimentIR.from_dict(resolved_raw) if resolved_raw is not None else None
            ),
            tags=dict(data.get("tags", {})),
            walltime_chains=int(data.get("walltime_chains", 0)),
            infra_retries=int(data.get("infra_retries", 0)),
            last_checkpoint_step=int(data.get("last_checkpoint_step", -1)),
        )


@dataclass(frozen=True)
class Frontier:
    """Immutable batch of ready, fully bound experiments dispatched as a single wave."""

    schema_version: str
    frontier_id: str
    campaign_id: str
    frontier_seq: int
    mode: CampaignModeStr
    target_system: str
    run_ids: tuple[str, ...]
    attempts: dict[str, int]
    experiments: tuple[ExperimentIR, ...]
    env_hashes: frozenset[str]
    dispatch_strategy: DispatchStrategy
    idempotency_key: str
    require_human_gate: bool = False
    stage_id: str | None = None
    created_at_ns: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "frontier_id": self.frontier_id,
            "campaign_id": self.campaign_id,
            "frontier_seq": self.frontier_seq,
            "mode": self.mode,
            "target_system": self.target_system,
            "run_ids": list(self.run_ids),
            "attempts": dict(self.attempts),
            "experiments": [e.to_dict() for e in self.experiments],
            "env_hashes": sorted(self.env_hashes),
            "dispatch_strategy": self.dispatch_strategy,
            "idempotency_key": self.idempotency_key,
            "require_human_gate": self.require_human_gate,
            "stage_id": self.stage_id,
            "created_at_ns": self.created_at_ns,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Frontier:
        return cls(
            schema_version=str(data.get("schema_version", SCHEMA_VERSION)),
            frontier_id=str(data["frontier_id"]),
            campaign_id=str(data["campaign_id"]),
            frontier_seq=int(data["frontier_seq"]),
            mode=data["mode"],
            target_system=str(data["target_system"]),
            run_ids=tuple(str(r) for r in data["run_ids"]),
            attempts={str(k): int(v) for k, v in data["attempts"].items()},
            experiments=tuple(ExperimentIR.from_dict(e) for e in data["experiments"]),
            env_hashes=frozenset(str(h) for h in data["env_hashes"]),
            dispatch_strategy=data["dispatch_strategy"],
            idempotency_key=str(data["idempotency_key"]),
            require_human_gate=bool(data.get("require_human_gate", False)),
            stage_id=data.get("stage_id"),
            created_at_ns=int(data.get("created_at_ns", 0)),
        )


@dataclass(frozen=True)
class EarlyStopDecision:
    """Policy directive to gracefully early-stop an active trial."""

    run_id: str
    attempt: int
    reason: str
    graceful: bool = True
    grace_period_sec: int = 60


@dataclass(frozen=True)
class PolicyDecision:
    """Result returned by `CampaignPolicy.initialize()` and `CampaignPolicy.step()`."""

    new_nodes: tuple[RunNode, ...] = ()
    early_stops: tuple[EarlyStopDecision, ...] = ()
    cancel_run_ids: tuple[str, ...] = ()
    pause_for_review: bool = False
    checkpoint_state: dict[str, Any] = field(default_factory=dict)
    done: bool = False


@dataclass(frozen=True)
class MetricsDelta:
    """Incremental summary and time-series metrics observed since last advance() cursor."""

    completed_summaries: dict[str, dict[str, float]] = field(default_factory=dict)
    latest_steps: dict[str, list[tuple[int, dict[str, float]]]] = field(default_factory=dict)


class CampaignGraph:
    """Incremental DAG of RunNodes supporting static upfront loading and dynamic insertion.

    Maintains O(V+E) acyclicity guarantees and deterministic ready-frontier ordering.
    """

    def __init__(
        self,
        campaign_id: str,
        failure_policy: FailurePolicy = "continue_independent",
    ) -> None:
        self.campaign_id = campaign_id
        self.failure_policy: FailurePolicy = failure_policy
        self._nodes: dict[str, RunNode] = {}
        self._dependents: dict[str, set[str]] = {}

    def __len__(self) -> int:
        return len(self._nodes)

    def __contains__(self, run_id: str) -> bool:
        return run_id in self._nodes

    def get_node(self, run_id: str) -> RunNode:
        return self._nodes[run_id]

    def nodes(self) -> list[RunNode]:
        return list(self._nodes.values())

    def nodes_in_status(self, status: RunStatus) -> list[RunNode]:
        return [n for n in self._nodes.values() if n.status == status]

    def dependents(self, run_id: str) -> set[str]:
        return set(self._dependents.get(run_id, set()))

    def add_node(self, node: RunNode) -> None:
        """Insert a RunNode; rejects duplicate run_ids or missing dependencies."""
        if node.run_id in self._nodes:
            raise ValueError(f"Duplicate run_id in CampaignGraph: {node.run_id}")
        for dep in node.depends_on:
            if dep == node.run_id:
                raise ValueError(f"Self-dependency cycle detected on {node.run_id}")
            if dep not in self._nodes:
                raise KeyError(f"Dependency '{dep}' must exist before adding '{node.run_id}'")
        self._nodes[node.run_id] = node
        self._dependents.setdefault(node.run_id, set())
        for dep in node.depends_on:
            self._dependents.setdefault(dep, set()).add(node.run_id)

    def add_edge(self, upstream_run_id: str, downstream_run_id: str) -> None:
        """Add dependency edge with explicit DFS cycle detection."""
        if upstream_run_id not in self._nodes:
            raise KeyError(f"Unknown upstream run_id: {upstream_run_id}")
        if downstream_run_id not in self._nodes:
            raise KeyError(f"Unknown downstream run_id: {downstream_run_id}")
        if upstream_run_id == downstream_run_id or self._is_reachable(
            downstream_run_id, upstream_run_id
        ):
            raise ValueError(f"Cycle detected: {upstream_run_id} -> {downstream_run_id}")
        node = self._nodes[downstream_run_id]
        if upstream_run_id not in node.depends_on:
            node.depends_on = (*node.depends_on, upstream_run_id)
            self._dependents.setdefault(upstream_run_id, set()).add(downstream_run_id)

    def _required_deps(self, node: RunNode) -> set[str]:
        """Return upstream run_ids whose failure blocks `node`."""
        if self.failure_policy != "allow_partial":
            return set(node.depends_on)
        required_sources = {
            src for b in node.input_bindings if b.required for src in b.source_run_ids
        }
        return set(node.depends_on) & required_sources

    def ready_nodes(
        self,
        *,
        max_count: int | None = None,
        system: str | None = None,
        now: datetime | None = None,
    ) -> list[RunNode]:
        """Return nodes eligible for immediate dispatch.

        Eligible nodes are:
          - status == PENDING and all depends_on are SUCCEEDED (or satisfied under allow_partial),
          - OR status == RESUMING whose retry backoff window (`not_before_ts`) has elapsed.
        Sorted deterministically by (-priority, stage_id or '', run_id).
        """
        ref_now = now or datetime.now(timezone.utc)
        ready: list[RunNode] = []
        for node in self._nodes.values():
            if system is not None and node.experiment.system.name != system:
                continue
            if node.status == RunStatus.RESUMING:
                if node.not_before_ts is None or ref_now >= node.not_before_ts:
                    ready.append(node)
            elif node.status == RunStatus.PENDING:
                if not node.depends_on:
                    ready.append(node)
                elif self.failure_policy != "allow_partial":
                    if all(self._nodes[d].status == RunStatus.SUCCEEDED for d in node.depends_on):
                        ready.append(node)
                else:
                    all_terminal = all(
                        is_terminal_status(self._nodes[d].status) for d in node.depends_on
                    )
                    req_deps = self._required_deps(node)
                    req_ok = all(self._nodes[d].status == RunStatus.SUCCEEDED for d in req_deps)
                    all_optional_bindings = bool(node.input_bindings) and all(
                        not b.required for b in node.input_bindings
                    )
                    any_ok = any(
                        self._nodes[d].status == RunStatus.SUCCEEDED for d in node.depends_on
                    )
                    if all_terminal and req_ok and (any_ok or all_optional_bindings):
                        ready.append(node)
        ready.sort(key=lambda n: (-n.priority, n.stage_id or "", n.run_id))
        return ready[:max_count] if max_count is not None else ready

    def propagate_upstream_failures(self) -> list[str]:
        """Mark downstream PENDING nodes CANCELED when required upstream dependencies fail."""
        canceled: list[str] = []
        if self.failure_policy == "fail_fast" and any(
            n.status == RunStatus.FAILED for n in self._nodes.values()
        ):
            for node in sorted(self._nodes.values(), key=lambda n: n.run_id):
                if node.status == RunStatus.PENDING:
                    node.status = RunStatus.CANCELED
                    canceled.append(node.run_id)
            return canceled

        bad_states = {RunStatus.FAILED, RunStatus.CANCELED, RunStatus.EARLY_STOPPED}
        changed = True
        while changed:
            changed = False
            for node in sorted(self._nodes.values(), key=lambda n: n.run_id):
                if node.status != RunStatus.PENDING or not node.depends_on:
                    continue
                req_deps = self._required_deps(node)
                required_failed = any(self._nodes[d].status in bad_states for d in req_deps)
                partial_exhausted = False
                if self.failure_policy == "allow_partial" and not required_failed:
                    all_optional_bindings = bool(node.input_bindings) and all(
                        not b.required for b in node.input_bindings
                    )
                    if not all_optional_bindings and all(
                        self._nodes[d].status in bad_states for d in node.depends_on
                    ):
                        partial_exhausted = True
                if required_failed or partial_exhausted:
                    node.status = RunStatus.CANCELED
                    canceled.append(node.run_id)
                    changed = True
        return canceled

    def all_terminal(self) -> bool:
        return all(is_terminal_status(n.status) for n in self._nodes.values())

    def active_count(self) -> int:
        return sum(
            1
            for n in self._nodes.values()
            if not is_terminal_status(n.status) and n.status != RunStatus.PENDING
        )

    def topological_order(self) -> list[str]:
        """Return deterministic topological ordering of all run_ids."""
        in_deg: dict[str, int] = {rid: len(n.depends_on) for rid, n in self._nodes.items()}
        queue = sorted(rid for rid, deg in in_deg.items() if deg == 0)
        order: list[str] = []
        while queue:
            cur = queue.pop(0)
            order.append(cur)
            for dep in sorted(self._dependents.get(cur, set())):
                in_deg[dep] -= 1
                if in_deg[dep] == 0:
                    queue.append(dep)
                    queue.sort()
        if len(order) != len(self._nodes):
            raise ValueError("Cycle detected in CampaignGraph")
        return order

    def dump_state(self) -> dict[str, Any]:
        return {
            "campaign_id": self.campaign_id,
            "failure_policy": self.failure_policy,
            "nodes": [self._nodes[rid].to_dict() for rid in self.topological_order()],
        }

    @classmethod
    def restore_state(cls, data: Mapping[str, Any]) -> CampaignGraph:
        graph = cls(
            campaign_id=str(data["campaign_id"]),
            failure_policy=data.get("failure_policy", "continue_independent"),
        )
        for node_dict in data.get("nodes", ()):
            graph.add_node(RunNode.from_dict(node_dict))
        return graph

    def _is_reachable(self, src: str, dst: str) -> bool:
        stack, seen = [src], set()
        while stack:
            cur = stack.pop()
            if cur == dst:
                return True
            if cur not in seen:
                seen.add(cur)
                stack.extend(self._dependents.get(cur, ()))
        return False


def resolve_artifact_bindings(
    node: RunNode,
    artifacts_by_run: Mapping[str, Sequence[ArtifactRefIR]],
    metrics_by_run: Mapping[str, Mapping[str, float]] | None = None,
) -> ExperimentIR:
    """Resolve `input_bindings` against upstream artifacts into a concrete ExperimentIR.

    Supports selectors:
      - ``"latest"``: newest matching artifact across source runs
      - ``"all"``: list of all matching artifact URIs (fan-in reduce)
      - ``"name:<glob>"``: matching artifact_id or uri basename via fnmatch
      - ``"best:<metric>"`` / ``"best_min:<metric>"``: artifact optimizing metric
    """
    if not node.input_bindings:
        return node.experiment

    resolved_params: dict[str, Any] = dict(node.experiment.params)
    extra_inputs: list[ArtifactRefIR] = list(node.experiment.workload.inputs)
    metrics_map = metrics_by_run or {}

    for binding in node.input_bindings:
        candidates: list[tuple[str, ArtifactRefIR]] = []
        for src_rid in binding.source_run_ids:
            candidates.extend(
                (src_rid, art)
                for art in artifacts_by_run.get(src_rid, ())
                if art.role.value == binding.role
            )

        selected: list[ArtifactRefIR] = []
        sel = binding.selector
        if sel == "all":
            selected = [art for _, art in candidates]
        elif sel == "latest":
            if candidates:
                selected = [candidates[-1][1]]
        elif sel.startswith("name:"):
            pattern = sel[len("name:") :]
            for _, art in candidates:
                basename = art.uri.rsplit("/", 1)[-1]
                if fnmatch.fnmatch(art.artifact_id, pattern) or fnmatch.fnmatch(basename, pattern):
                    selected.append(art)
            if selected:
                selected = [selected[-1]]
        elif sel.startswith(("best:", "best_min:")):
            minimize = sel.startswith("best_min:")
            metric_name = sel.split(":", 1)[1]
            scored: list[tuple[float, ArtifactRefIR]] = []
            for src_rid, art in candidates:
                val = metrics_map.get(src_rid, {}).get(metric_name)
                if val is not None:
                    scored.append((float(val), art))
            if scored:
                scored.sort(key=operator.itemgetter(0), reverse=not minimize)
                selected = [scored[0][1]]
            elif candidates:
                selected = [candidates[-1][1]]
        else:
            if candidates:
                selected = [candidates[-1][1]]

        if not selected:
            if binding.required:
                raise LookupError(
                    f"Required ArtifactBinding '{binding.input_key}' (role={binding.role!r}) "
                    f"for run '{node.run_id}' found no artifacts from {binding.source_run_ids}"
                )
            resolved_params[binding.input_key] = None
            continue

        if sel == "all":
            resolved_params[binding.input_key] = [art.uri for art in selected]
        else:
            resolved_params[binding.input_key] = selected[0].uri
        extra_inputs.extend(selected)

    new_workload = replace(node.experiment.workload, inputs=tuple(extra_inputs))
    return replace(node.experiment, workload=new_workload, params=resolved_params)


__all__ = [
    "CampaignModeStr",
    "DispatchStrategy",
    "FailurePolicy",
    "compute_frontier_idempotency_key",
    "ArtifactBinding",
    "RunNode",
    "Frontier",
    "EarlyStopDecision",
    "PolicyDecision",
    "MetricsDelta",
    "CampaignGraph",
    "resolve_artifact_bindings",
]
