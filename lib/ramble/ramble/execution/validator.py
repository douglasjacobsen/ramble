# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Resource claim registry, topological wrapper sorter, and `ExecutionPlanValidator` (ADR-09)."""

from __future__ import annotations

import heapq
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ramble.execution.errors import PlanValidationError
from ramble.execution.plan import ClaimMode, ExecutionPlan, RankWrapperSpec, ResourceClaim
from ramble.ir import SystemProfileIR


@dataclass(frozen=True)
class ClaimDefinition:
    """Canonical claim specification with default exclusivity mode and remediation advice."""

    claim_key: str
    default_mode: ClaimMode
    description: str
    remediation: str


CANONICAL_CLAIM_REGISTRY: Mapping[str, ClaimDefinition] = {
    "cupti_profiler": ClaimDefinition(
        claim_key="cupti_profiler",
        default_mode="exclusive_per_rank_filter",
        description="NVIDIA CUPTI permits at most one active subscriber per OS process.",
        remediation=(
            "(1) Disable CUDA activity in one profiler, OR "
            "(2) Partition rank_filter onto disjoint ranks "
            "(e.g., 'node_rank==0' vs 'node_rank==1')."
        ),
    ),
    "cpu_pmu_counters": ClaimDefinition(
        claim_key="cpu_pmu_counters",
        default_mode="exclusive_per_rank_filter",
        description="Hardware CPU PMU counters collide when multiplexed by multiple profilers.",
        remediation=(
            "Keep only one hardware PMU profiler active per rank or partition via "
            "disjoint rank_filter."
        ),
    ),
    "roctracer_profiler": ClaimDefinition(
        claim_key="roctracer_profiler",
        default_mode="exclusive_per_rank_filter",
        description="AMD ROCtracer/ROCprofiler permits one active subscriber per OS process.",
        remediation="Disable duplicate ROCm tracing or partition across disjoint ranks.",
    ),
    "mpi_pmpi_hook": ClaimDefinition(
        claim_key="mpi_pmpi_hook",
        default_mode="shared",
        description=(
            "PMPI LD_PRELOAD interposition requires GOTCHA chaining or explicit must_wrap order."
        ),
        remediation="Declare explicit `must_wrap` ordering or enable GOTCHA chaining.",
    ),
    "ld_preload_allocator": ClaimDefinition(
        claim_key="ld_preload_allocator",
        default_mode="exclusive",
        description="Conflicting malloc/free LD_PRELOAD allocators cause immediate crashes.",
        remediation="Select a single memory allocator modifier (e.g., jemalloc OR tcmalloc).",
    ),
    "signal_usr1_handler": ClaimDefinition(
        claim_key="signal_usr1_handler",
        default_mode="exclusive",
        description="Two independent SIGUSR1 handlers race on pre-walltime warning delivery.",
        remediation=(
            "Use the built-in `checkpoint_resume` signal bridge instead of a second USR1 trap."
        ),
    ),
}

BACKEND_CAPABILITIES: Mapping[str, frozenset[str]] = {
    "slurm_pyxis": frozenset(
        {
            "node_sidecar",
            "posix_signals",
            "node_local_scratch",
            "container_pyxis",
            "bad_node_exclude",
            "gang_scheduling",
        }
    ),
    "slurm": frozenset(
        {
            "node_sidecar",
            "posix_signals",
            "node_local_scratch",
            "container_apptainer",
            "bad_node_exclude",
            "gang_scheduling",
        }
    ),
    "flux": frozenset(
        {
            "node_sidecar",
            "posix_signals",
            "node_local_scratch",
            "container_apptainer",
            "bad_node_exclude",
            "gang_scheduling",
            "nested_pilot",
        }
    ),
    "pbs": frozenset(
        {
            "posix_signals",
            "node_local_scratch",
            "container_apptainer",
        }
    ),
    "lsf": frozenset(
        {
            "posix_signals",
            "node_local_scratch",
            "container_apptainer",
        }
    ),
    "k8s_jobset": frozenset(
        {
            "node_sidecar",
            "k8s_init_container",
            "k8s_prestop",
            "posix_signals",
            "container_oci",
            "bad_node_exclude",
            "gang_scheduling",
        }
    ),
    "k8s_pytorchjob": frozenset(
        {
            "node_sidecar",
            "k8s_init_container",
            "k8s_prestop",
            "posix_signals",
            "container_oci",
            "bad_node_exclude",
            "gang_scheduling",
        }
    ),
    "k8s_mpijob": frozenset(
        {
            "node_sidecar",
            "k8s_init_container",
            "k8s_prestop",
            "posix_signals",
            "container_oci",
            "bad_node_exclude",
            "gang_scheduling",
        }
    ),
    "local": frozenset(
        {
            "node_sidecar",
            "posix_signals",
            "node_local_scratch",
        }
    ),
    "cloud_batch": frozenset(
        {
            "posix_signals",
            "container_oci",
            "bad_node_exclude",
        }
    ),
}

_EQ_FILTER_RE = re.compile(r"^(rank|node_rank|local_rank)\s*==\s*(\d+)$")
_RANGE_FILTER_RE = re.compile(r"^(rank|node_rank|local_rank)\s+in\s+(\d+)\.\.(\d+)$")
_SET_FILTER_RE = re.compile(r"^(rank|node_rank|local_rank)\s+in\s*\{([\d,\s]+)\}$")


def _parse_rank_filter(expr: str) -> tuple[str, frozenset[int]] | None:
    """Parse rank filter expression into `(dimension, set_of_indices)`, or `None` if unbounded."""
    cleaned = expr.strip()
    if not cleaned or cleaned == "all":
        return None
    m_eq = _EQ_FILTER_RE.match(cleaned)
    if m_eq:
        return m_eq.group(1), frozenset({int(m_eq.group(2))})
    m_range = _RANGE_FILTER_RE.match(cleaned)
    if m_range:
        start, end = int(m_range.group(2)), int(m_range.group(3))
        if end < start:
            return m_range.group(1), frozenset()
        return m_range.group(1), frozenset(range(start, end + 1))
    m_set = _SET_FILTER_RE.match(cleaned)
    if m_set:
        indices = frozenset(int(x.strip()) for x in m_set.group(2).split(",") if x.strip())
        return m_set.group(1), indices
    return None


def rank_filters_disjoint(scope_a: str, scope_b: str) -> bool:
    """Return True iff `scope_a` and `scope_b` are provably disjoint rank sets."""
    parsed_a = _parse_rank_filter(scope_a)
    parsed_b = _parse_rank_filter(scope_b)
    if parsed_a is None or parsed_b is None:
        return False
    dim_a, set_a = parsed_a
    dim_b, set_b = parsed_b
    if dim_a != dim_b:
        return False
    return set_a.isdisjoint(set_b)


def sort_rank_wrappers(
    wrappers: Sequence[RankWrapperSpec],
    *,
    strict: bool = False,
) -> tuple[tuple[RankWrapperSpec, ...], list[str]]:
    """Deterministically sort `rank_wrappers` via Kahn's sort + `(priority, id)` min-heap."""
    if not wrappers:
        return (), []

    by_id: dict[str, RankWrapperSpec] = {}
    for w in wrappers:
        if not (0 <= w.priority < 100):
            raise PlanValidationError(
                "E_INVALID_WRAPPER_PRIORITY",
                f"RankWrapper {w.wrapper_id!r} has priority={w.priority}; "
                "must be in [0, 99] (100 is strictly reserved for workload_cmd).",
                remediation="Set wrapper priority between 0 and 99.",
            )
        if w.wrapper_id in by_id:
            raise PlanValidationError(
                "E_DUPLICATE_WRAPPER_ID",
                f"Duplicate RankWrapper wrapper_id: {w.wrapper_id!r}.",
                remediation="Assign unique wrapper_id strings to every rank wrapper.",
            )
        by_id[w.wrapper_id] = w

    # Build DAG: edge u -> v means u wraps v (u runs outside/before v)
    adj: dict[str, set[str]] = {wid: set() for wid in by_id}
    indegree: dict[str, int] = dict.fromkeys(by_id, 0)
    explicit_edges: set[tuple[str, str]] = set()

    for w in wrappers:
        for target_id in w.must_wrap:
            if target_id in by_id:
                if target_id not in adj[w.wrapper_id]:
                    adj[w.wrapper_id].add(target_id)
                    indegree[target_id] += 1
                    explicit_edges.add((w.wrapper_id, target_id))
        for outer_id in w.must_be_inside:
            if outer_id in by_id:
                if w.wrapper_id not in adj[outer_id]:
                    adj[outer_id].add(w.wrapper_id)
                    indegree[w.wrapper_id] += 1
                    explicit_edges.add((outer_id, w.wrapper_id))

    # Check for ambiguous duplicate priorities among prefix_argv wrappers lacking an ordering edge
    warnings: list[str] = []
    prefix_by_prio: dict[int, list[RankWrapperSpec]] = {}
    for w in wrappers:
        if w.mode == "prefix_argv":
            prefix_by_prio.setdefault(w.priority, []).append(w)

    for prio, group in sorted(prefix_by_prio.items()):
        if len(group) < 2:
            continue
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                a, b = group[i].wrapper_id, group[j].wrapper_id
                if (a, b) not in explicit_edges and (b, a) not in explicit_edges:
                    msg = (
                        f"AMBIGUOUS_WRAPPER_PRIORITY: prefix_argv wrappers {a!r} and {b!r} "
                        f"share priority={prio} without a must_wrap/must_be_inside constraint."
                    )
                    if strict:
                        raise PlanValidationError(
                            "AMBIGUOUS_WRAPPER_PRIORITY",
                            msg,
                            remediation="Assign distinct priorities or declare `must_wrap`.",
                        )
                    warnings.append(msg)

    # Kahn's topological sort with deterministic min-heap keyed by (priority, wrapper_id)
    heap: list[tuple[int, str]] = [
        (by_id[wid].priority, wid) for wid, deg in indegree.items() if deg == 0
    ]
    heapq.heapify(heap)
    ordered: list[RankWrapperSpec] = []

    while heap:
        _, wid = heapq.heappop(heap)
        ordered.append(by_id[wid])
        for nxt in sorted(adj[wid]):
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                heapq.heappush(heap, (by_id[nxt].priority, nxt))

    if len(ordered) != len(wrappers):
        cyclic = sorted(wid for wid, deg in indegree.items() if deg > 0)
        raise PlanValidationError(
            "WRAPPER_ORDER_CYCLE",
            f"Cyclic must_wrap/must_be_inside dependency detected among rank_wrappers: {cyclic}",
            remediation="Break the cycle in `must_wrap` / `must_be_inside` declarations.",
            details={"cycle_members": cyclic},
        )

    return tuple(ordered), warnings


class ExecutionPlanValidator:
    """Validates all 5 compile-time invariants before submission (RFC 003 Section 3.3)."""

    def __init__(
        self,
        *,
        backend_capabilities: Mapping[str, frozenset[str]] | None = None,
    ) -> None:
        self._backend_capabilities = (
            dict(backend_capabilities)
            if backend_capabilities is not None
            else dict(BACKEND_CAPABILITIES)
        )

    def validate(
        self,
        plan: ExecutionPlan,
        *,
        system_profile: SystemProfileIR | None = None,
        strict: bool = False,
    ) -> list[str]:
        """Validate `plan`; raises `PlanValidationError` on violations, returns warnings."""
        warnings: list[str] = []

        # 1 & 2. Resource claim collisions + auto-derived sidecar port claims
        all_claims: list[ResourceClaim] = list(plan.claims)
        for sidecar in plan.node_sidecars:
            all_claims.extend(
                ResourceClaim(
                    claim_key=f"port:{port}",
                    owner=sidecar.sidecar_id,
                    mode="exclusive",
                    rank_scope="all",
                    reason=f"Sidecar {sidecar.sidecar_id!r} binds node port {port}.",
                )
                for port in sidecar.ports
            )

        by_key: dict[str, list[ResourceClaim]] = {}
        for claim in all_claims:
            by_key.setdefault(claim.claim_key, []).append(claim)

        for claim_key, entries in sorted(by_key.items()):
            canonical_def = CANONICAL_CLAIM_REGISTRY.get(claim_key)
            for i in range(len(entries)):
                for j in range(i + 1, len(entries)):
                    a, b = entries[i], entries[j]
                    if a.owner == b.owner:
                        continue
                    if a.mode == "shared" and b.mode == "shared":
                        continue
                    if (
                        a.mode == "exclusive_per_rank_filter"
                        and b.mode == "exclusive_per_rank_filter"
                        and rank_filters_disjoint(a.rank_scope, b.rank_scope)
                    ):
                        continue
                    remediation = (
                        canonical_def.remediation
                        if canonical_def is not None
                        else (
                            f"Remove one conflicting owner of {claim_key!r} or assign disjoint "
                            "ports / rank filters."
                        )
                    )
                    raise PlanValidationError(
                        "E_CLAIM_CONFLICT",
                        (
                            f"Exclusive resource collision on {claim_key!r} "
                            f"(modes: {a.mode}/{b.mode}) between "
                            f"owner {a.owner!r} (rank_scope={a.rank_scope!r}) and "
                            f"owner {b.owner!r} (rank_scope={b.rank_scope!r})."
                        ),
                        remediation=remediation,
                        details={
                            "claim_key": claim_key,
                            "owners": [a.owner, b.owner],
                            "scopes": [a.rank_scope, b.rank_scope],
                        },
                    )

        # 3. Backend capability enforcement
        backend = plan.outer_launcher.backend_family
        available_caps = set(self._backend_capabilities.get(backend, frozenset()))
        if system_profile is not None:
            available_caps.update(system_profile.extra_capabilities)

        required_caps = set(plan.required_capabilities)
        if plan.node_sidecars:
            required_caps.add("node_sidecar")
        if plan.resources.excluded_nodes:
            required_caps.add("bad_node_exclude")
        if plan.outer_launcher.gang_scheduling.kueue_local_queue:
            required_caps.add("gang_scheduling")

        missing_caps = sorted(required_caps - available_caps)
        if missing_caps:
            raise PlanValidationError(
                "E_MISSING_CAPABILITY",
                (
                    f"Backend {backend!r} lacks required capabilities: "
                    f"{', '.join(missing_caps)}."
                ),
                remediation=(
                    "Select a backend/system profile providing these capabilities or disable "
                    "the modifiers that require them."
                ),
                details={"backend": backend, "missing_capabilities": missing_caps},
            )

        # 4. Wrapper topological integrity & priority bounds
        _, sort_warnings = sort_rank_wrappers(plan.rank_wrappers, strict=strict)
        warnings.extend(sort_warnings)

        # 5. Walltime vs. signal & epilogue budget invariant
        sig = plan.outer_launcher.signal_config
        epilogue_total_timeout = sum(step.timeout_sec for step in plan.epilogue)
        if sig.lead_time_sec > 0 and sig.epilogue_reserve_sec >= sig.lead_time_sec:
            raise PlanValidationError(
                "E_WALLTIME_SIGNAL_BUDGET",
                (
                    f"signal_config.epilogue_reserve_sec ({sig.epilogue_reserve_sec}s) must be "
                    f"strictly less than signal_config.lead_time_sec ({sig.lead_time_sec}s)."
                ),
                remediation="Increase lead_time_sec or reduce epilogue_reserve_sec.",
            )
        if (
            plan.resources.walltime_sec > 0
            and sig.lead_time_sec > 0
            and (sig.lead_time_sec + epilogue_total_timeout) >= plan.resources.walltime_sec
        ):
            raise PlanValidationError(
                "E_WALLTIME_SIGNAL_BUDGET",
                (
                    f"signal_config.lead_time_sec ({sig.lead_time_sec}s) + epilogue total "
                    f"timeout ({epilogue_total_timeout}s) >= walltime_sec "
                    f"({plan.resources.walltime_sec}s)."
                ),
                remediation=(
                    "Increase walltime_sec or reduce signal lead_time_sec / epilogue timeouts."
                ),
            )

        return warnings
