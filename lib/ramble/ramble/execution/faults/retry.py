# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Fault-aware retry decision engine, exponential backoff, and bad-node exclusion (ADR-10)."""

from __future__ import annotations

import json
import random
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from ramble.execution.faults.classifiers import FaultDiagnosis
from ramble.ir import FaultClass, RetryPolicyIR, RunStatus, SystemProfileIR


@dataclass(frozen=True)
class FaultPolicyControls:
    """Operational safety guards layered over RFC 001 `RetryPolicyIR` via `policy.extensions`."""

    max_infra_retries: int = 3
    exclude_scope: Literal["run", "campaign"] = "campaign"
    bad_node_ttl_sec: int = 3600
    max_excluded_nodes_fraction: float = 0.25
    require_checkpoint_for_walltime_chain: bool = True
    min_step_progress_per_chain: int = 1
    retry_unknown_max: int = 0

    @classmethod
    def from_ir(cls, policy: RetryPolicyIR) -> FaultPolicyControls:
        ext_raw = policy.extensions.get("ramble.execution.faults", {})
        ext: Mapping[str, Any] = ext_raw if isinstance(ext_raw, Mapping) else {}
        scope_raw = str(ext.get("exclude_scope", "campaign"))
        scope: Literal["run", "campaign"] = "run" if scope_raw == "run" else "campaign"
        return cls(
            max_infra_retries=int(ext.get("max_infra_retries", 3)),
            exclude_scope=scope,
            bad_node_ttl_sec=int(ext.get("bad_node_ttl_sec", 3600)),
            max_excluded_nodes_fraction=float(ext.get("max_excluded_nodes_fraction", 0.25)),
            require_checkpoint_for_walltime_chain=bool(
                ext.get("require_checkpoint_for_walltime_chain", True)
            ),
            min_step_progress_per_chain=int(ext.get("min_step_progress_per_chain", 1)),
            retry_unknown_max=int(ext.get("retry_unknown_max", 0)),
        )


@dataclass(frozen=True)
class ExcludedNodeEntry:
    """Single TTL-bounded bad-node exclusion record."""

    node: str
    campaign_id: str
    run_id: str
    fault_class: FaultClass
    reason: str
    added_at: float
    expires_at: float


class ExcludedNodeRegistry:
    """Tracks bad/faulty compute nodes with TTL expiration and circuit-breaker guards."""

    def __init__(self) -> None:
        self._entries: list[ExcludedNodeEntry] = []

    def add_nodes(
        self,
        nodes: Sequence[str],
        *,
        campaign_id: str,
        run_id: str,
        fault_class: FaultClass,
        reason: str = "",
        ttl_sec: int = 3600,
        now: float | None = None,
    ) -> tuple[ExcludedNodeEntry, ...]:
        ts = time.time() if now is None else now
        added: list[ExcludedNodeEntry] = []
        for node in sorted(set(nodes)):
            if not node:
                continue
            entry = ExcludedNodeEntry(
                node=node,
                campaign_id=campaign_id,
                run_id=run_id,
                fault_class=fault_class,
                reason=reason,
                added_at=ts,
                expires_at=ts + ttl_sec,
            )
            self._entries.append(entry)
            added.append(entry)
        return tuple(added)

    def purge_expired(self, *, now: float | None = None) -> int:
        ts = time.time() if now is None else now
        before = len(self._entries)
        self._entries = [e for e in self._entries if e.expires_at > ts]
        return before - len(self._entries)

    def active_nodes(
        self,
        *,
        campaign_id: str,
        run_id: str = "",
        scope: Literal["run", "campaign"] = "campaign",
        now: float | None = None,
    ) -> tuple[str, ...]:
        ts = time.time() if now is None else now
        nodes: set[str] = set()
        for e in self._entries:
            if e.expires_at <= ts:
                continue
            if e.campaign_id != campaign_id:
                continue
            if scope == "run" and run_id and e.run_id != run_id:
                continue
            nodes.add(e.node)
        return tuple(sorted(nodes))

    def would_trip_circuit_breaker(
        self,
        candidate_nodes: Sequence[str],
        *,
        total_nodes: int | None,
        max_fraction: float,
        campaign_id: str,
        run_id: str = "",
        scope: Literal["run", "campaign"] = "campaign",
        now: float | None = None,
    ) -> bool:
        if total_nodes is None or total_nodes <= 0:
            return False
        current = set(
            self.active_nodes(campaign_id=campaign_id, run_id=run_id, scope=scope, now=now)
        )
        projected = current | set(candidate_nodes)
        return (len(projected) / float(total_nodes)) > max_fraction

    def to_json(self) -> str:
        data = [
            {
                "node": e.node,
                "campaign_id": e.campaign_id,
                "run_id": e.run_id,
                "fault_class": e.fault_class.value,
                "reason": e.reason,
                "added_at": e.added_at,
                "expires_at": e.expires_at,
            }
            for e in self._entries
        ]
        return json.dumps(data, sort_keys=True, indent=2)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json(), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> ExcludedNodeRegistry:
        reg = cls()
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        for item in raw:
            reg._entries.append(
                ExcludedNodeEntry(
                    node=str(item["node"]),
                    campaign_id=str(item["campaign_id"]),
                    run_id=str(item["run_id"]),
                    fault_class=FaultClass(item["fault_class"]),
                    reason=str(item.get("reason", "")),
                    added_at=float(item["added_at"]),
                    expires_at=float(item["expires_at"]),
                )
            )
        return reg


@dataclass(frozen=True)
class RetryDecision:
    """Outcome of `RetryDecisionEngine.decide()` governing attempt+1 scheduling."""

    should_retry: bool
    target_status: RunStatus
    next_attempt: int | None = None
    delay_sec: float = 0.0
    not_before_ts: float | None = None
    exclude_nodes: tuple[str, ...] = ()
    reason: str = ""
    error_code: str | None = None
    consumes_walltime_chain: bool = False
    consumes_infra_retry: bool = False
    consumes_unknown_retry: bool = False


class RetryDecisionEngine:
    """Evaluates fault diagnoses against `RetryPolicyIR`, budgets, and exclusion breakers."""

    def decide(
        self,
        diagnosis: FaultDiagnosis,
        *,
        current_attempt: int,
        walltime_chains_used: int = 0,
        infra_retries_used: int = 0,
        unknown_retries_used: int = 0,
        policy: RetryPolicyIR,
        excluded_registry: ExcludedNodeRegistry | None = None,
        system_profile: SystemProfileIR | None = None,
        campaign_id: str = "",
        run_id: str = "",
        checkpoint_saved_in_attempt: bool = False,
        last_checkpoint_step: int | None = None,
        new_checkpoint_step: int | None = None,
        now: float | None = None,
        rng: random.Random | None = None,
    ) -> RetryDecision:
        """Compute deterministic retry/chaining/fail-fast decision for a terminated attempt."""
        ts = time.time() if now is None else now
        controls = FaultPolicyControls.from_ir(policy)
        fault = diagnosis.fault_class

        # 1. Non-retryable or explicit fail_fast (with optional UNKNOWN exploratory retry)
        if fault == FaultClass.UNKNOWN:
            if (
                controls.retry_unknown_max <= 0
                or unknown_retries_used >= controls.retry_unknown_max
                or fault in policy.non_retryable_faults
            ):
                return RetryDecision(
                    should_retry=False,
                    target_status=RunStatus.FAILED,
                    reason="unknown_fault_not_retryable",
                )
        else:
            if (
                fault in policy.non_retryable_faults
                or fault not in policy.retryable_faults
                or diagnosis.recommended_action == "fail_fast"
            ):
                return RetryDecision(
                    should_retry=False,
                    target_status=RunStatus.FAILED,
                    reason=f"non_retryable_fault:{fault.value}",
                )

        # 2. Global attempt cap
        if current_attempt >= policy.max_attempts:
            return RetryDecision(
                should_retry=False,
                target_status=RunStatus.FAILED,
                reason="max_attempts_reached",
                error_code="E_MAX_ATTEMPTS_REACHED",
            )

        # 3. Walltime chaining (separate budget from infra_retries, 0s backoff)
        if fault == FaultClass.WALLTIME_LIMIT:
            if not policy.walltime_chaining:
                return RetryDecision(
                    should_retry=False,
                    target_status=RunStatus.FAILED,
                    reason="walltime_chaining_disabled",
                )
            if walltime_chains_used >= policy.max_walltime_chains:
                return RetryDecision(
                    should_retry=False,
                    target_status=RunStatus.FAILED,
                    reason="max_walltime_chains_exhausted",
                    error_code="E_WALLTIME_CHAIN_EXHAUSTED",
                )
            if controls.require_checkpoint_for_walltime_chain:
                if not checkpoint_saved_in_attempt:
                    return RetryDecision(
                        should_retry=False,
                        target_status=RunStatus.FAILED,
                        reason="zero_checkpoint_progress_no_checkpoint_saved",
                        error_code="E_ZERO_CHECKPOINT_PROGRESS",
                    )
                if last_checkpoint_step is not None and new_checkpoint_step is not None:
                    if (
                        new_checkpoint_step - last_checkpoint_step
                    ) < controls.min_step_progress_per_chain:
                        return RetryDecision(
                            should_retry=False,
                            target_status=RunStatus.FAILED,
                            reason=(
                                f"zero_checkpoint_progress: step {new_checkpoint_step} did not "
                                f"advance by >= {controls.min_step_progress_per_chain} over "
                                f"{last_checkpoint_step}"
                            ),
                            error_code="E_ZERO_CHECKPOINT_PROGRESS",
                        )

            active_excl = (
                excluded_registry.active_nodes(
                    campaign_id=campaign_id,
                    run_id=run_id,
                    scope=controls.exclude_scope,
                    now=ts,
                )
                if excluded_registry is not None
                else ()
            )
            return RetryDecision(
                should_retry=True,
                target_status=RunStatus.RESUMING,
                next_attempt=current_attempt + 1,
                delay_sec=0.0,
                not_before_ts=ts,
                exclude_nodes=active_excl,
                reason="walltime_chain_continue",
                consumes_walltime_chain=True,
            )

        # 4. Infra / preemption / exploratory UNKNOWN retry with exponential backoff + jitter
        if fault != FaultClass.UNKNOWN and infra_retries_used >= controls.max_infra_retries:
            return RetryDecision(
                should_retry=False,
                target_status=RunStatus.FAILED,
                reason="max_infra_retries_exhausted",
                error_code="E_INFRA_RETRIES_EXHAUSTED",
            )

        exclude_nodes: tuple[str, ...] = ()
        if (
            policy.exclude_faulty_nodes
            and diagnosis.recommended_action == "retry_exclude_nodes"
            and diagnosis.suspect_nodes
        ):
            total_nodes = (
                system_profile.hardware.total_nodes if system_profile is not None else None
            )
            if excluded_registry is not None:
                if excluded_registry.would_trip_circuit_breaker(
                    diagnosis.suspect_nodes,
                    total_nodes=total_nodes,
                    max_fraction=controls.max_excluded_nodes_fraction,
                    campaign_id=campaign_id,
                    run_id=run_id,
                    scope=controls.exclude_scope,
                    now=ts,
                ):
                    return RetryDecision(
                        should_retry=False,
                        target_status=RunStatus.FAILED,
                        reason="bad_node_exclusion_circuit_breaker_tripped",
                        error_code="E_EXCLUSION_BREAKER_TRIPPED",
                    )
                excluded_registry.add_nodes(
                    diagnosis.suspect_nodes,
                    campaign_id=campaign_id,
                    run_id=run_id,
                    fault_class=fault,
                    reason=diagnosis.summary,
                    ttl_sec=controls.bad_node_ttl_sec,
                    now=ts,
                )
                exclude_nodes = excluded_registry.active_nodes(
                    campaign_id=campaign_id,
                    run_id=run_id,
                    scope=controls.exclude_scope,
                    now=ts,
                )
            else:
                if (
                    total_nodes is not None
                    and total_nodes > 0
                    and (len(diagnosis.suspect_nodes) / float(total_nodes))
                    > controls.max_excluded_nodes_fraction
                ):
                    return RetryDecision(
                        should_retry=False,
                        target_status=RunStatus.FAILED,
                        reason="bad_node_exclusion_circuit_breaker_tripped",
                        error_code="E_EXCLUSION_BREAKER_TRIPPED",
                    )
                exclude_nodes = diagnosis.suspect_nodes
        elif excluded_registry is not None:
            exclude_nodes = excluded_registry.active_nodes(
                campaign_id=campaign_id,
                run_id=run_id,
                scope=controls.exclude_scope,
                now=ts,
            )

        retry_exponent = (
            unknown_retries_used if fault == FaultClass.UNKNOWN else infra_retries_used
        )
        base_delay = min(
            policy.backoff_max_sec,
            policy.backoff_initial_sec * (policy.backoff_multiplier**retry_exponent),
        )
        rand = rng or random.Random()
        if policy.jitter_ratio > 0.0 and base_delay > 0.0:
            factor = rand.uniform(1.0 - policy.jitter_ratio, 1.0 + policy.jitter_ratio)
            delay_sec = max(0.0, base_delay * factor)
        else:
            delay_sec = max(0.0, base_delay)

        return RetryDecision(
            should_retry=True,
            target_status=RunStatus.RESUMING,
            next_attempt=current_attempt + 1,
            delay_sec=delay_sec,
            not_before_ts=ts + delay_sec,
            exclude_nodes=exclude_nodes,
            reason=f"retry_{fault.value.lower()}",
            consumes_infra_retry=(fault != FaultClass.UNKNOWN),
            consumes_unknown_retry=(fault == FaultClass.UNKNOWN),
        )
