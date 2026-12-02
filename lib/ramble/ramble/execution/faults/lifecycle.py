# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Logical `run_id` vs. physical `attempt` lifecycle state machine (all 13 `RunStatus`es)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from ramble.execution.faults.classifiers import FaultDiagnosis
from ramble.execution.faults.retry import RetryDecision
from ramble.ir import FaultClass, RunStatus

TERMINAL_STATUSES: frozenset[RunStatus] = frozenset(
    {
        RunStatus.SUCCEEDED,
        RunStatus.FAILED,
        RunStatus.EARLY_STOPPED,
        RunStatus.CANCELED,
    }
)

ALLOWED_TRANSITIONS: Mapping[RunStatus, frozenset[RunStatus]] = {
    RunStatus.PENDING: frozenset({RunStatus.STAGING, RunStatus.CANCELED}),
    RunStatus.STAGING: frozenset({RunStatus.QUEUED, RunStatus.FAILED, RunStatus.CANCELED}),
    RunStatus.QUEUED: frozenset(
        {RunStatus.RUNNING, RunStatus.EARLY_STOPPED, RunStatus.CANCELED, RunStatus.FAILED}
    ),
    RunStatus.RUNNING: frozenset(
        {
            RunStatus.VERIFYING,
            RunStatus.WALLTIME_LIMIT,
            RunStatus.PREEMPTED,
            RunStatus.HW_FAULT,
            RunStatus.RESUMING,
            RunStatus.FAILED,
            RunStatus.EARLY_STOPPED,
            RunStatus.CANCELED,
        }
    ),
    RunStatus.WALLTIME_LIMIT: frozenset(
        {RunStatus.RESUMING, RunStatus.FAILED, RunStatus.CANCELED}
    ),
    RunStatus.PREEMPTED: frozenset({RunStatus.RESUMING, RunStatus.FAILED, RunStatus.CANCELED}),
    RunStatus.HW_FAULT: frozenset({RunStatus.RESUMING, RunStatus.FAILED, RunStatus.CANCELED}),
    RunStatus.RESUMING: frozenset({RunStatus.QUEUED, RunStatus.CANCELED, RunStatus.FAILED}),
    RunStatus.VERIFYING: frozenset({RunStatus.SUCCEEDED, RunStatus.FAILED, RunStatus.CANCELED}),
    RunStatus.SUCCEEDED: frozenset(),
    RunStatus.FAILED: frozenset(),
    RunStatus.EARLY_STOPPED: frozenset(),
    RunStatus.CANCELED: frozenset(),
}


class LifecycleTransitionError(ValueError):
    """Raised on illegal state transitions in `RunLifecycleEngine`."""


@dataclass(frozen=True)
class AttemptRecord:
    """Audit record for a single physical execution attempt of a logical `run_id`."""

    attempt: int
    status: RunStatus
    scheduler_job_id: str | None = None
    nodes: tuple[str, ...] = ()
    excluded_nodes: tuple[str, ...] = ()
    exit_code: int | None = None
    signal_caught: str = ""
    fault_class: FaultClass | None = None
    diagnosis: FaultDiagnosis | None = None
    checkpoint_ref: str | None = None
    checkpoint_step: int | None = None
    finished: bool = False


@dataclass(frozen=True)
class RunLifecycleState:
    """Immutable state for a logical `run_id` spanning physical attempts `1..N`."""

    campaign_id: str
    run_id: str
    status: RunStatus = RunStatus.PENDING
    current_attempt: int = 0
    walltime_chains_used: int = 0
    infra_retries_used: int = 0
    unknown_retries_used: int = 0
    latest_checkpoint_ref: str | None = None
    last_checkpoint_step: int | None = None
    not_before_ts: float | None = None
    excluded_nodes: tuple[str, ...] = ()
    attempts: tuple[AttemptRecord, ...] = ()

    @property
    def is_terminal(self) -> bool:
        return self.status in TERMINAL_STATUSES

    def attempt_record(self, attempt: int) -> AttemptRecord | None:
        for rec in self.attempts:
            if rec.attempt == attempt:
                return rec
        return None


def _upsert_attempt(
    attempts: tuple[AttemptRecord, ...], record: AttemptRecord
) -> tuple[AttemptRecord, ...]:
    updated = [r for r in attempts if r.attempt != record.attempt]
    updated.append(record)
    updated.sort(key=lambda r: r.attempt)
    return tuple(updated)


class RunLifecycleEngine:
    """Deterministic transition engine for all 13 `RunStatus` states with attempt fencing."""

    def can_transition(self, current: RunStatus, target: RunStatus) -> bool:
        return target in ALLOWED_TRANSITIONS[current]

    def _assert_transition(self, state: RunLifecycleState, target: RunStatus) -> None:
        if not self.can_transition(state.status, target):
            raise LifecycleTransitionError(
                f"Illegal lifecycle transition for run {state.run_id!r}: "
                f"{state.status.value} -> {target.value}"
            )

    def transition(
        self,
        state: RunLifecycleState,
        event_type: str,
        *,
        attempt: int | None = None,
        payload: Mapping[str, Any] | None = None,
        diagnosis: FaultDiagnosis | None = None,
        decision: RetryDecision | None = None,
    ) -> RunLifecycleState:
        """Apply a lifecycle event with strict terminal immutability and attempt fencing."""
        data = dict(payload or {})

        # Terminal immutability: never mutate a terminal logical run_id
        if state.is_terminal:
            return state

        # Attempt fencing: ignore late/zombie events from superseded attempts for logical state,
        # while recording exit metadata on the superseded AttemptRecord for audit history.
        if attempt is not None and state.current_attempt > 0 and attempt < state.current_attempt:
            prior = state.attempt_record(attempt)
            if prior is not None and event_type == "ATTEMPT_FINISHED":
                updated_rec = replace(
                    prior,
                    exit_code=data.get("exit_code", prior.exit_code),
                    signal_caught=str(data.get("signal", prior.signal_caught)),
                    finished=True,
                )
                return replace(state, attempts=_upsert_attempt(state.attempts, updated_rec))
            return state

        if event_type in ("FRONTIER_STAGED", "RUN_STAGING"):
            self._assert_transition(state, RunStatus.STAGING)
            return replace(state, status=RunStatus.STAGING)

        if event_type == "RUN_QUEUED":
            self._assert_transition(state, RunStatus.QUEUED)
            next_attempt = attempt or (state.current_attempt + 1)
            excl = tuple(sorted(set(data.get("excluded_nodes") or state.excluded_nodes)))
            rec = AttemptRecord(
                attempt=next_attempt,
                status=RunStatus.QUEUED,
                scheduler_job_id=data.get("scheduler_job_id"),
                excluded_nodes=excl,
            )
            return replace(
                state,
                status=RunStatus.QUEUED,
                current_attempt=next_attempt,
                excluded_nodes=excl,
                not_before_ts=None,
                attempts=_upsert_attempt(state.attempts, rec),
            )

        if event_type in ("RUN_STARTED", "ATTEMPT_STARTED"):
            self._assert_transition(state, RunStatus.RUNNING)
            att = attempt or max(1, state.current_attempt)
            prior = state.attempt_record(att) or AttemptRecord(
                attempt=att, status=RunStatus.QUEUED
            )
            nodes = tuple(data.get("nodes") or prior.nodes)
            rec = replace(
                prior,
                status=RunStatus.RUNNING,
                scheduler_job_id=data.get("scheduler_job_id") or prior.scheduler_job_id,
                nodes=nodes,
            )
            return replace(
                state,
                status=RunStatus.RUNNING,
                current_attempt=att,
                attempts=_upsert_attempt(state.attempts, rec),
            )

        if event_type == "CHECKPOINT_SAVED":
            att = attempt or max(1, state.current_attempt)
            ckpt_uri = str(data.get("uri") or "")
            ckpt_step = data.get("step")
            step_int = int(ckpt_step) if ckpt_step is not None else state.last_checkpoint_step
            prior = state.attempt_record(att)
            attempts = state.attempts
            if prior is not None:
                attempts = _upsert_attempt(
                    attempts,
                    replace(
                        prior,
                        checkpoint_ref=ckpt_uri or prior.checkpoint_ref,
                        checkpoint_step=step_int,
                    ),
                )
            return replace(
                state,
                latest_checkpoint_ref=ckpt_uri or state.latest_checkpoint_ref,
                last_checkpoint_step=step_int,
                attempts=attempts,
            )

        if event_type == "ATTEMPT_FINISHED":
            # Compute-node ATTEMPT_FINISHED updates attempt metadata ONLY; controller follows with
            # RUN_VERIFYING or FAULT_CLASSIFIED (preserving Terminal Immutability Rule!).
            att = attempt or max(1, state.current_attempt)
            prior = state.attempt_record(att) or AttemptRecord(attempt=att, status=state.status)
            rec = replace(
                prior,
                exit_code=data.get("exit_code", prior.exit_code),
                signal_caught=str(data.get("signal", prior.signal_caught)),
                finished=True,
            )
            return replace(state, attempts=_upsert_attempt(state.attempts, rec))

        if event_type == "RUN_VERIFYING":
            self._assert_transition(state, RunStatus.VERIFYING)
            return replace(state, status=RunStatus.VERIFYING)

        if event_type == "FAULT_CLASSIFIED":
            fault_val = (
                diagnosis.fault_class
                if diagnosis is not None
                else FaultClass(str(data["fault_class"]))
            )
            will_retry = (decision is not None and decision.should_retry) or bool(
                data.get("retryable", False)
            )
            if fault_val == FaultClass.WALLTIME_LIMIT:
                target = RunStatus.WALLTIME_LIMIT
            elif fault_val == FaultClass.PREEMPTED:
                target = RunStatus.PREEMPTED
            elif fault_val in (
                FaultClass.GPU_XID,
                FaultClass.NCCL_TIMEOUT,
                FaultClass.NODE_UNREACHABLE,
            ):
                target = RunStatus.HW_FAULT
            elif will_retry:
                # Keep logical status non-terminal so subsequent RUN_RESUMING can proceed
                target = state.status
            else:
                target = RunStatus.FAILED

            if target != state.status:
                self._assert_transition(state, target)
            att = attempt or max(1, state.current_attempt)
            prior = state.attempt_record(att) or AttemptRecord(attempt=att, status=state.status)
            rec = replace(
                prior,
                status=target,
                fault_class=fault_val,
                diagnosis=diagnosis or prior.diagnosis,
                finished=True,
            )
            return replace(
                state,
                status=target,
                attempts=_upsert_attempt(state.attempts, rec),
            )

        if event_type == "RUN_RESUMING":
            self._assert_transition(state, RunStatus.RESUMING)
            wt_chains = state.walltime_chains_used + (
                1 if (decision is not None and decision.consumes_walltime_chain) else 0
            )
            infra = state.infra_retries_used + (
                1 if (decision is not None and decision.consumes_infra_retry) else 0
            )
            unk = state.unknown_retries_used + (
                1 if (decision is not None and decision.consumes_unknown_retry) else 0
            )
            excl = (
                decision.exclude_nodes
                if decision is not None and decision.exclude_nodes
                else tuple(sorted(set(data.get("excluded_nodes") or state.excluded_nodes)))
            )
            not_before = (
                decision.not_before_ts if decision is not None else data.get("not_before_ts")
            )
            return replace(
                state,
                status=RunStatus.RESUMING,
                walltime_chains_used=wt_chains,
                infra_retries_used=infra,
                unknown_retries_used=unk,
                excluded_nodes=excl,
                not_before_ts=not_before,
            )

        if event_type == "RUN_COMPLETED":
            self._assert_transition(state, RunStatus.SUCCEEDED)
            att = attempt or max(1, state.current_attempt)
            prior = state.attempt_record(att)
            attempts = (
                _upsert_attempt(
                    state.attempts, replace(prior, status=RunStatus.SUCCEEDED, finished=True)
                )
                if prior is not None
                else state.attempts
            )
            return replace(state, status=RunStatus.SUCCEEDED, attempts=attempts)

        if event_type == "RUN_FAILED":
            self._assert_transition(state, RunStatus.FAILED)
            return replace(state, status=RunStatus.FAILED)

        if event_type == "RUN_EARLY_STOPPED":
            self._assert_transition(state, RunStatus.EARLY_STOPPED)
            return replace(state, status=RunStatus.EARLY_STOPPED)

        if event_type == "RUN_CANCELED":
            self._assert_transition(state, RunStatus.CANCELED)
            return replace(state, status=RunStatus.CANCELED)

        raise LifecycleTransitionError(f"Unknown lifecycle event_type: {event_type!r}")
