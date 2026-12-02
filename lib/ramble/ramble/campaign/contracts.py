# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Cross-RFC contracts, protocols, and RFC 002 StateStore compatibility layer.

Hard ADR-15 rule: stdlib-only imports + `ramble.ir`.
When `ramble.state` is present, canonical event/lease/frontier classes are imported
directly from `ramble.state` so zero divergent types exist across packages.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any, Literal, Protocol, runtime_checkable

from ramble.ir import (
    IR_SCHEMA_VERSION,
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
    RunStatus,
    StorageMode,
    StrEnumCompat,
    generate_uuidv7,
)

SCHEMA_VERSION = IR_SCHEMA_VERSION

TERMINAL_RUN_STATUSES: frozenset[RunStatus] = frozenset(
    {
        RunStatus.SUCCEEDED,
        RunStatus.FAILED,
        RunStatus.EARLY_STOPPED,
        RunStatus.CANCELED,
    }
)

RETRIABLE_FAULT_STATUSES: frozenset[RunStatus] = frozenset(
    {
        RunStatus.PREEMPTED,
        RunStatus.WALLTIME_LIMIT,
        RunStatus.HW_FAULT,
    }
)


def is_terminal_status(status: RunStatus | str) -> bool:
    """Return True iff `status` is one of the 4 canonical terminal RunStatus values."""
    return RunStatus(status) in TERMINAL_RUN_STATUSES


def is_retriable_fault_status(status: RunStatus | str) -> bool:
    """Return True iff `status` represents a retriable infrastructure/walltime fault."""
    return RunStatus(status) in RETRIABLE_FAULT_STATUSES


# ---------------------------------------------------------------------------
# RFC 002 StateStore Model Import / Fallback Layer
# ---------------------------------------------------------------------------
# If `ramble.state` is available on disk, re-export its exact classes; otherwise
# define schema-identical pure-Python RFC 002 dataclasses and exceptions.

try:
    from ramble.state.models import (  # type: ignore[import-not-found]
        AttemptSnapshot,
        CampaignSnapshot,
        EventCursor,
        EventType,
        FrontierAssignment,
        FrontierStatus,
        Lease,
        RunSnapshot,
        StateEvent,
    )
    from ramble.state.protocol import (  # type: ignore[import-not-found]
        CursorExpiredError,
        FrontierAlreadyClaimedError,
        LeaseConflictError,
        StaleFencingTokenError,
        StateStoreCapabilities,
        StateStoreError,
        TransientStateStoreError,
    )
except ImportError:

    class StateStoreError(Exception):  # type: ignore[no-redef]
        """Base exception for all StateStore failures."""

    class TransientStateStoreError(StateStoreError):  # type: ignore[no-redef]
        """Retryable transport/throttling/network error."""

    class LeaseConflictError(StateStoreError):  # type: ignore[no-redef]
        """Lease already held by another active owner or ETag/generation mismatch."""

    class StaleFencingTokenError(StateStoreError):  # type: ignore[no-redef]
        """Mutation rejected because fencing_token < store's highest observed token."""

    class FrontierAlreadyClaimedError(StateStoreError):  # type: ignore[no-redef]
        """Target frontier was already claimed by another relay/controller."""

    class CursorExpiredError(StateStoreError):  # type: ignore[no-redef]
        """Requested cursor refers to compacted/pruned history."""

    class EventType(StrEnumCompat):  # type: ignore[no-redef]
        """Append-only event taxonomy recorded in StateStore (RFC 002)."""

        CAMPAIGN_CREATED = "CAMPAIGN_CREATED"
        CAMPAIGN_STATUS_CHANGED = "CAMPAIGN_STATUS_CHANGED"
        CAMPAIGN_COMPLETED = "CAMPAIGN_COMPLETED"
        ENV_READY = "ENV_READY"
        CONTROLLER_CHECKPOINT = "CONTROLLER_CHECKPOINT"
        RUN_REGISTERED = "RUN_REGISTERED"
        RUN_STAGING = "RUN_STAGING"
        RUN_QUEUED = "RUN_QUEUED"
        RUN_STARTED = "RUN_STARTED"
        HEARTBEAT = "HEARTBEAT"
        ATTEMPT_FINISHED = "ATTEMPT_FINISHED"
        FAULT_CLASSIFIED = "FAULT_CLASSIFIED"
        RUN_RESUMING = "RUN_RESUMING"
        RUN_VERIFYING = "RUN_VERIFYING"
        RUN_COMPLETED = "RUN_COMPLETED"
        RUN_FAILED = "RUN_FAILED"
        RUN_EARLY_STOPPED = "RUN_EARLY_STOPPED"
        RUN_CANCELED = "RUN_CANCELED"
        EARLY_STOP_REQUESTED = "EARLY_STOP_REQUESTED"
        EARLY_STOP_ACK = "EARLY_STOP_ACK"
        METRIC_STEP = "METRIC_STEP"
        METRIC_SUMMARY = "METRIC_SUMMARY"
        CHECKPOINT_SAVED = "CHECKPOINT_SAVED"
        ARTIFACT_REGISTERED = "ARTIFACT_REGISTERED"
        ARTIFACT_PRUNED = "ARTIFACT_PRUNED"
        ASSERTION_RECORDED = "ASSERTION_RECORDED"
        FRONTIER_STAGED = "FRONTIER_STAGED"
        FRONTIER_PUBLISHED = "FRONTIER_PUBLISHED"
        FRONTIER_CLAIMED = "FRONTIER_CLAIMED"
        FRONTIER_DISPATCHED = "FRONTIER_DISPATCHED"
        FRONTIER_COMPLETED = "FRONTIER_COMPLETED"

    class FrontierStatus(StrEnumCompat):  # type: ignore[no-redef]
        PENDING = "PENDING"
        CLAIMED = "CLAIMED"
        DISPATCHED = "DISPATCHED"
        COMPLETED = "COMPLETED"
        FAILED = "FAILED"
        CANCELED = "CANCELED"

    @dataclass(frozen=True, slots=True)
    class StateEvent:  # type: ignore[no-redef]
        """Immutable append-only event record matching RFC 002 wire schema."""

        event_id: str
        campaign_id: str
        event_type: EventType
        timestamp_utc: datetime
        producer_id: str
        producer_seq: int
        run_id: str | None = None
        attempt: int | None = None
        fencing_token: int | None = None
        payload: dict[str, Any] = field(default_factory=dict)
        store_seq: int | None = None
        schema_version: str = SCHEMA_VERSION

        def validate(self) -> None:
            if self.schema_version != SCHEMA_VERSION:
                raise ValueError(f"Unsupported schema_version: {self.schema_version}")
            if self.attempt is not None and self.attempt < 1:
                raise ValueError("attempt must be >= 1")
            if self.producer_seq < 1:
                raise ValueError("producer_seq must be >= 1")
            if self.timestamp_utc.tzinfo is None:
                raise ValueError("timestamp_utc must be timezone-aware UTC")

    @dataclass(frozen=True, slots=True)
    class EventCursor:  # type: ignore[no-redef]
        """Backend-portable pagination/subscription watermark."""

        token: str
        store_seq: int | None = None
        shard_watermarks: dict[str, str] = field(default_factory=dict)

    @dataclass(frozen=True, slots=True)
    class Lease:  # type: ignore[no-redef]
        """Time-bounded, fencing-token-protected mutual exclusion lease."""

        campaign_id: str
        lease_name: str
        owner_id: str
        fencing_token: int
        acquired_at: datetime
        expires_at: datetime
        ttl_sec: float
        backend_etag_or_gen: str | None = None
        metadata: dict[str, str] = field(default_factory=dict)

        def is_locally_expired(
            self, now: datetime | None = None, safety_margin_sec: float = 0.0
        ) -> bool:
            ref = now or datetime.now(timezone.utc)
            return ref.timestamp() >= (self.expires_at.timestamp() - safety_margin_sec)

    @dataclass(frozen=True, slots=True)
    class FrontierAssignment:  # type: ignore[no-redef]
        """Batch of ready experiments published by CampaignController for dispatch or relay."""

        frontier_id: str
        campaign_id: str
        frontier_seq: int
        target_system: str
        dispatch_mode: Literal["direct_push", "pull_relay"]
        fencing_token: int
        run_ids: tuple[str, ...]
        experiment_ir_refs: dict[str, str]
        status: FrontierStatus = FrontierStatus.PENDING
        claimed_by: str | None = None
        claimed_at: datetime | None = None
        claim_expires_at: datetime | None = None
        created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
        metadata: dict[str, Any] = field(default_factory=dict)
        schema_version: str = SCHEMA_VERSION

    @dataclass(frozen=True, slots=True)
    class AttemptSnapshot:  # type: ignore[no-redef]
        run_id: str
        attempt: int
        status: RunStatus
        scheduler_job_id: str | None = None
        scheduler_backend: str | None = None
        nodes: tuple[str, ...] = ()
        excluded_nodes: tuple[str, ...] = ()
        exit_code: int | None = None
        fault_class: FaultClass | None = None
        checkpoint_ref: str | None = None
        start_ts: datetime | None = None
        end_ts: datetime | None = None
        last_heartbeat_ts: datetime | None = None

    @dataclass(frozen=True, slots=True)
    class RunSnapshot:  # type: ignore[no-redef]
        run_id: str
        campaign_id: str
        parent_run_id: str | None
        frontier_id: str | None
        workload: str
        system: str
        env_hash: str
        status: RunStatus
        current_attempt: int
        early_stop_requested: bool = False
        early_stop_reason: str | None = None
        latest_checkpoint_ref: str | None = None
        latest_metrics: dict[str, float] = field(default_factory=dict)
        attempts: dict[int, AttemptSnapshot] = field(default_factory=dict)
        updated_at: datetime | None = None

    @dataclass(frozen=True, slots=True)
    class CampaignSnapshot:  # type: ignore[no-redef]
        """Deterministically folded view of a campaign at a specific EventCursor."""

        campaign_id: str
        name: str
        mode: Literal["matrix", "dag", "policy"]
        status: RunStatus
        cursor: EventCursor
        runs: dict[str, RunSnapshot] = field(default_factory=dict)
        frontiers: dict[str, FrontierAssignment] = field(default_factory=dict)
        active_leases: dict[str, Lease] = field(default_factory=dict)
        controller_state: dict[str, Any] = field(default_factory=dict)
        highest_fencing_token: int = 0
        schema_version: str = SCHEMA_VERSION

    @dataclass(frozen=True, slots=True)
    class StateStoreCapabilities:  # type: ignore[no-redef]
        tier: int
        scheme: str
        supports_push_subscribe: bool
        supports_global_sequence: bool
        supports_multi_node_writers: bool
        max_inline_payload_bytes: int = 65536


# ---------------------------------------------------------------------------
# Cross-Package Structural Protocols (RFC 002 & RFC 003 Boundaries)
# ---------------------------------------------------------------------------


@runtime_checkable
class StateStoreProtocol(Protocol):
    """Canonical RFC 002 StateStore protocol consumed by CampaignController & RelayWorker."""

    @property
    def uri(self) -> str:
        """Return backing URI."""

    def capabilities(self) -> Any:
        """Return StateStoreCapabilities."""

    def append_event(self, event: StateEvent) -> StateEvent:
        """Append one StateEvent idempotently."""

    def append_events(self, events: Sequence[StateEvent]) -> list[StateEvent]:
        """Append a sequence of StateEvents."""

    def read_events_since(
        self,
        campaign_id: str,
        cursor: EventCursor | None = None,
        *,
        limit: int = 1000,
        event_types: Collection[EventType] | None = None,
        run_id: str | None = None,
    ) -> tuple[list[StateEvent], EventCursor]:
        """Read events causally after cursor."""

    def get_campaign_snapshot(
        self,
        campaign_id: str,
        *,
        include_terminal_attempts: bool = True,
    ) -> CampaignSnapshot | None:
        """Return folded CampaignSnapshot or None."""

    def try_acquire_lease(
        self,
        campaign_id: str,
        lease_name: str,
        owner_id: str,
        ttl_sec: float = 60.0,
        *,
        metadata: Mapping[str, str] | None = None,
    ) -> Lease | None:
        """Atomically acquire lease if unheld or expired."""

    def renew_lease(self, lease: Lease, ttl_sec: float | None = None) -> Lease:
        """Renew held lease."""

    def release_lease(self, lease: Lease) -> bool:
        """Voluntarily release lease."""

    def publish_frontier(
        self,
        frontier: FrontierAssignment,
        *,
        lease: Lease,
    ) -> FrontierAssignment:
        """Atomically publish FrontierAssignment under active lease."""

    def claim_frontier(
        self,
        campaign_id: str,
        target_system: str,
        claimant_id: str,
        *,
        lease_ttl_sec: float = 120.0,
    ) -> FrontierAssignment | None:
        """Atomically claim oldest pending frontier for target_system."""

    def subscribe(
        self,
        campaign_id: str,
        cursor: EventCursor | None = None,
        *,
        event_types: Collection[EventType] | None = None,
        poll_interval_sec: float = 1.0,
    ) -> Iterator[StateEvent]:
        """Yield live events after cursor."""


@dataclass(frozen=True)
class AttemptDecision:
    """Outcome of fault classification + RetryPolicyIR evaluation for a finished attempt."""

    action: Literal["RETRY", "VERIFY", "FAIL"]
    fault_class: FaultClass | None = None
    bad_nodes: tuple[str, ...] = ()
    backoff_sec: float = 0.0
    detail: str = ""
    is_walltime_chain: bool = False


@runtime_checkable
class LakehouseHookProtocol(Protocol):
    """Minimal Lakehouse hook invoked by CampaignController during advance()."""

    def compact_run(self, campaign_id: str, run_id: str) -> None:
        """Compact a single run's spooled telemetry."""

    def compact_incremental(self, campaign_id: str) -> None:
        """Perform incremental compaction for campaign."""

    def write_assertions(self, results: Sequence[Any]) -> None:
        """Persist AssertionResult records."""


@runtime_checkable
class ProvenanceHookProtocol(Protocol):
    """Minimal Provenance sealer hook invoked at campaign completion."""

    def seal_campaign_rocrate(self, campaign_id: str) -> str | None:
        """Seal W3C PROV / RO-Crate bundle for campaign."""


@runtime_checkable
class EnvironmentHoistProtocol(Protocol):
    """Hoisted RFC 003 EnvironmentStack lock/materialization hook."""

    def deploy_software(
        self,
        target_system: str,
        env_stack: EnvironmentStackIR,
    ) -> list[str]:
        """Resolve/materialize `env_stack` on `target_system`; return lock artifact IDs."""


@runtime_checkable
class InputStageProtocol(Protocol):
    """Hoisted RFC 002 static input staging/fingerprinting hook."""

    def stage_input(self, target_system: str, artifact: ArtifactRefIR) -> ArtifactRefIR:
        """Stage or verify `artifact` once on `target_system`; return resolved ref."""


@runtime_checkable
class MaterializerProtocol(Protocol):
    """Frontier materialization hook (eager workspace dirs or lazy scratch specs)."""

    def materialize_frontier(
        self,
        frontier: Any,
        mode: MaterializationMode,
    ) -> dict[str, ExecutionPlanIR]:
        """Materialize experiments in `frontier`; return `{run_id: ExecutionPlanIR}`."""


@runtime_checkable
class RunVerifierProtocol(Protocol):
    """Run-scope and campaign-scope verification hook (satisfied by `ramble.verify`)."""

    def verify_run(
        self,
        campaign_id: str,
        run_id: str,
        experiment: ExperimentIR,
    ) -> list[Any]:
        """Evaluate run-scope assertions."""

    def verify_campaign(
        self,
        campaign_id: str,
        campaign_ir: CampaignIR,
    ) -> list[Any]:
        """Evaluate campaign-scope assertions."""


# ---------------------------------------------------------------------------
# Thread-Safe In-Memory RFC 002 StateStore (Default / Testing / Local Pilot)
# ---------------------------------------------------------------------------


class InMemoryStateStore:
    """Thread-safe RFC 002-compliant in-memory StateStore with monotonic fencing tokens.

    Enforces:
    - Idempotent `append_event` deduplication by `event_id`
    - Strict fencing token validation (`StaleFencingTokenError`) on controller writes
    - Atomic non-blocking `try_acquire_lease` / `renew_lease` / `release_lease`
    - Deterministic `get_campaign_snapshot()` fold obeying terminal immutability
    - Atomic `publish_frontier` and `claim_frontier` with expiration recovery
    - Optional relay heartbeat storage for Pull Relay coordination
    """

    def __init__(self, uri: str = "memory://ramble") -> None:
        self._uri = uri
        self._lock = threading.RLock()
        self._events: dict[str, list[StateEvent]] = {}
        self._event_ids: dict[str, dict[str, StateEvent]] = {}
        self._store_seq: int = 0
        self._leases: dict[tuple[str, str], Lease] = {}
        self._fencing_counters: dict[tuple[str, str], int] = {}
        self._highest_committed_token: dict[str, int] = {}
        self._frontiers: dict[str, dict[str, FrontierAssignment]] = {}
        self._relay_heartbeats: dict[str, dict[str, Any]] = {}
        self._cond = threading.Condition(self._lock)

    @property
    def uri(self) -> str:
        return self._uri

    def capabilities(self) -> StateStoreCapabilities:
        return StateStoreCapabilities(
            tier=3,
            scheme="memory",
            supports_push_subscribe=True,
            supports_global_sequence=True,
            supports_multi_node_writers=True,
            max_inline_payload_bytes=1048576,
        )

    def _validate_fencing(self, campaign_id: str, token: int | None) -> None:
        if token is None:
            return
        highest = self._highest_committed_token.get(campaign_id, 0)
        if token < highest:
            raise StaleFencingTokenError(
                f"Stale fencing_token {token} < highest committed {highest} "
                f"for campaign {campaign_id}"
            )
        if token > highest:
            self._highest_committed_token[campaign_id] = token

    def append_event(self, event: StateEvent) -> StateEvent:
        event.validate()
        with self._lock:
            by_id = self._event_ids.setdefault(event.campaign_id, {})
            if event.event_id in by_id:
                return by_id[event.event_id]

            self._validate_fencing(event.campaign_id, event.fencing_token)
            self._store_seq += 1
            stored = StateEvent(
                event_id=event.event_id,
                campaign_id=event.campaign_id,
                event_type=EventType(event.event_type),
                timestamp_utc=event.timestamp_utc,
                producer_id=event.producer_id,
                producer_seq=event.producer_seq,
                run_id=event.run_id,
                attempt=event.attempt,
                fencing_token=event.fencing_token,
                payload=dict(event.payload),
                store_seq=self._store_seq,
                schema_version=event.schema_version,
            )
            self._events.setdefault(event.campaign_id, []).append(stored)
            by_id[stored.event_id] = stored
            self._cond.notify_all()
            return stored

    def append_events(self, events: Sequence[StateEvent]) -> list[StateEvent]:
        with self._lock:
            return [self.append_event(ev) for ev in events]

    def read_events_since(
        self,
        campaign_id: str,
        cursor: EventCursor | None = None,
        *,
        limit: int = 1000,
        event_types: Collection[EventType] | None = None,
        run_id: str | None = None,
    ) -> tuple[list[StateEvent], EventCursor]:
        with self._lock:
            all_evs = self._events.get(campaign_id, [])
            after_seq = 0
            if cursor is not None:
                if cursor.store_seq is not None:
                    after_seq = cursor.store_seq
                elif cursor.token.isdigit():
                    after_seq = int(cursor.token)

            allowed_types = (
                {EventType(t) for t in event_types} if event_types is not None else None
            )
            matched: list[StateEvent] = []
            last_seq = after_seq
            for ev in all_evs:
                seq = ev.store_seq or 0
                if seq <= after_seq:
                    continue
                last_seq = seq
                if allowed_types is not None and EventType(ev.event_type) not in allowed_types:
                    continue
                if run_id is not None and ev.run_id != run_id:
                    continue
                matched.append(ev)
                if len(matched) >= limit:
                    break
            return matched, EventCursor(token=str(last_seq), store_seq=last_seq)

    def get_campaign_snapshot(
        self,
        campaign_id: str,
        *,
        include_terminal_attempts: bool = True,
    ) -> CampaignSnapshot | None:
        with self._lock:
            events = self._events.get(campaign_id, [])
            if not events:
                return None

            name = campaign_id
            mode: Literal["matrix", "dag", "policy"] = "matrix"
            camp_status = RunStatus.PENDING
            controller_state: dict[str, Any] = {}
            runs_mut: dict[str, dict[str, Any]] = {}
            highest_token = self._highest_committed_token.get(campaign_id, 0)
            last_seq = 0

            for ev in events:
                if ev.store_seq is not None:
                    last_seq = max(last_seq, ev.store_seq)
                if ev.fencing_token is not None:
                    highest_token = max(highest_token, ev.fencing_token)
                et = EventType(ev.event_type)
                payload = ev.payload

                if et == EventType.CAMPAIGN_CREATED:
                    name = str(payload.get("name", name))
                    m = str(payload.get("mode", mode))
                    if m in ("matrix", "dag", "policy"):
                        mode = m  # type: ignore[assignment]
                    camp_status = RunStatus.RUNNING
                elif et == EventType.CAMPAIGN_COMPLETED:
                    st = payload.get("status", "SUCCEEDED")
                    camp_status = RunStatus.SUCCEEDED if st == "SUCCEEDED" else RunStatus.FAILED
                elif et == EventType.CONTROLLER_CHECKPOINT:
                    controller_state = dict(payload)

                if ev.run_id is None:
                    continue

                rec = runs_mut.setdefault(
                    ev.run_id,
                    {
                        "run_id": ev.run_id,
                        "campaign_id": campaign_id,
                        "parent_run_id": None,
                        "frontier_id": None,
                        "workload": "unknown",
                        "system": "local",
                        "env_hash": "sha256:" + "0" * 64,
                        "status": RunStatus.PENDING,
                        "current_attempt": 0,
                        "early_stop_requested": False,
                        "early_stop_reason": None,
                        "latest_checkpoint_ref": None,
                        "latest_metrics": {},
                        "attempts": {},
                        "updated_at": ev.timestamp_utc,
                    },
                )
                rec["updated_at"] = ev.timestamp_utc
                cur_status: RunStatus = rec["status"]
                is_term = is_terminal_status(cur_status)

                if et == EventType.RUN_REGISTERED:
                    rec["workload"] = str(payload.get("workload", rec["workload"]))
                    rec["system"] = str(payload.get("system", rec["system"]))
                    rec["env_hash"] = str(payload.get("env_hash", rec["env_hash"]))
                    rec["parent_run_id"] = payload.get("parent_run_id", rec["parent_run_id"])
                    rec["frontier_id"] = payload.get("frontier_id", rec["frontier_id"])
                elif et == EventType.RUN_STAGING and not is_term:
                    if cur_status in (RunStatus.PENDING, RunStatus.RESUMING):
                        rec["status"] = RunStatus.STAGING
                elif et == EventType.RUN_QUEUED and not is_term:
                    is_newer = ev.attempt is not None and ev.attempt > rec["current_attempt"]
                    if is_newer or cur_status in (
                        RunStatus.PENDING,
                        RunStatus.STAGING,
                        RunStatus.RESUMING,
                    ):
                        rec["status"] = RunStatus.QUEUED
                    if ev.attempt is not None:
                        rec["current_attempt"] = max(rec["current_attempt"], ev.attempt)
                        rec["attempts"][ev.attempt] = AttemptSnapshot(
                            run_id=ev.run_id,
                            attempt=ev.attempt,
                            status=RunStatus.QUEUED,
                            scheduler_job_id=payload.get("scheduler_job_id"),
                            scheduler_backend=payload.get("scheduler_backend"),
                            excluded_nodes=tuple(payload.get("excluded_nodes", ())),
                        )
                elif et == EventType.RUN_STARTED and not is_term:
                    is_newer = ev.attempt is not None and ev.attempt > rec["current_attempt"]
                    if is_newer or cur_status in (
                        RunStatus.PENDING,
                        RunStatus.STAGING,
                        RunStatus.QUEUED,
                        RunStatus.RESUMING,
                    ):
                        rec["status"] = RunStatus.RUNNING
                    if ev.attempt is not None:
                        rec["current_attempt"] = max(rec["current_attempt"], ev.attempt)
                        prev = rec["attempts"].get(ev.attempt)
                        rec["attempts"][ev.attempt] = AttemptSnapshot(
                            run_id=ev.run_id,
                            attempt=ev.attempt,
                            status=RunStatus.RUNNING,
                            scheduler_job_id=(
                                prev.scheduler_job_id if prev else payload.get("scheduler_job_id")
                            ),
                            scheduler_backend=prev.scheduler_backend if prev else None,
                            nodes=tuple(payload.get("nodes", ())),
                            excluded_nodes=prev.excluded_nodes if prev else (),
                            start_ts=ev.timestamp_utc,
                        )
                elif et == EventType.METRIC_STEP:
                    metrics = payload.get("metrics", {})
                    if isinstance(metrics, Mapping):
                        for mk, mv in metrics.items():
                            if isinstance(mv, (int, float)):
                                rec["latest_metrics"][str(mk)] = float(mv)
                elif et == EventType.METRIC_SUMMARY:
                    if "metric_name" in payload and isinstance(payload.get("value"), (int, float)):
                        rec["latest_metrics"][str(payload["metric_name"])] = float(
                            payload["value"]
                        )
                    elif isinstance(payload.get("metrics"), Mapping):
                        for mk, mv in payload["metrics"].items():
                            if isinstance(mv, (int, float)):
                                rec["latest_metrics"][str(mk)] = float(mv)
                elif et == EventType.CHECKPOINT_SAVED:
                    rec["latest_checkpoint_ref"] = payload.get("artifact_id") or payload.get("uri")
                elif et == EventType.EARLY_STOP_REQUESTED:
                    rec["early_stop_requested"] = True
                    rec["early_stop_reason"] = payload.get("reason")
                elif et == EventType.FAULT_CLASSIFIED and not is_term:
                    fc = payload.get("fault_class")
                    if fc == FaultClass.WALLTIME_LIMIT.value:
                        rec["status"] = RunStatus.WALLTIME_LIMIT
                    elif fc == FaultClass.PREEMPTED.value:
                        rec["status"] = RunStatus.PREEMPTED
                    elif fc in (
                        FaultClass.GPU_XID.value,
                        FaultClass.NCCL_TIMEOUT.value,
                        FaultClass.NODE_UNREACHABLE.value,
                    ):
                        rec["status"] = RunStatus.HW_FAULT
                elif et == EventType.RUN_RESUMING and not is_term:
                    rec["status"] = RunStatus.RESUMING
                elif et == EventType.RUN_VERIFYING and not is_term:
                    rec["status"] = RunStatus.VERIFYING
                elif et == EventType.RUN_COMPLETED and not is_term:
                    rec["status"] = RunStatus.SUCCEEDED
                elif et == EventType.RUN_FAILED and not is_term:
                    rec["status"] = RunStatus.FAILED
                elif et == EventType.RUN_EARLY_STOPPED and not is_term:
                    rec["status"] = RunStatus.EARLY_STOPPED
                elif et == EventType.RUN_CANCELED and not is_term:
                    rec["status"] = RunStatus.CANCELED

            runs_snap = {
                rid: RunSnapshot(
                    run_id=r["run_id"],
                    campaign_id=r["campaign_id"],
                    parent_run_id=r["parent_run_id"],
                    frontier_id=r["frontier_id"],
                    workload=r["workload"],
                    system=r["system"],
                    env_hash=r["env_hash"],
                    status=r["status"],
                    current_attempt=r["current_attempt"],
                    early_stop_requested=r["early_stop_requested"],
                    early_stop_reason=r["early_stop_reason"],
                    latest_checkpoint_ref=r["latest_checkpoint_ref"],
                    latest_metrics=dict(r["latest_metrics"]),
                    attempts=(
                        dict(r["attempts"])
                        if include_terminal_attempts
                        else {
                            a: snap
                            for a, snap in r["attempts"].items()
                            if not is_terminal_status(snap.status)
                        }
                    ),
                    updated_at=r["updated_at"],
                )
                for rid, r in runs_mut.items()
            }

            now = datetime.now(timezone.utc)
            active_leases = {
                lname: lease
                for (cid, lname), lease in self._leases.items()
                if cid == campaign_id and not lease.is_locally_expired(now)
            }
            frontiers = dict(self._frontiers.get(campaign_id, {}))

            # Use checkpoint cursor when controller_state is present so callers don't skip
            # events appended after the last checkpoint.
            ckpt_cursor_token = controller_state.get("cursor_token")
            if ckpt_cursor_token is not None and str(ckpt_cursor_token).isdigit():
                snap_cursor = EventCursor(
                    token=str(ckpt_cursor_token), store_seq=int(ckpt_cursor_token)
                )
            else:
                snap_cursor = EventCursor(token=str(last_seq), store_seq=last_seq)

            return CampaignSnapshot(
                campaign_id=campaign_id,
                name=name,
                mode=mode,
                status=camp_status,
                cursor=snap_cursor,
                runs=runs_snap,
                frontiers=frontiers,
                active_leases=active_leases,
                controller_state=controller_state,
                highest_fencing_token=highest_token,
            )

    def try_acquire_lease(
        self,
        campaign_id: str,
        lease_name: str,
        owner_id: str,
        ttl_sec: float = 60.0,
        *,
        metadata: Mapping[str, str] | None = None,
    ) -> Lease | None:
        with self._lock:
            now = datetime.now(timezone.utc)
            key = (campaign_id, lease_name)
            existing = self._leases.get(key)
            if existing is not None and not existing.is_locally_expired(now):
                return None
            next_token = self._fencing_counters.get(key, 0) + 1
            self._fencing_counters[key] = next_token
            # Record highest fencing token for controller leases
            if lease_name == "controller":
                prev_high = self._highest_committed_token.get(campaign_id, 0)
                self._highest_committed_token[campaign_id] = max(prev_high, next_token)
            lease = Lease(
                campaign_id=campaign_id,
                lease_name=lease_name,
                owner_id=owner_id,
                fencing_token=next_token,
                acquired_at=now,
                expires_at=now + timedelta(seconds=ttl_sec),
                ttl_sec=ttl_sec,
                backend_etag_or_gen=str(next_token),
                metadata=dict(metadata or {}),
            )
            self._leases[key] = lease
            return lease

    def renew_lease(self, lease: Lease, ttl_sec: float | None = None) -> Lease:
        with self._lock:
            now = datetime.now(timezone.utc)
            key = (lease.campaign_id, lease.lease_name)
            cur = self._leases.get(key)
            if cur is None or cur.owner_id != lease.owner_id:
                raise LeaseConflictError("Lease no longer held by owner")
            if cur.fencing_token != lease.fencing_token:
                raise StaleFencingTokenError(
                    f"Lease token {lease.fencing_token} superseded by {cur.fencing_token}"
                )
            if cur.is_locally_expired(now):
                raise LeaseConflictError("Lease expired before renewal")
            new_ttl = ttl_sec if ttl_sec is not None else lease.ttl_sec
            renewed = Lease(
                campaign_id=lease.campaign_id,
                lease_name=lease.lease_name,
                owner_id=lease.owner_id,
                fencing_token=lease.fencing_token,
                acquired_at=lease.acquired_at,
                expires_at=now + timedelta(seconds=new_ttl),
                ttl_sec=new_ttl,
                backend_etag_or_gen=lease.backend_etag_or_gen,
                metadata=dict(lease.metadata),
            )
            self._leases[key] = renewed
            return renewed

    def release_lease(self, lease: Lease) -> bool:
        with self._lock:
            key = (lease.campaign_id, lease.lease_name)
            cur = self._leases.get(key)
            if (
                cur is not None
                and cur.owner_id == lease.owner_id
                and cur.fencing_token == lease.fencing_token
            ):
                del self._leases[key]
                return True
            return False

    def publish_frontier(
        self,
        frontier: FrontierAssignment,
        *,
        lease: Lease,
    ) -> FrontierAssignment:
        with self._lock:
            if frontier.fencing_token != lease.fencing_token:
                raise StaleFencingTokenError("Frontier fencing_token != lease fencing_token")
            self._validate_fencing(frontier.campaign_id, lease.fencing_token)
            camp_frontiers = self._frontiers.setdefault(frontier.campaign_id, {})
            existing = camp_frontiers.get(frontier.frontier_id)
            if existing is not None:
                if existing.run_ids != frontier.run_ids:
                    raise ValueError(f"Conflicting content for frontier_id {frontier.frontier_id}")
                return existing
            camp_frontiers[frontier.frontier_id] = frontier
            self.append_event(
                StateEvent(
                    event_id=generate_uuidv7(),
                    campaign_id=frontier.campaign_id,
                    event_type=EventType.FRONTIER_PUBLISHED,
                    timestamp_utc=datetime.now(timezone.utc),
                    producer_id=f"store:{lease.owner_id}",
                    producer_seq=1,
                    fencing_token=lease.fencing_token,
                    payload={
                        "frontier_id": frontier.frontier_id,
                        "frontier_seq": frontier.frontier_seq,
                        "target_system": frontier.target_system,
                        "dispatch_mode": frontier.dispatch_mode,
                        "run_ids": list(frontier.run_ids),
                        "idempotency_key": frontier.metadata.get("idempotency_key"),
                        "metadata": dict(frontier.metadata),
                    },
                )
            )
            return frontier

    def claim_frontier(
        self,
        campaign_id: str,
        target_system: str,
        claimant_id: str,
        *,
        lease_ttl_sec: float = 120.0,
    ) -> FrontierAssignment | None:
        with self._lock:
            now = datetime.now(timezone.utc)
            camp_frontiers = self._frontiers.get(campaign_id, {})
            candidates = [
                f
                for f in camp_frontiers.values()
                if f.target_system == target_system
                and (
                    f.status == FrontierStatus.PENDING
                    or (
                        f.status == FrontierStatus.CLAIMED
                        and f.claim_expires_at is not None
                        and now >= f.claim_expires_at
                    )
                )
            ]
            if not candidates:
                return None
            candidates.sort(key=lambda f: (f.frontier_seq, f.frontier_id))
            chosen = candidates[0]
            claimed = FrontierAssignment(
                frontier_id=chosen.frontier_id,
                campaign_id=chosen.campaign_id,
                frontier_seq=chosen.frontier_seq,
                target_system=chosen.target_system,
                dispatch_mode=chosen.dispatch_mode,
                fencing_token=chosen.fencing_token,
                run_ids=chosen.run_ids,
                experiment_ir_refs=dict(chosen.experiment_ir_refs),
                status=FrontierStatus.CLAIMED,
                claimed_by=claimant_id,
                claimed_at=now,
                claim_expires_at=now + timedelta(seconds=lease_ttl_sec),
                created_at=chosen.created_at,
                metadata=dict(chosen.metadata),
                schema_version=chosen.schema_version,
            )
            camp_frontiers[chosen.frontier_id] = claimed
            self.append_event(
                StateEvent(
                    event_id=generate_uuidv7(),
                    campaign_id=campaign_id,
                    event_type=EventType.FRONTIER_CLAIMED,
                    timestamp_utc=now,
                    producer_id=claimant_id,
                    producer_seq=1,
                    payload={
                        "frontier_id": claimed.frontier_id,
                        "frontier_seq": claimed.frontier_seq,
                        "claimant_id": claimant_id,
                        "target_system": target_system,
                    },
                )
            )
            return claimed

    def mark_frontier_status(
        self, campaign_id: str, frontier_id: str, status: FrontierStatus
    ) -> None:
        with self._lock:
            camp_frontiers = self._frontiers.get(campaign_id, {})
            f = camp_frontiers.get(frontier_id)
            if f is None:
                return
            camp_frontiers[frontier_id] = FrontierAssignment(
                frontier_id=f.frontier_id,
                campaign_id=f.campaign_id,
                frontier_seq=f.frontier_seq,
                target_system=f.target_system,
                dispatch_mode=f.dispatch_mode,
                fencing_token=f.fencing_token,
                run_ids=f.run_ids,
                experiment_ir_refs=dict(f.experiment_ir_refs),
                status=status,
                claimed_by=f.claimed_by,
                claimed_at=f.claimed_at,
                claim_expires_at=f.claim_expires_at,
                created_at=f.created_at,
                metadata=dict(f.metadata),
                schema_version=f.schema_version,
            )

    def put_relay_heartbeat(self, relay_id: str, heartbeat: Mapping[str, Any]) -> None:
        with self._lock:
            self._relay_heartbeats[relay_id] = dict(heartbeat)

    def list_relay_heartbeats(self, system: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            hbs = list(self._relay_heartbeats.values())
            if system is not None:
                hbs = [h for h in hbs if h.get("system") == system]
            return hbs

    def subscribe(
        self,
        campaign_id: str,
        cursor: EventCursor | None = None,
        *,
        event_types: Collection[EventType] | None = None,
        poll_interval_sec: float = 0.05,
        timeout_sec: float | None = None,
    ) -> Iterator[StateEvent]:
        cur = cursor
        deadline = time.monotonic() + timeout_sec if timeout_sec is not None else None
        while True:
            evs, cur = self.read_events_since(campaign_id, cur, event_types=event_types)
            for ev in evs:
                yield ev
            if deadline is not None and time.monotonic() >= deadline:
                return
            with self._lock:
                wait_time = poll_interval_sec
                if deadline is not None:
                    wait_time = min(wait_time, max(0.0, deadline - time.monotonic()))
                self._cond.wait(timeout=wait_time)

    def close(self) -> None:
        return None

    def __enter__(self) -> InMemoryStateStore:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()


__all__ = [
    "SCHEMA_VERSION",
    "RunStatus",
    "FaultClass",
    "ArtifactRole",
    "StorageMode",
    "CampaignMode",
    "MaterializationMode",
    "DispatchMode",
    "TERMINAL_RUN_STATUSES",
    "RETRIABLE_FAULT_STATUSES",
    "is_terminal_status",
    "is_retriable_fault_status",
    "StateStoreError",
    "TransientStateStoreError",
    "LeaseConflictError",
    "StaleFencingTokenError",
    "FrontierAlreadyClaimedError",
    "CursorExpiredError",
    "EventType",
    "FrontierStatus",
    "StateEvent",
    "EventCursor",
    "Lease",
    "FrontierAssignment",
    "AttemptSnapshot",
    "RunSnapshot",
    "CampaignSnapshot",
    "StateStoreCapabilities",
    "StateStoreProtocol",
    "AttemptDecision",
    "LakehouseHookProtocol",
    "ProvenanceHookProtocol",
    "EnvironmentHoistProtocol",
    "InputStageProtocol",
    "MaterializerProtocol",
    "RunVerifierProtocol",
    "InMemoryStateStore",
    "Enum",
]
