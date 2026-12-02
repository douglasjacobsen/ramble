# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Core pure-stdlib data models for Ramble 2.0 StateStore (`ramble.state`).

Hard ADR-15 rule: Python 3.10+ stdlib only (zero third-party dependencies).
Canonical shared enums (`RunStatus`, `FaultClass`) are imported directly from
`ramble.ir.enums` so enum identity is preserved across all Ramble 2.0 packages.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal

from ramble.ir.enums import (
    CampaignMode,
    DispatchMode,
    FaultClass,
    MaterializationMode,
    RunStatus,
    StrEnumCompat,
)
from ramble.ir.ids import generate_ulid, generate_uuidv7
from ramble.ir.types import IR_SCHEMA_VERSION

SCHEMA_VERSION: str = IR_SCHEMA_VERSION

TERMINAL_RUN_STATUSES: frozenset[RunStatus] = frozenset(
    {
        RunStatus.SUCCEEDED,
        RunStatus.FAILED,
        RunStatus.EARLY_STOPPED,
        RunStatus.CANCELED,
    }
)

RECOVERABLE_ATTEMPT_STATUSES: frozenset[RunStatus] = frozenset(
    {
        RunStatus.PREEMPTED,
        RunStatus.WALLTIME_LIMIT,
        RunStatus.HW_FAULT,
    }
)


def utc_now() -> datetime:
    """Return current timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


def format_utc_iso(dt: datetime) -> str:
    """Format a timezone-aware datetime as canonical ISO-8601 UTC string."""
    if dt.tzinfo is None:
        raise ValueError("Timestamp must be timezone-aware UTC")
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def parse_utc_iso(value: str | datetime) -> datetime:
    """Parse an ISO-8601 timestamp string (or datetime) into timezone-aware UTC."""
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class EventType(StrEnumCompat):
    """Append-only event taxonomy recorded in StateStore (RFC 002 Section 2.1)."""

    # Campaign lifecycle & hoisted setup
    CAMPAIGN_CREATED = "CAMPAIGN_CREATED"
    CAMPAIGN_STATUS_CHANGED = "CAMPAIGN_STATUS_CHANGED"
    CAMPAIGN_COMPLETED = "CAMPAIGN_COMPLETED"
    ENV_READY = "ENV_READY"
    CONTROLLER_CHECKPOINT = "CONTROLLER_CHECKPOINT"

    # Run & attempt lifecycle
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

    # Control & signaling
    EARLY_STOP_REQUESTED = "EARLY_STOP_REQUESTED"
    EARLY_STOP_ACK = "EARLY_STOP_ACK"

    # Live telemetry, checkpoints, artifacts & assertions
    METRIC_STEP = "METRIC_STEP"
    METRIC_SUMMARY = "METRIC_SUMMARY"
    CHECKPOINT_SAVED = "CHECKPOINT_SAVED"
    ARTIFACT_REGISTERED = "ARTIFACT_REGISTERED"
    ARTIFACT_PRUNED = "ARTIFACT_PRUNED"
    ASSERTION_RECORDED = "ASSERTION_RECORDED"

    # Frontier coordination (RFC 004 controller <-> relay)
    FRONTIER_STAGED = "FRONTIER_STAGED"
    FRONTIER_PUBLISHED = "FRONTIER_PUBLISHED"
    FRONTIER_CLAIMED = "FRONTIER_CLAIMED"
    FRONTIER_DISPATCHED = "FRONTIER_DISPATCHED"
    FRONTIER_COMPLETED = "FRONTIER_COMPLETED"


CRITICAL_FSYNC_EVENT_TYPES: frozenset[EventType] = frozenset(
    {
        EventType.CAMPAIGN_CREATED,
        EventType.CAMPAIGN_COMPLETED,
        EventType.CONTROLLER_CHECKPOINT,
        EventType.RUN_STARTED,
        EventType.CHECKPOINT_SAVED,
        EventType.ATTEMPT_FINISHED,
        EventType.FAULT_CLASSIFIED,
        EventType.EARLY_STOP_REQUESTED,
        EventType.RUN_COMPLETED,
        EventType.RUN_FAILED,
        EventType.RUN_EARLY_STOPPED,
        EventType.RUN_CANCELED,
        EventType.FRONTIER_PUBLISHED,
        EventType.FRONTIER_CLAIMED,
    }
)


class FrontierStatus(StrEnumCompat):
    """Lifecycle status of a published FrontierAssignment."""

    PENDING = "PENDING"
    CLAIMED = "CLAIMED"
    DISPATCHED = "DISPATCHED"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELED = "CANCELED"


@dataclass(frozen=True, slots=True)
class StateEvent:
    """Immutable append-only event record in StateStore."""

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

    def __post_init__(self) -> None:
        if not isinstance(self.event_type, EventType):
            raw_et = str(self.event_type)
            if raw_et == "ATTEMPT_STARTED":
                raw_et = EventType.RUN_STARTED.value
            object.__setattr__(self, "event_type", EventType(raw_et))
        if isinstance(self.timestamp_utc, str):
            object.__setattr__(self, "timestamp_utc", parse_utc_iso(self.timestamp_utc))

    def validate(self) -> None:
        """Validate canonical StateEvent invariants."""
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"Unsupported schema_version: {self.schema_version}")
        if not isinstance(self.event_id, str) or not (1 <= len(self.event_id) <= 64):
            raise ValueError(f"Invalid event_id: {self.event_id!r}")
        if not isinstance(self.campaign_id, str) or not (1 <= len(self.campaign_id) <= 64):
            raise ValueError(f"Invalid campaign_id: {self.campaign_id!r}")
        if not isinstance(self.producer_id, str) or not (1 <= len(self.producer_id) <= 256):
            raise ValueError(f"Invalid producer_id: {self.producer_id!r}")
        if self.attempt is not None and self.attempt < 1:
            raise ValueError("attempt must be >= 1")
        if self.producer_seq < 1:
            raise ValueError("producer_seq must be >= 1")
        if self.fencing_token is not None and self.fencing_token < 1:
            raise ValueError("fencing_token must be >= 1")
        if self.store_seq is not None and self.store_seq < 1:
            raise ValueError("store_seq must be >= 1")
        if self.timestamp_utc.tzinfo is None:
            raise ValueError("timestamp_utc must be timezone-aware UTC")
        if not isinstance(self.payload, dict):
            raise ValueError("payload must be a dict")

    def to_dict(self) -> dict[str, Any]:
        """Serialize to canonical JSON-compatible dictionary."""
        return {
            "schema_version": self.schema_version,
            "event_id": self.event_id,
            "campaign_id": self.campaign_id,
            "event_type": self.event_type.value,
            "timestamp_utc": format_utc_iso(self.timestamp_utc),
            "producer_id": self.producer_id,
            "producer_seq": self.producer_seq,
            "run_id": self.run_id,
            "attempt": self.attempt,
            "fencing_token": self.fencing_token,
            "store_seq": self.store_seq,
            "payload": self.payload,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StateEvent:
        """Deserialize from canonical dictionary."""
        raw_et = str(data["event_type"])
        if raw_et == "ATTEMPT_STARTED":
            raw_et = EventType.RUN_STARTED.value
        return cls(
            schema_version=str(data.get("schema_version", SCHEMA_VERSION)),
            event_id=str(data["event_id"]),
            campaign_id=str(data["campaign_id"]),
            event_type=EventType(raw_et),
            timestamp_utc=parse_utc_iso(data["timestamp_utc"]),
            producer_id=str(data["producer_id"]),
            producer_seq=int(data["producer_seq"]),
            run_id=data.get("run_id"),
            attempt=int(data["attempt"]) if data.get("attempt") is not None else None,
            fencing_token=(
                int(data["fencing_token"]) if data.get("fencing_token") is not None else None
            ),
            store_seq=int(data["store_seq"]) if data.get("store_seq") is not None else None,
            payload=dict(data.get("payload") or {}),
        )

    def with_store_seq(self, store_seq: int) -> StateEvent:
        """Return a copy of this event stamped with a Tier 3 monotonic `store_seq`."""
        return StateEvent(
            event_id=self.event_id,
            campaign_id=self.campaign_id,
            event_type=self.event_type,
            timestamp_utc=self.timestamp_utc,
            producer_id=self.producer_id,
            producer_seq=self.producer_seq,
            run_id=self.run_id,
            attempt=self.attempt,
            fencing_token=self.fencing_token,
            payload=dict(self.payload),
            store_seq=store_seq,
            schema_version=self.schema_version,
        )


def encode_cursor_token(
    *,
    store_seq: int | None = None,
    shard_watermarks: Mapping[str, str] | None = None,
) -> str:
    """Encode a cursor state into an opaque URL-safe base64 token."""
    doc = {
        "v": 2,
        "s": store_seq,
        "w": dict(sorted((shard_watermarks or {}).items())),
    }
    raw = json.dumps(doc, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii")


def decode_cursor_token(token: str) -> tuple[int | None, dict[str, str]]:
    """Decode an opaque cursor token back into `(store_seq, shard_watermarks)`."""
    if not token:
        return None, {}
    raw = base64.urlsafe_b64decode(token.encode("ascii"))
    doc = json.loads(raw.decode("utf-8"))
    store_seq = int(doc["s"]) if doc.get("s") is not None else None
    watermarks = {str(k): str(v) for k, v in (doc.get("w") or {}).items()}
    return store_seq, watermarks


@dataclass(frozen=True, slots=True)
class EventCursor:
    """Backend-portable pagination/subscription watermark."""

    token: str
    store_seq: int | None = None
    shard_watermarks: dict[str, str] = field(default_factory=dict)

    @classmethod
    def empty(cls) -> EventCursor:
        """Return an initial cursor positioned before all events."""
        return cls(token=encode_cursor_token(), store_seq=None, shard_watermarks={})

    @classmethod
    def from_parts(
        cls,
        *,
        store_seq: int | None = None,
        shard_watermarks: Mapping[str, str] | None = None,
    ) -> EventCursor:
        wm = dict(shard_watermarks or {})
        return cls(
            token=encode_cursor_token(store_seq=store_seq, shard_watermarks=wm),
            store_seq=store_seq,
            shard_watermarks=wm,
        )

    @classmethod
    def from_token(cls, token: str) -> EventCursor:
        store_seq, wm = decode_cursor_token(token)
        return cls(token=token, store_seq=store_seq, shard_watermarks=wm)

    def to_dict(self) -> dict[str, Any]:
        return {
            "token": self.token,
            "store_seq": self.store_seq,
            "shard_watermarks": dict(self.shard_watermarks),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EventCursor:
        token = str(data.get("token", ""))
        store_seq = int(data["store_seq"]) if data.get("store_seq") is not None else None
        wm = {str(k): str(v) for k, v in (data.get("shard_watermarks") or {}).items()}
        if not token:
            token = encode_cursor_token(store_seq=store_seq, shard_watermarks=wm)
        return cls(token=token, store_seq=store_seq, shard_watermarks=wm)


@dataclass(frozen=True, slots=True)
class Lease:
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
        self,
        now: datetime | None = None,
        safety_margin_sec: float = 0.0,
    ) -> bool:
        """Return True if lease has reached or passed its local expiration threshold."""
        ref = now or utc_now()
        return ref.timestamp() >= (self.expires_at.timestamp() - safety_margin_sec)

    def to_dict(self) -> dict[str, Any]:
        return {
            "campaign_id": self.campaign_id,
            "lease_name": self.lease_name,
            "owner_id": self.owner_id,
            "fencing_token": self.fencing_token,
            "acquired_at": format_utc_iso(self.acquired_at),
            "expires_at": format_utc_iso(self.expires_at),
            "ttl_sec": self.ttl_sec,
            "backend_etag_or_gen": self.backend_etag_or_gen,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Lease:
        return cls(
            campaign_id=str(data["campaign_id"]),
            lease_name=str(data["lease_name"]),
            owner_id=str(data["owner_id"]),
            fencing_token=int(data["fencing_token"]),
            acquired_at=parse_utc_iso(data["acquired_at"]),
            expires_at=parse_utc_iso(data["expires_at"]),
            ttl_sec=float(data["ttl_sec"]),
            backend_etag_or_gen=data.get("backend_etag_or_gen"),
            metadata={str(k): str(v) for k, v in (data.get("metadata") or {}).items()},
        )


@dataclass(frozen=True, slots=True)
class FrontierAssignment:
    """Batch of ready experiments published by CampaignController for dispatch or relay pull."""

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
    created_at: datetime = field(default_factory=utc_now)
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.status, FrontierStatus):
            object.__setattr__(self, "status", FrontierStatus(self.status))
        if not isinstance(self.run_ids, tuple):
            object.__setattr__(self, "run_ids", tuple(self.run_ids))
        if isinstance(self.created_at, str):
            object.__setattr__(self, "created_at", parse_utc_iso(self.created_at))
        if isinstance(self.claimed_at, str):
            object.__setattr__(self, "claimed_at", parse_utc_iso(self.claimed_at))
        if isinstance(self.claim_expires_at, str):
            object.__setattr__(self, "claim_expires_at", parse_utc_iso(self.claim_expires_at))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "frontier_id": self.frontier_id,
            "campaign_id": self.campaign_id,
            "frontier_seq": self.frontier_seq,
            "target_system": self.target_system,
            "dispatch_mode": self.dispatch_mode,
            "fencing_token": self.fencing_token,
            "run_ids": list(self.run_ids),
            "experiment_ir_refs": dict(self.experiment_ir_refs),
            "status": self.status.value,
            "claimed_by": self.claimed_by,
            "claimed_at": format_utc_iso(self.claimed_at) if self.claimed_at is not None else None,
            "claim_expires_at": (
                format_utc_iso(self.claim_expires_at)
                if self.claim_expires_at is not None
                else None
            ),
            "created_at": format_utc_iso(self.created_at),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FrontierAssignment:
        dispatch_raw = str(data["dispatch_mode"])
        if dispatch_raw not in ("direct_push", "pull_relay"):
            raise ValueError(f"Invalid dispatch_mode: {dispatch_raw!r}")
        dispatch_mode: Literal["direct_push", "pull_relay"] = (
            "direct_push" if dispatch_raw == "direct_push" else "pull_relay"
        )
        return cls(
            schema_version=str(data.get("schema_version", SCHEMA_VERSION)),
            frontier_id=str(data["frontier_id"]),
            campaign_id=str(data["campaign_id"]),
            frontier_seq=int(data["frontier_seq"]),
            target_system=str(data["target_system"]),
            dispatch_mode=dispatch_mode,
            fencing_token=int(data["fencing_token"]),
            run_ids=tuple(str(r) for r in data.get("run_ids", ())),
            experiment_ir_refs={
                str(k): str(v) for k, v in (data.get("experiment_ir_refs") or {}).items()
            },
            status=FrontierStatus(data.get("status", FrontierStatus.PENDING.value)),
            claimed_by=data.get("claimed_by"),
            claimed_at=(
                parse_utc_iso(data["claimed_at"]) if data.get("claimed_at") is not None else None
            ),
            claim_expires_at=(
                parse_utc_iso(data["claim_expires_at"])
                if data.get("claim_expires_at") is not None
                else None
            ),
            created_at=(
                parse_utc_iso(data["created_at"])
                if data.get("created_at") is not None
                else utc_now()
            ),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass(frozen=True, slots=True)
class AttemptSnapshot:
    """Folded snapshot of a single physical scheduler attempt."""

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

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "attempt": self.attempt,
            "status": self.status.value,
            "scheduler_job_id": self.scheduler_job_id,
            "scheduler_backend": self.scheduler_backend,
            "nodes": list(self.nodes),
            "excluded_nodes": list(self.excluded_nodes),
            "exit_code": self.exit_code,
            "fault_class": self.fault_class.value if self.fault_class is not None else None,
            "checkpoint_ref": self.checkpoint_ref,
            "start_ts": format_utc_iso(self.start_ts) if self.start_ts is not None else None,
            "end_ts": format_utc_iso(self.end_ts) if self.end_ts is not None else None,
            "last_heartbeat_ts": (
                format_utc_iso(self.last_heartbeat_ts)
                if self.last_heartbeat_ts is not None
                else None
            ),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AttemptSnapshot:
        return cls(
            run_id=str(data["run_id"]),
            attempt=int(data["attempt"]),
            status=RunStatus(data["status"]),
            scheduler_job_id=data.get("scheduler_job_id"),
            scheduler_backend=data.get("scheduler_backend"),
            nodes=tuple(str(n) for n in data.get("nodes", ())),
            excluded_nodes=tuple(str(n) for n in data.get("excluded_nodes", ())),
            exit_code=int(data["exit_code"]) if data.get("exit_code") is not None else None,
            fault_class=(
                FaultClass(data["fault_class"]) if data.get("fault_class") is not None else None
            ),
            checkpoint_ref=data.get("checkpoint_ref"),
            start_ts=(
                parse_utc_iso(data["start_ts"]) if data.get("start_ts") is not None else None
            ),
            end_ts=parse_utc_iso(data["end_ts"]) if data.get("end_ts") is not None else None,
            last_heartbeat_ts=(
                parse_utc_iso(data["last_heartbeat_ts"])
                if data.get("last_heartbeat_ts") is not None
                else None
            ),
        )


@dataclass(frozen=True, slots=True)
class RunSnapshot:
    """Folded logical run snapshot invariant across physical retries."""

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

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "campaign_id": self.campaign_id,
            "parent_run_id": self.parent_run_id,
            "frontier_id": self.frontier_id,
            "workload": self.workload,
            "system": self.system,
            "env_hash": self.env_hash,
            "status": self.status.value,
            "current_attempt": self.current_attempt,
            "early_stop_requested": self.early_stop_requested,
            "early_stop_reason": self.early_stop_reason,
            "latest_checkpoint_ref": self.latest_checkpoint_ref,
            "latest_metrics": dict(self.latest_metrics),
            "attempts": {str(k): v.to_dict() for k, v in sorted(self.attempts.items())},
            "updated_at": format_utc_iso(self.updated_at) if self.updated_at is not None else None,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RunSnapshot:
        return cls(
            run_id=str(data["run_id"]),
            campaign_id=str(data["campaign_id"]),
            parent_run_id=data.get("parent_run_id"),
            frontier_id=data.get("frontier_id"),
            workload=str(data.get("workload", "")),
            system=str(data.get("system", "")),
            env_hash=str(data.get("env_hash", "")),
            status=RunStatus(data["status"]),
            current_attempt=int(data.get("current_attempt", 0)),
            early_stop_requested=bool(data.get("early_stop_requested", False)),
            early_stop_reason=data.get("early_stop_reason"),
            latest_checkpoint_ref=data.get("latest_checkpoint_ref"),
            latest_metrics={
                str(k): float(v) for k, v in (data.get("latest_metrics") or {}).items()
            },
            attempts={
                int(k): AttemptSnapshot.from_dict(v)
                for k, v in (data.get("attempts") or {}).items()
            },
            updated_at=(
                parse_utc_iso(data["updated_at"]) if data.get("updated_at") is not None else None
            ),
        )


@dataclass(frozen=True, slots=True)
class CampaignSnapshot:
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

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "campaign_id": self.campaign_id,
            "name": self.name,
            "mode": self.mode,
            "status": self.status.value,
            "cursor": self.cursor.to_dict(),
            "runs": {k: v.to_dict() for k, v in sorted(self.runs.items())},
            "frontiers": {k: v.to_dict() for k, v in sorted(self.frontiers.items())},
            "active_leases": {k: v.to_dict() for k, v in sorted(self.active_leases.items())},
            "controller_state": dict(self.controller_state),
            "highest_fencing_token": self.highest_fencing_token,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CampaignSnapshot:
        mode_raw = str(data.get("mode", "matrix"))
        mode: Literal["matrix", "dag", "policy"]
        if mode_raw == "dag":
            mode = "dag"
        elif mode_raw == "policy":
            mode = "policy"
        else:
            mode = "matrix"
        return cls(
            schema_version=str(data.get("schema_version", SCHEMA_VERSION)),
            campaign_id=str(data["campaign_id"]),
            name=str(data.get("name", "")),
            mode=mode,
            status=RunStatus(data.get("status", RunStatus.PENDING.value)),
            cursor=EventCursor.from_dict(data.get("cursor") or {}),
            runs={str(k): RunSnapshot.from_dict(v) for k, v in (data.get("runs") or {}).items()},
            frontiers={
                str(k): FrontierAssignment.from_dict(v)
                for k, v in (data.get("frontiers") or {}).items()
            },
            active_leases={
                str(k): Lease.from_dict(v) for k, v in (data.get("active_leases") or {}).items()
            },
            controller_state=dict(data.get("controller_state") or {}),
            highest_fencing_token=int(data.get("highest_fencing_token", 0)),
        )


__all__ = [
    "SCHEMA_VERSION",
    "RunStatus",
    "FaultClass",
    "CampaignMode",
    "DispatchMode",
    "MaterializationMode",
    "TERMINAL_RUN_STATUSES",
    "RECOVERABLE_ATTEMPT_STATUSES",
    "CRITICAL_FSYNC_EVENT_TYPES",
    "EventType",
    "FrontierStatus",
    "StateEvent",
    "EventCursor",
    "Lease",
    "FrontierAssignment",
    "AttemptSnapshot",
    "RunSnapshot",
    "CampaignSnapshot",
    "utc_now",
    "format_utc_iso",
    "parse_utc_iso",
    "encode_cursor_token",
    "decode_cursor_token",
    "generate_ulid",
    "generate_uuidv7",
]
