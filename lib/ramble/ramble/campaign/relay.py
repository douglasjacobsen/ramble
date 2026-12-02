# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""User-space Pull Relay (`ramble relay --system <name>`) for firewalled HPC clusters (ADR-05)."""

from __future__ import annotations

import hashlib
import json
import os
import socket
import sqlite3
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ramble.campaign.contracts import (
    SCHEMA_VERSION,
    EnvironmentHoistProtocol,
    EventCursor,
    EventType,
    FrontierAssignment,
    FrontierStatus,
    InputStageProtocol,
    StateEvent,
    StateStoreProtocol,
)
from ramble.campaign.dispatch import (
    LocalPushDispatcher,
    PushDispatcher,
    format_ramble_job_comment,
)
from ramble.campaign.graph import Frontier
from ramble.ir import (
    ArtifactRole,
    EnvironmentStackIR,
    ExecutionPlanIR,
    ExperimentIR,
    OuterLauncherIR,
    StorageMode,
    generate_ulid,
    generate_uuidv7,
)


class RelayTrustError(PermissionError):
    """Raised when a claimed FrontierAssignment violates RelayTrustPolicy."""


@dataclass(frozen=True)
class RelayTrustPolicy:
    """Allow-list security policy evaluated before a relay executes any remote frontier."""

    allowed_campaign_ids: frozenset[str] | None = None
    allowed_workloads: frozenset[str] | None = None
    allowed_work_root: Path | None = None
    forbid_shell_escapes: bool = True

    def validate_experiments(
        self,
        campaign_id: str,
        experiments: Sequence[ExperimentIR],
    ) -> None:
        if self.allowed_campaign_ids is not None and campaign_id not in self.allowed_campaign_ids:
            raise RelayTrustError(f"Campaign '{campaign_id}' is not in relay allowed_campaign_ids")
        for exp in experiments:
            if (
                self.allowed_workloads is not None
                and exp.workload.name not in self.allowed_workloads
                and f"{exp.workload.application}.{exp.workload.name}" not in self.allowed_workloads
            ):
                raise RelayTrustError(
                    f"Workload '{exp.workload.name}' is not in relay allowed_workloads"
                )
            if self.allowed_work_root is not None:
                root_resolved = self.allowed_work_root.resolve()
                for layer in exp.environment.layers:
                    for mnt in layer.mounts:
                        if mnt.kind == "bind" and mnt.source.startswith("/"):
                            src_path = Path(mnt.source).resolve()
                            if root_resolved != src_path and root_resolved not in src_path.parents:
                                raise RelayTrustError(
                                    f"Mount source '{mnt.source}' escapes allowed_work_root "
                                    f"'{self.allowed_work_root}'"
                                )


@dataclass(frozen=True)
class RelayHeartbeat:
    """RFC 004 Section 3.3 relay heartbeat schema."""

    relay_id: str
    system: str
    capabilities: tuple[str, ...]
    max_queued_jobs: int
    current_queued_jobs: int
    local_storage_tier: str
    last_heartbeat_ts: str
    ttl_sec: int = 90
    status: str = "HEALTHY"
    ramble_version: str = SCHEMA_VERSION
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "relay_id": self.relay_id,
            "system": self.system,
            "ramble_version": self.ramble_version,
            "capabilities": list(self.capabilities),
            "max_queued_jobs": self.max_queued_jobs,
            "current_queued_jobs": self.current_queued_jobs,
            "local_storage_tier": self.local_storage_tier,
            "last_heartbeat_ts": self.last_heartbeat_ts,
            "ttl_sec": self.ttl_sec,
            "status": self.status,
        }


class RelayLedger:
    """Local stdlib SQLite ledger (`$WORK_ROOT/relay_ledger.db`) enabling crash-safe adoption."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute("""
                CREATE TABLE IF NOT EXISTS submitted_jobs (
                    campaign_id TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    attempt INTEGER NOT NULL,
                    scheduler_job_id TEXT NOT NULL,
                    frontier_id TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'QUEUED',
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (campaign_id, run_id, attempt)
                )
                """)
            self._conn.execute("""
                CREATE TABLE IF NOT EXISTS hoisted_envs (
                    system TEXT NOT NULL,
                    env_hash TEXT NOT NULL,
                    lock_ids_json TEXT NOT NULL,
                    PRIMARY KEY (system, env_hash)
                )
                """)
            self._conn.execute("""
                CREATE TABLE IF NOT EXISTS watermarks (
                    scope TEXT PRIMARY KEY,
                    cursor_token TEXT NOT NULL
                )
                """)

    def get_job_id(self, campaign_id: str, run_id: str, attempt: int) -> str | None:
        row = self._conn.execute(
            "SELECT scheduler_job_id FROM submitted_jobs "
            "WHERE campaign_id=? AND run_id=? AND attempt=?",
            (campaign_id, run_id, attempt),
        ).fetchone()
        return str(row[0]) if row else None

    def record_job(
        self,
        campaign_id: str,
        run_id: str,
        attempt: int,
        scheduler_job_id: str,
        frontier_id: str,
    ) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO submitted_jobs (
                    campaign_id, run_id, attempt, scheduler_job_id,
                    frontier_id, status, created_at
                )
                VALUES (?, ?, ?, ?, ?, 'QUEUED', ?)
                """,
                (
                    campaign_id,
                    run_id,
                    attempt,
                    scheduler_job_id,
                    frontier_id,
                    datetime.now(timezone.utc).isoformat(),
                ),
            )

    def list_active_jobs(self, campaign_id: str | None = None) -> list[tuple[str, str, int, str]]:
        if campaign_id is not None:
            rows = self._conn.execute(
                "SELECT campaign_id, run_id, attempt, scheduler_job_id FROM submitted_jobs "
                "WHERE campaign_id=? AND status NOT IN ('COMPLETED', 'CANCELED', 'FAILED')",
                (campaign_id,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT campaign_id, run_id, attempt, scheduler_job_id FROM submitted_jobs "
                "WHERE status NOT IN ('COMPLETED', 'CANCELED', 'FAILED')"
            ).fetchall()
        return [(str(r[0]), str(r[1]), int(r[2]), str(r[3])) for r in rows]

    def mark_job_status(self, campaign_id: str, run_id: str, attempt: int, status: str) -> None:
        with self._conn:
            self._conn.execute(
                "UPDATE submitted_jobs SET status=? "
                "WHERE campaign_id=? AND run_id=? AND attempt=?",
                (status, campaign_id, run_id, attempt),
            )

    def is_env_hoisted(self, system: str, env_hash: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM hoisted_envs WHERE system=? AND env_hash=?",
            (system, env_hash),
        ).fetchone()
        return row is not None

    def mark_env_hoisted(self, system: str, env_hash: str, lock_ids: Sequence[str]) -> None:
        with self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO hoisted_envs "
                "(system, env_hash, lock_ids_json) VALUES (?, ?, ?)",
                (system, env_hash, json.dumps(list(lock_ids))),
            )

    def get_watermark(self, scope: str) -> str | None:
        row = self._conn.execute(
            "SELECT cursor_token FROM watermarks WHERE scope=?", (scope,)
        ).fetchone()
        return str(row[0]) if row else None

    def set_watermark(self, scope: str, cursor_token: str) -> None:
        with self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO watermarks (scope, cursor_token) VALUES (?, ?)",
                (scope, cursor_token),
            )

    def close(self) -> None:
        self._conn.close()


@dataclass
class RelayTickSummary:
    """Summary of one `RelayWorker.run_once()` iteration."""

    heartbeat_emitted: bool = False
    claimed_frontier_ids: list[str] = field(default_factory=list)
    adopted_runs: list[str] = field(default_factory=list)
    submitted_runs: list[str] = field(default_factory=list)
    outbox_events_forwarded: int = 0
    artifacts_exported: int = 0
    inbox_signals_handled: int = 0


class RelayWorker:
    """Pull Relay daemon bridging a firewalled HPC cluster and a shared Tier 2/3 StateStore."""

    def __init__(
        self,
        *,
        system: str,
        shared_store: StateStoreProtocol,
        local_store: StateStoreProtocol,
        work_root: Path | str,
        local_dispatcher: PushDispatcher | None = None,
        artifact_staging_uri: str | None = None,
        artifact_uploader: Callable[[Path, str], tuple[str, str]] | None = None,
        scheduler_discovery_fn: Callable[[], Mapping[tuple[str, str, int], str]] | None = None,
        env_hoist: EnvironmentHoistProtocol | None = None,
        input_stager: InputStageProtocol | None = None,
        trust_policy: RelayTrustPolicy | None = None,
        capabilities: Sequence[str] = ("spack", "slurm"),
        max_queued_jobs: int = 200,
        heartbeat_sec: int = 30,
        relay_id: str | None = None,
    ) -> None:
        self.system = system
        self.shared_store = shared_store
        self.local_store = local_store
        self.work_root = Path(work_root)
        self.work_root.mkdir(parents=True, exist_ok=True)
        self.local_dispatcher: PushDispatcher = local_dispatcher or LocalPushDispatcher()
        self.artifact_staging_uri = artifact_staging_uri
        self._artifact_uploader = artifact_uploader
        self._scheduler_discovery_fn = scheduler_discovery_fn
        self._env_hoist = env_hoist
        self._input_stager = input_stager
        self.trust_policy = trust_policy
        self.capabilities = tuple(capabilities)
        self.max_queued_jobs = max_queued_jobs
        self.heartbeat_sec = heartbeat_sec

        hostname = socket.gethostname().split(".")[0]
        self.relay_id = relay_id or f"{system}:{hostname}:{os.getpid()}:{generate_ulid()[:8]}"
        self.ledger = RelayLedger(self.work_root / "relay_ledger.db")
        self._producer_seq = 0
        self._handled_inbox_events: set[str] = set()

    def _next_seq(self) -> int:
        self._producer_seq += 1
        return self._producer_seq

    def emit_heartbeat(self) -> RelayHeartbeat:
        active = self.ledger.list_active_jobs()
        hb = RelayHeartbeat(
            relay_id=self.relay_id,
            system=self.system,
            capabilities=self.capabilities,
            max_queued_jobs=self.max_queued_jobs,
            current_queued_jobs=len(active),
            local_storage_tier=f"file://{self.work_root / '.ramble' / 'state'}",
            last_heartbeat_ts=datetime.now(timezone.utc).isoformat(),
            ttl_sec=3 * self.heartbeat_sec,
            status="HEALTHY",
        )
        if hasattr(self.shared_store, "put_relay_heartbeat"):
            self.shared_store.put_relay_heartbeat(self.relay_id, hb.to_dict())
        hb_file = self.work_root / "heartbeat.json"
        hb_file.write_text(json.dumps(hb.to_dict(), indent=2), encoding="utf-8")
        return hb

    def _decode_experiments(self, assignment: FrontierAssignment) -> list[ExperimentIR]:
        experiments: list[ExperimentIR] = []
        for rid in assignment.run_ids:
            raw = assignment.experiment_ir_refs.get(rid)
            if not raw:
                raise ValueError(
                    f"Missing ExperimentIR ref for run '{rid}' in {assignment.frontier_id}"
                )
            data = json.loads(raw)
            experiments.append(ExperimentIR.from_dict(data))
        return experiments

    def poll_and_claim_once(
        self,
        campaign_id: str,
        *,
        lease_ttl_sec: float = 300.0,
    ) -> tuple[FrontierAssignment | None, list[str], list[str]]:
        """Atomically claim one pending frontier, verify trust, adopt in-flight jobs, or submit."""
        claimed = self.shared_store.claim_frontier(
            campaign_id,
            self.system,
            claimant_id=self.relay_id,
            lease_ttl_sec=lease_ttl_sec,
        )
        if claimed is None:
            return None, [], []

        experiments = self._decode_experiments(claimed)
        if self.trust_policy is not None:
            self.trust_policy.validate_experiments(campaign_id, experiments)

        # Local software hoisting for uncached env_hashes
        prepare_envs = claimed.metadata.get("prepare_envs", [])
        for directive in prepare_envs:
            if not isinstance(directive, Mapping):
                continue
            eh = str(directive.get("env_hash", ""))
            if eh and not self.ledger.is_env_hoisted(self.system, eh):
                lock_ids: list[str] = []
                if self._env_hoist is not None and "environment" in directive:
                    env_stack = EnvironmentStackIR.from_dict(directive["environment"])
                    lock_ids = self._env_hoist.deploy_software(self.system, env_stack)
                self.ledger.mark_env_hoisted(self.system, eh, lock_ids)
                self.shared_store.append_event(
                    StateEvent(
                        event_id=generate_uuidv7(),
                        campaign_id=campaign_id,
                        event_type=EventType.ENV_READY,
                        timestamp_utc=datetime.now(timezone.utc),
                        producer_id=self.relay_id,
                        producer_seq=self._next_seq(),
                        payload={
                            "system": self.system,
                            "env_hash": eh,
                            "lock_artifact_ids": lock_ids,
                        },
                    )
                )

        # Stage static inputs locally if hook configured
        if self._input_stager is not None:
            for exp in experiments:
                for inp in exp.workload.inputs:
                    if inp.role == ArtifactRole.INPUT:
                        self._input_stager.stage_input(self.system, inp)

        # Idempotent local adoption check: check local SQLite ledger AND live scheduler comments
        live_jobs: Mapping[tuple[str, str, int], str] = (
            self._scheduler_discovery_fn() if self._scheduler_discovery_fn is not None else {}
        )
        attempts_meta: Mapping[str, Any] = claimed.metadata.get("attempts", {})
        adopted: list[str] = []
        to_submit_exps: list[ExperimentIR] = []
        job_ids: dict[str, str] = {}

        for exp in experiments:
            att = int(attempts_meta.get(exp.run_id, 1))
            existing_jid = self.ledger.get_job_id(campaign_id, exp.run_id, att)
            if existing_jid is None:
                existing_jid = live_jobs.get((campaign_id, exp.run_id, att))
            if existing_jid is not None:
                adopted.append(exp.run_id)
                job_ids[exp.run_id] = existing_jid
                self.ledger.record_job(
                    campaign_id, exp.run_id, att, existing_jid, claimed.frontier_id
                )
            else:
                to_submit_exps.append(exp)

        submitted: list[str] = []
        if to_submit_exps:
            local_state_uri = f"file://{self.work_root / '.ramble' / 'state'}"
            sub_attempts = {e.run_id: int(attempts_meta.get(e.run_id, 1)) for e in to_submit_exps}
            sub_frontier = Frontier(
                schema_version=SCHEMA_VERSION,
                frontier_id=claimed.frontier_id,
                campaign_id=campaign_id,
                frontier_seq=claimed.frontier_seq,
                mode="dag",
                target_system=self.system,
                run_ids=tuple(e.run_id for e in to_submit_exps),
                attempts=sub_attempts,
                experiments=tuple(to_submit_exps),
                env_hashes=frozenset(e.env_hash for e in to_submit_exps),
                dispatch_strategy=claimed.metadata.get("dispatch_strategy", "bulk_array"),
                idempotency_key=str(
                    claimed.metadata.get("idempotency_key", f"relay:{claimed.frontier_id}")
                ),
            )
            plans: dict[str, ExecutionPlanIR] = {}
            for exp in to_submit_exps:
                att = sub_attempts[exp.run_id]
                run_dir = self.work_root / "runs" / campaign_id / exp.run_id / f"a{att}"
                run_dir.mkdir(parents=True, exist_ok=True)
                plans[exp.run_id] = ExecutionPlanIR(
                    run_id=exp.run_id,
                    attempt=att,
                    outer_launcher=OuterLauncherIR(
                        backend=exp.system.workflow_manager,
                        scheduler_directives={
                            "comment": format_ramble_job_comment(campaign_id, exp.run_id, att)
                        },
                    ),
                    env_vars={
                        "RAMBLE_STATE_STORE_URI": local_state_uri,
                        "RAMBLE_CAMPAIGN_ID": campaign_id,
                        "RAMBLE_RUN_ID": exp.run_id,
                        "RAMBLE_ATTEMPT": str(att),
                    },
                    working_dir=str(run_dir),
                )
            new_jids = self.local_dispatcher.dispatch(sub_frontier, plans)
            for rid, jid in new_jids.items():
                att = sub_attempts[rid]
                self.ledger.record_job(campaign_id, rid, att, jid, claimed.frontier_id)
                job_ids[rid] = jid
                submitted.append(rid)

        # Publish FRONTIER_DISPATCHED + per-run RUN_QUEUED to shared StateStore
        now = datetime.now(timezone.utc)
        events_out: list[StateEvent] = [
            StateEvent(
                event_id=generate_uuidv7(),
                campaign_id=campaign_id,
                event_type=EventType.FRONTIER_DISPATCHED,
                timestamp_utc=now,
                producer_id=self.relay_id,
                producer_seq=self._next_seq(),
                payload={
                    "frontier_id": claimed.frontier_id,
                    "frontier_seq": claimed.frontier_seq,
                    "relay_id": self.relay_id,
                    "adopted_runs": adopted,
                    "submitted_runs": submitted,
                },
            )
        ]
        for exp in experiments:
            att = int(attempts_meta.get(exp.run_id, 1))
            events_out.append(
                StateEvent(
                    event_id=generate_uuidv7(),
                    campaign_id=campaign_id,
                    event_type=EventType.RUN_QUEUED,
                    timestamp_utc=now,
                    producer_id=self.relay_id,
                    producer_seq=self._next_seq(),
                    run_id=exp.run_id,
                    attempt=att,
                    payload={
                        "scheduler_job_id": job_ids[exp.run_id],
                        "scheduler_backend": self.local_dispatcher.dispatcher_name,
                        "adopted": exp.run_id in adopted,
                    },
                )
            )
        self.shared_store.append_events(events_out)
        if hasattr(self.shared_store, "mark_frontier_status"):
            self.shared_store.mark_frontier_status(
                campaign_id, claimed.frontier_id, FrontierStatus.DISPATCHED
            )
        return claimed, adopted, submitted

    def _load_cursor(self, scope: str) -> EventCursor | None:
        raw = self.ledger.get_watermark(scope)
        if raw is None:
            return None
        if raw.startswith("{"):
            data = json.loads(raw)
            return EventCursor(
                token=str(data.get("token", "")),
                store_seq=data.get("store_seq"),
                shard_watermarks={
                    str(k): str(v) for k, v in data.get("shard_watermarks", {}).items()
                },
            )
        return EventCursor(token=raw, store_seq=int(raw) if raw.isdigit() else None)

    def _save_cursor(self, scope: str, cursor: EventCursor) -> None:
        self.ledger.set_watermark(
            scope,
            json.dumps(
                {
                    "token": cursor.token,
                    "store_seq": cursor.store_seq,
                    "shard_watermarks": dict(cursor.shard_watermarks),
                },
                sort_keys=True,
            ),
        )

    def sync_outbox_once(self, campaign_id: str) -> tuple[int, int]:
        """Bridge air-gapped Tier 1 StateEvents and cross-cluster artifacts to shared store."""
        wm_key = f"outbox:{campaign_id}"
        cursor = self._load_cursor(wm_key)
        local_events, next_cursor = self.local_store.read_events_since(campaign_id, cursor=cursor)
        forwarded = 0
        exported = 0
        if local_events:
            self.shared_store.append_events(local_events)
            forwarded = len(local_events)

            for ev in local_events:
                et = EventType(ev.event_type)
                if et == EventType.ATTEMPT_FINISHED and ev.run_id and ev.attempt:
                    self.ledger.mark_job_status(campaign_id, ev.run_id, ev.attempt, "COMPLETED")
                if et == EventType.ARTIFACT_REGISTERED and ev.payload.get("export_to_shared"):
                    local_path_raw = ev.payload.get("local_path") or ev.payload.get(
                        "uri", ""
                    ).replace("file://", "")
                    local_path = Path(local_path_raw)
                    if local_path.exists():
                        if self._artifact_uploader is not None and self.artifact_staging_uri:
                            staged_uri, fingerprint = self._artifact_uploader(
                                local_path, self.artifact_staging_uri
                            )
                        else:
                            digest = hashlib.sha256(local_path.read_bytes()).hexdigest()
                            base = (
                                self.artifact_staging_uri or f"file://{self.work_root / 'staging'}"
                            ).rstrip("/")
                            staged_uri = f"{base}/{campaign_id}/{ev.run_id}/{local_path.name}"
                            fingerprint = f"sha256:{digest}"
                        self.shared_store.append_event(
                            StateEvent(
                                event_id=generate_uuidv7(),
                                campaign_id=campaign_id,
                                event_type=EventType.ARTIFACT_REGISTERED,
                                timestamp_utc=datetime.now(timezone.utc),
                                producer_id=self.relay_id,
                                producer_seq=self._next_seq(),
                                run_id=ev.run_id,
                                attempt=ev.attempt,
                                payload={
                                    "artifact_id": str(
                                        ev.payload.get("artifact_id", generate_uuidv7())
                                    ),
                                    "role": str(ev.payload.get("role", ArtifactRole.INPUT.value)),
                                    "storage_mode": StorageMode.REFERENCE.value,
                                    "uri": staged_uri,
                                    "sha256_or_fingerprint": fingerprint,
                                },
                            )
                        )
                        exported += 1
            self._save_cursor(wm_key, next_cursor)
        return forwarded, exported

    def sync_inbox_once(self, campaign_id: str) -> int:
        """Forward EARLY_STOP_REQUESTED and RUN_CANCELED from shared store to local HPC jobs."""
        wm_key = f"inbox:{campaign_id}"
        cursor = self._load_cursor(wm_key)
        events, next_cursor = self.shared_store.read_events_since(
            campaign_id,
            cursor=cursor,
            event_types=(EventType.EARLY_STOP_REQUESTED, EventType.RUN_CANCELED),
        )
        handled = 0
        managed = {
            (cid, rid): (att, jid)
            for cid, rid, att, jid in self.ledger.list_active_jobs(campaign_id)
        }

        for ev in events:
            if ev.event_id in self._handled_inbox_events or ev.run_id is None:
                continue
            self._handled_inbox_events.add(ev.event_id)
            match = managed.get((campaign_id, ev.run_id))
            if match is None:
                continue
            att, jid = match
            et = EventType(ev.event_type)
            sig_dir = self.work_root / ".ramble" / "state" / "campaigns" / campaign_id / "signals"
            sig_dir.mkdir(parents=True, exist_ok=True)
            if et == EventType.EARLY_STOP_REQUESTED:
                sig_file = sig_dir / f"early_stop_{ev.run_id}.json"
                sig_file.write_text(
                    json.dumps(
                        {
                            "run_id": ev.run_id,
                            "attempt": att,
                            "reason": ev.payload.get("reason", "early_stop"),
                            "grace_period_sec": ev.payload.get("grace_period_sec", 60),
                        }
                    ),
                    encoding="utf-8",
                )
                self.local_dispatcher.cancel([jid], graceful=True, signal="USR1")
                self.ledger.mark_job_status(campaign_id, ev.run_id, att, "CANCELED")
                handled += 1
            elif et == EventType.RUN_CANCELED:
                self.local_dispatcher.cancel([jid], graceful=False, signal="TERM")
                self.ledger.mark_job_status(campaign_id, ev.run_id, att, "CANCELED")
                handled += 1

        self._save_cursor(wm_key, next_cursor)
        return handled

    def run_once(self, campaign_ids: Sequence[str]) -> RelayTickSummary:
        summary = RelayTickSummary()
        self.emit_heartbeat()
        summary.heartbeat_emitted = True
        for cid in campaign_ids:
            claimed, adopted, submitted = self.poll_and_claim_once(cid)
            if claimed is not None:
                summary.claimed_frontier_ids.append(claimed.frontier_id)
                summary.adopted_runs.extend(adopted)
                summary.submitted_runs.extend(submitted)
            fwd, exp = self.sync_outbox_once(cid)
            summary.outbox_events_forwarded += fwd
            summary.artifacts_exported += exp
            summary.inbox_signals_handled += self.sync_inbox_once(cid)
        return summary

    def close(self) -> None:
        self.ledger.close()


__all__ = [
    "RelayTrustError",
    "RelayTrustPolicy",
    "RelayHeartbeat",
    "RelayLedger",
    "RelayTickSummary",
    "RelayWorker",
]
