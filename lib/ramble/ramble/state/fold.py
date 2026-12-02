# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Deterministic event-to-snapshot folder implementing INV-1, INV-2, INV-4,
and the Terminal Immutability Rule (RFC 002 Section 2.1 & 2.3).

Hard ADR-15 rule: Python 3.10+ stdlib only.
"""

from __future__ import annotations

import heapq
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

from ramble.state.models import (
    TERMINAL_RUN_STATUSES,
    AttemptSnapshot,
    CampaignSnapshot,
    EventCursor,
    EventType,
    FaultClass,
    FrontierAssignment,
    FrontierStatus,
    Lease,
    RunSnapshot,
    RunStatus,
    StateEvent,
    parse_utc_iso,
)


def sort_events_causally(events: Iterable[StateEvent]) -> list[StateEvent]:
    """Deduplicate by `event_id` (INV-1) and sort deterministically (INV-2).

    Ordering rules:
    - If every deduplicated event carries a `store_seq` (Tier 3 DB), sort by `store_seq`
      while preserving per-`(producer_id, run_id, attempt)` `producer_seq` order.
    - Otherwise (Tiers 1-2 or mixed), perform a deterministic k-way merge across
      per-`(producer_id, run_id, attempt)` streams sorted by `(producer_seq, timestamp_utc,
      event_id)`. Within each producer stream, `producer_seq` is ALWAYS strictly respected
      even under wall-clock skew; across streams, the next ready event with minimum
      `(timestamp_utc, producer_id, producer_seq, event_id)` is emitted.
    """
    dedup: dict[str, StateEvent] = {}
    for ev in events:
        existing = dedup.get(ev.event_id)
        if existing is None:
            dedup[ev.event_id] = ev
        elif existing.store_seq is None and ev.store_seq is not None:
            dedup[ev.event_id] = ev

    unique = list(dedup.values())
    if not unique:
        return []

    if all(ev.store_seq is not None for ev in unique):
        return sorted(
            unique,
            key=lambda e: (
                e.store_seq if e.store_seq is not None else 0,
                e.timestamp_utc.timestamp(),
                e.event_id,
            ),
        )

    streams: dict[tuple[str, str | None, int | None], list[StateEvent]] = {}
    for ev in unique:
        stream_key = (ev.producer_id, ev.run_id, ev.attempt)
        streams.setdefault(stream_key, []).append(ev)

    stream_list: list[list[StateEvent]] = []
    for stream_events in streams.values():
        stream_events.sort(key=lambda e: (e.producer_seq, e.timestamp_utc.timestamp(), e.event_id))
        stream_list.append(stream_events)

    heap: list[tuple[float, str, int, str, int, int]] = []
    for s_idx, s_events in enumerate(stream_list):
        head = s_events[0]
        heapq.heappush(
            heap,
            (
                head.timestamp_utc.timestamp(),
                head.producer_id,
                head.producer_seq,
                head.event_id,
                s_idx,
                0,
            ),
        )

    ordered: list[StateEvent] = []
    while heap:
        _, _, _, _, s_idx, pos = heapq.heappop(heap)
        ordered.append(stream_list[s_idx][pos])
        next_pos = pos + 1
        if next_pos < len(stream_list[s_idx]):
            nxt = stream_list[s_idx][next_pos]
            heapq.heappush(
                heap,
                (
                    nxt.timestamp_utc.timestamp(),
                    nxt.producer_id,
                    nxt.producer_seq,
                    nxt.event_id,
                    s_idx,
                    next_pos,
                ),
            )
    return ordered


@dataclass
class _MutableAttempt:
    run_id: str
    attempt: int
    status: RunStatus = RunStatus.PENDING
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

    def freeze(self) -> AttemptSnapshot:
        return AttemptSnapshot(
            run_id=self.run_id,
            attempt=self.attempt,
            status=self.status,
            scheduler_job_id=self.scheduler_job_id,
            scheduler_backend=self.scheduler_backend,
            nodes=self.nodes,
            excluded_nodes=self.excluded_nodes,
            exit_code=self.exit_code,
            fault_class=self.fault_class,
            checkpoint_ref=self.checkpoint_ref,
            start_ts=self.start_ts,
            end_ts=self.end_ts,
            last_heartbeat_ts=self.last_heartbeat_ts,
        )


@dataclass
class _MutableRun:
    run_id: str
    campaign_id: str
    parent_run_id: str | None = None
    frontier_id: str | None = None
    workload: str = ""
    system: str = ""
    env_hash: str = ""
    status: RunStatus = RunStatus.PENDING
    current_attempt: int = 0
    early_stop_requested: bool = False
    early_stop_reason: str | None = None
    latest_checkpoint_ref: str | None = None
    latest_metrics: dict[str, float] = field(default_factory=dict)
    attempts: dict[int, _MutableAttempt] = field(default_factory=dict)
    updated_at: datetime | None = None

    def is_terminal(self) -> bool:
        return self.status in TERMINAL_RUN_STATUSES

    def get_attempt(self, attempt_num: int) -> _MutableAttempt:
        att = self.attempts.get(attempt_num)
        if att is None:
            att = _MutableAttempt(run_id=self.run_id, attempt=attempt_num)
            self.attempts[attempt_num] = att
        if attempt_num > self.current_attempt:
            self.current_attempt = attempt_num
        return att

    def freeze(self, *, include_terminal_attempts: bool = True) -> RunSnapshot:
        frozen_attempts: dict[int, AttemptSnapshot] = {}
        for k, v in sorted(self.attempts.items()):
            if include_terminal_attempts or k == self.current_attempt:
                frozen_attempts[k] = v.freeze()
        return RunSnapshot(
            run_id=self.run_id,
            campaign_id=self.campaign_id,
            parent_run_id=self.parent_run_id,
            frontier_id=self.frontier_id,
            workload=self.workload,
            system=self.system,
            env_hash=self.env_hash,
            status=self.status,
            current_attempt=self.current_attempt,
            early_stop_requested=self.early_stop_requested,
            early_stop_reason=self.early_stop_reason,
            latest_checkpoint_ref=self.latest_checkpoint_ref,
            latest_metrics=dict(self.latest_metrics),
            attempts=frozen_attempts,
            updated_at=self.updated_at,
        )


def _fault_class_to_run_status(fault_class: FaultClass | None) -> RunStatus | None:
    if fault_class is None:
        return None
    if fault_class == FaultClass.PREEMPTED:
        return RunStatus.PREEMPTED
    if fault_class == FaultClass.WALLTIME_LIMIT:
        return RunStatus.WALLTIME_LIMIT
    if fault_class in (
        FaultClass.GPU_XID,
        FaultClass.NCCL_TIMEOUT,
        FaultClass.NODE_UNREACHABLE,
    ):
        return RunStatus.HW_FAULT
    return None


def _coerce_mode(raw: Any) -> Literal["matrix", "dag", "policy"]:
    val = str(raw or "matrix")
    if val == "dag":
        return "dag"
    if val == "policy":
        return "policy"
    return "matrix"


def fold_campaign_snapshot(
    campaign_id: str,
    events: Iterable[StateEvent],
    cursor: EventCursor,
    *,
    active_leases: Mapping[str, Lease] | None = None,
    frontiers: Mapping[str, FrontierAssignment] | None = None,
    include_terminal_attempts: bool = True,
) -> CampaignSnapshot | None:
    """Deterministically fold a campaign's event log into a `CampaignSnapshot`.

    Returns `None` if no `CAMPAIGN_CREATED` event exists for `campaign_id`.
    """
    ordered = sort_events_causally(ev for ev in events if ev.campaign_id == campaign_id)

    created = False
    campaign_name = ""
    campaign_mode: Literal["matrix", "dag", "policy"] = "matrix"
    campaign_status = RunStatus.PENDING
    seen_fencing_token = 0
    active_leases_max_token = 0
    controller_state: dict[str, Any] = {}
    controller_checkpoint_token = 0

    runs: dict[str, _MutableRun] = {}
    folded_frontiers: dict[str, FrontierAssignment] = dict(frontiers or {})

    for lease in (active_leases or {}).values():
        if lease.fencing_token > active_leases_max_token:
            active_leases_max_token = lease.fencing_token

    def _ensure_run(rid: str) -> _MutableRun:
        run = runs.get(rid)
        if run is None:
            run = _MutableRun(run_id=rid, campaign_id=campaign_id)
            runs[rid] = run
        return run

    for ev in ordered:
        et = ev.event_type
        payload = ev.payload
        prev_seen_fencing_token = seen_fencing_token
        if ev.fencing_token is not None and ev.fencing_token > seen_fencing_token:
            seen_fencing_token = ev.fencing_token

        if et == EventType.CAMPAIGN_CREATED:
            created = True
            campaign_name = str(payload.get("name", campaign_name))
            campaign_mode = _coerce_mode(payload.get("mode", campaign_mode))
            status_val = payload.get("status")
            campaign_status = RunStatus(status_val) if status_val else RunStatus.PENDING
            continue

        if et == EventType.CAMPAIGN_STATUS_CHANGED:
            if "status" in payload:
                campaign_status = RunStatus(payload["status"])
            continue

        if et == EventType.CAMPAIGN_COMPLETED:
            status_val = payload.get("status")
            campaign_status = RunStatus(status_val) if status_val else RunStatus.SUCCEEDED
            continue

        if et == EventType.CONTROLLER_CHECKPOINT:
            tok = ev.fencing_token or 0
            if tok >= controller_checkpoint_token:
                controller_checkpoint_token = tok
                controller_state = dict(payload)
            continue

        if et in (
            EventType.FRONTIER_STAGED,
            EventType.FRONTIER_PUBLISHED,
            EventType.FRONTIER_CLAIMED,
            EventType.FRONTIER_DISPATCHED,
            EventType.FRONTIER_COMPLETED,
        ):
            fid = payload.get("frontier_id")
            if isinstance(fid, str) and fid:
                existing_f = folded_frontiers.get(fid)
                if et in (EventType.FRONTIER_STAGED, EventType.FRONTIER_PUBLISHED):
                    f_status = FrontierStatus.PENDING
                    if existing_f is None or (
                        (ev.fencing_token or int(payload.get("fencing_token", 0)))
                        >= existing_f.fencing_token
                    ):
                        dispatch_raw = str(payload.get("dispatch_mode", "direct_push"))
                        dispatch_mode: Literal["direct_push", "pull_relay"] = (
                            "pull_relay" if dispatch_raw == "pull_relay" else "direct_push"
                        )
                        folded_frontiers[fid] = FrontierAssignment(
                            frontier_id=fid,
                            campaign_id=campaign_id,
                            frontier_seq=int(payload.get("frontier_seq", 0)),
                            target_system=str(payload.get("target_system", "")),
                            dispatch_mode=dispatch_mode,
                            fencing_token=int(payload.get("fencing_token", ev.fencing_token or 0)),
                            run_ids=tuple(str(r) for r in payload.get("run_ids", ())),
                            experiment_ir_refs={
                                str(k): str(v)
                                for k, v in (payload.get("experiment_ir_refs") or {}).items()
                            },
                            status=f_status,
                            created_at=ev.timestamp_utc,
                            metadata=dict(payload.get("metadata") or {}),
                        )
                elif existing_f is not None:
                    if et == EventType.FRONTIER_CLAIMED:
                        folded_frontiers[fid] = FrontierAssignment(
                            frontier_id=existing_f.frontier_id,
                            campaign_id=existing_f.campaign_id,
                            frontier_seq=existing_f.frontier_seq,
                            target_system=existing_f.target_system,
                            dispatch_mode=existing_f.dispatch_mode,
                            fencing_token=existing_f.fencing_token,
                            run_ids=existing_f.run_ids,
                            experiment_ir_refs=dict(existing_f.experiment_ir_refs),
                            status=FrontierStatus.CLAIMED,
                            claimed_by=str(payload.get("claimed_by", "")) or existing_f.claimed_by,
                            claimed_at=ev.timestamp_utc,
                            claim_expires_at=(
                                parse_utc_iso(payload["claim_expires_at"])
                                if payload.get("claim_expires_at") is not None
                                else existing_f.claim_expires_at
                            ),
                            created_at=existing_f.created_at,
                            metadata=dict(existing_f.metadata),
                        )
                    elif et == EventType.FRONTIER_DISPATCHED:
                        folded_frontiers[fid] = FrontierAssignment(
                            frontier_id=existing_f.frontier_id,
                            campaign_id=existing_f.campaign_id,
                            frontier_seq=existing_f.frontier_seq,
                            target_system=existing_f.target_system,
                            dispatch_mode=existing_f.dispatch_mode,
                            fencing_token=existing_f.fencing_token,
                            run_ids=existing_f.run_ids,
                            experiment_ir_refs=dict(existing_f.experiment_ir_refs),
                            status=FrontierStatus.DISPATCHED,
                            claimed_by=existing_f.claimed_by,
                            claimed_at=existing_f.claimed_at,
                            claim_expires_at=existing_f.claim_expires_at,
                            created_at=existing_f.created_at,
                            metadata=dict(existing_f.metadata),
                        )
                    elif et == EventType.FRONTIER_COMPLETED:
                        end_status = FrontierStatus(
                            payload.get("status", FrontierStatus.COMPLETED.value)
                        )
                        folded_frontiers[fid] = FrontierAssignment(
                            frontier_id=existing_f.frontier_id,
                            campaign_id=existing_f.campaign_id,
                            frontier_seq=existing_f.frontier_seq,
                            target_system=existing_f.target_system,
                            dispatch_mode=existing_f.dispatch_mode,
                            fencing_token=existing_f.fencing_token,
                            run_ids=existing_f.run_ids,
                            experiment_ir_refs=dict(existing_f.experiment_ir_refs),
                            status=end_status,
                            claimed_by=existing_f.claimed_by,
                            claimed_at=existing_f.claimed_at,
                            claim_expires_at=existing_f.claim_expires_at,
                            created_at=existing_f.created_at,
                            metadata=dict(existing_f.metadata),
                        )
            continue

        if ev.run_id is None:
            continue

        run = _ensure_run(ev.run_id)
        run.updated_at = ev.timestamp_utc
        att_num = ev.attempt if ev.attempt is not None else max(run.current_attempt, 1)

        if et == EventType.RUN_REGISTERED:
            run.workload = str(payload.get("workload", run.workload))
            run.system = str(payload.get("system", run.system))
            run.env_hash = str(payload.get("env_hash", run.env_hash))
            if "parent_run_id" in payload:
                run.parent_run_id = payload["parent_run_id"]
            if "frontier_id" in payload:
                run.frontier_id = payload["frontier_id"]
            if not run.is_terminal():
                run.status = RunStatus.PENDING
            continue

        if et == EventType.RUN_STAGING:
            att = run.get_attempt(att_num)
            if not run.is_terminal():
                run.status = RunStatus.STAGING
                att.status = RunStatus.STAGING
            continue

        if et == EventType.RUN_QUEUED:
            att = run.get_attempt(att_num)
            if payload.get("scheduler_job_id") is not None:
                att.scheduler_job_id = str(payload["scheduler_job_id"])
            if payload.get("scheduler_backend") is not None:
                att.scheduler_backend = str(payload["scheduler_backend"])
            if payload.get("excluded_nodes") is not None:
                att.excluded_nodes = tuple(str(n) for n in payload["excluded_nodes"])
            if not run.is_terminal():
                run.status = RunStatus.QUEUED
                att.status = RunStatus.QUEUED
            continue

        if et == EventType.RUN_STARTED:
            att = run.get_attempt(att_num)
            if payload.get("nodes") is not None:
                att.nodes = tuple(str(n) for n in payload["nodes"])
            if payload.get("start_ts") is not None:
                att.start_ts = parse_utc_iso(payload["start_ts"])
            elif att.start_ts is None:
                att.start_ts = ev.timestamp_utc
            # Terminal Immutability Rule: late RUN_STARTED never regresses terminal status
            if not run.is_terminal():
                run.status = RunStatus.RUNNING
                att.status = RunStatus.RUNNING
            continue

        if et == EventType.HEARTBEAT:
            att = run.get_attempt(att_num)
            att.last_heartbeat_ts = ev.timestamp_utc
            # Terminal Immutability Rule: never mutates RunSnapshot.status
            continue

        if et == EventType.METRIC_STEP:
            metrics = payload.get("metrics")
            if isinstance(metrics, Mapping):
                for m_name, m_val in metrics.items():
                    if isinstance(m_val, (int, float)) and not isinstance(m_val, bool):
                        run.latest_metrics[str(m_name)] = float(m_val)
            # Terminal Immutability Rule: never mutates RunSnapshot.status
            continue

        if et == EventType.METRIC_SUMMARY:
            metric_name = payload.get("metric_name")
            val = payload.get("value")
            if (
                isinstance(metric_name, str)
                and isinstance(val, (int, float))
                and not isinstance(val, bool)
            ):
                run.latest_metrics[metric_name] = float(val)
            continue

        if et == EventType.CHECKPOINT_SAVED:
            ckpt_ref = payload.get("uri") or payload.get("artifact_id")
            if ckpt_ref is not None:
                ref_str = str(ckpt_ref)
                run.latest_checkpoint_ref = ref_str
                if ev.attempt is not None or run.current_attempt > 0:
                    att = run.get_attempt(att_num)
                    att.checkpoint_ref = ref_str
            continue

        if et == EventType.EARLY_STOP_REQUESTED:
            if ev.fencing_token is None or ev.fencing_token >= prev_seen_fencing_token:
                run.early_stop_requested = True
                if payload.get("reason") is not None:
                    run.early_stop_reason = str(payload["reason"])
            continue

        if et == EventType.EARLY_STOP_ACK:
            if payload.get("checkpoint_ref") is not None:
                ref_str = str(payload["checkpoint_ref"])
                run.latest_checkpoint_ref = ref_str
                att = run.get_attempt(att_num)
                att.checkpoint_ref = ref_str
            continue

        if et == EventType.FAULT_CLASSIFIED:
            att = run.get_attempt(att_num)
            raw_fc = payload.get("fault_class")
            fc = FaultClass(raw_fc) if raw_fc is not None else FaultClass.UNKNOWN
            att.fault_class = fc
            if payload.get("exit_code") is not None:
                att.exit_code = int(payload["exit_code"])
            mapped_status = _fault_class_to_run_status(fc)
            if mapped_status is not None:
                att.status = mapped_status
                if not run.is_terminal():
                    run.status = mapped_status
            continue

        if et == EventType.ATTEMPT_FINISHED:
            # Physical attempt completion updates attempt exit metadata WITHOUT
            # marking the logical RunSnapshot terminal (RFC 002 Section 2.1).
            att = run.get_attempt(att_num)
            if payload.get("exit_code") is not None:
                att.exit_code = int(payload["exit_code"])
            att.end_ts = (
                parse_utc_iso(payload["end_ts"])
                if payload.get("end_ts") is not None
                else ev.timestamp_utc
            )
            continue

        if et == EventType.RUN_RESUMING:
            if not run.is_terminal():
                run.status = RunStatus.RESUMING
            next_attempt = payload.get("next_attempt")
            if isinstance(next_attempt, int) and next_attempt >= 1:
                nxt = run.get_attempt(next_attempt)
                nxt.status = RunStatus.RESUMING
                if payload.get("resume_checkpoint_ref") is not None:
                    nxt.checkpoint_ref = str(payload["resume_checkpoint_ref"])
                if payload.get("excluded_nodes") is not None:
                    nxt.excluded_nodes = tuple(str(n) for n in payload["excluded_nodes"])
            continue

        if et == EventType.RUN_VERIFYING:
            if not run.is_terminal():
                run.status = RunStatus.VERIFYING
            continue

        if et == EventType.RUN_COMPLETED:
            if not run.is_terminal():
                run.status = RunStatus.SUCCEEDED
                if run.current_attempt > 0 and run.current_attempt in run.attempts:
                    run.attempts[run.current_attempt].status = RunStatus.SUCCEEDED
            continue

        if et == EventType.RUN_FAILED:
            if not run.is_terminal():
                run.status = RunStatus.FAILED
                final_att = payload.get("final_attempt", run.current_attempt)
                if isinstance(final_att, int) and final_att in run.attempts:
                    run.attempts[final_att].status = RunStatus.FAILED
                    if payload.get("fault_class") is not None:
                        run.attempts[final_att].fault_class = FaultClass(payload["fault_class"])
            continue

        if et == EventType.RUN_EARLY_STOPPED:
            if not run.is_terminal():
                run.status = RunStatus.EARLY_STOPPED
                run.early_stop_requested = True
                if payload.get("reason") is not None:
                    run.early_stop_reason = str(payload["reason"])
                if run.current_attempt > 0 and run.current_attempt in run.attempts:
                    run.attempts[run.current_attempt].status = RunStatus.EARLY_STOPPED
            continue

        if et == EventType.RUN_CANCELED:
            if not run.is_terminal():
                run.status = RunStatus.CANCELED
                if run.current_attempt > 0 and run.current_attempt in run.attempts:
                    run.attempts[run.current_attempt].status = RunStatus.CANCELED
            continue

    if not created:
        return None

    return CampaignSnapshot(
        campaign_id=campaign_id,
        name=campaign_name,
        mode=campaign_mode,
        status=campaign_status,
        cursor=cursor,
        runs={
            rid: r.freeze(include_terminal_attempts=include_terminal_attempts)
            for rid, r in sorted(runs.items())
        },
        frontiers=folded_frontiers,
        active_leases=dict(active_leases or {}),
        controller_state=controller_state,
        highest_fencing_token=max(seen_fencing_token, active_leases_max_token),
    )


__all__ = ["sort_events_causally", "fold_campaign_snapshot"]
