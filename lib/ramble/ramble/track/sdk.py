# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Thin opt-in stdlib-only telemetry SDK (`ramble.track`) & OTel GenAI span recorder.

Implements RFC 002 Section 5.4:
- Safe no-op outside a Ramble-managed run unless `RAMBLE_TRACK_LOCAL_DIR` or `init(...)` is used.
- Default rank-0 filtering (`RANK` / `SLURM_PROCID` / `OMPI_COMM_WORLD_RANK`).
- `log()` / `log_metric()` / `log_metrics()` / `log_summary()` / `log_artifact()` /
  `checkpoint_saved()` / `span()` / `genai_span()` / `should_stop()` / `flush()`.
- W3C Trace Context propagation (`RAMBLE_TRACEPARENT`) and OTel GenAI Semantic Conventions.

Hard ADR-15 rule: Python 3.10+ stdlib only.
"""

from __future__ import annotations

import atexit
import os
import secrets
import socket
import threading
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from ramble.artifacts.protocol import ArtifactRole
from ramble.artifacts.registry import HybridArtifactRegistry
from ramble.ir.ids import generate_ulid
from ramble.state.models import (
    SCHEMA_VERSION,
    EventType,
    StateEvent,
    format_utc_iso,
    utc_now,
)
from ramble.state.protocol import StateStore
from ramble.track.ring_buffer import DiskRingBuffer, Priority


def _detect_rank() -> int:
    for var in ("RANK", "SLURM_PROCID", "OMPI_COMM_WORLD_RANK", "PMI_RANK", "MV2_COMM_WORLD_RANK"):
        raw = os.environ.get(var)
        if raw is not None and raw.strip().isdigit():
            return int(raw.strip())
    return 0


def _parse_traceparent(header: str | None) -> tuple[str | None, str | None]:
    """Parse W3C `traceparent` (`00-<32hex trace_id>-<16hex span_id>-<flags>`)."""
    if not header:
        return None, None
    parts = header.strip().split("-")
    if len(parts) >= 3 and len(parts[1]) == 32 and len(parts[2]) == 16:
        return parts[1].lower(), parts[2].lower()
    return None, None


@dataclass
class _TrackRuntime:
    active: bool = False
    campaign_id: str = ""
    run_id: str = ""
    parent_run_id: str | None = None
    env_hash: str | None = None
    attempt: int = 1
    rank_filter: Literal["rank0", "all"] = "rank0"
    ring_socket: str | None = None
    ring: DiskRingBuffer | None = None
    signal_file: Path | None = None
    state_store: StateStore | None = None
    artifact_registry: HybridArtifactRegistry | None = None
    start_monotonic: float = field(default_factory=time.monotonic)
    producer_seq: int = 0
    recorded_spans: list[dict[str, Any]] = field(default_factory=list)


_STATE = _TrackRuntime()
_LOCK = threading.RLock()
_SPAN_STACK = threading.local()
_ATEXIT_REGISTERED = False


def _current_span_stack() -> list[tuple[str, str]]:
    stack = getattr(_SPAN_STACK, "stack", None)
    if stack is None:
        stack = []
        _SPAN_STACK.stack = stack
    return stack


def _ensure_initialized_from_env() -> bool:
    with _LOCK:
        if _STATE.active:
            return True
        env_run_id = os.environ.get("RAMBLE_RUN_ID")
        local_dir = os.environ.get("RAMBLE_TRACK_LOCAL_DIR")
        if not env_run_id and not local_dir:
            return False
        init()
        return _STATE.active


def _should_emit_for_rank(all_ranks: bool) -> bool:
    if all_ranks or _STATE.rank_filter == "all":
        return True
    return _detect_rank() == 0


def init(
    *,
    campaign_id: str | None = None,
    run_id: str | None = None,
    attempt: int | None = None,
    rank_filter: Literal["rank0", "all"] = "rank0",
    ring_socket: str | None = None,
    ring_dir: Path | str | None = None,
    spool_dir: Path | str | None = None,
    signal_file: Path | str | None = None,
    state_store: StateStore | None = None,
    artifact_registry: HybridArtifactRegistry | None = None,
    live_sync_metrics: set[str] | frozenset[str] | None = None,
    parent_run_id: str | None = None,
    env_hash: str | None = None,
) -> None:
    """Attach to active Ramble runtime via explicit args or `RAMBLE_*` env vars.

    Safe no-op outside a Ramble-managed run unless explicit directories or
    `RAMBLE_TRACK_LOCAL_DIR` are provided.
    """
    global _ATEXIT_REGISTERED
    with _LOCK:
        eff_run = run_id or os.environ.get("RAMBLE_RUN_ID")
        eff_camp = campaign_id or os.environ.get("RAMBLE_CAMPAIGN_ID") or "local_campaign"
        eff_local = os.environ.get("RAMBLE_TRACK_LOCAL_DIR")

        if not eff_run and ring_dir is None and eff_local is None and state_store is None:
            _STATE.active = False
            return

        eff_run = eff_run or "local_run"
        eff_attempt = attempt or int(os.environ.get("RAMBLE_ATTEMPT", "1"))
        eff_ring_dir: Path | None = (
            Path(ring_dir)
            if ring_dir is not None
            else (
                Path(os.environ["RAMBLE_RING_DIR"])
                if os.environ.get("RAMBLE_RING_DIR")
                else (Path(eff_local) / "ring" if eff_local else None)
            )
        )
        eff_spool_dir: Path | None = (
            Path(spool_dir)
            if spool_dir is not None
            else (
                Path(os.environ["RAMBLE_SPOOL_DIR"])
                if os.environ.get("RAMBLE_SPOOL_DIR")
                else (Path(eff_local) / "spool" if eff_local else None)
            )
        )
        ring: DiskRingBuffer | None = None
        if eff_ring_dir is not None:
            ring = DiskRingBuffer(
                eff_ring_dir,
                eff_spool_dir or (eff_ring_dir.parent / "spool"),
                live_sync_metrics=live_sync_metrics,
                state_store=state_store,
            )

        sig_raw = signal_file or os.environ.get("RAMBLE_EARLY_STOP_FILE")
        _STATE.active = True
        _STATE.campaign_id = eff_camp
        _STATE.run_id = eff_run
        _STATE.parent_run_id = parent_run_id or os.environ.get("RAMBLE_PARENT_RUN_ID")
        _STATE.env_hash = env_hash or os.environ.get("RAMBLE_ENV_HASH")
        _STATE.attempt = eff_attempt
        _STATE.rank_filter = rank_filter
        _STATE.ring_socket = ring_socket or os.environ.get("RAMBLE_OTLP_UNIX_SOCK")
        _STATE.ring = ring
        _STATE.signal_file = Path(sig_raw) if sig_raw else None
        _STATE.state_store = state_store
        _STATE.artifact_registry = artifact_registry
        _STATE.start_monotonic = time.monotonic()
        _STATE.producer_seq = 0
        _STATE.recorded_spans = []

        if not _ATEXIT_REGISTERED:
            atexit.register(flush)
            _ATEXIT_REGISTERED = True


def reset() -> None:
    """Reset module-global tracking runtime state (primarily for tests)."""
    with _LOCK:
        _STATE.active = False
        _STATE.campaign_id = ""
        _STATE.run_id = ""
        _STATE.parent_run_id = None
        _STATE.env_hash = None
        _STATE.attempt = 1
        _STATE.ring = None
        _STATE.signal_file = None
        _STATE.state_store = None
        _STATE.artifact_registry = None
        _STATE.recorded_spans = []
    _current_span_stack().clear()


def log_metric(
    name: str,
    value: float,
    *,
    step: int | None = None,
    unit: str | None = None,
    context: Literal["fom", "train", "eval", "hw"] = "train",
    scope: Literal["global", "node", "rank"] = "global",
    entity_id: str | None = None,
    all_ranks: bool = False,
) -> None:
    """Enqueue a single scalar time-series sample into the local ring buffer."""
    if not _ensure_initialized_from_env():
        return
    if not _should_emit_for_rank(all_ranks):
        return
    if _STATE.ring is None:
        return
    priority = Priority.P2 if context == "hw" else Priority.P1
    _STATE.ring.enqueue(
        {
            "schema_version": SCHEMA_VERSION,
            "record_type": "timeseries",
            "campaign_id": _STATE.campaign_id,
            "run_id": _STATE.run_id,
            "attempt": _STATE.attempt,
            "step": step,
            "timestamp": format_utc_iso(utc_now()),
            "wall_rel_sec": round(time.monotonic() - _STATE.start_monotonic, 6),
            "metric_name": name,
            "value": float(value),
            "unit": unit,
            "context": context,
            "source": "sdk",
            "scope": scope,
            "entity_id": entity_id,
        },
        priority=priority,
    )


def log_metrics(
    metrics: Mapping[str, float],
    *,
    step: int | None = None,
    context: Literal["fom", "train", "eval", "hw"] = "train",
    scope: Literal["global", "node", "rank"] = "global",
    entity_id: str | None = None,
    all_ranks: bool = False,
) -> None:
    """Batch-log multiple scalar metrics sharing the same step/timestamp."""
    if not _ensure_initialized_from_env():
        return
    if not _should_emit_for_rank(all_ranks):
        return
    for name, val in metrics.items():
        log_metric(
            name,
            val,
            step=step,
            context=context,
            scope=scope,
            entity_id=entity_id,
            all_ranks=True,
        )


def log(
    metrics_or_name: Mapping[str, float] | str,
    value: float | None = None,
    *,
    step: int | None = None,
    unit: str | None = None,
    context: Literal["fom", "train", "eval", "hw"] = "train",
    scope: Literal["global", "node", "rank"] = "global",
    entity_id: str | None = None,
    all_ranks: bool = False,
) -> None:
    """Convenience entry point accepting either a dict of metrics or `(name, value)`."""
    if isinstance(metrics_or_name, Mapping):
        log_metrics(
            metrics_or_name,
            step=step,
            context=context,
            scope=scope,
            entity_id=entity_id,
            all_ranks=all_ranks,
        )
        return
    if value is None:
        raise ValueError("ramble.track.log(name, value) requires a numeric value")
    log_metric(
        metrics_or_name,
        value,
        step=step,
        unit=unit,
        context=context,
        scope=scope,
        entity_id=entity_id,
        all_ranks=all_ranks,
    )


def log_summary(
    name: str,
    value: float | str,
    *,
    unit: str | None = None,
    context: Literal["fom", "train", "eval", "hw"] = "eval",
    higher_is_better: bool | None = None,
    fom_context: str | None = None,
    fom_type: str | None = None,
) -> None:
    """Record a run-level summary metric / FOM (`source='sdk'`, Priority P0)."""
    if not _ensure_initialized_from_env():
        return
    if not _should_emit_for_rank(False):
        return
    is_num = isinstance(value, (int, float)) and not isinstance(value, bool)
    rec = {
        "schema_version": SCHEMA_VERSION,
        "record_type": "summary",
        "campaign_id": _STATE.campaign_id,
        "run_id": _STATE.run_id,
        "attempt": _STATE.attempt,
        "metric_name": name,
        "value": float(value) if is_num else None,
        "value_str": None if is_num else str(value),
        "unit": unit,
        "context": context,
        "source": "sdk",
        "fom_context": fom_context,
        "fom_type": fom_type or ("MEASURE" if is_num else "INFO"),
        "higher_is_better": higher_is_better,
        "recorded_at": format_utc_iso(utc_now()),
    }
    if _STATE.ring is not None:
        _STATE.ring.enqueue(rec, priority=Priority.P0)
    if _STATE.state_store is not None:
        with _LOCK:
            _STATE.producer_seq += 1
            seq = _STATE.producer_seq
        _STATE.state_store.append_event(
            StateEvent(
                event_id=generate_ulid(),
                campaign_id=_STATE.campaign_id,
                event_type=EventType.METRIC_SUMMARY,
                timestamp_utc=utc_now(),
                producer_id=f"run:{_STATE.run_id}:a{_STATE.attempt}:sdk",
                producer_seq=seq,
                run_id=_STATE.run_id,
                attempt=_STATE.attempt,
                payload=rec,
            )
        )


def log_artifact(
    path_or_uri: str | Path,
    *,
    role: str,
    storage_mode: Literal["auto", "cas", "reference"] = "auto",
    name: str | None = None,
    croissant_uri: str | None = None,
    retention_policy: Mapping[str, Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> str:
    """Register an artifact in ArtifactRegistry & emit ARTIFACT_REGISTERED; returns artifact_id."""
    canonical_role = ArtifactRole(role)
    if not _ensure_initialized_from_env():
        return ""
    art_name = name or Path(str(path_or_uri)).name or canonical_role.value
    if _STATE.artifact_registry is not None:
        rec = _STATE.artifact_registry.register_auto(
            path_or_uri,
            campaign_id=_STATE.campaign_id,
            run_id=_STATE.run_id,
            attempt=_STATE.attempt,
            role=canonical_role,
            name=art_name,
            storage_mode=storage_mode,
            croissant_uri=croissant_uri,
            retention_policy=retention_policy,
            metadata=metadata,
        )
        return rec.artifact_id

    aid = generate_ulid()
    if _STATE.state_store is not None:
        with _LOCK:
            _STATE.producer_seq += 1
            seq = _STATE.producer_seq
        _STATE.state_store.append_event(
            StateEvent(
                event_id=generate_ulid(),
                campaign_id=_STATE.campaign_id,
                event_type=EventType.ARTIFACT_REGISTERED,
                timestamp_utc=utc_now(),
                producer_id=f"run:{_STATE.run_id}:a{_STATE.attempt}:sdk",
                producer_seq=seq,
                run_id=_STATE.run_id,
                attempt=_STATE.attempt,
                payload={
                    "artifact_id": aid,
                    "role": canonical_role.value,
                    "storage_mode": "reference" if storage_mode == "auto" else storage_mode,
                    "uri": str(path_or_uri),
                    "name": art_name,
                    "croissant_uri": croissant_uri,
                    "metadata": dict(metadata or {}),
                },
            )
        )
    return aid


def checkpoint_saved(
    path_or_uri: str | Path,
    *,
    step: int,
    metrics: Mapping[str, float] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> str:
    """Register a checkpoint (`role='checkpoint'`, `reference`) and emit CHECKPOINT_SAVED."""
    if not _ensure_initialized_from_env():
        return ""
    meta = dict(metadata or {})
    meta["step"] = int(step)
    if metrics:
        meta["metrics"] = {str(k): float(v) for k, v in metrics.items()}

    aid = log_artifact(
        path_or_uri,
        role=ArtifactRole.CHECKPOINT.value,
        storage_mode="reference",
        name=f"checkpoint_step_{step}",
        metadata=meta,
    )
    if _STATE.state_store is not None:
        with _LOCK:
            _STATE.producer_seq += 1
            seq = _STATE.producer_seq
        _STATE.state_store.append_event(
            StateEvent(
                event_id=generate_ulid(),
                campaign_id=_STATE.campaign_id,
                event_type=EventType.CHECKPOINT_SAVED,
                timestamp_utc=utc_now(),
                producer_id=f"run:{_STATE.run_id}:a{_STATE.attempt}:sdk",
                producer_seq=seq,
                run_id=_STATE.run_id,
                attempt=_STATE.attempt,
                payload={
                    "artifact_id": aid,
                    "uri": str(path_or_uri),
                    "step": int(step),
                    "metrics": dict(metrics or {}),
                },
            )
        )
    return aid


@contextmanager
def span(
    name: str,
    *,
    kind: Literal["INTERNAL", "CLIENT", "SERVER"] = "INTERNAL",
    attributes: Mapping[str, Any] | None = None,
) -> Iterator[dict[str, Any]]:
    """Emit an OTLP-compatible span into the local ring buffer (`role='otel_spans'`)."""
    active = _ensure_initialized_from_env()
    stack = _current_span_stack()
    if stack:
        trace_id, parent_span_id = stack[-1]
    else:
        env_tid, env_pid = _parse_traceparent(os.environ.get("RAMBLE_TRACEPARENT"))
        trace_id = env_tid or secrets.token_hex(16)
        parent_span_id = env_pid

    span_id = secrets.token_hex(8)
    start_ns = time.time_ns()
    mutable_attrs: dict[str, Any] = dict(attributes or {})
    if active:
        mutable_attrs.setdefault("ramble.campaign_id", _STATE.campaign_id)
        mutable_attrs.setdefault("ramble.run_id", _STATE.run_id)
        mutable_attrs.setdefault("ramble.attempt", _STATE.attempt)
        if _STATE.parent_run_id:
            mutable_attrs.setdefault("ramble.parent_run_id", _STATE.parent_run_id)
        if _STATE.env_hash:
            mutable_attrs.setdefault("ramble.env_hash", _STATE.env_hash)

    stack.append((trace_id, span_id))
    status = "OK"
    error_msg: str | None = None
    try:
        yield mutable_attrs
    except Exception as exc:
        status = "ERROR"
        error_msg = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        stack.pop()
        end_ns = time.time_ns()
        if active:
            span_record: dict[str, Any] = {
                "schema_version": SCHEMA_VERSION,
                "record_type": "otel_span",
                "trace_id": trace_id,
                "span_id": span_id,
                "parent_span_id": parent_span_id,
                "name": name,
                "kind": kind,
                "start_time_unix_nano": start_ns,
                "end_time_unix_nano": end_ns,
                "duration_ms": (end_ns - start_ns) / 1_000_000.0,
                "status": status,
                "error": error_msg,
                "attributes": mutable_attrs,
            }
            with _LOCK:
                _STATE.recorded_spans.append(span_record)
            if _STATE.ring is not None:
                _STATE.ring.enqueue(span_record, priority=Priority.P1)


@contextmanager
def genai_span(
    operation: str,
    *,
    system: str,
    model: str,
    temperature: float | None = None,
    max_tokens: int | None = None,
    attributes: Mapping[str, Any] | None = None,
) -> Iterator[dict[str, Any]]:
    """Emit an OpenTelemetry GenAI Semantic Conventions span (RFC 002 Section 5.4)."""
    base_attrs: dict[str, Any] = dict(attributes or {})
    base_attrs["gen_ai.operation.name"] = operation
    base_attrs["gen_ai.system"] = system
    base_attrs["gen_ai.request.model"] = model
    if temperature is not None:
        base_attrs["gen_ai.request.temperature"] = float(temperature)
    if max_tokens is not None:
        base_attrs["gen_ai.request.max_tokens"] = int(max_tokens)

    usage_bag: dict[str, Any] = {}
    with span(f"{operation} {model}", kind="CLIENT", attributes=base_attrs) as span_attrs:
        try:
            yield usage_bag
        finally:
            if "input_tokens" in usage_bag:
                span_attrs["gen_ai.usage.input_tokens"] = int(usage_bag["input_tokens"])
            if "output_tokens" in usage_bag:
                span_attrs["gen_ai.usage.output_tokens"] = int(usage_bag["output_tokens"])
            if "finish_reasons" in usage_bag:
                span_attrs["gen_ai.response.finish_reasons"] = list(usage_bag["finish_reasons"])
            if "cost_usd" in usage_bag:
                span_attrs["gen_ai.usage.cost_usd"] = float(usage_bag["cost_usd"])
            for k, v in usage_bag.items():
                if k not in ("input_tokens", "output_tokens", "finish_reasons", "cost_usd"):
                    span_attrs[k] = v


def get_recorded_spans() -> list[dict[str, Any]]:
    """Return in-memory copy of recorded OTel spans for inspection/testing."""
    with _LOCK:
        return list(_STATE.recorded_spans)


def should_stop() -> bool:
    """Non-blocking O(1) check against local sentinel file updated on EARLY_STOP_REQUESTED."""
    sig_path = _STATE.signal_file
    if sig_path is None:
        env_sig = os.environ.get("RAMBLE_EARLY_STOP_FILE")
        if not env_sig:
            return False
        sig_path = Path(env_sig)
    return sig_path.is_file()


def flush(timeout_sec: float = 10.0) -> list[Path]:
    """Flush buffered ring metrics synchronously (called automatically on atexit/epilogue)."""
    del timeout_sec
    with _LOCK:
        if not _STATE.active or _STATE.ring is None:
            return []
        ring = _STATE.ring
        cid = _STATE.campaign_id
        rid = _STATE.run_id
        att = _STATE.attempt
    return ring.flush(cid, rid, att, node=socket.gethostname())


__all__ = [
    "init",
    "reset",
    "log",
    "log_metric",
    "log_metrics",
    "log_summary",
    "log_artifact",
    "checkpoint_saved",
    "span",
    "genai_span",
    "get_recorded_spans",
    "should_stop",
    "flush",
]
