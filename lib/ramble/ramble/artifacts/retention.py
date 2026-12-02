# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Declarative, lineage-safe checkpoint retention GC (RFC 002 Section 7.4).

Hard ADR-15 rule: Python 3.10+ stdlib only.
"""

from __future__ import annotations

import operator
import shutil
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from typing import Any
from urllib.parse import urlparse

from ramble.artifacts.fingerprint import uri_to_local_path
from ramble.artifacts.protocol import (
    ArtifactRecord,
    ArtifactRole,
    CheckpointRetentionPolicy,
)
from ramble.ir.enums import RunStatus
from ramble.state.models import utc_now

RemoteDeleter = Callable[[str], bool]


def is_under_managed_roots(uri: str, managed_root_prefixes: Sequence[str]) -> bool:
    """Verify `uri` resides strictly inside one of the declared managed checkpoint roots.

    Prevents accidental deletion of external read-only URIs or `role="input"` datasets.
    """
    if not managed_root_prefixes:
        return False

    local_target = uri_to_local_path(uri)
    if local_target is not None:
        for raw_prefix in managed_root_prefixes:
            local_prefix = uri_to_local_path(raw_prefix)
            if local_prefix is None:
                continue
            try:
                local_target.relative_to(local_prefix)
                return True
            except ValueError:
                continue
        return False

    parsed_uri = urlparse(uri)
    norm_uri = f"{parsed_uri.scheme.lower()}://{parsed_uri.netloc}/{parsed_uri.path.lstrip('/')}"
    for raw_prefix in managed_root_prefixes:
        p = urlparse(raw_prefix)
        if not p.scheme:
            continue
        norm_prefix = f"{p.scheme.lower()}://{p.netloc}/{p.path.strip('/')}"
        if norm_uri == norm_prefix or norm_uri.startswith(norm_prefix.rstrip("/") + "/"):
            return True
    return False


def _checkpoint_step(record: ArtifactRecord) -> int:
    raw_step = record.metadata.get("step")
    if isinstance(raw_step, int) and not isinstance(raw_step, bool):
        return raw_step
    if isinstance(raw_step, str) and raw_step.isdigit():
        return int(raw_step)
    return -1


def _checkpoint_metric_value(
    record: ArtifactRecord,
    metric_name: str,
    checkpoint_metrics: Mapping[str, Mapping[str, float]] | None,
) -> float | None:
    if checkpoint_metrics is not None:
        m = checkpoint_metrics.get(record.artifact_id)
        if m is not None and metric_name in m:
            return float(m[metric_name])
    meta_metrics = record.metadata.get("metrics")
    if isinstance(meta_metrics, Mapping) and metric_name in meta_metrics:
        val = meta_metrics[metric_name]
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return float(val)
    if metric_name in record.metadata:
        val = record.metadata[metric_name]
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return float(val)
    return None


def evaluate_retention(
    records: Sequence[ArtifactRecord],
    policy: CheckpointRetentionPolicy,
    *,
    run_status: RunStatus | None = None,
    all_assertions_passed: bool = False,
    checkpoint_metrics: Mapping[str, Mapping[str, float]] | None = None,
    protected_artifact_ids: set[str] | None = None,
    now: datetime | None = None,
) -> tuple[list[ArtifactRecord], list[ArtifactRecord]]:
    """Evaluate Union Keep-Set retention policy (RFC 002 Section 7.4).

    Returns `(kept_checkpoints, prune_candidates)` over active `role=CHECKPOINT` artifacts.
    Non-checkpoint artifacts (`input`, `model`, etc.) are NEVER returned in `prune_candidates`.
    """
    ref_now = now or utc_now()
    protected = set(protected_artifact_ids or ())

    active_ckpts = [
        r for r in records if r.role == ArtifactRole.CHECKPOINT and r.status == "ACTIVE"
    ]
    if not active_ckpts:
        return [], []

    # Sort descending by (step, created_at, artifact_id)
    ordered = sorted(
        active_ckpts,
        key=lambda r: (
            _checkpoint_step(r),
            r.created_at.timestamp() if r.created_at is not None else 0.0,
            r.artifact_id,
        ),
        reverse=True,
    )

    # `keep_all` semantics: neither keep_latest nor keep_best_k nor prune_on_success set
    if policy.keep_latest is None and policy.keep_best_k is None and not policy.prune_on_success:
        return ordered, []

    keep_ids: set[str] = set()

    # 1. Latest Set (empty when prune_on_success triggers on SUCCEEDED + all assertions PASS)
    prune_latest_on_success = (
        policy.prune_on_success and run_status == RunStatus.SUCCEEDED and all_assertions_passed
    )
    if not prune_latest_on_success and policy.keep_latest is not None and policy.keep_latest > 0:
        for r in ordered[: policy.keep_latest]:
            keep_ids.add(r.artifact_id)

    # 2. Best-K Set (always preserved even when prune_on_success == True!)
    if policy.keep_best_k is not None and policy.metric_name:
        scored: list[tuple[float, int, str]] = []
        for r in ordered:
            val = _checkpoint_metric_value(r, policy.metric_name, checkpoint_metrics)
            if val is not None:
                scored.append((val, _checkpoint_step(r), r.artifact_id))
        reverse_score = policy.mode == "max"
        scored.sort(key=operator.itemgetter(0, 1), reverse=reverse_score)
        for _, _, aid in scored[: policy.keep_best_k]:
            keep_ids.add(aid)

    # 3. Safety Set (min_age_sec, DAG-referenced / pinned protected IDs or URIs)
    for r in ordered:
        if r.created_at is not None:
            age_sec = ref_now.timestamp() - r.created_at.timestamp()
            if age_sec < policy.min_age_sec:
                keep_ids.add(r.artifact_id)
        if policy.protect_dag_referenced and (r.artifact_id in protected or r.uri in protected):
            keep_ids.add(r.artifact_id)
        if r.metadata.get("pinned") is True:
            keep_ids.add(r.artifact_id)

    kept = [r for r in ordered if r.artifact_id in keep_ids]
    to_prune = [r for r in ordered if r.artifact_id not in keep_ids]
    return kept, to_prune


def prune_checkpoint_storage(
    record: ArtifactRecord,
    managed_root_prefixes: Sequence[str],
    *,
    remote_deleter: RemoteDeleter | None = None,
    dry_run: bool = False,
) -> bool:
    """Physically delete a checkpoint ONLY if it is strictly inside `managed_root_prefixes`.

    Returns True if eligible and deleted (or would be deleted in `dry_run`), False if skipped
    by the ownership boundary check.
    """
    if record.role != ArtifactRole.CHECKPOINT:
        return False
    if not is_under_managed_roots(record.uri, managed_root_prefixes):
        return False
    if dry_run:
        return True

    local = uri_to_local_path(record.uri)
    if local is not None:
        if local.is_dir() and not local.is_symlink():
            shutil.rmtree(local)
        elif local.exists() or local.is_symlink():
            local.unlink()
        return True

    if remote_deleter is not None:
        return bool(remote_deleter(record.uri))
    return False


def mark_artifact_pruned(
    record: ArtifactRecord,
    *,
    pruned_at: datetime | None = None,
) -> ArtifactRecord:
    """Return a lineage-preserving tombstone (`status='PRUNED'`) copy of `record`."""
    ts = pruned_at or utc_now()
    return ArtifactRecord(
        artifact_id=record.artifact_id,
        campaign_id=record.campaign_id,
        run_id=record.run_id,
        attempt=record.attempt,
        name=record.name,
        role=record.role,
        storage_mode=record.storage_mode,
        fingerprint_scheme=record.fingerprint_scheme,
        sha256_or_fingerprint=record.sha256_or_fingerprint,
        uri=record.uri,
        size_bytes=record.size_bytes,
        media_type=record.media_type,
        croissant_uri=record.croissant_uri,
        retention_policy=record.retention_policy,
        metadata=dict(record.metadata),
        status="PRUNED",
        created_at=record.created_at,
        pruned_at=ts,
        updated_at=ts,
        schema_version=record.schema_version,
    )


def summarize_retention_result(
    kept: Sequence[ArtifactRecord],
    pruned: Sequence[ArtifactRecord],
) -> dict[str, Any]:
    return {
        "kept_ids": [r.artifact_id for r in kept],
        "pruned_ids": [r.artifact_id for r in pruned],
        "pruned_bytes": sum(r.size_bytes or 0 for r in pruned),
    }


__all__ = [
    "RemoteDeleter",
    "is_under_managed_roots",
    "evaluate_retention",
    "prune_checkpoint_storage",
    "mark_artifact_pruned",
    "summarize_retention_result",
]
