# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Concrete `HybridArtifactRegistry` combining CAS, zero-copy Reference fingerprinting,
retention GC, and W3C PROV / RO-Crate 1.1 export (ADR-12, RFC 002 Section 7).

Hard ADR-15 rule: Python 3.10+ stdlib only.
"""

from __future__ import annotations

import json
import mimetypes
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from ramble.artifacts.cas import CASStore, normalize_sha256_hex
from ramble.artifacts.fingerprint import (
    RemoteMetadataResolver,
    compute_fast_fingerprint,
    uri_to_local_path,
)
from ramble.artifacts.protocol import (
    DEFAULT_CAS_MAX_FILE_BYTES,
    ArtifactRecord,
    ArtifactRole,
    CheckpointRetentionPolicy,
    FingerprintScheme,
    StorageMode,
    select_storage_mode,
)
from ramble.artifacts.retention import (
    RemoteDeleter,
    evaluate_retention,
    mark_artifact_pruned,
    prune_checkpoint_storage,
)
from ramble.artifacts.ro_crate import build_ro_crate_document
from ramble.ir.enums import RunStatus
from ramble.ir.ids import generate_ulid
from ramble.ir.models import ProvenanceBundleIR
from ramble.state.models import EventType, StateEvent, utc_now
from ramble.state.protocol import StateStore


class HybridArtifactRegistry:
    """Hybrid CAS (<= 64 MiB SHA-256) + zero-copy Reference ArtifactRegistry."""

    def __init__(
        self,
        cas_root: Path | str,
        *,
        cas_max_file_bytes: int = DEFAULT_CAS_MAX_FILE_BYTES,
        state_store: StateStore | None = None,
        remote_metadata_resolver: RemoteMetadataResolver | None = None,
        croissant_fetcher: Callable[[str], bytes] | None = None,
        remote_deleter: RemoteDeleter | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._cas = CASStore(cas_root)
        self._cas_max_file_bytes = int(cas_max_file_bytes)
        self._state_store = state_store
        self._remote_metadata_resolver = remote_metadata_resolver
        self._croissant_fetcher = croissant_fetcher
        self._remote_deleter = remote_deleter
        self._clock: Callable[[], datetime] = clock or utc_now
        self._records: dict[str, ArtifactRecord] = {}
        self._producer_seq = 0

    @property
    def cas(self) -> CASStore:
        return self._cas

    @property
    def cas_max_file_bytes(self) -> int:
        return self._cas_max_file_bytes

    def list_records(
        self,
        *,
        campaign_id: str | None = None,
        run_id: str | None = None,
        role: ArtifactRole | None = None,
        active_only: bool = False,
    ) -> list[ArtifactRecord]:
        out: list[ArtifactRecord] = []
        for rec in self._records.values():
            if campaign_id is not None and rec.campaign_id != campaign_id:
                continue
            if run_id is not None and rec.run_id != run_id:
                continue
            if role is not None and rec.role != role:
                continue
            if active_only and rec.status != "ACTIVE":
                continue
            out.append(rec)
        return out

    def get_record(self, artifact_id: str) -> ArtifactRecord | None:
        return self._records.get(artifact_id)

    def _emit_state_event(self, event_type: EventType, record: ArtifactRecord) -> None:
        if self._state_store is None:
            return
        self._producer_seq += 1
        self._state_store.append_event(
            StateEvent(
                event_id=generate_ulid(),
                campaign_id=record.campaign_id,
                event_type=event_type,
                timestamp_utc=self._clock(),
                producer_id="artifacts:registry",
                producer_seq=self._producer_seq,
                run_id=record.run_id,
                attempt=record.attempt,
                payload=record.to_dict(),
            )
        )

    def register_auto(
        self,
        source: Path | str | bytes,
        *,
        campaign_id: str,
        run_id: str | None,
        attempt: int | None,
        role: ArtifactRole | str,
        name: str,
        storage_mode: Literal["auto", "cas", "reference"] | StorageMode = "auto",
        media_type: str | None = None,
        croissant_uri: str | None = None,
        retention_policy: Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ArtifactRecord:
        """Apply thresholded `storage_mode` policy and dispatch to CAS or reference store."""
        canonical_role = ArtifactRole(role)
        if isinstance(source, (bytes, bytearray, memoryview)):
            raw_bytes = bytes(source)
            chosen = select_storage_mode(
                canonical_role,
                len(raw_bytes),
                requested_mode=storage_mode,
                cas_max_file_bytes=self._cas_max_file_bytes,
            )
            if chosen != StorageMode.CAS:
                raise ValueError("Raw bytes must be stored in CAS mode")
            return self.put_cas(
                raw_bytes,
                campaign_id=campaign_id,
                run_id=run_id,
                attempt=attempt,
                role=canonical_role,
                name=name,
                media_type=media_type,
                metadata=metadata,
            )

        local = uri_to_local_path(source)
        size_bytes: int | None = None
        if local is not None and local.is_file():
            size_bytes = local.stat().st_size

        chosen = select_storage_mode(
            canonical_role,
            size_bytes,
            requested_mode=storage_mode,
            cas_max_file_bytes=self._cas_max_file_bytes,
        )
        if chosen == StorageMode.CAS and local is not None and local.is_file():
            return self.put_cas(
                local,
                campaign_id=campaign_id,
                run_id=run_id,
                attempt=attempt,
                role=canonical_role,
                name=name,
                media_type=media_type,
                metadata=metadata,
            )

        uri_str = f"file://{local}" if local is not None else str(source)
        return self.register_reference(
            uri_str,
            campaign_id=campaign_id,
            run_id=run_id,
            attempt=attempt,
            role=canonical_role,
            name=name,
            croissant_uri=croissant_uri,
            retention_policy=retention_policy,
            metadata=metadata,
        )

    def put_cas(
        self,
        source: Path | bytes,
        *,
        campaign_id: str,
        run_id: str | None,
        attempt: int | None,
        role: ArtifactRole,
        name: str,
        media_type: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ArtifactRecord:
        canonical_role = ArtifactRole(role)
        digest, size_bytes, _ = self._cas.put(source)
        if media_type is None and isinstance(source, Path):
            media_type, _ = mimetypes.guess_type(str(source))
        now = self._clock()
        rec = ArtifactRecord(
            artifact_id=generate_ulid(),
            campaign_id=campaign_id,
            run_id=run_id,
            attempt=attempt,
            name=name,
            role=canonical_role,
            storage_mode="cas",
            fingerprint_scheme="sha256",
            sha256_or_fingerprint=f"sha256:{digest}",
            uri=self._cas.uri_for(digest),
            size_bytes=size_bytes,
            media_type=media_type,
            metadata=dict(metadata or {}),
            status="ACTIVE",
            created_at=now,
            updated_at=now,
        )
        self._records[rec.artifact_id] = rec
        self._emit_state_event(EventType.ARTIFACT_REGISTERED, rec)
        return rec

    def get_cas(self, sha256_hex: str) -> bytes:
        return self._cas.get(sha256_hex)

    def materialize_cas(self, sha256_hex: str, dest: Path, *, prefer_link: bool = True) -> Path:
        return self._cas.materialize(sha256_hex, dest, prefer_link=prefer_link)

    def compute_fast_fingerprint(
        self,
        uri: str,
        *,
        croissant_uri: str | None = None,
        max_stat_entries: int = 10_000,
    ) -> tuple[FingerprintScheme, str, int | None]:
        def _cache_croissant(raw: bytes) -> str:
            digest, _, _ = self._cas.put(raw)
            return self._cas.uri_for(digest)

        return compute_fast_fingerprint(
            uri,
            croissant_uri=croissant_uri,
            max_stat_entries=max_stat_entries,
            remote_metadata_resolver=self._remote_metadata_resolver,
            croissant_fetcher=self._croissant_fetcher,
            cas_put_fn=_cache_croissant if croissant_uri is not None else None,
        )

    def register_reference(
        self,
        uri: str,
        *,
        campaign_id: str,
        run_id: str | None,
        attempt: int | None,
        role: ArtifactRole,
        name: str,
        croissant_uri: str | None = None,
        retention_policy: Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ArtifactRecord:
        canonical_role = ArtifactRole(role)
        scheme, fingerprint, size_bytes = self.compute_fast_fingerprint(
            uri, croissant_uri=croissant_uri
        )
        now = self._clock()
        rec = ArtifactRecord(
            artifact_id=generate_ulid(),
            campaign_id=campaign_id,
            run_id=run_id,
            attempt=attempt,
            name=name,
            role=canonical_role,
            storage_mode="reference",
            fingerprint_scheme=scheme,
            sha256_or_fingerprint=fingerprint,
            uri=uri,
            size_bytes=size_bytes,
            croissant_uri=croissant_uri,
            retention_policy=dict(retention_policy) if retention_policy is not None else None,
            metadata=dict(metadata or {}),
            status="ACTIVE",
            created_at=now,
            updated_at=now,
        )
        self._records[rec.artifact_id] = rec
        self._emit_state_event(EventType.ARTIFACT_REGISTERED, rec)
        return rec

    def verify_artifact(self, record: ArtifactRecord, *, deep: bool = False) -> bool:
        """Verify artifact integrity (`deep=False`: fast fingerprint; `deep=True`: CAS SHA-256)."""
        if record.storage_mode == "cas":
            digest = normalize_sha256_hex(record.sha256_or_fingerprint)
            if deep:
                return self._cas.verify(digest)
            return self._cas.exists(digest)

        try:
            _, current_fp, _ = self.compute_fast_fingerprint(
                record.uri, croissant_uri=record.croissant_uri
            )
        except (OSError, ValueError, RuntimeError):
            return False
        return current_fp == record.sha256_or_fingerprint

    def apply_retention_policy(
        self,
        campaign_id: str,
        run_id: str,
        policy: CheckpointRetentionPolicy,
        *,
        protected_artifact_ids: set[str] | None = None,
        dry_run: bool = False,
        run_status: RunStatus | None = None,
        all_assertions_passed: bool = False,
        checkpoint_metrics: Mapping[str, Mapping[str, float]] | None = None,
    ) -> list[str]:
        """Evaluate checkpoint retention, delete under managed roots, preserve tombstones."""
        run_records = self.list_records(campaign_id=campaign_id, run_id=run_id)
        now = self._clock()
        _, candidates = evaluate_retention(
            run_records,
            policy,
            run_status=run_status,
            all_assertions_passed=all_assertions_passed,
            checkpoint_metrics=checkpoint_metrics,
            protected_artifact_ids=protected_artifact_ids,
            now=now,
        )
        pruned_ids: list[str] = []
        for rec in candidates:
            deleted = prune_checkpoint_storage(
                rec,
                policy.managed_root_prefixes,
                remote_deleter=self._remote_deleter,
                dry_run=dry_run,
            )
            if not deleted:
                continue
            pruned_ids.append(rec.artifact_id)
            if not dry_run:
                tombstone = mark_artifact_pruned(rec, pruned_at=now)
                self._records[rec.artifact_id] = tombstone
                self._emit_state_event(EventType.ARTIFACT_PRUNED, tombstone)
        return pruned_ids

    def build_ro_crate(
        self,
        campaign_id: str,
        run_id: str,
        *,
        provenance_bundle: ProvenanceBundleIR | None = None,
        run_metadata: Mapping[str, Any] | None = None,
        attempts: Sequence[Mapping[str, Any]] = (),
        extra_artifacts: Sequence[ArtifactRecord] = (),
    ) -> ArtifactRecord:
        """Build W3C PROV-O / RO-Crate 1.1 JSON-LD document and persist it in CAS."""
        recs = list(self.list_records(campaign_id=campaign_id, run_id=run_id))
        # Also include campaign-shared inputs/lockfiles (run_id is None)
        recs.extend(r for r in self.list_records(campaign_id=campaign_id) if r.run_id is None)
        recs.extend(extra_artifacts)
        doc = build_ro_crate_document(
            campaign_id,
            run_id,
            artifacts=recs,
            run_metadata=run_metadata,
            attempts=attempts,
            provenance_bundle=provenance_bundle,
            published_at=self._clock(),
        )
        raw = json.dumps(doc, indent=2, sort_keys=True).encode("utf-8")
        return self.put_cas(
            raw,
            campaign_id=campaign_id,
            run_id=run_id,
            attempt=provenance_bundle.attempt if provenance_bundle is not None else None,
            role=ArtifactRole.RO_CRATE,
            name="ro-crate-metadata.json",
            media_type="application/ld+json",
            metadata={"ro_crate_profile": "https://w3id.org/ro/wfrun/workflow/0.5"},
        )


__all__ = ["HybridArtifactRegistry"]
