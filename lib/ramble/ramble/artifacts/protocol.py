# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Hybrid CAS + Reference ArtifactRegistry protocol & data models (ADR-12, RFC 002 Section 7).

Hard ADR-15 rule: Python 3.10+ stdlib only. Canonical `ArtifactRole`, `StorageMode`,
and `RetentionPolicyKind` enums are imported directly from `ramble.ir.enums`.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from ramble.ir.enums import ArtifactRole, RetentionPolicyKind, StorageMode
from ramble.ir.models import ArtifactRefIR, ProvenanceBundleIR, RetentionPolicyIR
from ramble.ir.types import IR_SCHEMA_VERSION
from ramble.state.models import format_utc_iso, parse_utc_iso, utc_now

DEFAULT_CAS_MAX_FILE_BYTES = 64 * 1024 * 1024  # 64 MiB (RFC 002 Section 7.1)

StorageModeLiteral = Literal["cas", "reference"]
FingerprintScheme = Literal[
    "sha256",
    "gcs_generation",
    "s3_etag",
    "az_etag",
    "hf_sha",
    "croissant",
    "stat_manifest",
]

ALWAYS_CAS_ROLES: frozenset[ArtifactRole] = frozenset(
    {
        ArtifactRole.LOCKFILE,
        ArtifactRole.RO_CRATE,
    }
)

THRESHOLD_CAS_ROLES: frozenset[ArtifactRole] = frozenset(
    {
        ArtifactRole.LOG,
        ArtifactRole.OTEL_SPANS,
        ArtifactRole.PROFILE_CALI,
    }
)

REFERENCE_DEFAULT_ROLES: frozenset[ArtifactRole] = frozenset(
    {
        ArtifactRole.INPUT,
        ArtifactRole.CHECKPOINT,
        ArtifactRole.MODEL,
        ArtifactRole.TRACE_KINETO,
        ArtifactRole.TRACE_NSYS,
        ArtifactRole.TRACE_XPROF,
    }
)


def select_storage_mode(
    role: ArtifactRole | str,
    size_bytes: int | None,
    *,
    requested_mode: Literal["auto", "cas", "reference"] | StorageMode = "auto",
    cas_max_file_bytes: int = DEFAULT_CAS_MAX_FILE_BYTES,
) -> StorageMode:
    """Apply RFC 002 Section 7.1 thresholded `storage_mode` decision policy."""
    canonical_role = ArtifactRole(role)
    if isinstance(requested_mode, StorageMode):
        mode_str = requested_mode.value
    else:
        mode_str = str(requested_mode)

    if mode_str == "cas":
        if (
            canonical_role not in ALWAYS_CAS_ROLES
            and size_bytes is not None
            and size_bytes > cas_max_file_bytes
        ):
            raise ValueError(
                f"Cannot store artifact of role={canonical_role.value!r} ({size_bytes} bytes) "
                f"in CAS: exceeds cas_max_file_bytes={cas_max_file_bytes}"
            )
        return StorageMode.CAS
    if mode_str == "reference":
        return StorageMode.REFERENCE

    # Auto selection policy
    if canonical_role in ALWAYS_CAS_ROLES:
        return StorageMode.CAS
    if canonical_role in THRESHOLD_CAS_ROLES:
        if size_bytes is None or size_bytes <= cas_max_file_bytes:
            return StorageMode.CAS
        return StorageMode.REFERENCE
    # input, checkpoint, model, trace_* default to zero-copy reference
    return StorageMode.REFERENCE


@dataclass(frozen=True, slots=True)
class CheckpointRetentionPolicy:
    """Declarative, lineage-safe checkpoint retention policy (RFC 002 Section 7.4)."""

    keep_best_k: int | None = None
    metric_name: str | None = None
    mode: Literal["min", "max"] = "min"
    keep_latest: int | None = 2
    prune_on_success: bool = False
    min_age_sec: float = 120.0
    protect_dag_referenced: bool = True
    managed_root_prefixes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.keep_latest is not None and self.keep_latest < 0:
            raise ValueError("keep_latest must be >= 0 or None")
        if self.keep_best_k is not None:
            if self.keep_best_k < 1:
                raise ValueError("keep_best_k must be >= 1")
            if not self.metric_name:
                raise ValueError("metric_name is required when keep_best_k is set")
        if self.mode not in ("min", "max"):
            raise ValueError(f"Invalid retention mode: {self.mode!r}")
        if self.min_age_sec < 0.0:
            raise ValueError("min_age_sec must be >= 0")

    @classmethod
    def from_ir(cls, ir_policy: RetentionPolicyIR) -> CheckpointRetentionPolicy:
        """Convert RFC 001 `RetentionPolicyIR` 1:1 into runtime `CheckpointRetentionPolicy`."""
        return cls(
            keep_best_k=ir_policy.keep_best_k,
            metric_name=ir_policy.metric_name,
            mode=ir_policy.metric_mode or "min",
            keep_latest=ir_policy.keep_latest,
            prune_on_success=ir_policy.prune_on_success,
            min_age_sec=ir_policy.min_age_sec,
            protect_dag_referenced=ir_policy.protect_dag_referenced,
            managed_root_prefixes=ir_policy.managed_root_prefixes,
        )

    @classmethod
    def from_kind(
        cls,
        kind: RetentionPolicyKind | str,
        *,
        k: int = 2,
        metric_name: str | None = None,
        mode: Literal["min", "max"] = "min",
        min_age_sec: float = 120.0,
        managed_root_prefixes: tuple[str, ...] = (),
    ) -> CheckpointRetentionPolicy:
        """Construct policy from one of the 4 canonical `RetentionPolicyKind` shorthands."""
        resolved = RetentionPolicyKind(kind)
        if resolved == RetentionPolicyKind.KEEP_ALL:
            return cls(
                keep_latest=None,
                keep_best_k=None,
                prune_on_success=False,
                min_age_sec=min_age_sec,
                managed_root_prefixes=managed_root_prefixes,
            )
        if resolved == RetentionPolicyKind.KEEP_LATEST:
            return cls(
                keep_latest=k,
                keep_best_k=None,
                prune_on_success=False,
                min_age_sec=min_age_sec,
                managed_root_prefixes=managed_root_prefixes,
            )
        if resolved == RetentionPolicyKind.KEEP_BEST_K:
            if not metric_name:
                raise ValueError("KEEP_BEST_K requires metric_name")
            return cls(
                keep_latest=1,
                keep_best_k=k,
                metric_name=metric_name,
                mode=mode,
                prune_on_success=False,
                min_age_sec=min_age_sec,
                managed_root_prefixes=managed_root_prefixes,
            )
        # PRUNE_ON_SUCCESS
        return cls(
            keep_latest=1,
            keep_best_k=k if metric_name else None,
            metric_name=metric_name,
            mode=mode,
            prune_on_success=True,
            min_age_sec=min_age_sec,
            managed_root_prefixes=managed_root_prefixes,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "keep_best_k": self.keep_best_k,
            "metric_name": self.metric_name,
            "mode": self.mode,
            "keep_latest": self.keep_latest,
            "prune_on_success": self.prune_on_success,
            "min_age_sec": self.min_age_sec,
            "protect_dag_referenced": self.protect_dag_referenced,
            "managed_root_prefixes": list(self.managed_root_prefixes),
        }


@dataclass(frozen=True, slots=True)
class ArtifactRecord:
    """Canonical Lakehouse & Registry artifact descriptor mapping 1:1 onto `ArtifactRefIR`."""

    artifact_id: str
    campaign_id: str
    run_id: str | None
    attempt: int | None
    name: str
    role: ArtifactRole
    storage_mode: StorageModeLiteral
    fingerprint_scheme: FingerprintScheme
    sha256_or_fingerprint: str
    uri: str
    size_bytes: int | None = None
    media_type: str | None = None
    croissant_uri: str | None = None
    retention_policy: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    status: Literal["ACTIVE", "PRUNED", "MISSING"] = "ACTIVE"
    created_at: datetime | None = None
    pruned_at: datetime | None = None
    updated_at: datetime | None = None
    schema_version: str = IR_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.role, ArtifactRole):
            object.__setattr__(self, "role", ArtifactRole(self.role))
        if isinstance(self.storage_mode, StorageMode):
            object.__setattr__(self, "storage_mode", self.storage_mode.value)

    def to_artifact_ref_ir(self) -> ArtifactRefIR:
        """Convert to RFC 001 `ArtifactRefIR`."""
        rp = RetentionPolicyIR()
        if self.retention_policy:
            rp_data = dict(self.retention_policy)
            if "mode" in rp_data and "metric_mode" not in rp_data:
                rp_data["metric_mode"] = rp_data.pop("mode")
            if rp_data.get("keep_latest") == 0:
                rp_data["keep_latest"] = None
            rp = RetentionPolicyIR.from_dict(rp_data)
        return ArtifactRefIR(
            artifact_id=self.artifact_id,
            role=self.role,
            storage_mode=StorageMode(self.storage_mode),
            uri=self.uri,
            sha256_or_fingerprint=self.sha256_or_fingerprint,
            size_bytes=self.size_bytes,
            croissant_uri=self.croissant_uri,
            retention_policy=rp,
            attempt=self.attempt,
            media_type=self.media_type,
            metadata=dict(self.metadata),
        )

    def to_lakehouse_row(self) -> dict[str, Any]:
        """Serialize into canonical `artifacts` Lakehouse table row dictionary."""
        now = utc_now()
        created = self.created_at or now
        updated = self.updated_at or self.pruned_at or created
        return {
            "schema_version": self.schema_version,
            "artifact_id": self.artifact_id,
            "campaign_id": self.campaign_id,
            "run_id": self.run_id,
            "attempt": self.attempt,
            "name": self.name,
            "role": self.role.value,
            "storage_mode": self.storage_mode,
            "fingerprint_scheme": self.fingerprint_scheme,
            "sha256_or_fingerprint": self.sha256_or_fingerprint,
            "uri": self.uri,
            "media_type": self.media_type,
            "size_bytes": self.size_bytes,
            "croissant_uri": self.croissant_uri,
            "retention_policy": (
                json.dumps(self.retention_policy, sort_keys=True)
                if self.retention_policy is not None
                else None
            ),
            "metadata": (
                json.dumps(self.metadata, sort_keys=True) if self.metadata is not None else None
            ),
            "status": self.status,
            "created_at": created,
            "pruned_at": self.pruned_at,
            "updated_at": updated,
        }

    @classmethod
    def from_lakehouse_row(cls, row: Mapping[str, Any]) -> ArtifactRecord:
        rp_raw = row.get("retention_policy")
        rp = json.loads(rp_raw) if isinstance(rp_raw, str) and rp_raw else (rp_raw or None)
        meta_raw = row.get("metadata")
        meta = (
            json.loads(meta_raw)
            if isinstance(meta_raw, str) and meta_raw
            else dict(meta_raw or {})
        )
        storage_raw = str(row["storage_mode"])
        smode: StorageModeLiteral = "cas" if storage_raw == "cas" else "reference"
        scheme_raw = str(row["fingerprint_scheme"])
        status_raw = str(row.get("status", "ACTIVE"))
        status_lit: Literal["ACTIVE", "PRUNED", "MISSING"]
        if status_raw == "PRUNED":
            status_lit = "PRUNED"
        elif status_raw == "MISSING":
            status_lit = "MISSING"
        else:
            status_lit = "ACTIVE"
        return cls(
            schema_version=str(row.get("schema_version", IR_SCHEMA_VERSION)),
            artifact_id=str(row["artifact_id"]),
            campaign_id=str(row["campaign_id"]),
            run_id=row.get("run_id"),
            attempt=int(row["attempt"]) if row.get("attempt") is not None else None,
            name=str(row.get("name") or ""),
            role=ArtifactRole(row["role"]),
            storage_mode=smode,
            fingerprint_scheme=scheme_raw,  # type: ignore[arg-type]
            sha256_or_fingerprint=str(row["sha256_or_fingerprint"]),
            uri=str(row["uri"]),
            size_bytes=int(row["size_bytes"]) if row.get("size_bytes") is not None else None,
            media_type=row.get("media_type"),
            croissant_uri=row.get("croissant_uri"),
            retention_policy=rp,
            metadata=meta,
            status=status_lit,
            created_at=parse_utc_iso(row["created_at"]) if row.get("created_at") else None,
            pruned_at=parse_utc_iso(row["pruned_at"]) if row.get("pruned_at") else None,
            updated_at=parse_utc_iso(row["updated_at"]) if row.get("updated_at") else None,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "artifact_id": self.artifact_id,
            "campaign_id": self.campaign_id,
            "run_id": self.run_id,
            "attempt": self.attempt,
            "name": self.name,
            "role": self.role.value,
            "storage_mode": self.storage_mode,
            "fingerprint_scheme": self.fingerprint_scheme,
            "sha256_or_fingerprint": self.sha256_or_fingerprint,
            "uri": self.uri,
            "size_bytes": self.size_bytes,
            "media_type": self.media_type,
            "croissant_uri": self.croissant_uri,
            "retention_policy": self.retention_policy,
            "metadata": dict(self.metadata),
            "status": self.status,
            "created_at": format_utc_iso(self.created_at) if self.created_at else None,
            "pruned_at": format_utc_iso(self.pruned_at) if self.pruned_at else None,
            "updated_at": format_utc_iso(self.updated_at) if self.updated_at else None,
        }


@runtime_checkable
class ArtifactRegistry(Protocol):
    """Canonical Hybrid CAS + Reference Artifact Registry Protocol (RFC 002 Section 7.1)."""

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
        """Store an immutable blob in Content-Addressed Storage."""
        ...

    def get_cas(self, sha256_hex: str) -> bytes:
        """Read raw bytes of a CAS blob by SHA-256 digest."""
        ...

    def materialize_cas(self, sha256_hex: str, dest: Path, *, prefer_link: bool = True) -> Path:
        """Extract or hardlink a CAS blob to `dest`."""
        ...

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
        """Register a zero-copy external reference artifact with fast fingerprint."""
        ...

    def compute_fast_fingerprint(
        self,
        uri: str,
        *,
        croissant_uri: str | None = None,
        max_stat_entries: int = 10_000,
    ) -> tuple[FingerprintScheme, str, int | None]:
        """Compute zero-copy fast fingerprint for `uri`."""
        ...

    def verify_artifact(self, record: ArtifactRecord, *, deep: bool = False) -> bool:
        """Verify artifact integrity via fast fingerprint or deep SHA-256."""
        ...

    def apply_retention_policy(
        self,
        campaign_id: str,
        run_id: str,
        policy: CheckpointRetentionPolicy,
        *,
        protected_artifact_ids: set[str] | None = None,
        dry_run: bool = False,
    ) -> list[str]:
        """Evaluate checkpoint retention policy and return pruned artifact IDs."""
        ...

    def build_ro_crate(
        self,
        campaign_id: str,
        run_id: str,
        *,
        provenance_bundle: ProvenanceBundleIR | None = None,
    ) -> ArtifactRecord:
        """Build W3C PROV-O / RO-Crate 1.1 JSON-LD bundle and persist in CAS."""
        ...


__all__ = [
    "DEFAULT_CAS_MAX_FILE_BYTES",
    "ArtifactRole",
    "StorageMode",
    "RetentionPolicyKind",
    "StorageModeLiteral",
    "FingerprintScheme",
    "ALWAYS_CAS_ROLES",
    "THRESHOLD_CAS_ROLES",
    "REFERENCE_DEFAULT_ROLES",
    "select_storage_mode",
    "CheckpointRetentionPolicy",
    "ArtifactRecord",
    "ArtifactRegistry",
]
