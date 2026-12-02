# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Ramble 2.0 Hybrid CAS + Reference Artifact Registry & RO-Crate Provenance (`ramble.artifacts`).

Hard ADR-15 rule: Python 3.10+ stdlib only.
"""

from __future__ import annotations

from ramble.artifacts.cas import CASStore, normalize_sha256_hex
from ramble.artifacts.fingerprint import (
    RemoteMetadataResolver,
    compute_croissant_fingerprint,
    compute_fast_fingerprint,
    compute_sha256_file,
    compute_stat_manifest,
    format_azure_fingerprint,
    format_gcs_fingerprint,
    format_hf_fingerprint,
    format_s3_fingerprint,
    uri_to_local_path,
    validate_croissant_document,
)
from ramble.artifacts.protocol import (
    ALWAYS_CAS_ROLES,
    DEFAULT_CAS_MAX_FILE_BYTES,
    REFERENCE_DEFAULT_ROLES,
    THRESHOLD_CAS_ROLES,
    ArtifactRecord,
    ArtifactRegistry,
    ArtifactRole,
    CheckpointRetentionPolicy,
    FingerprintScheme,
    RetentionPolicyKind,
    StorageMode,
    StorageModeLiteral,
    select_storage_mode,
)
from ramble.artifacts.registry import HybridArtifactRegistry
from ramble.artifacts.retention import (
    RemoteDeleter,
    evaluate_retention,
    is_under_managed_roots,
    mark_artifact_pruned,
    prune_checkpoint_storage,
    summarize_retention_result,
)
from ramble.artifacts.ro_crate import (
    RO_CRATE_CONTEXT,
    build_ro_crate_document,
    export_ro_crate_zip,
)

__all__ = [
    # Protocol & Models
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
    # CAS
    "normalize_sha256_hex",
    "CASStore",
    # Fingerprinting
    "RemoteMetadataResolver",
    "uri_to_local_path",
    "compute_sha256_file",
    "compute_stat_manifest",
    "validate_croissant_document",
    "compute_croissant_fingerprint",
    "format_gcs_fingerprint",
    "format_s3_fingerprint",
    "format_azure_fingerprint",
    "format_hf_fingerprint",
    "compute_fast_fingerprint",
    # Retention
    "RemoteDeleter",
    "is_under_managed_roots",
    "evaluate_retention",
    "prune_checkpoint_storage",
    "mark_artifact_pruned",
    "summarize_retention_result",
    # RO-Crate
    "RO_CRATE_CONTEXT",
    "build_ro_crate_document",
    "export_ro_crate_zip",
    # Registry
    "HybridArtifactRegistry",
]
