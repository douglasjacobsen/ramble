# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Ramble 2.0 Canonical Intermediate Representation (`ramble.ir`).

Hard ADR-15 rule: stdlib-only imports. Zero third-party dependencies.
Submodules `ramble.ir.compat`, `ramble.ir.inline`, and `ramble.ir.export` are NOT
eagerly imported here so core `ramble.ir` stays strictly stdlib-only on air-gapped
compute nodes.
"""

from __future__ import annotations

import json
from pathlib import Path

from ramble.ir.canonical import (
    canonical_dumps,
    canonical_json_bytes,
    compute_env_hash,
    compute_experiment_spec_hash,
    compute_ir_hash,
    compute_plan_hash,
)
from ramble.ir.enums import (
    ArtifactRole,
    AssertionKind,
    AssertionScope,
    AssertionSeverity,
    BaselineSourceKind,
    CampaignMode,
    DispatchMode,
    FaultClass,
    LayerKind,
    MaterializationMode,
    RetentionPolicyKind,
    RunStatus,
    StatTestKind,
    StorageMode,
    StrEnumCompat,
    ValidationMode,
)
from ramble.ir.ids import (
    CAMPAIGN_ID_RE,
    ENV_HASH_RE,
    RAMBLE_RUN_NAMESPACE,
    RUN_ID_RE,
    SEMVER_RE,
    ULID_RE,
    UUIDV7_RE,
    derive_static_run_id,
    generate_dynamic_run_id,
    generate_ulid,
    generate_uuidv7,
)
from ramble.ir.migrate import (
    UPCASTERS,
    IRMigrationError,
    migrate_ir_dict,
    parse_semver,
    register_upcaster,
)
from ramble.ir.models import (
    ArtifactRefIR,
    AssertionIR,
    CampaignIR,
    CheckpointContractIR,
    DependencyEdgeIR,
    EnvironmentStackIR,
    ExecutableIR,
    ExecutionPlanIR,
    ExperimentIR,
    HardwareTopologyIR,
    LayerIR,
    MetricExtractorIR,
    ModifierIR,
    MountSpecIR,
    OuterLauncherIR,
    PolicySpecIR,
    ProvenanceBundleIR,
    RankWrapperIR,
    ResourceRequestIR,
    RetentionPolicyIR,
    RetryPolicyIR,
    ScopeCommandIR,
    SidecarSpecIR,
    SystemProfileIR,
    V1CompatMetadataIR,
    WorkloadIR,
)
from ramble.ir.types import (
    IR_SCHEMA_VERSION,
    FrozenMap,
    JSONPrimitive,
    JSONValue,
    check_finite_float,
    freeze_extensions,
    freeze_value,
    unfreeze_value,
)
from ramble.ir.validate import (
    SUPPORTED_MAJOR_VERSION,
    IRValidationError,
    ValidationIssue,
    validate_campaign,
    validate_dict,
    validate_experiment,
    validate_ir,
)

SCHEMA_PATH: Path = Path(__file__).resolve().parent / "schema" / "ir-2.0.0.schema.json"


def dumps_ir(obj: CampaignIR | ExperimentIR) -> str:
    """Serialize a CampaignIR or ExperimentIR to RFC 8785 canonical JSON text."""
    return canonical_dumps(obj.to_dict())


def loads_ir(
    payload: str | bytes,
    *,
    mode: ValidationMode = ValidationMode.STRICT,
    migrate: bool = False,
) -> CampaignIR | ExperimentIR:
    """Deserialize and validate a CampaignIR or ExperimentIR from JSON text or UTF-8 bytes."""
    text = payload.decode("utf-8") if isinstance(payload, bytes) else payload
    raw = json.loads(text)
    if migrate and isinstance(raw, dict):
        raw, _ = migrate_ir_dict(raw)
    return validate_ir(raw, mode=mode)


def dump_ir(obj: CampaignIR | ExperimentIR, path: str | Path) -> Path:
    """Write a CampaignIR or ExperimentIR as canonical UTF-8 JSON to disk."""
    target = Path(path)
    target.write_text(dumps_ir(obj), encoding="utf-8")
    return target


def load_ir(
    path: str | Path,
    *,
    mode: ValidationMode = ValidationMode.STRICT,
    migrate: bool = False,
) -> CampaignIR | ExperimentIR:
    """Read and validate a CampaignIR or ExperimentIR JSON file from disk."""
    raw_text = Path(path).read_text(encoding="utf-8")
    return loads_ir(raw_text, mode=mode, migrate=migrate)


__all__ = [
    # Schema & types
    "IR_SCHEMA_VERSION",
    "SCHEMA_PATH",
    "SUPPORTED_MAJOR_VERSION",
    "FrozenMap",
    "JSONPrimitive",
    "JSONValue",
    "check_finite_float",
    "freeze_extensions",
    "freeze_value",
    "unfreeze_value",
    # Enums
    "StrEnumCompat",
    "RunStatus",
    "FaultClass",
    "ArtifactRole",
    "StorageMode",
    "RetentionPolicyKind",
    "CampaignMode",
    "MaterializationMode",
    "DispatchMode",
    "LayerKind",
    "AssertionKind",
    "AssertionScope",
    "AssertionSeverity",
    "StatTestKind",
    "BaselineSourceKind",
    "ValidationMode",
    # IDs
    "UUIDV7_RE",
    "ULID_RE",
    "CAMPAIGN_ID_RE",
    "RUN_ID_RE",
    "ENV_HASH_RE",
    "SEMVER_RE",
    "RAMBLE_RUN_NAMESPACE",
    "generate_uuidv7",
    "generate_ulid",
    "derive_static_run_id",
    "generate_dynamic_run_id",
    # 12 Canonical IR dataclasses
    "ArtifactRefIR",
    "LayerIR",
    "EnvironmentStackIR",
    "ModifierIR",
    "SystemProfileIR",
    "WorkloadIR",
    "ExecutionPlanIR",
    "AssertionIR",
    "RetryPolicyIR",
    "ProvenanceBundleIR",
    "ExperimentIR",
    "CampaignIR",
    # 14 Supporting value dataclasses
    "RetentionPolicyIR",
    "ResourceRequestIR",
    "ExecutableIR",
    "MetricExtractorIR",
    "HardwareTopologyIR",
    "MountSpecIR",
    "ScopeCommandIR",
    "SidecarSpecIR",
    "OuterLauncherIR",
    "RankWrapperIR",
    "CheckpointContractIR",
    "DependencyEdgeIR",
    "PolicySpecIR",
    "V1CompatMetadataIR",
    # Canonical serialization & hashing
    "canonical_dumps",
    "canonical_json_bytes",
    "compute_env_hash",
    "compute_experiment_spec_hash",
    "compute_plan_hash",
    "compute_ir_hash",
    # Validation & migration
    "ValidationIssue",
    "IRValidationError",
    "validate_dict",
    "validate_campaign",
    "validate_experiment",
    "validate_ir",
    "UPCASTERS",
    "IRMigrationError",
    "parse_semver",
    "register_upcaster",
    "migrate_ir_dict",
    # JSON I/O
    "dumps_ir",
    "loads_ir",
    "dump_ir",
    "load_ir",
]
