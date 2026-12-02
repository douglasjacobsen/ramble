# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Pure-Python structural and semantic validator for Ramble 2.0 Canonical IR.

Mirrors `schema/ir-2.0.0.schema.json` without requiring `jsonschema` (ADR-15).
Hard ADR-15 rule: stdlib-only imports. Zero third-party dependencies.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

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
    StatTestKind,
    StorageMode,
    ValidationMode,
)
from ramble.ir.ids import CAMPAIGN_ID_RE, ENV_HASH_RE, RUN_ID_RE, SEMVER_RE
from ramble.ir.models import CampaignIR, ExperimentIR

SUPPORTED_MAJOR_VERSION = 2

_ARTIFACT_ROLES = frozenset(e.value for e in ArtifactRole)
_STORAGE_MODES = frozenset(e.value for e in StorageMode)
_LAYER_KINDS = frozenset(e.value for e in LayerKind)
_LAYER_NAMESPACES = frozenset({"container", "spack", "modules", "host_fabric", "python", "custom"})
_MOUNT_KINDS = frozenset({"bind", "tmpfs", "volume", "pvc"})
_METRIC_SOURCES = frozenset({"regex", "parser", "sdk", "profiler"})
_METRIC_CONTEXTS = frozenset({"fom", "train", "eval", "hw"})
_DISPATCH_MODES = frozenset(e.value for e in DispatchMode)
_OUTPUT_CAPTURES = frozenset({"redirect", "tee", "none"})
_RUN_ON_VALUES = frozenset({"head_node", "all_nodes"})
_ASSERTION_KINDS = frozenset(e.value for e in AssertionKind)
_ASSERTION_SCOPES = frozenset(e.value for e in AssertionScope)
_ASSERTION_SEVERITIES = frozenset(e.value for e in AssertionSeverity)
_BASELINE_SOURCES = frozenset(e.value for e in BaselineSourceKind)
_STAT_TESTS = frozenset(e.value for e in StatTestKind)
_DIRECTIONS = frozenset({"higher_is_better", "lower_is_better", "two_sided"})
_FAULT_CLASSES = frozenset(e.value for e in FaultClass)
_SOURCE_FORMATS = frozenset({"v1_ramble_yaml", "v2_inline_yaml", "v2_sdk", "ir_json"})
_EDGE_CONDITIONS = frozenset({"on_success", "on_complete", "on_fail"})
_CHAIN_ORDERS = frozenset({"after_parent", "before_parent", "after_root", "before_root"})
_OBJ_DIRECTIONS = frozenset({"minimize", "maximize"})
_CAMPAIGN_MODES = frozenset(e.value for e in CampaignMode)
_MATERIALIZE_MODES = frozenset(e.value for e in MaterializationMode)


@dataclass(frozen=True, slots=True)
class ValidationIssue:
    """Single path-annotated IR validation diagnostic."""

    path: str
    message: str
    code: str = "validation_error"

    def __str__(self) -> str:
        return f"{self.path}: [{self.code}] {self.message}"


class IRValidationError(ValueError):
    """Structured exception raised when an IR payload fails validation."""

    def __init__(self, issues: Sequence[ValidationIssue]) -> None:
        self.issues: tuple[ValidationIssue, ...] = tuple(issues)
        summary = "; ".join(str(issue) for issue in self.issues)
        super().__init__(f"IR validation failed ({len(self.issues)} issue(s)): {summary}")


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_valid_datetime(value: str) -> bool:
    candidate = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        datetime.fromisoformat(candidate)
        return "T" in value or " " in value
    except ValueError:
        return False


def _check_finite_tree(value: Any, path: str, issues: list[ValidationIssue]) -> None:
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            issues.append(
                ValidationIssue(path, f"Non-finite float {value!r} is forbidden", "non_finite")
            )
    elif isinstance(value, Mapping):
        for k, v in value.items():
            _check_finite_tree(v, f"{path}.{k}", issues)
    elif isinstance(value, (list, tuple)):
        for idx, item in enumerate(value):
            _check_finite_tree(item, f"{path}[{idx}]", issues)


class _Validator:
    """Recursive pure-stdlib IR structural validator."""

    def __init__(self, mode: ValidationMode) -> None:
        self.mode = mode
        self.issues: list[ValidationIssue] = []

    def err(self, path: str, message: str, code: str = "validation_error") -> None:
        self.issues.append(ValidationIssue(path, message, code))

    def _check_obj(
        self,
        data: Any,
        path: str,
        required: frozenset[str],
        allowed: frozenset[str],
    ) -> Mapping[str, Any] | None:
        if not isinstance(data, Mapping):
            self.err(path, f"Expected object, got {type(data).__name__}", "type_error")
            return None
        for req in sorted(required):
            if req not in data:
                self.err(f"{path}.{req}", "Missing required field", "missing_required")
        if self.mode == ValidationMode.STRICT:
            for key in sorted(data.keys()):
                if key not in allowed:
                    self.err(f"{path}.{key}", f"Unknown field {key!r} in STRICT mode", "unknown")
        return data

    def _check_str(
        self,
        value: Any,
        path: str,
        *,
        nullable: bool = False,
        min_length: int = 0,
        pattern: Any = None,
        enum: frozenset[str] | None = None,
    ) -> None:
        if value is None:
            if not nullable:
                self.err(path, "Expected string, got null", "type_error")
            return
        if not isinstance(value, str):
            self.err(path, f"Expected string, got {type(value).__name__}", "type_error")
            return
        if len(value) < min_length:
            self.err(path, f"String length must be >= {min_length}", "min_length")
        if pattern is not None and not pattern.match(value):
            self.err(path, f"String {value!r} does not match required format", "pattern_mismatch")
        if enum is not None and value not in enum:
            self.err(path, f"Invalid enum value {value!r}", "enum_mismatch")

    def _check_bool(self, value: Any, path: str, *, nullable: bool = False) -> None:
        if value is None and nullable:
            return
        if not isinstance(value, bool):
            self.err(path, f"Expected boolean, got {type(value).__name__}", "type_error")

    def _check_int(
        self,
        value: Any,
        path: str,
        *,
        nullable: bool = False,
        minimum: int | None = None,
    ) -> None:
        if value is None:
            if not nullable:
                self.err(path, "Expected integer, got null", "type_error")
            return
        if not _is_int(value):
            self.err(path, f"Expected integer, got {type(value).__name__}", "type_error")
            return
        if minimum is not None and value < minimum:
            self.err(path, f"Integer must be >= {minimum}, got {value}", "minimum")

    def _check_number(
        self,
        value: Any,
        path: str,
        *,
        nullable: bool = False,
        minimum: float | None = None,
        exclusive_minimum: float | None = None,
        maximum: float | None = None,
        exclusive_maximum: float | None = None,
    ) -> None:
        if value is None:
            if not nullable:
                self.err(path, "Expected number, got null", "type_error")
            return
        if not _is_number(value):
            self.err(path, f"Expected number, got {type(value).__name__}", "type_error")
            return
        if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            self.err(path, f"Non-finite float {value!r} is forbidden", "non_finite")
            return
        if minimum is not None and value < minimum:
            self.err(path, f"Number must be >= {minimum}, got {value}", "minimum")
        if exclusive_minimum is not None and value <= exclusive_minimum:
            self.err(
                path, f"Number must be > {exclusive_minimum}, got {value}", "exclusive_minimum"
            )
        if maximum is not None and value > maximum:
            self.err(path, f"Number must be <= {maximum}, got {value}", "maximum")
        if exclusive_maximum is not None and value >= exclusive_maximum:
            self.err(
                path, f"Number must be < {exclusive_maximum}, got {value}", "exclusive_maximum"
            )

    def _check_str_list(self, value: Any, path: str, *, pattern: Any = None) -> None:
        if not isinstance(value, (list, tuple)):
            self.err(path, f"Expected array, got {type(value).__name__}", "type_error")
            return
        for idx, item in enumerate(value):
            self._check_str(item, f"{path}[{idx}]", pattern=pattern)

    def _check_str_map(self, value: Any, path: str) -> None:
        if not isinstance(value, Mapping):
            self.err(path, f"Expected object, got {type(value).__name__}", "type_error")
            return
        for k, v in value.items():
            if not isinstance(k, str):
                self.err(f"{path}.{k}", "Map key must be string", "type_error")
            if not isinstance(v, str):
                self.err(
                    f"{path}.{k}", f"Expected string value, got {type(v).__name__}", "type_error"
                )

    def _check_json_map(self, value: Any, path: str) -> None:
        if not isinstance(value, Mapping):
            self.err(path, f"Expected object, got {type(value).__name__}", "type_error")
            return
        _check_finite_tree(value, path, self.issues)

    def _check_extensions(self, value: Any, path: str) -> None:
        if not isinstance(value, Mapping):
            self.err(path, f"Expected extensions object, got {type(value).__name__}", "type_error")
            return
        for ns, payload in value.items():
            if not isinstance(payload, Mapping):
                self.err(
                    f"{path}.{ns}",
                    f"Extension namespace must map to an object, got {type(payload).__name__}",
                    "type_error",
                )
            else:
                _check_finite_tree(payload, f"{path}.{ns}", self.issues)

    def _check_schema_version(self, value: Any, path: str) -> None:
        self._check_str(value, path, pattern=SEMVER_RE)
        if isinstance(value, str) and SEMVER_RE.match(value):
            major = int(value.split(".", 1)[0])
            if major != SUPPORTED_MAJOR_VERSION:
                self.err(
                    path,
                    f"Unsupported IR major version {major} (expected {SUPPORTED_MAJOR_VERSION})",
                    "unsupported_major_version",
                )

    def validate_retention_policy(self, data: Any, path: str) -> None:
        allowed = frozenset(
            {
                "keep_latest",
                "keep_best_k",
                "metric_name",
                "metric_mode",
                "prune_on_success",
                "min_age_sec",
                "protect_dag_referenced",
                "managed_root_prefixes",
            }
        )
        obj = self._check_obj(data, path, frozenset(), allowed)
        if obj is None:
            return
        if "keep_latest" in obj:
            self._check_int(obj["keep_latest"], f"{path}.keep_latest", nullable=True, minimum=1)
        if "keep_best_k" in obj:
            self._check_int(obj["keep_best_k"], f"{path}.keep_best_k", nullable=True, minimum=1)
        if "metric_name" in obj:
            self._check_str(obj["metric_name"], f"{path}.metric_name", nullable=True)
        if "metric_mode" in obj:
            self._check_str(
                obj["metric_mode"],
                f"{path}.metric_mode",
                nullable=True,
                enum=frozenset({"min", "max"}),
            )
        if obj.get("keep_best_k") is not None:
            if not obj.get("metric_name") or obj.get("metric_mode") not in ("min", "max"):
                self.err(
                    path,
                    "keep_best_k requires non-empty metric_name and metric_mode in ('min', 'max')",
                    "semantic_error",
                )
        if "prune_on_success" in obj:
            self._check_bool(obj["prune_on_success"], f"{path}.prune_on_success")
        if "min_age_sec" in obj:
            self._check_number(obj["min_age_sec"], f"{path}.min_age_sec", minimum=0.0)
        if "protect_dag_referenced" in obj:
            self._check_bool(obj["protect_dag_referenced"], f"{path}.protect_dag_referenced")
        if "managed_root_prefixes" in obj:
            self._check_str_list(obj["managed_root_prefixes"], f"{path}.managed_root_prefixes")

    def validate_artifact_ref(self, data: Any, path: str) -> None:
        allowed = frozenset(
            {
                "artifact_id",
                "role",
                "storage_mode",
                "uri",
                "sha256_or_fingerprint",
                "size_bytes",
                "croissant_uri",
                "retention_policy",
                "attempt",
                "media_type",
                "metadata",
            }
        )
        obj = self._check_obj(
            data, path, frozenset({"artifact_id", "role", "storage_mode", "uri"}), allowed
        )
        if obj is None:
            return
        if "artifact_id" in obj:
            self._check_str(obj["artifact_id"], f"{path}.artifact_id", min_length=1)
        if "role" in obj:
            self._check_str(obj["role"], f"{path}.role", enum=_ARTIFACT_ROLES)
        if "storage_mode" in obj:
            self._check_str(obj["storage_mode"], f"{path}.storage_mode", enum=_STORAGE_MODES)
        if "uri" in obj:
            self._check_str(obj["uri"], f"{path}.uri", min_length=1)
        if "sha256_or_fingerprint" in obj:
            self._check_str(
                obj["sha256_or_fingerprint"], f"{path}.sha256_or_fingerprint", nullable=True
            )
        if "size_bytes" in obj:
            self._check_int(obj["size_bytes"], f"{path}.size_bytes", nullable=True, minimum=0)
        if "croissant_uri" in obj:
            self._check_str(obj["croissant_uri"], f"{path}.croissant_uri", nullable=True)
        if "retention_policy" in obj:
            self.validate_retention_policy(obj["retention_policy"], f"{path}.retention_policy")
        if "attempt" in obj:
            self._check_int(obj["attempt"], f"{path}.attempt", nullable=True, minimum=1)
        if "media_type" in obj:
            self._check_str(obj["media_type"], f"{path}.media_type", nullable=True)
        if "metadata" in obj:
            self._check_json_map(obj["metadata"], f"{path}.metadata")

    def validate_mount(self, data: Any, path: str) -> None:
        allowed = frozenset({"source", "target", "read_only", "kind"})
        obj = self._check_obj(data, path, frozenset({"source", "target"}), allowed)
        if obj is None:
            return
        if "source" in obj:
            self._check_str(obj["source"], f"{path}.source", min_length=1)
        if "target" in obj:
            self._check_str(obj["target"], f"{path}.target", min_length=1)
        if "read_only" in obj:
            self._check_bool(obj["read_only"], f"{path}.read_only")
        if "kind" in obj:
            self._check_str(obj["kind"], f"{path}.kind", enum=_MOUNT_KINDS)

    def validate_layer(self, data: Any, path: str) -> None:
        allowed = frozenset(
            {
                "name",
                "kind",
                "namespace",
                "order_index",
                "spec",
                "mounts",
                "env_vars",
                "launcher_flags",
                "toolchain_paths",
                "lock_digest",
                "lock_artifact_id",
            }
        )
        obj = self._check_obj(
            data, path, frozenset({"name", "kind", "namespace", "order_index"}), allowed
        )
        if obj is None:
            return
        if "name" in obj:
            self._check_str(obj["name"], f"{path}.name", min_length=1)
        if "kind" in obj:
            self._check_str(obj["kind"], f"{path}.kind", enum=_LAYER_KINDS)
        if "namespace" in obj:
            self._check_str(obj["namespace"], f"{path}.namespace", enum=_LAYER_NAMESPACES)
        if "order_index" in obj:
            self._check_int(obj["order_index"], f"{path}.order_index", minimum=0)
        if "spec" in obj:
            self._check_json_map(obj["spec"], f"{path}.spec")
        if "mounts" in obj:
            if not isinstance(obj["mounts"], (list, tuple)):
                self.err(f"{path}.mounts", "Expected array", "type_error")
            else:
                for idx, m in enumerate(obj["mounts"]):
                    self.validate_mount(m, f"{path}.mounts[{idx}]")
        if "env_vars" in obj:
            self._check_str_map(obj["env_vars"], f"{path}.env_vars")
        if "launcher_flags" in obj:
            self._check_str_list(obj["launcher_flags"], f"{path}.launcher_flags")
        if "toolchain_paths" in obj:
            self._check_str_map(obj["toolchain_paths"], f"{path}.toolchain_paths")
        if "lock_digest" in obj:
            self._check_str(
                obj["lock_digest"], f"{path}.lock_digest", nullable=True, pattern=ENV_HASH_RE
            )
        if "lock_artifact_id" in obj:
            self._check_str(obj["lock_artifact_id"], f"{path}.lock_artifact_id", nullable=True)

    def validate_environment_stack(self, data: Any, path: str) -> None:
        allowed = frozenset(
            {
                "schema_version",
                "stack_id",
                "layers",
                "env_hash",
                "target_arch",
                "target_os",
                "locked",
                "preset",
                "pairwise_rules",
                "lock_artifacts",
                "extensions",
            }
        )
        obj = self._check_obj(
            data, path, frozenset({"schema_version", "stack_id", "layers", "env_hash"}), allowed
        )
        if obj is None:
            return
        if "schema_version" in obj:
            self._check_schema_version(obj["schema_version"], f"{path}.schema_version")
        if "stack_id" in obj:
            self._check_str(obj["stack_id"], f"{path}.stack_id", min_length=1)
        if "layers" in obj:
            if not isinstance(obj["layers"], (list, tuple)):
                self.err(f"{path}.layers", "Expected array", "type_error")
            else:
                for idx, layer in enumerate(obj["layers"]):
                    self.validate_layer(layer, f"{path}.layers[{idx}]")
        if "env_hash" in obj:
            self._check_str(obj["env_hash"], f"{path}.env_hash", pattern=ENV_HASH_RE)
        if "target_arch" in obj:
            self._check_str(obj["target_arch"], f"{path}.target_arch")
        if "target_os" in obj:
            self._check_str(obj["target_os"], f"{path}.target_os")
        if "locked" in obj:
            self._check_bool(obj["locked"], f"{path}.locked")
        if "preset" in obj:
            self._check_str(obj["preset"], f"{path}.preset", nullable=True)
        if "pairwise_rules" in obj:
            self._check_str_list(obj["pairwise_rules"], f"{path}.pairwise_rules")
        if "lock_artifacts" in obj:
            if not isinstance(obj["lock_artifacts"], (list, tuple)):
                self.err(f"{path}.lock_artifacts", "Expected array", "type_error")
            else:
                for idx, art in enumerate(obj["lock_artifacts"]):
                    self.validate_artifact_ref(art, f"{path}.lock_artifacts[{idx}]")
        if "extensions" in obj:
            self._check_extensions(obj["extensions"], f"{path}.extensions")

    def validate_metric_extractor(self, data: Any, path: str) -> None:
        allowed = frozenset(
            {
                "name",
                "source",
                "context",
                "pattern",
                "group_name",
                "unit",
                "log_file",
                "fom_context_name",
                "fom_context_regex",
                "fom_type",
                "higher_is_better",
                "parser_ref",
                "params",
            }
        )
        obj = self._check_obj(data, path, frozenset({"name", "source", "context"}), allowed)
        if obj is None:
            return
        if "name" in obj:
            self._check_str(obj["name"], f"{path}.name", min_length=1)
        if "source" in obj:
            self._check_str(obj["source"], f"{path}.source", enum=_METRIC_SOURCES)
        if "context" in obj:
            self._check_str(obj["context"], f"{path}.context", enum=_METRIC_CONTEXTS)
        for opt_s in (
            "pattern",
            "group_name",
            "fom_context_name",
            "fom_context_regex",
            "parser_ref",
        ):
            if opt_s in obj:
                self._check_str(obj[opt_s], f"{path}.{opt_s}", nullable=True)
        for req_s in ("unit", "log_file", "fom_type"):
            if req_s in obj:
                self._check_str(obj[req_s], f"{path}.{req_s}")
        if "higher_is_better" in obj:
            self._check_bool(obj["higher_is_better"], f"{path}.higher_is_better", nullable=True)
        if "params" in obj:
            self._check_json_map(obj["params"], f"{path}.params")

    def validate_modifier(self, data: Any, path: str) -> None:
        allowed = frozenset(
            {
                "name",
                "mode",
                "priority",
                "params",
                "claims",
                "requires",
                "conflicts_with",
                "on_executables",
                "env_vars",
                "package_specs",
                "metric_extractors",
                "source_ref",
                "extensions",
            }
        )
        obj = self._check_obj(data, path, frozenset({"name", "mode"}), allowed)
        if obj is None:
            return
        if "name" in obj:
            self._check_str(obj["name"], f"{path}.name", min_length=1)
        if "mode" in obj:
            self._check_str(obj["mode"], f"{path}.mode", min_length=1)
        if "priority" in obj:
            self._check_int(obj["priority"], f"{path}.priority")
        if "params" in obj:
            self._check_json_map(obj["params"], f"{path}.params")
        for list_field in ("claims", "requires", "conflicts_with", "on_executables"):
            if list_field in obj:
                self._check_str_list(obj[list_field], f"{path}.{list_field}")
        if "env_vars" in obj:
            self._check_str_map(obj["env_vars"], f"{path}.env_vars")
        if "package_specs" in obj:
            self._check_json_map(obj["package_specs"], f"{path}.package_specs")
        if "metric_extractors" in obj:
            if not isinstance(obj["metric_extractors"], (list, tuple)):
                self.err(f"{path}.metric_extractors", "Expected array", "type_error")
            else:
                for idx, me in enumerate(obj["metric_extractors"]):
                    self.validate_metric_extractor(me, f"{path}.metric_extractors[{idx}]")
        if "source_ref" in obj:
            self._check_str(obj["source_ref"], f"{path}.source_ref", nullable=True)
        if "extensions" in obj:
            self._check_extensions(obj["extensions"], f"{path}.extensions")

    def validate_hardware(self, data: Any, path: str) -> None:
        allowed = frozenset(
            {
                "arch",
                "os_family",
                "total_nodes",
                "cpu_model",
                "cores_per_node",
                "memory_gb_per_node",
                "gpu_vendor",
                "gpu_model",
                "gpus_per_node",
                "peak_tflops",
                "interconnect",
                "driver_version",
                "firmware_info",
            }
        )
        obj = self._check_obj(data, path, frozenset(), allowed)
        if obj is None:
            return
        if "arch" in obj:
            self._check_str(obj["arch"], f"{path}.arch")
        if "os_family" in obj:
            self._check_str(obj["os_family"], f"{path}.os_family")
        if "total_nodes" in obj:
            self._check_int(obj["total_nodes"], f"{path}.total_nodes", nullable=True, minimum=1)
        if "cores_per_node" in obj:
            self._check_int(
                obj["cores_per_node"], f"{path}.cores_per_node", nullable=True, minimum=1
            )
        if "memory_gb_per_node" in obj:
            self._check_number(
                obj["memory_gb_per_node"],
                f"{path}.memory_gb_per_node",
                nullable=True,
                exclusive_minimum=0.0,
            )
        if "gpus_per_node" in obj:
            self._check_int(obj["gpus_per_node"], f"{path}.gpus_per_node", minimum=0)
        for opt_s in ("cpu_model", "gpu_vendor", "gpu_model", "interconnect", "driver_version"):
            if opt_s in obj:
                self._check_str(obj[opt_s], f"{path}.{opt_s}", nullable=True)
        if "peak_tflops" in obj:
            if not isinstance(obj["peak_tflops"], Mapping):
                self.err(f"{path}.peak_tflops", "Expected object", "type_error")
            else:
                for k, v in obj["peak_tflops"].items():
                    self._check_number(v, f"{path}.peak_tflops.{k}", exclusive_minimum=0.0)
        if "firmware_info" in obj:
            self._check_str_map(obj["firmware_info"], f"{path}.firmware_info")

    def validate_system_profile(self, data: Any, path: str) -> None:
        allowed = frozenset(
            {
                "name",
                "workflow_manager",
                "dispatch_mode",
                "platform",
                "hardware",
                "scheduler_config",
                "default_env_layers",
                "default_modifiers",
                "scratch_root",
                "air_gapped",
                "can_submit_from_compute",
                "extra_capabilities",
                "k8s_advisory_node_taint",
                "variables",
                "source_ref",
                "extensions",
            }
        )
        obj = self._check_obj(
            data, path, frozenset({"name", "workflow_manager", "dispatch_mode"}), allowed
        )
        if obj is None:
            return
        if "name" in obj:
            self._check_str(obj["name"], f"{path}.name", min_length=1)
        if "workflow_manager" in obj:
            self._check_str(obj["workflow_manager"], f"{path}.workflow_manager", min_length=1)
        if "dispatch_mode" in obj:
            self._check_str(obj["dispatch_mode"], f"{path}.dispatch_mode", enum=_DISPATCH_MODES)
        for opt_s in ("platform", "scratch_root", "source_ref"):
            if opt_s in obj:
                self._check_str(obj[opt_s], f"{path}.{opt_s}", nullable=True)
        if "hardware" in obj:
            self.validate_hardware(obj["hardware"], f"{path}.hardware")
        if "scheduler_config" in obj:
            self._check_json_map(obj["scheduler_config"], f"{path}.scheduler_config")
        if "default_env_layers" in obj:
            if not isinstance(obj["default_env_layers"], (list, tuple)):
                self.err(f"{path}.default_env_layers", "Expected array", "type_error")
            else:
                for idx, layer in enumerate(obj["default_env_layers"]):
                    self.validate_layer(layer, f"{path}.default_env_layers[{idx}]")
        if "default_modifiers" in obj:
            if not isinstance(obj["default_modifiers"], (list, tuple)):
                self.err(f"{path}.default_modifiers", "Expected array", "type_error")
            else:
                for idx, mod in enumerate(obj["default_modifiers"]):
                    self.validate_modifier(mod, f"{path}.default_modifiers[{idx}]")
        for b_field in ("air_gapped", "can_submit_from_compute", "k8s_advisory_node_taint"):
            if b_field in obj:
                self._check_bool(obj[b_field], f"{path}.{b_field}")
        if "extra_capabilities" in obj:
            self._check_str_list(obj["extra_capabilities"], f"{path}.extra_capabilities")
        if "variables" in obj:
            self._check_json_map(obj["variables"], f"{path}.variables")
        if "extensions" in obj:
            self._check_extensions(obj["extensions"], f"{path}.extensions")

    def validate_executable(self, data: Any, path: str) -> None:
        allowed = frozenset(
            {
                "name",
                "argv",
                "shell_template",
                "use_mpi",
                "redirect",
                "output_capture",
                "working_subdir",
                "env_vars",
            }
        )
        obj = self._check_obj(data, path, frozenset({"name"}), allowed)
        if obj is None:
            return
        if "name" in obj:
            self._check_str(obj["name"], f"{path}.name", min_length=1)
        if "argv" in obj:
            self._check_str_list(obj["argv"], f"{path}.argv")
        if "shell_template" in obj:
            self._check_str(obj["shell_template"], f"{path}.shell_template", nullable=True)
        has_argv = isinstance(obj.get("argv"), (list, tuple)) and len(obj["argv"]) > 0
        has_shell = isinstance(obj.get("shell_template"), str) and len(obj["shell_template"]) > 0
        if not has_argv and not has_shell:
            self.err(
                path, "ExecutableIR requires non-empty argv or shell_template", "semantic_error"
            )
        if "use_mpi" in obj:
            self._check_bool(obj["use_mpi"], f"{path}.use_mpi")
        if "redirect" in obj:
            self._check_str(obj["redirect"], f"{path}.redirect", nullable=True)
        if "output_capture" in obj:
            self._check_str(obj["output_capture"], f"{path}.output_capture", enum=_OUTPUT_CAPTURES)
        if "working_subdir" in obj:
            self._check_str(obj["working_subdir"], f"{path}.working_subdir", nullable=True)
        if "env_vars" in obj:
            self._check_str_map(obj["env_vars"], f"{path}.env_vars")

    def validate_workload(self, data: Any, path: str) -> None:
        allowed = frozenset(
            {
                "name",
                "application",
                "authoring_tier",
                "executables",
                "inputs",
                "variables",
                "env_vars",
                "metric_extractors",
                "tags",
                "source_ref",
                "extensions",
            }
        )
        obj = self._check_obj(
            data,
            path,
            frozenset({"name", "application", "authoring_tier", "executables"}),
            allowed,
        )
        if obj is None:
            return
        if "name" in obj:
            self._check_str(obj["name"], f"{path}.name", min_length=1)
        if "application" in obj:
            self._check_str(obj["application"], f"{path}.application", min_length=1)
        if "authoring_tier" in obj:
            tier = obj["authoring_tier"]
            if not _is_int(tier) or tier not in (1, 2, 3):
                self.err(
                    f"{path}.authoring_tier",
                    f"Expected authoring_tier in (1, 2, 3), got {tier!r}",
                    "enum_mismatch",
                )
        if "executables" in obj:
            execs = obj["executables"]
            if not isinstance(execs, (list, tuple)) or len(execs) < 1:
                self.err(
                    f"{path}.executables",
                    "WorkloadIR.executables must be a non-empty array",
                    "min_items",
                )
            else:
                for idx, exe in enumerate(execs):
                    self.validate_executable(exe, f"{path}.executables[{idx}]")
        if "inputs" in obj:
            if not isinstance(obj["inputs"], (list, tuple)):
                self.err(f"{path}.inputs", "Expected array", "type_error")
            else:
                for idx, inp in enumerate(obj["inputs"]):
                    self.validate_artifact_ref(inp, f"{path}.inputs[{idx}]")
        if "variables" in obj:
            self._check_json_map(obj["variables"], f"{path}.variables")
        if "env_vars" in obj:
            self._check_str_map(obj["env_vars"], f"{path}.env_vars")
        if "metric_extractors" in obj:
            if not isinstance(obj["metric_extractors"], (list, tuple)):
                self.err(f"{path}.metric_extractors", "Expected array", "type_error")
            else:
                for idx, me in enumerate(obj["metric_extractors"]):
                    self.validate_metric_extractor(me, f"{path}.metric_extractors[{idx}]")
        if "tags" in obj:
            self._check_str_list(obj["tags"], f"{path}.tags")
        if "source_ref" in obj:
            self._check_str(obj["source_ref"], f"{path}.source_ref", nullable=True)
        if "extensions" in obj:
            self._check_extensions(obj["extensions"], f"{path}.extensions")

    def validate_resources(self, data: Any, path: str) -> None:
        allowed = frozenset(
            {
                "nodes",
                "ranks_per_node",
                "total_ranks",
                "cpus_per_rank",
                "gpus_per_node",
                "gpu_type",
                "memory_gb_per_node",
                "walltime_sec",
                "partition_or_queue",
                "account_or_project",
                "exclusive_nodes",
                "spot_or_preemptible",
                "extra",
            }
        )
        obj = self._check_obj(data, path, frozenset(), allowed)
        if obj is None:
            return
        if "nodes" in obj:
            self._check_int(obj["nodes"], f"{path}.nodes", minimum=1)
        if "ranks_per_node" in obj:
            self._check_int(obj["ranks_per_node"], f"{path}.ranks_per_node", minimum=1)
        if "total_ranks" in obj:
            self._check_int(obj["total_ranks"], f"{path}.total_ranks", nullable=True, minimum=1)
        if "cpus_per_rank" in obj:
            self._check_int(obj["cpus_per_rank"], f"{path}.cpus_per_rank", minimum=1)
        if "gpus_per_node" in obj:
            self._check_int(obj["gpus_per_node"], f"{path}.gpus_per_node", minimum=0)
        if "gpu_type" in obj:
            self._check_str(obj["gpu_type"], f"{path}.gpu_type", nullable=True)
        if "memory_gb_per_node" in obj:
            self._check_number(
                obj["memory_gb_per_node"],
                f"{path}.memory_gb_per_node",
                nullable=True,
                exclusive_minimum=0.0,
            )
        if "walltime_sec" in obj:
            self._check_int(obj["walltime_sec"], f"{path}.walltime_sec", nullable=True, minimum=1)
        for opt_s in ("partition_or_queue", "account_or_project"):
            if opt_s in obj:
                self._check_str(obj[opt_s], f"{path}.{opt_s}", nullable=True)
        for b_field in ("exclusive_nodes", "spot_or_preemptible"):
            if b_field in obj:
                self._check_bool(obj[b_field], f"{path}.{b_field}")
        if "extra" in obj:
            self._check_json_map(obj["extra"], f"{path}.extra")

    def validate_scope_command(self, data: Any, path: str) -> None:
        allowed = frozenset(
            {
                "name",
                "owner",
                "priority",
                "argv",
                "shell",
                "run_on",
                "ignore_errors",
                "timeout_sec",
                "env_vars",
            }
        )
        obj = self._check_obj(data, path, frozenset({"name", "owner"}), allowed)
        if obj is None:
            return
        if "name" in obj:
            self._check_str(obj["name"], f"{path}.name", min_length=1)
        if "owner" in obj:
            self._check_str(obj["owner"], f"{path}.owner", min_length=1)
        if "priority" in obj:
            self._check_int(obj["priority"], f"{path}.priority")
        if "argv" in obj:
            self._check_str_list(obj["argv"], f"{path}.argv")
        if "shell" in obj:
            self._check_str(obj["shell"], f"{path}.shell", nullable=True)
        has_argv = isinstance(obj.get("argv"), (list, tuple)) and len(obj["argv"]) > 0
        has_shell = isinstance(obj.get("shell"), str) and len(obj["shell"]) > 0
        if not has_argv and not has_shell:
            self.err(path, "ScopeCommandIR requires non-empty argv or shell", "semantic_error")
        if "run_on" in obj:
            self._check_str(obj["run_on"], f"{path}.run_on", enum=_RUN_ON_VALUES)
        if "ignore_errors" in obj:
            self._check_bool(obj["ignore_errors"], f"{path}.ignore_errors")
        if "timeout_sec" in obj:
            self._check_int(obj["timeout_sec"], f"{path}.timeout_sec", nullable=True, minimum=1)
        if "env_vars" in obj:
            self._check_str_map(obj["env_vars"], f"{path}.env_vars")

    def validate_sidecar(self, data: Any, path: str) -> None:
        allowed = frozenset(
            {
                "name",
                "owner",
                "argv",
                "shell",
                "image",
                "env_vars",
                "readiness_probe",
                "shutdown_signal",
                "shutdown_grace_sec",
                "mounts",
            }
        )
        obj = self._check_obj(data, path, frozenset({"name", "owner"}), allowed)
        if obj is None:
            return
        if "name" in obj:
            self._check_str(obj["name"], f"{path}.name", min_length=1)
        if "owner" in obj:
            self._check_str(obj["owner"], f"{path}.owner", min_length=1)
        if "argv" in obj:
            self._check_str_list(obj["argv"], f"{path}.argv")
        for opt_s in ("shell", "image", "readiness_probe"):
            if opt_s in obj:
                self._check_str(obj[opt_s], f"{path}.{opt_s}", nullable=True)
        if "env_vars" in obj:
            self._check_str_map(obj["env_vars"], f"{path}.env_vars")
        if "shutdown_signal" in obj:
            self._check_str(obj["shutdown_signal"], f"{path}.shutdown_signal")
        if "shutdown_grace_sec" in obj:
            self._check_int(obj["shutdown_grace_sec"], f"{path}.shutdown_grace_sec", minimum=0)
        if "mounts" in obj:
            if not isinstance(obj["mounts"], (list, tuple)):
                self.err(f"{path}.mounts", "Expected array", "type_error")
            else:
                for idx, m in enumerate(obj["mounts"]):
                    self.validate_mount(m, f"{path}.mounts[{idx}]")

    def validate_outer_launcher(self, data: Any, path: str) -> None:
        allowed = frozenset(
            {
                "backend",
                "scheduler_directives",
                "launcher_binary",
                "launcher_flags",
                "container_image",
                "container_runtime",
                "mounts",
                "excluded_nodes",
                "k8s_kind",
                "k8s_local_queue",
            }
        )
        obj = self._check_obj(data, path, frozenset({"backend"}), allowed)
        if obj is None:
            return
        if "backend" in obj:
            self._check_str(obj["backend"], f"{path}.backend", min_length=1)
        if "scheduler_directives" in obj:
            self._check_json_map(obj["scheduler_directives"], f"{path}.scheduler_directives")
        for opt_s in (
            "launcher_binary",
            "container_image",
            "container_runtime",
            "k8s_kind",
            "k8s_local_queue",
        ):
            if opt_s in obj:
                self._check_str(obj[opt_s], f"{path}.{opt_s}", nullable=True)
        if "launcher_flags" in obj:
            self._check_str_list(obj["launcher_flags"], f"{path}.launcher_flags")
        if "excluded_nodes" in obj:
            self._check_str_list(obj["excluded_nodes"], f"{path}.excluded_nodes")
        if "mounts" in obj:
            if not isinstance(obj["mounts"], (list, tuple)):
                self.err(f"{path}.mounts", "Expected array", "type_error")
            else:
                for idx, m in enumerate(obj["mounts"]):
                    self.validate_mount(m, f"{path}.mounts[{idx}]")

    def validate_rank_wrapper(self, data: Any, path: str) -> None:
        allowed = frozenset(
            {
                "name",
                "owner",
                "priority",
                "prefix_argv",
                "suffix_argv",
                "env_vars",
                "on_executables",
                "legacy_rewrite_hook",
            }
        )
        obj = self._check_obj(data, path, frozenset({"name", "owner", "priority"}), allowed)
        if obj is None:
            return
        if "name" in obj:
            self._check_str(obj["name"], f"{path}.name", min_length=1)
        if "owner" in obj:
            self._check_str(obj["owner"], f"{path}.owner", min_length=1)
        if "priority" in obj:
            self._check_int(obj["priority"], f"{path}.priority")
        for list_field in ("prefix_argv", "suffix_argv", "on_executables"):
            if list_field in obj:
                self._check_str_list(obj[list_field], f"{path}.{list_field}")
        if "env_vars" in obj:
            self._check_str_map(obj["env_vars"], f"{path}.env_vars")
        if "legacy_rewrite_hook" in obj:
            self._check_str(
                obj["legacy_rewrite_hook"], f"{path}.legacy_rewrite_hook", nullable=True
            )

    def validate_execution_plan(self, data: Any, path: str) -> None:
        allowed = frozenset(
            {
                "schema_version",
                "run_id",
                "attempt",
                "outer_launcher",
                "allocation_setup",
                "node_sidecars",
                "rank_wrappers",
                "epilogue",
                "env_vars",
                "working_dir",
                "signal_forwarding",
                "resume_checkpoint_ref",
                "declared_claims",
                "conflicts_validated",
                "plan_hash",
                "extensions",
            }
        )
        obj = self._check_obj(
            data,
            path,
            frozenset({"schema_version", "run_id", "attempt", "outer_launcher"}),
            allowed,
        )
        if obj is None:
            return
        if "schema_version" in obj:
            self._check_schema_version(obj["schema_version"], f"{path}.schema_version")
        if "run_id" in obj:
            self._check_str(obj["run_id"], f"{path}.run_id", pattern=RUN_ID_RE)
        if "attempt" in obj:
            self._check_int(obj["attempt"], f"{path}.attempt", minimum=1)
        if "outer_launcher" in obj:
            self.validate_outer_launcher(obj["outer_launcher"], f"{path}.outer_launcher")
        if "allocation_setup" in obj:
            if not isinstance(obj["allocation_setup"], (list, tuple)):
                self.err(f"{path}.allocation_setup", "Expected array", "type_error")
            else:
                for idx, cmd in enumerate(obj["allocation_setup"]):
                    self.validate_scope_command(cmd, f"{path}.allocation_setup[{idx}]")
        if "node_sidecars" in obj:
            if not isinstance(obj["node_sidecars"], (list, tuple)):
                self.err(f"{path}.node_sidecars", "Expected array", "type_error")
            else:
                for idx, sc in enumerate(obj["node_sidecars"]):
                    self.validate_sidecar(sc, f"{path}.node_sidecars[{idx}]")
        if "rank_wrappers" in obj:
            if not isinstance(obj["rank_wrappers"], (list, tuple)):
                self.err(f"{path}.rank_wrappers", "Expected array", "type_error")
            else:
                for idx, rw in enumerate(obj["rank_wrappers"]):
                    self.validate_rank_wrapper(rw, f"{path}.rank_wrappers[{idx}]")
        if "epilogue" in obj:
            if not isinstance(obj["epilogue"], (list, tuple)):
                self.err(f"{path}.epilogue", "Expected array", "type_error")
            else:
                for idx, cmd in enumerate(obj["epilogue"]):
                    self.validate_scope_command(cmd, f"{path}.epilogue[{idx}]")
        if "env_vars" in obj:
            self._check_str_map(obj["env_vars"], f"{path}.env_vars")
        if "working_dir" in obj:
            self._check_str(obj["working_dir"], f"{path}.working_dir")
        if "signal_forwarding" in obj:
            self._check_json_map(obj["signal_forwarding"], f"{path}.signal_forwarding")
        if obj.get("resume_checkpoint_ref") is not None:
            self.validate_artifact_ref(
                obj["resume_checkpoint_ref"], f"{path}.resume_checkpoint_ref"
            )
        if "declared_claims" in obj:
            self._check_str_list(obj["declared_claims"], f"{path}.declared_claims")
        if "conflicts_validated" in obj:
            self._check_bool(obj["conflicts_validated"], f"{path}.conflicts_validated")
        if "plan_hash" in obj:
            self._check_str(
                obj["plan_hash"], f"{path}.plan_hash", nullable=True, pattern=ENV_HASH_RE
            )
        if "extensions" in obj:
            self._check_extensions(obj["extensions"], f"{path}.extensions")

    def validate_assertion(self, data: Any, path: str) -> None:
        allowed = frozenset(
            {
                "name",
                "kind",
                "scope",
                "severity",
                "match_regex",
                "file_path",
                "anti_match",
                "fom_name",
                "fom_context",
                "fom_expression",
                "callable_ref",
                "target_metric",
                "target_artifact_role",
                "expected_value",
                "atol",
                "rtol",
                "bitwise_exact",
                "baseline_source",
                "baseline_ref",
                "rolling_window",
                "stat_test",
                "alpha",
                "min_samples",
                "pct_tolerance",
                "direction",
                "invariant_expr",
                "params",
                "extensions",
            }
        )
        obj = self._check_obj(
            data, path, frozenset({"name", "kind", "scope", "severity"}), allowed
        )
        if obj is None:
            return
        if "name" in obj:
            self._check_str(obj["name"], f"{path}.name", min_length=1)
        if "kind" in obj:
            self._check_str(obj["kind"], f"{path}.kind", enum=_ASSERTION_KINDS)
        if "scope" in obj:
            self._check_str(obj["scope"], f"{path}.scope", enum=_ASSERTION_SCOPES)
        if "severity" in obj:
            self._check_str(obj["severity"], f"{path}.severity", enum=_ASSERTION_SEVERITIES)
        for opt_s in (
            "match_regex",
            "file_path",
            "anti_match",
            "fom_name",
            "fom_context",
            "fom_expression",
            "callable_ref",
            "target_metric",
            "baseline_ref",
            "invariant_expr",
        ):
            if opt_s in obj:
                self._check_str(obj[opt_s], f"{path}.{opt_s}", nullable=True)
        if "target_artifact_role" in obj:
            self._check_str(
                obj["target_artifact_role"],
                f"{path}.target_artifact_role",
                nullable=True,
                enum=_ARTIFACT_ROLES,
            )
        if "expected_value" in obj:
            _check_finite_tree(obj["expected_value"], f"{path}.expected_value", self.issues)
        if "atol" in obj:
            self._check_number(obj["atol"], f"{path}.atol", nullable=True, minimum=0.0)
        if "rtol" in obj:
            self._check_number(obj["rtol"], f"{path}.rtol", nullable=True, minimum=0.0)
        if "bitwise_exact" in obj:
            self._check_bool(obj["bitwise_exact"], f"{path}.bitwise_exact")
        if "baseline_source" in obj:
            self._check_str(
                obj["baseline_source"],
                f"{path}.baseline_source",
                nullable=True,
                enum=_BASELINE_SOURCES,
            )
        if "rolling_window" in obj:
            self._check_int(
                obj["rolling_window"], f"{path}.rolling_window", nullable=True, minimum=1
            )
        if "stat_test" in obj:
            self._check_str(obj["stat_test"], f"{path}.stat_test", enum=_STAT_TESTS)
        if "alpha" in obj:
            self._check_number(
                obj["alpha"], f"{path}.alpha", exclusive_minimum=0.0, exclusive_maximum=1.0
            )
        if "min_samples" in obj:
            self._check_int(obj["min_samples"], f"{path}.min_samples", minimum=1)
        if "pct_tolerance" in obj:
            self._check_number(
                obj["pct_tolerance"], f"{path}.pct_tolerance", nullable=True, minimum=0.0
            )
        if "direction" in obj:
            self._check_str(obj["direction"], f"{path}.direction", enum=_DIRECTIONS)
        if "params" in obj:
            self._check_json_map(obj["params"], f"{path}.params")
        if "extensions" in obj:
            self._check_extensions(obj["extensions"], f"{path}.extensions")

    def validate_checkpoint_contract(self, data: Any, path: str) -> None:
        allowed = frozenset(
            {
                "checkpoint_dir_var",
                "attempt_var",
                "preempt_signal",
                "grace_period_sec",
                "resume_arg_template",
                "checkpoint_uri_template",
                "retention_policy",
            }
        )
        obj = self._check_obj(data, path, frozenset(), allowed)
        if obj is None:
            return
        for req_s in ("checkpoint_dir_var", "attempt_var", "preempt_signal"):
            if req_s in obj:
                self._check_str(obj[req_s], f"{path}.{req_s}")
        if "grace_period_sec" in obj:
            self._check_int(obj["grace_period_sec"], f"{path}.grace_period_sec", minimum=0)
        for opt_s in ("resume_arg_template", "checkpoint_uri_template"):
            if opt_s in obj:
                self._check_str(obj[opt_s], f"{path}.{opt_s}", nullable=True)
        if "retention_policy" in obj:
            self.validate_retention_policy(obj["retention_policy"], f"{path}.retention_policy")

    def validate_retry_policy(self, data: Any, path: str) -> None:
        allowed = frozenset(
            {
                "max_attempts",
                "retryable_faults",
                "non_retryable_faults",
                "walltime_chaining",
                "max_walltime_chains",
                "backoff_initial_sec",
                "backoff_multiplier",
                "backoff_max_sec",
                "jitter_ratio",
                "exclude_faulty_nodes",
                "fault_classifiers",
                "checkpoint_contract",
                "extensions",
            }
        )
        obj = self._check_obj(data, path, frozenset({"max_attempts"}), allowed)
        if obj is None:
            return
        if "max_attempts" in obj:
            self._check_int(obj["max_attempts"], f"{path}.max_attempts", minimum=1)
        retryable_set: set[str] = set()
        non_retryable_set: set[str] = set()
        if "retryable_faults" in obj:
            rf = obj["retryable_faults"]
            if not isinstance(rf, (list, tuple)):
                self.err(f"{path}.retryable_faults", "Expected array", "type_error")
            else:
                for idx, item in enumerate(rf):
                    self._check_str(item, f"{path}.retryable_faults[{idx}]", enum=_FAULT_CLASSES)
                    if isinstance(item, str):
                        retryable_set.add(item)
        if "non_retryable_faults" in obj:
            nrf = obj["non_retryable_faults"]
            if not isinstance(nrf, (list, tuple)):
                self.err(f"{path}.non_retryable_faults", "Expected array", "type_error")
            else:
                for idx, item in enumerate(nrf):
                    self._check_str(
                        item, f"{path}.non_retryable_faults[{idx}]", enum=_FAULT_CLASSES
                    )
                    if isinstance(item, str):
                        non_retryable_set.add(item)
        overlap = retryable_set & non_retryable_set
        if overlap:
            self.err(
                path,
                f"FaultClasses cannot be both retryable and non-retryable: {sorted(overlap)}",
                "semantic_error",
            )
        if "walltime_chaining" in obj:
            self._check_bool(obj["walltime_chaining"], f"{path}.walltime_chaining")
        if "max_walltime_chains" in obj:
            self._check_int(obj["max_walltime_chains"], f"{path}.max_walltime_chains", minimum=0)
        if "backoff_initial_sec" in obj:
            self._check_number(
                obj["backoff_initial_sec"], f"{path}.backoff_initial_sec", minimum=0.0
            )
        if "backoff_multiplier" in obj:
            self._check_number(
                obj["backoff_multiplier"], f"{path}.backoff_multiplier", minimum=1.0
            )
        if "backoff_max_sec" in obj:
            self._check_number(obj["backoff_max_sec"], f"{path}.backoff_max_sec", minimum=0.0)
        if "jitter_ratio" in obj:
            self._check_number(
                obj["jitter_ratio"], f"{path}.jitter_ratio", minimum=0.0, maximum=1.0
            )
        if "exclude_faulty_nodes" in obj:
            self._check_bool(obj["exclude_faulty_nodes"], f"{path}.exclude_faulty_nodes")
        if "fault_classifiers" in obj:
            self._check_str_list(obj["fault_classifiers"], f"{path}.fault_classifiers")
        if obj.get("checkpoint_contract") is not None:
            self.validate_checkpoint_contract(
                obj["checkpoint_contract"], f"{path}.checkpoint_contract"
            )
        if "extensions" in obj:
            self._check_extensions(obj["extensions"], f"{path}.extensions")

    def validate_provenance(self, data: Any, path: str) -> None:
        allowed = frozenset(
            {
                "schema_version",
                "campaign_id",
                "run_id",
                "attempt",
                "env_hash",
                "experiment_spec_hash",
                "hardware_snapshot",
                "lockfile_refs",
                "git_repo_url",
                "git_commit_sha",
                "git_dirty",
                "git_patch_artifact_id",
                "resolved_ir_artifact_id",
                "input_artifact_ids",
                "output_artifact_ids",
                "parent_run_ids",
                "decision_driver",
                "decision_metadata",
                "ro_crate_artifact_id",
                "ramble_version",
                "created_at_utc",
                "extensions",
            }
        )
        obj = self._check_obj(data, path, frozenset({"schema_version", "campaign_id"}), allowed)
        if obj is None:
            return
        if "schema_version" in obj:
            self._check_schema_version(obj["schema_version"], f"{path}.schema_version")
        if "campaign_id" in obj:
            self._check_str(obj["campaign_id"], f"{path}.campaign_id", pattern=CAMPAIGN_ID_RE)
        has_run_id = isinstance(obj.get("run_id"), str)
        if "run_id" in obj:
            self._check_str(obj["run_id"], f"{path}.run_id", nullable=True, pattern=RUN_ID_RE)
        if has_run_id:
            self._check_int(obj.get("attempt"), f"{path}.attempt", nullable=False, minimum=1)
            self._check_str(
                obj.get("env_hash"), f"{path}.env_hash", nullable=False, pattern=ENV_HASH_RE
            )
            self._check_str(
                obj.get("experiment_spec_hash"),
                f"{path}.experiment_spec_hash",
                nullable=False,
                pattern=ENV_HASH_RE,
            )
        else:
            if "attempt" in obj:
                self._check_int(obj["attempt"], f"{path}.attempt", nullable=True, minimum=1)
            if "env_hash" in obj:
                self._check_str(
                    obj["env_hash"], f"{path}.env_hash", nullable=True, pattern=ENV_HASH_RE
                )
            if "experiment_spec_hash" in obj:
                self._check_str(
                    obj["experiment_spec_hash"],
                    f"{path}.experiment_spec_hash",
                    nullable=True,
                    pattern=ENV_HASH_RE,
                )
        if obj.get("hardware_snapshot") is not None:
            self.validate_hardware(obj["hardware_snapshot"], f"{path}.hardware_snapshot")
        if "lockfile_refs" in obj:
            if not isinstance(obj["lockfile_refs"], (list, tuple)):
                self.err(f"{path}.lockfile_refs", "Expected array", "type_error")
            else:
                for idx, ref in enumerate(obj["lockfile_refs"]):
                    self.validate_artifact_ref(ref, f"{path}.lockfile_refs[{idx}]")
        for opt_s in (
            "git_repo_url",
            "git_commit_sha",
            "git_patch_artifact_id",
            "resolved_ir_artifact_id",
            "decision_driver",
            "ro_crate_artifact_id",
        ):
            if opt_s in obj:
                self._check_str(obj[opt_s], f"{path}.{opt_s}", nullable=True)
        if "git_dirty" in obj:
            self._check_bool(obj["git_dirty"], f"{path}.git_dirty")
        for list_field in ("input_artifact_ids", "output_artifact_ids"):
            if list_field in obj:
                self._check_str_list(obj[list_field], f"{path}.{list_field}")
        if "parent_run_ids" in obj:
            self._check_str_list(
                obj["parent_run_ids"], f"{path}.parent_run_ids", pattern=RUN_ID_RE
            )
        if "decision_metadata" in obj:
            self._check_json_map(obj["decision_metadata"], f"{path}.decision_metadata")
        if "ramble_version" in obj:
            self._check_str(obj["ramble_version"], f"{path}.ramble_version")
        if "created_at_utc" in obj:
            ts = obj["created_at_utc"]
            self._check_str(ts, f"{path}.created_at_utc", nullable=True)
            if isinstance(ts, str) and not _is_valid_datetime(ts):
                self.err(
                    f"{path}.created_at_utc",
                    f"Invalid ISO-8601 date-time string: {ts!r}",
                    "format_error",
                )
        if "extensions" in obj:
            self._check_extensions(obj["extensions"], f"{path}.extensions")

    def validate_v1_compat(self, data: Any, path: str) -> None:
        allowed = frozenset(
            {
                "source_format",
                "experiment_fqn",
                "workspace_relative_dir",
                "custom_template_path",
                "v1_phase_hooks",
                "v1_archive_patterns",
                "v1_upload_config",
                "benchpark_metadata",
            }
        )
        obj = self._check_obj(data, path, frozenset(), allowed)
        if obj is None:
            return
        if "source_format" in obj:
            self._check_str(obj["source_format"], f"{path}.source_format", enum=_SOURCE_FORMATS)
        for opt_s in ("experiment_fqn", "workspace_relative_dir", "custom_template_path"):
            if opt_s in obj:
                self._check_str(obj[opt_s], f"{path}.{opt_s}", nullable=True)
        for list_field in ("v1_phase_hooks", "v1_archive_patterns"):
            if list_field in obj:
                self._check_str_list(obj[list_field], f"{path}.{list_field}")
        for map_field in ("v1_upload_config", "benchpark_metadata"):
            if map_field in obj:
                self._check_json_map(obj[map_field], f"{path}.{map_field}")

    def validate_dependency_edge(self, data: Any, path: str) -> None:
        allowed = frozenset(
            {
                "upstream_run_id",
                "downstream_run_id",
                "condition",
                "artifact_bindings",
                "variable_bindings",
                "v1_chain_order",
            }
        )
        obj = self._check_obj(
            data, path, frozenset({"upstream_run_id", "downstream_run_id"}), allowed
        )
        if obj is None:
            return
        if "upstream_run_id" in obj:
            self._check_str(obj["upstream_run_id"], f"{path}.upstream_run_id", pattern=RUN_ID_RE)
        if "downstream_run_id" in obj:
            self._check_str(
                obj["downstream_run_id"], f"{path}.downstream_run_id", pattern=RUN_ID_RE
            )
        if isinstance(obj.get("upstream_run_id"), str) and obj.get("upstream_run_id") == obj.get(
            "downstream_run_id"
        ):
            self.err(path, "Self-loop dependency edge is forbidden", "semantic_error")
        if "condition" in obj:
            self._check_str(obj["condition"], f"{path}.condition", enum=_EDGE_CONDITIONS)
        if "artifact_bindings" in obj:
            self._check_str_map(obj["artifact_bindings"], f"{path}.artifact_bindings")
        if "variable_bindings" in obj:
            self._check_str_map(obj["variable_bindings"], f"{path}.variable_bindings")
        if "v1_chain_order" in obj:
            self._check_str(
                obj["v1_chain_order"],
                f"{path}.v1_chain_order",
                nullable=True,
                enum=_CHAIN_ORDERS,
            )

    def validate_policy(self, data: Any, path: str) -> None:
        allowed = frozenset(
            {
                "driver",
                "entry_point",
                "max_trials",
                "max_concurrency",
                "objective_metric",
                "objective_direction",
                "search_space",
                "early_stopping",
                "params",
            }
        )
        obj = self._check_obj(data, path, frozenset({"driver", "max_concurrency"}), allowed)
        if obj is None:
            return
        if "driver" in obj:
            self._check_str(obj["driver"], f"{path}.driver", min_length=1)
        if "entry_point" in obj:
            self._check_str(obj["entry_point"], f"{path}.entry_point", nullable=True)
        if "max_trials" in obj:
            self._check_int(obj["max_trials"], f"{path}.max_trials", nullable=True, minimum=1)
        if "max_concurrency" in obj:
            self._check_int(obj["max_concurrency"], f"{path}.max_concurrency", minimum=1)
        if "objective_metric" in obj:
            self._check_str(obj["objective_metric"], f"{path}.objective_metric", nullable=True)
        if "objective_direction" in obj:
            self._check_str(
                obj["objective_direction"],
                f"{path}.objective_direction",
                nullable=True,
                enum=_OBJ_DIRECTIONS,
            )
        for map_field in ("search_space", "early_stopping", "params"):
            if map_field in obj:
                self._check_json_map(obj[map_field], f"{path}.{map_field}")

    def validate_experiment_dict(self, data: Any, path: str) -> None:
        allowed = frozenset(
            {
                "schema_version",
                "campaign_id",
                "run_id",
                "name",
                "workload",
                "system",
                "environment",
                "env_hash",
                "resources",
                "params",
                "modifiers",
                "assertions",
                "retry_policy",
                "execution_plan",
                "parent_run_id",
                "stage_name",
                "repeat_index",
                "experiment_spec_hash",
                "tags",
                "v1_compat",
                "extensions",
            }
        )
        required = frozenset(
            {
                "schema_version",
                "campaign_id",
                "run_id",
                "name",
                "workload",
                "system",
                "environment",
                "env_hash",
            }
        )
        obj = self._check_obj(data, path, required, allowed)
        if obj is None:
            return
        if "schema_version" in obj:
            self._check_schema_version(obj["schema_version"], f"{path}.schema_version")
        if "campaign_id" in obj:
            self._check_str(obj["campaign_id"], f"{path}.campaign_id", pattern=CAMPAIGN_ID_RE)
        if "run_id" in obj:
            self._check_str(obj["run_id"], f"{path}.run_id", pattern=RUN_ID_RE)
        if "name" in obj:
            self._check_str(obj["name"], f"{path}.name", min_length=1)
        if "workload" in obj:
            self.validate_workload(obj["workload"], f"{path}.workload")
        if "system" in obj:
            self.validate_system_profile(obj["system"], f"{path}.system")
        if "environment" in obj:
            self.validate_environment_stack(obj["environment"], f"{path}.environment")
        if "env_hash" in obj:
            self._check_str(obj["env_hash"], f"{path}.env_hash", pattern=ENV_HASH_RE)
        if (
            isinstance(obj.get("environment"), Mapping)
            and isinstance(obj.get("env_hash"), str)
            and obj["env_hash"] != obj["environment"].get("env_hash")
        ):
            self.err(
                f"{path}.env_hash",
                "ExperimentIR.env_hash must match environment.env_hash",
                "semantic_error",
            )
        if "resources" in obj:
            self.validate_resources(obj["resources"], f"{path}.resources")
        if "params" in obj:
            self._check_json_map(obj["params"], f"{path}.params")
        if "modifiers" in obj:
            if not isinstance(obj["modifiers"], (list, tuple)):
                self.err(f"{path}.modifiers", "Expected array", "type_error")
            else:
                for idx, mod in enumerate(obj["modifiers"]):
                    self.validate_modifier(mod, f"{path}.modifiers[{idx}]")
        if "assertions" in obj:
            if not isinstance(obj["assertions"], (list, tuple)):
                self.err(f"{path}.assertions", "Expected array", "type_error")
            else:
                for idx, assertion in enumerate(obj["assertions"]):
                    self.validate_assertion(assertion, f"{path}.assertions[{idx}]")
        if "retry_policy" in obj:
            self.validate_retry_policy(obj["retry_policy"], f"{path}.retry_policy")
        if obj.get("execution_plan") is not None:
            self.validate_execution_plan(obj["execution_plan"], f"{path}.execution_plan")
            if (
                isinstance(obj["execution_plan"], Mapping)
                and isinstance(obj.get("run_id"), str)
                and obj["execution_plan"].get("run_id") != obj["run_id"]
            ):
                self.err(
                    f"{path}.execution_plan.run_id",
                    "ExecutionPlanIR.run_id must match ExperimentIR.run_id",
                    "semantic_error",
                )
        if "parent_run_id" in obj:
            self._check_str(
                obj["parent_run_id"], f"{path}.parent_run_id", nullable=True, pattern=RUN_ID_RE
            )
        if "stage_name" in obj:
            self._check_str(obj["stage_name"], f"{path}.stage_name", nullable=True)
        if "repeat_index" in obj:
            self._check_int(obj["repeat_index"], f"{path}.repeat_index", minimum=0)
        if "experiment_spec_hash" in obj:
            self._check_str(
                obj["experiment_spec_hash"],
                f"{path}.experiment_spec_hash",
                nullable=True,
                pattern=ENV_HASH_RE,
            )
        if "tags" in obj:
            self._check_str_map(obj["tags"], f"{path}.tags")
        if obj.get("v1_compat") is not None:
            self.validate_v1_compat(obj["v1_compat"], f"{path}.v1_compat")
        if "extensions" in obj:
            self._check_extensions(obj["extensions"], f"{path}.extensions")

    def validate_campaign_dict(self, data: Any, path: str) -> None:
        allowed = frozenset(
            {
                "schema_version",
                "campaign_id",
                "name",
                "mode",
                "state_store_uri",
                "materialize",
                "systems",
                "shared_environments",
                "shared_inputs",
                "experiments",
                "dependency_edges",
                "policy",
                "campaign_assertions",
                "default_retry_policy",
                "global_modifiers",
                "provenance",
                "ir_hash",
                "created_at_utc",
                "tags",
                "v1_compat",
                "extensions",
            }
        )
        required = frozenset(
            {
                "schema_version",
                "campaign_id",
                "name",
                "mode",
                "state_store_uri",
                "materialize",
            }
        )
        obj = self._check_obj(data, path, required, allowed)
        if obj is None:
            return
        if "schema_version" in obj:
            self._check_schema_version(obj["schema_version"], f"{path}.schema_version")
        if "campaign_id" in obj:
            self._check_str(obj["campaign_id"], f"{path}.campaign_id", pattern=CAMPAIGN_ID_RE)
        if "name" in obj:
            self._check_str(obj["name"], f"{path}.name", min_length=1)
        if "mode" in obj:
            self._check_str(obj["mode"], f"{path}.mode", enum=_CAMPAIGN_MODES)
        if "state_store_uri" in obj:
            self._check_str(obj["state_store_uri"], f"{path}.state_store_uri", min_length=1)
        if "materialize" in obj:
            self._check_str(obj["materialize"], f"{path}.materialize", enum=_MATERIALIZE_MODES)
        if obj.get("mode") == CampaignMode.POLICY.value and obj.get("policy") is None:
            self.err(
                f"{path}.policy",
                "CampaignIR with mode='policy' requires a PolicySpecIR",
                "semantic_error",
            )
        if "systems" in obj:
            if not isinstance(obj["systems"], Mapping):
                self.err(f"{path}.systems", "Expected object", "type_error")
            else:
                for k, v in obj["systems"].items():
                    self.validate_system_profile(v, f"{path}.systems.{k}")
        if "shared_environments" in obj:
            if not isinstance(obj["shared_environments"], Mapping):
                self.err(f"{path}.shared_environments", "Expected object", "type_error")
            else:
                for k, v in obj["shared_environments"].items():
                    self.validate_environment_stack(v, f"{path}.shared_environments.{k}")
        if "shared_inputs" in obj:
            if not isinstance(obj["shared_inputs"], (list, tuple)):
                self.err(f"{path}.shared_inputs", "Expected array", "type_error")
            else:
                for idx, inp in enumerate(obj["shared_inputs"]):
                    self.validate_artifact_ref(inp, f"{path}.shared_inputs[{idx}]")
        run_ids: set[str] = set()
        if "experiments" in obj:
            if not isinstance(obj["experiments"], (list, tuple)):
                self.err(f"{path}.experiments", "Expected array", "type_error")
            else:
                camp_id = obj.get("campaign_id")
                for idx, exp in enumerate(obj["experiments"]):
                    exp_path = f"{path}.experiments[{idx}]"
                    self.validate_experiment_dict(exp, exp_path)
                    if isinstance(exp, Mapping):
                        rid = exp.get("run_id")
                        if isinstance(rid, str):
                            if rid in run_ids:
                                self.err(
                                    f"{exp_path}.run_id",
                                    f"Duplicate run_id {rid!r} within campaign",
                                    "duplicate_run_id",
                                )
                            run_ids.add(rid)
                        if isinstance(camp_id, str) and exp.get("campaign_id") != camp_id:
                            self.err(
                                f"{exp_path}.campaign_id",
                                "ExperimentIR.campaign_id must match CampaignIR.campaign_id",
                                "semantic_error",
                            )
        if "dependency_edges" in obj:
            if not isinstance(obj["dependency_edges"], (list, tuple)):
                self.err(f"{path}.dependency_edges", "Expected array", "type_error")
            else:
                adj: dict[str, list[str]] = {}
                for idx, edge in enumerate(obj["dependency_edges"]):
                    edge_path = f"{path}.dependency_edges[{idx}]"
                    self.validate_dependency_edge(edge, edge_path)
                    if isinstance(edge, Mapping):
                        u = edge.get("upstream_run_id")
                        d = edge.get("downstream_run_id")
                        if isinstance(u, str) and isinstance(d, str):
                            if run_ids and u not in run_ids:
                                self.err(
                                    f"{edge_path}.upstream_run_id",
                                    f"Unknown upstream_run_id {u!r}",
                                    "dangling_edge",
                                )
                            if run_ids and d not in run_ids:
                                self.err(
                                    f"{edge_path}.downstream_run_id",
                                    f"Unknown downstream_run_id {d!r}",
                                    "dangling_edge",
                                )
                            adj.setdefault(u, []).append(d)
                if _has_cycle(adj):
                    self.err(
                        f"{path}.dependency_edges",
                        "Dependency graph contains a cycle",
                        "dag_cycle",
                    )
        if obj.get("policy") is not None:
            self.validate_policy(obj["policy"], f"{path}.policy")
        if "campaign_assertions" in obj:
            if not isinstance(obj["campaign_assertions"], (list, tuple)):
                self.err(f"{path}.campaign_assertions", "Expected array", "type_error")
            else:
                for idx, assertion in enumerate(obj["campaign_assertions"]):
                    a_path = f"{path}.campaign_assertions[{idx}]"
                    self.validate_assertion(assertion, a_path)
                    if isinstance(assertion, Mapping) and assertion.get("scope") != "campaign":
                        self.err(
                            f"{a_path}.scope",
                            "Campaign assertions must have scope='campaign'",
                            "semantic_error",
                        )
        if "default_retry_policy" in obj:
            self.validate_retry_policy(obj["default_retry_policy"], f"{path}.default_retry_policy")
        if "global_modifiers" in obj:
            if not isinstance(obj["global_modifiers"], (list, tuple)):
                self.err(f"{path}.global_modifiers", "Expected array", "type_error")
            else:
                for idx, mod in enumerate(obj["global_modifiers"]):
                    self.validate_modifier(mod, f"{path}.global_modifiers[{idx}]")
        if obj.get("provenance") is not None:
            self.validate_provenance(obj["provenance"], f"{path}.provenance")
        if "ir_hash" in obj:
            self._check_str(obj["ir_hash"], f"{path}.ir_hash", nullable=True, pattern=ENV_HASH_RE)
        if "created_at_utc" in obj:
            ts = obj["created_at_utc"]
            self._check_str(ts, f"{path}.created_at_utc", nullable=True)
            if isinstance(ts, str) and not _is_valid_datetime(ts):
                self.err(
                    f"{path}.created_at_utc",
                    f"Invalid ISO-8601 date-time string: {ts!r}",
                    "format_error",
                )
        if "tags" in obj:
            self._check_str_map(obj["tags"], f"{path}.tags")
        if obj.get("v1_compat") is not None:
            self.validate_v1_compat(obj["v1_compat"], f"{path}.v1_compat")
        if "extensions" in obj:
            self._check_extensions(obj["extensions"], f"{path}.extensions")


def _has_cycle(adj: Mapping[str, Sequence[str]]) -> bool:
    """Detect directed cycles using standard 3-color DFS."""
    white, gray, black = 0, 1, 2
    color: dict[str, int] = {}
    for start in adj:
        if color.get(start, white) != white:
            continue
        stack: list[tuple[str, int]] = [(start, 0)]
        color[start] = gray
        while stack:
            node, idx = stack[-1]
            neighbors = adj.get(node, ())
            if idx < len(neighbors):
                stack[-1] = (node, idx + 1)
                nxt = neighbors[idx]
                nxt_color = color.get(nxt, white)
                if nxt_color == gray:
                    return True
                if nxt_color == white:
                    color[nxt] = gray
                    stack.append((nxt, 0))
            else:
                color[node] = black
                stack.pop()
    return False


def _detect_root_kind(data: Mapping[str, Any]) -> str:
    has_campaign_markers = any(k in data for k in ("mode", "state_store_uri", "materialize"))
    has_exp_markers = any(k in data for k in ("run_id", "workload", "environment", "env_hash"))
    if has_campaign_markers and not has_exp_markers:
        return "campaign"
    if has_exp_markers and not has_campaign_markers:
        return "experiment"
    return "unknown"


def validate_dict(
    data: Mapping[str, Any],
    *,
    mode: ValidationMode = ValidationMode.STRICT,
    expected_kind: str | None = None,
) -> list[ValidationIssue]:
    """Validate a raw dict representing either a CampaignIR or ExperimentIR."""
    validator = _Validator(mode=mode)
    if not isinstance(data, Mapping):
        validator.err("$", f"Expected top-level object, got {type(data).__name__}", "type_error")
        return validator.issues
    kind = expected_kind or _detect_root_kind(data)
    if kind == "campaign":
        validator.validate_campaign_dict(data, "$")
    elif kind == "experiment":
        validator.validate_experiment_dict(data, "$")
    else:
        validator.err(
            "$",
            "Document does not unambiguously match CampaignIR or ExperimentIR",
            "schema_dispatch_error",
        )
    return validator.issues


def validate_experiment(
    experiment: ExperimentIR | Mapping[str, Any],
    *,
    mode: ValidationMode = ValidationMode.STRICT,
) -> ExperimentIR:
    """Validate an ExperimentIR instance or dict; raise IRValidationError on any violation."""
    if isinstance(experiment, ExperimentIR):
        issues = validate_dict(experiment.to_dict(), mode=mode, expected_kind="experiment")
        if issues:
            raise IRValidationError(issues)
        return experiment
    issues = validate_dict(experiment, mode=mode, expected_kind="experiment")
    if issues:
        raise IRValidationError(issues)
    return ExperimentIR.from_dict(experiment, mode=mode)


def validate_campaign(
    campaign: CampaignIR | Mapping[str, Any],
    *,
    mode: ValidationMode = ValidationMode.STRICT,
) -> CampaignIR:
    """Validate a CampaignIR instance or dict; raise IRValidationError on any violation."""
    if isinstance(campaign, CampaignIR):
        issues = validate_dict(campaign.to_dict(), mode=mode, expected_kind="campaign")
        if issues:
            raise IRValidationError(issues)
        return campaign
    issues = validate_dict(campaign, mode=mode, expected_kind="campaign")
    if issues:
        raise IRValidationError(issues)
    return CampaignIR.from_dict(campaign, mode=mode)


def validate_ir(
    obj: CampaignIR | ExperimentIR | Mapping[str, Any],
    *,
    mode: ValidationMode = ValidationMode.STRICT,
) -> CampaignIR | ExperimentIR:
    """Validate either a CampaignIR or ExperimentIR (dataclass or raw JSON dict)."""
    if isinstance(obj, CampaignIR):
        return validate_campaign(obj, mode=mode)
    if isinstance(obj, ExperimentIR):
        return validate_experiment(obj, mode=mode)
    if not isinstance(obj, Mapping):
        raise IRValidationError(
            [
                ValidationIssue(
                    "$",
                    f"Expected CampaignIR, ExperimentIR, or dict, got {type(obj).__name__}",
                    "type_error",
                )
            ]
        )
    kind = _detect_root_kind(obj)
    if kind == "campaign":
        return validate_campaign(obj, mode=mode)
    if kind == "experiment":
        return validate_experiment(obj, mode=mode)
    raise IRValidationError(
        [
            ValidationIssue(
                "$",
                "Document does not unambiguously match CampaignIR or ExperimentIR",
                "schema_dispatch_error",
            )
        ]
    )
