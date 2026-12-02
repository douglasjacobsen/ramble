# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Canonical IR immutable dataclasses (12 canonical types + 14 supporting value objects).

Hard ADR-15 rule: stdlib-only imports. Zero third-party dependencies.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, TypeVar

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
from ramble.ir.types import (
    IR_SCHEMA_VERSION,
    FrozenMap,
    JSONValue,
    check_finite_float,
    freeze_extensions,
    freeze_value,
    unfreeze_value,
)

_E = TypeVar("_E")


def _check_int(value: Any, field_name: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field_name} must be an integer, got {type(value).__name__}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{field_name} must be >= {minimum}, got {value}")
    return value


def _check_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field_name} must be a non-empty string, got {value!r}")
    return value


def _freeze_str_map(data: Mapping[str, str] | None, field_name: str) -> FrozenMap[str, str]:
    if not data:
        return FrozenMap()
    if not isinstance(data, Mapping):
        raise TypeError(f"{field_name} must be a mapping, got {type(data).__name__}")
    checked: dict[str, str] = {}
    for k, v in data.items():
        if not isinstance(k, str) or not isinstance(v, str):
            raise TypeError(f"{field_name} entries must be str->str, got {k!r}: {v!r}")
        checked[k] = v
    return FrozenMap(checked)


def _freeze_str_tuple(values: Any, field_name: str) -> tuple[str, ...]:
    items = tuple(values)
    for item in items:
        if not isinstance(item, str):
            raise TypeError(f"{field_name} elements must be str, got {type(item).__name__}")
    return items


def _unknown_bucket_from_version(schema_version: str | None) -> str:
    if schema_version and SEMVER_RE.match(schema_version):
        parts = schema_version.split(".", 2)
        return f"__unknown_{parts[0]}_{parts[1]}__"
    return "__unknown__"


def _prepare_dict(
    data: Mapping[str, Any],
    allowed_fields: frozenset[str],
    required_fields: frozenset[str],
    *,
    type_name: str,
    mode: ValidationMode = ValidationMode.STRICT,
    unknown_bucket: str | None = None,
    has_extensions: bool = False,
) -> dict[str, Any]:
    if not isinstance(data, Mapping):
        raise TypeError(f"{type_name}.from_dict expected mapping, got {type(data).__name__}")
    missing = [k for k in sorted(required_fields) if k not in data]
    if missing:
        raise ValueError(f"{type_name} missing required fields: {', '.join(missing)}")

    known: dict[str, Any] = {}
    unknown: dict[str, Any] = {}
    for k, v in data.items():
        if k in allowed_fields:
            known[k] = v
        else:
            unknown[k] = v

    if unknown:
        if mode == ValidationMode.STRICT:
            keys_str = ", ".join(sorted(unknown.keys()))
            raise ValueError(f"{type_name} has unknown fields in STRICT mode: {keys_str}")
        if has_extensions:
            bucket = unknown_bucket or _unknown_bucket_from_version(
                data.get("schema_version") if isinstance(data.get("schema_version"), str) else None
            )
            ext_raw = known.get("extensions")
            merged_ext: dict[str, Any] = dict(ext_raw) if isinstance(ext_raw, Mapping) else {}
            existing_bucket = merged_ext.get(bucket)
            bucket_map: dict[str, Any] = (
                dict(existing_bucket) if isinstance(existing_bucket, Mapping) else {}
            )
            bucket_map.update(unknown)
            merged_ext[bucket] = bucket_map
            known["extensions"] = merged_ext

    return known


# ---------------------------------------------------------------------------
# Supporting Value Objects (14)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RetentionPolicyIR:
    """Composable declarative retention policy for checkpoints and artifacts (ADR-12, RFC 002)."""

    keep_latest: int | None = None
    keep_best_k: int | None = None
    metric_name: str | None = None
    metric_mode: Literal["min", "max"] | None = None
    prune_on_success: bool = False
    min_age_sec: float = 120.0
    protect_dag_referenced: bool = True
    managed_root_prefixes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.keep_latest is not None:
            _check_int(self.keep_latest, "RetentionPolicyIR.keep_latest", minimum=1)
        if self.keep_best_k is not None:
            _check_int(self.keep_best_k, "RetentionPolicyIR.keep_best_k", minimum=1)
            if not self.metric_name or self.metric_mode not in ("min", "max"):
                raise ValueError(
                    "keep_best_k requires keep_best_k >= 1, metric_name, and metric_mode"
                )
        elif self.metric_mode is not None and self.metric_mode not in ("min", "max"):
            raise ValueError(f"Invalid metric_mode: {self.metric_mode!r}")
        min_age = check_finite_float(self.min_age_sec, "RetentionPolicyIR.min_age_sec")
        if min_age < 0.0:
            raise ValueError("RetentionPolicyIR.min_age_sec must be >= 0")
        object.__setattr__(self, "min_age_sec", min_age)
        object.__setattr__(
            self,
            "managed_root_prefixes",
            _freeze_str_tuple(
                self.managed_root_prefixes, "RetentionPolicyIR.managed_root_prefixes"
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "keep_latest": self.keep_latest,
            "keep_best_k": self.keep_best_k,
            "metric_name": self.metric_name,
            "metric_mode": self.metric_mode,
            "prune_on_success": self.prune_on_success,
            "min_age_sec": self.min_age_sec,
            "protect_dag_referenced": self.protect_dag_referenced,
            "managed_root_prefixes": list(self.managed_root_prefixes),
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        mode: ValidationMode = ValidationMode.STRICT,
        unknown_bucket: str | None = None,
    ) -> RetentionPolicyIR:
        fields_set = frozenset(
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
        known = _prepare_dict(
            data,
            fields_set,
            frozenset(),
            type_name="RetentionPolicyIR",
            mode=mode,
            unknown_bucket=unknown_bucket,
        )
        return cls(**known)


@dataclass(frozen=True, slots=True)
class ResourceRequestIR:
    """Typed compute resource request normalized across HPC schedulers and Kubernetes."""

    nodes: int = 1
    ranks_per_node: int = 1
    total_ranks: int | None = None
    cpus_per_rank: int = 1
    gpus_per_node: int = 0
    gpu_type: str | None = None
    memory_gb_per_node: float | None = None
    walltime_sec: int | None = None
    partition_or_queue: str | None = None
    account_or_project: str | None = None
    exclusive_nodes: bool = True
    spot_or_preemptible: bool = False
    extra: Mapping[str, JSONValue] = field(default_factory=FrozenMap)

    def __post_init__(self) -> None:
        _check_int(self.nodes, "ResourceRequestIR.nodes", minimum=1)
        _check_int(self.ranks_per_node, "ResourceRequestIR.ranks_per_node", minimum=1)
        _check_int(self.cpus_per_rank, "ResourceRequestIR.cpus_per_rank", minimum=1)
        _check_int(self.gpus_per_node, "ResourceRequestIR.gpus_per_node", minimum=0)
        if self.total_ranks is not None:
            _check_int(self.total_ranks, "ResourceRequestIR.total_ranks", minimum=1)
        if self.memory_gb_per_node is not None:
            mem = check_finite_float(
                self.memory_gb_per_node, "ResourceRequestIR.memory_gb_per_node"
            )
            if mem <= 0.0:
                raise ValueError("ResourceRequestIR.memory_gb_per_node must be > 0")
            object.__setattr__(self, "memory_gb_per_node", mem)
        if self.walltime_sec is not None:
            _check_int(self.walltime_sec, "ResourceRequestIR.walltime_sec", minimum=1)
        object.__setattr__(self, "extra", FrozenMap(self.extra))

    def to_dict(self) -> dict[str, Any]:
        return {
            "nodes": self.nodes,
            "ranks_per_node": self.ranks_per_node,
            "total_ranks": self.total_ranks,
            "cpus_per_rank": self.cpus_per_rank,
            "gpus_per_node": self.gpus_per_node,
            "gpu_type": self.gpu_type,
            "memory_gb_per_node": self.memory_gb_per_node,
            "walltime_sec": self.walltime_sec,
            "partition_or_queue": self.partition_or_queue,
            "account_or_project": self.account_or_project,
            "exclusive_nodes": self.exclusive_nodes,
            "spot_or_preemptible": self.spot_or_preemptible,
            "extra": unfreeze_value(self.extra),
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        mode: ValidationMode = ValidationMode.STRICT,
        unknown_bucket: str | None = None,
    ) -> ResourceRequestIR:
        fields_set = frozenset(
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
        known = _prepare_dict(
            data,
            fields_set,
            frozenset(),
            type_name="ResourceRequestIR",
            mode=mode,
            unknown_bucket=unknown_bucket,
        )
        return cls(**known)


@dataclass(frozen=True, slots=True)
class ExecutableIR:
    """A single structured command step within a WorkloadIR."""

    name: str
    argv: tuple[str, ...] = ()
    shell_template: str | None = None
    use_mpi: bool = False
    redirect: str | None = None
    output_capture: Literal["redirect", "tee", "none"] = "redirect"
    working_subdir: str | None = None
    env_vars: Mapping[str, str] = field(default_factory=FrozenMap)

    def __post_init__(self) -> None:
        _check_non_empty_str(self.name, "ExecutableIR.name")
        argv_t = _freeze_str_tuple(self.argv, "ExecutableIR.argv")
        if not argv_t and not self.shell_template:
            raise ValueError(f"ExecutableIR {self.name!r} requires argv or shell_template")
        if self.output_capture not in ("redirect", "tee", "none"):
            raise ValueError(f"Invalid ExecutableIR.output_capture: {self.output_capture!r}")
        object.__setattr__(self, "argv", argv_t)
        object.__setattr__(
            self, "env_vars", _freeze_str_map(self.env_vars, "ExecutableIR.env_vars")
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "argv": list(self.argv),
            "shell_template": self.shell_template,
            "use_mpi": self.use_mpi,
            "redirect": self.redirect,
            "output_capture": self.output_capture,
            "working_subdir": self.working_subdir,
            "env_vars": unfreeze_value(self.env_vars),
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        mode: ValidationMode = ValidationMode.STRICT,
        unknown_bucket: str | None = None,
    ) -> ExecutableIR:
        fields_set = frozenset(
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
        known = _prepare_dict(
            data,
            fields_set,
            frozenset({"name"}),
            type_name="ExecutableIR",
            mode=mode,
            unknown_bucket=unknown_bucket,
        )
        return cls(**known)


@dataclass(frozen=True, slots=True)
class MetricExtractorIR:
    """Unified FOM / structured metric extraction rule (v1 regex + v2 parsers/bridges)."""

    name: str
    source: Literal["regex", "parser", "sdk", "profiler"] = "regex"
    context: Literal["fom", "train", "eval", "hw"] = "fom"
    pattern: str | None = None
    group_name: str | None = None
    unit: str = ""
    log_file: str = "{log_file}"
    fom_context_name: str | None = None
    fom_context_regex: str | None = None
    fom_type: str = "MEASURE"
    higher_is_better: bool | None = None
    parser_ref: str | None = None
    params: Mapping[str, JSONValue] = field(default_factory=FrozenMap)

    def __post_init__(self) -> None:
        _check_non_empty_str(self.name, "MetricExtractorIR.name")
        if self.source not in ("regex", "parser", "sdk", "profiler"):
            raise ValueError(f"Invalid MetricExtractorIR.source: {self.source!r}")
        if self.context not in ("fom", "train", "eval", "hw"):
            raise ValueError(f"Invalid MetricExtractorIR.context: {self.context!r}")
        object.__setattr__(self, "params", FrozenMap(self.params))

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "source": self.source,
            "context": self.context,
            "pattern": self.pattern,
            "group_name": self.group_name,
            "unit": self.unit,
            "log_file": self.log_file,
            "fom_context_name": self.fom_context_name,
            "fom_context_regex": self.fom_context_regex,
            "fom_type": self.fom_type,
            "higher_is_better": self.higher_is_better,
            "parser_ref": self.parser_ref,
            "params": unfreeze_value(self.params),
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        mode: ValidationMode = ValidationMode.STRICT,
        unknown_bucket: str | None = None,
    ) -> MetricExtractorIR:
        fields_set = frozenset(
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
        known = _prepare_dict(
            data,
            fields_set,
            frozenset({"name", "source", "context"}),
            type_name="MetricExtractorIR",
            mode=mode,
            unknown_bucket=unknown_bucket,
        )
        return cls(**known)


@dataclass(frozen=True, slots=True)
class HardwareTopologyIR:
    """Normalized cluster/node hardware and interconnect descriptor."""

    arch: str = "x86_64"
    os_family: str = "linux"
    total_nodes: int | None = None
    cpu_model: str | None = None
    cores_per_node: int | None = None
    memory_gb_per_node: float | None = None
    gpu_vendor: str | None = None
    gpu_model: str | None = None
    gpus_per_node: int = 0
    peak_tflops: Mapping[str, float] = field(default_factory=FrozenMap)
    interconnect: str | None = None
    driver_version: str | None = None
    firmware_info: Mapping[str, str] = field(default_factory=FrozenMap)

    def __post_init__(self) -> None:
        if self.total_nodes is not None:
            _check_int(self.total_nodes, "HardwareTopologyIR.total_nodes", minimum=1)
        if self.cores_per_node is not None:
            _check_int(self.cores_per_node, "HardwareTopologyIR.cores_per_node", minimum=1)
        if self.memory_gb_per_node is not None:
            mem = check_finite_float(
                self.memory_gb_per_node, "HardwareTopologyIR.memory_gb_per_node"
            )
            if mem <= 0.0:
                raise ValueError("HardwareTopologyIR.memory_gb_per_node must be > 0")
            object.__setattr__(self, "memory_gb_per_node", mem)
        _check_int(self.gpus_per_node, "HardwareTopologyIR.gpus_per_node", minimum=0)
        peak_checked: dict[str, float] = {}
        for dtype_key, tflops in self.peak_tflops.items():
            val = check_finite_float(tflops, f"HardwareTopologyIR.peak_tflops[{dtype_key!r}]")
            if val <= 0.0:
                raise ValueError(
                    f"HardwareTopologyIR.peak_tflops[{dtype_key!r}] must be > 0, got {val}"
                )
            peak_checked[str(dtype_key)] = val
        object.__setattr__(self, "peak_tflops", FrozenMap(peak_checked))
        object.__setattr__(
            self,
            "firmware_info",
            _freeze_str_map(self.firmware_info, "HardwareTopologyIR.firmware_info"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "arch": self.arch,
            "os_family": self.os_family,
            "total_nodes": self.total_nodes,
            "cpu_model": self.cpu_model,
            "cores_per_node": self.cores_per_node,
            "memory_gb_per_node": self.memory_gb_per_node,
            "gpu_vendor": self.gpu_vendor,
            "gpu_model": self.gpu_model,
            "gpus_per_node": self.gpus_per_node,
            "peak_tflops": unfreeze_value(self.peak_tflops),
            "interconnect": self.interconnect,
            "driver_version": self.driver_version,
            "firmware_info": unfreeze_value(self.firmware_info),
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        mode: ValidationMode = ValidationMode.STRICT,
        unknown_bucket: str | None = None,
    ) -> HardwareTopologyIR:
        fields_set = frozenset(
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
        known = _prepare_dict(
            data,
            fields_set,
            frozenset(),
            type_name="HardwareTopologyIR",
            mode=mode,
            unknown_bucket=unknown_bucket,
        )
        return cls(**known)


@dataclass(frozen=True, slots=True)
class MountSpecIR:
    """Typed bind mount passed through LayerContext and ExecutionPlanIR (ADR-08)."""

    source: str
    target: str
    read_only: bool = False
    kind: Literal["bind", "tmpfs", "volume", "pvc"] = "bind"

    def __post_init__(self) -> None:
        _check_non_empty_str(self.source, "MountSpecIR.source")
        _check_non_empty_str(self.target, "MountSpecIR.target")
        if self.kind not in ("bind", "tmpfs", "volume", "pvc"):
            raise ValueError(f"Invalid MountSpecIR.kind: {self.kind!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "target": self.target,
            "read_only": self.read_only,
            "kind": self.kind,
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        mode: ValidationMode = ValidationMode.STRICT,
        unknown_bucket: str | None = None,
    ) -> MountSpecIR:
        fields_set = frozenset({"source", "target", "read_only", "kind"})
        known = _prepare_dict(
            data,
            fields_set,
            frozenset({"source", "target"}),
            type_name="MountSpecIR",
            mode=mode,
            unknown_bucket=unknown_bucket,
        )
        return cls(**known)


@dataclass(frozen=True, slots=True)
class ScopeCommandIR:
    """Structured command entry for allocation_setup or epilogue scopes (ADR-09)."""

    name: str
    owner: str
    priority: int = 50
    argv: tuple[str, ...] = ()
    shell: str | None = None
    run_on: Literal["head_node", "all_nodes"] = "head_node"
    ignore_errors: bool = False
    timeout_sec: int | None = None
    env_vars: Mapping[str, str] = field(default_factory=FrozenMap)

    def __post_init__(self) -> None:
        _check_non_empty_str(self.name, "ScopeCommandIR.name")
        _check_non_empty_str(self.owner, "ScopeCommandIR.owner")
        _check_int(self.priority, "ScopeCommandIR.priority")
        argv_t = _freeze_str_tuple(self.argv, "ScopeCommandIR.argv")
        if not argv_t and not self.shell:
            raise ValueError(f"ScopeCommandIR {self.name!r} requires argv or shell")
        if self.run_on not in ("head_node", "all_nodes"):
            raise ValueError(f"Invalid ScopeCommandIR.run_on: {self.run_on!r}")
        if self.timeout_sec is not None:
            _check_int(self.timeout_sec, "ScopeCommandIR.timeout_sec", minimum=1)
        object.__setattr__(self, "argv", argv_t)
        object.__setattr__(
            self, "env_vars", _freeze_str_map(self.env_vars, "ScopeCommandIR.env_vars")
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "owner": self.owner,
            "priority": self.priority,
            "argv": list(self.argv),
            "shell": self.shell,
            "run_on": self.run_on,
            "ignore_errors": self.ignore_errors,
            "timeout_sec": self.timeout_sec,
            "env_vars": unfreeze_value(self.env_vars),
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        mode: ValidationMode = ValidationMode.STRICT,
        unknown_bucket: str | None = None,
    ) -> ScopeCommandIR:
        fields_set = frozenset(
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
        known = _prepare_dict(
            data,
            fields_set,
            frozenset({"name", "owner"}),
            type_name="ScopeCommandIR",
            mode=mode,
            unknown_bucket=unknown_bucket,
        )
        return cls(**known)


@dataclass(frozen=True, slots=True)
class SidecarSpecIR:
    """Managed per-node background sidecar (DCGM, OTel, turbostat, SmartSim) (ADR-09)."""

    name: str
    owner: str
    argv: tuple[str, ...] = ()
    shell: str | None = None
    image: str | None = None
    env_vars: Mapping[str, str] = field(default_factory=FrozenMap)
    readiness_probe: str | None = None
    shutdown_signal: str = "SIGTERM"
    shutdown_grace_sec: int = 15
    mounts: tuple[MountSpecIR, ...] = ()

    def __post_init__(self) -> None:
        _check_non_empty_str(self.name, "SidecarSpecIR.name")
        _check_non_empty_str(self.owner, "SidecarSpecIR.owner")
        _check_int(self.shutdown_grace_sec, "SidecarSpecIR.shutdown_grace_sec", minimum=0)
        object.__setattr__(self, "argv", _freeze_str_tuple(self.argv, "SidecarSpecIR.argv"))
        object.__setattr__(
            self, "env_vars", _freeze_str_map(self.env_vars, "SidecarSpecIR.env_vars")
        )
        object.__setattr__(self, "mounts", tuple(self.mounts))

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "owner": self.owner,
            "argv": list(self.argv),
            "shell": self.shell,
            "image": self.image,
            "env_vars": unfreeze_value(self.env_vars),
            "readiness_probe": self.readiness_probe,
            "shutdown_signal": self.shutdown_signal,
            "shutdown_grace_sec": self.shutdown_grace_sec,
            "mounts": [m.to_dict() for m in self.mounts],
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        mode: ValidationMode = ValidationMode.STRICT,
        unknown_bucket: str | None = None,
    ) -> SidecarSpecIR:
        fields_set = frozenset(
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
        known = _prepare_dict(
            data,
            fields_set,
            frozenset({"name", "owner"}),
            type_name="SidecarSpecIR",
            mode=mode,
            unknown_bucket=unknown_bucket,
        )
        if "mounts" in known:
            known["mounts"] = tuple(
                (
                    m
                    if isinstance(m, MountSpecIR)
                    else MountSpecIR.from_dict(m, mode=mode, unknown_bucket=unknown_bucket)
                )
                for m in known["mounts"]
            )
        return cls(**known)


@dataclass(frozen=True, slots=True)
class OuterLauncherIR:
    """Scheduler, gang-scheduling, container, and fabric launcher specification (ADR-09)."""

    backend: str
    scheduler_directives: Mapping[str, JSONValue] = field(default_factory=FrozenMap)
    launcher_binary: str | None = None
    launcher_flags: tuple[str, ...] = ()
    container_image: str | None = None
    container_runtime: str | None = None
    mounts: tuple[MountSpecIR, ...] = ()
    excluded_nodes: tuple[str, ...] = ()
    k8s_kind: str | None = None
    k8s_local_queue: str | None = None

    def __post_init__(self) -> None:
        _check_non_empty_str(self.backend, "OuterLauncherIR.backend")
        object.__setattr__(self, "scheduler_directives", FrozenMap(self.scheduler_directives))
        object.__setattr__(
            self,
            "launcher_flags",
            _freeze_str_tuple(self.launcher_flags, "OuterLauncherIR.launcher_flags"),
        )
        object.__setattr__(self, "mounts", tuple(self.mounts))
        object.__setattr__(
            self,
            "excluded_nodes",
            _freeze_str_tuple(self.excluded_nodes, "OuterLauncherIR.excluded_nodes"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "scheduler_directives": unfreeze_value(self.scheduler_directives),
            "launcher_binary": self.launcher_binary,
            "launcher_flags": list(self.launcher_flags),
            "container_image": self.container_image,
            "container_runtime": self.container_runtime,
            "mounts": [m.to_dict() for m in self.mounts],
            "excluded_nodes": list(self.excluded_nodes),
            "k8s_kind": self.k8s_kind,
            "k8s_local_queue": self.k8s_local_queue,
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        mode: ValidationMode = ValidationMode.STRICT,
        unknown_bucket: str | None = None,
    ) -> OuterLauncherIR:
        fields_set = frozenset(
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
        known = _prepare_dict(
            data,
            fields_set,
            frozenset({"backend"}),
            type_name="OuterLauncherIR",
            mode=mode,
            unknown_bucket=unknown_bucket,
        )
        if "mounts" in known:
            known["mounts"] = tuple(
                (
                    m
                    if isinstance(m, MountSpecIR)
                    else MountSpecIR.from_dict(m, mode=mode, unknown_bucket=unknown_bucket)
                )
                for m in known["mounts"]
            )
        return cls(**known)


@dataclass(frozen=True, slots=True)
class RankWrapperIR:
    """Deterministic priority-ordered per-rank wrapper chain entry (ADR-09).

    Standard priority bands:
      10: environment activation (`env_activate`)
      30: I/O & lightweight interposition (`darshan`)
      50: hardware/GPU/MPI profilers (`nsys`, `vtune`, `caliper`)
      70: distributed runtime launchers (`torchrun`, `accelerate`)
      100: workload executable (`workload_cmd`)
    """

    name: str
    owner: str
    priority: int
    prefix_argv: tuple[str, ...] = ()
    suffix_argv: tuple[str, ...] = ()
    env_vars: Mapping[str, str] = field(default_factory=FrozenMap)
    on_executables: tuple[str, ...] = ("*",)
    legacy_rewrite_hook: str | None = None

    def __post_init__(self) -> None:
        _check_non_empty_str(self.name, "RankWrapperIR.name")
        _check_non_empty_str(self.owner, "RankWrapperIR.owner")
        _check_int(self.priority, "RankWrapperIR.priority")
        object.__setattr__(
            self, "prefix_argv", _freeze_str_tuple(self.prefix_argv, "RankWrapperIR.prefix_argv")
        )
        object.__setattr__(
            self, "suffix_argv", _freeze_str_tuple(self.suffix_argv, "RankWrapperIR.suffix_argv")
        )
        object.__setattr__(
            self, "env_vars", _freeze_str_map(self.env_vars, "RankWrapperIR.env_vars")
        )
        object.__setattr__(
            self,
            "on_executables",
            _freeze_str_tuple(self.on_executables, "RankWrapperIR.on_executables"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "owner": self.owner,
            "priority": self.priority,
            "prefix_argv": list(self.prefix_argv),
            "suffix_argv": list(self.suffix_argv),
            "env_vars": unfreeze_value(self.env_vars),
            "on_executables": list(self.on_executables),
            "legacy_rewrite_hook": self.legacy_rewrite_hook,
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        mode: ValidationMode = ValidationMode.STRICT,
        unknown_bucket: str | None = None,
    ) -> RankWrapperIR:
        fields_set = frozenset(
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
        known = _prepare_dict(
            data,
            fields_set,
            frozenset({"name", "owner", "priority"}),
            type_name="RankWrapperIR",
            mode=mode,
            unknown_bucket=unknown_bucket,
        )
        return cls(**known)


@dataclass(frozen=True, slots=True)
class CheckpointContractIR:
    """Standardized checkpointing and pre-walltime signal contract (ADR-10, RFC 003)."""

    checkpoint_dir_var: str = "RAMBLE_CHECKPOINT_DIR"
    attempt_var: str = "RAMBLE_ATTEMPT"
    preempt_signal: str = "USR1"
    grace_period_sec: int = 300
    resume_arg_template: str | None = None
    checkpoint_uri_template: str | None = None
    retention_policy: RetentionPolicyIR = field(default_factory=RetentionPolicyIR)

    def __post_init__(self) -> None:
        _check_int(self.grace_period_sec, "CheckpointContractIR.grace_period_sec", minimum=0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "checkpoint_dir_var": self.checkpoint_dir_var,
            "attempt_var": self.attempt_var,
            "preempt_signal": self.preempt_signal,
            "grace_period_sec": self.grace_period_sec,
            "resume_arg_template": self.resume_arg_template,
            "checkpoint_uri_template": self.checkpoint_uri_template,
            "retention_policy": self.retention_policy.to_dict(),
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        mode: ValidationMode = ValidationMode.STRICT,
        unknown_bucket: str | None = None,
    ) -> CheckpointContractIR:
        fields_set = frozenset(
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
        known = _prepare_dict(
            data,
            fields_set,
            frozenset(),
            type_name="CheckpointContractIR",
            mode=mode,
            unknown_bucket=unknown_bucket,
        )
        if "retention_policy" in known and not isinstance(
            known["retention_policy"], RetentionPolicyIR
        ):
            known["retention_policy"] = RetentionPolicyIR.from_dict(
                known["retention_policy"], mode=mode, unknown_bucket=unknown_bucket
            )
        return cls(**known)


@dataclass(frozen=True, slots=True)
class DependencyEdgeIR:
    """Directed DAG dependency between experiments or stages (ADR-03, v1 chained_experiments)."""

    upstream_run_id: str
    downstream_run_id: str
    condition: Literal["on_success", "on_complete", "on_fail"] = "on_success"
    artifact_bindings: Mapping[str, str] = field(default_factory=FrozenMap)
    variable_bindings: Mapping[str, str] = field(default_factory=FrozenMap)
    v1_chain_order: (
        Literal["after_parent", "before_parent", "after_root", "before_root"] | None
    ) = None

    def __post_init__(self) -> None:
        if not RUN_ID_RE.match(self.upstream_run_id):
            raise ValueError(f"Invalid upstream_run_id: {self.upstream_run_id!r}")
        if not RUN_ID_RE.match(self.downstream_run_id):
            raise ValueError(f"Invalid downstream_run_id: {self.downstream_run_id!r}")
        if self.condition not in ("on_success", "on_complete", "on_fail"):
            raise ValueError(f"Invalid DependencyEdgeIR.condition: {self.condition!r}")
        if self.v1_chain_order is not None and self.v1_chain_order not in (
            "after_parent",
            "before_parent",
            "after_root",
            "before_root",
        ):
            raise ValueError(f"Invalid DependencyEdgeIR.v1_chain_order: {self.v1_chain_order!r}")
        object.__setattr__(
            self,
            "artifact_bindings",
            _freeze_str_map(self.artifact_bindings, "DependencyEdgeIR.artifact_bindings"),
        )
        object.__setattr__(
            self,
            "variable_bindings",
            _freeze_str_map(self.variable_bindings, "DependencyEdgeIR.variable_bindings"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "upstream_run_id": self.upstream_run_id,
            "downstream_run_id": self.downstream_run_id,
            "condition": self.condition,
            "artifact_bindings": unfreeze_value(self.artifact_bindings),
            "variable_bindings": unfreeze_value(self.variable_bindings),
            "v1_chain_order": self.v1_chain_order,
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        mode: ValidationMode = ValidationMode.STRICT,
        unknown_bucket: str | None = None,
    ) -> DependencyEdgeIR:
        fields_set = frozenset(
            {
                "upstream_run_id",
                "downstream_run_id",
                "condition",
                "artifact_bindings",
                "variable_bindings",
                "v1_chain_order",
            }
        )
        known = _prepare_dict(
            data,
            fields_set,
            frozenset({"upstream_run_id", "downstream_run_id"}),
            type_name="DependencyEdgeIR",
            mode=mode,
            unknown_bucket=unknown_bucket,
        )
        return cls(**known)


@dataclass(frozen=True, slots=True)
class PolicySpecIR:
    """Dynamic campaign policy config for HPO / active learning / agentic loops (RFC 004)."""

    driver: str
    entry_point: str | None = None
    max_trials: int | None = None
    max_concurrency: int = 1
    objective_metric: str | None = None
    objective_direction: Literal["minimize", "maximize"] | None = None
    search_space: Mapping[str, JSONValue] = field(default_factory=FrozenMap)
    early_stopping: Mapping[str, JSONValue] = field(default_factory=FrozenMap)
    params: Mapping[str, JSONValue] = field(default_factory=FrozenMap)

    def __post_init__(self) -> None:
        _check_non_empty_str(self.driver, "PolicySpecIR.driver")
        if self.max_trials is not None:
            _check_int(self.max_trials, "PolicySpecIR.max_trials", minimum=1)
        _check_int(self.max_concurrency, "PolicySpecIR.max_concurrency", minimum=1)
        if self.objective_direction is not None and self.objective_direction not in (
            "minimize",
            "maximize",
        ):
            raise ValueError(
                f"Invalid PolicySpecIR.objective_direction: {self.objective_direction!r}"
            )
        object.__setattr__(self, "search_space", FrozenMap(self.search_space))
        object.__setattr__(self, "early_stopping", FrozenMap(self.early_stopping))
        object.__setattr__(self, "params", FrozenMap(self.params))

    def to_dict(self) -> dict[str, Any]:
        return {
            "driver": self.driver,
            "entry_point": self.entry_point,
            "max_trials": self.max_trials,
            "max_concurrency": self.max_concurrency,
            "objective_metric": self.objective_metric,
            "objective_direction": self.objective_direction,
            "search_space": unfreeze_value(self.search_space),
            "early_stopping": unfreeze_value(self.early_stopping),
            "params": unfreeze_value(self.params),
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        mode: ValidationMode = ValidationMode.STRICT,
        unknown_bucket: str | None = None,
    ) -> PolicySpecIR:
        fields_set = frozenset(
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
        known = _prepare_dict(
            data,
            fields_set,
            frozenset({"driver", "max_concurrency"}),
            type_name="PolicySpecIR",
            mode=mode,
            unknown_bucket=unknown_bucket,
        )
        return cls(**known)


@dataclass(frozen=True, slots=True)
class V1CompatMetadataIR:
    """Lossless preservation of v1 workspace/object metadata for Tier A/B compatibility."""

    source_format: Literal["v1_ramble_yaml", "v2_inline_yaml", "v2_sdk", "ir_json"] = (
        "v1_ramble_yaml"
    )
    experiment_fqn: str | None = None
    workspace_relative_dir: str | None = None
    custom_template_path: str | None = None
    v1_phase_hooks: tuple[str, ...] = ()
    v1_archive_patterns: tuple[str, ...] = ()
    v1_upload_config: Mapping[str, JSONValue] = field(default_factory=FrozenMap)
    benchpark_metadata: Mapping[str, JSONValue] = field(default_factory=FrozenMap)

    def __post_init__(self) -> None:
        if self.source_format not in ("v1_ramble_yaml", "v2_inline_yaml", "v2_sdk", "ir_json"):
            raise ValueError(f"Invalid V1CompatMetadataIR.source_format: {self.source_format!r}")
        object.__setattr__(
            self,
            "v1_phase_hooks",
            _freeze_str_tuple(self.v1_phase_hooks, "V1CompatMetadataIR.v1_phase_hooks"),
        )
        object.__setattr__(
            self,
            "v1_archive_patterns",
            _freeze_str_tuple(self.v1_archive_patterns, "V1CompatMetadataIR.v1_archive_patterns"),
        )
        object.__setattr__(self, "v1_upload_config", FrozenMap(self.v1_upload_config))
        object.__setattr__(self, "benchpark_metadata", FrozenMap(self.benchpark_metadata))

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_format": self.source_format,
            "experiment_fqn": self.experiment_fqn,
            "workspace_relative_dir": self.workspace_relative_dir,
            "custom_template_path": self.custom_template_path,
            "v1_phase_hooks": list(self.v1_phase_hooks),
            "v1_archive_patterns": list(self.v1_archive_patterns),
            "v1_upload_config": unfreeze_value(self.v1_upload_config),
            "benchpark_metadata": unfreeze_value(self.benchpark_metadata),
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        mode: ValidationMode = ValidationMode.STRICT,
        unknown_bucket: str | None = None,
    ) -> V1CompatMetadataIR:
        fields_set = frozenset(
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
        known = _prepare_dict(
            data,
            fields_set,
            frozenset(),
            type_name="V1CompatMetadataIR",
            mode=mode,
            unknown_bucket=unknown_bucket,
        )
        return cls(**known)


# ---------------------------------------------------------------------------
# The 12 Canonical IR Types
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ArtifactRefIR:
    """(1/12) Hybrid CAS or zero-copy reference artifact descriptor (ADR-12, RFC 002)."""

    artifact_id: str
    role: ArtifactRole
    storage_mode: StorageMode
    uri: str
    sha256_or_fingerprint: str | None = None
    size_bytes: int | None = None
    croissant_uri: str | None = None
    retention_policy: RetentionPolicyIR = field(default_factory=RetentionPolicyIR)
    attempt: int | None = None
    media_type: str | None = None
    metadata: Mapping[str, JSONValue] = field(default_factory=FrozenMap)

    def __post_init__(self) -> None:
        _check_non_empty_str(self.artifact_id, "ArtifactRefIR.artifact_id")
        _check_non_empty_str(self.uri, "ArtifactRefIR.uri")
        object.__setattr__(self, "role", ArtifactRole(self.role))
        object.__setattr__(self, "storage_mode", StorageMode(self.storage_mode))
        if self.attempt is not None:
            _check_int(self.attempt, "ArtifactRefIR.attempt", minimum=1)
        if self.size_bytes is not None:
            _check_int(self.size_bytes, "ArtifactRefIR.size_bytes", minimum=0)
        object.__setattr__(self, "metadata", FrozenMap(self.metadata))

    def to_dict(self) -> dict[str, Any]:
        return {
            "artifact_id": self.artifact_id,
            "role": self.role.value,
            "storage_mode": self.storage_mode.value,
            "uri": self.uri,
            "sha256_or_fingerprint": self.sha256_or_fingerprint,
            "size_bytes": self.size_bytes,
            "croissant_uri": self.croissant_uri,
            "retention_policy": self.retention_policy.to_dict(),
            "attempt": self.attempt,
            "media_type": self.media_type,
            "metadata": unfreeze_value(self.metadata),
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        mode: ValidationMode = ValidationMode.STRICT,
        unknown_bucket: str | None = None,
    ) -> ArtifactRefIR:
        fields_set = frozenset(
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
        known = _prepare_dict(
            data,
            fields_set,
            frozenset({"artifact_id", "role", "storage_mode", "uri"}),
            type_name="ArtifactRefIR",
            mode=mode,
            unknown_bucket=unknown_bucket,
        )
        known["role"] = ArtifactRole(known["role"])
        known["storage_mode"] = StorageMode(known["storage_mode"])
        if "retention_policy" in known and not isinstance(
            known["retention_policy"], RetentionPolicyIR
        ):
            known["retention_policy"] = RetentionPolicyIR.from_dict(
                known["retention_policy"], mode=mode, unknown_bucket=unknown_bucket
            )
        return cls(**known)


@dataclass(frozen=True, slots=True)
class LayerIR:
    """(2/12) Single layer inside a nested LayerContext EnvironmentStack (ADR-08, RFC 003)."""

    name: str
    kind: LayerKind
    namespace: Literal["container", "spack", "modules", "host_fabric", "python", "custom"]
    order_index: int
    spec: Mapping[str, JSONValue] = field(default_factory=FrozenMap)
    mounts: tuple[MountSpecIR, ...] = ()
    env_vars: Mapping[str, str] = field(default_factory=FrozenMap)
    launcher_flags: tuple[str, ...] = ()
    toolchain_paths: Mapping[str, str] = field(default_factory=FrozenMap)
    lock_digest: str | None = None
    lock_artifact_id: str | None = None

    def __post_init__(self) -> None:
        _check_non_empty_str(self.name, "LayerIR.name")
        object.__setattr__(self, "kind", LayerKind(self.kind))
        if self.namespace not in (
            "container",
            "spack",
            "modules",
            "host_fabric",
            "python",
            "custom",
        ):
            raise ValueError(f"Invalid LayerIR.namespace: {self.namespace!r}")
        _check_int(self.order_index, "LayerIR.order_index", minimum=0)
        if self.lock_digest is not None and not ENV_HASH_RE.match(self.lock_digest):
            raise ValueError(f"Invalid lock_digest format: {self.lock_digest!r}")
        object.__setattr__(self, "spec", FrozenMap(self.spec))
        object.__setattr__(self, "mounts", tuple(self.mounts))
        object.__setattr__(self, "env_vars", _freeze_str_map(self.env_vars, "LayerIR.env_vars"))
        object.__setattr__(
            self,
            "launcher_flags",
            _freeze_str_tuple(self.launcher_flags, "LayerIR.launcher_flags"),
        )
        object.__setattr__(
            self,
            "toolchain_paths",
            _freeze_str_map(self.toolchain_paths, "LayerIR.toolchain_paths"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind.value,
            "namespace": self.namespace,
            "order_index": self.order_index,
            "spec": unfreeze_value(self.spec),
            "mounts": [m.to_dict() for m in self.mounts],
            "env_vars": unfreeze_value(self.env_vars),
            "launcher_flags": list(self.launcher_flags),
            "toolchain_paths": unfreeze_value(self.toolchain_paths),
            "lock_digest": self.lock_digest,
            "lock_artifact_id": self.lock_artifact_id,
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        mode: ValidationMode = ValidationMode.STRICT,
        unknown_bucket: str | None = None,
    ) -> LayerIR:
        fields_set = frozenset(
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
        known = _prepare_dict(
            data,
            fields_set,
            frozenset({"name", "kind", "namespace", "order_index"}),
            type_name="LayerIR",
            mode=mode,
            unknown_bucket=unknown_bucket,
        )
        known["kind"] = LayerKind(known["kind"])
        if "mounts" in known:
            known["mounts"] = tuple(
                (
                    m
                    if isinstance(m, MountSpecIR)
                    else MountSpecIR.from_dict(m, mode=mode, unknown_bucket=unknown_bucket)
                )
                for m in known["mounts"]
            )
        return cls(**known)


@dataclass(frozen=True, slots=True)
class EnvironmentStackIR:
    """(3/12) Ordered nested software/container/fabric stack with composite env_hash (ADR-08)."""

    stack_id: str
    layers: tuple[LayerIR, ...]
    env_hash: str
    target_arch: str = "x86_64"
    target_os: str = "linux"
    locked: bool = False
    preset: str | None = None
    pairwise_rules: tuple[str, ...] = ()
    lock_artifacts: tuple[ArtifactRefIR, ...] = ()
    schema_version: str = IR_SCHEMA_VERSION
    extensions: Mapping[str, Mapping[str, JSONValue]] = field(default_factory=FrozenMap)

    def __post_init__(self) -> None:
        if not SEMVER_RE.match(self.schema_version):
            raise ValueError(f"Invalid schema_version: {self.schema_version!r}")
        _check_non_empty_str(self.stack_id, "EnvironmentStackIR.stack_id")
        if not ENV_HASH_RE.match(self.env_hash):
            raise ValueError(f"Invalid env_hash: {self.env_hash!r}")
        sorted_layers = tuple(
            sorted(
                self.layers,
                key=lambda layer: (
                    layer.order_index,
                    layer.name,
                    layer.kind.value,
                    layer.namespace,
                ),
            )
        )
        object.__setattr__(self, "layers", sorted_layers)
        object.__setattr__(
            self,
            "pairwise_rules",
            _freeze_str_tuple(self.pairwise_rules, "EnvironmentStackIR.pairwise_rules"),
        )
        object.__setattr__(self, "lock_artifacts", tuple(self.lock_artifacts))
        object.__setattr__(self, "extensions", freeze_extensions(self.extensions))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "stack_id": self.stack_id,
            "layers": [layer.to_dict() for layer in self.layers],
            "env_hash": self.env_hash,
            "target_arch": self.target_arch,
            "target_os": self.target_os,
            "locked": self.locked,
            "preset": self.preset,
            "pairwise_rules": list(self.pairwise_rules),
            "lock_artifacts": [a.to_dict() for a in self.lock_artifacts],
            "extensions": unfreeze_value(self.extensions),
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        mode: ValidationMode = ValidationMode.STRICT,
        unknown_bucket: str | None = None,
    ) -> EnvironmentStackIR:
        bucket = unknown_bucket or _unknown_bucket_from_version(
            data.get("schema_version") if isinstance(data.get("schema_version"), str) else None
        )
        fields_set = frozenset(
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
        known = _prepare_dict(
            data,
            fields_set,
            frozenset({"schema_version", "stack_id", "layers", "env_hash"}),
            type_name="EnvironmentStackIR",
            mode=mode,
            unknown_bucket=bucket,
            has_extensions=True,
        )
        known["layers"] = tuple(
            (
                layer
                if isinstance(layer, LayerIR)
                else LayerIR.from_dict(layer, mode=mode, unknown_bucket=bucket)
            )
            for layer in known["layers"]
        )
        if "lock_artifacts" in known:
            known["lock_artifacts"] = tuple(
                (
                    a
                    if isinstance(a, ArtifactRefIR)
                    else ArtifactRefIR.from_dict(a, mode=mode, unknown_bucket=bucket)
                )
                for a in known["lock_artifacts"]
            )
        return cls(**known)


@dataclass(frozen=True, slots=True)
class ModifierIR:
    """(4/12) Composable cross-cutting instrumentation, telemetry, or runtime modifier (ADR-09)."""

    name: str
    mode: str = "standard"
    priority: int = 50
    params: Mapping[str, JSONValue] = field(default_factory=FrozenMap)
    claims: tuple[str, ...] = ()
    requires: tuple[str, ...] = ()
    conflicts_with: tuple[str, ...] = ()
    on_executables: tuple[str, ...] = ("*",)
    env_vars: Mapping[str, str] = field(default_factory=FrozenMap)
    package_specs: Mapping[str, JSONValue] = field(default_factory=FrozenMap)
    metric_extractors: tuple[MetricExtractorIR, ...] = ()
    source_ref: str | None = None
    extensions: Mapping[str, Mapping[str, JSONValue]] = field(default_factory=FrozenMap)

    def __post_init__(self) -> None:
        _check_non_empty_str(self.name, "ModifierIR.name")
        _check_non_empty_str(self.mode, "ModifierIR.mode")
        _check_int(self.priority, "ModifierIR.priority")
        object.__setattr__(self, "params", FrozenMap(self.params))
        object.__setattr__(self, "claims", _freeze_str_tuple(self.claims, "ModifierIR.claims"))
        object.__setattr__(
            self, "requires", _freeze_str_tuple(self.requires, "ModifierIR.requires")
        )
        object.__setattr__(
            self,
            "conflicts_with",
            _freeze_str_tuple(self.conflicts_with, "ModifierIR.conflicts_with"),
        )
        object.__setattr__(
            self,
            "on_executables",
            _freeze_str_tuple(self.on_executables, "ModifierIR.on_executables"),
        )
        object.__setattr__(self, "env_vars", _freeze_str_map(self.env_vars, "ModifierIR.env_vars"))
        object.__setattr__(self, "package_specs", FrozenMap(self.package_specs))
        object.__setattr__(self, "metric_extractors", tuple(self.metric_extractors))
        object.__setattr__(self, "extensions", freeze_extensions(self.extensions))

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "mode": self.mode,
            "priority": self.priority,
            "params": unfreeze_value(self.params),
            "claims": list(self.claims),
            "requires": list(self.requires),
            "conflicts_with": list(self.conflicts_with),
            "on_executables": list(self.on_executables),
            "env_vars": unfreeze_value(self.env_vars),
            "package_specs": unfreeze_value(self.package_specs),
            "metric_extractors": [m.to_dict() for m in self.metric_extractors],
            "source_ref": self.source_ref,
            "extensions": unfreeze_value(self.extensions),
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        mode: ValidationMode = ValidationMode.STRICT,
        unknown_bucket: str | None = None,
    ) -> ModifierIR:
        fields_set = frozenset(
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
        known = _prepare_dict(
            data,
            fields_set,
            frozenset({"name", "mode"}),
            type_name="ModifierIR",
            mode=mode,
            unknown_bucket=unknown_bucket,
            has_extensions=True,
        )
        if "metric_extractors" in known:
            known["metric_extractors"] = tuple(
                (
                    m
                    if isinstance(m, MetricExtractorIR)
                    else MetricExtractorIR.from_dict(m, mode=mode, unknown_bucket=unknown_bucket)
                )
                for m in known["metric_extractors"]
            )
        return cls(**known)


@dataclass(frozen=True, slots=True)
class SystemProfileIR:
    """(5/12) Target execution system, scheduler backend, and hardware topology (syskit/wmkit)."""

    name: str
    workflow_manager: str
    dispatch_mode: DispatchMode = DispatchMode.DIRECT_PUSH
    platform: str | None = None
    hardware: HardwareTopologyIR = field(default_factory=HardwareTopologyIR)
    scheduler_config: Mapping[str, JSONValue] = field(default_factory=FrozenMap)
    default_env_layers: tuple[LayerIR, ...] = ()
    default_modifiers: tuple[ModifierIR, ...] = ()
    scratch_root: str | None = None
    air_gapped: bool = False
    can_submit_from_compute: bool = True
    extra_capabilities: tuple[str, ...] = ()
    k8s_advisory_node_taint: bool = False
    variables: Mapping[str, JSONValue] = field(default_factory=FrozenMap)
    source_ref: str | None = None
    extensions: Mapping[str, Mapping[str, JSONValue]] = field(default_factory=FrozenMap)

    def __post_init__(self) -> None:
        _check_non_empty_str(self.name, "SystemProfileIR.name")
        _check_non_empty_str(self.workflow_manager, "SystemProfileIR.workflow_manager")
        object.__setattr__(self, "dispatch_mode", DispatchMode(self.dispatch_mode))
        object.__setattr__(self, "scheduler_config", FrozenMap(self.scheduler_config))
        object.__setattr__(self, "default_env_layers", tuple(self.default_env_layers))
        object.__setattr__(self, "default_modifiers", tuple(self.default_modifiers))
        object.__setattr__(
            self,
            "extra_capabilities",
            _freeze_str_tuple(self.extra_capabilities, "SystemProfileIR.extra_capabilities"),
        )
        object.__setattr__(self, "variables", FrozenMap(self.variables))
        object.__setattr__(self, "extensions", freeze_extensions(self.extensions))

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "workflow_manager": self.workflow_manager,
            "dispatch_mode": self.dispatch_mode.value,
            "platform": self.platform,
            "hardware": self.hardware.to_dict(),
            "scheduler_config": unfreeze_value(self.scheduler_config),
            "default_env_layers": [layer.to_dict() for layer in self.default_env_layers],
            "default_modifiers": [m.to_dict() for m in self.default_modifiers],
            "scratch_root": self.scratch_root,
            "air_gapped": self.air_gapped,
            "can_submit_from_compute": self.can_submit_from_compute,
            "extra_capabilities": list(self.extra_capabilities),
            "k8s_advisory_node_taint": self.k8s_advisory_node_taint,
            "variables": unfreeze_value(self.variables),
            "source_ref": self.source_ref,
            "extensions": unfreeze_value(self.extensions),
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        mode: ValidationMode = ValidationMode.STRICT,
        unknown_bucket: str | None = None,
    ) -> SystemProfileIR:
        fields_set = frozenset(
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
        known = _prepare_dict(
            data,
            fields_set,
            frozenset({"name", "workflow_manager", "dispatch_mode"}),
            type_name="SystemProfileIR",
            mode=mode,
            unknown_bucket=unknown_bucket,
            has_extensions=True,
        )
        known["dispatch_mode"] = DispatchMode(known["dispatch_mode"])
        if "hardware" in known and not isinstance(known["hardware"], HardwareTopologyIR):
            known["hardware"] = HardwareTopologyIR.from_dict(
                known["hardware"], mode=mode, unknown_bucket=unknown_bucket
            )
        if "default_env_layers" in known:
            known["default_env_layers"] = tuple(
                (
                    layer
                    if isinstance(layer, LayerIR)
                    else LayerIR.from_dict(layer, mode=mode, unknown_bucket=unknown_bucket)
                )
                for layer in known["default_env_layers"]
            )
        if "default_modifiers" in known:
            known["default_modifiers"] = tuple(
                (
                    m
                    if isinstance(m, ModifierIR)
                    else ModifierIR.from_dict(m, mode=mode, unknown_bucket=unknown_bucket)
                )
                for m in known["default_modifiers"]
            )
        return cls(**known)


@dataclass(frozen=True, slots=True)
class WorkloadIR:
    """(6/12) Normalized workload definition shared across Tiers 1, 2, and 3 (ADR-07)."""

    name: str
    application: str
    authoring_tier: Literal[1, 2, 3]
    executables: tuple[ExecutableIR, ...]
    inputs: tuple[ArtifactRefIR, ...] = ()
    variables: Mapping[str, JSONValue] = field(default_factory=FrozenMap)
    env_vars: Mapping[str, str] = field(default_factory=FrozenMap)
    metric_extractors: tuple[MetricExtractorIR, ...] = ()
    tags: tuple[str, ...] = ()
    source_ref: str | None = None
    extensions: Mapping[str, Mapping[str, JSONValue]] = field(default_factory=FrozenMap)

    def __post_init__(self) -> None:
        _check_non_empty_str(self.name, "WorkloadIR.name")
        _check_non_empty_str(self.application, "WorkloadIR.application")
        if isinstance(self.authoring_tier, bool) or self.authoring_tier not in (1, 2, 3):
            raise ValueError(f"Invalid WorkloadIR.authoring_tier: {self.authoring_tier!r}")
        execs = tuple(self.executables)
        if not execs:
            raise ValueError(f"WorkloadIR {self.name!r} must contain at least one ExecutableIR")
        object.__setattr__(self, "executables", execs)
        object.__setattr__(self, "inputs", tuple(self.inputs))
        object.__setattr__(self, "variables", FrozenMap(self.variables))
        object.__setattr__(self, "env_vars", _freeze_str_map(self.env_vars, "WorkloadIR.env_vars"))
        object.__setattr__(self, "metric_extractors", tuple(self.metric_extractors))
        object.__setattr__(self, "tags", _freeze_str_tuple(self.tags, "WorkloadIR.tags"))
        object.__setattr__(self, "extensions", freeze_extensions(self.extensions))

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "application": self.application,
            "authoring_tier": self.authoring_tier,
            "executables": [e.to_dict() for e in self.executables],
            "inputs": [a.to_dict() for a in self.inputs],
            "variables": unfreeze_value(self.variables),
            "env_vars": unfreeze_value(self.env_vars),
            "metric_extractors": [m.to_dict() for m in self.metric_extractors],
            "tags": list(self.tags),
            "source_ref": self.source_ref,
            "extensions": unfreeze_value(self.extensions),
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        mode: ValidationMode = ValidationMode.STRICT,
        unknown_bucket: str | None = None,
    ) -> WorkloadIR:
        fields_set = frozenset(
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
        known = _prepare_dict(
            data,
            fields_set,
            frozenset({"name", "application", "authoring_tier", "executables"}),
            type_name="WorkloadIR",
            mode=mode,
            unknown_bucket=unknown_bucket,
            has_extensions=True,
        )
        known["executables"] = tuple(
            (
                e
                if isinstance(e, ExecutableIR)
                else ExecutableIR.from_dict(e, mode=mode, unknown_bucket=unknown_bucket)
            )
            for e in known["executables"]
        )
        if "inputs" in known:
            known["inputs"] = tuple(
                (
                    a
                    if isinstance(a, ArtifactRefIR)
                    else ArtifactRefIR.from_dict(a, mode=mode, unknown_bucket=unknown_bucket)
                )
                for a in known["inputs"]
            )
        if "metric_extractors" in known:
            known["metric_extractors"] = tuple(
                (
                    m
                    if isinstance(m, MetricExtractorIR)
                    else MetricExtractorIR.from_dict(m, mode=mode, unknown_bucket=unknown_bucket)
                )
                for m in known["metric_extractors"]
            )
        return cls(**known)


@dataclass(frozen=True, slots=True)
class ExecutionPlanIR:
    """(7/12) Five-scope concentric execution plan bound to a physical attempt (ADR-09)."""

    run_id: str
    attempt: int
    outer_launcher: OuterLauncherIR
    allocation_setup: tuple[ScopeCommandIR, ...] = ()
    node_sidecars: tuple[SidecarSpecIR, ...] = ()
    rank_wrappers: tuple[RankWrapperIR, ...] = ()
    epilogue: tuple[ScopeCommandIR, ...] = ()
    env_vars: Mapping[str, str] = field(default_factory=FrozenMap)
    working_dir: str = "."
    signal_forwarding: Mapping[str, JSONValue] = field(default_factory=FrozenMap)
    resume_checkpoint_ref: ArtifactRefIR | None = None
    declared_claims: tuple[str, ...] = ()
    conflicts_validated: bool = False
    plan_hash: str | None = None
    schema_version: str = IR_SCHEMA_VERSION
    extensions: Mapping[str, Mapping[str, JSONValue]] = field(default_factory=FrozenMap)

    def __post_init__(self) -> None:
        if not SEMVER_RE.match(self.schema_version):
            raise ValueError(f"Invalid schema_version: {self.schema_version!r}")
        if not RUN_ID_RE.match(self.run_id):
            raise ValueError(f"Invalid run_id: {self.run_id!r}")
        _check_int(self.attempt, "ExecutionPlanIR.attempt", minimum=1)
        if self.plan_hash is not None and not ENV_HASH_RE.match(self.plan_hash):
            raise ValueError(f"Invalid plan_hash: {self.plan_hash!r}")
        object.__setattr__(
            self,
            "allocation_setup",
            tuple(sorted(self.allocation_setup, key=lambda c: (c.priority, c.name))),
        )
        object.__setattr__(self, "node_sidecars", tuple(self.node_sidecars))
        object.__setattr__(
            self,
            "rank_wrappers",
            tuple(sorted(self.rank_wrappers, key=lambda w: (w.priority, w.name))),
        )
        object.__setattr__(
            self,
            "epilogue",
            tuple(sorted(self.epilogue, key=lambda c: (c.priority, c.name))),
        )
        object.__setattr__(
            self, "env_vars", _freeze_str_map(self.env_vars, "ExecutionPlanIR.env_vars")
        )
        object.__setattr__(self, "signal_forwarding", FrozenMap(self.signal_forwarding))
        object.__setattr__(
            self,
            "declared_claims",
            tuple(sorted(set(_freeze_str_tuple(self.declared_claims, "declared_claims")))),
        )
        object.__setattr__(self, "extensions", freeze_extensions(self.extensions))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "attempt": self.attempt,
            "outer_launcher": self.outer_launcher.to_dict(),
            "allocation_setup": [c.to_dict() for c in self.allocation_setup],
            "node_sidecars": [s.to_dict() for s in self.node_sidecars],
            "rank_wrappers": [w.to_dict() for w in self.rank_wrappers],
            "epilogue": [c.to_dict() for c in self.epilogue],
            "env_vars": unfreeze_value(self.env_vars),
            "working_dir": self.working_dir,
            "signal_forwarding": unfreeze_value(self.signal_forwarding),
            "resume_checkpoint_ref": (
                self.resume_checkpoint_ref.to_dict()
                if self.resume_checkpoint_ref is not None
                else None
            ),
            "declared_claims": list(self.declared_claims),
            "conflicts_validated": self.conflicts_validated,
            "plan_hash": self.plan_hash,
            "extensions": unfreeze_value(self.extensions),
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        mode: ValidationMode = ValidationMode.STRICT,
        unknown_bucket: str | None = None,
    ) -> ExecutionPlanIR:
        bucket = unknown_bucket or _unknown_bucket_from_version(
            data.get("schema_version") if isinstance(data.get("schema_version"), str) else None
        )
        fields_set = frozenset(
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
        known = _prepare_dict(
            data,
            fields_set,
            frozenset({"schema_version", "run_id", "attempt", "outer_launcher"}),
            type_name="ExecutionPlanIR",
            mode=mode,
            unknown_bucket=bucket,
            has_extensions=True,
        )
        if not isinstance(known["outer_launcher"], OuterLauncherIR):
            known["outer_launcher"] = OuterLauncherIR.from_dict(
                known["outer_launcher"], mode=mode, unknown_bucket=bucket
            )
        if "allocation_setup" in known:
            known["allocation_setup"] = tuple(
                (
                    c
                    if isinstance(c, ScopeCommandIR)
                    else ScopeCommandIR.from_dict(c, mode=mode, unknown_bucket=bucket)
                )
                for c in known["allocation_setup"]
            )
        if "node_sidecars" in known:
            known["node_sidecars"] = tuple(
                (
                    s
                    if isinstance(s, SidecarSpecIR)
                    else SidecarSpecIR.from_dict(s, mode=mode, unknown_bucket=bucket)
                )
                for s in known["node_sidecars"]
            )
        if "rank_wrappers" in known:
            known["rank_wrappers"] = tuple(
                (
                    w
                    if isinstance(w, RankWrapperIR)
                    else RankWrapperIR.from_dict(w, mode=mode, unknown_bucket=bucket)
                )
                for w in known["rank_wrappers"]
            )
        if "epilogue" in known:
            known["epilogue"] = tuple(
                (
                    c
                    if isinstance(c, ScopeCommandIR)
                    else ScopeCommandIR.from_dict(c, mode=mode, unknown_bucket=bucket)
                )
                for c in known["epilogue"]
            )
        if known.get("resume_checkpoint_ref") is not None and not isinstance(
            known["resume_checkpoint_ref"], ArtifactRefIR
        ):
            known["resume_checkpoint_ref"] = ArtifactRefIR.from_dict(
                known["resume_checkpoint_ref"], mode=mode, unknown_bucket=bucket
            )
        return cls(**known)


@dataclass(frozen=True, slots=True)
class AssertionIR:
    """(8/12) Unified v1 success_criteria + v2 verification rule (ADR-13, RFC 004)."""

    name: str
    kind: AssertionKind
    scope: AssertionScope = AssertionScope.RUN
    severity: AssertionSeverity = AssertionSeverity.FAIL
    match_regex: str | None = None
    file_path: str | None = None
    anti_match: str | None = None
    fom_name: str | None = None
    fom_context: str | None = None
    fom_expression: str | None = None
    callable_ref: str | None = None
    target_metric: str | None = None
    target_artifact_role: ArtifactRole | None = None
    expected_value: JSONValue = None
    atol: float | None = None
    rtol: float | None = None
    bitwise_exact: bool = False
    baseline_source: BaselineSourceKind | None = None
    baseline_ref: str | None = None
    rolling_window: int | None = None
    stat_test: StatTestKind = StatTestKind.NONE
    alpha: float = 0.05
    min_samples: int = 1
    pct_tolerance: float | None = None
    direction: Literal["higher_is_better", "lower_is_better", "two_sided"] = "two_sided"
    invariant_expr: str | None = None
    params: Mapping[str, JSONValue] = field(default_factory=FrozenMap)
    extensions: Mapping[str, Mapping[str, JSONValue]] = field(default_factory=FrozenMap)

    def __post_init__(self) -> None:
        _check_non_empty_str(self.name, "AssertionIR.name")
        object.__setattr__(self, "kind", AssertionKind(self.kind))
        object.__setattr__(self, "scope", AssertionScope(self.scope))
        object.__setattr__(self, "severity", AssertionSeverity(self.severity))
        if self.target_artifact_role is not None:
            object.__setattr__(
                self, "target_artifact_role", ArtifactRole(self.target_artifact_role)
            )
        if self.baseline_source is not None:
            object.__setattr__(self, "baseline_source", BaselineSourceKind(self.baseline_source))
        object.__setattr__(self, "stat_test", StatTestKind(self.stat_test))
        alpha_val = check_finite_float(self.alpha, "AssertionIR.alpha")
        if not (0.0 < alpha_val < 1.0):
            raise ValueError(f"AssertionIR.alpha must be in (0, 1), got {self.alpha}")
        object.__setattr__(self, "alpha", alpha_val)
        _check_int(self.min_samples, "AssertionIR.min_samples", minimum=1)
        if self.atol is not None:
            atol_val = check_finite_float(self.atol, "AssertionIR.atol")
            if atol_val < 0.0:
                raise ValueError("AssertionIR.atol must be >= 0")
            object.__setattr__(self, "atol", atol_val)
        if self.rtol is not None:
            rtol_val = check_finite_float(self.rtol, "AssertionIR.rtol")
            if rtol_val < 0.0:
                raise ValueError("AssertionIR.rtol must be >= 0")
            object.__setattr__(self, "rtol", rtol_val)
        if self.pct_tolerance is not None:
            pct_val = check_finite_float(self.pct_tolerance, "AssertionIR.pct_tolerance")
            if pct_val < 0.0:
                raise ValueError("AssertionIR.pct_tolerance must be >= 0")
            object.__setattr__(self, "pct_tolerance", pct_val)
        if self.rolling_window is not None:
            _check_int(self.rolling_window, "AssertionIR.rolling_window", minimum=1)
        if self.direction not in ("higher_is_better", "lower_is_better", "two_sided"):
            raise ValueError(f"Invalid AssertionIR.direction: {self.direction!r}")
        object.__setattr__(self, "expected_value", freeze_value(self.expected_value))
        object.__setattr__(self, "params", FrozenMap(self.params))
        object.__setattr__(self, "extensions", freeze_extensions(self.extensions))

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind.value,
            "scope": self.scope.value,
            "severity": self.severity.value,
            "match_regex": self.match_regex,
            "file_path": self.file_path,
            "anti_match": self.anti_match,
            "fom_name": self.fom_name,
            "fom_context": self.fom_context,
            "fom_expression": self.fom_expression,
            "callable_ref": self.callable_ref,
            "target_metric": self.target_metric,
            "target_artifact_role": (
                self.target_artifact_role.value if self.target_artifact_role is not None else None
            ),
            "expected_value": unfreeze_value(self.expected_value),
            "atol": self.atol,
            "rtol": self.rtol,
            "bitwise_exact": self.bitwise_exact,
            "baseline_source": (
                self.baseline_source.value if self.baseline_source is not None else None
            ),
            "baseline_ref": self.baseline_ref,
            "rolling_window": self.rolling_window,
            "stat_test": self.stat_test.value,
            "alpha": self.alpha,
            "min_samples": self.min_samples,
            "pct_tolerance": self.pct_tolerance,
            "direction": self.direction,
            "invariant_expr": self.invariant_expr,
            "params": unfreeze_value(self.params),
            "extensions": unfreeze_value(self.extensions),
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        mode: ValidationMode = ValidationMode.STRICT,
        unknown_bucket: str | None = None,
    ) -> AssertionIR:
        fields_set = frozenset(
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
        known = _prepare_dict(
            data,
            fields_set,
            frozenset({"name", "kind", "scope", "severity"}),
            type_name="AssertionIR",
            mode=mode,
            unknown_bucket=unknown_bucket,
            has_extensions=True,
        )
        known["kind"] = AssertionKind(known["kind"])
        known["scope"] = AssertionScope(known["scope"])
        known["severity"] = AssertionSeverity(known["severity"])
        if known.get("target_artifact_role") is not None:
            known["target_artifact_role"] = ArtifactRole(known["target_artifact_role"])
        if known.get("baseline_source") is not None:
            known["baseline_source"] = BaselineSourceKind(known["baseline_source"])
        if "stat_test" in known:
            known["stat_test"] = StatTestKind(known["stat_test"])
        return cls(**known)


@dataclass(frozen=True, slots=True)
class RetryPolicyIR:
    """(9/12) Declarative fault-aware retry, bad-node exclusion, and walltime chaining policy."""

    max_attempts: int = 1
    retryable_faults: tuple[FaultClass, ...] = (
        FaultClass.WALLTIME_LIMIT,
        FaultClass.PREEMPTED,
        FaultClass.GPU_XID,
        FaultClass.NCCL_TIMEOUT,
        FaultClass.NODE_UNREACHABLE,
    )
    non_retryable_faults: tuple[FaultClass, ...] = (
        FaultClass.APP_ERROR,
        FaultClass.OOM,
    )
    walltime_chaining: bool = False
    max_walltime_chains: int = 10
    backoff_initial_sec: float = 15.0
    backoff_multiplier: float = 2.0
    backoff_max_sec: float = 300.0
    jitter_ratio: float = 0.1
    exclude_faulty_nodes: bool = True
    fault_classifiers: tuple[str, ...] = ("builtin.scheduler", "builtin.dcgm", "builtin.nccl")
    checkpoint_contract: CheckpointContractIR | None = None
    extensions: Mapping[str, Mapping[str, JSONValue]] = field(default_factory=FrozenMap)

    def __post_init__(self) -> None:
        _check_int(self.max_attempts, "RetryPolicyIR.max_attempts", minimum=1)
        _check_int(self.max_walltime_chains, "RetryPolicyIR.max_walltime_chains", minimum=0)
        b_init = check_finite_float(self.backoff_initial_sec, "RetryPolicyIR.backoff_initial_sec")
        b_mult = check_finite_float(self.backoff_multiplier, "RetryPolicyIR.backoff_multiplier")
        b_max = check_finite_float(self.backoff_max_sec, "RetryPolicyIR.backoff_max_sec")
        jitter = check_finite_float(self.jitter_ratio, "RetryPolicyIR.jitter_ratio")
        if b_init < 0.0:
            raise ValueError("RetryPolicyIR.backoff_initial_sec must be >= 0")
        if b_mult < 1.0:
            raise ValueError("RetryPolicyIR.backoff_multiplier must be >= 1")
        if b_max < 0.0:
            raise ValueError("RetryPolicyIR.backoff_max_sec must be >= 0")
        if not (0.0 <= jitter <= 1.0):
            raise ValueError("RetryPolicyIR.jitter_ratio must be in [0, 1]")
        retryable = tuple(FaultClass(f) for f in self.retryable_faults)
        non_retryable = tuple(FaultClass(f) for f in self.non_retryable_faults)
        overlap = set(retryable) & set(non_retryable)
        if overlap:
            raise ValueError(f"FaultClasses cannot be both retryable and non-retryable: {overlap}")
        object.__setattr__(self, "backoff_initial_sec", b_init)
        object.__setattr__(self, "backoff_multiplier", b_mult)
        object.__setattr__(self, "backoff_max_sec", b_max)
        object.__setattr__(self, "jitter_ratio", jitter)
        object.__setattr__(self, "retryable_faults", retryable)
        object.__setattr__(self, "non_retryable_faults", non_retryable)
        object.__setattr__(
            self,
            "fault_classifiers",
            _freeze_str_tuple(self.fault_classifiers, "RetryPolicyIR.fault_classifiers"),
        )
        object.__setattr__(self, "extensions", freeze_extensions(self.extensions))

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_attempts": self.max_attempts,
            "retryable_faults": [f.value for f in self.retryable_faults],
            "non_retryable_faults": [f.value for f in self.non_retryable_faults],
            "walltime_chaining": self.walltime_chaining,
            "max_walltime_chains": self.max_walltime_chains,
            "backoff_initial_sec": self.backoff_initial_sec,
            "backoff_multiplier": self.backoff_multiplier,
            "backoff_max_sec": self.backoff_max_sec,
            "jitter_ratio": self.jitter_ratio,
            "exclude_faulty_nodes": self.exclude_faulty_nodes,
            "fault_classifiers": list(self.fault_classifiers),
            "checkpoint_contract": (
                self.checkpoint_contract.to_dict()
                if self.checkpoint_contract is not None
                else None
            ),
            "extensions": unfreeze_value(self.extensions),
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        mode: ValidationMode = ValidationMode.STRICT,
        unknown_bucket: str | None = None,
    ) -> RetryPolicyIR:
        fields_set = frozenset(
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
        known = _prepare_dict(
            data,
            fields_set,
            frozenset({"max_attempts"}),
            type_name="RetryPolicyIR",
            mode=mode,
            unknown_bucket=unknown_bucket,
            has_extensions=True,
        )
        if "retryable_faults" in known:
            known["retryable_faults"] = tuple(FaultClass(f) for f in known["retryable_faults"])
        if "non_retryable_faults" in known:
            known["non_retryable_faults"] = tuple(
                FaultClass(f) for f in known["non_retryable_faults"]
            )
        if known.get("checkpoint_contract") is not None and not isinstance(
            known["checkpoint_contract"], CheckpointContractIR
        ):
            known["checkpoint_contract"] = CheckpointContractIR.from_dict(
                known["checkpoint_contract"], mode=mode, unknown_bucket=unknown_bucket
            )
        return cls(**known)


@dataclass(frozen=True, slots=True)
class ProvenanceBundleIR:
    """(10/12) Six-layer provenance record feeding W3C PROV-O & Workflow Run RO-Crate (ADR-12)."""

    campaign_id: str
    run_id: str | None = None
    attempt: int | None = None
    env_hash: str | None = None
    experiment_spec_hash: str | None = None
    hardware_snapshot: HardwareTopologyIR | None = None
    lockfile_refs: tuple[ArtifactRefIR, ...] = ()
    git_repo_url: str | None = None
    git_commit_sha: str | None = None
    git_dirty: bool = False
    git_patch_artifact_id: str | None = None
    resolved_ir_artifact_id: str | None = None
    input_artifact_ids: tuple[str, ...] = ()
    output_artifact_ids: tuple[str, ...] = ()
    parent_run_ids: tuple[str, ...] = ()
    decision_driver: str | None = None
    decision_metadata: Mapping[str, JSONValue] = field(default_factory=FrozenMap)
    ro_crate_artifact_id: str | None = None
    ramble_version: str = "2.0.0"
    created_at_utc: str | None = None
    schema_version: str = IR_SCHEMA_VERSION
    extensions: Mapping[str, Mapping[str, JSONValue]] = field(default_factory=FrozenMap)

    def __post_init__(self) -> None:
        if not SEMVER_RE.match(self.schema_version):
            raise ValueError(f"Invalid schema_version: {self.schema_version!r}")
        if not CAMPAIGN_ID_RE.match(self.campaign_id):
            raise ValueError(f"Invalid campaign_id: {self.campaign_id!r}")
        if self.run_id is not None:
            if not RUN_ID_RE.match(self.run_id):
                raise ValueError(f"Invalid run_id: {self.run_id!r}")
            if self.attempt is None:
                raise ValueError(
                    "ProvenanceBundleIR.attempt (>= 1) is required when run_id is set"
                )
            _check_int(self.attempt, "ProvenanceBundleIR.attempt", minimum=1)
            if self.env_hash is None or not ENV_HASH_RE.match(self.env_hash):
                raise ValueError(
                    f"Valid env_hash is required when run_id is set: {self.env_hash!r}"
                )
            if self.experiment_spec_hash is None or not ENV_HASH_RE.match(
                self.experiment_spec_hash
            ):
                raise ValueError(
                    "Valid experiment_spec_hash is required when run_id is set: "
                    f"{self.experiment_spec_hash!r}"
                )
        else:
            if self.attempt is not None:
                _check_int(self.attempt, "ProvenanceBundleIR.attempt", minimum=1)
            if self.env_hash is not None and not ENV_HASH_RE.match(self.env_hash):
                raise ValueError(f"Invalid env_hash: {self.env_hash!r}")
            if self.experiment_spec_hash is not None and not ENV_HASH_RE.match(
                self.experiment_spec_hash
            ):
                raise ValueError(f"Invalid experiment_spec_hash: {self.experiment_spec_hash!r}")
        parents = _freeze_str_tuple(self.parent_run_ids, "ProvenanceBundleIR.parent_run_ids")
        for pid in parents:
            if not RUN_ID_RE.match(pid):
                raise ValueError(f"Invalid parent_run_id: {pid!r}")
        object.__setattr__(self, "lockfile_refs", tuple(self.lockfile_refs))
        object.__setattr__(
            self,
            "input_artifact_ids",
            _freeze_str_tuple(self.input_artifact_ids, "ProvenanceBundleIR.input_artifact_ids"),
        )
        object.__setattr__(
            self,
            "output_artifact_ids",
            _freeze_str_tuple(self.output_artifact_ids, "ProvenanceBundleIR.output_artifact_ids"),
        )
        object.__setattr__(self, "parent_run_ids", parents)
        object.__setattr__(self, "decision_metadata", FrozenMap(self.decision_metadata))
        object.__setattr__(self, "extensions", freeze_extensions(self.extensions))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "campaign_id": self.campaign_id,
            "run_id": self.run_id,
            "attempt": self.attempt,
            "env_hash": self.env_hash,
            "experiment_spec_hash": self.experiment_spec_hash,
            "hardware_snapshot": (
                self.hardware_snapshot.to_dict() if self.hardware_snapshot is not None else None
            ),
            "lockfile_refs": [a.to_dict() for a in self.lockfile_refs],
            "git_repo_url": self.git_repo_url,
            "git_commit_sha": self.git_commit_sha,
            "git_dirty": self.git_dirty,
            "git_patch_artifact_id": self.git_patch_artifact_id,
            "resolved_ir_artifact_id": self.resolved_ir_artifact_id,
            "input_artifact_ids": list(self.input_artifact_ids),
            "output_artifact_ids": list(self.output_artifact_ids),
            "parent_run_ids": list(self.parent_run_ids),
            "decision_driver": self.decision_driver,
            "decision_metadata": unfreeze_value(self.decision_metadata),
            "ro_crate_artifact_id": self.ro_crate_artifact_id,
            "ramble_version": self.ramble_version,
            "created_at_utc": self.created_at_utc,
            "extensions": unfreeze_value(self.extensions),
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        mode: ValidationMode = ValidationMode.STRICT,
        unknown_bucket: str | None = None,
    ) -> ProvenanceBundleIR:
        bucket = unknown_bucket or _unknown_bucket_from_version(
            data.get("schema_version") if isinstance(data.get("schema_version"), str) else None
        )
        fields_set = frozenset(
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
        known = _prepare_dict(
            data,
            fields_set,
            frozenset({"schema_version", "campaign_id"}),
            type_name="ProvenanceBundleIR",
            mode=mode,
            unknown_bucket=bucket,
            has_extensions=True,
        )
        if known.get("hardware_snapshot") is not None and not isinstance(
            known["hardware_snapshot"], HardwareTopologyIR
        ):
            known["hardware_snapshot"] = HardwareTopologyIR.from_dict(
                known["hardware_snapshot"], mode=mode, unknown_bucket=bucket
            )
        if "lockfile_refs" in known:
            known["lockfile_refs"] = tuple(
                (
                    a
                    if isinstance(a, ArtifactRefIR)
                    else ArtifactRefIR.from_dict(a, mode=mode, unknown_bucket=bucket)
                )
                for a in known["lockfile_refs"]
            )
        return cls(**known)


@dataclass(frozen=True, slots=True)
class ExperimentIR:
    """(11/12) Immutable logical experiment specification stable across physical retries."""

    campaign_id: str
    run_id: str
    name: str
    workload: WorkloadIR
    system: SystemProfileIR
    environment: EnvironmentStackIR
    env_hash: str
    resources: ResourceRequestIR = field(default_factory=ResourceRequestIR)
    params: Mapping[str, JSONValue] = field(default_factory=FrozenMap)
    modifiers: tuple[ModifierIR, ...] = ()
    assertions: tuple[AssertionIR, ...] = ()
    retry_policy: RetryPolicyIR = field(default_factory=RetryPolicyIR)
    execution_plan: ExecutionPlanIR | None = None
    parent_run_id: str | None = None
    stage_name: str | None = None
    repeat_index: int = 0
    experiment_spec_hash: str | None = None
    tags: Mapping[str, str] = field(default_factory=FrozenMap)
    v1_compat: V1CompatMetadataIR | None = None
    schema_version: str = IR_SCHEMA_VERSION
    extensions: Mapping[str, Mapping[str, JSONValue]] = field(default_factory=FrozenMap)

    def __post_init__(self) -> None:
        if not SEMVER_RE.match(self.schema_version):
            raise ValueError(f"Invalid schema_version: {self.schema_version!r}")
        if not CAMPAIGN_ID_RE.match(self.campaign_id):
            raise ValueError(f"Invalid campaign_id: {self.campaign_id!r}")
        if not RUN_ID_RE.match(self.run_id):
            raise ValueError(f"Invalid run_id: {self.run_id!r}")
        _check_non_empty_str(self.name, "ExperimentIR.name")
        if self.env_hash != self.environment.env_hash:
            raise ValueError(
                f"ExperimentIR.env_hash ({self.env_hash}) != "
                f"environment.env_hash ({self.environment.env_hash})"
            )
        if self.parent_run_id is not None and not RUN_ID_RE.match(self.parent_run_id):
            raise ValueError(f"Invalid parent_run_id: {self.parent_run_id!r}")
        if self.experiment_spec_hash is not None and not ENV_HASH_RE.match(
            self.experiment_spec_hash
        ):
            raise ValueError(f"Invalid experiment_spec_hash: {self.experiment_spec_hash!r}")
        _check_int(self.repeat_index, "ExperimentIR.repeat_index", minimum=0)
        object.__setattr__(self, "params", FrozenMap(self.params))
        object.__setattr__(self, "modifiers", tuple(self.modifiers))
        object.__setattr__(self, "assertions", tuple(self.assertions))
        object.__setattr__(self, "tags", _freeze_str_map(self.tags, "ExperimentIR.tags"))
        object.__setattr__(self, "extensions", freeze_extensions(self.extensions))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "campaign_id": self.campaign_id,
            "run_id": self.run_id,
            "name": self.name,
            "workload": self.workload.to_dict(),
            "system": self.system.to_dict(),
            "environment": self.environment.to_dict(),
            "env_hash": self.env_hash,
            "resources": self.resources.to_dict(),
            "params": unfreeze_value(self.params),
            "modifiers": [m.to_dict() for m in self.modifiers],
            "assertions": [a.to_dict() for a in self.assertions],
            "retry_policy": self.retry_policy.to_dict(),
            "execution_plan": (
                self.execution_plan.to_dict() if self.execution_plan is not None else None
            ),
            "parent_run_id": self.parent_run_id,
            "stage_name": self.stage_name,
            "repeat_index": self.repeat_index,
            "experiment_spec_hash": self.experiment_spec_hash,
            "tags": unfreeze_value(self.tags),
            "v1_compat": self.v1_compat.to_dict() if self.v1_compat is not None else None,
            "extensions": unfreeze_value(self.extensions),
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        mode: ValidationMode = ValidationMode.STRICT,
        unknown_bucket: str | None = None,
    ) -> ExperimentIR:
        bucket = unknown_bucket or _unknown_bucket_from_version(
            data.get("schema_version") if isinstance(data.get("schema_version"), str) else None
        )
        fields_set = frozenset(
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
        known = _prepare_dict(
            data,
            fields_set,
            frozenset(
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
            ),
            type_name="ExperimentIR",
            mode=mode,
            unknown_bucket=bucket,
            has_extensions=True,
        )
        if not isinstance(known["workload"], WorkloadIR):
            known["workload"] = WorkloadIR.from_dict(
                known["workload"], mode=mode, unknown_bucket=bucket
            )
        if not isinstance(known["system"], SystemProfileIR):
            known["system"] = SystemProfileIR.from_dict(
                known["system"], mode=mode, unknown_bucket=bucket
            )
        if not isinstance(known["environment"], EnvironmentStackIR):
            known["environment"] = EnvironmentStackIR.from_dict(
                known["environment"], mode=mode, unknown_bucket=bucket
            )
        if "resources" in known and not isinstance(known["resources"], ResourceRequestIR):
            known["resources"] = ResourceRequestIR.from_dict(
                known["resources"], mode=mode, unknown_bucket=bucket
            )
        if "modifiers" in known:
            known["modifiers"] = tuple(
                (
                    m
                    if isinstance(m, ModifierIR)
                    else ModifierIR.from_dict(m, mode=mode, unknown_bucket=bucket)
                )
                for m in known["modifiers"]
            )
        if "assertions" in known:
            known["assertions"] = tuple(
                (
                    a
                    if isinstance(a, AssertionIR)
                    else AssertionIR.from_dict(a, mode=mode, unknown_bucket=bucket)
                )
                for a in known["assertions"]
            )
        if "retry_policy" in known and not isinstance(known["retry_policy"], RetryPolicyIR):
            known["retry_policy"] = RetryPolicyIR.from_dict(
                known["retry_policy"], mode=mode, unknown_bucket=bucket
            )
        if known.get("execution_plan") is not None and not isinstance(
            known["execution_plan"], ExecutionPlanIR
        ):
            known["execution_plan"] = ExecutionPlanIR.from_dict(
                known["execution_plan"], mode=mode, unknown_bucket=bucket
            )
        if known.get("v1_compat") is not None and not isinstance(
            known["v1_compat"], V1CompatMetadataIR
        ):
            known["v1_compat"] = V1CompatMetadataIR.from_dict(
                known["v1_compat"], mode=mode, unknown_bucket=bucket
            )
        return cls(**known)


@dataclass(frozen=True, slots=True)
class CampaignIR:
    """(12/12) Top-level immutable campaign blueprint consumed by Frontier Engine & StateStore."""

    campaign_id: str
    name: str
    mode: CampaignMode = CampaignMode.MATRIX
    state_store_uri: str = ".ramble/state"
    materialize: MaterializationMode = MaterializationMode.EAGER
    systems: Mapping[str, SystemProfileIR] = field(default_factory=FrozenMap)
    shared_environments: Mapping[str, EnvironmentStackIR] = field(default_factory=FrozenMap)
    shared_inputs: tuple[ArtifactRefIR, ...] = ()
    experiments: tuple[ExperimentIR, ...] = ()
    dependency_edges: tuple[DependencyEdgeIR, ...] = ()
    policy: PolicySpecIR | None = None
    campaign_assertions: tuple[AssertionIR, ...] = ()
    default_retry_policy: RetryPolicyIR = field(default_factory=RetryPolicyIR)
    global_modifiers: tuple[ModifierIR, ...] = ()
    provenance: ProvenanceBundleIR | None = None
    ir_hash: str | None = None
    created_at_utc: str | None = None
    tags: Mapping[str, str] = field(default_factory=FrozenMap)
    v1_compat: V1CompatMetadataIR | None = None
    schema_version: str = IR_SCHEMA_VERSION
    extensions: Mapping[str, Mapping[str, JSONValue]] = field(default_factory=FrozenMap)

    def __post_init__(self) -> None:
        if not SEMVER_RE.match(self.schema_version):
            raise ValueError(f"Invalid schema_version: {self.schema_version!r}")
        if not CAMPAIGN_ID_RE.match(self.campaign_id):
            raise ValueError(f"Invalid campaign_id: {self.campaign_id!r}")
        _check_non_empty_str(self.name, "CampaignIR.name")
        _check_non_empty_str(self.state_store_uri, "CampaignIR.state_store_uri")
        mode_val = CampaignMode(self.mode)
        mat_val = MaterializationMode(self.materialize)
        object.__setattr__(self, "mode", mode_val)
        object.__setattr__(self, "materialize", mat_val)
        if mode_val == CampaignMode.POLICY and self.policy is None:
            raise ValueError("CampaignIR with mode=POLICY requires a PolicySpecIR")
        if self.ir_hash is not None and not ENV_HASH_RE.match(self.ir_hash):
            raise ValueError(f"Invalid ir_hash: {self.ir_hash!r}")
        experiments_t = tuple(self.experiments)
        for exp in experiments_t:
            if exp.campaign_id != self.campaign_id:
                raise ValueError(f"ExperimentIR {exp.run_id} campaign_id mismatch")
        assertions_t = tuple(self.campaign_assertions)
        for assertion in assertions_t:
            if assertion.scope != AssertionScope.CAMPAIGN:
                raise ValueError(
                    f"Campaign assertion {assertion.name!r} must have scope='campaign'"
                )
        object.__setattr__(self, "systems", FrozenMap(self.systems))
        object.__setattr__(self, "shared_environments", FrozenMap(self.shared_environments))
        object.__setattr__(self, "shared_inputs", tuple(self.shared_inputs))
        object.__setattr__(self, "experiments", experiments_t)
        object.__setattr__(self, "dependency_edges", tuple(self.dependency_edges))
        object.__setattr__(self, "campaign_assertions", assertions_t)
        object.__setattr__(self, "global_modifiers", tuple(self.global_modifiers))
        object.__setattr__(self, "tags", _freeze_str_map(self.tags, "CampaignIR.tags"))
        object.__setattr__(self, "extensions", freeze_extensions(self.extensions))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "campaign_id": self.campaign_id,
            "name": self.name,
            "mode": self.mode.value,
            "state_store_uri": self.state_store_uri,
            "materialize": self.materialize.value,
            "systems": {k: v.to_dict() for k, v in self.systems.items()},
            "shared_environments": {k: v.to_dict() for k, v in self.shared_environments.items()},
            "shared_inputs": [a.to_dict() for a in self.shared_inputs],
            "experiments": [e.to_dict() for e in self.experiments],
            "dependency_edges": [d.to_dict() for d in self.dependency_edges],
            "policy": self.policy.to_dict() if self.policy is not None else None,
            "campaign_assertions": [a.to_dict() for a in self.campaign_assertions],
            "default_retry_policy": self.default_retry_policy.to_dict(),
            "global_modifiers": [m.to_dict() for m in self.global_modifiers],
            "provenance": self.provenance.to_dict() if self.provenance is not None else None,
            "ir_hash": self.ir_hash,
            "created_at_utc": self.created_at_utc,
            "tags": unfreeze_value(self.tags),
            "v1_compat": self.v1_compat.to_dict() if self.v1_compat is not None else None,
            "extensions": unfreeze_value(self.extensions),
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        mode: ValidationMode = ValidationMode.STRICT,
        unknown_bucket: str | None = None,
    ) -> CampaignIR:
        bucket = unknown_bucket or _unknown_bucket_from_version(
            data.get("schema_version") if isinstance(data.get("schema_version"), str) else None
        )
        fields_set = frozenset(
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
        known = _prepare_dict(
            data,
            fields_set,
            frozenset(
                {
                    "schema_version",
                    "campaign_id",
                    "name",
                    "mode",
                    "state_store_uri",
                    "materialize",
                }
            ),
            type_name="CampaignIR",
            mode=mode,
            unknown_bucket=bucket,
            has_extensions=True,
        )
        known["mode"] = CampaignMode(known["mode"])
        known["materialize"] = MaterializationMode(known["materialize"])
        if "systems" in known:
            known["systems"] = {
                str(k): (
                    v
                    if isinstance(v, SystemProfileIR)
                    else SystemProfileIR.from_dict(v, mode=mode, unknown_bucket=bucket)
                )
                for k, v in known["systems"].items()
            }
        if "shared_environments" in known:
            known["shared_environments"] = {
                str(k): (
                    v
                    if isinstance(v, EnvironmentStackIR)
                    else EnvironmentStackIR.from_dict(v, mode=mode, unknown_bucket=bucket)
                )
                for k, v in known["shared_environments"].items()
            }
        if "shared_inputs" in known:
            known["shared_inputs"] = tuple(
                (
                    a
                    if isinstance(a, ArtifactRefIR)
                    else ArtifactRefIR.from_dict(a, mode=mode, unknown_bucket=bucket)
                )
                for a in known["shared_inputs"]
            )
        if "experiments" in known:
            known["experiments"] = tuple(
                (
                    e
                    if isinstance(e, ExperimentIR)
                    else ExperimentIR.from_dict(e, mode=mode, unknown_bucket=bucket)
                )
                for e in known["experiments"]
            )
        if "dependency_edges" in known:
            known["dependency_edges"] = tuple(
                (
                    d
                    if isinstance(d, DependencyEdgeIR)
                    else DependencyEdgeIR.from_dict(d, mode=mode, unknown_bucket=bucket)
                )
                for d in known["dependency_edges"]
            )
        if known.get("policy") is not None and not isinstance(known["policy"], PolicySpecIR):
            known["policy"] = PolicySpecIR.from_dict(
                known["policy"], mode=mode, unknown_bucket=bucket
            )
        if "campaign_assertions" in known:
            known["campaign_assertions"] = tuple(
                (
                    a
                    if isinstance(a, AssertionIR)
                    else AssertionIR.from_dict(a, mode=mode, unknown_bucket=bucket)
                )
                for a in known["campaign_assertions"]
            )
        if "default_retry_policy" in known and not isinstance(
            known["default_retry_policy"], RetryPolicyIR
        ):
            known["default_retry_policy"] = RetryPolicyIR.from_dict(
                known["default_retry_policy"], mode=mode, unknown_bucket=bucket
            )
        if "global_modifiers" in known:
            known["global_modifiers"] = tuple(
                (
                    m
                    if isinstance(m, ModifierIR)
                    else ModifierIR.from_dict(m, mode=mode, unknown_bucket=bucket)
                )
                for m in known["global_modifiers"]
            )
        if known.get("provenance") is not None and not isinstance(
            known["provenance"], ProvenanceBundleIR
        ):
            known["provenance"] = ProvenanceBundleIR.from_dict(
                known["provenance"], mode=mode, unknown_bucket=bucket
            )
        if known.get("v1_compat") is not None and not isinstance(
            known["v1_compat"], V1CompatMetadataIR
        ):
            known["v1_compat"] = V1CompatMetadataIR.from_dict(
                known["v1_compat"], mode=mode, unknown_bucket=bucket
            )
        return cls(**known)
