# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Core immutable data models for the nested `LayerContext` environment stack (ADR-08)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal

from ramble.ir import (
    IR_SCHEMA_VERSION,
    EnvironmentStackIR,
    FrozenMap,
    LayerKind,
    MountSpecIR,
)

SCHEMA_VERSION: str = IR_SCHEMA_VERSION

LayerNamespace = Literal["container", "spack", "modules", "host_fabric", "python", "custom"]
MountMode = Literal["ro", "rw"]
MountKind = Literal["bind", "overlay_sqsh", "tmpfs", "pvc", "host_path", "device"]
MountPropagation = Literal["private", "rprivate", "slave", "rslave", "shared"]
StageScope = Literal["build", "runtime", "both"]
EnvOpKind = Literal["set", "prepend_path", "append_path", "unset", "set_default"]
LauncherBackend = Literal[
    "any",
    "slurm",
    "pyxis",
    "apptainer",
    "enroot",
    "podman",
    "docker",
    "flux",
    "k8s",
    "mpirun",
]
LauncherScope = Literal["outer_launcher", "container_runtime", "rank_wrapper"]
FlagMergeStrategy = Literal["append", "dedupe", "override", "csv_join"]
ExecWrapperKind = Literal[
    "container_exec",
    "spack_env",
    "module_load",
    "venv_activate",
    "prefix_argv",
]


class LayerRole(str, Enum):
    """Logical stack role determining valid outer-to-inner ordering."""

    BASE = "base"
    FABRIC = "fabric"
    OVERLAY = "overlay"


LAYER_KIND_ROLE: Mapping[LayerKind, LayerRole] = {
    LayerKind.CONTAINER: LayerRole.BASE,
    LayerKind.SPACK: LayerRole.BASE,
    LayerKind.MODULES: LayerRole.BASE,
    LayerKind.EESSI: LayerRole.BASE,
    LayerKind.USER_MANAGED: LayerRole.BASE,
    LayerKind.HOST_FABRIC: LayerRole.FABRIC,
    LayerKind.PYTHON_UV: LayerRole.OVERLAY,
    LayerKind.PYTHON_PIP: LayerRole.OVERLAY,
    LayerKind.GIT_OVERLAY: LayerRole.OVERLAY,
    LayerKind.CUSTOM: LayerRole.OVERLAY,
}

LAYER_KIND_NAMESPACE: Mapping[LayerKind, LayerNamespace] = {
    LayerKind.CONTAINER: "container",
    LayerKind.SPACK: "spack",
    LayerKind.MODULES: "modules",
    LayerKind.EESSI: "modules",
    LayerKind.USER_MANAGED: "custom",
    LayerKind.HOST_FABRIC: "host_fabric",
    LayerKind.PYTHON_UV: "python",
    LayerKind.PYTHON_PIP: "python",
    LayerKind.GIT_OVERLAY: "python",
    LayerKind.CUSTOM: "custom",
}

NAMESPACE_ALLOWED_KEYS: Mapping[str, frozenset[str]] = {
    "container": frozenset(
        {
            "image",
            "digest",
            "runtime",
            "sqsh_cache_dir",
            "pull_policy",
            "workdir",
            "mounts",
            "writable_tmpfs",
            "gpu_passthrough",
            "entrypoint_mode",
            "python_bin",
            "env_vars",
        }
    ),
    "spack": frozenset(
        {
            "spack_version",
            "specs",
            "packages",
            "compilers",
            "concretizer",
            "views",
            "mirrors",
            "lockfile",
            "external_env_dir",
            "env_name",
            "toolchain",
            "py_packages",
        }
    ),
    "modules": frozenset(
        {
            "manager",
            "modulepath",
            "purge",
            "loads",
            "swaps",
            "eessi_version",
            "eessi_cvmfs_prefix",
            "cvmfs_revision",
            "module_digests",
            "toolchain",
        }
    ),
    "host_fabric": frozenset(
        {
            "provider",
            "mpi_abi",
            "pmi_mode",
            "nccl_net_plugin",
            "host_lib_dirs",
            "device_mounts",
            "env_overrides",
            "inject_into_container",
            "fi_provider",
            "k8s_resources",
            "tmpfs_shm_mb",
        }
    ),
    "python": frozenset(
        {
            "manager",
            "python_version",
            "uv_lock",
            "pyproject",
            "requirements",
            "packages",
            "editable_paths",
            "git_overlay",
            "venv_layout",
            "system_site_packages",
            "build_isolation",
            "extra_index_urls",
            "offline_wheelhouse",
            "repo",
            "ref",
            "include_dirty_patch",
            "patch_sha256",
            "install_dir",
        }
    ),
    "custom": frozenset(
        {
            "description",
            "binaries",
            "env_vars",
            "toolchain",
            "repo",
            "ref",
            "include_dirty_patch",
            "editable_paths",
            "config",
        }
    ),
}


@dataclass(frozen=True)
class MountSpec:
    """Typed filesystem or device mount passed between layers and ExecutionPlan."""

    source: str
    target: str
    mode: MountMode = "ro"
    kind: MountKind = "bind"
    propagation: MountPropagation = "rprivate"
    optional: bool = False
    stage: StageScope = "both"
    owner_layer: str = ""
    size_limit_mb: int | None = None

    def to_ir(self) -> MountSpecIR:
        """Lower into RFC 001 canonical `MountSpecIR`."""
        ir_kind: Literal["bind", "tmpfs", "volume", "pvc"]
        if self.kind == "tmpfs":
            ir_kind = "tmpfs"
        elif self.kind == "pvc":
            ir_kind = "pvc"
        elif self.kind == "overlay_sqsh":
            ir_kind = "volume"
        else:
            ir_kind = "bind"
        return MountSpecIR(
            source=self.source,
            target=self.target,
            read_only=(self.mode == "ro"),
            kind=ir_kind,
        )

    @classmethod
    def from_ir(
        cls,
        mount_ir: MountSpecIR,
        *,
        stage: StageScope = "runtime",
        owner_layer: str = "",
    ) -> MountSpec:
        """Hydrate from RFC 001 `MountSpecIR`."""
        kind: MountKind
        if mount_ir.kind == "tmpfs":
            kind = "tmpfs"
        elif mount_ir.kind == "pvc":
            kind = "pvc"
        elif mount_ir.kind == "volume" and mount_ir.source.endswith(".sqsh"):
            kind = "overlay_sqsh"
        else:
            kind = "bind"
        return cls(
            source=mount_ir.source,
            target=mount_ir.target,
            mode="ro" if mount_ir.read_only else "rw",
            kind=kind,
            stage=stage,
            owner_layer=owner_layer,
        )


@dataclass(frozen=True)
class EnvVarOp:
    """Ordered, structured environment variable mutation."""

    name: str
    op: EnvOpKind = "set"
    value: str = ""
    separator: str = ":"
    export_to_container: bool = True
    sensitive: bool = False
    stage: StageScope = "both"
    owner_layer: str = ""


# Public alias matching ADR-08 shorthand
EnvOp = EnvVarOp


@dataclass(frozen=True)
class LauncherFlag:
    """Typed backend/runtime flag avoiding shell-string regex patching."""

    backend: LauncherBackend
    scope: LauncherScope
    flag: str
    value: str | None = None
    merge_strategy: FlagMergeStrategy = "override"
    owner_layer: str = ""

    def render_tokens(self) -> tuple[str, ...]:
        """Render flag into CLI argv tokens."""
        if self.value is None:
            return (self.flag,)
        if self.flag.startswith("--"):
            return (f"{self.flag}={self.value}",)
        return (self.flag, self.value)

    def render_str(self) -> str:
        """Render flag as a canonical single string for IR persistence."""
        if self.value is None:
            return self.flag
        if self.flag.startswith("--"):
            return f"{self.flag}={self.value}"
        return f"{self.flag} {self.value}"


@dataclass(frozen=True)
class ToolchainPaths:
    """Discovered executable and library paths exposed by outer layers to inner layers."""

    python_bin: str | None = None
    pip_bin: str | None = None
    uv_bin: str | None = None
    cc: str | None = None
    cxx: str | None = None
    fc: str | None = None
    nvcc: str | None = None
    mpi_home: str | None = None
    mpicc: str | None = None
    mpicxx: str | None = None
    cuda_home: str | None = None
    rocm_path: str | None = None
    cmake_bin: str | None = None
    prefix_paths: tuple[str, ...] = ()
    ld_library_paths: tuple[str, ...] = ()
    pkg_config_paths: tuple[str, ...] = ()
    site_packages_dirs: tuple[str, ...] = ()

    def to_ir_dict(self) -> dict[str, str]:
        """Project non-empty toolchain paths into canonical `str -> str` mapping for `LayerIR`."""
        result: dict[str, str] = {}
        scalar_fields = (
            "python_bin",
            "pip_bin",
            "uv_bin",
            "cc",
            "cxx",
            "fc",
            "nvcc",
            "mpi_home",
            "mpicc",
            "mpicxx",
            "cuda_home",
            "rocm_path",
            "cmake_bin",
        )
        for fname in scalar_fields:
            val = getattr(self, fname)
            if val:
                result[fname] = val
        list_fields = (
            "prefix_paths",
            "ld_library_paths",
            "pkg_config_paths",
            "site_packages_dirs",
        )
        for fname in list_fields:
            vals = getattr(self, fname)
            if vals:
                result[fname] = ":".join(vals)
        return result


@dataclass(frozen=True)
class CommandSpec:
    """Structured command invocation safe against shell injection."""

    argv: tuple[str, ...]
    cwd: str | None = None
    env: tuple[EnvVarOp, ...] = ()
    shell: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "argv", tuple(self.argv))
        object.__setattr__(self, "env", tuple(self.env))


@dataclass(frozen=True)
class ExecWrapper:
    """Composable build-time and/or runtime command wrapper contributed by a layer."""

    wrapper_id: str
    owner_layer: str
    kind: ExecWrapperKind
    stage: StageScope = "both"
    argv_prefix: tuple[str, ...] = ()
    shell_preamble: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=FrozenMap)

    def __post_init__(self) -> None:
        object.__setattr__(self, "argv_prefix", tuple(self.argv_prefix))
        object.__setattr__(self, "shell_preamble", tuple(self.shell_preamble))
        if not isinstance(self.metadata, FrozenMap):
            object.__setattr__(self, "metadata", FrozenMap(self.metadata))


@dataclass(frozen=True)
class LayerLockArtifact:
    """Immutable locked state of a single EnvironmentLayer."""

    layer_name: str
    layer_kind: LayerKind
    namespace: LayerNamespace
    digest: str
    lock_format: str
    canonical_payload: Mapping[str, Any]
    lock_artifact_id: str | None = None
    captured_at: str = ""
    raw_content: str | None = None
    raw_filename: str | None = None
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "layer_kind", LayerKind(self.layer_kind))
        if not isinstance(self.canonical_payload, FrozenMap):
            object.__setattr__(self, "canonical_payload", FrozenMap(self.canonical_payload))


@dataclass(frozen=True)
class ValidationDiagnostic:
    """Structured validation diagnostic emitted during EnvironmentStack validation."""

    severity: Literal["error", "warning"]
    layer_name: str
    code: str
    message: str
    remediation: str | None = None


@dataclass(frozen=True)
class ResolvedEnvStack:
    """Result of resolving and locking every layer in an EnvironmentStack."""

    stack_ir: EnvironmentStackIR
    locks: tuple[LayerLockArtifact, ...]
    applied_rules: tuple[str, ...]
    env_hash: str
    build_context: Any  # LayerContext (typed cleanly without circular import)
    runtime_context: Any  # LayerContext
