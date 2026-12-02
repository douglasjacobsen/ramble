# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Built-in pairwise `CompatibilityRule` plugins for `ramble.env` (RFC 003 Section 2.5)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol, runtime_checkable

from ramble.env.context import LayerContext
from ramble.env.types import EnvVarOp, LauncherFlag, MountSpec
from ramble.ir import LayerIR, LayerKind, SystemProfileIR


@runtime_checkable
class CompatibilityRule(Protocol):
    """Protocol for pairwise cross-layer compatibility rules (`ramble.env_compat_rules`)."""

    rule_id: str
    priority: int

    def matches(
        self,
        outer: LayerIR,
        inner: LayerIR,
        ctx: LayerContext,
        system: SystemProfileIR,
    ) -> bool:
        """Return True if this rule governs the `(outer, inner)` layer pair."""
        ...

    def apply_pre_resolve(
        self,
        outer: LayerIR,
        inner: LayerIR,
        ctx: LayerContext,
        system: SystemProfileIR,
    ) -> LayerContext:
        """Transform `ctx` before `inner.resolve_lock()` executes."""
        ...


class SpackPythonAbiIsolationRule:
    """Rule 1: `SpackLayer` + `PythonLayer[pip|uv]` ABI isolation & constraint pinning."""

    rule_id: str = "spack_python_abi_isolation"
    priority: int = 10

    def matches(
        self,
        outer: LayerIR,
        inner: LayerIR,
        ctx: LayerContext,
        system: SystemProfileIR,
    ) -> bool:
        return outer.kind == LayerKind.SPACK and inner.kind in (
            LayerKind.PYTHON_PIP,
            LayerKind.PYTHON_UV,
        )

    def apply_pre_resolve(
        self,
        outer: LayerIR,
        inner: LayerIR,
        ctx: LayerContext,
        system: SystemProfileIR,
    ) -> LayerContext:
        inner_spec = inner.spec
        sys_site = inner_spec.get("system_site_packages", "auto")
        build_iso = inner_spec.get("build_isolation", "auto")

        resolved_sys_site = True if sys_site == "auto" else bool(sys_site)
        resolved_build_iso = False if build_iso == "auto" else bool(build_iso)

        env_ops: list[EnvVarOp] = []
        tc = ctx.toolchain_paths
        tc_exports = (
            ("CC", tc.cc),
            ("CXX", tc.cxx),
            ("FC", tc.fc),
            ("MPICC", tc.mpicc),
            ("MPICXX", tc.mpicxx),
            ("CUDA_HOME", tc.cuda_home),
            ("ROCM_PATH", tc.rocm_path),
        )
        for var_name, val in tc_exports:
            if val:
                env_ops.append(
                    EnvVarOp(
                        name=var_name,
                        op="set",
                        value=val,
                        stage="build",
                        owner_layer=self.rule_id,
                    )
                )
        env_ops.extend(
            EnvVarOp(
                name="CMAKE_PREFIX_PATH",
                op="prepend_path",
                value=prefix,
                stage="build",
                owner_layer=self.rule_id,
            )
            for prefix in tc.prefix_paths
        )
        env_ops.extend(
            EnvVarOp(
                name="PKG_CONFIG_PATH",
                op="prepend_path",
                value=pkg_dir,
                stage="build",
                owner_layer=self.rule_id,
            )
            for pkg_dir in tc.pkg_config_paths
        )
        if ctx.air_gapped or system.air_gapped:
            env_ops.append(
                EnvVarOp(
                    name="PIP_NO_INDEX",
                    op="set",
                    value="1",
                    stage="build",
                    owner_layer=self.rule_id,
                )
            )
            env_ops.append(
                EnvVarOp(
                    name="UV_OFFLINE",
                    op="set",
                    value="1",
                    stage="both",
                    owner_layer=self.rule_id,
                )
            )
            wheelhouse = inner_spec.get("offline_wheelhouse")
            if isinstance(wheelhouse, str) and wheelhouse:
                env_ops.append(
                    EnvVarOp(
                        name="PIP_FIND_LINKS",
                        op="set",
                        value=wheelhouse,
                        stage="build",
                        owner_layer=self.rule_id,
                    )
                )

        spack_py_pins = tuple(str(p) for p in ctx.metadata.get("spack_py_packages", ()))
        directives: dict[str, Any] = {
            "python.system_site_packages": resolved_sys_site,
            "python.build_isolation": resolved_build_iso,
            "python.spack_abi_isolated": True,
            "python.spack_constraints": spack_py_pins,
        }
        return ctx.derive(
            add_env_vars=env_ops,
            update_compat_directives=directives,
        )


class ContainerPythonNestedOverlayRule:
    """Rule 2: `ContainerLayer` + `PythonLayer[uv|pip]` in-container overlay & squashfs."""

    rule_id: str = "container_python_nested_overlay"
    priority: int = 20

    def matches(
        self,
        outer: LayerIR,
        inner: LayerIR,
        ctx: LayerContext,
        system: SystemProfileIR,
    ) -> bool:
        return outer.kind == LayerKind.CONTAINER and inner.kind in (
            LayerKind.PYTHON_UV,
            LayerKind.PYTHON_PIP,
        )

    def apply_pre_resolve(
        self,
        outer: LayerIR,
        inner: LayerIR,
        ctx: LayerContext,
        system: SystemProfileIR,
    ) -> LayerContext:
        inner_spec = inner.spec
        sys_site = inner_spec.get("system_site_packages", "auto")
        build_iso = inner_spec.get("build_isolation", "auto")
        overlay_target = str(inner_spec.get("install_dir") or "/opt/ramble/py-overlay")
        default_layout = "squashfs" if system.workflow_manager in ("slurm", "flux") else "dir"
        venv_layout = str(inner_spec.get("venv_layout") or default_layout)

        resolved_sys_site = True if sys_site == "auto" else bool(sys_site)
        resolved_build_iso = False if build_iso == "auto" else bool(build_iso)

        env_ops = [
            EnvVarOp(
                name="VIRTUAL_ENV",
                op="set",
                value=overlay_target,
                stage="runtime",
                owner_layer=self.rule_id,
            ),
            EnvVarOp(
                name="PATH",
                op="prepend_path",
                value=f"{overlay_target}/bin",
                stage="runtime",
                owner_layer=self.rule_id,
            ),
            EnvVarOp(
                name="PYTHONNOUSERSITE",
                op="set",
                value="1",
                stage="both",
                owner_layer=self.rule_id,
            ),
            EnvVarOp(
                name="UV_OFFLINE",
                op="set",
                value="1",
                stage="runtime",
                owner_layer=self.rule_id,
            ),
        ]

        directives: dict[str, Any] = {
            "python.in_container_build": True,
            "python.overlay_target": overlay_target,
            "python.venv_layout": venv_layout,
            "python.system_site_packages": resolved_sys_site,
            "python.build_isolation": resolved_build_iso,
        }
        return ctx.derive(
            add_env_vars=env_ops,
            update_compat_directives=directives,
        )


class ContainerHostFabricInjectionRule:
    """Rule 3: `ContainerLayer` + `HostFabricLayer` typed mount/flag/env injection."""

    rule_id: str = "container_host_fabric_injection"
    priority: int = 15

    def matches(
        self,
        outer: LayerIR,
        inner: LayerIR,
        ctx: LayerContext,
        system: SystemProfileIR,
    ) -> bool:
        return outer.kind == LayerKind.CONTAINER and inner.kind == LayerKind.HOST_FABRIC

    def _resolve_provider(
        self, inner: LayerIR, system: SystemProfileIR, container_runtime: str
    ) -> str:
        provider = str(inner.spec.get("provider", "auto"))
        if provider != "auto":
            return provider
        interconnect = (system.hardware.interconnect or "").lower()
        if container_runtime == "k8s" or system.workflow_manager.startswith("k8s"):
            if "tcpxo" in interconnect:
                return "gcp_tcpxo"
            return "k8s"
        if "slingshot" in interconnect or "cxi" in interconnect:
            return "cray_mpich"
        if "tcpxo" in interconnect:
            return "gcp_tcpxo"
        if "efa" in interconnect:
            return "aws_efa"
        if "ib" in interconnect or "infiniband" in interconnect:
            return "ofi_nccl" if container_runtime in ("pyxis", "enroot") else "ucx"
        if container_runtime in ("pyxis", "enroot"):
            return "ofi_nccl"
        return "ucx"

    def apply_pre_resolve(
        self,
        outer: LayerIR,
        inner: LayerIR,
        ctx: LayerContext,
        system: SystemProfileIR,
    ) -> LayerContext:
        inject = bool(inner.spec.get("inject_into_container", True))
        if not inject:
            return ctx.derive(
                update_compat_directives={"host_fabric.injected_into_container": False}
            )

        container_runtime = str(
            ctx.metadata.get("container_runtime") or outer.spec.get("runtime") or "auto"
        )
        if container_runtime == "auto":
            if system.workflow_manager.startswith("k8s"):
                container_runtime = "k8s"
            elif system.workflow_manager in ("slurm_pyxis", "slurm"):
                container_runtime = "pyxis"
            else:
                container_runtime = "apptainer"

        provider = self._resolve_provider(inner, system, container_runtime)
        pmi_mode = str(inner.spec.get("pmi_mode", "pmix"))
        nccl_plugin = str(inner.spec.get("nccl_net_plugin") or "/opt/aws-ofi-nccl/lib")
        fi_provider = str(inner.spec.get("fi_provider") or "efa")
        tmpfs_shm_mb = inner.spec.get("tmpfs_shm_mb")

        mounts: list[MountSpec] = []
        env_ops: list[EnvVarOp] = []
        flags: list[LauncherFlag] = []
        k8s_resources: dict[str, str] = {}
        k8s_annotations: dict[str, str] = {}

        if provider in ("ofi_nccl", "pyxis", "aws_efa") and container_runtime in (
            "pyxis",
            "enroot",
            "apptainer",
            "singularity",
        ):
            if container_runtime in ("pyxis", "enroot"):
                flags.append(
                    LauncherFlag(
                        backend="slurm",
                        scope="outer_launcher",
                        flag="--mpi",
                        value=pmi_mode if pmi_mode != "none" else "pmix",
                        merge_strategy="override",
                        owner_layer=self.rule_id,
                    )
                )
                flags.append(
                    LauncherFlag(
                        backend="pyxis",
                        scope="outer_launcher",
                        flag="--container-mounts",
                        value=f"{nccl_plugin}:/opt/ramble/fabric/ofi:ro",
                        merge_strategy="csv_join",
                        owner_layer=self.rule_id,
                    )
                )
            else:
                flags.append(
                    LauncherFlag(
                        backend="apptainer",
                        scope="container_runtime",
                        flag="--bind",
                        value=f"{nccl_plugin}:/opt/ramble/fabric/ofi:ro",
                        merge_strategy="append",
                        owner_layer=self.rule_id,
                    )
                )
            mounts.append(
                MountSpec(
                    source=nccl_plugin,
                    target="/opt/ramble/fabric/ofi",
                    mode="ro",
                    kind="bind",
                    stage="runtime",
                    owner_layer=self.rule_id,
                )
            )
            env_ops.extend(
                [
                    EnvVarOp(
                        name="LD_LIBRARY_PATH",
                        op="prepend_path",
                        value="/opt/ramble/fabric/ofi",
                        stage="runtime",
                        owner_layer=self.rule_id,
                    ),
                    EnvVarOp(
                        name="NCCL_NET_GDR_LEVEL",
                        op="set",
                        value="PIX",
                        stage="runtime",
                        owner_layer=self.rule_id,
                    ),
                    EnvVarOp(
                        name="NCCL_CROSS_NIC",
                        op="set",
                        value="1",
                        stage="runtime",
                        owner_layer=self.rule_id,
                    ),
                    EnvVarOp(
                        name="FI_PROVIDER",
                        op="set",
                        value=fi_provider,
                        stage="runtime",
                        owner_layer=self.rule_id,
                    ),
                ]
            )
        elif provider == "cray_mpich":
            flags.append(
                LauncherFlag(
                    backend="slurm",
                    scope="outer_launcher",
                    flag="--mpi",
                    value="cray_shasta",
                    merge_strategy="override",
                    owner_layer=self.rule_id,
                )
            )
            gpu_vendor = (system.hardware.gpu_vendor or "nvidia").lower()
            gpu_flag = "--rocm" if "amd" in gpu_vendor else "--nv"
            flags.append(
                LauncherFlag(
                    backend="apptainer",
                    scope="container_runtime",
                    flag=gpu_flag,
                    value=None,
                    merge_strategy="dedupe",
                    owner_layer=self.rule_id,
                )
            )
            mounts.extend(
                [
                    MountSpec(
                        source="/opt/cray/pe/mpich",
                        target="/opt/cray/pe/mpich",
                        mode="ro",
                        stage="runtime",
                        owner_layer=self.rule_id,
                    ),
                    MountSpec(
                        source="/opt/cray/libfabric",
                        target="/opt/cray/libfabric",
                        mode="ro",
                        stage="runtime",
                        owner_layer=self.rule_id,
                    ),
                    MountSpec(
                        source="/var/run/palsd",
                        target="/var/run/palsd",
                        mode="rw",
                        stage="runtime",
                        owner_layer=self.rule_id,
                    ),
                ]
            )
            env_ops.extend(
                [
                    EnvVarOp(
                        name="LD_LIBRARY_PATH",
                        op="prepend_path",
                        value=(
                            "/opt/cray/pe/mpich/default/ofi/gnu/lib:"
                            "/opt/cray/libfabric/default/lib64"
                        ),
                        stage="runtime",
                        owner_layer=self.rule_id,
                    ),
                    EnvVarOp(
                        name="MPICH_GPU_SUPPORT_ENABLED",
                        op="set",
                        value="1",
                        stage="runtime",
                        owner_layer=self.rule_id,
                    ),
                    EnvVarOp(
                        name="FI_CXI_RX_MATCH_MODE",
                        op="set",
                        value="software",
                        stage="runtime",
                        owner_layer=self.rule_id,
                    ),
                    EnvVarOp(
                        name="NCCL_NET_GDR_LEVEL",
                        op="set",
                        value="PHB",
                        stage="runtime",
                        owner_layer=self.rule_id,
                    ),
                ]
            )
        elif provider == "gcp_tcpxo":
            if container_runtime == "k8s":
                k8s_annotations["networking.gke.io/interfaces"] = "tcpxo"
                k8s_resources["networking.gke.io.networks/tcpxo"] = "1"
            else:
                flags.append(
                    LauncherFlag(
                        backend="pyxis",
                        scope="outer_launcher",
                        flag="--container-mounts",
                        value="/var/lib/tcpxo/lib64:/var/lib/tcpxo/lib64:ro",
                        merge_strategy="csv_join",
                        owner_layer=self.rule_id,
                    )
                )
            mounts.append(
                MountSpec(
                    source="/var/lib/tcpxo/lib64",
                    target="/var/lib/tcpxo/lib64",
                    mode="ro",
                    stage="runtime",
                    owner_layer=self.rule_id,
                )
            )
            mounts.append(
                MountSpec(
                    source="tmpfs",
                    target="/dev/shm",
                    mode="rw",
                    kind="tmpfs",
                    stage="runtime",
                    owner_layer=self.rule_id,
                    size_limit_mb=int(tmpfs_shm_mb) if isinstance(tmpfs_shm_mb, int) else 65536,
                )
            )
            env_ops.extend(
                [
                    EnvVarOp(
                        name="LD_LIBRARY_PATH",
                        op="prepend_path",
                        value="/var/lib/tcpxo/lib64",
                        stage="runtime",
                        owner_layer=self.rule_id,
                    ),
                    EnvVarOp(
                        name="NCCL_NET",
                        op="set",
                        value="FasTrak",
                        stage="runtime",
                        owner_layer=self.rule_id,
                    ),
                ]
            )
        elif provider == "ucx":
            flags.append(
                LauncherFlag(
                    backend="apptainer",
                    scope="container_runtime",
                    flag="--nv",
                    value=None,
                    merge_strategy="dedupe",
                    owner_layer=self.rule_id,
                )
            )
            flags.append(
                LauncherFlag(
                    backend="apptainer",
                    scope="container_runtime",
                    flag="--bind",
                    value="/dev/infiniband:/dev/infiniband:rw",
                    merge_strategy="append",
                    owner_layer=self.rule_id,
                )
            )
            mounts.append(
                MountSpec(
                    source="/dev/infiniband",
                    target="/dev/infiniband",
                    mode="rw",
                    kind="device",
                    stage="runtime",
                    owner_layer=self.rule_id,
                )
            )
            env_ops.extend(
                [
                    EnvVarOp(
                        name="UCX_TLS",
                        op="set",
                        value="rc,cuda_copy,cuda_ipc,sm,self",
                        stage="runtime",
                        owner_layer=self.rule_id,
                    ),
                    EnvVarOp(
                        name="UCX_NET_DEVICES",
                        op="set",
                        value="all",
                        stage="runtime",
                        owner_layer=self.rule_id,
                    ),
                ]
            )
        elif provider == "k8s" or container_runtime == "k8s":
            # K8s translates fabric into extended resources & emptyDir(/dev/shm); zero CLI flags
            if system.hardware.gpus_per_node > 0:
                k8s_resources["nvidia.com/gpu"] = str(system.hardware.gpus_per_node)
            if "efa" in (system.hardware.interconnect or "").lower():
                k8s_resources["vpc.amazonaws.com/efa"] = "4"
            extra_res = inner.spec.get("k8s_resources")
            if isinstance(extra_res, Mapping):
                for rk, rv in extra_res.items():
                    k8s_resources[str(rk)] = str(rv)
            mounts.append(
                MountSpec(
                    source="tmpfs",
                    target="/dev/shm",
                    mode="rw",
                    kind="tmpfs",
                    stage="runtime",
                    owner_layer=self.rule_id,
                    size_limit_mb=int(tmpfs_shm_mb) if isinstance(tmpfs_shm_mb, int) else 65536,
                )
            )
            env_ops.extend(
                [
                    EnvVarOp(
                        name="NCCL_DEBUG",
                        op="set",
                        value="WARN",
                        stage="runtime",
                        owner_layer=self.rule_id,
                    ),
                    EnvVarOp(
                        name="FI_EFA_USE_DEVICE_RDMA",
                        op="set",
                        value="1",
                        stage="runtime",
                        owner_layer=self.rule_id,
                    ),
                    EnvVarOp(
                        name="TORCH_NCCL_ASYNC_ERROR_HANDLING",
                        op="set",
                        value="1",
                        stage="runtime",
                        owner_layer=self.rule_id,
                    ),
                ]
            )

        directives: dict[str, Any] = {
            "host_fabric.injected_into_container": True,
            "host_fabric.resolved_provider": provider,
            "host_fabric.container_runtime": container_runtime,
        }
        if k8s_resources:
            directives["k8s.extended_resources"] = k8s_resources
        if k8s_annotations:
            directives["k8s.pod_annotations"] = k8s_annotations

        return ctx.derive(
            add_mounts=mounts,
            add_env_vars=env_ops,
            add_launcher_flags=flags,
            update_compat_directives=directives,
        )


class ModulesPythonToolchainCaptureRule:
    """Rule 4: `ModulesLayer` / `EessiLayer` + `PythonLayer` toolchain capture."""

    rule_id: str = "modules_python_toolchain_capture"
    priority: int = 25

    def matches(
        self,
        outer: LayerIR,
        inner: LayerIR,
        ctx: LayerContext,
        system: SystemProfileIR,
    ) -> bool:
        return outer.kind in (LayerKind.MODULES, LayerKind.EESSI) and inner.kind in (
            LayerKind.PYTHON_UV,
            LayerKind.PYTHON_PIP,
        )

    def apply_pre_resolve(
        self,
        outer: LayerIR,
        inner: LayerIR,
        ctx: LayerContext,
        system: SystemProfileIR,
    ) -> LayerContext:
        tc = ctx.toolchain_paths
        has_hpc_toolchain = bool(tc.mpicc or tc.mpi_home or tc.cuda_home or tc.rocm_path)
        inner_spec = inner.spec
        sys_site = inner_spec.get("system_site_packages", "auto")
        build_iso = inner_spec.get("build_isolation", "auto")

        resolved_sys_site = has_hpc_toolchain if sys_site == "auto" else bool(sys_site)
        resolved_build_iso = (not has_hpc_toolchain) if build_iso == "auto" else bool(build_iso)

        env_ops: list[EnvVarOp] = []
        for var_name, val in (
            ("CC", tc.cc),
            ("CXX", tc.cxx),
            ("MPICC", tc.mpicc),
            ("MPICXX", tc.mpicxx),
            ("CUDA_HOME", tc.cuda_home),
            ("ROCM_PATH", tc.rocm_path),
        ):
            if val:
                env_ops.append(
                    EnvVarOp(
                        name=var_name,
                        op="set",
                        value=val,
                        stage="build",
                        owner_layer=self.rule_id,
                    )
                )
        env_ops.extend(
            EnvVarOp(
                name="LD_LIBRARY_PATH",
                op="prepend_path",
                value=lib_dir,
                stage="both",
                owner_layer=self.rule_id,
            )
            for lib_dir in tc.ld_library_paths
        )
        return ctx.derive(
            add_env_vars=env_ops,
            update_compat_directives={
                "python.system_site_packages": resolved_sys_site,
                "python.build_isolation": resolved_build_iso,
                "modules.toolchain_captured": True,
            },
        )


BUILTIN_COMPAT_RULES: dict[str, type[Any]] = {
    "spack_python_abi_isolation": SpackPythonAbiIsolationRule,
    "container_python_nested_overlay": ContainerPythonNestedOverlayRule,
    # Alias matching ADR-08 shorthand
    "container_python_in_container_build": ContainerPythonNestedOverlayRule,
    "container_host_fabric_injection": ContainerHostFabricInjectionRule,
    # Alias matching ADR-08 shorthand
    "container_host_fabric_flags": ContainerHostFabricInjectionRule,
    "modules_python_toolchain_capture": ModulesPythonToolchainCaptureRule,
}


def default_compat_rules() -> tuple[CompatibilityRule, ...]:
    """Return the canonical ordered tuple of built-in pairwise compatibility rules."""
    rules: list[CompatibilityRule] = [
        SpackPythonAbiIsolationRule(),
        ContainerHostFabricInjectionRule(),
        ContainerPythonNestedOverlayRule(),
        ModulesPythonToolchainCaptureRule(),
    ]
    return tuple(sorted(rules, key=lambda r: (r.priority, r.rule_id)))


def resolve_compat_rule(name: str) -> CompatibilityRule:
    """Instantiate a built-in compatibility rule by canonical ID or alias."""
    cls = BUILTIN_COMPAT_RULES.get(name)
    if cls is None:
        raise KeyError(f"Unknown compatibility rule: {name!r}")
    return cls()
