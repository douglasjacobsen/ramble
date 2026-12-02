# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""`HostFabricLayer` — Pyxis/Cray-MPICH/OFI-NCCL/UCX/EFA/TCPXO fabric injection (ADR-08)."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from ramble.env.context import LayerContext
from ramble.env.layers.base import (
    BaseEnvironmentLayer,
    canonical_layer_digest,
    spec_seq,
    utc_now_iso,
)
from ramble.env.types import (
    EnvVarOp,
    LauncherFlag,
    LayerLockArtifact,
    LayerNamespace,
    LayerRole,
    MountSpec,
    ValidationDiagnostic,
)
from ramble.ir import LayerIR, LayerKind

_VALID_PROVIDERS = frozenset(
    {
        "auto",
        "pyxis",
        "cray_mpich",
        "ofi_nccl",
        "ucx",
        "aws_efa",
        "gcp_tcpxo",
        "nvidia_sharp",
        "k8s",
        "none",
    }
)
_VALID_MPI_ABI = frozenset({"mpich", "openmpi", "pmix", "none"})
_VALID_PMI_MODES = frozenset({"pmix", "pmi2", "cray_pals", "hydra", "none"})


class HostFabricLayer(BaseEnvironmentLayer):
    """Middle fabric layer injecting interconnect mounts, env vars, and scheduler flags."""

    layer_kind: LayerKind = LayerKind.HOST_FABRIC
    namespace: LayerNamespace = "host_fabric"
    allowed_roles: frozenset[LayerRole] = frozenset({LayerRole.FABRIC})

    def validate_spec(
        self,
        spec: LayerIR,
        parent_ctx: LayerContext | None,
    ) -> list[ValidationDiagnostic]:
        diagnostics = super().validate_spec(spec, parent_ctx)
        provider = str(spec.spec.get("provider", "auto"))
        if provider not in _VALID_PROVIDERS:
            diagnostics.append(
                ValidationDiagnostic(
                    severity="error",
                    layer_name=spec.name,
                    code="E_FABRIC_INVALID_PROVIDER",
                    message=(
                        f"Unsupported host_fabric provider {provider!r} in layer {spec.name!r}."
                    ),
                    remediation=f"Choose one of: {', '.join(sorted(_VALID_PROVIDERS))}.",
                )
            )
        mpi_abi = str(spec.spec.get("mpi_abi", "none"))
        if mpi_abi not in _VALID_MPI_ABI:
            diagnostics.append(
                ValidationDiagnostic(
                    severity="error",
                    layer_name=spec.name,
                    code="E_FABRIC_INVALID_MPI_ABI",
                    message=f"Unsupported mpi_abi {mpi_abi!r} in layer {spec.name!r}.",
                )
            )
        pmi_mode = str(spec.spec.get("pmi_mode", "pmix"))
        if pmi_mode not in _VALID_PMI_MODES:
            diagnostics.append(
                ValidationDiagnostic(
                    severity="error",
                    layer_name=spec.name,
                    code="E_FABRIC_INVALID_PMI_MODE",
                    message=f"Unsupported pmi_mode {pmi_mode!r} in layer {spec.name!r}.",
                )
            )
        return diagnostics

    def resolve_lock(
        self,
        spec: LayerIR,
        parent_ctx: LayerContext,
        workdir: Path,
    ) -> tuple[LayerLockArtifact, LayerContext]:
        workdir.mkdir(parents=True, exist_ok=True)
        resolved_provider = str(
            parent_ctx.compat_directives.get("host_fabric.resolved_provider")
            or spec.spec.get("provider", "auto")
        )
        pmi_mode = str(spec.spec.get("pmi_mode", "pmix"))
        mpi_abi = str(spec.spec.get("mpi_abi", "none"))
        injected_by_rule = bool(
            parent_ctx.compat_directives.get("host_fabric.injected_into_container", False)
        )

        mounts: list[MountSpec] = []
        env_ops: list[EnvVarOp] = []
        flags: list[LauncherFlag] = []

        # Explicit user-declared host_lib_dirs and device_mounts
        host_lib_dirs = spec_seq(spec.spec, "host_lib_dirs")
        device_mounts = spec_seq(spec.spec, "device_mounts")
        for lib_dir in host_lib_dirs:
            lib_path = str(lib_dir)
            mounts.append(
                MountSpec(
                    source=lib_path,
                    target=lib_path,
                    mode="ro",
                    kind="bind",
                    stage="runtime",
                    owner_layer=spec.name,
                )
            )
            env_ops.append(
                EnvVarOp(
                    name="LD_LIBRARY_PATH",
                    op="prepend_path",
                    value=lib_path,
                    stage="runtime",
                    owner_layer=spec.name,
                )
            )

        for dev in device_mounts:
            dev_path = str(dev)
            mounts.append(
                MountSpec(
                    source=dev_path,
                    target=dev_path,
                    mode="rw",
                    kind="device",
                    stage="runtime",
                    owner_layer=spec.name,
                )
            )

        # Bare-metal (non-container) fabric injection when rule 3 did not already handle container
        if not injected_by_rule and resolved_provider != "none":
            if resolved_provider in ("cray_mpich",):
                flags.append(
                    LauncherFlag(
                        backend="slurm",
                        scope="outer_launcher",
                        flag="--mpi",
                        value="cray_shasta",
                        merge_strategy="override",
                        owner_layer=spec.name,
                    )
                )
                env_ops.append(
                    EnvVarOp(
                        name="MPICH_GPU_SUPPORT_ENABLED",
                        op="set",
                        value="1",
                        stage="runtime",
                        owner_layer=spec.name,
                    )
                )
            elif resolved_provider in ("ofi_nccl", "aws_efa", "pyxis"):
                if pmi_mode != "none":
                    flags.append(
                        LauncherFlag(
                            backend="slurm",
                            scope="outer_launcher",
                            flag="--mpi",
                            value=pmi_mode,
                            merge_strategy="override",
                            owner_layer=spec.name,
                        )
                    )
                nccl_plugin = spec.spec.get("nccl_net_plugin")
                if isinstance(nccl_plugin, str) and nccl_plugin:
                    env_ops.append(
                        EnvVarOp(
                            name="LD_LIBRARY_PATH",
                            op="prepend_path",
                            value=nccl_plugin,
                            stage="runtime",
                            owner_layer=spec.name,
                        )
                    )
                env_ops.append(
                    EnvVarOp(
                        name="NCCL_CROSS_NIC",
                        op="set",
                        value="1",
                        stage="runtime",
                        owner_layer=spec.name,
                    )
                )
            elif resolved_provider == "ucx":
                env_ops.extend(
                    [
                        EnvVarOp(
                            name="UCX_TLS",
                            op="set",
                            value="rc,cuda_copy,cuda_ipc,sm,self",
                            stage="runtime",
                            owner_layer=spec.name,
                        ),
                        EnvVarOp(
                            name="UCX_NET_DEVICES",
                            op="set",
                            value="all",
                            stage="runtime",
                            owner_layer=spec.name,
                        ),
                    ]
                )

        # Explicit user env_overrides take highest precedence
        raw_overrides = spec.spec.get("env_overrides")
        if isinstance(raw_overrides, Mapping):
            for k, v in sorted(raw_overrides.items()):
                env_ops.append(
                    EnvVarOp(
                        name=str(k),
                        op="set",
                        value=str(v),
                        stage="runtime",
                        owner_layer=spec.name,
                    )
                )

        payload: dict[str, Any] = {
            "provider": resolved_provider,
            "mpi_abi": mpi_abi,
            "pmi_mode": pmi_mode,
            "nccl_net_plugin": spec.spec.get("nccl_net_plugin"),
            "host_lib_dirs": list(host_lib_dirs),
            "device_mounts": list(device_mounts),
            "env_overrides": (
                dict(sorted(raw_overrides.items())) if isinstance(raw_overrides, Mapping) else {}
            ),
            "injected_into_container": injected_by_rule,
        }
        digest = canonical_layer_digest("host_fabric", payload)
        snapshot_text = json.dumps(payload, sort_keys=True, indent=2)
        (workdir / "host_fabric_lock.json").write_text(snapshot_text, encoding="utf-8")

        lock = LayerLockArtifact(
            layer_name=spec.name,
            layer_kind=self.layer_kind,
            namespace=self.namespace,
            digest=digest,
            lock_format="host-fabric-snapshot",
            canonical_payload=payload,
            captured_at=utc_now_iso(),
            raw_content=snapshot_text,
            raw_filename="host_fabric_lock.json",
        )
        next_ctx = parent_ctx.derive(
            add_mounts=mounts,
            add_env_vars=env_ops,
            add_launcher_flags=flags,
            update_metadata={
                "host_fabric_provider": resolved_provider,
                "host_fabric_pmi_mode": pmi_mode,
            },
        )
        return lock, next_ctx

    def materialize(
        self,
        spec: LayerIR,
        lock: LayerLockArtifact,
        parent_ctx: LayerContext,
        target_dir: Path,
        *,
        mode: Literal["eager", "lazy"] = "eager",
    ) -> LayerContext:
        target_dir.mkdir(parents=True, exist_ok=True)
        (target_dir / "host_fabric_lock.json").write_text(
            lock.raw_content or json.dumps(dict(lock.canonical_payload), sort_keys=True, indent=2),
            encoding="utf-8",
        )
        return parent_ctx

    def contribute_to_plan(
        self,
        lock: LayerLockArtifact,
        runtime_ctx: LayerContext,
        plan_builder: Any,
    ) -> None:
        super().contribute_to_plan(lock, runtime_ctx, plan_builder)
        # Also contribute mounts/env/flags produced by container_host_fabric_injection rule
        rule_owner = "container_host_fabric_injection"
        for m in runtime_ctx.mounts:
            if m.owner_layer == rule_owner and m.stage in ("runtime", "both"):
                plan_builder.add_mount(m)
        for e in runtime_ctx.env_vars:
            if e.owner_layer == rule_owner and e.stage in ("runtime", "both"):
                plan_builder.add_env(e)
        for f in runtime_ctx.launcher_flags:
            if f.owner_layer == rule_owner:
                plan_builder.add_launcher_flag(f)

        k8s_res = runtime_ctx.compat_directives.get("k8s.extended_resources")
        if isinstance(k8s_res, Mapping) and k8s_res:
            plan_builder.add_k8s_extended_resources(k8s_res)
        pmi_mode = runtime_ctx.metadata.get("host_fabric_pmi_mode")
        if isinstance(pmi_mode, str) and pmi_mode and pmi_mode != "none":
            plan_builder.set_mpi_mode(pmi_mode)
