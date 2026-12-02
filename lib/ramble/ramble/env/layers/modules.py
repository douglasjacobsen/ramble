# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""`ModulesLayer` (`lmod`/`tcl`) and `EessiLayer` (`eessi`) base layers (ADR-08)."""

from __future__ import annotations

import json
import shlex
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
    ExecWrapper,
    LayerLockArtifact,
    LayerNamespace,
    LayerRole,
    ValidationDiagnostic,
)
from ramble.ir import LayerIR, LayerKind


class ModulesLayer(BaseEnvironmentLayer):
    """Base layer managing Lmod, Tcl environment modules, or EESSI CVMFS stacks."""

    layer_kind: LayerKind = LayerKind.MODULES
    namespace: LayerNamespace = "modules"
    allowed_roles: frozenset[LayerRole] = frozenset({LayerRole.BASE})

    def validate_spec(
        self,
        spec: LayerIR,
        parent_ctx: LayerContext | None,
    ) -> list[ValidationDiagnostic]:
        diagnostics = super().validate_spec(spec, parent_ctx)
        manager = str(spec.spec.get("manager", "lmod"))
        if manager not in ("lmod", "tcl", "eessi"):
            diagnostics.append(
                ValidationDiagnostic(
                    severity="error",
                    layer_name=spec.name,
                    code="E_MODULES_INVALID_MANAGER",
                    message=f"Unsupported module manager {manager!r} in layer {spec.name!r}.",
                    remediation="Choose one of: 'lmod', 'tcl', 'eessi'.",
                )
            )
        return diagnostics

    def _build_preamble(self, spec: LayerIR) -> list[str]:
        lines: list[str] = []
        manager = str(spec.spec.get("manager", "lmod"))
        if manager == "eessi" or self.layer_kind == LayerKind.EESSI:
            prefix = str(spec.spec.get("eessi_cvmfs_prefix") or "/cvmfs/software.eessi.io")
            version = str(spec.spec.get("eessi_version") or "2023.06")
            init_script = f"{prefix}/versions/{version}/init/bash"
            lines.append(f"source {shlex.quote(init_script)}")

        modulepath = spec_seq(spec.spec, "modulepath")
        lines.extend(f"module use {shlex.quote(str(mp))}" for mp in modulepath)

        if bool(spec.spec.get("purge", True)):
            lines.append("module purge")

        lines.extend(
            f"module load {shlex.quote(str(mod))}" for mod in spec_seq(spec.spec, "loads")
        )

        lines.extend(
            f"module swap {shlex.quote(str(swap[0]))} {shlex.quote(str(swap[1]))}"
            for swap in spec_seq(spec.spec, "swaps")
            if isinstance(swap, (list, tuple)) and len(swap) == 2
        )

        return lines

    def resolve_lock(
        self,
        spec: LayerIR,
        parent_ctx: LayerContext,
        workdir: Path,
    ) -> tuple[LayerLockArtifact, LayerContext]:
        workdir.mkdir(parents=True, exist_ok=True)
        manager = str(
            spec.spec.get("manager") or ("eessi" if self.layer_kind == LayerKind.EESSI else "lmod")
        )
        loads = [str(m) for m in spec_seq(spec.spec, "loads")]
        swaps = [
            [str(s[0]), str(s[1])]
            for s in spec_seq(spec.spec, "swaps")
            if isinstance(s, (list, tuple)) and len(s) == 2
        ]
        modulepath = [str(mp) for mp in spec_seq(spec.spec, "modulepath")]
        raw_digests = spec.spec.get("module_digests")
        module_digests: dict[str, str] = (
            {str(k): str(v) for k, v in sorted(raw_digests.items())}
            if isinstance(raw_digests, Mapping)
            else {}
        )

        payload: dict[str, Any] = {
            "manager": manager,
            "purge": bool(spec.spec.get("purge", True)),
            "modulepath": modulepath,
            "loads": loads,
            "swaps": swaps,
            "module_digests": module_digests,
            "eessi_version": spec.spec.get("eessi_version"),
            "eessi_cvmfs_prefix": spec.spec.get("eessi_cvmfs_prefix"),
            "cvmfs_revision": spec.spec.get("cvmfs_revision"),
            "target_arch": parent_ctx.target_arch,
            "target_os": parent_ctx.target_os,
        }
        digest = canonical_layer_digest("modules", payload)
        snapshot_text = json.dumps(payload, sort_keys=True, indent=2)
        (workdir / "module_snapshot.json").write_text(snapshot_text, encoding="utf-8")

        preamble = tuple(self._build_preamble(spec))
        wrapper = ExecWrapper(
            wrapper_id=f"module_load:{spec.name}",
            owner_layer=spec.name,
            kind="module_load",
            stage="both",
            shell_preamble=preamble,
            metadata={"manager": manager, "loads": tuple(loads)},
        )

        env_ops = [
            EnvVarOp(
                name="MODULEPATH",
                op="prepend_path",
                value=mp,
                stage="both",
                owner_layer=spec.name,
            )
            for mp in modulepath
        ]

        tc_spec = spec.spec.get("toolchain")
        tc_updates: dict[str, Any] = {}
        if isinstance(tc_spec, Mapping):
            for key in (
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
            ):
                if tc_spec.get(key):
                    tc_updates[key] = str(tc_spec[key])
            ld_paths = spec_seq(tc_spec, "ld_library_paths")
            if ld_paths:
                tc_updates["ld_library_paths"] = tuple(str(p) for p in ld_paths)

        lock = LayerLockArtifact(
            layer_name=spec.name,
            layer_kind=self.layer_kind,
            namespace=self.namespace,
            digest=digest,
            lock_format="module-snapshot",
            canonical_payload=payload,
            captured_at=utc_now_iso(),
            raw_content=snapshot_text,
            raw_filename="module_snapshot.json",
        )
        next_ctx = parent_ctx.derive(
            add_env_vars=env_ops,
            toolchain_updates=tc_updates or None,
            add_wrappers=(wrapper,),
            update_metadata={
                "modules_manager": manager,
                "modules_preamble": preamble,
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
        (target_dir / "module_snapshot.json").write_text(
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
        from ramble.execution.plan import RankWrapperSpec

        preamble = tuple(runtime_ctx.metadata.get("modules_preamble") or ())
        if preamble:
            plan_builder.add_rank_wrapper(
                RankWrapperSpec(
                    wrapper_id=f"module_load:{lock.layer_name}",
                    owner=lock.layer_name,
                    priority=12,
                    mode="subshell_preamble",
                    preamble_lines=preamble,
                )
            )


class EessiLayer(ModulesLayer):
    """Specialized `ModulesLayer` for EESSI CVMFS software environments."""

    layer_kind: LayerKind = LayerKind.EESSI
    namespace: LayerNamespace = "modules"
    allowed_roles: frozenset[LayerRole] = frozenset({LayerRole.BASE})


# Entry-point alias matching RFC 003 Section 5.2
ModuleLayer = ModulesLayer
