# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""`PythonPipLayer` and `PythonUvLayer` overlay layers (ADR-08)."""

from __future__ import annotations

import json
import shlex
from pathlib import Path
from typing import Any, Literal

from ramble.env.context import LayerContext
from ramble.env.layers.base import (
    BaseEnvironmentLayer,
    canonical_layer_digest,
    sha256_file,
    spec_seq,
    utc_now_iso,
)
from ramble.env.types import (
    CommandSpec,
    EnvVarOp,
    ExecWrapper,
    LayerLockArtifact,
    LayerNamespace,
    LayerRole,
    MountSpec,
    ValidationDiagnostic,
)
from ramble.ir import LayerIR, LayerKind


class _BasePythonOverlayLayer(BaseEnvironmentLayer):
    """Shared implementation for `PythonPipLayer` and `PythonUvLayer`."""

    namespace: LayerNamespace = "python"
    allowed_roles: frozenset[LayerRole] = frozenset({LayerRole.OVERLAY})
    default_manager: Literal["pip", "uv"] = "pip"

    def validate_spec(
        self,
        spec: LayerIR,
        parent_ctx: LayerContext | None,
    ) -> list[ValidationDiagnostic]:
        diagnostics = super().validate_spec(spec, parent_ctx)
        venv_layout = str(spec.spec.get("venv_layout", "dir"))
        if venv_layout not in ("dir", "squashfs", "node_local"):
            diagnostics.append(
                ValidationDiagnostic(
                    severity="error",
                    layer_name=spec.name,
                    code="E_PYTHON_INVALID_VENV_LAYOUT",
                    message=f"Unsupported venv_layout {venv_layout!r} in layer {spec.name!r}.",
                    remediation="Choose one of: 'dir', 'squashfs', 'node_local'.",
                )
            )
        return diagnostics

    def _resolve_bool_directive(
        self,
        spec: LayerIR,
        ctx: LayerContext,
        spec_key: str,
        directive_key: str,
        default_val: bool,
    ) -> bool:
        raw = spec.spec.get(spec_key, "auto")
        if raw != "auto":
            return bool(raw)
        if directive_key in ctx.compat_directives:
            return bool(ctx.compat_directives[directive_key])
        return default_val

    def _build_install_commands(
        self,
        spec: LayerIR,
        parent_ctx: LayerContext,
        venv_path: str,
        *,
        system_site_packages: bool,
        build_isolation: bool,
        constraints_file: str | None,
    ) -> tuple[CommandSpec, ...]:
        """Construct build commands wrapped inside `parent_ctx.wrap_exec(..., stage='build')`."""
        manager = str(spec.spec.get("manager") or self.default_manager)
        python_bin = parent_ctx.toolchain_paths.python_bin or "python3"
        commands: list[CommandSpec] = []

        if manager == "uv":
            uv_bin = parent_ctx.toolchain_paths.uv_bin or "uv"
            venv_cmd = [uv_bin, "venv", "--python", python_bin]
            if system_site_packages:
                venv_cmd.append("--system-site-packages")
            venv_cmd.append(venv_path)
            commands.append(parent_ctx.wrap_exec(venv_cmd, stage="build"))

            uv_lock = spec.spec.get("uv_lock")
            if isinstance(uv_lock, str) and uv_lock:
                sync_cmd = [uv_bin, "sync", "--frozen", "--inexact", "--no-install-project"]
                if not build_isolation:
                    sync_cmd.append("--no-build-isolation")
                if parent_ctx.air_gapped:
                    sync_cmd.append("--offline")
                commands.append(
                    parent_ctx.wrap_exec(
                        sync_cmd,
                        stage="build",
                        extra_env=(
                            EnvVarOp(
                                name="UV_PROJECT_ENVIRONMENT",
                                op="set",
                                value=venv_path,
                                stage="build",
                                owner_layer=spec.name,
                            ),
                        ),
                    )
                )
            else:
                install_cmd = [uv_bin, "pip", "install", "--python", f"{venv_path}/bin/python"]
                if not build_isolation:
                    install_cmd.append("--no-build-isolation")
                if parent_ctx.air_gapped:
                    install_cmd.append("--offline")
                if constraints_file:
                    install_cmd.extend(["-c", constraints_file])
                for req in spec_seq(spec.spec, "requirements"):
                    install_cmd.extend(["-r", str(req)])
                install_cmd.extend(str(pkg) for pkg in spec_seq(spec.spec, "packages"))
                for edit_path in spec_seq(spec.spec, "editable_paths"):
                    install_cmd.extend(["-e", str(edit_path)])
                commands.append(parent_ctx.wrap_exec(install_cmd, stage="build"))
        else:
            venv_cmd = [python_bin, "-m", "venv"]
            if system_site_packages:
                venv_cmd.append("--system-site-packages")
            venv_cmd.append(venv_path)
            commands.append(parent_ctx.wrap_exec(venv_cmd, stage="build"))

            install_cmd = [f"{venv_path}/bin/python", "-m", "pip", "install"]
            if not build_isolation:
                install_cmd.append("--no-build-isolation")
            if parent_ctx.air_gapped:
                install_cmd.append("--no-index")
                wheelhouse = spec.spec.get("offline_wheelhouse")
                if isinstance(wheelhouse, str) and wheelhouse:
                    install_cmd.extend(["--find-links", wheelhouse])
            if constraints_file:
                install_cmd.extend(["-c", constraints_file])
            for url in spec_seq(spec.spec, "extra_index_urls"):
                if not parent_ctx.air_gapped:
                    install_cmd.extend(["--extra-index-url", str(url)])
            for req in spec_seq(spec.spec, "requirements"):
                install_cmd.extend(["-r", str(req)])
            install_cmd.extend(str(pkg) for pkg in spec_seq(spec.spec, "packages"))
            for edit_path in spec_seq(spec.spec, "editable_paths"):
                install_cmd.extend(["-e", str(edit_path)])
            commands.append(parent_ctx.wrap_exec(install_cmd, stage="build"))

        return tuple(commands)

    def resolve_lock(
        self,
        spec: LayerIR,
        parent_ctx: LayerContext,
        workdir: Path,
    ) -> tuple[LayerLockArtifact, LayerContext]:
        workdir.mkdir(parents=True, exist_ok=True)
        manager = str(spec.spec.get("manager") or self.default_manager)
        system_site_packages = self._resolve_bool_directive(
            spec,
            parent_ctx,
            "system_site_packages",
            "python.system_site_packages",
            False,
        )
        build_isolation = self._resolve_bool_directive(
            spec,
            parent_ctx,
            "build_isolation",
            "python.build_isolation",
            True,
        )
        in_container = bool(parent_ctx.compat_directives.get("python.in_container_build", False))
        overlay_target = str(
            parent_ctx.compat_directives.get("python.overlay_target")
            or spec.spec.get("install_dir")
            or (workdir / "venv")
        )
        venv_layout = str(
            spec.spec.get("venv_layout")
            or parent_ctx.compat_directives.get("python.venv_layout")
            or "dir"
        )

        # Read lockfiles / requirements content for deterministic lock digest
        uv_lock_path = spec.spec.get("uv_lock")
        uv_lock_digest: str | None = None
        raw_lock_content: str | None = None
        raw_filename = "uv.lock" if manager == "uv" else "requirements.lock"
        if isinstance(uv_lock_path, str) and uv_lock_path and Path(uv_lock_path).is_file():
            p = Path(uv_lock_path)
            uv_lock_digest = sha256_file(p)
            raw_lock_content = p.read_text(encoding="utf-8")

        req_digests: dict[str, str | None] = {}
        for req in spec_seq(spec.spec, "requirements"):
            rp = Path(str(req))
            req_digests[str(req)] = sha256_file(rp) if rp.is_file() else None

        spack_constraints = tuple(
            str(c) for c in parent_ctx.compat_directives.get("python.spack_constraints", ())
        )
        constraints_file: str | None = None
        if spack_constraints:
            cpath = workdir / "spack-pinned-constraints.txt"
            cpath.write_text("\n".join(spack_constraints) + "\n", encoding="utf-8")
            constraints_file = str(cpath)

        # Build staging mounts if nested inside a container
        extra_mounts: list[MountSpec] = []
        build_stage_dir = str(workdir / "py-overlay-build")
        if in_container:
            extra_mounts.append(
                MountSpec(
                    source=build_stage_dir,
                    target=overlay_target,
                    mode="rw",
                    kind="bind",
                    stage="build",
                    owner_layer=spec.name,
                )
            )
            if venv_layout == "squashfs":
                extra_mounts.append(
                    MountSpec(
                        source=str(workdir / "py-overlay.sqsh"),
                        target=overlay_target,
                        mode="ro",
                        kind="overlay_sqsh",
                        stage="runtime",
                        owner_layer=spec.name,
                    )
                )
            else:
                extra_mounts.append(
                    MountSpec(
                        source=build_stage_dir,
                        target=overlay_target,
                        mode="ro",
                        kind="bind",
                        stage="runtime",
                        owner_layer=spec.name,
                    )
                )

        # Compute build commands wrapped cleanly through parent LayerContext
        ctx_for_build = parent_ctx.derive(add_mounts=extra_mounts) if extra_mounts else parent_ctx
        build_commands = self._build_install_commands(
            spec,
            ctx_for_build,
            overlay_target,
            system_site_packages=system_site_packages,
            build_isolation=build_isolation,
            constraints_file=constraints_file,
        )

        payload: dict[str, Any] = {
            "manager": manager,
            "python_version": spec.spec.get("python_version"),
            "python_bin": parent_ctx.toolchain_paths.python_bin,
            "uv_lock": uv_lock_path,
            "uv_lock_digest": uv_lock_digest,
            "pyproject": spec.spec.get("pyproject"),
            "requirements": req_digests,
            "packages": sorted(str(p) for p in spec_seq(spec.spec, "packages")),
            "editable_paths": sorted(str(e) for e in spec_seq(spec.spec, "editable_paths")),
            "venv_layout": venv_layout,
            "system_site_packages": system_site_packages,
            "build_isolation": build_isolation,
            "in_container_build": in_container,
            "spack_constraints": list(spack_constraints),
            "target_arch": parent_ctx.target_arch,
            "target_os": parent_ctx.target_os,
        }
        digest = canonical_layer_digest(f"python_{manager}", payload)
        if raw_lock_content is None:
            raw_lock_content = json.dumps(payload, sort_keys=True, indent=2)
        (workdir / raw_filename).write_text(raw_lock_content, encoding="utf-8")

        env_ops: list[EnvVarOp] = [
            EnvVarOp(
                name="VIRTUAL_ENV",
                op="set",
                value=overlay_target,
                stage="runtime",
                owner_layer=spec.name,
            ),
            EnvVarOp(
                name="PATH",
                op="prepend_path",
                value=f"{overlay_target}/bin",
                stage="runtime",
                owner_layer=spec.name,
            ),
            EnvVarOp(
                name="PYTHONNOUSERSITE",
                op="set",
                value="1",
                stage="both",
                owner_layer=spec.name,
            ),
        ]
        if parent_ctx.air_gapped:
            env_ops.append(
                EnvVarOp(
                    name="PIP_NO_INDEX",
                    op="set",
                    value="1",
                    stage="both",
                    owner_layer=spec.name,
                )
            )
            env_ops.append(
                EnvVarOp(
                    name="UV_OFFLINE",
                    op="set",
                    value="1",
                    stage="both",
                    owner_layer=spec.name,
                )
            )

        wrapper = ExecWrapper(
            wrapper_id=f"venv_activate:{spec.name}",
            owner_layer=spec.name,
            kind="venv_activate",
            stage="runtime",
            shell_preamble=(
                f"export VIRTUAL_ENV={shlex.quote(overlay_target)}",
                f'export PATH={shlex.quote(f"{overlay_target}/bin")}"${{PATH:+:$PATH}}"',
                "export PYTHONNOUSERSITE=1",
            ),
            metadata={"venv_path": overlay_target, "venv_layout": venv_layout},
        )

        lock = LayerLockArtifact(
            layer_name=spec.name,
            layer_kind=self.layer_kind,
            namespace=self.namespace,
            digest=digest,
            lock_format="uv.lock" if manager == "uv" else "pip-freeze",
            canonical_payload=payload,
            captured_at=utc_now_iso(),
            raw_content=raw_lock_content,
            raw_filename=raw_filename,
        )
        next_ctx = parent_ctx.derive(
            add_mounts=extra_mounts,
            add_env_vars=env_ops,
            toolchain_updates={
                "python_bin": f"{overlay_target}/bin/python",
                "pip_bin": f"{overlay_target}/bin/pip",
            },
            add_wrappers=(wrapper,),
            update_metadata={
                "python_overlay_path": overlay_target,
                "python_venv_layout": venv_layout,
                "python_system_site_packages": system_site_packages,
                "python_build_isolation": build_isolation,
                "python_build_commands": tuple(c.argv for c in build_commands),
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
        overlay_dir = target_dir / "py-overlay-build"
        overlay_dir.mkdir(parents=True, exist_ok=True)
        (overlay_dir / (lock.raw_filename or "python.lock")).write_text(
            lock.raw_content or json.dumps(dict(lock.canonical_payload), sort_keys=True, indent=2),
            encoding="utf-8",
        )
        venv_layout = str(lock.canonical_payload.get("venv_layout") or "dir")
        if venv_layout == "squashfs" or mode == "lazy":
            sqsh_marker = target_dir / "py-overlay.sqsh"
            if not sqsh_marker.exists():
                # Deterministic manifest placeholder when mksquashfs is not invoked in unit builds
                sqsh_marker.write_text(
                    json.dumps(
                        {
                            "format": "ramble-squashfs-manifest",
                            "digest": lock.digest,
                            "source_dir": str(overlay_dir),
                        },
                        sort_keys=True,
                    ),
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

        overlay_path = str(runtime_ctx.metadata.get("python_overlay_path") or "")
        if overlay_path:
            env_ops = [
                EnvVarOp(
                    name="VIRTUAL_ENV",
                    op="set",
                    value=overlay_path,
                    stage="runtime",
                    owner_layer=lock.layer_name,
                ),
                EnvVarOp(
                    name="PATH",
                    op="prepend_path",
                    value=f"{overlay_path}/bin",
                    stage="runtime",
                    owner_layer=lock.layer_name,
                ),
                EnvVarOp(
                    name="PYTHONNOUSERSITE",
                    op="set",
                    value="1",
                    stage="runtime",
                    owner_layer=lock.layer_name,
                ),
            ]
            if runtime_ctx.air_gapped or self.layer_kind == LayerKind.PYTHON_UV:
                env_ops.append(
                    EnvVarOp(
                        name="UV_OFFLINE",
                        op="set",
                        value="1",
                        stage="runtime",
                        owner_layer=lock.layer_name,
                    )
                )
            plan_builder.add_rank_wrapper(
                RankWrapperSpec(
                    wrapper_id=f"venv_activate:{lock.layer_name}",
                    owner=lock.layer_name,
                    priority=15,
                    mode="env_inject",
                    env=tuple(env_ops),
                )
            )


class PythonPipLayer(_BasePythonOverlayLayer):
    """Python pip overlay layer (`LayerKind.PYTHON_PIP`)."""

    layer_kind: LayerKind = LayerKind.PYTHON_PIP
    default_manager: Literal["pip", "uv"] = "pip"


class PythonUvLayer(_BasePythonOverlayLayer):
    """Python uv overlay layer (`LayerKind.PYTHON_UV`)."""

    layer_kind: LayerKind = LayerKind.PYTHON_UV
    default_manager: Literal["pip", "uv"] = "uv"


# Entry-point aliases matching RFC 003 Section 5.2
PipPythonLayer = PythonPipLayer
UvPythonLayer = PythonUvLayer
