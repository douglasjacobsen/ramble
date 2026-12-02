# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""`SpackLayer` — Spack base environment layer exposing compiled toolchains (ADR-08)."""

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


def _canonicalize_spack_lock(raw_lock: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Strip volatile timestamps and local install prefixes from a Spack lockfile."""
    concrete_specs = raw_lock.get("concrete_specs", {})
    cleaned_specs: dict[str, Any] = {}
    py_packages: list[str] = []

    if isinstance(concrete_specs, dict):
        for spec_hash in sorted(concrete_specs.keys()):
            entry = concrete_specs[spec_hash]
            if not isinstance(entry, dict):
                continue
            name = str(entry.get("name", ""))
            version = str(entry.get("version", ""))
            cleaned_specs[spec_hash] = {
                "name": name,
                "version": version,
                "arch": entry.get("arch"),
                "compiler": entry.get("compiler"),
                "parameters": entry.get("parameters"),
                "hash": entry.get("hash", spec_hash),
            }
            if name.startswith("py-") and version:
                dist_name = name[3:]
                py_packages.append(f"{dist_name}=={version}")

    cleaned = {
        "spack": raw_lock.get("spack", {}),
        "roots": raw_lock.get("roots", []),
        "concrete_specs": cleaned_specs,
    }
    return cleaned, sorted(set(py_packages))


class SpackLayer(BaseEnvironmentLayer):
    """Base layer managing Spack environments, lockfiles, and compiled toolchains."""

    layer_kind: LayerKind = LayerKind.SPACK
    namespace: LayerNamespace = "spack"
    allowed_roles: frozenset[LayerRole] = frozenset({LayerRole.BASE})

    def validate_spec(
        self,
        spec: LayerIR,
        parent_ctx: LayerContext | None,
    ) -> list[ValidationDiagnostic]:
        diagnostics = super().validate_spec(spec, parent_ctx)
        has_specs = bool(spec.spec.get("specs"))
        has_lock = bool(spec.spec.get("lockfile"))
        has_ext = bool(spec.spec.get("external_env_dir"))
        has_packages = bool(spec.spec.get("packages"))
        if not (has_specs or has_lock or has_ext or has_packages):
            diagnostics.append(
                ValidationDiagnostic(
                    severity="warning",
                    layer_name=spec.name,
                    code="W_SPACK_EMPTY_SPECS",
                    message=(
                        f"Spack layer {spec.name!r} specifies no specs, lockfile, or "
                        "external_env_dir."
                    ),
                    remediation=(
                        "Provide `specs`, `lockfile`, or `external_env_dir` under `spack:`."
                    ),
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
        env_dir = str(spec.spec.get("external_env_dir") or (workdir / "spack_env"))
        view_dir = str(spec.spec.get("views") or f"{env_dir}/.spack-env/view")
        if isinstance(spec.spec.get("views"), Mapping):
            view_dir = f"{env_dir}/.spack-env/view"

        lockfile_opt = spec.spec.get("lockfile")
        py_packages: list[str] = [str(p) for p in spec_seq(spec.spec, "py_packages")]
        raw_lock_text: str

        if isinstance(lockfile_opt, str) and lockfile_opt and Path(lockfile_opt).is_file():
            raw_lock_text = Path(lockfile_opt).read_text(encoding="utf-8")
            parsed_lock = json.loads(raw_lock_text)
            cleaned_lock, discovered_py = _canonicalize_spack_lock(parsed_lock)
            py_packages = sorted(set(py_packages) | set(discovered_py))
            payload: dict[str, Any] = {
                "spack_version": str(spec.spec.get("spack_version") or "0.23"),
                "lock": cleaned_lock,
                "target_arch": parent_ctx.target_arch,
                "target_os": parent_ctx.target_os,
            }
        else:
            specs_list = sorted(str(s) for s in spec_seq(spec.spec, "specs"))
            for s in specs_list:
                if s.startswith("py-"):
                    pkg_token = s.split()[0]
                    if "@" in pkg_token:
                        pname, pver = pkg_token.split("@", 1)
                        py_packages.append(f"{pname[3:]}=={pver}")
                    else:
                        py_packages.append(pkg_token[3:])
            py_packages = sorted(set(py_packages))
            payload = {
                "spack_version": str(spec.spec.get("spack_version") or "0.23"),
                "specs": specs_list,
                "packages": spec.spec.get("packages") or {},
                "compilers": spec.spec.get("compilers") or [],
                "concretizer": spec.spec.get("concretizer") or {"unify": True},
                "mirrors": spec.spec.get("mirrors") or {},
                "target_arch": parent_ctx.target_arch,
                "target_os": parent_ctx.target_os,
            }
            raw_lock_text = json.dumps(payload, sort_keys=True, indent=2)

        (workdir / "spack.lock").write_text(raw_lock_text, encoding="utf-8")
        digest = canonical_layer_digest("spack", payload)

        # Build ToolchainPaths from explicit toolchain hints + standard Spack view layout
        tc_spec = spec.spec.get("toolchain")
        tc_map: dict[str, Any] = dict(tc_spec) if isinstance(tc_spec, Mapping) else {}
        toolchain_updates: dict[str, Any] = {
            "python_bin": str(tc_map.get("python_bin") or f"{view_dir}/bin/python3"),
            "pip_bin": str(tc_map.get("pip_bin") or f"{view_dir}/bin/pip"),
            "cc": str(tc_map.get("cc") or f"{view_dir}/bin/gcc"),
            "cxx": str(tc_map.get("cxx") or f"{view_dir}/bin/g++"),
            "mpicc": str(tc_map["mpicc"]) if tc_map.get("mpicc") else None,
            "mpicxx": str(tc_map["mpicxx"]) if tc_map.get("mpicxx") else None,
            "cuda_home": str(tc_map["cuda_home"]) if tc_map.get("cuda_home") else None,
            "rocm_path": str(tc_map["rocm_path"]) if tc_map.get("rocm_path") else None,
            "cmake_bin": str(tc_map.get("cmake_bin") or f"{view_dir}/bin/cmake"),
            "prefix_paths": (*parent_ctx.toolchain_paths.prefix_paths, view_dir),
            "ld_library_paths": (
                *parent_ctx.toolchain_paths.ld_library_paths,
                f"{view_dir}/lib",
                f"{view_dir}/lib64",
            ),
            "pkg_config_paths": (
                *parent_ctx.toolchain_paths.pkg_config_paths,
                f"{view_dir}/lib/pkgconfig",
            ),
            "site_packages_dirs": (
                *parent_ctx.toolchain_paths.site_packages_dirs,
                f"{view_dir}/lib/python/site-packages",
            ),
        }

        wrapper = ExecWrapper(
            wrapper_id=f"spack_env:{spec.name}",
            owner_layer=spec.name,
            kind="spack_env",
            stage="both",
            shell_preamble=(f'eval "$(spack -e {shlex.quote(env_dir)} env activate --sh)"',),
            metadata={"env_dir": env_dir, "view_dir": view_dir},
        )
        env_ops = [
            EnvVarOp(
                name="SPACK_ENV",
                op="set",
                value=env_dir,
                stage="both",
                owner_layer=spec.name,
            ),
            EnvVarOp(
                name="PATH",
                op="prepend_path",
                value=f"{view_dir}/bin",
                stage="runtime",
                owner_layer=spec.name,
            ),
        ]

        lock = LayerLockArtifact(
            layer_name=spec.name,
            layer_kind=self.layer_kind,
            namespace=self.namespace,
            digest=digest,
            lock_format="spack.lock",
            canonical_payload=payload,
            captured_at=utc_now_iso(),
            raw_content=raw_lock_text,
            raw_filename="spack.lock",
        )
        next_ctx = parent_ctx.derive(
            add_env_vars=env_ops,
            toolchain_updates=toolchain_updates,
            add_wrappers=(wrapper,),
            update_metadata={
                "spack_env_dir": env_dir,
                "spack_view_dir": view_dir,
                "spack_py_packages": tuple(py_packages),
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
        spack_dir = target_dir / "spack_env"
        spack_dir.mkdir(parents=True, exist_ok=True)
        (spack_dir / "spack.lock").write_text(
            lock.raw_content or json.dumps(dict(lock.canonical_payload), sort_keys=True, indent=2),
            encoding="utf-8",
        )
        # Write pinned constraints file for downstream Python layers if Spack owns py-* packages
        py_pkgs = parent_ctx.metadata.get("spack_py_packages", ())
        if py_pkgs:
            constraints_path = target_dir / "spack-pinned-constraints.txt"
            constraints_path.write_text(
                "\n".join(str(p) for p in py_pkgs) + "\n", encoding="utf-8"
            )
            return parent_ctx.derive(
                update_metadata={"spack_constraints_file": str(constraints_path)}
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

        env_dir = str(runtime_ctx.metadata.get("spack_env_dir", ""))
        if env_dir:
            plan_builder.add_rank_wrapper(
                RankWrapperSpec(
                    wrapper_id=f"env_activate:{lock.layer_name}",
                    owner=lock.layer_name,
                    priority=10,
                    mode="subshell_preamble",
                    preamble_lines=(
                        f'eval "$(spack -e {shlex.quote(env_dir)} env activate --sh)"',
                    ),
                )
            )
