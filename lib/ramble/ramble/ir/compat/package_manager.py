# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Pass 5 PackageManagerBase (`pkgkit`/`pkgmankit`) -> `EnvironmentStackIR` Lowering."""

from __future__ import annotations

import copy
import dataclasses
import hashlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ramble.ir.canonical import compute_env_hash
from ramble.ir.enums import LayerKind
from ramble.ir.models import ArtifactRefIR, EnvironmentStackIR, LayerIR, MountSpecIR

_PLACEHOLDER_HASH = "sha256:" + "0" * 64


def _sha256_file_if_exists(path_str: str, base_dir: Path | None = None) -> str | None:
    p = Path(path_str)
    if not p.is_absolute() and base_dir is not None:
        p = base_dir / p
    if p.is_file():
        return "sha256:" + hashlib.sha256(p.read_bytes()).hexdigest()
    return None


def _extract_container_digest(image_ref: str) -> str | None:
    if "@sha256:" in image_ref:
        digest = image_ref.split("@sha256:", 1)[1].strip().lower()
        if len(digest) == 64 and all(c in "0123456789abcdef" for c in digest):
            return f"sha256:{digest}"
    return None


def _finalize_stack(
    *,
    stack_id: str,
    layers: Sequence[LayerIR],
    preset: str | None = None,
    pairwise_rules: tuple[str, ...] = (),
    target_arch: str = "x86_64",
    target_os: str = "linux",
    locked: bool | None = None,
    lock_artifacts: tuple[ArtifactRefIR, ...] = (),
) -> EnvironmentStackIR:
    layers_t = tuple(layers)
    is_locked = (
        locked
        if locked is not None
        else (bool(layers_t) and all(layer.lock_digest is not None for layer in layers_t))
    )
    placeholder = EnvironmentStackIR(
        stack_id=stack_id,
        layers=layers_t,
        env_hash=_PLACEHOLDER_HASH,
        target_arch=target_arch,
        target_os=target_os,
        locked=is_locked,
        preset=preset,
        pairwise_rules=pairwise_rules,
        lock_artifacts=lock_artifacts,
    )
    return dataclasses.replace(placeholder, env_hash=compute_env_hash(placeholder))


def build_environment_stack_from_v2_spec(
    env_spec: Mapping[str, Any],
    *,
    stack_id: str = "default",
    base_dir: Path | None = None,
    extra_layers: Sequence[LayerIR] = (),
) -> EnvironmentStackIR:
    """Compile a v2 `environment:` block (inline/SDK/exported YAML) into `EnvironmentStackIR`."""
    target_arch = str(env_spec.get("target_arch", "x86_64"))
    target_os = str(env_spec.get("target_os", "linux"))
    preset = str(env_spec["preset"]) if env_spec.get("preset") is not None else None
    pairwise_rules = tuple(str(r) for r in env_spec.get("pairwise_rules", ()))
    lock_artifacts = tuple(
        a if isinstance(a, ArtifactRefIR) else ArtifactRefIR.from_dict(a)
        for a in env_spec.get("lock_artifacts", ())
    )

    # Explicit serialized `layers:` list (e.g. from `ramble export`) reconstructs verbatim!
    if isinstance(env_spec.get("layers"), Sequence) and not isinstance(env_spec["layers"], str):
        layers = [
            layer if isinstance(layer, LayerIR) else LayerIR.from_dict(layer)
            for layer in env_spec["layers"]
        ]
        layers.extend(extra_layers)
        return _finalize_stack(
            stack_id=str(env_spec.get("stack_id", stack_id)),
            layers=layers,
            preset=preset,
            pairwise_rules=pairwise_rules,
            target_arch=target_arch,
            target_os=target_os,
            locked=bool(env_spec["locked"]) if "locked" in env_spec else None,
            lock_artifacts=lock_artifacts,
        )

    layers_built: list[LayerIR] = []
    idx = 0

    container_val = env_spec.get("container")
    if container_val:
        c_spec: dict[str, Any]
        if isinstance(container_val, Mapping):
            c_spec = copy.deepcopy(dict(container_val))
            image_ref = str(c_spec.get("image", ""))
            lock_digest = c_spec.get("digest") or _extract_container_digest(image_ref)
        else:
            image_ref = str(container_val)
            c_spec = {"image": image_ref}
            lock_digest = _extract_container_digest(image_ref)
        raw_mounts = c_spec.pop("mounts", ())
        mounts = tuple(
            m if isinstance(m, MountSpecIR) else MountSpecIR.from_dict(m)
            for m in (raw_mounts if isinstance(raw_mounts, Sequence) else ())
        )
        layers_built.append(
            LayerIR(
                name="container",
                kind=LayerKind.CONTAINER,
                namespace="container",
                order_index=idx,
                spec=c_spec,
                mounts=mounts,
                lock_digest=lock_digest,
            )
        )
        idx += 1

    spack_val = env_spec.get("spack")
    if spack_val:
        s_spec: dict[str, Any] = (
            copy.deepcopy(dict(spack_val))
            if isinstance(spack_val, Mapping)
            else {"specs": [str(spack_val)]}
        )
        raw_lf = s_spec.get("lockfile")
        lock_digest = _sha256_file_if_exists(raw_lf, base_dir) if isinstance(raw_lf, str) else None
        layers_built.append(
            LayerIR(
                name="spack",
                kind=LayerKind.SPACK,
                namespace="spack",
                order_index=idx,
                spec=s_spec,
                lock_digest=lock_digest,
            )
        )
        idx += 1

    modules_val = env_spec.get("modules")
    if modules_val:
        mod_list = (
            list(modules_val) if isinstance(modules_val, (list, tuple)) else [str(modules_val)]
        )
        layers_built.append(
            LayerIR(
                name="modules",
                kind=LayerKind.MODULES,
                namespace="modules",
                order_index=idx,
                spec={"modules": mod_list},
            )
        )
        idx += 1

    fabric_val = env_spec.get("host_fabric")
    if fabric_val:
        f_spec = (
            copy.deepcopy(dict(fabric_val))
            if isinstance(fabric_val, Mapping)
            else {"fabric": str(fabric_val)}
        )
        layers_built.append(
            LayerIR(
                name="host_fabric",
                kind=LayerKind.HOST_FABRIC,
                namespace="host_fabric",
                order_index=idx,
                spec=f_spec,
            )
        )
        idx += 1

    uv_lock = env_spec.get("uv_lock")
    pip_req = env_spec.get("pip_requirements")
    python_val = env_spec.get("python")

    if uv_lock or pip_req or python_val:
        if not layers_built:
            layers_built.append(
                LayerIR(
                    name="host",
                    kind=LayerKind.USER_MANAGED,
                    namespace="custom",
                    order_index=idx,
                    spec={},
                )
            )
            idx += 1
        if uv_lock or (isinstance(python_val, Mapping) and python_val.get("manager") == "uv"):
            py_spec = copy.deepcopy(dict(python_val)) if isinstance(python_val, Mapping) else {}
            raw_uv_lock = uv_lock or py_spec.get("uv_lock")
            lock_digest = (
                _sha256_file_if_exists(str(raw_uv_lock), base_dir)
                if raw_uv_lock is not None
                else None
            )
            if raw_uv_lock is not None:
                py_spec["uv_lock"] = Path(str(raw_uv_lock)).name
            layers_built.append(
                LayerIR(
                    name="uv",
                    kind=LayerKind.PYTHON_UV,
                    namespace="python",
                    order_index=idx,
                    spec=py_spec,
                    lock_digest=lock_digest,
                )
            )
            idx += 1
        else:
            py_spec = copy.deepcopy(dict(python_val)) if isinstance(python_val, Mapping) else {}
            if pip_req:
                py_spec["requirements"] = [str(pip_req)]
            layers_built.append(
                LayerIR(
                    name="pip",
                    kind=LayerKind.PYTHON_PIP,
                    namespace="python",
                    order_index=idx,
                    spec=py_spec,
                )
            )
            idx += 1

    for extra in extra_layers:
        layers_built.append(dataclasses.replace(extra, order_index=idx))
        idx += 1

    if not layers_built:
        layers_built.append(
            LayerIR(
                name="user-managed",
                kind=LayerKind.USER_MANAGED,
                namespace="custom",
                order_index=0,
                spec={},
            )
        )

    has_spack = any(layer.kind == LayerKind.SPACK for layer in layers_built)
    has_python = any(
        layer.kind in (LayerKind.PYTHON_PIP, LayerKind.PYTHON_UV) for layer in layers_built
    )
    rules_list = list(pairwise_rules)
    if has_spack and has_python and "spack_python_abi_isolation" not in rules_list:
        rules_list.append("spack_python_abi_isolation")

    return _finalize_stack(
        stack_id=str(env_spec.get("stack_id", stack_id)),
        layers=layers_built,
        preset=preset,
        pairwise_rules=tuple(rules_list),
        target_arch=target_arch,
        target_os=target_os,
        lock_artifacts=lock_artifacts,
    )


def lower_environment_stack(
    *,
    package_manager_name: str,
    env_name: str,
    software_cfg: Mapping[str, Any] | None = None,
    modifier_package_specs: Mapping[str, Any] | None = None,
    auxiliary_software_files: Mapping[str, str] | None = None,
    v2_environment_cfg: Mapping[str, Any] | None = None,
    extra_layers: Sequence[LayerIR] = (),
    base_dir: Path | None = None,
) -> EnvironmentStackIR:
    """Lower Ramble v1 `PackageManagerBase` + `software:` config into `EnvironmentStackIR`."""
    if v2_environment_cfg:
        return build_environment_stack_from_v2_spec(
            v2_environment_cfg,
            stack_id=env_name,
            base_dir=base_dir,
            extra_layers=extra_layers,
        )

    pm = (package_manager_name or "user-managed").strip().lower()
    sw: Mapping[str, Any] = software_cfg if isinstance(software_cfg, Mapping) else {}
    raw_pkgs = sw.get("packages")
    all_packages: Mapping[str, Any] = raw_pkgs if isinstance(raw_pkgs, Mapping) else {}
    raw_envs = sw.get("environments")
    all_envs: Mapping[str, Any] = raw_envs if isinstance(raw_envs, Mapping) else {}
    raw_env_def = all_envs.get(env_name)
    env_def: Mapping[str, Any] = raw_env_def if isinstance(raw_env_def, Mapping) else {}

    resolved_packages: dict[str, Any] = {}
    raw_env_pkg_names = env_def.get("packages")
    env_pkg_names: list[Any] = raw_env_pkg_names if isinstance(raw_env_pkg_names, list) else []
    for pkg_name in env_pkg_names:
        pkg_str = str(pkg_name)
        if pkg_str in all_packages:
            resolved_packages[pkg_str] = copy.deepcopy(all_packages[pkg_str])
        else:
            resolved_packages[pkg_str] = {"pkg_spec": pkg_str}

    if modifier_package_specs:
        for pkg_name, pkg_def in modifier_package_specs.items():
            resolved_packages.setdefault(str(pkg_name), copy.deepcopy(pkg_def))

    layer_spec: dict[str, Any] = {}
    if resolved_packages:
        layer_spec["packages"] = resolved_packages
    if env_def.get("external_env"):
        layer_spec["external_env"] = str(env_def["external_env"])
    if env_def.get("external_spack_env"):
        layer_spec["external_spack_env"] = str(env_def["external_spack_env"])
    if auxiliary_software_files:
        layer_spec["auxiliary_files"] = dict(auxiliary_software_files)

    layers: list[LayerIR] = []
    preset: str | None = None
    pairwise_rules: tuple[str, ...] = ()

    if pm in ("spack", "spack-lightweight"):
        preset = pm
        layers.append(
            LayerIR(
                name=pm, kind=LayerKind.SPACK, namespace="spack", order_index=0, spec=layer_spec
            )
        )
    elif pm == "spack-pip":
        preset = "spack-pip"
        pairwise_rules = ("spack_python_abi_isolation",)
        spack_pkgs = {
            k: v
            for k, v in resolved_packages.items()
            if not (isinstance(v, Mapping) and "pip_spec" in v and "pkg_spec" not in v)
        }
        pip_pkgs = {
            k: v
            for k, v in resolved_packages.items()
            if isinstance(v, Mapping) and "pip_spec" in v
        }
        spack_spec = dict(layer_spec)
        if spack_pkgs:
            spack_spec["packages"] = spack_pkgs
        layers.append(
            LayerIR(
                name="spack",
                kind=LayerKind.SPACK,
                namespace="spack",
                order_index=0,
                spec=spack_spec,
            )
        )
        layers.append(
            LayerIR(
                name="pip",
                kind=LayerKind.PYTHON_PIP,
                namespace="python",
                order_index=1,
                spec={"packages": pip_pkgs} if pip_pkgs else {},
            )
        )
    elif pm == "pip":
        preset = "pip"
        layers.append(
            LayerIR(
                name="host",
                kind=LayerKind.USER_MANAGED,
                namespace="custom",
                order_index=0,
                spec={},
            )
        )
        layers.append(
            LayerIR(
                name="pip",
                kind=LayerKind.PYTHON_PIP,
                namespace="python",
                order_index=1,
                spec=layer_spec,
            )
        )
    elif pm == "eessi":
        preset = "eessi"
        layers.append(
            LayerIR(
                name="eessi",
                kind=LayerKind.EESSI,
                namespace="modules",
                order_index=0,
                spec=layer_spec,
            )
        )
    elif pm == "environment-modules":
        preset = "environment-modules"
        layers.append(
            LayerIR(
                name="modules",
                kind=LayerKind.MODULES,
                namespace="modules",
                order_index=0,
                spec=layer_spec,
            )
        )
    elif pm in ("user-managed", "none", ""):
        preset = "user-managed"
        layers.append(
            LayerIR(
                name="user-managed",
                kind=LayerKind.USER_MANAGED,
                namespace="custom",
                order_index=0,
                spec=layer_spec,
            )
        )
    else:
        preset = None
        custom_spec = dict(layer_spec)
        custom_spec["v1_pkgman_ref"] = pm
        layers.append(
            LayerIR(
                name=pm, kind=LayerKind.CUSTOM, namespace="custom", order_index=0, spec=custom_spec
            )
        )

    for extra in extra_layers:
        layers.append(dataclasses.replace(extra, order_index=len(layers)))

    return _finalize_stack(
        stack_id=env_name or pm or "default",
        layers=layers,
        preset=preset,
        pairwise_rules=pairwise_rules,
    )
