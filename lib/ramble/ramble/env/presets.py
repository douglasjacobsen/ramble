# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Curated environment presets, namespace validation, and v1 `package_manager` mapping."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from ramble.env.errors import EnvironmentValidationError
from ramble.env.types import (
    NAMESPACE_ALLOWED_KEYS,
    LayerNamespace,
    ValidationDiagnostic,
)
from ramble.ir import EnvironmentStackIR, LayerIR, LayerKind
from ramble.ir.canonical import compute_env_hash

_PLACEHOLDER_ENV_HASH = "sha256:" + ("0" * 64)


@dataclass(frozen=True)
class PresetLayerTemplate:
    """Template entry for a single layer inside a curated environment preset."""

    name: str
    kind: LayerKind
    namespace: LayerNamespace
    defaults: Mapping[str, Any]


@dataclass(frozen=True)
class EnvironmentPreset:
    """Curated multi-layer environment preset expanding into canonical `EnvironmentStackIR`."""

    name: str
    description: str
    layers: tuple[PresetLayerTemplate, ...]
    expected_rules: tuple[str, ...] = ()


CURATED_PRESETS: Mapping[str, EnvironmentPreset] = {
    "spack": EnvironmentPreset(
        name="spack",
        description="Single Spack base environment (v1 spack parity).",
        layers=(
            PresetLayerTemplate(
                name="spack",
                kind=LayerKind.SPACK,
                namespace="spack",
                defaults={},
            ),
        ),
        expected_rules=(),
    ),
    "spack-pip": EnvironmentPreset(
        name="spack-pip",
        description="Spack compiled toolchain + pip Python overlay with ABI isolation.",
        layers=(
            PresetLayerTemplate(
                name="spack",
                kind=LayerKind.SPACK,
                namespace="spack",
                defaults={},
            ),
            PresetLayerTemplate(
                name="pip",
                kind=LayerKind.PYTHON_PIP,
                namespace="python",
                defaults={"manager": "pip"},
            ),
        ),
        expected_rules=("spack_python_abi_isolation",),
    ),
    "spack-uv": EnvironmentPreset(
        name="spack-uv",
        description="Spack compiled toolchain + uv.lock Python overlay with ABI isolation.",
        layers=(
            PresetLayerTemplate(
                name="spack",
                kind=LayerKind.SPACK,
                namespace="spack",
                defaults={},
            ),
            PresetLayerTemplate(
                name="uv",
                kind=LayerKind.PYTHON_UV,
                namespace="python",
                defaults={"manager": "uv"},
            ),
        ),
        expected_rules=("spack_python_abi_isolation",),
    ),
    "container-uv": EnvironmentPreset(
        name="container-uv",
        description="Portable container (Apptainer/Podman/K8s) + host fabric + uv overlay.",
        layers=(
            PresetLayerTemplate(
                name="container",
                kind=LayerKind.CONTAINER,
                namespace="container",
                defaults={"runtime": "auto"},
            ),
            PresetLayerTemplate(
                name="host_fabric",
                kind=LayerKind.HOST_FABRIC,
                namespace="host_fabric",
                defaults={"provider": "auto"},
            ),
            PresetLayerTemplate(
                name="uv",
                kind=LayerKind.PYTHON_UV,
                namespace="python",
                defaults={"manager": "uv"},
            ),
        ),
        expected_rules=(
            "container_host_fabric_injection",
            "container_python_nested_overlay",
        ),
    ),
    "container-pyxis-uv": EnvironmentPreset(
        name="container-pyxis-uv",
        description="Slurm/Pyxis container + host fabric + squashfs uv overlay.",
        layers=(
            PresetLayerTemplate(
                name="container",
                kind=LayerKind.CONTAINER,
                namespace="container",
                defaults={"runtime": "pyxis"},
            ),
            PresetLayerTemplate(
                name="host_fabric",
                kind=LayerKind.HOST_FABRIC,
                namespace="host_fabric",
                defaults={"provider": "auto"},
            ),
            PresetLayerTemplate(
                name="uv",
                kind=LayerKind.PYTHON_UV,
                namespace="python",
                defaults={"manager": "uv", "venv_layout": "squashfs"},
            ),
        ),
        expected_rules=(
            "container_host_fabric_injection",
            "container_python_nested_overlay",
        ),
    ),
    "modules-uv": EnvironmentPreset(
        name="modules-uv",
        description="Facility Lmod/Tcl modules (or EESSI) + uv Python overlay.",
        layers=(
            PresetLayerTemplate(
                name="modules",
                kind=LayerKind.MODULES,
                namespace="modules",
                defaults={"manager": "lmod", "purge": True},
            ),
            PresetLayerTemplate(
                name="uv",
                kind=LayerKind.PYTHON_UV,
                namespace="python",
                defaults={"manager": "uv"},
            ),
        ),
        expected_rules=("modules_python_toolchain_capture",),
    ),
    "pip": EnvironmentPreset(
        name="pip",
        description="Host user-managed base + pip Python overlay (v1 pip parity).",
        layers=(
            PresetLayerTemplate(
                name="host",
                kind=LayerKind.USER_MANAGED,
                namespace="custom",
                defaults={},
            ),
            PresetLayerTemplate(
                name="pip",
                kind=LayerKind.PYTHON_PIP,
                namespace="python",
                defaults={"manager": "pip"},
            ),
        ),
        expected_rules=(),
    ),
    "user-managed": EnvironmentPreset(
        name="user-managed",
        description="Host/user-managed environment recording provenance without building.",
        layers=(
            PresetLayerTemplate(
                name="user_managed",
                kind=LayerKind.USER_MANAGED,
                namespace="custom",
                defaults={},
            ),
        ),
        expected_rules=(),
    ),
    "eessi": EnvironmentPreset(
        name="eessi",
        description="EESSI CVMFS software stack (v1 eessi parity).",
        layers=(
            PresetLayerTemplate(
                name="eessi",
                kind=LayerKind.EESSI,
                namespace="modules",
                defaults={"manager": "eessi"},
            ),
        ),
        expected_rules=(),
    ),
}

_KNOWN_TOP_LEVEL_ENV_KEYS = frozenset(
    {"preset", "stack_id", "target_arch", "target_os", "layers", *NAMESPACE_ALLOWED_KEYS.keys()}
)


def validate_environment_namespaces(
    raw_env_config: Mapping[str, Any],
) -> list[ValidationDiagnostic]:
    """Validate explicit top-level and per-namespace spec keys in an `environment:` mapping."""
    diagnostics: list[ValidationDiagnostic] = []
    for key in sorted(raw_env_config.keys()):
        if key not in _KNOWN_TOP_LEVEL_ENV_KEYS:
            diagnostics.append(
                ValidationDiagnostic(
                    severity="error",
                    layer_name="<environment>",
                    code="E_UNKNOWN_TOP_LEVEL_NAMESPACE",
                    message=(
                        f"Unknown top-level environment key {key!r}; all layer specs must use "
                        "explicit namespaces."
                    ),
                    remediation=(
                        "Use explicit namespaces: container, spack, modules, host_fabric, "
                        "python, custom (or preset)."
                    ),
                )
            )
            continue
        if key in NAMESPACE_ALLOWED_KEYS:
            sub = raw_env_config[key]
            if not isinstance(sub, Mapping):
                diagnostics.append(
                    ValidationDiagnostic(
                        severity="error",
                        layer_name=key,
                        code="E_NAMESPACE_NOT_MAPPING",
                        message=f"Namespace {key!r} must be a mapping, got {type(sub).__name__}.",
                    )
                )
                continue
            allowed = NAMESPACE_ALLOWED_KEYS[key]
            diagnostics.extend(
                ValidationDiagnostic(
                    severity="error",
                    layer_name=key,
                    code="E_UNKNOWN_SPEC_KEY",
                    message=f"Unknown key {sub_key!r} inside namespace {key!r}.",
                    remediation=f"Allowed keys: {', '.join(sorted(allowed))}.",
                )
                for sub_key in sorted(sub.keys())
                if sub_key not in allowed
            )
    return diagnostics


def expand_preset(
    preset_name: str,
    namespace_specs: Mapping[str, Mapping[str, Any]] | None = None,
    *,
    stack_id: str | None = None,
    target_arch: str = "x86_64",
    target_os: str = "linux",
    git_overlay: Mapping[str, Any] | None = None,
) -> EnvironmentStackIR:
    """Expand curated preset name + per-namespace overrides into canonical `EnvironmentStackIR`."""
    if preset_name not in CURATED_PRESETS:
        raise EnvironmentValidationError(
            f"Unknown environment preset {preset_name!r}. "
            f"Available presets: {', '.join(sorted(CURATED_PRESETS.keys()))}."
        )

    ns_specs: dict[str, Mapping[str, Any]] = dict(namespace_specs or {})
    diags = validate_environment_namespaces(ns_specs)
    errors = [d for d in diags if d.severity == "error"]
    if errors:
        raise EnvironmentValidationError("; ".join(d.message for d in errors))

    preset = CURATED_PRESETS[preset_name]
    layers: list[LayerIR] = []
    for idx, tmpl in enumerate(preset.layers):
        merged_spec: dict[str, Any] = dict(tmpl.defaults)
        user_ns = ns_specs.get(tmpl.namespace)
        if user_ns:
            merged_spec.update(user_ns)
        layers.append(
            LayerIR(
                name=tmpl.name,
                kind=tmpl.kind,
                namespace=tmpl.namespace,
                order_index=idx,
                spec=merged_spec,
            )
        )

    # Optionally append explicit GitOverlayLayer if configured
    if git_overlay:
        layers.append(
            LayerIR(
                name="git_overlay",
                kind=LayerKind.GIT_OVERLAY,
                namespace="python",
                order_index=len(layers),
                spec=dict(git_overlay),
            )
        )

    prelim = EnvironmentStackIR(
        stack_id=stack_id or f"preset:{preset.name}",
        layers=tuple(layers),
        env_hash=_PLACEHOLDER_ENV_HASH,
        target_arch=target_arch,
        target_os=target_os,
        locked=False,
        preset=preset.name,
        pairwise_rules=preset.expected_rules,
    )
    computed_hash = compute_env_hash(prelim)
    return EnvironmentStackIR(
        stack_id=prelim.stack_id,
        layers=prelim.layers,
        env_hash=computed_hash,
        target_arch=prelim.target_arch,
        target_os=prelim.target_os,
        locked=False,
        preset=prelim.preset,
        pairwise_rules=prelim.pairwise_rules,
    )


def resolve_v1_package_manager(
    package_manager: str | None,
    *,
    spack_spec: Mapping[str, Any] | None = None,
    python_spec: Mapping[str, Any] | None = None,
    modules_spec: Mapping[str, Any] | None = None,
    container_spec: Mapping[str, Any] | None = None,
    host_fabric_spec: Mapping[str, Any] | None = None,
    stack_id: str | None = None,
    target_arch: str = "x86_64",
    target_os: str = "linux",
) -> EnvironmentStackIR:
    """Resolve a Ramble v1 `package_manager` name (or v2 preset) into an `EnvironmentStackIR`.

    Supports all v1 package managers (`spack`, `spack-pip`, `pip`, `eessi`, `user-managed`,
    `none`, `None`) as well as all curated v2 presets.
    """
    normalized = (package_manager or "user-managed").strip().lower()
    v1_aliases = {
        "none": "user-managed",
        "user_managed": "user-managed",
        "user-managed": "user-managed",
        "spack": "spack",
        "spack-pip": "spack-pip",
        "spack_pip": "spack-pip",
        "pip": "pip",
        "eessi": "eessi",
    }
    preset_name = v1_aliases.get(normalized, normalized)
    if preset_name not in CURATED_PRESETS:
        raise EnvironmentValidationError(
            f"Unsupported v1 package_manager / preset {package_manager!r}."
        )

    ns_specs: dict[str, Mapping[str, Any]] = {}
    if spack_spec:
        ns_specs["spack"] = spack_spec
    if python_spec:
        ns_specs["python"] = python_spec
    if modules_spec:
        ns_specs["modules"] = modules_spec
    if container_spec:
        ns_specs["container"] = container_spec
    if host_fabric_spec:
        ns_specs["host_fabric"] = host_fabric_spec

    return expand_preset(
        preset_name,
        ns_specs,
        stack_id=stack_id or f"v1:{normalized}",
        target_arch=target_arch,
        target_os=target_os,
    )
