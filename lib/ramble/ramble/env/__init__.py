# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Ramble 2.0 Nested Execution-Context Environment Stack (`ramble.env`, ADR-08)."""

from __future__ import annotations

from ramble.env.compat import (
    BUILTIN_COMPAT_RULES,
    CompatibilityRule,
    ContainerHostFabricInjectionRule,
    ContainerPythonNestedOverlayRule,
    ModulesPythonToolchainCaptureRule,
    SpackPythonAbiIsolationRule,
    default_compat_rules,
    resolve_compat_rule,
)
from ramble.env.context import LayerContext, project_runtime_context
from ramble.env.errors import (
    EnvironmentConflictError,
    EnvironmentMaterializationError,
    EnvironmentResolutionError,
    EnvironmentValidationError,
    RambleEnvironmentError,
)
from ramble.env.layers import (
    BUILTIN_LAYERS_BY_KIND,
    BaseEnvironmentLayer,
    ContainerLayer,
    EessiLayer,
    EnvironmentLayer,
    GitOverlayLayer,
    HostFabricLayer,
    ModuleLayer,
    ModulesLayer,
    PipPythonLayer,
    PythonPipLayer,
    PythonUvLayer,
    SpackLayer,
    UserManagedLayer,
    UvPythonLayer,
)
from ramble.env.presets import (
    CURATED_PRESETS,
    EnvironmentPreset,
    PresetLayerTemplate,
    expand_preset,
    resolve_v1_package_manager,
    validate_environment_namespaces,
)
from ramble.env.stack import EnvironmentStack
from ramble.env.types import (
    LAYER_KIND_NAMESPACE,
    LAYER_KIND_ROLE,
    NAMESPACE_ALLOWED_KEYS,
    SCHEMA_VERSION,
    CommandSpec,
    EnvOp,
    EnvVarOp,
    ExecWrapper,
    LauncherFlag,
    LayerLockArtifact,
    LayerRole,
    MountSpec,
    ResolvedEnvStack,
    ToolchainPaths,
    ValidationDiagnostic,
)

__all__ = [
    "BUILTIN_COMPAT_RULES",
    "BUILTIN_LAYERS_BY_KIND",
    "CURATED_PRESETS",
    "LAYER_KIND_NAMESPACE",
    "LAYER_KIND_ROLE",
    "NAMESPACE_ALLOWED_KEYS",
    "SCHEMA_VERSION",
    "BaseEnvironmentLayer",
    "CommandSpec",
    "CompatibilityRule",
    "ContainerHostFabricInjectionRule",
    "ContainerLayer",
    "ContainerPythonNestedOverlayRule",
    "EessiLayer",
    "EnvOp",
    "EnvVarOp",
    "EnvironmentConflictError",
    "EnvironmentLayer",
    "EnvironmentMaterializationError",
    "EnvironmentPreset",
    "EnvironmentResolutionError",
    "EnvironmentStack",
    "EnvironmentValidationError",
    "ExecWrapper",
    "GitOverlayLayer",
    "HostFabricLayer",
    "LauncherFlag",
    "LayerContext",
    "LayerLockArtifact",
    "LayerRole",
    "ModuleLayer",
    "ModulesLayer",
    "ModulesPythonToolchainCaptureRule",
    "MountSpec",
    "PipPythonLayer",
    "PresetLayerTemplate",
    "PythonPipLayer",
    "PythonUvLayer",
    "RambleEnvironmentError",
    "ResolvedEnvStack",
    "SpackLayer",
    "SpackPythonAbiIsolationRule",
    "ToolchainPaths",
    "UserManagedLayer",
    "UvPythonLayer",
    "ValidationDiagnostic",
    "default_compat_rules",
    "expand_preset",
    "project_runtime_context",
    "resolve_compat_rule",
    "resolve_v1_package_manager",
    "validate_environment_namespaces",
]
