# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Pairwise compatibility rules engine for nested `EnvironmentStack` layers (ADR-08)."""

from __future__ import annotations

from ramble.env.compat.rules import (
    BUILTIN_COMPAT_RULES,
    CompatibilityRule,
    ContainerHostFabricInjectionRule,
    ContainerPythonNestedOverlayRule,
    ModulesPythonToolchainCaptureRule,
    SpackPythonAbiIsolationRule,
    default_compat_rules,
    resolve_compat_rule,
)

__all__ = [
    "BUILTIN_COMPAT_RULES",
    "CompatibilityRule",
    "ContainerHostFabricInjectionRule",
    "ContainerPythonNestedOverlayRule",
    "ModulesPythonToolchainCaptureRule",
    "SpackPythonAbiIsolationRule",
    "default_compat_rules",
    "resolve_compat_rule",
]
