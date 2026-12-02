# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Ramble v1 -> Canonical IR Compatibility Compiler (`ramble.ir.compat`)."""

from __future__ import annotations

from ramble.ir.compat.application import V1PhaseHookBridge
from ramble.ir.compat.expander import (
    DEFERRED_MATERIALIZATION_TOKENS,
    TwoPhaseExpander,
    expand_matrix_dimensions,
    safe_eval_expr,
)
from ramble.ir.compat.modifier import V1ExecutableModifierBridge
from ramble.ir.compat.pipeline import (
    compile_snapshot,
    compile_workspace,
    compile_workspace_object,
    compile_yaml,
)
from ramble.ir.compat.workspace import (
    CompatCompileError,
    CompatConflictError,
    RambleDeprecationWarning,
    WorkspaceSnapshot,
)

__all__ = [
    "DEFERRED_MATERIALIZATION_TOKENS",
    "CompatCompileError",
    "CompatConflictError",
    "RambleDeprecationWarning",
    "TwoPhaseExpander",
    "V1ExecutableModifierBridge",
    "V1PhaseHookBridge",
    "WorkspaceSnapshot",
    "compile_snapshot",
    "compile_workspace",
    "compile_workspace_object",
    "compile_yaml",
    "expand_matrix_dimensions",
    "safe_eval_expr",
]
