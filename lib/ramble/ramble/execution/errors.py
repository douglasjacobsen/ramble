# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Exception hierarchy for Ramble 2.0 Structured Execution Plans (`ramble.execution`)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ramble.error import RambleError


class ExecutionPlanError(RambleError):
    """Base error for ExecutionPlan construction, validation, and compilation."""


class PlanValidationError(ExecutionPlanError, ValueError):
    """Compile-time validation failure (resource claim conflict, cycle, capability, budget)."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        remediation: str | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        self.code = code
        self.remediation = remediation
        self.details: dict[str, Any] = dict(details or {})
        formatted = f"PlanValidationError [{code}]: {message}"
        if remediation:
            formatted = f"{formatted}\n  Fix: {remediation}"
        super().__init__(formatted)


class PlanCompilationError(ExecutionPlanError):
    """Raised when an ExecutionPlanCompiler cannot render a target backend artifact."""
