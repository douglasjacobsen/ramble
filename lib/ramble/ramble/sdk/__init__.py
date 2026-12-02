# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Tier 3 Typed Python SDK for Ramble 2.0 (`import ramble.sdk as r`)."""

from __future__ import annotations

from ramble.ir.enums import (
    ArtifactRole,
    AssertionSeverity,
    BaselineSourceKind,
    FaultClass,
    MaterializationMode,
    RunStatus,
    StatTestKind,
    StorageMode,
)
from ramble.ir.models import (
    ArtifactRefIR,
    AssertionIR,
    CampaignIR,
    EnvironmentStackIR,
    ExperimentIR,
    MetricExtractorIR,
    ModifierIR,
    ResourceRequestIR,
    RetryPolicyIR,
    SystemProfileIR,
    WorkloadIR,
)
from ramble.sdk.builders import (
    WorkloadBuilder,
    app,
    assert_baseline,
    assert_invariant,
    assert_string,
    env,
    inline,
    mod,
    resources,
    retry,
    system,
    workload,
)
from ramble.sdk.campaign import (
    Campaign,
    CampaignResult,
    RunHandle,
    workflow,
)
from ramble.sdk.emitter import (
    FrontierExecutor,
    RunContext,
    RunFuture,
    RunOutcome,
    WorkflowContext,
)

__all__ = [
    # Core SDK drivers & contexts
    "Campaign",
    "CampaignResult",
    "FrontierExecutor",
    "RunContext",
    "RunFuture",
    "RunHandle",
    "RunOutcome",
    "WorkflowContext",
    # Builders & decorators
    "WorkloadBuilder",
    "app",
    "inline",
    "workload",
    "workflow",
    "mod",
    "env",
    "system",
    "resources",
    "retry",
    "assert_baseline",
    "assert_string",
    "assert_invariant",
    # Re-exported IR types & enums
    "ArtifactRole",
    "AssertionSeverity",
    "BaselineSourceKind",
    "FaultClass",
    "MaterializationMode",
    "RunStatus",
    "StatTestKind",
    "StorageMode",
    "ArtifactRefIR",
    "AssertionIR",
    "CampaignIR",
    "EnvironmentStackIR",
    "ExperimentIR",
    "MetricExtractorIR",
    "ModifierIR",
    "ResourceRequestIR",
    "RetryPolicyIR",
    "SystemProfileIR",
    "WorkloadIR",
]
