# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Fault tolerance, preemption, bad-node exclusion, and walltime chaining (ADR-10)."""

from __future__ import annotations

from ramble.execution.faults.checkpoint import CheckpointResumeModifierBuilder
from ramble.execution.faults.classifiers import (
    APP_INDUCED_XID_CODES,
    HARDWARE_XID_CODES,
    AppErrorFaultClassifier,
    CompositeFaultClassifierChain,
    DcgmXidFaultClassifier,
    FaultClassifier,
    FaultDiagnosis,
    FaultEvidence,
    FluxFaultClassifier,
    KubernetesFaultClassifier,
    NcclTimeoutFaultClassifier,
    NodeUnreachableFaultClassifier,
    OomFaultClassifier,
    PreemptionSignalClassifier,
    SchedulerCompositeClassifier,
    SlurmFaultClassifier,
    WalltimeFaultClassifier,
    default_fault_classifiers,
)
from ramble.execution.faults.lifecycle import (
    ALLOWED_TRANSITIONS,
    TERMINAL_STATUSES,
    AttemptRecord,
    LifecycleTransitionError,
    RunLifecycleEngine,
    RunLifecycleState,
)
from ramble.execution.faults.retry import (
    ExcludedNodeEntry,
    ExcludedNodeRegistry,
    FaultPolicyControls,
    RetryDecision,
    RetryDecisionEngine,
)

__all__ = [
    "ALLOWED_TRANSITIONS",
    "APP_INDUCED_XID_CODES",
    "HARDWARE_XID_CODES",
    "TERMINAL_STATUSES",
    "AppErrorFaultClassifier",
    "AttemptRecord",
    "CheckpointResumeModifierBuilder",
    "CompositeFaultClassifierChain",
    "DcgmXidFaultClassifier",
    "ExcludedNodeEntry",
    "ExcludedNodeRegistry",
    "FaultClassifier",
    "FaultDiagnosis",
    "FaultEvidence",
    "FaultPolicyControls",
    "FluxFaultClassifier",
    "KubernetesFaultClassifier",
    "LifecycleTransitionError",
    "NcclTimeoutFaultClassifier",
    "NodeUnreachableFaultClassifier",
    "OomFaultClassifier",
    "PreemptionSignalClassifier",
    "RetryDecision",
    "RetryDecisionEngine",
    "RunLifecycleEngine",
    "RunLifecycleState",
    "SchedulerCompositeClassifier",
    "SlurmFaultClassifier",
    "WalltimeFaultClassifier",
    "default_fault_classifiers",
]
