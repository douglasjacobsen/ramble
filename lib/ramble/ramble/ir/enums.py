# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Shared canonical enums for Ramble 2.0 IR (RFCs 001-004).

Hard ADR-15 rule: stdlib-only imports. Zero third-party dependencies.
"""

from __future__ import annotations

from enum import Enum


class StrEnumCompat(str, Enum):
    """Python 3.10-compatible string Enum (stdlib StrEnum requires 3.11+)."""

    def __str__(self) -> str:
        return self.value


class RunStatus(StrEnumCompat):
    """Canonical 13-state experiment lifecycle across RFCs 001-004."""

    PENDING = "PENDING"
    STAGING = "STAGING"
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    PREEMPTED = "PREEMPTED"
    WALLTIME_LIMIT = "WALLTIME_LIMIT"
    HW_FAULT = "HW_FAULT"
    RESUMING = "RESUMING"
    VERIFYING = "VERIFYING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    EARLY_STOPPED = "EARLY_STOPPED"
    CANCELED = "CANCELED"


class FaultClass(StrEnumCompat):
    """Canonical 8 fault classifications (ADR-10, RFC 003)."""

    WALLTIME_LIMIT = "WALLTIME_LIMIT"
    PREEMPTED = "PREEMPTED"
    GPU_XID = "GPU_XID"
    NCCL_TIMEOUT = "NCCL_TIMEOUT"
    NODE_UNREACHABLE = "NODE_UNREACHABLE"
    OOM = "OOM"
    APP_ERROR = "APP_ERROR"
    UNKNOWN = "UNKNOWN"


class ArtifactRole(StrEnumCompat):
    """Canonical 11 artifact roles (ADR-12, RFC 002)."""

    INPUT = "input"
    CHECKPOINT = "checkpoint"
    MODEL = "model"
    PROFILE_CALI = "profile_cali"
    TRACE_KINETO = "trace_kineto"
    TRACE_NSYS = "trace_nsys"
    TRACE_XPROF = "trace_xprof"
    OTEL_SPANS = "otel_spans"
    RO_CRATE = "ro_crate"
    LOCKFILE = "lockfile"
    LOG = "log"


class StorageMode(StrEnumCompat):
    """Hybrid artifact storage strategy (ADR-12, RFC 002)."""

    CAS = "cas"
    REFERENCE = "reference"


class RetentionPolicyKind(StrEnumCompat):
    """Named YAML/CLI shorthand modes expanding into composable RetentionPolicyIR (ADR-12)."""

    KEEP_ALL = "keep_all"
    KEEP_LATEST = "keep_latest"
    KEEP_BEST_K = "keep_best_k"
    PRUNE_ON_SUCCESS = "prune_on_success"


class CampaignMode(StrEnumCompat):
    """Frontier execution topology (ADR-03, RFC 004)."""

    MATRIX = "matrix"
    DAG = "dag"
    POLICY = "policy"


class MaterializationMode(StrEnumCompat):
    """Filesystem materialization policy (ADR-06, RFC 002)."""

    EAGER = "eager"
    LAZY = "lazy"
    EPHEMERAL = "ephemeral"


class DispatchMode(StrEnumCompat):
    """Remote dispatch channel (ADR-05, RFC 004)."""

    DIRECT_PUSH = "direct_push"
    PULL_RELAY = "pull_relay"


class LayerKind(StrEnumCompat):
    """Nested LayerContext environment layer type (ADR-08, RFC 003)."""

    CONTAINER = "container"
    SPACK = "spack"
    MODULES = "modules"
    EESSI = "eessi"
    HOST_FABRIC = "host_fabric"
    PYTHON_UV = "python_uv"
    PYTHON_PIP = "python_pip"
    GIT_OVERLAY = "git_overlay"
    USER_MANAGED = "user_managed"
    CUSTOM = "custom"


class AssertionKind(StrEnumCompat):
    """Verification rule type spanning v1 success_criteria + v2 engine (ADR-13, RFC 004)."""

    STRING = "string"
    FOM_COMPARISON = "fom_comparison"
    APPLICATION_FUNCTION = "application_function"
    NUMERICAL_DIFF = "numerical_diff"
    BASELINE_COMPARE = "baseline_compare"
    CAMPAIGN_INVARIANT = "campaign_invariant"


class AssertionScope(StrEnumCompat):
    """Scope at which an assertion is evaluated."""

    RUN = "run"
    CAMPAIGN = "campaign"


class AssertionSeverity(StrEnumCompat):
    """CI gate behavior on assertion violation."""

    FAIL = "fail"
    WARN = "warn"
    INFO = "info"


class StatTestKind(StrEnumCompat):
    """Noise-resilient statistical comparison test (ADR-13, RFC 004)."""

    NONE = "none"
    PCT_TOLERANCE = "pct_tolerance"
    WELCH_T = "welch_t"
    MANN_WHITNEY_U = "mann_whitney_u"
    BOOTSTRAP_CI = "bootstrap_ci"
    AUTO = "auto"


class BaselineSourceKind(StrEnumCompat):
    """Source of historical reference data for baseline_compare."""

    GIT_FILE = "git_file"
    LAKEHOUSE_QUERY = "lakehouse_query"
    ROLLING_LAST = "rolling_last"
    V1_RESULTS_DB = "v1_results_db"


class ValidationMode(StrEnumCompat):
    """Validation strictness for schema evolution (RFC 001 Section 3.8)."""

    STRICT = "strict"
    COMPAT = "compat"
