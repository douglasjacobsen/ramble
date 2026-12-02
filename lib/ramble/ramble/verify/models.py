# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Core types, exit codes, and protocols for `ramble.verify` (ADR-13, RFC 004)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import IntEnum
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from ramble.ir import (
    IR_SCHEMA_VERSION,
    ArtifactRefIR,
    AssertionIR,
    AssertionKind,
    AssertionScope,
    AssertionSeverity,
    ExperimentIR,
    SystemProfileIR,
    generate_uuidv7,
)

AssertionStatus = Literal["PASS", "WARN", "FAIL"]


class VerificationExitCode(IntEnum):
    """Deterministic CI exit codes for `ramble verify` (RFC 004 Section 4.6)."""

    OK = 0
    ASSERTION_FAIL = 1
    STRICT_WARN = 2
    CONFIG_ERROR = 3
    CAMPAIGN_INCOMPLETE = 4


class VerificationConfigError(RuntimeError):
    """Raised on configuration/infrastructure error during verification (exit code 3)."""


@dataclass(frozen=True)
class AssertionResult:
    """1-to-1 mapping to RFC 002's `assertions` Lakehouse table + CI diagnostics."""

    schema_version: str
    campaign_id: str
    run_id: str | None
    assertion_name: str
    scope: Literal["run", "campaign"]
    status: AssertionStatus
    observed: float | str | None
    expected: float | str | None
    p_value: float | None = None
    baseline_ref: str | None = None
    message: str = ""
    effect_size_pct: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    n_baseline: int | None = None
    n_candidate: int | None = None
    test_method: str | None = None
    source_location: str | None = None
    assertion_type: str | None = None
    metric_name: str | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "campaign_id": self.campaign_id,
            "run_id": self.run_id,
            "assertion_name": self.assertion_name,
            "assertion_type": self.assertion_type,
            "scope": self.scope,
            "status": self.status,
            "metric_name": self.metric_name,
            "observed": self.observed,
            "expected": self.expected,
            "p_value": self.p_value,
            "baseline_ref": self.baseline_ref,
            "message": self.message,
            "effect_size_pct": self.effect_size_pct,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "n_baseline": self.n_baseline,
            "n_candidate": self.n_candidate,
            "test_method": self.test_method,
            "source_location": self.source_location,
            "diagnostics": dict(self.diagnostics),
        }

    def to_lakehouse_row(self, *, evaluated_at: datetime | None = None) -> dict[str, Any]:
        """Project to RFC 002 `ASSERTIONS_SCHEMA` columns."""
        obs_num = float(self.observed) if isinstance(self.observed, (int, float)) else None
        obs_str = str(self.observed) if isinstance(self.observed, str) else None
        exp_num = float(self.expected) if isinstance(self.expected, (int, float)) else None
        exp_str = str(self.expected) if isinstance(self.expected, str) else None
        sample_n = (
            self.n_candidate
            if self.n_candidate is not None
            else (self.n_baseline if self.n_baseline is not None else None)
        )
        return {
            "schema_version": self.schema_version,
            "assertion_id": generate_uuidv7(),
            "run_id": self.run_id,
            "campaign_id": self.campaign_id,
            "assertion_name": self.assertion_name,
            "assertion_type": self.assertion_type or "unknown",
            "scope": self.scope,
            "status": self.status,
            "metric_name": self.metric_name,
            "observed": obs_num,
            "expected": exp_num,
            "observed_str": obs_str,
            "expected_str": exp_str,
            "test_method": self.test_method,
            "p_value": self.p_value,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "effect_size": self.effect_size_pct,
            "effect_size_pct": self.effect_size_pct,
            "sample_n": sample_n,
            "n_baseline": self.n_baseline,
            "n_candidate": self.n_candidate,
            "baseline_ref": self.baseline_ref,
            "message": self.message,
            "evaluated_at": evaluated_at or datetime.now(timezone.utc),
        }


def map_condition_to_status(
    met: bool,
    severity: AssertionSeverity | str,
) -> AssertionStatus:
    """Apply RFC 004 severity mapping: MET -> PASS; NOT_MET -> FAIL/WARN/PASS(info)."""
    if met:
        return "PASS"
    sev = AssertionSeverity(severity)
    if sev == AssertionSeverity.FAIL:
        return "FAIL"
    if sev == AssertionSeverity.WARN:
        return "WARN"
    return "PASS"


def compute_exit_code(
    results: Sequence[AssertionResult],
    *,
    strict: bool = False,
    config_error: bool = False,
    campaign_incomplete: bool = False,
) -> int:
    """Compute deterministic RFC 004 Section 4.6 CI exit code (0..4)."""
    if config_error:
        return int(VerificationExitCode.CONFIG_ERROR)
    if campaign_incomplete:
        return int(VerificationExitCode.CAMPAIGN_INCOMPLETE)
    if any(r.status == "FAIL" for r in results):
        return int(VerificationExitCode.ASSERTION_FAIL)
    if strict and any(r.status == "WARN" for r in results):
        return int(VerificationExitCode.STRICT_WARN)
    return int(VerificationExitCode.OK)


@dataclass
class VerificationContext:
    """Runtime data bundle supplied to every AssertionEvaluator."""

    campaign_id: str
    run_id: str | None = None
    experiment: ExperimentIR | None = None
    run_dir: Path | None = None
    # Single-run extracted metrics: {metric_name: value} or {(context, name): value}
    metrics_summary: Mapping[str, Any] = field(default_factory=dict)
    # Multi-run records for campaign-scope verification
    # (run_id, workload, system, env_hash, status, params, metrics, cost_usd, energy_kwh)
    runs_data: Sequence[Mapping[str, Any]] = ()
    # Historical lakehouse baseline rows (matching v_baseline_metrics columns)
    lakehouse_baseline_rows: Sequence[Mapping[str, Any]] = ()
    # Optional lakehouse query callable: (sql_where: str | None) -> list[dict[str, Any]]
    lakehouse_query_fn: Callable[[str | None], Sequence[Mapping[str, Any]]] | None = None
    artifacts: Sequence[ArtifactRefIR] = ()
    system_profiles: Mapping[str, SystemProfileIR] = field(default_factory=dict)
    app_instance: Any = None
    callable_registry: Mapping[str, Callable[..., Any]] = field(default_factory=dict)
    v1_readers: Mapping[str, Any] = field(default_factory=dict)
    baseline_dir: Path | None = None
    variables: Mapping[str, Any] = field(default_factory=dict)
    source_location: str | None = None


@runtime_checkable
class AssertionEvaluator(Protocol):
    """Entry-point plugin contract for `ramble.assertions` (RFC 004 Section 4.1)."""

    kind: str

    def evaluate(
        self,
        assertion: AssertionIR,
        ctx: VerificationContext,
    ) -> list[AssertionResult]:
        """Evaluate `assertion` under `ctx` and return AssertionResult list."""


__all__ = [
    "IR_SCHEMA_VERSION",
    "AssertionKind",
    "AssertionScope",
    "AssertionSeverity",
    "AssertionStatus",
    "VerificationExitCode",
    "VerificationConfigError",
    "AssertionResult",
    "map_condition_to_status",
    "compute_exit_code",
    "VerificationContext",
    "AssertionEvaluator",
]
