# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Ramble 2.0 Baseline-Aware Statistical Verification & CI Engine (`ramble.verify`, ADR-13)."""

from __future__ import annotations

from ramble.verify.engine import VerificationEngine
from ramble.verify.evaluators import (
    ApplicationFunctionEvaluator,
    BaselineCompareEvaluator,
    CampaignInvariantEvaluator,
    FomComparisonEvaluator,
    NumericalDiffEvaluator,
    StringAssertionEvaluator,
    safe_eval_formula,
    update_git_baseline,
)
from ramble.verify.models import (
    AssertionEvaluator,
    AssertionResult,
    AssertionStatus,
    VerificationConfigError,
    VerificationContext,
    VerificationExitCode,
    compute_exit_code,
    map_condition_to_status,
)
from ramble.verify.reporters import (
    format_json_report,
    format_junit_xml,
    format_markdown_report,
    format_sarif_json,
)
from ramble.verify.stats import (
    Direction,
    InsufficientAction,
    StatMethod,
    StatTestResult,
    SummaryStats,
    benjamini_hochberg_adjust,
    bootstrap_ci_test,
    compute_delta_pct,
    iqr_anomaly_filter,
    mann_whitney_u_test,
    pct_tolerance_test,
    run_statistical_comparison,
    student_t_cdf,
    welch_t_test,
)
from ramble.verify.v1_readers import (
    BigQueryV1ResultsReader,
    JsonV1ResultsReader,
    SqlV1ResultsReader,
    UnsafeQueryError,
    V1ResultsReader,
    evaluate_safe_predicate,
    get_v1_results_reader,
    register_v1_results_reader,
    validate_readonly_select_sql,
    validate_safe_predicate,
)

__all__ = [
    "AssertionStatus",
    "VerificationExitCode",
    "VerificationConfigError",
    "AssertionResult",
    "map_condition_to_status",
    "compute_exit_code",
    "VerificationContext",
    "AssertionEvaluator",
    "Direction",
    "StatMethod",
    "InsufficientAction",
    "SummaryStats",
    "StatTestResult",
    "student_t_cdf",
    "compute_delta_pct",
    "iqr_anomaly_filter",
    "pct_tolerance_test",
    "welch_t_test",
    "mann_whitney_u_test",
    "bootstrap_ci_test",
    "run_statistical_comparison",
    "benjamini_hochberg_adjust",
    "UnsafeQueryError",
    "validate_safe_predicate",
    "validate_readonly_select_sql",
    "evaluate_safe_predicate",
    "V1ResultsReader",
    "JsonV1ResultsReader",
    "SqlV1ResultsReader",
    "BigQueryV1ResultsReader",
    "register_v1_results_reader",
    "get_v1_results_reader",
    "safe_eval_formula",
    "StringAssertionEvaluator",
    "FomComparisonEvaluator",
    "ApplicationFunctionEvaluator",
    "NumericalDiffEvaluator",
    "update_git_baseline",
    "BaselineCompareEvaluator",
    "CampaignInvariantEvaluator",
    "VerificationEngine",
    "format_junit_xml",
    "format_sarif_json",
    "format_markdown_report",
    "format_json_report",
]
