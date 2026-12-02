# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""v1-compatible assertion evaluators (string, fom_comparison, application_function)."""

from __future__ import annotations

from ramble.verify.evaluators._core import (
    ApplicationFunctionEvaluator,
    FomComparisonEvaluator,
    StringAssertionEvaluator,
    safe_eval_formula,
)

StringCriterionEvaluator = StringAssertionEvaluator
AppFunctionEvaluator = ApplicationFunctionEvaluator

__all__ = [
    "safe_eval_formula",
    "StringAssertionEvaluator",
    "StringCriterionEvaluator",
    "FomComparisonEvaluator",
    "ApplicationFunctionEvaluator",
    "AppFunctionEvaluator",
]
