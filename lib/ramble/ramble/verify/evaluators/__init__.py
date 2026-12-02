# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Built-in AssertionEvaluator package covering all 6 canonical AssertionKinds (ADR-13)."""

from __future__ import annotations

from ramble.verify.evaluators._core import (
    ApplicationFunctionEvaluator,
    BaselineCompareEvaluator,
    CampaignInvariantEvaluator,
    FomComparisonEvaluator,
    NumericalDiffEvaluator,
    StringAssertionEvaluator,
    safe_eval_formula,
    update_git_baseline,
)
from ramble.verify.evaluators.legacy import (
    AppFunctionEvaluator,
    StringCriterionEvaluator,
)

__all__ = [
    "safe_eval_formula",
    "StringAssertionEvaluator",
    "StringCriterionEvaluator",
    "FomComparisonEvaluator",
    "ApplicationFunctionEvaluator",
    "AppFunctionEvaluator",
    "NumericalDiffEvaluator",
    "update_git_baseline",
    "BaselineCompareEvaluator",
    "CampaignInvariantEvaluator",
]
