# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""VerificationEngine orchestrating all 6 built-in evaluators and custom plugins (ADR-13)."""

from __future__ import annotations

from collections.abc import Sequence

from ramble.ir import AssertionIR, CampaignIR, ExperimentIR
from ramble.verify.evaluators import (
    ApplicationFunctionEvaluator,
    BaselineCompareEvaluator,
    CampaignInvariantEvaluator,
    FomComparisonEvaluator,
    NumericalDiffEvaluator,
    StringAssertionEvaluator,
)
from ramble.verify.models import (
    AssertionEvaluator,
    AssertionResult,
    VerificationConfigError,
    VerificationContext,
    compute_exit_code,
)


class VerificationEngine:
    """Evaluates run-scope and campaign-scope AssertionIR lists via registered evaluators."""

    def __init__(self, *, extra_evaluators: Sequence[AssertionEvaluator] = ()) -> None:
        self._evaluators: dict[str, AssertionEvaluator] = {
            ev.kind: ev
            for ev in (
                StringAssertionEvaluator(),
                FomComparisonEvaluator(),
                ApplicationFunctionEvaluator(),
                NumericalDiffEvaluator(),
                BaselineCompareEvaluator(),
                CampaignInvariantEvaluator(),
            )
        }
        for ev in extra_evaluators:
            self._evaluators[ev.kind] = ev

    def register_evaluator(self, evaluator: AssertionEvaluator) -> None:
        self._evaluators[evaluator.kind] = evaluator

    def evaluate_assertion(
        self,
        assertion: AssertionIR,
        ctx: VerificationContext,
    ) -> list[AssertionResult]:
        ev = self._evaluators.get(assertion.kind.value)
        if ev is None:
            raise VerificationConfigError(
                f"No AssertionEvaluator registered for kind={assertion.kind.value!r}"
            )
        return ev.evaluate(assertion, ctx)

    def evaluate_all(
        self,
        assertions: Sequence[AssertionIR],
        ctx: VerificationContext,
    ) -> list[AssertionResult]:
        results: list[AssertionResult] = []
        for assertion in assertions:
            results.extend(self.evaluate_assertion(assertion, ctx))
        return results

    def verify_run(
        self,
        campaign_id: str,
        run_id: str,
        experiment: ExperimentIR,
        ctx: VerificationContext | None = None,
    ) -> list[AssertionResult]:
        """Run-scope verification hook matching `CampaignController`'s `RunVerifierProtocol`."""
        run_ctx = ctx or VerificationContext(
            campaign_id=campaign_id,
            run_id=run_id,
            experiment=experiment,
            system_profiles={experiment.system.name: experiment.system},
        )
        return self.evaluate_all(experiment.assertions, run_ctx)

    def verify_campaign(
        self,
        campaign_id: str,
        campaign_ir: CampaignIR,
        ctx: VerificationContext | None = None,
    ) -> list[AssertionResult]:
        """Campaign-scope verification hook matching CampaignController's verifier protocol."""
        camp_ctx = ctx or VerificationContext(
            campaign_id=campaign_id,
            system_profiles=dict(campaign_ir.systems),
        )
        return self.evaluate_all(campaign_ir.campaign_assertions, camp_ctx)

    def run_ci_gate(
        self,
        assertions: Sequence[AssertionIR],
        ctx: VerificationContext,
        *,
        strict: bool = False,
        campaign_incomplete: bool = False,
    ) -> tuple[int, list[AssertionResult], str | None]:
        """Evaluate assertions and return `(exit_code, results, error_message)`."""
        if campaign_incomplete:
            return (
                compute_exit_code([], strict=strict, campaign_incomplete=True),
                [],
                "Campaign incomplete or contains infrastructure-failed runs",
            )
        try:
            results = self.evaluate_all(assertions, ctx)
        except VerificationConfigError as exc:
            return (
                compute_exit_code([], strict=strict, config_error=True),
                [],
                str(exc),
            )
        code = compute_exit_code(results, strict=strict)
        return code, results, None


__all__ = ["VerificationEngine"]
