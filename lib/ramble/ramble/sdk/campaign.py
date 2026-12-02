# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Tier 3 Python SDK `Campaign`, `CampaignResult`, `RunHandle`, and `@workflow`."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, overload

from ramble.ir.canonical import compute_ir_hash
from ramble.ir.enums import (
    ArtifactRole,
    AssertionScope,
    CampaignMode,
    MaterializationMode,
    RunStatus,
    ValidationMode,
)
from ramble.ir.export import (
    export_experiment_bundle,
    export_experiment_ir_json,
    export_experiment_yaml,
)
from ramble.ir.ids import generate_uuidv7
from ramble.ir.inline import _normalize_uri
from ramble.ir.models import (
    ArtifactRefIR,
    AssertionIR,
    CampaignIR,
    EnvironmentStackIR,
    ExperimentIR,
    ModifierIR,
    PolicySpecIR,
    ProvenanceBundleIR,
    RetryPolicyIR,
    SystemProfileIR,
    V1CompatMetadataIR,
)
from ramble.ir.validate import validate_campaign
from ramble.sdk.builders import (
    WorkloadBuilder,
)
from ramble.sdk.builders import env as build_default_env
from ramble.sdk.builders import system as resolve_system
from ramble.sdk.emitter import FrontierExecutor, RunOutcome, WorkflowContext


class RunHandle:
    """Post-execution handle to a completed run backed by IR, metrics, artifacts & export."""

    def __init__(
        self,
        *,
        experiment: ExperimentIR,
        outcome: RunOutcome | None = None,
        provenance: ProvenanceBundleIR | None = None,
    ) -> None:
        self._experiment = experiment
        self._outcome = outcome or RunOutcome(
            run_id=experiment.run_id, status=RunStatus.SUCCEEDED, attempt=1
        )
        self._provenance = provenance

    @property
    def run_id(self) -> str:
        return self._experiment.run_id

    @property
    def ir(self) -> ExperimentIR:
        return self._experiment

    @property
    def status(self) -> RunStatus:
        return self._outcome.status

    @property
    def metrics(self) -> dict[str, float]:
        return dict(self._outcome.metrics)

    @property
    def artifacts(self) -> dict[ArtifactRole, ArtifactRefIR]:
        return dict(self._outcome.artifacts)

    @property
    def provenance(self) -> ProvenanceBundleIR | None:
        return self._provenance

    def metric(self, name: str) -> float:
        if name not in self._outcome.metrics:
            raise KeyError(f"Metric {name!r} not present on run {self.run_id!r}")
        return self._outcome.metrics[name]

    def export_yaml(self, path: str | Path, *, attempt: int | None = None) -> Path:
        """Freeze this run into a standalone reproducible `ramble.yaml`."""
        return export_experiment_yaml(
            self._experiment,
            path,
            provenance=self._provenance,
            attempt=attempt or self._outcome.attempt,
        )

    def export_ir(self, path: str | Path, *, attempt: int | None = None) -> Path:
        """Write canonical RFC 8785 JSON of this run's `ExperimentIR`."""
        return export_experiment_ir_json(self._experiment, path)

    def export_bundle(
        self,
        directory: str | Path,
        *,
        attempt: int | None = None,
        lockfiles: Mapping[str, bytes | str] | None = None,
    ) -> Path:
        """Write a complete air-gapped reproducibility bundle (YAML + IR + locks + RO-Crate)."""
        return export_experiment_bundle(
            self._experiment,
            directory,
            provenance=self._provenance,
            attempt=attempt or self._outcome.attempt,
            lockfiles=lockfiles,
        )


class CampaignResult:
    """Result object returned by `Campaign.run()`."""

    def __init__(
        self,
        *,
        campaign: CampaignIR,
        handles: Sequence[RunHandle],
        workflow_return_value: Any = None,
        frontier_batches: Sequence[tuple[str, ...]] = (),
    ) -> None:
        self._campaign = campaign
        self._handles: tuple[RunHandle, ...] = tuple(handles)
        self._by_id: dict[str, RunHandle] = {h.run_id: h for h in self._handles}
        self.workflow_return_value = workflow_return_value
        self.frontier_batches: tuple[tuple[str, ...], ...] = tuple(frontier_batches)

    @property
    def campaign_id(self) -> str:
        return self._campaign.campaign_id

    @property
    def ir(self) -> CampaignIR:
        return self._campaign

    def runs(self) -> tuple[RunHandle, ...]:
        return self._handles

    def run(self, run_id: str) -> RunHandle:
        return self._by_id[run_id]

    def best_run(self, metric: str, *, mode: Literal["min", "max"] = "min") -> RunHandle:
        """Return the `RunHandle` achieving the minimum or maximum value for `metric`."""
        candidates = [h for h in self._handles if metric in h.metrics]
        if not candidates:
            raise KeyError(f"No runs in campaign {self.campaign_id!r} recorded metric {metric!r}")
        if mode == "min":
            return min(candidates, key=lambda h: h.metrics[metric])
        if mode == "max":
            return max(candidates, key=lambda h: h.metrics[metric])
        raise ValueError(f"Invalid mode {mode!r}; expected 'min' or 'max'")


class Campaign:
    """Top-level Tier 3 campaign builder & reactive workflow driver."""

    def __init__(
        self,
        name: str,
        *,
        state_store: str = ".ramble/state",
        materialize: MaterializationMode = MaterializationMode.LAZY,
        system: str | SystemProfileIR | None = None,
        environment: EnvironmentStackIR | None = None,
        modifiers: Sequence[ModifierIR] = (),
        assertions: Sequence[AssertionIR] = (),
        retry_policy: RetryPolicyIR | None = None,
        tags: Mapping[str, str] | None = None,
        campaign_id: str | None = None,
        base_dir: str | Path | None = None,
    ) -> None:
        self.name = name
        self.campaign_id = campaign_id or generate_uuidv7()
        self.state_store_uri = _normalize_uri(
            state_store, Path(base_dir) if base_dir is not None else None
        )
        self.materialize = MaterializationMode(materialize)
        if system is None:
            self.default_system = resolve_system("local")
        elif isinstance(system, SystemProfileIR):
            self.default_system = system
        else:
            self.default_system = resolve_system(system)
        self.default_environment = environment or build_default_env(preset="user-managed")
        self.default_modifiers = tuple(modifiers)
        self.run_assertions = tuple(a for a in assertions if a.scope == AssertionScope.RUN)
        self.campaign_assertions = tuple(
            a for a in assertions if a.scope == AssertionScope.CAMPAIGN
        )
        self.default_retry_policy = retry_policy or RetryPolicyIR()
        self.tags = {str(k): str(v) for k, v in (tags or {}).items()}
        self._workflow_fn: Callable[..., Any] | None = None
        self._static_submissions: list[tuple[WorkloadBuilder, dict[str, Any]]] = []
        self._memo_table: dict[tuple[str, tuple[str, ...]], tuple[ExperimentIR, RunOutcome]] = {}

    def workflow(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        """Decorator registering a reactive dynamic workflow function on this campaign."""
        self._workflow_fn = fn
        return fn

    def add(self, workload: WorkloadBuilder, **submit_kwargs: Any) -> Campaign:
        """Register a static experiment declaration (for `compile_ir()` without `@workflow`)."""
        self._static_submissions.append((workload, submit_kwargs))
        return self

    def _build_campaign_ir(
        self,
        ctx: WorkflowContext,
        *,
        is_policy: bool,
        policy_entry_point: str | None = None,
    ) -> CampaignIR:
        if is_policy:
            mode = CampaignMode.POLICY
            policy = PolicySpecIR(
                driver="python_workflow",
                entry_point=policy_entry_point,
                max_concurrency=max(1, len(ctx.experiments) or 1),
            )
        elif ctx.dependency_edges:
            mode = CampaignMode.DAG
            policy = None
        else:
            mode = CampaignMode.MATRIX
            policy = None

        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        camp = CampaignIR(
            campaign_id=self.campaign_id,
            name=self.name,
            mode=mode,
            state_store_uri=self.state_store_uri,
            materialize=self.materialize,
            systems=ctx.systems,
            shared_environments=ctx.shared_environments,
            shared_inputs=tuple(ctx.shared_inputs.values()),
            experiments=tuple(ctx.experiments),
            dependency_edges=tuple(ctx.dependency_edges),
            policy=policy,
            campaign_assertions=self.campaign_assertions,
            default_retry_policy=self.default_retry_policy,
            global_modifiers=self.default_modifiers,
            provenance=ProvenanceBundleIR(
                campaign_id=self.campaign_id,
                ramble_version="2.0.0",
                created_at_utc=now_utc,
            ),
            created_at_utc=now_utc,
            tags=self.tags,
            v1_compat=V1CompatMetadataIR(source_format="v2_sdk"),
        )
        camp = dataclasses.replace(camp, ir_hash=compute_ir_hash(camp))
        return validate_campaign(camp, mode=ValidationMode.STRICT)

    def compile_ir(self) -> CampaignIR:
        """Compile static seed/declaration into an immutable validated `CampaignIR`."""
        ctx = WorkflowContext(
            campaign_id=self.campaign_id,
            default_system=self.default_system,
            default_environment=self.default_environment,
            default_modifiers=self.default_modifiers,
            default_assertions=self.run_assertions,
            default_retry_policy=self.default_retry_policy,
        )
        for wb, kwargs in self._static_submissions:
            ctx.submit(wb, **kwargs)

        entry_pt = (
            f"{self._workflow_fn.__module__}:{self._workflow_fn.__qualname__}"
            if self._workflow_fn is not None
            else None
        )
        return self._build_campaign_ir(
            ctx,
            is_policy=self._workflow_fn is not None and not self._static_submissions,
            policy_entry_point=entry_pt,
        )

    def run(
        self,
        *,
        mode: Literal["watch", "chained", "epilogue", "pilot"] = "watch",
        executor: FrontierExecutor | None = None,
        **workflow_kwargs: Any,
    ) -> CampaignResult:
        """Execute the registered workflow or static submissions, returning `CampaignResult`."""
        entry_pt = (
            f"{self._workflow_fn.__module__}:{self._workflow_fn.__qualname__}"
            if self._workflow_fn is not None
            else None
        )
        ctx = WorkflowContext(
            campaign_id=self.campaign_id,
            default_system=self.default_system,
            default_environment=self.default_environment,
            default_modifiers=self.default_modifiers,
            default_assertions=self.run_assertions,
            default_retry_policy=self.default_retry_policy,
            executor=executor,
            decision_driver=f"python_workflow:{entry_pt or self.name}",
            memoized_outcomes=self._memo_table,
        )

        for wb, kwargs in self._static_submissions:
            ctx.submit(wb, **kwargs)

        ret_val: Any = None
        if self._workflow_fn is not None:
            ret_val = self._workflow_fn(ctx, **workflow_kwargs)

        # Flush any trailing submitted frontier experiments
        ctx.flush()

        # Persist memo table on the Campaign instance for deterministic restart/resume
        self._memo_table.update(ctx._memo)

        camp_ir = self._build_campaign_ir(
            ctx,
            is_policy=self._workflow_fn is not None,
            policy_entry_point=entry_pt,
        )
        handles = [
            RunHandle(
                experiment=exp,
                outcome=ctx._outcomes.get(exp.run_id),
                provenance=ctx.provenance_by_run.get(exp.run_id),
            )
            for exp in camp_ir.experiments
        ]
        return CampaignResult(
            campaign=camp_ir,
            handles=handles,
            workflow_return_value=ret_val,
            frontier_batches=ctx._frontier_batches,
        )


@overload
def workflow(fn: Callable[..., Any]) -> Campaign:
    """Decorate a workflow function directly as `@workflow`."""


@overload
def workflow(
    fn: None = None,
    *,
    name: str | None = None,
    state_store: str = ".ramble/state",
    materialize: MaterializationMode = MaterializationMode.LAZY,
    system: str | SystemProfileIR | None = None,
    environment: EnvironmentStackIR | None = None,
    modifiers: Sequence[ModifierIR] = (),
    assertions: Sequence[AssertionIR] = (),
    retry_policy: RetryPolicyIR | None = None,
    tags: Mapping[str, str] | None = None,
) -> Callable[[Callable[..., Any]], Campaign]:
    """Decorate a workflow function with options `@workflow(...)`."""


def workflow(
    fn: Callable[..., Any] | None = None,
    *,
    name: str | None = None,
    state_store: str = ".ramble/state",
    materialize: MaterializationMode = MaterializationMode.LAZY,
    system: str | SystemProfileIR | None = None,
    environment: EnvironmentStackIR | None = None,
    modifiers: Sequence[ModifierIR] = (),
    assertions: Sequence[AssertionIR] = (),
    retry_policy: RetryPolicyIR | None = None,
    tags: Mapping[str, str] | None = None,
) -> Campaign | Callable[[Callable[..., Any]], Campaign]:
    """Top-level `@workflow` decorator creating a runnable Tier 3 `Campaign`."""

    def _decorate(func: Callable[..., Any]) -> Campaign:
        camp = Campaign(
            name=name or func.__name__,
            state_store=state_store,
            materialize=materialize,
            system=system,
            environment=environment,
            modifiers=modifiers,
            assertions=assertions,
            retry_policy=retry_policy,
            tags=tags,
        )
        camp.workflow(func)
        return camp

    if fn is not None:
        return _decorate(fn)
    return _decorate
