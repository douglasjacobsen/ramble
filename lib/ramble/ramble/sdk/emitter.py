# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Reactive IR Emitter, `WorkflowContext`, `RunContext`, and `RunFuture` (`ramble.sdk.emitter`)."""

from __future__ import annotations

import dataclasses
import hashlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ramble.ir.canonical import (
    compute_experiment_spec_hash,
    compute_plan_hash,
)
from ramble.ir.enums import (
    ArtifactRole,
    RunStatus,
    StorageMode,
)
from ramble.ir.ids import generate_dynamic_run_id
from ramble.ir.inline import (
    _build_inline_system,
    parse_walltime_str,
    validate_modifier_conflicts,
)
from ramble.ir.models import (
    ArtifactRefIR,
    AssertionIR,
    DependencyEdgeIR,
    EnvironmentStackIR,
    ExecutionPlanIR,
    ExperimentIR,
    ModifierIR,
    ProvenanceBundleIR,
    ResourceRequestIR,
    RetryPolicyIR,
    SystemProfileIR,
    V1CompatMetadataIR,
    WorkloadIR,
)
from ramble.sdk.builders import WorkloadBuilder
from ramble.sdk.builders import env as build_default_env


@dataclass
class RunOutcome:
    """Execution outcome returned by an SDK frontier executor for one `ExperimentIR`."""

    run_id: str
    status: RunStatus = RunStatus.SUCCEEDED
    attempt: int = 1
    metrics: dict[str, float] = field(default_factory=dict)
    artifacts: dict[ArtifactRole, ArtifactRefIR] = field(default_factory=dict)
    value: Any = None
    provenance: ProvenanceBundleIR | None = None


class RunContext:
    """In-run execution context providing metric logging and artifact registration."""

    def __init__(
        self,
        *,
        campaign_id: str,
        run_id: str,
        attempt: int = 1,
        params: Mapping[str, Any] | None = None,
        inputs: Mapping[str, ArtifactRefIR] | None = None,
        checkpoint_dir: str | None = None,
    ) -> None:
        self.campaign_id = campaign_id
        self.run_id = run_id
        self.attempt = attempt
        self.params: dict[str, Any] = dict(params or {})
        self.inputs: dict[str, ArtifactRefIR] = dict(inputs or {})
        self.checkpoint_dir = checkpoint_dir
        self._metrics: dict[str, float] = {}
        self._timeseries: list[tuple[str, float, int | None]] = []
        self._artifacts: dict[ArtifactRole, ArtifactRefIR] = {}
        self._value: Any = None

    def log_metric(self, name: str, value: float, *, step: int | None = None) -> None:
        """Record a scalar or time-series metric on this run attempt."""
        fval = float(value)
        self._metrics[name] = fval
        self._timeseries.append((name, fval, step))

    def register_artifact(
        self,
        uri: str,
        *,
        role: ArtifactRole = ArtifactRole.MODEL,
        storage_mode: StorageMode = StorageMode.REFERENCE,
        sha256_or_fingerprint: str | None = None,
        artifact_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ArtifactRefIR:
        """Register an output artifact emitted by this run attempt."""
        role_enum = ArtifactRole(role)
        aid = artifact_id or f"art-{self.run_id}-{role_enum.value}"
        ref = ArtifactRefIR(
            artifact_id=aid,
            role=role_enum,
            storage_mode=StorageMode(storage_mode),
            uri=uri,
            sha256_or_fingerprint=sha256_or_fingerprint,
            attempt=self.attempt,
            metadata=metadata or {},
        )
        self._artifacts[role_enum] = ref
        return ref

    def set_value(self, value: Any) -> None:
        """Store a JSON-compatible structured output payload readable via `RunFuture.value()`."""
        self._value = value

    @property
    def metrics(self) -> dict[str, float]:
        return dict(self._metrics)

    @property
    def timeseries(self) -> tuple[tuple[str, float, int | None], ...]:
        return tuple(self._timeseries)

    @property
    def artifacts(self) -> dict[ArtifactRole, ArtifactRefIR]:
        return dict(self._artifacts)

    def to_outcome(self, *, status: RunStatus = RunStatus.SUCCEEDED) -> RunOutcome:
        return RunOutcome(
            run_id=self.run_id,
            status=status,
            attempt=self.attempt,
            metrics=dict(self._metrics),
            artifacts=dict(self._artifacts),
            value=self._value,
        )


FrontierExecutor = Callable[[tuple[ExperimentIR, ...]], Mapping[str, RunOutcome]]


class RunFuture:
    """Typed handle to an asynchronously submitted `ExperimentIR` in a `WorkflowContext`."""

    def __init__(self, experiment: ExperimentIR, workflow_ctx: WorkflowContext) -> None:
        self._experiment = experiment
        self._ctx = workflow_ctx

    @property
    def run_id(self) -> str:
        return self._experiment.run_id

    @property
    def ir(self) -> ExperimentIR:
        return self._experiment

    @property
    def status(self) -> RunStatus:
        outcome = self._ctx._outcomes.get(self.run_id)
        return outcome.status if outcome is not None else RunStatus.PENDING

    def _ensure_resolved(self) -> RunOutcome:
        if self.run_id not in self._ctx._outcomes:
            self._ctx.flush()
        outcome = self._ctx._outcomes.get(self.run_id)
        if outcome is None:
            raise RuntimeError(f"RunFuture {self.run_id!r} was not resolved by executor")
        return outcome

    def artifact(self, role: ArtifactRole = ArtifactRole.MODEL) -> ArtifactRefIR:
        """Resolve an output `ArtifactRefIR` emitted by this run (flushing frontier if needed)."""
        role_enum = ArtifactRole(role)
        outcome = self._ensure_resolved()
        if role_enum in outcome.artifacts:
            return outcome.artifacts[role_enum]
        # Deterministic symbolic reference if executor did not explicitly register one
        return ArtifactRefIR(
            artifact_id=f"art-{self.run_id}-{role_enum.value}",
            role=role_enum,
            storage_mode=StorageMode.REFERENCE,
            uri=f"cas://run/{self.run_id}/{role_enum.value}",
            attempt=outcome.attempt,
        )

    def metric(self, name: str) -> float:
        """Flush buffered frontier and return the final scalar metric value."""
        outcome = self._ensure_resolved()
        if name not in outcome.metrics:
            raise KeyError(f"Metric {name!r} not found in run {self.run_id!r}")
        return outcome.metrics[name]

    def value(self) -> Any:
        """Flush buffered frontier and return the structured JSON output value."""
        outcome = self._ensure_resolved()
        return outcome.value


def _default_noop_executor(frontier: tuple[ExperimentIR, ...]) -> dict[str, RunOutcome]:
    return {
        exp.run_id: RunOutcome(run_id=exp.run_id, status=RunStatus.SUCCEEDED, attempt=1)
        for exp in frontier
    }


class WorkflowContext:
    """Reactive IR emitter passed into `@camp.workflow` functions.

    Every `submit()` / `map()` immediately emits pure, JSON-serializable `ExperimentIR`
    and `DependencyEdgeIR` objects with zero Python closure pickling.
    """

    def __init__(
        self,
        *,
        campaign_id: str,
        default_system: SystemProfileIR | None = None,
        default_environment: EnvironmentStackIR | None = None,
        default_modifiers: Sequence[ModifierIR] = (),
        default_assertions: Sequence[AssertionIR] = (),
        default_retry_policy: RetryPolicyIR | None = None,
        executor: FrontierExecutor | None = None,
        decision_driver: str = "python_workflow",
        memoized_outcomes: (
            Mapping[tuple[str, tuple[str, ...]], tuple[ExperimentIR, RunOutcome]] | None
        ) = None,
    ) -> None:
        self.campaign_id = campaign_id
        self._default_system = default_system or SystemProfileIR(
            name="local", workflow_manager="local"
        )
        self._default_environment = default_environment or build_default_env(preset="user-managed")
        self._default_modifiers = tuple(default_modifiers)
        self._default_assertions = tuple(default_assertions)
        self._default_retry_policy = default_retry_policy or RetryPolicyIR()
        self._executor: FrontierExecutor = executor or _default_noop_executor
        self._decision_driver = decision_driver

        self.shared_inputs: dict[str, ArtifactRefIR] = {}
        self.systems: dict[str, SystemProfileIR] = {
            self._default_system.name: self._default_system
        }
        self.shared_environments: dict[str, EnvironmentStackIR] = {
            self._default_environment.stack_id: self._default_environment
        }
        self._env_by_hash: dict[str, EnvironmentStackIR] = {
            self._default_environment.env_hash: self._default_environment
        }
        self.experiments: list[ExperimentIR] = []
        self.dependency_edges: list[DependencyEdgeIR] = []
        self.provenance_by_run: dict[str, ProvenanceBundleIR] = {}
        self._pending_frontier: list[ExperimentIR] = []
        self._outcomes: dict[str, RunOutcome] = {}
        self._memo: dict[tuple[str, tuple[str, ...]], tuple[ExperimentIR, RunOutcome]] = dict(
            memoized_outcomes or {}
        )
        self._frontier_batches: list[tuple[str, ...]] = []
        self._submit_counter = 0

    def ref(
        self,
        uri: str,
        *,
        role: ArtifactRole = ArtifactRole.INPUT,
        croissant: str | None = None,
        fingerprint: str | None = None,
        storage_mode: StorageMode = StorageMode.REFERENCE,
        artifact_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ArtifactRefIR:
        """Register a zero-copy external dataset/checkpoint `ArtifactRefIR`."""
        digest = hashlib.sha256(f"{role}:{uri}:{fingerprint or ''}".encode("utf-8")).hexdigest()[
            :16
        ]
        aid = artifact_id or f"ref-{digest}"
        art = ArtifactRefIR(
            artifact_id=aid,
            role=ArtifactRole(role),
            storage_mode=StorageMode(storage_mode),
            uri=uri,
            sha256_or_fingerprint=fingerprint,
            croissant_uri=croissant,
            metadata=metadata or {},
        )
        self.shared_inputs[art.artifact_id] = art
        return art

    def _resolve_inputs(
        self,
        inputs: Mapping[str, Any] | None,
    ) -> tuple[tuple[ArtifactRefIR, ...], list[tuple[str, dict[str, str]]]]:
        resolved_artifacts: list[ArtifactRefIR] = []
        upstream_deps: list[tuple[str, dict[str, str]]] = []
        if not inputs:
            return (), []

        for input_name, val in inputs.items():
            if isinstance(val, ArtifactRefIR):
                resolved_artifacts.append(val)
                self.shared_inputs.setdefault(val.artifact_id, val)
            elif isinstance(val, RunFuture):
                art = self._artifact_for_future(val, input_name)
                resolved_artifacts.append(art)
                upstream_deps.append((val.run_id, {str(input_name): art.role.value}))
            elif isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
                for idx, item in enumerate(val):
                    if isinstance(item, ArtifactRefIR):
                        resolved_artifacts.append(item)
                        self.shared_inputs.setdefault(item.artifact_id, item)
                    elif isinstance(item, RunFuture):
                        key = f"{input_name}[{idx}]"
                        art = self._artifact_for_future(item, key)
                        resolved_artifacts.append(art)
                        upstream_deps.append((item.run_id, {key: art.role.value}))
                    else:
                        raise TypeError(
                            f"Unsupported element type {type(item).__name__} "
                            f"in inputs[{input_name!r}]"
                        )
            else:
                raise TypeError(
                    f"Unsupported input binding type {type(val).__name__} "
                    f"for inputs[{input_name!r}]"
                )
        return tuple(resolved_artifacts), upstream_deps

    def _artifact_for_future(self, future: RunFuture, binding_name: str) -> ArtifactRefIR:
        outcome = self._outcomes.get(future.run_id)
        if outcome is not None and outcome.artifacts:
            # Prefer MODEL or CHECKPOINT, else first registered output artifact
            for pref in (ArtifactRole.MODEL, ArtifactRole.CHECKPOINT, ArtifactRole.INPUT):
                if pref in outcome.artifacts:
                    return outcome.artifacts[pref]
            return next(iter(outcome.artifacts.values()))
        return ArtifactRefIR(
            artifact_id=f"upstream:{future.run_id}:{binding_name}",
            role=ArtifactRole.MODEL,
            storage_mode=StorageMode.REFERENCE,
            uri=f"cas://run/{future.run_id}/{binding_name}",
            metadata={"upstream_run_id": future.run_id, "binding": binding_name},
        )

    def _normalize_resources(
        self, raw: ResourceRequestIR | Mapping[str, Any] | None
    ) -> ResourceRequestIR:
        if raw is None:
            return ResourceRequestIR()
        if isinstance(raw, ResourceRequestIR):
            return raw
        d = dict(raw)
        if "walltime" in d and "walltime_sec" not in d:
            d["walltime_sec"] = parse_walltime_str(d.pop("walltime"))
        return ResourceRequestIR.from_dict(d)

    def _emit_experiment(
        self,
        workload: WorkloadBuilder | WorkloadIR,
        *,
        system: str | SystemProfileIR | None = None,
        environment: EnvironmentStackIR | None = None,
        params: Mapping[str, Any] | None = None,
        inputs: Mapping[str, Any] | None = None,
        modifiers: Sequence[ModifierIR] = (),
        assertions: Sequence[AssertionIR] = (),
        retry_policy: RetryPolicyIR | None = None,
        resources: ResourceRequestIR | Mapping[str, Any] | None = None,
        stage: str | None = None,
        name: str | None = None,
    ) -> RunFuture:
        self._submit_counter += 1
        res_ir = self._normalize_resources(resources)

        if system is None:
            sys_prof = self._default_system
            _, outer = _build_inline_system(sys_prof, res_ir)
        elif isinstance(system, SystemProfileIR):
            sys_prof = system
            _, outer = _build_inline_system(sys_prof, res_ir)
        else:
            sys_prof, outer = _build_inline_system(system, res_ir)
        self.systems[sys_prof.name] = sys_prof

        env_ir = environment or self._default_environment
        if env_ir.env_hash in self._env_by_hash:
            env_ir = self._env_by_hash[env_ir.env_hash]
        else:
            stack_key = env_ir.stack_id
            if (
                stack_key in self.shared_environments
                and self.shared_environments[stack_key].env_hash != env_ir.env_hash
            ):
                stack_key = f"{env_ir.stack_id}_{env_ir.env_hash[7:15]}"
                env_ir = dataclasses.replace(env_ir, stack_id=stack_key)
            self._env_by_hash[env_ir.env_hash] = env_ir
            self.shared_environments[env_ir.stack_id] = env_ir

        input_refs, upstream_deps = self._resolve_inputs(inputs)
        if isinstance(workload, WorkloadBuilder):
            wl_ir = workload.build(params=params, inputs=input_refs)
        else:
            wl_ir = (
                dataclasses.replace(workload, inputs=tuple(workload.inputs) + input_refs)
                if input_refs
                else workload
            )

        all_mods = tuple(self._default_modifiers) + tuple(modifiers)
        all_assertions = tuple(self._default_assertions) + tuple(assertions)
        retry_ir = retry_policy or self._default_retry_policy

        parent_ids = tuple(dict.fromkeys(up_id for up_id, _ in upstream_deps))
        single_parent = parent_ids[0] if len(parent_ids) == 1 else None

        exp_name = name or (
            f"{stage}.{wl_ir.name}.{self._submit_counter}"
            if stage
            else f"{wl_ir.name}.{self._submit_counter}"
        )
        run_label = name or (f"{stage}.{wl_ir.name}" if stage else wl_ir.name)
        run_id = generate_dynamic_run_id(run_label, trial_index=self._submit_counter)

        plan_env = dict(wl_ir.env_vars)
        for m in all_mods:
            plan_env.update(m.env_vars)
        claims = validate_modifier_conflicts(all_mods)
        plan = ExecutionPlanIR(
            run_id=run_id,
            attempt=1,
            outer_launcher=outer,
            env_vars=plan_env,
            declared_claims=claims,
            conflicts_validated=True,
        )
        plan = dataclasses.replace(plan, plan_hash=compute_plan_hash(plan))

        exp_ir = ExperimentIR(
            campaign_id=self.campaign_id,
            run_id=run_id,
            name=exp_name,
            workload=wl_ir,
            system=sys_prof,
            environment=env_ir,
            env_hash=env_ir.env_hash,
            resources=res_ir,
            params=dict(params or {}),
            modifiers=all_mods,
            assertions=all_assertions,
            retry_policy=retry_ir,
            execution_plan=plan,
            parent_run_id=single_parent,
            stage_name=stage,
            v1_compat=V1CompatMetadataIR(source_format="v2_sdk"),
        )
        spec_hash = compute_experiment_spec_hash(exp_ir)
        exp_ir = dataclasses.replace(exp_ir, experiment_spec_hash=spec_hash)

        # Restart memoization by deterministic (experiment_spec_hash, parent_run_ids)
        memo_key = (spec_hash, parent_ids)
        if memo_key in self._memo:
            cached_exp, cached_outcome = self._memo[memo_key]
            self._outcomes[cached_exp.run_id] = cached_outcome
            if not any(e.run_id == cached_exp.run_id for e in self.experiments):
                self.experiments.append(cached_exp)
            return RunFuture(cached_exp, self)

        self.experiments.append(exp_ir)
        for up_id, art_bind in upstream_deps:
            self.dependency_edges.append(
                DependencyEdgeIR(
                    upstream_run_id=up_id,
                    downstream_run_id=run_id,
                    condition="on_success",
                    artifact_bindings=art_bind,
                )
            )

        self.provenance_by_run[run_id] = ProvenanceBundleIR(
            campaign_id=self.campaign_id,
            run_id=run_id,
            attempt=1,
            env_hash=exp_ir.env_hash,
            experiment_spec_hash=spec_hash,
            parent_run_ids=parent_ids,
            input_artifact_ids=tuple(a.artifact_id for a in wl_ir.inputs),
            decision_driver=self._decision_driver,
            decision_metadata={"stage": stage, "submit_seq": self._submit_counter},
        )
        self._pending_frontier.append(exp_ir)
        return RunFuture(exp_ir, self)

    def submit(
        self,
        workload: WorkloadBuilder | WorkloadIR,
        *,
        system: str | SystemProfileIR | None = None,
        environment: EnvironmentStackIR | None = None,
        params: Mapping[str, Any] | None = None,
        inputs: Mapping[str, Any] | None = None,
        modifiers: Sequence[ModifierIR] = (),
        assertions: Sequence[AssertionIR] = (),
        retry_policy: RetryPolicyIR | None = None,
        resources: ResourceRequestIR | Mapping[str, Any] | None = None,
        stage: str | None = None,
        name: str | None = None,
    ) -> RunFuture:
        """Emit an immutable `ExperimentIR` + `DependencyEdgeIR`s into the active Frontier."""
        return self._emit_experiment(
            workload,
            system=system,
            environment=environment,
            params=params,
            inputs=inputs,
            modifiers=modifiers,
            assertions=assertions,
            retry_policy=retry_policy,
            resources=resources,
            stage=stage,
            name=name,
        )

    def map(
        self,
        workload: WorkloadBuilder | WorkloadIR,
        param_grid: Sequence[Mapping[str, Any]],
        *,
        system: str | SystemProfileIR | None = None,
        environment: EnvironmentStackIR | None = None,
        inputs: Mapping[str, Any] | None = None,
        modifiers: Sequence[ModifierIR] = (),
        assertions: Sequence[AssertionIR] = (),
        retry_policy: RetryPolicyIR | None = None,
        resources: ResourceRequestIR | Mapping[str, Any] | None = None,
        stage: str | None = None,
    ) -> tuple[RunFuture, ...]:
        """Emit a batched Ready Frontier of N experiments sharing hoisted environment & inputs."""
        futures = tuple(
            self._emit_experiment(
                workload,
                system=system,
                environment=environment,
                params=param_row,
                inputs=inputs,
                modifiers=modifiers,
                assertions=assertions,
                retry_policy=retry_policy,
                resources=resources,
                stage=stage,
            )
            for param_row in param_grid
        )
        return futures

    def flush(self) -> None:
        """Dispatch all buffered Ready Frontier experiments in one bulk batch."""
        if not self._pending_frontier:
            return
        batch = tuple(self._pending_frontier)
        self._pending_frontier.clear()
        self._frontier_batches.append(tuple(e.run_id for e in batch))

        outcomes = self._executor(batch)
        for exp in batch:
            outcome = outcomes.get(exp.run_id) or RunOutcome(
                run_id=exp.run_id, status=RunStatus.SUCCEEDED, attempt=1
            )
            self._outcomes[exp.run_id] = outcome
            prov = self.provenance_by_run.get(exp.run_id)
            if outcome.provenance is not None:
                self.provenance_by_run[exp.run_id] = outcome.provenance
            elif prov is not None:
                self.provenance_by_run[exp.run_id] = dataclasses.replace(
                    prov,
                    attempt=outcome.attempt,
                    output_artifact_ids=tuple(a.artifact_id for a in outcome.artifacts.values()),
                )
            # Record in restart memo table
            if exp.experiment_spec_hash is not None:
                parents = prov.parent_run_ids if prov is not None else ()
                self._memo[(exp.experiment_spec_hash, parents)] = (exp, outcome)
