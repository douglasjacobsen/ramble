# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Typed builders for the Tier 3 Ramble 2.0 Python SDK (`ramble.sdk.builders`)."""

from __future__ import annotations

import copy
import dataclasses
import inspect
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, overload

from ramble.ir.canonical import compute_env_hash
from ramble.ir.enums import (
    AssertionKind,
    AssertionScope,
    AssertionSeverity,
    BaselineSourceKind,
    DispatchMode,
    FaultClass,
    StatTestKind,
)
from ramble.ir.inline import (
    _build_inline_environment,
    _build_inline_system,
    interpolate_argv,
    interpolate_command,
    parse_mod_flag,
    parse_walltime_str,
)
from ramble.ir.models import (
    ArtifactRefIR,
    AssertionIR,
    CheckpointContractIR,
    EnvironmentStackIR,
    ExecutableIR,
    MetricExtractorIR,
    ModifierIR,
    ResourceRequestIR,
    RetryPolicyIR,
    SystemProfileIR,
    WorkloadIR,
)


class WorkloadBuilder:
    """Typed builder compiling into an immutable, JSON-serializable `WorkloadIR` on submission.

    Never pickles Python closures or live frames (RFC 001 Sec 5.4 zero-pickle guarantee).
    """

    def __init__(
        self,
        *,
        name: str,
        application: str,
        authoring_tier: Literal[1, 2, 3],
        command: str | Sequence[str] | None = None,
        use_mpi: bool = False,
        variables: Mapping[str, Any] | None = None,
        env_vars: Mapping[str, str] | None = None,
        metrics: Sequence[MetricExtractorIR] = (),
        redirect: str | None = "{log_file}",
        tags: Sequence[str] = (),
        source_ref: str | None = None,
        factory: Callable[..., Any] | None = None,
    ) -> None:
        self.name = name
        self.application = application
        self.authoring_tier: Literal[1, 2, 3] = authoring_tier
        self._command = command
        self._use_mpi = use_mpi
        self._variables: dict[str, Any] = copy.deepcopy(dict(variables or {}))
        self._env_vars: dict[str, str] = {str(k): str(v) for k, v in (env_vars or {}).items()}
        self._metrics: tuple[MetricExtractorIR, ...] = tuple(metrics)
        self._redirect = redirect
        self._tags: tuple[str, ...] = tuple(str(t) for t in tags)
        self._source_ref = source_ref
        self._factory = factory

    def build(
        self,
        params: Mapping[str, Any] | None = None,
        *,
        inputs: Sequence[ArtifactRefIR] = (),
    ) -> WorkloadIR:
        """Materialize a pure JSON-serializable `WorkloadIR` for concrete `params`."""
        merged_vars = copy.deepcopy(self._variables)
        if params:
            merged_vars.update(params)

        if self._factory is not None:
            sig = inspect.signature(self._factory)
            accepts_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            call_kwargs: dict[str, Any] = {
                pname: pval
                for pname, pval in merged_vars.items()
                if accepts_var_kw or pname in sig.parameters
            }
            out = self._factory(**call_kwargs)
            if isinstance(out, WorkloadIR):
                if inputs:
                    return dataclasses.replace(out, inputs=tuple(out.inputs) + tuple(inputs))
                return out
            cmd_spec = out
        else:
            cmd_spec = self._command

        if self.application != "__inline__" and cmd_spec is None:
            return self._build_curated_app_workload(merged_vars, tuple(inputs))

        if cmd_spec is None:
            raise ValueError(f"WorkloadBuilder {self.name!r} produced no command or WorkloadIR")

        if isinstance(cmd_spec, str):
            rendered = interpolate_command(cmd_spec, merged_vars)
            exe = ExecutableIR(
                name=self.name,
                shell_template=rendered,
                use_mpi=self._use_mpi,
                redirect=self._redirect,
            )
        elif isinstance(cmd_spec, Sequence):
            argv_t = interpolate_argv([str(tok) for tok in cmd_spec], merged_vars)
            exe = ExecutableIR(
                name=self.name,
                argv=argv_t,
                use_mpi=self._use_mpi,
                redirect=self._redirect,
            )
        else:
            raise TypeError(
                f"WorkloadBuilder {self.name!r} command must be str, Sequence[str], or WorkloadIR"
            )

        return WorkloadIR(
            name=self.name,
            application=self.application,
            authoring_tier=self.authoring_tier,
            executables=(exe,),
            inputs=tuple(inputs),
            variables=merged_vars,
            env_vars=self._env_vars,
            metric_extractors=self._metrics,
            tags=self._tags,
            source_ref=self._source_ref,
        )

    def _build_curated_app_workload(
        self, merged_vars: dict[str, Any], extra_inputs: tuple[ArtifactRefIR, ...]
    ) -> WorkloadIR:
        try:
            from ramble.ir.compat.application import lower_application
            from ramble.ir.compat.expander import ExpandedExperimentRecord

            rec = ExpandedExperimentRecord(
                app_name=self.application,
                app_version=None,
                workload_name=self.name,
                exp_template_name=self.name,
                exp_name=self.name,
                fqn=f"{self.application}.{self.name}.{self.name}",
                variables=merged_vars,
                env_vars=self._env_vars,
            )
            res = lower_application(rec)
            combined_inputs = tuple(res.workload.inputs) + extra_inputs
            combined_metrics = tuple(res.workload.metric_extractors) + self._metrics
            return dataclasses.replace(
                res.workload,
                authoring_tier=self.authoring_tier,
                inputs=combined_inputs,
                metric_extractors=combined_metrics,
            )
        except Exception:
            exe = ExecutableIR(
                name="execute",
                shell_template=self.application,
                use_mpi=self._use_mpi,
                redirect=self._redirect,
            )
            return WorkloadIR(
                name=self.name,
                application=self.application,
                authoring_tier=self.authoring_tier,
                executables=(exe,),
                inputs=extra_inputs,
                variables=merged_vars,
                env_vars=self._env_vars,
                metric_extractors=self._metrics,
                tags=self._tags,
                source_ref=self._source_ref,
            )

    def __call__(self, **overrides: Any) -> WorkloadBuilder:
        """Bind additional default variables returning a new immutable builder copy."""
        merged = copy.deepcopy(self._variables)
        merged.update(overrides)
        return WorkloadBuilder(
            name=self.name,
            application=self.application,
            authoring_tier=self.authoring_tier,
            command=self._command,
            use_mpi=self._use_mpi,
            variables=merged,
            env_vars=self._env_vars,
            metrics=self._metrics,
            redirect=self._redirect,
            tags=self._tags,
            source_ref=self._source_ref,
            factory=self._factory,
        )


def app(name: str, workload: str, **variables: Any) -> WorkloadBuilder:
    """Reference a curated Tier 2 `appkit` application/workload inside Python SDK."""
    return WorkloadBuilder(
        name=workload,
        application=name,
        authoring_tier=3,
        variables=variables,
        source_ref=f"appkit:{name}:{workload}",
    )


def inline(
    command: str | Sequence[str],
    *,
    name: str = "inline_step",
    use_mpi: bool = False,
    metrics: Sequence[MetricExtractorIR] = (),
    env_vars: Mapping[str, str] | None = None,
    redirect: str | None = "{log_file}",
    tags: Sequence[str] = (),
) -> WorkloadBuilder:
    """Define a zero-boilerplate inline workload programmatically."""
    return WorkloadBuilder(
        name=name,
        application="__inline__",
        authoring_tier=3,
        command=command,
        use_mpi=use_mpi,
        env_vars=env_vars,
        metrics=metrics,
        redirect=redirect,
        tags=tags,
    )


@overload
def workload(fn: Callable[..., Any]) -> WorkloadBuilder:
    """Decorate a command-producing function directly as `@workload`."""


@overload
def workload(
    fn: None = None,
    *,
    name: str | None = None,
    use_mpi: bool = False,
    metrics: Sequence[MetricExtractorIR] = (),
    env_vars: Mapping[str, str] | None = None,
    redirect: str | None = "{log_file}",
    tags: Sequence[str] = (),
) -> Callable[[Callable[..., Any]], WorkloadBuilder]:
    """Decorate a command-producing function with options `@workload(...)`."""


def workload(
    fn: Callable[..., Any] | None = None,
    *,
    name: str | None = None,
    use_mpi: bool = False,
    metrics: Sequence[MetricExtractorIR] = (),
    env_vars: Mapping[str, str] | None = None,
    redirect: str | None = "{log_file}",
    tags: Sequence[str] = (),
) -> WorkloadBuilder | Callable[[Callable[..., Any]], WorkloadBuilder]:
    """Decorator turning a Python command factory into a zero-pickle `WorkloadBuilder`."""

    def _wrap(func: Callable[..., Any]) -> WorkloadBuilder:
        wl_name = name or func.__name__
        src_ref = f"{func.__module__}:{func.__qualname__}"
        return WorkloadBuilder(
            name=wl_name,
            application="__inline__",
            authoring_tier=3,
            use_mpi=use_mpi,
            metrics=metrics,
            env_vars=env_vars,
            redirect=redirect,
            tags=tags,
            source_ref=src_ref,
            factory=func,
        )

    if fn is not None:
        return _wrap(fn)
    return _wrap


def mod(
    name: str,
    *,
    mode: str = "standard",
    priority: int | None = None,
    claims: Sequence[str] = (),
    requires: Sequence[str] = (),
    conflicts_with: Sequence[str] = (),
    env_vars: Mapping[str, str] | None = None,
    on_executables: Sequence[str] = ("*",),
    **params: Any,
) -> ModifierIR:
    """Instantiate a validated `ModifierIR` (from modkit repo or curated defaults)."""
    base = parse_mod_flag(f"{name}:{mode}")
    return ModifierIR(
        name=name,
        mode=mode,
        priority=priority if priority is not None else base.priority,
        params=params,
        claims=tuple(claims) if claims else base.claims,
        requires=tuple(requires) if requires else base.requires,
        conflicts_with=tuple(conflicts_with),
        on_executables=tuple(on_executables),
        env_vars=dict(env_vars or {}),
    )


def env(
    *,
    preset: str | None = None,
    container: str | Mapping[str, Any] | None = None,
    spack: Mapping[str, Any] | None = None,
    uv_lock: str | Path | None = None,
    pip_requirements: str | Path | None = None,
    modules: Sequence[str] = (),
    host_fabric: str | Mapping[str, Any] | None = None,
    target_arch: str = "x86_64",
    target_os: str = "linux",
    stack_id: str | None = None,
    base_dir: str | Path | None = None,
) -> EnvironmentStackIR:
    """Construct an `EnvironmentStackIR` with immediate pre-lock `env_hash`."""
    spec: dict[str, Any] = {
        "target_arch": target_arch,
        "target_os": target_os,
    }
    if preset is not None:
        spec["preset"] = preset
    if stack_id is not None:
        spec["stack_id"] = stack_id
    if container is not None:
        spec["container"] = container
    if spack is not None:
        spec["spack"] = dict(spack)
    if uv_lock is not None:
        spec["uv_lock"] = str(uv_lock)
    if pip_requirements is not None:
        spec["pip_requirements"] = str(pip_requirements)
    if modules:
        spec["modules"] = list(modules)
    if host_fabric is not None:
        spec["host_fabric"] = host_fabric
    stack = _build_inline_environment(spec, base_dir=Path(base_dir) if base_dir else None)
    return dataclasses.replace(stack, env_hash=compute_env_hash(stack))


def system(name: str, **overrides: Any) -> SystemProfileIR:
    """Resolve a `SystemProfileIR` from syskit/defaults with optional overrides."""
    base_prof, _ = _build_inline_system(name, ResourceRequestIR())
    if not overrides:
        return base_prof
    data = base_prof.to_dict()
    for k, v in overrides.items():
        if k == "dispatch_mode" and isinstance(v, DispatchMode):
            data[k] = v.value
        else:
            data[k] = v
    return SystemProfileIR.from_dict(data)


def resources(
    *,
    nodes: int = 1,
    ranks_per_node: int = 1,
    total_ranks: int | None = None,
    cpus_per_rank: int = 1,
    gpus_per_node: int = 0,
    gpu_type: str | None = None,
    memory_gb_per_node: float | None = None,
    walltime: str | int | None = None,
    walltime_sec: int | None = None,
    partition_or_queue: str | None = None,
    account_or_project: str | None = None,
    exclusive_nodes: bool = True,
    spot_or_preemptible: bool = False,
) -> ResourceRequestIR:
    """Construct a typed `ResourceRequestIR`."""
    eff_walltime = walltime_sec if walltime_sec is not None else parse_walltime_str(walltime)
    return ResourceRequestIR(
        nodes=nodes,
        ranks_per_node=ranks_per_node,
        total_ranks=total_ranks,
        cpus_per_rank=cpus_per_rank,
        gpus_per_node=gpus_per_node,
        gpu_type=gpu_type,
        memory_gb_per_node=memory_gb_per_node,
        walltime_sec=eff_walltime,
        partition_or_queue=partition_or_queue,
        account_or_project=account_or_project,
        exclusive_nodes=exclusive_nodes,
        spot_or_preemptible=spot_or_preemptible,
    )


def retry(
    *,
    max_attempts: int = 3,
    walltime_chaining: bool = False,
    retryable_faults: Sequence[FaultClass] | None = None,
    non_retryable_faults: Sequence[FaultClass] | None = None,
    exclude_faulty_nodes: bool = True,
    checkpoint_dir_var: str = "RAMBLE_CHECKPOINT_DIR",
    preempt_signal: str = "USR1",
    grace_period_sec: int = 300,
    resume_arg_template: str | None = None,
) -> RetryPolicyIR:
    """Construct a typed fault-aware `RetryPolicyIR`."""
    kwargs: dict[str, Any] = {
        "max_attempts": max_attempts,
        "walltime_chaining": walltime_chaining,
        "exclude_faulty_nodes": exclude_faulty_nodes,
        "checkpoint_contract": CheckpointContractIR(
            checkpoint_dir_var=checkpoint_dir_var,
            preempt_signal=preempt_signal,
            grace_period_sec=grace_period_sec,
            resume_arg_template=resume_arg_template,
        ),
    }
    if retryable_faults is not None:
        kwargs["retryable_faults"] = tuple(FaultClass(f) for f in retryable_faults)
    if non_retryable_faults is not None:
        kwargs["non_retryable_faults"] = tuple(FaultClass(f) for f in non_retryable_faults)
    return RetryPolicyIR(**kwargs)


def assert_baseline(
    name: str,
    *,
    metric: str,
    baseline: str,
    baseline_source: BaselineSourceKind = BaselineSourceKind.GIT_FILE,
    stat_test: StatTestKind = StatTestKind.BOOTSTRAP_CI,
    pct_tolerance: float | None = None,
    alpha: float = 0.05,
    min_samples: int = 1,
    direction: Literal["higher_is_better", "lower_is_better", "two_sided"] = "two_sided",
    severity: AssertionSeverity = AssertionSeverity.FAIL,
) -> AssertionIR:
    """Construct a `BASELINE_COMPARE` `AssertionIR`."""
    return AssertionIR(
        name=name,
        kind=AssertionKind.BASELINE_COMPARE,
        scope=AssertionScope.RUN,
        severity=severity,
        target_metric=metric,
        baseline_source=BaselineSourceKind(baseline_source),
        baseline_ref=baseline,
        stat_test=StatTestKind(stat_test),
        alpha=alpha,
        min_samples=min_samples,
        pct_tolerance=pct_tolerance,
        direction=direction,
    )


def assert_string(
    name: str,
    *,
    match: str | None = None,
    anti_match: str | None = None,
    file_path: str = "{log_file}",
    severity: AssertionSeverity = AssertionSeverity.FAIL,
) -> AssertionIR:
    """Construct a `STRING` `AssertionIR`."""
    return AssertionIR(
        name=name,
        kind=AssertionKind.STRING,
        scope=AssertionScope.RUN,
        severity=severity,
        match_regex=match,
        anti_match=anti_match,
        file_path=file_path,
    )


def assert_invariant(
    name: str,
    *,
    expr: str,
    severity: AssertionSeverity = AssertionSeverity.FAIL,
) -> AssertionIR:
    """Construct a campaign-scoped `CAMPAIGN_INVARIANT` `AssertionIR`."""
    return AssertionIR(
        name=name,
        kind=AssertionKind.CAMPAIGN_INVARIANT,
        scope=AssertionScope.CAMPAIGN,
        severity=severity,
        invariant_expr=expr,
    )
