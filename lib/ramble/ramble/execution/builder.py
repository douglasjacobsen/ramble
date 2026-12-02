# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Fluent `ExecutionPlanBuilder` assembling all 5 concentric execution scopes (ADR-09)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import replace
from typing import Any, Literal

from ramble.env.context import _merge_launcher_flags, _merge_mounts
from ramble.env.types import SCHEMA_VERSION, CommandSpec, EnvVarOp, LauncherFlag, MountSpec
from ramble.execution.errors import PlanValidationError
from ramble.execution.plan import (
    AllocationSetupStep,
    BackendFamily,
    ContainerRuntimeSpec,
    DistributedRuntime,
    EpilogueStep,
    ExecutionPlan,
    GangScheduleSpec,
    NodeSidecarSpec,
    OuterLauncherSpec,
    RankWrapperSpec,
    ResourceClaim,
    ResourceSpec,
    SignalConfig,
)
from ramble.execution.validator import (
    CANONICAL_CLAIM_REGISTRY,
    ExecutionPlanValidator,
    sort_rank_wrappers,
)
from ramble.ir import ArtifactRefIR, ModifierIR, SystemProfileIR


class ExecutionPlanBuilder:
    """Assembles an immutable, validated 5-scope `ExecutionPlan` from IR, env, and modifiers."""

    def __init__(
        self,
        *,
        campaign_id: str,
        run_id: str,
        attempt: int = 1,
        env_hash: str = "sha256:" + ("0" * 64),
        state_store_uri: str = ".ramble/state",
        materialize_mode: Literal["eager", "lazy", "ephemeral"] = "eager",
        backend_family: BackendFamily = "local",
        schema_version: str = SCHEMA_VERSION,
    ) -> None:
        self._schema_version = schema_version
        self._campaign_id = campaign_id
        self._run_id = run_id
        self._attempt = attempt
        self._env_hash = env_hash
        self._state_store_uri = state_store_uri
        self._materialize_mode: Literal["eager", "lazy", "ephemeral"] = materialize_mode
        self._resources = ResourceSpec()
        self._outer_launcher = OuterLauncherSpec(backend_family=backend_family)
        self._allocation_setup: list[AllocationSetupStep] = []
        self._node_sidecars: list[NodeSidecarSpec] = []
        self._rank_wrappers: list[RankWrapperSpec] = []
        self._workload_cmd: CommandSpec | None = None
        self._epilogue: list[EpilogueStep] = []
        self._claims: list[ResourceClaim] = []
        self._required_capabilities: set[str] = set()
        self._provenance_annotations: dict[str, str] = {}
        self._working_dir: str = "."
        self._resume_checkpoint_ref: ArtifactRefIR | None = None
        self._extra_mounts: list[MountSpec] = []
        self._applied_modifiers: dict[str, tuple[str, ...]] = {}

    def set_resources(self, resources: ResourceSpec) -> ExecutionPlanBuilder:
        self._resources = resources
        return self

    def set_excluded_nodes(self, nodes: Iterable[str]) -> ExecutionPlanBuilder:
        self._resources = replace(self._resources, excluded_nodes=tuple(sorted(set(nodes))))
        return self

    def set_outer_launcher(self, outer: OuterLauncherSpec) -> ExecutionPlanBuilder:
        self._outer_launcher = outer
        return self

    def set_backend_family(self, backend: BackendFamily) -> ExecutionPlanBuilder:
        self._outer_launcher = replace(self._outer_launcher, backend_family=backend)
        return self

    def set_distributed_runtime(self, runtime: DistributedRuntime) -> ExecutionPlanBuilder:
        self._outer_launcher = replace(self._outer_launcher, distributed_runtime=runtime)
        return self

    def set_mpi_mode(self, mpi_mode: str) -> ExecutionPlanBuilder:
        self._outer_launcher = replace(self._outer_launcher, mpi_mode=mpi_mode)
        return self

    def set_container_spec(self, container: ContainerRuntimeSpec) -> ExecutionPlanBuilder:
        merged_mounts = _merge_mounts(container.mounts, self._extra_mounts)
        self._outer_launcher = replace(
            self._outer_launcher, container=replace(container, mounts=merged_mounts)
        )
        return self

    def set_gang_scheduling(self, gang: GangScheduleSpec) -> ExecutionPlanBuilder:
        self._outer_launcher = replace(self._outer_launcher, gang_scheduling=gang)
        return self

    def set_signal_config(self, sig: SignalConfig) -> ExecutionPlanBuilder:
        self._outer_launcher = replace(self._outer_launcher, signal_config=sig)
        return self

    def set_working_dir(self, working_dir: str) -> ExecutionPlanBuilder:
        self._working_dir = working_dir
        return self

    def set_resume_checkpoint(self, ref: ArtifactRefIR | None) -> ExecutionPlanBuilder:
        self._resume_checkpoint_ref = ref
        return self

    def add_mount(self, mount: MountSpec) -> ExecutionPlanBuilder:
        self._extra_mounts = list(_merge_mounts(self._extra_mounts, (mount,)))
        if self._outer_launcher.container is not None:
            merged = _merge_mounts(self._outer_launcher.container.mounts, (mount,))
            self._outer_launcher = replace(
                self._outer_launcher,
                container=replace(self._outer_launcher.container, mounts=merged),
            )
        return self

    def add_env(self, op: EnvVarOp) -> ExecutionPlanBuilder:
        self._outer_launcher = replace(
            self._outer_launcher,
            env=(*self._outer_launcher.env, op),
        )
        return self

    def add_launcher_flag(self, flag: LauncherFlag) -> ExecutionPlanBuilder:
        merged = _merge_launcher_flags(self._outer_launcher.launcher_flags, (flag,))
        self._outer_launcher = replace(self._outer_launcher, launcher_flags=merged)
        return self

    def add_k8s_extended_resources(self, resources: Mapping[str, str]) -> ExecutionPlanBuilder:
        merged = {**self._outer_launcher.k8s_extended_resources, **resources}
        self._outer_launcher = replace(self._outer_launcher, k8s_extended_resources=merged)
        return self

    def add_scheduler_directive(self, key: str, value: Any) -> ExecutionPlanBuilder:
        merged = {**self._outer_launcher.scheduler_directives, key: value}
        self._outer_launcher = replace(self._outer_launcher, scheduler_directives=merged)
        return self

    def add_allocation_setup(self, step: AllocationSetupStep) -> ExecutionPlanBuilder:
        self._allocation_setup.append(step)
        return self

    def add_node_sidecar(self, sidecar: NodeSidecarSpec) -> ExecutionPlanBuilder:
        self._node_sidecars.append(sidecar)
        self._required_capabilities.add("node_sidecar")
        return self

    def add_rank_wrapper(self, wrapper: RankWrapperSpec) -> ExecutionPlanBuilder:
        self._rank_wrappers.append(wrapper)
        return self

    def set_workload_cmd(self, cmd: CommandSpec) -> ExecutionPlanBuilder:
        self._workload_cmd = cmd
        return self

    def add_epilogue(self, step: EpilogueStep) -> ExecutionPlanBuilder:
        self._epilogue.append(step)
        return self

    def add_claim(self, claim: ResourceClaim) -> ExecutionPlanBuilder:
        self._claims.append(claim)
        return self

    def require_capability(self, capability: str) -> ExecutionPlanBuilder:
        self._required_capabilities.add(capability)
        return self

    def require_capabilities(self, capabilities: Iterable[str]) -> ExecutionPlanBuilder:
        self._required_capabilities.update(capabilities)
        return self

    def add_annotation(self, key: str, value: str) -> ExecutionPlanBuilder:
        self._provenance_annotations[key] = value
        return self

    def apply_environment(self, env_stack: Any, resolved: Any) -> ExecutionPlanBuilder:
        """Apply all layer contributions from a resolved `EnvironmentStack`."""
        self._env_hash = resolved.env_hash
        env_stack.contribute_to_plan(resolved, self)
        return self

    def apply_modifier(
        self,
        modifier: ModifierIR,
        *,
        rank_filter: str = "all",
    ) -> ExecutionPlanBuilder:
        """Translate a canonical `ModifierIR` into claims, capabilities, and env injection."""
        # Record modifier for explicit `conflicts_with` checks at build time
        self._applied_modifiers[modifier.name] = modifier.conflicts_with
        for existing_name, existing_conflicts in self._applied_modifiers.items():
            if existing_name == modifier.name:
                continue
            if modifier.name in existing_conflicts or existing_name in modifier.conflicts_with:
                pair = sorted((existing_name, modifier.name))
                ckey = f"modifier_conflict:{pair[0]}:{pair[1]}"
                reason = (
                    f"Explicit conflicts_with between {existing_name!r} and {modifier.name!r}."
                )
                self.add_claim(
                    ResourceClaim(
                        claim_key=ckey,
                        owner=existing_name,
                        mode="exclusive",
                        rank_scope="all",
                        reason=reason,
                    )
                )
                self.add_claim(
                    ResourceClaim(
                        claim_key=ckey,
                        owner=modifier.name,
                        mode="exclusive",
                        rank_scope="all",
                        reason=reason,
                    )
                )
        for claim_key in modifier.claims:
            canonical = CANONICAL_CLAIM_REGISTRY.get(claim_key)
            mode = canonical.default_mode if canonical is not None else "exclusive"
            self.add_claim(
                ResourceClaim(
                    claim_key=claim_key,
                    owner=modifier.name,
                    mode=mode,
                    rank_scope=rank_filter,
                    reason=f"Declared by modifier {modifier.name!r} (mode={modifier.mode}).",
                )
            )
        for req in modifier.requires:
            self.require_capability(req)

        if modifier.env_vars:
            env_ops = tuple(
                EnvVarOp(
                    name=k,
                    op="set",
                    value=v,
                    stage="runtime",
                    owner_layer=modifier.name,
                )
                for k, v in sorted(modifier.env_vars.items())
            )
            priority = min(max(modifier.priority, 0), 99)
            self.add_rank_wrapper(
                RankWrapperSpec(
                    wrapper_id=f"modifier:{modifier.name}",
                    owner=modifier.name,
                    priority=priority,
                    mode="env_inject",
                    env=env_ops,
                    rank_filter=rank_filter,
                )
            )
        return self

    def ensure_attempt_finished_epilogue(
        self,
        *,
        runtime_pyz: str = "${RAMBLE_RUNTIME_PYZ}",
    ) -> ExecutionPlanBuilder:
        """Ensure Scope 5 includes guaranteed `ATTEMPT_FINISHED` emission (priority 50)."""
        if any(step.step_id == "emit_attempt_finished" for step in self._epilogue):
            return self
        self.add_epilogue(
            EpilogueStep(
                step_id="emit_attempt_finished",
                owner="ramble.runtime",
                priority=50,
                command=CommandSpec(
                    argv=(
                        "python3",
                        runtime_pyz,
                        "emit-event",
                        "--state-uri",
                        self._state_store_uri,
                        "--event",
                        "ATTEMPT_FINISHED",
                    )
                ),
                run_on="head_node",
                run_condition="always",
                timeout_sec=30,
                best_effort=True,
            )
        )
        return self

    def build(
        self,
        *,
        system_profile: SystemProfileIR | None = None,
        validate: bool = True,
        strict: bool = False,
        validator: ExecutionPlanValidator | None = None,
    ) -> ExecutionPlan:
        """Finalize, deterministically sort all scopes, validate invariants, and build plan."""
        if self._workload_cmd is None:
            raise PlanValidationError(
                "E_MISSING_WORKLOAD_CMD",
                "ExecutionPlan requires a terminal workload_cmd (priority=100).",
                remediation="Call `builder.set_workload_cmd(CommandSpec(...))` before `build()`.",
            )

        sorted_setup = tuple(sorted(self._allocation_setup, key=lambda s: (s.priority, s.step_id)))
        sorted_sidecars = tuple(sorted(self._node_sidecars, key=lambda s: s.sidecar_id))
        sorted_wrappers, _ = sort_rank_wrappers(self._rank_wrappers, strict=strict)
        sorted_epilogue = tuple(sorted(self._epilogue, key=lambda s: (s.priority, s.step_id)))

        plan = ExecutionPlan(
            schema_version=self._schema_version,
            campaign_id=self._campaign_id,
            run_id=self._run_id,
            attempt=self._attempt,
            env_hash=self._env_hash,
            state_store_uri=self._state_store_uri,
            materialize_mode=self._materialize_mode,
            resources=self._resources,
            allocation_setup=sorted_setup,
            node_sidecars=sorted_sidecars,
            outer_launcher=self._outer_launcher,
            rank_wrappers=sorted_wrappers,
            workload_cmd=self._workload_cmd,
            epilogue=sorted_epilogue,
            claims=tuple(self._claims),
            required_capabilities=frozenset(self._required_capabilities),
            provenance_annotations=dict(self._provenance_annotations),
            working_dir=self._working_dir,
            resume_checkpoint_ref=self._resume_checkpoint_ref,
            conflicts_validated=False,
        )

        if validate:
            val = validator or ExecutionPlanValidator()
            val.validate(plan, system_profile=system_profile, strict=strict)
            plan = replace(plan, conflicts_validated=True)

        return plan
