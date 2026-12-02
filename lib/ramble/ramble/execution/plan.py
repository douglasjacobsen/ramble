# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Five-scope concentric `ExecutionPlan` data model and `ExecutionPlanIR` bijection (ADR-09)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from ramble.env.types import (
    SCHEMA_VERSION,
    CommandSpec,
    EnvVarOp,
    LauncherFlag,
    MountSpec,
)
from ramble.ir import (
    ArtifactRefIR,
    ExecutionPlanIR,
    ExperimentIR,
    FrozenMap,
    OuterLauncherIR,
    RankWrapperIR,
    ScopeCommandIR,
    SidecarSpecIR,
)
from ramble.ir.canonical import compute_plan_hash

BackendFamily = Literal[
    "slurm_pyxis",
    "slurm",
    "flux",
    "pbs",
    "lsf",
    "k8s_jobset",
    "k8s_pytorchjob",
    "k8s_mpijob",
    "local",
    "cloud_batch",
]
DistributedRuntime = Literal["mpi", "torchrun", "jax_distributed", "ray", "none"]
RankWrapperMode = Literal["prefix_argv", "env_inject", "ld_preload", "subshell_preamble"]
EpilogueCondition = Literal["always", "on_success", "on_failure", "on_signal"]
ClaimMode = Literal["exclusive", "shared", "exclusive_per_rank_filter"]


def _env_ops_to_redacted_dict(env_ops: Sequence[EnvVarOp]) -> dict[str, str]:
    """Project `EnvVarOp` sequence to `str -> str`, redacting any `sensitive=True` values."""
    out: dict[str, str] = {}
    for op in env_ops:
        if op.op == "unset":
            out.pop(op.name, None)
            continue
        val = "<REDACTED>" if op.sensitive else op.value
        if op.op == "prepend_path" and op.name in out:
            out[op.name] = f"{val}{op.separator}{out[op.name]}"
        elif op.op == "append_path" and op.name in out:
            out[op.name] = f"{out[op.name]}{op.separator}{val}"
        elif op.op == "set_default" and op.name in out:
            continue
        else:
            out[op.name] = val
    return out


def _serialize_env_op(op: EnvVarOp) -> dict[str, Any]:
    return {
        "name": op.name,
        "op": op.op,
        "value": "<REDACTED>" if op.sensitive else op.value,
        "separator": op.separator,
        "export_to_container": op.export_to_container,
        "sensitive": op.sensitive,
        "stage": op.stage,
        "owner_layer": op.owner_layer,
    }


def _deserialize_env_op(raw: Mapping[str, Any]) -> EnvVarOp:
    return EnvVarOp(
        name=str(raw["name"]),
        op=raw.get("op", "set"),
        value=str(raw.get("value", "")),
        separator=str(raw.get("separator", ":")),
        export_to_container=bool(raw.get("export_to_container", True)),
        sensitive=bool(raw.get("sensitive", False)),
        stage=raw.get("stage", "both"),
        owner_layer=str(raw.get("owner_layer", "")),
    )


def _serialize_mount(m: MountSpec) -> dict[str, Any]:
    return {
        "source": m.source,
        "target": m.target,
        "mode": m.mode,
        "kind": m.kind,
        "propagation": m.propagation,
        "optional": m.optional,
        "stage": m.stage,
        "owner_layer": m.owner_layer,
        "size_limit_mb": m.size_limit_mb,
    }


def _deserialize_mount(raw: Mapping[str, Any]) -> MountSpec:
    return MountSpec(
        source=str(raw["source"]),
        target=str(raw["target"]),
        mode=raw.get("mode", "ro"),
        kind=raw.get("kind", "bind"),
        propagation=raw.get("propagation", "rprivate"),
        optional=bool(raw.get("optional", False)),
        stage=raw.get("stage", "both"),
        owner_layer=str(raw.get("owner_layer", "")),
        size_limit_mb=raw.get("size_limit_mb"),
    )


def _serialize_flag(f: LauncherFlag) -> dict[str, Any]:
    return {
        "backend": f.backend,
        "scope": f.scope,
        "flag": f.flag,
        "value": f.value,
        "merge_strategy": f.merge_strategy,
        "owner_layer": f.owner_layer,
    }


def _deserialize_flag(raw: Mapping[str, Any]) -> LauncherFlag:
    return LauncherFlag(
        backend=raw["backend"],
        scope=raw["scope"],
        flag=str(raw["flag"]),
        value=raw.get("value"),
        merge_strategy=raw.get("merge_strategy", "override"),
        owner_layer=str(raw.get("owner_layer", "")),
    )


@dataclass(frozen=True)
class ResourceSpec:
    """Backend-neutral compute allocation geometry and scheduling constraints."""

    nodes: int = 1
    tasks_per_node: int = 1
    cpus_per_task: int = 1
    gpus_per_node: int = 0
    gpu_type: str | None = None
    memory_mb: int | None = None
    walltime_sec: int = 3600
    queue_or_partition: str | None = None
    account: str | None = None
    qos: str | None = None
    exclusive: bool = True
    interconnect: str | None = None
    tmpfs_shm_mb: int | None = None
    excluded_nodes: tuple[str, ...] = ()
    extra_scheduler_hints: Mapping[str, Any] = field(default_factory=FrozenMap)

    def __post_init__(self) -> None:
        object.__setattr__(self, "excluded_nodes", tuple(sorted(set(self.excluded_nodes))))
        if not isinstance(self.extra_scheduler_hints, FrozenMap):
            object.__setattr__(
                self, "extra_scheduler_hints", FrozenMap(self.extra_scheduler_hints)
            )


# --- Scope 1: allocation_setup ---
@dataclass(frozen=True)
class AllocationSetupStep:
    """Runs once before sidecars and workload ranks start (e.g., scratch/checkpoint staging)."""

    step_id: str
    owner: str
    priority: int
    command: CommandSpec
    run_on: Literal["head_node", "all_nodes"] = "head_node"
    env: tuple[EnvVarOp, ...] = ()
    mounts: tuple[MountSpec, ...] = ()
    timeout_sec: int = 300
    fail_fast: bool = True
    k8s_image: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "env", tuple(self.env))
        object.__setattr__(self, "mounts", tuple(self.mounts))


# --- Scope 2: node_sidecar ---
@dataclass(frozen=True)
class ReadinessProbe:
    """Sidecar readiness barrier check (TCP, HTTP, file_exists, command, or none)."""

    kind: Literal["tcp", "http", "file_exists", "command", "none"] = "none"
    target: str = ""
    initial_delay_sec: int = 1
    period_sec: int = 2
    timeout_sec: int = 30


@dataclass(frozen=True)
class NodeSidecarSpec:
    """Managed per-physical-node background service with readiness barrier and clean teardown."""

    sidecar_id: str
    owner: str
    command: CommandSpec
    image: str | None = None
    env: tuple[EnvVarOp, ...] = ()
    mounts: tuple[MountSpec, ...] = ()
    ports: tuple[int, ...] = ()
    readiness_probe: ReadinessProbe = field(default_factory=ReadinessProbe)
    shutdown_signal: Literal["SIGTERM", "SIGINT", "SIGUSR1"] = "SIGTERM"
    shutdown_grace_sec: int = 15
    cpu_millicores: int = 500
    memory_mb: int = 512
    privileged: bool = False
    capabilities: tuple[str, ...] = ()
    host_pid: bool = False
    host_network: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "env", tuple(self.env))
        object.__setattr__(self, "mounts", tuple(self.mounts))
        object.__setattr__(self, "ports", tuple(int(p) for p in self.ports))
        object.__setattr__(self, "capabilities", tuple(self.capabilities))


# --- Scope 3: outer_launcher ---
@dataclass(frozen=True)
class ContainerRuntimeSpec:
    """Immutable container configuration consumed by scheduler/K8s compilers."""

    image: str
    digest: str
    runtime: Literal["pyxis", "enroot", "apptainer", "singularity", "podman", "k8s"]
    sqsh_or_sif_path: str | None = None
    workdir: str = "/workspace"
    writable_tmpfs: bool = False
    gpu_passthrough: Literal["auto", "nv", "rocm", "none"] = "auto"
    mounts: tuple[MountSpec, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "mounts", tuple(self.mounts))


@dataclass(frozen=True)
class GangScheduleSpec:
    """Gang scheduling / Kueue LocalQueue / topology placement parameters."""

    kueue_local_queue: str | None = None
    priority_class: str | None = None
    suspend_until_admitted: bool = True
    topology_domain: str | None = None


@dataclass(frozen=True)
class SignalConfig:
    """Pre-walltime and preemption signal forwarding timings."""

    pre_walltime_signal: Literal["USR1", "USR2", "TERM"] = "USR1"
    lead_time_sec: int = 300
    epilogue_reserve_sec: int = 45
    app_forward_signal: Literal["USR1", "TERM", "INT"] = "USR1"


@dataclass(frozen=True)
class OuterLauncherSpec:
    """Scheduler, gang-scheduling, container runtime, and fabric launcher specification."""

    backend_family: BackendFamily
    distributed_runtime: DistributedRuntime = "none"
    mpi_mode: str | None = None
    container: ContainerRuntimeSpec | None = None
    launcher_flags: tuple[LauncherFlag, ...] = ()
    env: tuple[EnvVarOp, ...] = ()
    gang_scheduling: GangScheduleSpec = field(default_factory=GangScheduleSpec)
    signal_config: SignalConfig = field(default_factory=SignalConfig)
    k8s_extended_resources: Mapping[str, str] = field(default_factory=FrozenMap)
    scheduler_directives: Mapping[str, Any] = field(default_factory=FrozenMap)

    def __post_init__(self) -> None:
        object.__setattr__(self, "launcher_flags", tuple(self.launcher_flags))
        object.__setattr__(self, "env", tuple(self.env))
        if not isinstance(self.k8s_extended_resources, FrozenMap):
            object.__setattr__(
                self, "k8s_extended_resources", FrozenMap(self.k8s_extended_resources)
            )
        if not isinstance(self.scheduler_directives, FrozenMap):
            object.__setattr__(self, "scheduler_directives", FrozenMap(self.scheduler_directives))


# --- Scope 4: rank_wrapper ---
@dataclass(frozen=True)
class RankWrapperSpec:
    """Concentric wrapper executed inside the container/env around each rank or node launcher."""

    wrapper_id: str
    owner: str
    priority: int  # 0..99 (100 is permanently reserved for workload_cmd)
    mode: RankWrapperMode
    argv_prefix: tuple[str, ...] = ()
    env: tuple[EnvVarOp, ...] = ()
    ld_preload_libs: tuple[str, ...] = ()
    preamble_lines: tuple[str, ...] = ()
    rank_filter: str = "all"
    must_wrap: tuple[str, ...] = ()
    must_be_inside: tuple[str, ...] = ()
    passthrough_exit_code: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "argv_prefix", tuple(self.argv_prefix))
        object.__setattr__(self, "env", tuple(self.env))
        object.__setattr__(self, "ld_preload_libs", tuple(self.ld_preload_libs))
        object.__setattr__(self, "preamble_lines", tuple(self.preamble_lines))
        object.__setattr__(self, "must_wrap", tuple(self.must_wrap))
        object.__setattr__(self, "must_be_inside", tuple(self.must_be_inside))


# --- Scope 5: epilogue ---
@dataclass(frozen=True)
class EpilogueStep:
    """Guaranteed cleanup, flush, and state-reporting step."""

    step_id: str
    owner: str
    priority: int
    command: CommandSpec
    run_on: Literal["all_nodes", "head_node"] = "head_node"
    run_condition: EpilogueCondition = "always"
    timeout_sec: int = 30
    best_effort: bool = True


# --- Modifier Claims & Capabilities ---
@dataclass(frozen=True)
class ResourceClaim:
    """Low-level hardware, profiler, port, or signal resource claimed by a modifier."""

    claim_key: str
    owner: str
    mode: ClaimMode = "exclusive"
    rank_scope: str = "all"
    reason: str = ""


def _k8s_kind_for_backend(backend: BackendFamily) -> str | None:
    return {
        "k8s_jobset": "JobSet",
        "k8s_pytorchjob": "PyTorchJob",
        "k8s_mpijob": "MPIJob",
    }.get(backend)


def _encode_probe(probe: ReadinessProbe) -> str | None:
    if probe.kind == "none":
        return None
    return f"{probe.kind}:{probe.target}"


@dataclass(frozen=True)
class ExecutionPlan:
    """Validated, backend-ready Execution Plan with lossless `ExecutionPlanIR` bijection."""

    schema_version: str
    campaign_id: str
    run_id: str
    attempt: int
    env_hash: str
    state_store_uri: str
    materialize_mode: Literal["eager", "lazy", "ephemeral"]
    resources: ResourceSpec
    allocation_setup: tuple[AllocationSetupStep, ...]
    node_sidecars: tuple[NodeSidecarSpec, ...]
    outer_launcher: OuterLauncherSpec
    rank_wrappers: tuple[RankWrapperSpec, ...]
    workload_cmd: CommandSpec
    epilogue: tuple[EpilogueStep, ...]
    claims: tuple[ResourceClaim, ...] = ()
    required_capabilities: frozenset[str] = field(default_factory=frozenset)
    provenance_annotations: Mapping[str, str] = field(default_factory=FrozenMap)
    working_dir: str = "."
    resume_checkpoint_ref: ArtifactRefIR | None = None
    conflicts_validated: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "allocation_setup", tuple(self.allocation_setup))
        object.__setattr__(self, "node_sidecars", tuple(self.node_sidecars))
        object.__setattr__(self, "rank_wrappers", tuple(self.rank_wrappers))
        object.__setattr__(self, "epilogue", tuple(self.epilogue))
        object.__setattr__(self, "claims", tuple(self.claims))
        object.__setattr__(self, "required_capabilities", frozenset(self.required_capabilities))
        if not isinstance(self.provenance_annotations, FrozenMap):
            object.__setattr__(
                self, "provenance_annotations", FrozenMap(self.provenance_annotations)
            )

    def to_ir(self) -> ExecutionPlanIR:
        """Lower this validated `ExecutionPlan` losslessly into RFC 001 `ExecutionPlanIR`."""
        container = self.outer_launcher.container
        mounts_ir = tuple(m.to_ir() for m in (container.mounts if container else ()))

        outer_ir = OuterLauncherIR(
            backend=self.outer_launcher.backend_family,
            scheduler_directives=dict(self.outer_launcher.scheduler_directives),
            launcher_binary=None,
            launcher_flags=tuple(f.render_str() for f in self.outer_launcher.launcher_flags),
            container_image=container.image if container else None,
            container_runtime=container.runtime if container else None,
            mounts=mounts_ir,
            excluded_nodes=self.resources.excluded_nodes,
            k8s_kind=_k8s_kind_for_backend(self.outer_launcher.backend_family),
            k8s_local_queue=self.outer_launcher.gang_scheduling.kueue_local_queue,
        )

        setup_ir = tuple(
            ScopeCommandIR(
                name=step.step_id,
                owner=step.owner,
                priority=step.priority,
                argv=step.command.argv,
                shell=" ".join(step.command.argv) if step.command.shell else None,
                run_on=step.run_on,
                ignore_errors=not step.fail_fast,
                timeout_sec=step.timeout_sec,
                env_vars=_env_ops_to_redacted_dict(step.env),
            )
            for step in self.allocation_setup
        )

        sidecars_ir = tuple(
            SidecarSpecIR(
                name=sc.sidecar_id,
                owner=sc.owner,
                argv=sc.command.argv,
                image=sc.image,
                env_vars=_env_ops_to_redacted_dict(sc.env),
                readiness_probe=_encode_probe(sc.readiness_probe),
                shutdown_signal=sc.shutdown_signal,
                shutdown_grace_sec=sc.shutdown_grace_sec,
                mounts=tuple(m.to_ir() for m in sc.mounts),
            )
            for sc in self.node_sidecars
        )

        wrappers_ir: list[RankWrapperIR] = [
            RankWrapperIR(
                name=w.wrapper_id,
                owner=w.owner,
                priority=w.priority,
                prefix_argv=w.argv_prefix,
                env_vars=_env_ops_to_redacted_dict(w.env),
            )
            for w in self.rank_wrappers
        ]
        # Terminal workload command pinned at priority=100
        wrappers_ir.append(
            RankWrapperIR(
                name="workload_cmd",
                owner="workload",
                priority=100,
                prefix_argv=self.workload_cmd.argv,
                env_vars=_env_ops_to_redacted_dict(self.workload_cmd.env),
            )
        )

        epilogue_ir = tuple(
            ScopeCommandIR(
                name=step.step_id,
                owner=step.owner,
                priority=step.priority,
                argv=step.command.argv,
                shell=" ".join(step.command.argv) if step.command.shell else None,
                run_on=step.run_on,
                ignore_errors=step.best_effort,
                timeout_sec=step.timeout_sec,
            )
            for step in self.epilogue
        )

        sig = self.outer_launcher.signal_config
        signal_forwarding = {
            "pre_walltime_signal": sig.pre_walltime_signal,
            "lead_time_sec": sig.lead_time_sec,
            "epilogue_reserve_sec": sig.epilogue_reserve_sec,
            "app_forward_signal": sig.app_forward_signal,
        }

        exec_ext: dict[str, Any] = {
            "campaign_id": self.campaign_id,
            "env_hash": self.env_hash,
            "state_store_uri": self.state_store_uri,
            "materialize_mode": self.materialize_mode,
            "resources": {
                "nodes": self.resources.nodes,
                "tasks_per_node": self.resources.tasks_per_node,
                "cpus_per_task": self.resources.cpus_per_task,
                "gpus_per_node": self.resources.gpus_per_node,
                "gpu_type": self.resources.gpu_type,
                "memory_mb": self.resources.memory_mb,
                "walltime_sec": self.resources.walltime_sec,
                "queue_or_partition": self.resources.queue_or_partition,
                "account": self.resources.account,
                "qos": self.resources.qos,
                "exclusive": self.resources.exclusive,
                "interconnect": self.resources.interconnect,
                "tmpfs_shm_mb": self.resources.tmpfs_shm_mb,
                "excluded_nodes": list(self.resources.excluded_nodes),
                "extra_scheduler_hints": dict(self.resources.extra_scheduler_hints),
            },
            "outer_launcher": {
                "distributed_runtime": self.outer_launcher.distributed_runtime,
                "mpi_mode": self.outer_launcher.mpi_mode,
                "launcher_flags": [_serialize_flag(f) for f in self.outer_launcher.launcher_flags],
                "env": [_serialize_env_op(e) for e in self.outer_launcher.env],
                "gang_scheduling": {
                    "kueue_local_queue": self.outer_launcher.gang_scheduling.kueue_local_queue,
                    "priority_class": self.outer_launcher.gang_scheduling.priority_class,
                    "suspend_until_admitted": (
                        self.outer_launcher.gang_scheduling.suspend_until_admitted
                    ),
                    "topology_domain": self.outer_launcher.gang_scheduling.topology_domain,
                },
                "k8s_extended_resources": dict(self.outer_launcher.k8s_extended_resources),
                "container": (
                    {
                        "image": container.image,
                        "digest": container.digest,
                        "runtime": container.runtime,
                        "sqsh_or_sif_path": container.sqsh_or_sif_path,
                        "workdir": container.workdir,
                        "writable_tmpfs": container.writable_tmpfs,
                        "gpu_passthrough": container.gpu_passthrough,
                        "mounts": [_serialize_mount(m) for m in container.mounts],
                    }
                    if container is not None
                    else None
                ),
            },
            "setup_meta": [
                {
                    "step_id": s.step_id,
                    "k8s_image": s.k8s_image,
                    "env": [_serialize_env_op(e) for e in s.env],
                    "mounts": [_serialize_mount(m) for m in s.mounts],
                    "cwd": s.command.cwd,
                    "shell": s.command.shell,
                }
                for s in self.allocation_setup
            ],
            "sidecars_meta": [
                {
                    "sidecar_id": sc.sidecar_id,
                    "ports": list(sc.ports),
                    "readiness_probe": {
                        "kind": sc.readiness_probe.kind,
                        "target": sc.readiness_probe.target,
                        "initial_delay_sec": sc.readiness_probe.initial_delay_sec,
                        "period_sec": sc.readiness_probe.period_sec,
                        "timeout_sec": sc.readiness_probe.timeout_sec,
                    },
                    "env": [_serialize_env_op(e) for e in sc.env],
                    "mounts": [_serialize_mount(m) for m in sc.mounts],
                    "cpu_millicores": sc.cpu_millicores,
                    "memory_mb": sc.memory_mb,
                    "privileged": sc.privileged,
                    "capabilities": list(sc.capabilities),
                    "host_pid": sc.host_pid,
                    "host_network": sc.host_network,
                }
                for sc in self.node_sidecars
            ],
            "wrappers_meta": [
                {
                    "wrapper_id": w.wrapper_id,
                    "mode": w.mode,
                    "env": [_serialize_env_op(e) for e in w.env],
                    "ld_preload_libs": list(w.ld_preload_libs),
                    "preamble_lines": list(w.preamble_lines),
                    "rank_filter": w.rank_filter,
                    "must_wrap": list(w.must_wrap),
                    "must_be_inside": list(w.must_be_inside),
                    "passthrough_exit_code": w.passthrough_exit_code,
                }
                for w in self.rank_wrappers
            ],
            "workload_cmd": {
                "argv": list(self.workload_cmd.argv),
                "cwd": self.workload_cmd.cwd,
                "env": [_serialize_env_op(e) for e in self.workload_cmd.env],
                "shell": self.workload_cmd.shell,
            },
            "epilogue_meta": [
                {
                    "step_id": e.step_id,
                    "run_condition": e.run_condition,
                    "cwd": e.command.cwd,
                    "shell": e.command.shell,
                }
                for e in self.epilogue
            ],
            "claims": [
                {
                    "claim_key": c.claim_key,
                    "owner": c.owner,
                    "mode": c.mode,
                    "rank_scope": c.rank_scope,
                    "reason": c.reason,
                }
                for c in self.claims
            ],
            "required_capabilities": sorted(self.required_capabilities),
            "provenance_annotations": dict(self.provenance_annotations),
        }

        prelim = ExecutionPlanIR(
            run_id=self.run_id,
            attempt=self.attempt,
            outer_launcher=outer_ir,
            allocation_setup=setup_ir,
            node_sidecars=sidecars_ir,
            rank_wrappers=tuple(wrappers_ir),
            epilogue=epilogue_ir,
            env_vars=_env_ops_to_redacted_dict(self.outer_launcher.env),
            working_dir=self.working_dir,
            signal_forwarding=signal_forwarding,
            resume_checkpoint_ref=self.resume_checkpoint_ref,
            declared_claims=tuple(c.claim_key for c in self.claims),
            conflicts_validated=self.conflicts_validated,
            plan_hash=None,
            schema_version=self.schema_version,
            extensions={"ramble.execution": exec_ext},
        )
        plan_hash = compute_plan_hash(prelim)
        return replace(prelim, plan_hash=plan_hash)

    @classmethod
    def from_ir(
        cls,
        plan_ir: ExecutionPlanIR,
        experiment: ExperimentIR | None = None,
        *,
        resources: ResourceSpec | None = None,
        state_store_uri: str | None = None,
        materialize_mode: Literal["eager", "lazy", "ephemeral"] | None = None,
    ) -> ExecutionPlan:
        """Hydrate a compiler `ExecutionPlan` from `ExecutionPlanIR` + optional `ExperimentIR`."""
        ext = plan_ir.extensions.get("ramble.execution", {})
        ext_map: Mapping[str, Any] = ext if isinstance(ext, Mapping) else {}

        campaign_id = str(ext_map.get("campaign_id") or "") or (
            experiment.campaign_id
            if experiment is not None
            else "01948c7a-9b20-7000-8000-000000000000"
        )
        env_hash = str(ext_map.get("env_hash") or "") or (
            experiment.env_hash if experiment is not None else "sha256:" + ("0" * 64)
        )
        resolved_uri = (
            state_store_uri or str(ext_map.get("state_store_uri") or "") or ".ramble/state"
        )
        resolved_mat: Literal["eager", "lazy", "ephemeral"] = materialize_mode or ext_map.get(
            "materialize_mode", "eager"
        )

        # Hydrate ResourceSpec
        if resources is not None:
            res_spec = resources
        elif isinstance(ext_map.get("resources"), Mapping):
            rm = ext_map["resources"]
            res_spec = ResourceSpec(
                nodes=int(rm.get("nodes", 1)),
                tasks_per_node=int(rm.get("tasks_per_node", 1)),
                cpus_per_task=int(rm.get("cpus_per_task", 1)),
                gpus_per_node=int(rm.get("gpus_per_node", 0)),
                gpu_type=rm.get("gpu_type"),
                memory_mb=rm.get("memory_mb"),
                walltime_sec=int(rm.get("walltime_sec", 3600)),
                queue_or_partition=rm.get("queue_or_partition"),
                account=rm.get("account"),
                qos=rm.get("qos"),
                exclusive=bool(rm.get("exclusive", True)),
                interconnect=rm.get("interconnect"),
                tmpfs_shm_mb=rm.get("tmpfs_shm_mb"),
                excluded_nodes=tuple(
                    plan_ir.outer_launcher.excluded_nodes or rm.get("excluded_nodes", ())
                ),
                extra_scheduler_hints=dict(rm.get("extra_scheduler_hints", {})),
            )
        elif experiment is not None:
            er = experiment.resources
            res_spec = ResourceSpec(
                nodes=er.nodes,
                tasks_per_node=er.ranks_per_node,
                cpus_per_task=er.cpus_per_rank,
                gpus_per_node=er.gpus_per_node,
                gpu_type=er.gpu_type,
                memory_mb=int(er.memory_gb_per_node * 1024) if er.memory_gb_per_node else None,
                walltime_sec=er.walltime_sec or 3600,
                queue_or_partition=er.partition_or_queue,
                account=er.account_or_project,
                exclusive=er.exclusive_nodes,
                excluded_nodes=plan_ir.outer_launcher.excluded_nodes,
            )
        else:
            res_spec = ResourceSpec(excluded_nodes=plan_ir.outer_launcher.excluded_nodes)

        # Hydrate OuterLauncherSpec
        ol_ext = ext_map.get("outer_launcher", {})
        ol_map: Mapping[str, Any] = ol_ext if isinstance(ol_ext, Mapping) else {}
        container_raw = ol_map.get("container")
        container_spec: ContainerRuntimeSpec | None = None
        if isinstance(container_raw, Mapping):
            container_spec = ContainerRuntimeSpec(
                image=str(container_raw["image"]),
                digest=str(container_raw.get("digest", "")),
                runtime=container_raw.get("runtime", "apptainer"),
                sqsh_or_sif_path=container_raw.get("sqsh_or_sif_path"),
                workdir=str(container_raw.get("workdir", "/workspace")),
                writable_tmpfs=bool(container_raw.get("writable_tmpfs", False)),
                gpu_passthrough=container_raw.get("gpu_passthrough", "auto"),
                mounts=tuple(_deserialize_mount(m) for m in container_raw.get("mounts", ())),
            )
        elif plan_ir.outer_launcher.container_image:
            ct_runtime: Any = plan_ir.outer_launcher.container_runtime or "apptainer"
            container_spec = ContainerRuntimeSpec(
                image=plan_ir.outer_launcher.container_image,
                digest="",
                runtime=ct_runtime,
                mounts=tuple(MountSpec.from_ir(m) for m in plan_ir.outer_launcher.mounts),
            )

        gang_raw = ol_map.get("gang_scheduling", {})
        gang_map: Mapping[str, Any] = gang_raw if isinstance(gang_raw, Mapping) else {}
        gang_spec = GangScheduleSpec(
            kueue_local_queue=(
                plan_ir.outer_launcher.k8s_local_queue or gang_map.get("kueue_local_queue")
            ),
            priority_class=gang_map.get("priority_class"),
            suspend_until_admitted=bool(gang_map.get("suspend_until_admitted", True)),
            topology_domain=gang_map.get("topology_domain"),
        )

        sf: Mapping[str, Any] = plan_ir.signal_forwarding
        sig_spec = SignalConfig(
            pre_walltime_signal=sf.get("pre_walltime_signal", "USR1"),
            lead_time_sec=int(sf.get("lead_time_sec", 300)),
            epilogue_reserve_sec=int(sf.get("epilogue_reserve_sec", 45)),
            app_forward_signal=sf.get("app_forward_signal", "USR1"),
        )

        outer_env = tuple(_deserialize_env_op(e) for e in ol_map.get("env", ())) or tuple(
            EnvVarOp(name=k, op="set", value=v, stage="runtime")
            for k, v in plan_ir.env_vars.items()
        )
        outer_flags = tuple(_deserialize_flag(f) for f in ol_map.get("launcher_flags", ()))

        outer_spec = OuterLauncherSpec(
            backend_family=plan_ir.outer_launcher.backend,  # type: ignore[arg-type]
            distributed_runtime=ol_map.get("distributed_runtime", "none"),
            mpi_mode=ol_map.get("mpi_mode"),
            container=container_spec,
            launcher_flags=outer_flags,
            env=outer_env,
            gang_scheduling=gang_spec,
            signal_config=sig_spec,
            k8s_extended_resources=dict(ol_map.get("k8s_extended_resources", {})),
            scheduler_directives=dict(plan_ir.outer_launcher.scheduler_directives),
        )

        # Hydrate allocation_setup
        setup_meta = {
            str(m["step_id"]): m
            for m in ext_map.get("setup_meta", ())
            if isinstance(m, Mapping) and "step_id" in m
        }
        setup_steps = tuple(
            AllocationSetupStep(
                step_id=sc.name,
                owner=sc.owner,
                priority=sc.priority,
                command=CommandSpec(
                    argv=sc.argv if sc.argv else ("/bin/sh", "-c", sc.shell or ""),
                    cwd=setup_meta.get(sc.name, {}).get("cwd"),
                    shell=bool(setup_meta.get(sc.name, {}).get("shell", False)),
                ),
                run_on=sc.run_on,
                env=tuple(
                    _deserialize_env_op(e) for e in setup_meta.get(sc.name, {}).get("env", ())
                )
                or tuple(EnvVarOp(name=k, op="set", value=v) for k, v in sc.env_vars.items()),
                mounts=tuple(
                    _deserialize_mount(m) for m in setup_meta.get(sc.name, {}).get("mounts", ())
                ),
                timeout_sec=sc.timeout_sec or 300,
                fail_fast=not sc.ignore_errors,
                k8s_image=setup_meta.get(sc.name, {}).get("k8s_image"),
            )
            for sc in plan_ir.allocation_setup
        )

        # Hydrate node_sidecars
        sc_meta = {
            str(m["sidecar_id"]): m
            for m in ext_map.get("sidecars_meta", ())
            if isinstance(m, Mapping) and "sidecar_id" in m
        }
        sidecars: list[NodeSidecarSpec] = []
        for s_ir in plan_ir.node_sidecars:
            sm = sc_meta.get(s_ir.name, {})
            probe_raw = sm.get("readiness_probe")
            if isinstance(probe_raw, Mapping):
                probe = ReadinessProbe(
                    kind=probe_raw.get("kind", "none"),
                    target=str(probe_raw.get("target", "")),
                    initial_delay_sec=int(probe_raw.get("initial_delay_sec", 1)),
                    period_sec=int(probe_raw.get("period_sec", 2)),
                    timeout_sec=int(probe_raw.get("timeout_sec", 30)),
                )
            elif s_ir.readiness_probe and ":" in s_ir.readiness_probe:
                pkind, ptarget = s_ir.readiness_probe.split(":", 1)
                probe = ReadinessProbe(kind=pkind, target=ptarget)  # type: ignore[arg-type]
            else:
                probe = ReadinessProbe()
            sidecars.append(
                NodeSidecarSpec(
                    sidecar_id=s_ir.name,
                    owner=s_ir.owner,
                    command=CommandSpec(
                        argv=s_ir.argv if s_ir.argv else ("/bin/sh", "-c", s_ir.shell or "")
                    ),
                    image=s_ir.image,
                    env=tuple(_deserialize_env_op(e) for e in sm.get("env", ()))
                    or tuple(
                        EnvVarOp(name=k, op="set", value=v) for k, v in s_ir.env_vars.items()
                    ),
                    mounts=tuple(_deserialize_mount(m) for m in sm.get("mounts", ()))
                    or tuple(MountSpec.from_ir(m) for m in s_ir.mounts),
                    ports=tuple(int(p) for p in sm.get("ports", ())),
                    readiness_probe=probe,
                    shutdown_signal=s_ir.shutdown_signal,  # type: ignore[arg-type]
                    shutdown_grace_sec=s_ir.shutdown_grace_sec,
                    cpu_millicores=int(sm.get("cpu_millicores", 500)),
                    memory_mb=int(sm.get("memory_mb", 512)),
                    privileged=bool(sm.get("privileged", False)),
                    capabilities=tuple(sm.get("capabilities", ())),
                    host_pid=bool(sm.get("host_pid", False)),
                    host_network=bool(sm.get("host_network", False)),
                )
            )

        # Hydrate rank_wrappers & terminal workload_cmd
        w_meta = {
            str(m["wrapper_id"]): m
            for m in ext_map.get("wrappers_meta", ())
            if isinstance(m, Mapping) and "wrapper_id" in m
        }
        wrappers: list[RankWrapperSpec] = []
        workload_cmd_from_ir: CommandSpec | None = None
        for w_ir in plan_ir.rank_wrappers:
            if w_ir.priority >= 100 and w_ir.name == "workload_cmd":
                workload_cmd_from_ir = CommandSpec(
                    argv=w_ir.prefix_argv,
                    env=tuple(
                        EnvVarOp(name=k, op="set", value=v) for k, v in w_ir.env_vars.items()
                    ),
                )
                continue
            wm = w_meta.get(w_ir.name, {})
            wrappers.append(
                RankWrapperSpec(
                    wrapper_id=w_ir.name,
                    owner=w_ir.owner,
                    priority=w_ir.priority,
                    mode=wm.get("mode", "prefix_argv" if w_ir.prefix_argv else "env_inject"),
                    argv_prefix=w_ir.prefix_argv,
                    env=tuple(_deserialize_env_op(e) for e in wm.get("env", ()))
                    or tuple(
                        EnvVarOp(name=k, op="set", value=v) for k, v in w_ir.env_vars.items()
                    ),
                    ld_preload_libs=tuple(wm.get("ld_preload_libs", ())),
                    preamble_lines=tuple(wm.get("preamble_lines", ())),
                    rank_filter=str(wm.get("rank_filter", "all")),
                    must_wrap=tuple(wm.get("must_wrap", ())),
                    must_be_inside=tuple(wm.get("must_be_inside", ())),
                    passthrough_exit_code=bool(wm.get("passthrough_exit_code", True)),
                )
            )

        wc_raw = ext_map.get("workload_cmd")
        if isinstance(wc_raw, Mapping) and wc_raw.get("argv"):
            workload_cmd = CommandSpec(
                argv=tuple(str(a) for a in wc_raw["argv"]),
                cwd=wc_raw.get("cwd"),
                env=tuple(_deserialize_env_op(e) for e in wc_raw.get("env", ())),
                shell=bool(wc_raw.get("shell", False)),
            )
        elif workload_cmd_from_ir is not None:
            workload_cmd = workload_cmd_from_ir
        elif experiment is not None and experiment.workload.executables:
            exe = experiment.workload.executables[0]
            workload_cmd = CommandSpec(
                argv=exe.argv if exe.argv else ("/bin/sh", "-c", exe.shell_template or "")
            )
        else:
            workload_cmd = CommandSpec(argv=("/bin/true",))

        # Hydrate epilogue
        ep_meta = {
            str(m["step_id"]): m
            for m in ext_map.get("epilogue_meta", ())
            if isinstance(m, Mapping) and "step_id" in m
        }
        epilogue_steps = tuple(
            EpilogueStep(
                step_id=ep.name,
                owner=ep.owner,
                priority=ep.priority,
                command=CommandSpec(
                    argv=ep.argv if ep.argv else ("/bin/sh", "-c", ep.shell or ""),
                    cwd=ep_meta.get(ep.name, {}).get("cwd"),
                    shell=bool(ep_meta.get(ep.name, {}).get("shell", False)),
                ),
                run_on=ep.run_on,
                run_condition=ep_meta.get(ep.name, {}).get("run_condition", "always"),
                timeout_sec=ep.timeout_sec or 30,
                best_effort=ep.ignore_errors,
            )
            for ep in plan_ir.epilogue
        )

        claims = tuple(
            ResourceClaim(
                claim_key=str(c["claim_key"]),
                owner=str(c["owner"]),
                mode=c.get("mode", "exclusive"),
                rank_scope=str(c.get("rank_scope", "all")),
                reason=str(c.get("reason", "")),
            )
            for c in ext_map.get("claims", ())
            if isinstance(c, Mapping)
        )

        return cls(
            schema_version=plan_ir.schema_version or SCHEMA_VERSION,
            campaign_id=campaign_id,
            run_id=plan_ir.run_id,
            attempt=plan_ir.attempt,
            env_hash=env_hash,
            state_store_uri=resolved_uri,
            materialize_mode=resolved_mat,
            resources=res_spec,
            allocation_setup=setup_steps,
            node_sidecars=tuple(sidecars),
            outer_launcher=outer_spec,
            rank_wrappers=tuple(wrappers),
            workload_cmd=workload_cmd,
            epilogue=epilogue_steps,
            claims=claims,
            required_capabilities=frozenset(ext_map.get("required_capabilities", ())),
            provenance_annotations=dict(ext_map.get("provenance_annotations", {})),
            working_dir=plan_ir.working_dir,
            resume_checkpoint_ref=plan_ir.resume_checkpoint_ref,
            conflicts_validated=plan_ir.conflicts_validated,
        )
