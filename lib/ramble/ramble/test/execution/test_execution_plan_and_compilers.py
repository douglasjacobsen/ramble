# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Tests for `ramble.execution` (5-scope ExecutionPlan, conflict checks, 4 backend compilers)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from ramble.env.types import CommandSpec, EnvVarOp, LauncherFlag, MountSpec
from ramble.execution import (
    AllocationSetupStep,
    CloudBatchCompiler,
    ContainerRuntimeSpec,
    EpilogueStep,
    ExecutionPlan,
    ExecutionPlanBuilder,
    ExecutionPlanValidator,
    FluxCompiler,
    GangScheduleSpec,
    KubernetesCompiler,
    KubernetesJobSetCompiler,
    KubernetesMPIJobCompiler,
    KubernetesPyTorchJobCompiler,
    LocalCompiler,
    NodeSidecarSpec,
    PlanValidationError,
    RankWrapperSpec,
    ReadinessProbe,
    ResourceClaim,
    ResourceSpec,
    SignalConfig,
    SlurmCompiler,
    SlurmPyxisCompiler,
    rank_filters_disjoint,
    sort_rank_wrappers,
)
from ramble.ir import ExecutionPlanIR, ModifierIR
from ramble.ir.canonical import compute_plan_hash
from ramble.runtime import build_runtime_pyz

CAMPAIGN_ID = "01948c7a-9b20-7000-8000-000000000001"
ENV_HASH = "sha256:9f84b2c1a0e3d7f61234567890abcdef1234567890abcdef1234567890abcdef"
IMG_DIGEST = "sha256:8f21ab0000000000000000000000000000000000000000000000000000000000"


def _build_canonical_reference_plan(backend_family: str = "slurm_pyxis") -> ExecutionPlan:
    """Construct the RFC 003 Section 3.4.1 canonical multi-node GPU ExecutionPlan."""
    builder = ExecutionPlanBuilder(
        campaign_id=CAMPAIGN_ID,
        run_id="run_llm_7b_lr3e4",
        attempt=2,
        env_hash=ENV_HASH,
        state_store_uri="file:///scratch/shared/ramble/state",
        materialize_mode="lazy",
        backend_family=backend_family,  # type: ignore[arg-type]
    )
    builder.set_resources(
        ResourceSpec(
            nodes=4,
            tasks_per_node=1,
            cpus_per_task=64,
            gpus_per_node=8,
            memory_mb=524288,
            walltime_sec=14400,
            queue_or_partition="gpu-h100",
            account="proj_ai",
            exclusive=True,
            tmpfs_shm_mb=65536,
            excluded_nodes=("gpu-node-042",),
        )
    )
    builder.set_mpi_mode("pmix")
    builder.set_distributed_runtime("torchrun")
    builder.set_gang_scheduling(
        GangScheduleSpec(
            kueue_local_queue="h100-team-queue",
            priority_class="training-high",
            suspend_until_admitted=True,
        )
    )
    builder.set_signal_config(
        SignalConfig(
            pre_walltime_signal="USR1",
            lead_time_sec=300,
            epilogue_reserve_sec=45,
            app_forward_signal="USR1",
        )
    )
    builder.set_container_spec(
        ContainerRuntimeSpec(
            image=f"nvcr.io/nvidia/pytorch@{IMG_DIGEST}",
            digest=IMG_DIGEST,
            runtime="pyxis",
            sqsh_or_sif_path="/scratch/shared/ramble/sqsh/pytorch_25.01.sqsh",
            workdir="/workspace",
            gpu_passthrough="nv",
            mounts=(
                MountSpec(
                    source="/scratch/shared/ramble/envs/9f84b2c1a0e3d7f6/py-overlay.sqsh",
                    target="/opt/ramble/py-overlay",
                    mode="ro",
                    kind="overlay_sqsh",
                    stage="runtime",
                    owner_layer="uv",
                ),
                MountSpec(
                    source="/opt/aws-ofi-nccl/lib",
                    target="/opt/ramble/fabric/ofi",
                    mode="ro",
                    kind="bind",
                    stage="runtime",
                    owner_layer="host_fabric",
                ),
                MountSpec(
                    source="/scratch/shared/data",
                    target="/data",
                    mode="ro",
                    kind="bind",
                    stage="runtime",
                    owner_layer="container",
                ),
            ),
        )
    )
    builder.add_launcher_flag(
        LauncherFlag("slurm", "outer_launcher", "--mpi", "pmix", "override", "host_fabric")
    )
    builder.add_env(
        EnvVarOp(
            name="NCCL_NET_GDR_LEVEL", op="set", value="PIX", stage="runtime", owner_layer="fabric"
        )
    )
    builder.add_env(
        EnvVarOp(
            name="WANDB_API_KEY",
            op="set",
            value="super-secret-token",
            sensitive=True,
            stage="runtime",
            owner_layer="user",
        )
    )
    builder.add_k8s_extended_resources({"vpc.amazonaws.com/efa": "4"})

    # Scope 1: allocation_setup
    builder.add_allocation_setup(
        AllocationSetupStep(
            step_id="stage_scratch",
            owner="ramble.stage",
            priority=10,
            command=CommandSpec(argv=("mkdir", "-p", "/tmp/ramble_scratch")),
            run_on="all_nodes",
        )
    )

    # Scope 2: node_sidecars
    builder.add_node_sidecar(
        NodeSidecarSpec(
            sidecar_id="dcgm_telemetry",
            owner="dcgm",
            command=CommandSpec(
                argv=("python3", "ramble-runtime.pyz", "sidecar-dcgm", "--port", "9400")
            ),
            image="nvcr.io/nvidia/k8s/dcgm-exporter:3.3.8",
            ports=(9400,),
            readiness_probe=ReadinessProbe(kind="tcp", target="127.0.0.1:9400", timeout_sec=30),
        )
    )
    builder.add_node_sidecar(
        NodeSidecarSpec(
            sidecar_id="otel_collector",
            owner="otel",
            command=CommandSpec(
                argv=(
                    "python3",
                    "ramble-runtime.pyz",
                    "sidecar-otel-ring",
                    "--listen",
                    "127.0.0.1:4318",
                )
            ),
            image="ghcr.io/ramble-project/ramble-runtime:2.0.0-py311",
            ports=(4318,),
            readiness_probe=ReadinessProbe(
                kind="http", target="http://127.0.0.1:4318/healthz", timeout_sec=30
            ),
        )
    )

    # Scope 4: rank_wrappers (added out of order to verify deterministic priority sorting)
    builder.add_rank_wrapper(
        RankWrapperSpec(
            wrapper_id="torchrun_launch",
            owner="torchrun",
            priority=70,
            mode="prefix_argv",
            argv_prefix=("torchrun", "--nnodes=4", "--nproc_per_node=8"),
        )
    )
    builder.add_rank_wrapper(
        RankWrapperSpec(
            wrapper_id="nsys_profile",
            owner="nsys",
            priority=50,
            mode="prefix_argv",
            argv_prefix=("nsys", "profile", "--trace=cuda,nvtx", "--"),
            rank_filter="node_rank==0",
        )
    )
    builder.add_rank_wrapper(
        RankWrapperSpec(
            wrapper_id="env_activate",
            owner="uv",
            priority=10,
            mode="env_inject",
            env=(
                EnvVarOp(name="VIRTUAL_ENV", op="set", value="/opt/ramble/py-overlay"),
                EnvVarOp(name="PYTHONNOUSERSITE", op="set", value="1"),
            ),
        )
    )
    builder.add_claim(
        ResourceClaim(
            claim_key="cupti_profiler",
            owner="nsys",
            mode="exclusive_per_rank_filter",
            rank_scope="node_rank==0",
        )
    )

    # Terminal workload (priority 100)
    builder.set_workload_cmd(
        CommandSpec(argv=("python3", "/workspace/train.py", "--lr=3e-4", "--bs=64"))
    )

    # Scope 5: epilogue
    builder.add_epilogue(
        EpilogueStep(
            step_id="flush_telemetry",
            owner="otel",
            priority=10,
            command=CommandSpec(
                argv=(
                    "python3",
                    "ramble-runtime.pyz",
                    "flush-telemetry",
                    "--ring-dir",
                    "/tmp/ring",
                    "--dest",
                    "/tmp/spool",
                )
            ),
            run_on="all_nodes",
            timeout_sec=25,
        )
    )
    builder.add_epilogue(
        EpilogueStep(
            step_id="custom_head_report",
            owner="user",
            priority=40,
            command=CommandSpec(argv=("echo", "custom-epilogue-head-ok")),
            run_on="head_node",
            timeout_sec=10,
        )
    )
    builder.add_epilogue(
        EpilogueStep(
            step_id="custom_node_cleanup",
            owner="user",
            priority=90,
            command=CommandSpec(argv=("echo", "custom-epilogue-node-ok")),
            run_on="all_nodes",
            timeout_sec=10,
        )
    )
    builder.ensure_attempt_finished_epilogue()
    return builder.build()


def test_execution_plan_ir_roundtrip_and_plan_hash_excludes_nodes():
    plan = _build_canonical_reference_plan("slurm_pyxis")
    assert [w.wrapper_id for w in plan.rank_wrappers] == [
        "env_activate",
        "nsys_profile",
        "torchrun_launch",
    ]

    plan_ir = plan.to_ir()
    assert isinstance(plan_ir, ExecutionPlanIR)
    assert plan_ir.conflicts_validated is True
    assert plan_ir.plan_hash == compute_plan_hash(plan_ir)
    # Secret must be redacted in persisted IR
    assert plan_ir.env_vars["WANDB_API_KEY"] == "<REDACTED>"

    # Round-trip back to ExecutionPlan
    hydrated = ExecutionPlan.from_ir(plan_ir)
    assert hydrated.run_id == plan.run_id
    assert hydrated.attempt == plan.attempt
    assert hydrated.resources.excluded_nodes == ("gpu-node-042",)
    assert [w.wrapper_id for w in hydrated.rank_wrappers] == [
        w.wrapper_id for w in plan.rank_wrappers
    ]
    assert hydrated.workload_cmd.argv == plan.workload_cmd.argv


def test_compile_time_conflict_detection_cupti_pmu_ports_capabilities_cycles_budget():
    # 1. CUPTI overlapping rank_scope fails fast
    b1 = ExecutionPlanBuilder(
        campaign_id=CAMPAIGN_ID, run_id="run_c1", backend_family="slurm_pyxis"
    )
    b1.set_workload_cmd(CommandSpec(argv=("python3", "train.py")))
    b1.add_claim(
        ResourceClaim(
            "cupti_profiler", "nsys_profile", "exclusive_per_rank_filter", "node_rank==0"
        )
    )
    b1.add_claim(
        ResourceClaim("cupti_profiler", "pytorch_profiler", "exclusive_per_rank_filter", "all")
    )
    with pytest.raises(PlanValidationError) as exc_info:
        b1.build()
    assert exc_info.value.code == "E_CLAIM_CONFLICT"
    assert "cupti_profiler" in str(exc_info.value)

    # 2. Disjoint CUPTI rank filters PASS!
    assert rank_filters_disjoint("node_rank==0", "node_rank==1") is True
    assert rank_filters_disjoint("rank in 0..3", "rank in 4..7") is True
    assert rank_filters_disjoint("rank==0", "node_rank==1") is False

    b2 = ExecutionPlanBuilder(
        campaign_id=CAMPAIGN_ID, run_id="run_c2", backend_family="slurm_pyxis"
    )
    b2.set_workload_cmd(CommandSpec(argv=("python3", "train.py")))
    b2.add_claim(
        ResourceClaim(
            "cupti_profiler", "nsys_profile", "exclusive_per_rank_filter", "node_rank==0"
        )
    )
    b2.add_claim(
        ResourceClaim(
            "cupti_profiler", "pytorch_profiler", "exclusive_per_rank_filter", "node_rank==1"
        )
    )
    assert b2.build().run_id == "run_c2"

    # 3. CPU PMU counter collision
    b_pmu = ExecutionPlanBuilder(campaign_id=CAMPAIGN_ID, run_id="run_pmu", backend_family="local")
    b_pmu.set_workload_cmd(CommandSpec(argv=("python3", "train.py")))
    b_pmu.add_claim(ResourceClaim("cpu_pmu_counters", "vtune", "exclusive_per_rank_filter", "all"))
    b_pmu.add_claim(
        ResourceClaim("cpu_pmu_counters", "papi", "exclusive_per_rank_filter", "rank==0")
    )
    with pytest.raises(PlanValidationError) as pmu_err:
        b_pmu.build()
    assert pmu_err.value.code == "E_CLAIM_CONFLICT"

    # 4. Sidecar port collision
    b_port = ExecutionPlanBuilder(campaign_id=CAMPAIGN_ID, run_id="run_p", backend_family="local")
    b_port.set_workload_cmd(CommandSpec(argv=("python3", "train.py")))
    b_port.add_node_sidecar(
        NodeSidecarSpec("sc1", "o1", CommandSpec(argv=("sleep", "10")), ports=(4318,))
    )
    b_port.add_node_sidecar(
        NodeSidecarSpec("sc2", "o2", CommandSpec(argv=("sleep", "10")), ports=(4318,))
    )
    with pytest.raises(PlanValidationError) as port_err:
        b_port.build()
    assert port_err.value.code == "E_CLAIM_CONFLICT"
    assert "port:4318" in str(port_err.value)

    # 5. Missing `node_sidecar` backend capability (e.g. pbs / cloud_batch)
    b_cap = ExecutionPlanBuilder(campaign_id=CAMPAIGN_ID, run_id="run_cap", backend_family="pbs")
    b_cap.set_workload_cmd(CommandSpec(argv=("python3", "train.py")))
    b_cap.add_node_sidecar(NodeSidecarSpec("dcgm", "dcgm", CommandSpec(argv=("dcgm-exporter",))))
    with pytest.raises(PlanValidationError) as cap_err:
        b_cap.build()
    assert cap_err.value.code == "E_MISSING_CAPABILITY"
    assert "node_sidecar" in str(cap_err.value)

    # 6. Wrapper must_wrap cycle rejection & priority >= 100 rejection
    w_a = RankWrapperSpec("a", "oa", 40, "prefix_argv", argv_prefix=("a",), must_wrap=("b",))
    w_b = RankWrapperSpec("b", "ob", 50, "prefix_argv", argv_prefix=("b",), must_wrap=("a",))
    with pytest.raises(PlanValidationError) as cyc_err:
        sort_rank_wrappers((w_a, w_b))
    assert cyc_err.value.code == "WRAPPER_ORDER_CYCLE"

    w_bad_prio = RankWrapperSpec("bad", "o", 100, "prefix_argv", argv_prefix=("x",))
    with pytest.raises(PlanValidationError) as prio_err:
        sort_rank_wrappers((w_bad_prio,))
    assert prio_err.value.code == "E_INVALID_WRAPPER_PRIORITY"

    # 7. Walltime vs signal/epilogue budget invariant
    b_wt = ExecutionPlanBuilder(campaign_id=CAMPAIGN_ID, run_id="run_wt", backend_family="local")
    b_wt.set_resources(ResourceSpec(walltime_sec=200))
    b_wt.set_signal_config(SignalConfig(lead_time_sec=300, epilogue_reserve_sec=45))
    b_wt.set_workload_cmd(CommandSpec(argv=("python3", "train.py")))
    with pytest.raises(PlanValidationError) as wt_err:
        b_wt.build()
    assert wt_err.value.code == "E_WALLTIME_SIGNAL_BUDGET"

    # Custom validator check + ModifierIR.conflicts_with + unvalidated conflicts_validated=False
    assert isinstance(ExecutionPlanValidator(), ExecutionPlanValidator)
    b_mod = ExecutionPlanBuilder(campaign_id=CAMPAIGN_ID, run_id="run_mod", backend_family="local")
    b_mod.set_workload_cmd(CommandSpec(argv=("python3", "train.py")))
    b_mod.apply_modifier(ModifierIR(name="mod_a", conflicts_with=("mod_b",)))
    b_mod.apply_modifier(ModifierIR(name="mod_b"))
    with pytest.raises(PlanValidationError) as mod_err:
        b_mod.build()
    assert mod_err.value.code == "E_CLAIM_CONFLICT"
    unvalidated = b_mod.build(validate=False)
    assert unvalidated.to_ir().conflicts_validated is False


def test_same_execution_plan_ir_compiles_to_slurm_flux_local_and_k8s_crds():
    """Compile ONE canonical `ExecutionPlanIR` to Slurm/Pyxis, Flux, Local, and K8s CRDs."""
    plan = _build_canonical_reference_plan("slurm_pyxis")
    plan_ir = plan.to_ir()

    # --- 1. Slurm / Pyxis ---
    slurm_art = SlurmPyxisCompiler().compile(plan_ir)
    assert slurm_art.format == "bash"
    s = slurm_art.content
    assert "#SBATCH --job-name=ramble-run_llm_7b_lr3e4-a2" in s
    assert "#SBATCH --exclude=gpu-node-042" in s
    assert "#SBATCH --signal=B:USR1@300" in s
    assert "--container-image=" in s
    assert "--container-mounts=" in s
    assert "scancel --signal=USR1 --full" in s
    assert "--event ATTEMPT_FINISHED" in s
    assert "RUN_COMPLETED" not in s
    assert "RUN_FAILED" not in s
    assert "trap 'ramble_on_signal USR1' USR1" in s
    assert "nsys profile" in s
    assert "torchrun" in s
    # Validate bash syntax with `bash -n`
    proc_s = subprocess.run(["bash", "-n"], input=s, text=True, capture_output=True, check=False)
    assert proc_s.returncode == 0, proc_s.stderr

    # Plain SlurmCompiler (Apptainer mode) also works on same IR
    slurm_plain = SlurmCompiler(prefer_pyxis=False).compile(plan_ir)
    assert "#SBATCH --exclude=gpu-node-042" in slurm_plain.content

    # --- 2. Flux (batch script + native RFC 14 Jobspec JSON) ---
    flux_art = FluxCompiler().compile(plan_ir)
    f = flux_art.content
    assert "#flux: -N 4" in f
    assert "#flux: -g 8" in f
    assert 'system.constraints=\'{"not":[{"properties":["host=gpu-node-042"]}]}\'' in f
    assert "flux submit" in f
    assert "flux cancel" in f
    assert "--event ATTEMPT_FINISHED" in f
    proc_f = subprocess.run(["bash", "-n"], input=f, text=True, capture_output=True, check=False)
    assert proc_f.returncode == 0, proc_f.stderr

    assert flux_art.structured is not None
    assert flux_art.structured["version"] == 1
    assert flux_art.structured["attributes"]["system"]["constraints"] == {
        "not": [{"properties": ["host=gpu-node-042"]}]
    }
    assert (
        json.loads(flux_art.extra_files["jobspec.json"])["attributes"]["user"]["ramble_attempt"]
        == 2
    )

    # --- 3. Local POSIX shell ---
    local_art = LocalCompiler().compile(plan_ir)
    assert "#!/usr/bin/env bash" in local_art.content
    assert "--event ATTEMPT_FINISHED" in local_art.content
    assert "SIDECAR_PIDS" in local_art.content
    proc_l = subprocess.run(
        ["bash", "-n"], input=local_art.content, text=True, capture_output=True, check=False
    )
    assert proc_l.returncode == 0, proc_l.stderr

    # --- 4. Kubernetes: JobSet, PyTorchJob, MPIJob ---
    jobset_art = KubernetesJobSetCompiler().compile(
        plan_ir, k8s_advisory_node_taint=True, advisory_fault_class="GPU_XID"
    )
    assert jobset_art.format == "yaml"
    js = jobset_art.structured
    assert js is not None
    assert js["apiVersion"] == "jobset.x-k8s.io/v1alpha2"
    assert js["kind"] == "JobSet"
    assert js["metadata"]["labels"]["kueue.x-k8s.io/queue-name"] == "h100-team-queue"
    assert js["spec"]["suspend"] is True
    assert js["spec"]["failurePolicy"]["maxRestarts"] == 0
    pod_spec = js["spec"]["replicatedJobs"][0]["template"]["spec"]["template"]["spec"]
    # Bad-node anti-affinity
    match_exprs = pod_spec["affinity"]["nodeAffinity"][
        "requiredDuringSchedulingIgnoredDuringExecution"
    ]["nodeSelectorTerms"][0]["matchExpressions"]
    assert match_exprs[0]["operator"] == "NotIn"
    assert match_exprs[0]["values"] == ["gpu-node-042"]
    # InitContainers = 1 POSIX allocation-setup + 2 native sidecars (restartPolicy: Always)
    init_c = pod_spec["initContainers"]
    assert init_c[0]["name"] == "allocation-setup"
    assert init_c[0]["command"] == ["/bin/sh", "-eu", "-c"]
    # Consistent runtime zipapp invocation across allocation-setup and workload epilogue
    assert "/opt/ramble/runtime/ramble-runtime.pyz" in init_c[0]["args"][0]
    assert "-m ramble_runtime" not in init_c[0]["args"][0]
    native_sidecars = [c for c in init_c if c.get("restartPolicy") == "Always"]
    assert len(native_sidecars) == 2
    # Main container: preStop + inner exit trap + custom plan.epilogue steps + secretKeyRef
    main_c = pod_spec["containers"][0]
    assert "preStop" in main_c["lifecycle"]
    assert "ATTEMPT_FINISHED" in main_c["args"][0]
    assert "custom-epilogue-head-ok" in main_c["args"][0]
    assert "custom-epilogue-node-ok" in main_c["args"][0]
    assert main_c["args"][0].index("custom-epilogue-head-ok") < main_c["args"][0].index(
        "custom-epilogue-node-ok"
    )
    wandb_env = next(e for e in main_c["env"] if e["name"] == "WANDB_API_KEY")
    assert "secretKeyRef" in wandb_env["valueFrom"]
    assert "super-secret-token" not in jobset_art.content
    # Advisory node taint emitted ONLY when opt-in k8s_advisory_node_taint=True
    assert "advisory_node_patches.yaml" in jobset_art.extra_files
    assert "ramble.hpsf.io/hw-fault" in jobset_art.extra_files["advisory_node_patches.yaml"]

    # Default K8s compile has NO advisory taint patches
    jobset_default = KubernetesCompiler().compile(plan_ir)
    assert "advisory_node_patches.yaml" not in jobset_default.extra_files

    # PyTorchJob CRD
    pt_art = KubernetesPyTorchJobCompiler().compile(plan_ir)
    assert pt_art.structured is not None
    assert pt_art.structured["kind"] == "PyTorchJob"
    assert pt_art.structured["apiVersion"] == "kubeflow.org/v1"
    assert pt_art.structured["spec"]["pytorchReplicaSpecs"]["Master"]["replicas"] == 1
    assert pt_art.structured["spec"]["pytorchReplicaSpecs"]["Worker"]["replicas"] == 3

    # MPIJob CRD
    mpi_art = KubernetesMPIJobCompiler().compile(plan_ir)
    assert mpi_art.structured is not None
    assert mpi_art.structured["kind"] == "MPIJob"
    assert mpi_art.structured["apiVersion"] == "kubeflow.org/v2beta1"
    assert mpi_art.structured["spec"]["mpiReplicaSpecs"]["Launcher"]["replicas"] == 1
    assert mpi_art.structured["spec"]["mpiReplicaSpecs"]["Worker"]["replicas"] == 4

    # Verify all rendered K8s YAML manifests parse cleanly & preserve string types (ruamel.yaml)
    import ruamel.yaml as ryaml

    for k8s_art in (jobset_art, pt_art, mpi_art):
        parsed = ryaml.safe_load(k8s_art.content)
        assert parsed == k8s_art.structured
    patch_docs = list(ryaml.safe_load_all(jobset_art.extra_files["advisory_node_patches.yaml"]))
    assert len(patch_docs) == 1
    assert patch_docs[0]["metadata"]["name"] == "gpu-node-042"

    # --- 5. CloudBatchCompiler compiles same ExecutionPlanIR to valid JSON ---
    cb_art = CloudBatchCompiler().compile(plan_ir)
    assert cb_art.format == "json"
    cb_parsed = json.loads(cb_art.content)
    assert cb_parsed["allocationPolicy"]["excludedHosts"] == ["gpu-node-042"]
    assert "custom-epilogue-head-ok" in cb_art.content


def test_set_default_posix_env_op_is_injection_safe():
    """`set_default` quotes shell metacharacters so hostile values never execute or break POSIX."""
    from ramble.execution.compilers.base import render_env_op_posix

    hostile = 'val"$(echo PWNED)`echo PWNED`}'
    stmt = render_env_op_posix(EnvVarOp(name="SAFE_DEFAULT", op="set_default", value=hostile))
    # Unset -> gets exact literal hostile string without expansion
    proc_unset = subprocess.run(
        ["/bin/sh", "-eu", "-c", f'{stmt}\nprintf "%s" "$SAFE_DEFAULT"'],
        env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_unset.returncode == 0, proc_unset.stderr
    assert proc_unset.stdout == hostile

    # Already set -> existing value is preserved
    proc_set = subprocess.run(
        ["/bin/sh", "-eu", "-c", f'{stmt}\nprintf "%s" "$SAFE_DEFAULT"'],
        env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "SAFE_DEFAULT": "keep_me"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_set.returncode == 0, proc_set.stderr
    assert proc_set.stdout == "keep_me"


def test_local_compiler_end_to_end_execution_with_sidecar_and_epilogue(tmp_path: Path):
    """Execute a `LocalCompiler` script end-to-end and verify events + sidecar teardown."""
    pyz_path = build_runtime_pyz(tmp_path / "ramble-runtime.pyz")
    state_dir = tmp_path / "state"
    marker_file = tmp_path / "workload_ran.txt"
    ready_file = tmp_path / "sidecar.ready"

    builder = ExecutionPlanBuilder(
        campaign_id=CAMPAIGN_ID,
        run_id="run_local_e2e",
        attempt=1,
        env_hash=ENV_HASH,
        state_store_uri=f"file://{state_dir}",
        backend_family="local",
    )
    builder.set_resources(ResourceSpec(walltime_sec=600))
    builder.set_signal_config(SignalConfig(lead_time_sec=60, epilogue_reserve_sec=10))
    builder.add_allocation_setup(
        AllocationSetupStep(
            step_id="init_dir",
            owner="test",
            priority=10,
            command=CommandSpec(argv=("mkdir", "-p", str(tmp_path / "work"))),
        )
    )
    sidecar_py = (
        f"import pathlib, time; pathlib.Path({str(ready_file)!r}).write_text('ok'); "
        "time.sleep(30)"
    )
    builder.add_node_sidecar(
        NodeSidecarSpec(
            sidecar_id="mock_sidecar",
            owner="test",
            command=CommandSpec(argv=(sys.executable, "-c", sidecar_py)),
            readiness_probe=ReadinessProbe(
                kind="file_exists", target=str(ready_file), timeout_sec=10
            ),
        )
    )
    builder.add_rank_wrapper(
        RankWrapperSpec(
            wrapper_id="set_tag",
            owner="test",
            priority=20,
            mode="env_inject",
            env=(EnvVarOp(name="RAMBLE_TEST_WRAPPER", op="set", value="wrapped_ok"),),
        )
    )
    workload_py = (
        f"import os, pathlib; pathlib.Path({str(marker_file)!r})"
        ".write_text(os.environ['RAMBLE_TEST_WRAPPER'])"
    )
    builder.set_workload_cmd(CommandSpec(argv=(sys.executable, "-c", workload_py)))
    builder.ensure_attempt_finished_epilogue()
    plan = builder.build()

    compiled = LocalCompiler().compile(
        plan,
        python_bin=sys.executable,
        runtime_pyz=str(pyz_path),
        checkpoint_dir=str(tmp_path / "ckpts"),
    )
    script_path = tmp_path / compiled.filename
    script_path.write_text(compiled.content, encoding="utf-8")
    os.chmod(script_path, 0o755)

    proc = subprocess.run(
        ["/usr/bin/env", "bash", str(script_path)],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert marker_file.read_text(encoding="utf-8") == "wrapped_ok"

    journal = state_dir / "campaigns" / CAMPAIGN_ID / "events" / "run_local_e2e" / "1.jsonl"
    assert journal.is_file()
    events = [
        json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines() if line
    ]
    types = [e["event_type"] for e in events]
    assert "RUN_STARTED" in types
    assert "ATTEMPT_FINISHED" in types
    finished = next(e for e in events if e["event_type"] == "ATTEMPT_FINISHED")
    assert finished["payload"]["exit_code"] == 0
