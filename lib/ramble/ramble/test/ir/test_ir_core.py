# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Core unit tests for Ramble 2.0 Canonical IR (`ramble.ir`).

Covers ADR-15 stdlib-only isolation (`python -I -S`), immutability, all 12 canonical
IR types, canonical JCS serialization, deterministic hashing (secret redaction,
ephemeral mount filtering, domain separation), pure-Python validation, Draft 2020-12
jsonschema cross-validation, and SemVer schema evolution/migration.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import jsonschema
import pytest

import ramble.ir as ir
from ramble.ir import (
    CAMPAIGN_ID_RE,
    ENV_HASH_RE,
    IR_SCHEMA_VERSION,
    RUN_ID_RE,
    SCHEMA_PATH,
    ULID_RE,
    UPCASTERS,
    UUIDV7_RE,
    ArtifactRefIR,
    ArtifactRole,
    AssertionIR,
    AssertionKind,
    AssertionScope,
    AssertionSeverity,
    BaselineSourceKind,
    CampaignIR,
    CampaignMode,
    CheckpointContractIR,
    DependencyEdgeIR,
    DispatchMode,
    EnvironmentStackIR,
    ExecutableIR,
    ExecutionPlanIR,
    ExperimentIR,
    FaultClass,
    FrozenMap,
    HardwareTopologyIR,
    IRMigrationError,
    IRValidationError,
    LayerIR,
    LayerKind,
    MaterializationMode,
    MetricExtractorIR,
    ModifierIR,
    MountSpecIR,
    OuterLauncherIR,
    PolicySpecIR,
    ProvenanceBundleIR,
    RankWrapperIR,
    ResourceRequestIR,
    RetentionPolicyIR,
    RetentionPolicyKind,
    RetryPolicyIR,
    RunStatus,
    ScopeCommandIR,
    SidecarSpecIR,
    StatTestKind,
    StorageMode,
    SystemProfileIR,
    V1CompatMetadataIR,
    ValidationMode,
    WorkloadIR,
    canonical_dumps,
    canonical_json_bytes,
    compute_env_hash,
    compute_experiment_spec_hash,
    compute_ir_hash,
    compute_plan_hash,
    derive_static_run_id,
    dump_ir,
    dumps_ir,
    generate_dynamic_run_id,
    generate_ulid,
    generate_uuidv7,
    load_ir,
    loads_ir,
    migrate_ir_dict,
    register_upcaster,
    validate_campaign,
    validate_experiment,
    validate_ir,
)


def _build_sample_stack(
    *,
    stack_id: str = "lammps-cuda",
    extra_mounts: tuple[MountSpecIR, ...] = (),
    extra_env: dict[str, str] | None = None,
    shuffle_layers: bool = False,
) -> EnvironmentStackIR:
    spack_layer = LayerIR(
        name="spack",
        kind=LayerKind.SPACK,
        namespace="spack",
        order_index=0,
        spec={"packages": {"lammps": {"pkg_spec": "lammps@20240829 +cuda"}}},
        mounts=(MountSpecIR(source="/opt/spack", target="/opt/spack", read_only=True),)
        + extra_mounts,
        env_vars={"SPACK_ROOT": "/opt/spack", **(extra_env or {})},
        launcher_flags=("--export=ALL",),
        toolchain_paths={"cc": "/opt/spack/bin/gcc"},
        lock_digest="sha256:" + "a" * 64,
        lock_artifact_id="art-spack-lock",
    )
    uv_layer = LayerIR(
        name="uv",
        kind=LayerKind.PYTHON_UV,
        namespace="python",
        order_index=1,
        spec={"uv_lock": "./uv.lock", "system_site_packages": True},
        env_vars={"VIRTUAL_ENV": "/opt/venv"},
        lock_digest="sha256:" + "b" * 64,
    )
    layers = (uv_layer, spack_layer) if shuffle_layers else (spack_layer, uv_layer)
    placeholder = EnvironmentStackIR(
        stack_id=stack_id,
        layers=layers,
        env_hash="sha256:" + "0" * 64,
        target_arch="x86_64",
        target_os="linux",
        locked=True,
        preset="spack-uv",
        pairwise_rules=("spack_python_abi_isolation",),
        lock_artifacts=(
            ArtifactRefIR(
                artifact_id="art-spack-lock",
                role=ArtifactRole.LOCKFILE,
                storage_mode=StorageMode.CAS,
                uri="cas://sha256/" + "a" * 64,
                sha256_or_fingerprint="sha256:" + "a" * 64,
                size_bytes=4096,
            ),
        ),
    )
    return dataclasses.replace(placeholder, env_hash=compute_env_hash(placeholder))


def _build_sample_campaign(
    *,
    campaign_id: str | None = None,
    mode: CampaignMode = CampaignMode.DAG,
) -> CampaignIR:
    cid = campaign_id or generate_uuidv7()
    stack = _build_sample_stack()
    system = SystemProfileIR(
        name="slurm_h100",
        workflow_manager="slurm",
        dispatch_mode=DispatchMode.DIRECT_PUSH,
        platform="frontier_like",
        hardware=HardwareTopologyIR(
            arch="x86_64",
            os_family="linux",
            total_nodes=128,
            cpu_model="EPYC 9654",
            cores_per_node=96,
            memory_gb_per_node=512.0,
            gpu_vendor="nvidia",
            gpu_model="H100-SXM5-80GB",
            gpus_per_node=8,
            peak_tflops={"bf16": 989.0, "fp64": 34.0},
            interconnect="infiniband_ndr",
            driver_version="550.54.15",
            firmware_info={"nic": "28.40.1000"},
        ),
        scheduler_config={"partition": "gpu_h100", "qos": "normal"},
        scratch_root="$SLURM_TMPDIR",
        air_gapped=False,
        can_submit_from_compute=True,
        extra_capabilities=("rdma",),
        variables={"partition": "gpu_h100"},
    )
    input_art = ArtifactRefIR(
        artifact_id="input-hjc-001",
        role=ArtifactRole.INPUT,
        storage_mode=StorageMode.REFERENCE,
        uri="https://example.org/hjc.tar.gz",
        sha256_or_fingerprint="sha256:" + "c" * 64,
        size_bytes=102400,
        croissant_uri="https://example.org/hjc.croissant.json",
        retention_policy=RetentionPolicyIR(
            keep_latest=3,
            keep_best_k=2,
            metric_name="val/loss",
            metric_mode="min",
            prune_on_success=False,
            min_age_sec=60.0,
            protect_dag_referenced=True,
            managed_root_prefixes=("/scratch/ramble",),
        ),
        media_type="application/gzip",
        metadata={"expand": True},
    )
    caliper_mod = ModifierIR(
        name="caliper",
        mode="cuda",
        priority=50,
        params={"profile_format": "cali"},
        claims=("cupti_profiler",),
        requires=("gpu",),
        conflicts_with=("nsys",),
        on_executables=("*",),
        env_vars={"CALI_CONFIG": "runtime-report,cuda,mpi"},
        package_specs={"caliper": {"pkg_spec": "caliper@2.11.0 +cuda"}},
        metric_extractors=(
            MetricExtractorIR(
                name="caliper_total_time",
                source="profiler",
                context="hw",
                unit="s",
                higher_is_better=False,
            ),
        ),
        source_ref="repo:builtin/modifiers/caliper",
    )
    workload = WorkloadIR(
        name="hjc",
        application="lammps",
        authoring_tier=2,
        executables=(
            ExecutableIR(
                name="execute",
                shell_template="lmp -k on g 1 -sf kk -in in.hjc",
                use_mpi=True,
                redirect="{log_file}",
                output_capture="redirect",
                env_vars={"OMP_NUM_THREADS": "1"},
            ),
        ),
        inputs=(input_art,),
        variables={"timesteps": 2000},
        env_vars={"LAMMPS_POTENTIALS": "/opt/potentials"},
        metric_extractors=(
            MetricExtractorIR(
                name="timesteps_per_sec",
                source="regex",
                context="fom",
                pattern=r"Performance:.*?(?P<val>[0-9.]+)\s+timesteps/s",
                group_name="val",
                unit="timesteps/s",
                log_file="{log_file}",
                fom_type="THROUGHPUT",
                higher_is_better=True,
            ),
        ),
        tags=("molecular-dynamics", "gpu"),
        source_ref="repo:builtin/applications/lammps",
    )
    retry_policy = RetryPolicyIR(
        max_attempts=3,
        walltime_chaining=True,
        max_walltime_chains=5,
        checkpoint_contract=CheckpointContractIR(
            checkpoint_dir_var="RAMBLE_CHECKPOINT_DIR",
            attempt_var="RAMBLE_ATTEMPT",
            preempt_signal="USR1",
            grace_period_sec=180,
            resume_arg_template="--resume={checkpoint_dir}/latest.pt",
        ),
    )
    run_id_1 = derive_static_run_id(cid, "lammps.hjc.n1", 0)
    run_id_2 = derive_static_run_id(cid, "lammps.hjc.n2", 0)

    plan_1 = ExecutionPlanIR(
        run_id=run_id_1,
        attempt=1,
        outer_launcher=OuterLauncherIR(
            backend="slurm",
            scheduler_directives={"partition": "gpu_h100", "nodes": 1},
            launcher_binary="srun",
            launcher_flags=("--mpi=pmix",),
            mounts=(MountSpecIR(source="/data", target="/data", read_only=True),),
        ),
        allocation_setup=(
            ScopeCommandIR(
                name="stage_data",
                owner="runtime",
                priority=20,
                argv=("cp", "-r", "/data/in.hjc", "."),
                run_on="head_node",
            ),
        ),
        node_sidecars=(
            SidecarSpecIR(
                name="dcgm",
                owner="dcgm_telemetry",
                argv=("dcgm-exporter", "--port", "9400"),
                shutdown_signal="SIGTERM",
                shutdown_grace_sec=10,
            ),
        ),
        rank_wrappers=(
            RankWrapperIR(
                name="caliper_wrap",
                owner="caliper",
                priority=50,
                prefix_argv=("cali-wrap",),
            ),
            RankWrapperIR(
                name="env_activate",
                owner="spack",
                priority=10,
                prefix_argv=("spack-env-exec",),
            ),
        ),
        epilogue=(
            ScopeCommandIR(
                name="flush_logs",
                owner="runtime",
                priority=90,
                shell="sync",
                ignore_errors=True,
            ),
        ),
        env_vars={"RAMBLE_RUN_ID": run_id_1},
        working_dir="experiments/lammps/hjc/n1",
        signal_forwarding={"signal": "USR1", "grace_sec": 180},
        declared_claims=("cupti_profiler",),
        conflicts_validated=True,
    )
    plan_1 = dataclasses.replace(plan_1, plan_hash=compute_plan_hash(plan_1))

    assertions = (
        AssertionIR(
            name="loop_time_present",
            kind=AssertionKind.STRING,
            scope=AssertionScope.RUN,
            severity=AssertionSeverity.FAIL,
            match_regex="Loop time of",
            file_path="{log_file}",
        ),
        AssertionIR(
            name="perf_vs_v1_db",
            kind=AssertionKind.BASELINE_COMPARE,
            scope=AssertionScope.RUN,
            severity=AssertionSeverity.WARN,
            target_metric="timesteps_per_sec",
            baseline_source=BaselineSourceKind.V1_RESULTS_DB,
            baseline_ref="SELECT * FROM results WHERE app='lammps'",
            stat_test=StatTestKind.BOOTSTRAP_CI,
            alpha=0.05,
            min_samples=3,
            pct_tolerance=5.0,
            direction="higher_is_better",
        ),
    )

    exp_1 = ExperimentIR(
        campaign_id=cid,
        run_id=run_id_1,
        name="lammps.hjc.n1",
        workload=workload,
        system=system,
        environment=stack,
        env_hash=stack.env_hash,
        resources=ResourceRequestIR(
            nodes=1,
            ranks_per_node=8,
            total_ranks=8,
            cpus_per_rank=1,
            gpus_per_node=8,
            gpu_type="H100",
            memory_gb_per_node=512.0,
            walltime_sec=3600,
            partition_or_queue="gpu_h100",
        ),
        params={"n_nodes": 1, "timesteps": 2000},
        modifiers=(caliper_mod,),
        assertions=assertions,
        retry_policy=retry_policy,
        execution_plan=plan_1,
        stage_name="stage_1",
        repeat_index=0,
        tags={"suite": "benchpark"},
        v1_compat=V1CompatMetadataIR(
            source_format="v1_ramble_yaml",
            experiment_fqn="lammps.hjc.n1",
            workspace_relative_dir="experiments/lammps/hjc/n1",
            v1_upload_config={"type": "PrintOnly"},
            benchpark_metadata={"benchmark": "lammps"},
        ),
        extensions={"gov.llnl.benchpark": {"benchmark_family": "lammps-scaling"}},
    )
    exp_1 = dataclasses.replace(exp_1, experiment_spec_hash=compute_experiment_spec_hash(exp_1))

    exp_2 = ExperimentIR(
        campaign_id=cid,
        run_id=run_id_2,
        name="lammps.hjc.n2",
        workload=workload,
        system=system,
        environment=stack,
        env_hash=stack.env_hash,
        resources=ResourceRequestIR(
            nodes=2,
            ranks_per_node=8,
            total_ranks=16,
            gpus_per_node=8,
            walltime_sec=3600,
        ),
        params={"n_nodes": 2, "timesteps": 2000},
        modifiers=(caliper_mod,),
        assertions=assertions,
        retry_policy=retry_policy,
        parent_run_id=run_id_1,
        stage_name="stage_2",
    )
    exp_2 = dataclasses.replace(exp_2, experiment_spec_hash=compute_experiment_spec_hash(exp_2))

    prov = ProvenanceBundleIR(
        campaign_id=cid,
        git_repo_url="https://github.com/GoogleCloudPlatform/ramble",
        git_commit_sha="95a1cfeb1cb2a35be5aa35978858f2f618ce4ea7",
        git_dirty=False,
        ramble_version="2.0.0",
        created_at_utc="2026-11-19T17:00:00Z",
    )

    policy = (
        PolicySpecIR(
            driver="optuna",
            max_trials=10,
            max_concurrency=2,
            objective_metric="timesteps_per_sec",
            objective_direction="maximize",
            search_space={"timesteps": {"type": "int", "low": 500, "high": 4000}},
        )
        if mode == CampaignMode.POLICY
        else None
    )

    camp = CampaignIR(
        campaign_id=cid,
        name="lammps_hjc_scaling",
        mode=mode,
        state_store_uri="file:///tmp/ws/.ramble/state",
        materialize=MaterializationMode.EAGER,
        systems={system.name: system},
        shared_environments={stack.stack_id: stack},
        shared_inputs=(input_art,),
        experiments=(exp_1, exp_2),
        dependency_edges=(
            DependencyEdgeIR(
                upstream_run_id=run_id_1,
                downstream_run_id=run_id_2,
                condition="on_success",
                artifact_bindings={"restart": "checkpoint"},
                variable_bindings={"prev_steps": "timesteps"},
                v1_chain_order="after_parent",
            ),
        ),
        policy=policy,
        campaign_assertions=(
            AssertionIR(
                name="scaling_efficiency_gate",
                kind=AssertionKind.CAMPAIGN_INVARIANT,
                scope=AssertionScope.CAMPAIGN,
                severity=AssertionSeverity.FAIL,
                invariant_expr="scaling_efficiency >= 0.80",
            ),
        ),
        default_retry_policy=retry_policy,
        global_modifiers=(caliper_mod,),
        provenance=prov,
        created_at_utc="2026-11-19T17:00:00Z",
        tags={"env": "ci"},
        v1_compat=V1CompatMetadataIR(
            source_format="v1_ramble_yaml",
            v1_upload_config={"type": "BigQuery", "uri": "proj.dataset.results"},
        ),
        extensions={"gov.llnl.benchpark": {"system": "slurm_h100"}},
    )
    return dataclasses.replace(camp, ir_hash=compute_ir_hash(camp))


def test_enum_cardinalities_and_canonical_values():
    assert IR_SCHEMA_VERSION == "2.0.0"
    assert len(RunStatus) == 13
    assert len(FaultClass) == 8
    assert len(ArtifactRole) == 11
    assert len(StorageMode) == 2
    assert len(RetentionPolicyKind) == 4
    assert len(CampaignMode) == 3
    assert len(MaterializationMode) == 3
    assert len(DispatchMode) == 2
    assert len(LayerKind) == 10
    assert len(AssertionKind) == 6
    assert len(AssertionScope) == 2
    assert len(AssertionSeverity) == 3
    assert len(StatTestKind) == 6
    assert len(BaselineSourceKind) == 4
    assert BaselineSourceKind.V1_RESULTS_DB.value == "v1_results_db"
    assert str(RunStatus.SUCCEEDED) == "SUCCEEDED"
    assert RunStatus.WALLTIME_LIMIT == "WALLTIME_LIMIT"


def test_ids_and_determinism():
    u1 = generate_uuidv7(timestamp_ms=1_700_000_000_000)
    u2 = generate_uuidv7(timestamp_ms=1_700_000_000_001)
    assert UUIDV7_RE.match(u1)
    assert CAMPAIGN_ID_RE.match(u1)
    assert u1 < u2

    ulid1 = generate_ulid(timestamp_ms=1_700_000_000_000)
    ulid2 = generate_ulid(timestamp_ms=1_700_000_000_001)
    assert ULID_RE.match(ulid1)
    assert CAMPAIGN_ID_RE.match(ulid1)
    assert ulid1 < ulid2

    # Readable deterministic static run_id format: <slug>[-r<N>]-<8hex>
    r1 = derive_static_run_id(u1, "lammps.hjc.n1", 0)
    r1_again = derive_static_run_id(u1, "lammps.hjc.n1", 0)
    r1_other_camp = derive_static_run_id(u2, "lammps.hjc.n1", 0)
    r1_rep1 = derive_static_run_id(u1, "lammps.hjc.n1", 1)
    assert r1 == r1_again
    assert r1 != r1_other_camp
    assert r1 != r1_rep1
    assert RUN_ID_RE.match(r1)
    assert re.fullmatch(r"lammps\.hjc\.n1-[0-9a-f]{8}", r1)
    assert re.fullmatch(r"lammps\.hjc\.n1-r1-[0-9a-f]{8}", r1_rep1)

    # Gromacs & inline readable slugs
    grom = derive_static_run_id(u1, "gromacs.water_bare.generated", 0)
    assert re.fullmatch(r"gromacs\.water_bare\.generated-[0-9a-f]{8}", grom)
    inl = derive_static_run_id(u1, "inline.echo.lr_1e-4", 0)
    assert re.fullmatch(r"inline\.echo\.lr_1e-4-[0-9a-f]{8}", inl)

    # v1 repeats already carry .<N> suffix in FQN -> do NOT duplicate -r<N>
    v1_rep = derive_static_run_id(u1, "lammps.hjc.scale_n2_medium.1", 1)
    assert re.fullmatch(r"lammps\.hjc\.scale_n2_medium\.1-[0-9a-f]{8}", v1_rep)
    # .11 does NOT match repeat_index=1 -> still appends -r1
    non_dup = derive_static_run_id(u1, "lammps.hjc.exp.11", 1)
    assert re.fullmatch(r"lammps\.hjc\.exp\.11-r1-[0-9a-f]{8}", non_dup)

    # Special-character sanitization & empty/punctuation-only fallback
    dirty = derive_static_run_id(u1, "  my app / run:1 (gpu) @node!  ", 0)
    assert re.fullmatch(r"my_app_run_1_gpu_node-[0-9a-f]{8}", dirty)
    assert RUN_ID_RE.match(dirty)
    punct = derive_static_run_id(u1, "///:::---...", 0)
    assert re.fullmatch(r"exp-[0-9a-f]{8}", punct)
    assert RUN_ID_RE.match(punct)
    empty = derive_static_run_id(u1, "", 2)
    assert re.fullmatch(r"exp-r2-[0-9a-f]{8}", empty)
    assert RUN_ID_RE.match(empty)

    # Long FQN truncation <= 120 chars (<= 128-char RUN_ID_RE), distinct hashes on shared prefix
    long_a = "gromacs.water_bare." + ("x" * 150) + "_alpha"
    long_b = "gromacs.water_bare." + ("x" * 150) + "_beta"
    rid_a = derive_static_run_id(u1, long_a, 0)
    rid_b = derive_static_run_id(u1, long_b, 0)
    assert len(rid_a) <= 120 and len(rid_b) <= 120
    assert rid_a != rid_b
    assert RUN_ID_RE.match(rid_a) and RUN_ID_RE.match(rid_b)
    # Long FQN with repeat preserves -r2 when .2 would be truncated off
    long_rep = ("a" * 150) + ".2"
    rid_long_rep = derive_static_run_id(u1, long_rep, 2)
    assert len(rid_long_rep) <= 120
    assert re.search(r"-r2-[0-9a-f]{8}$", rid_long_rep)
    assert RUN_ID_RE.match(rid_long_rep)

    # Dynamic run_id: backward-compatible default + readable name + trial_index + uniqueness
    dyn_default = generate_dynamic_run_id()
    assert RUN_ID_RE.match(dyn_default)
    assert re.fullmatch(r"run-[0-9a-f]{8}", dyn_default)

    dyn_named = generate_dynamic_run_id("train_surrogate", trial_index=3)
    assert RUN_ID_RE.match(dyn_named)
    assert re.fullmatch(r"train_surrogate-t0003-[0-9a-f]{8}", dyn_named)

    dyn_sanitized = generate_dynamic_run_id("stage/1: eval (gpu)", trial_index=0)
    assert RUN_ID_RE.match(dyn_sanitized)
    assert re.fullmatch(r"stage_1_eval_gpu-t0000-[0-9a-f]{8}", dyn_sanitized)

    dyn_punct = generate_dynamic_run_id("///:::", trial_index=7)
    assert RUN_ID_RE.match(dyn_punct)
    assert re.fullmatch(r"run-t0007-[0-9a-f]{8}", dyn_punct)

    dyn_long = generate_dynamic_run_id("n" * 150, trial_index=42)
    assert len(dyn_long) <= 120
    assert RUN_ID_RE.match(dyn_long)
    assert re.fullmatch(r"n{80}-t0042-[0-9a-f]{8}", dyn_long)

    with pytest.raises(ValueError, match="trial_index"):
        generate_dynamic_run_id("train", trial_index=-1)

    burst = {generate_dynamic_run_id("train_surrogate", trial_index=1) for _ in range(50)}
    assert len(burst) == 50


def test_immutability_and_hashability():
    camp = _build_sample_campaign()
    # Dataclasses are frozen + slotted + hashable
    assert isinstance(hash(camp), int)
    assert isinstance(hash(camp.experiments[0]), int)
    assert isinstance(hash(camp.experiments[0].environment), int)
    assert not hasattr(camp, "__dict__")

    with pytest.raises(dataclasses.FrozenInstanceError):
        camp.name = "mutated"  # type: ignore[misc]

    with pytest.raises(TypeError):
        camp.tags["new"] = "val"  # type: ignore[index]

    with pytest.raises(TypeError):
        camp.experiments[0].params["n_nodes"] = 99  # type: ignore[index]

    fm = FrozenMap({"b": [1, {"z": -0.0, "a": 2}], "a": 1})
    assert list(fm.keys()) == ["a", "b"]
    assert isinstance(fm["b"], tuple)
    assert isinstance(fm["b"][1], FrozenMap)
    assert fm["b"][1]["z"] == 0.0
    assert isinstance(hash(fm), int)
    with pytest.raises(TypeError):
        fm._data = {}  # type: ignore[misc]


def test_canonical_dumps_jcs_semantics():
    # UTF-16BE key sorting: U+E000 sorts AFTER U+10000 in UTF-16BE (0xE000 > 0xD800)
    # whereas in Unicode code point order U+E000 < U+10000.
    payload = {"\ue000": 1, "\U00010000": 2, "b": -0.0, "a": "e\u0301"}
    dumped = canonical_dumps(payload)
    # 'a' < 'b' < U+10000 (0xD800 0xDC00) < U+E000 (0xE000)
    assert dumped == '{"a":"\u00e9","b":0.0,"\U00010000":2,"\ue000":1}'
    assert canonical_json_bytes(payload) == dumped.encode("utf-8")

    with pytest.raises(ValueError, match="non-finite"):
        canonical_dumps({"x": float("nan")})
    with pytest.raises(ValueError, match="non-finite"):
        canonical_dumps({"x": float("inf")})


def test_compute_env_hash_domain_redaction_and_ephemeral_mounts():
    base_stack = _build_sample_stack(
        extra_env={"HF_TOKEN": "secret-token-A", "CUDA_VISIBLE_DEVICES": "0"}
    )
    rotated_secret_stack = _build_sample_stack(
        extra_env={"HF_TOKEN": "secret-token-B", "CUDA_VISIBLE_DEVICES": "0"}
    )
    assert base_stack.env_hash == rotated_secret_stack.env_hash
    assert ENV_HASH_RE.match(base_stack.env_hash)

    # Ephemeral mounts are excluded from env_hash
    ephemeral_stack = _build_sample_stack(
        extra_env={"HF_TOKEN": "secret-token-A", "CUDA_VISIBLE_DEVICES": "0"},
        extra_mounts=(
            MountSpecIR(source="tmpfs", target="/var/cache", kind="tmpfs"),
            MountSpecIR(source="/local/scratch", target="/tmp/run1", kind="bind"),
            MountSpecIR(source="/local/scratch", target="$SLURM_TMPDIR/work", kind="bind"),
            MountSpecIR(source="/local/scratch", target="/ramble_scratch/x", kind="bind"),
        ),
    )
    assert ephemeral_stack.env_hash == base_stack.env_hash

    # Persistent bind mount DOES change env_hash
    persistent_stack = _build_sample_stack(
        extra_env={"HF_TOKEN": "secret-token-A", "CUDA_VISIBLE_DEVICES": "0"},
        extra_mounts=(MountSpecIR(source="/opt/extra", target="/opt/extra", read_only=True),),
    )
    assert persistent_stack.env_hash != base_stack.env_hash

    # Different stack_id does not change env_hash
    renamed_stack = _build_sample_stack(
        stack_id="renamed-stack-id",
        extra_env={"HF_TOKEN": "secret-token-A", "CUDA_VISIBLE_DEVICES": "0"},
    )
    assert renamed_stack.env_hash == base_stack.env_hash

    # Shuffled layer order (sorted by order_index) yields identical env_hash
    shuffled_stack = _build_sample_stack(
        extra_env={"HF_TOKEN": "secret-token-A", "CUDA_VISIBLE_DEVICES": "0"},
        shuffle_layers=True,
    )
    assert shuffled_stack.env_hash == base_stack.env_hash

    # Verify exact domain separation tag b"ramble:env:v2\n"
    manual_projection = {
        "schema_major": "2",
        "target_arch": base_stack.target_arch,
        "target_os": base_stack.target_os,
        "preset": base_stack.preset,
        "pairwise_rules": list(base_stack.pairwise_rules),
        "layers": [
            {
                "kind": layer.kind.value,
                "namespace": layer.namespace,
                "order_index": layer.order_index,
                "spec": layer.spec,
                "mounts": [
                    {
                        "source": m.source,
                        "target": m.target,
                        "read_only": m.read_only,
                        "kind": m.kind,
                    }
                    for m in layer.mounts
                ],
                "env_vars": {
                    k: ("<REDACTED>" if k == "HF_TOKEN" else v) for k, v in layer.env_vars.items()
                },
                "launcher_flags": list(layer.launcher_flags),
                "lock_digest": layer.lock_digest,
            }
            for layer in base_stack.layers
        ],
    }
    expected = (
        "sha256:"
        + hashlib.sha256(b"ramble:env:v2\n" + canonical_json_bytes(manual_projection)).hexdigest()
    )
    assert base_stack.env_hash == expected


def test_hash_invariance_and_sensitivity():
    camp1 = _build_sample_campaign(campaign_id=generate_uuidv7(1_700_000_000_000))
    camp2 = _build_sample_campaign(campaign_id=generate_uuidv7(1_700_000_010_000))

    # Different campaign_ids and run_ids still produce identical spec hashes and ir_hash!
    assert camp1.campaign_id != camp2.campaign_id
    assert camp1.experiments[0].run_id != camp2.experiments[0].run_id
    assert camp1.experiments[0].experiment_spec_hash == camp2.experiments[0].experiment_spec_hash
    assert camp1.ir_hash == camp2.ir_hash

    # Repeats share identical experiment_spec_hash
    exp_rep1 = dataclasses.replace(camp1.experiments[0], name="lammps.hjc.n1.1", repeat_index=1)
    exp_rep2 = dataclasses.replace(camp1.experiments[0], name="lammps.hjc.n1.2", repeat_index=2)
    assert compute_experiment_spec_hash(exp_rep1) == compute_experiment_spec_hash(exp_rep2)

    # Plan hash changes on excluded_nodes (attempt k+1), invariant to attempt/run_id
    plan1 = camp1.experiments[0].execution_plan
    assert plan1 is not None
    # Rank wrappers were auto-sorted by priority: 10 before 50
    assert [w.name for w in plan1.rank_wrappers] == ["env_activate", "caliper_wrap"]

    plan_same = dataclasses.replace(plan1, attempt=2, working_dir="/other/scratch")
    assert compute_plan_hash(plan_same) == compute_plan_hash(plan1)

    plan_excl = dataclasses.replace(
        plan1,
        attempt=2,
        outer_launcher=dataclasses.replace(plan1.outer_launcher, excluded_nodes=("node042",)),
    )
    assert compute_plan_hash(plan_excl) != compute_plan_hash(plan1)


def test_json_roundtrip_and_draft_2020_12_schema_validation(tmp_path: Path):
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    validator = jsonschema.Draft202012Validator(schema, format_checker=jsonschema.FormatChecker())

    for mode in (CampaignMode.DAG, CampaignMode.POLICY):
        camp = _build_sample_campaign(mode=mode)
        camp_dict = camp.to_dict()
        # Validate against normative Draft 2020-12 JSON Schema
        validator.validate(camp_dict)
        # Validate with pure-Python validator
        assert validate_campaign(camp) == camp
        assert validate_campaign(camp_dict) == camp

        # Canonical JSON bytes bijective round-trip
        json_text = dumps_ir(camp)
        reloaded = loads_ir(json_text)
        assert reloaded == camp
        assert dumps_ir(reloaded) == json_text

        # File round-trip
        out_path = tmp_path / f"campaign_{mode.value}.ir.json"
        dump_ir(camp, out_path)
        assert load_ir(out_path) == camp

    # Standalone ExperimentIR also validates against root oneOf schema
    exp = _build_sample_campaign().experiments[0]
    exp_dict = exp.to_dict()
    validator.validate(exp_dict)
    assert validate_experiment(exp) == exp
    assert loads_ir(dumps_ir(exp)) == exp

    # Attempt-scoped ProvenanceBundleIR validates against $defs.ProvenanceBundleIR
    attempt_prov = ProvenanceBundleIR(
        campaign_id=exp.campaign_id,
        run_id=exp.run_id,
        attempt=1,
        env_hash=exp.env_hash,
        experiment_spec_hash=exp.experiment_spec_hash,
        hardware_snapshot=exp.system.hardware,
        lockfile_refs=exp.environment.lock_artifacts,
        parent_run_ids=(exp.run_id,),
        created_at_utc="2026-11-19T17:05:00Z",
    )
    prov_schema = {"$ref": "#/$defs/ProvenanceBundleIR", "$defs": schema["$defs"]}
    jsonschema.Draft202012Validator(
        prov_schema, format_checker=jsonschema.FormatChecker()
    ).validate(attempt_prov.to_dict())
    assert ProvenanceBundleIR.from_dict(attempt_prov.to_dict()) == attempt_prov


def test_negative_validation_invariants():
    camp = _build_sample_campaign()
    base_dict = camp.to_dict()

    # 1. Invalid campaign_id (not UUIDv7/ULID)
    bad = json.loads(json.dumps(base_dict))
    bad["campaign_id"] = "not-a-uuidv7"
    with pytest.raises(IRValidationError, match="campaign_id"):
        validate_campaign(bad)

    # 2. Policy mode without policy
    bad = json.loads(json.dumps(base_dict))
    bad["mode"] = "policy"
    bad["policy"] = None
    with pytest.raises(IRValidationError, match="policy"):
        validate_campaign(bad)

    # 3. Experiment env_hash mismatch
    bad = json.loads(json.dumps(base_dict))
    bad["experiments"][0]["env_hash"] = "sha256:" + "f" * 64
    with pytest.raises(IRValidationError, match="env_hash"):
        validate_campaign(bad)

    # 4. Attempt == 0 rejected
    bad = json.loads(json.dumps(base_dict))
    bad["experiments"][0]["execution_plan"]["attempt"] = 0
    with pytest.raises(IRValidationError, match="attempt"):
        validate_campaign(bad)

    # 5. Overlapping retryable / non-retryable faults
    bad = json.loads(json.dumps(base_dict))
    bad["default_retry_policy"]["non_retryable_faults"] = ["PREEMPTED"]
    with pytest.raises(IRValidationError, match="retryable"):
        validate_campaign(bad)

    # 6. DAG cycle detection
    bad = json.loads(json.dumps(base_dict))
    r1 = bad["experiments"][0]["run_id"]
    r2 = bad["experiments"][1]["run_id"]
    bad["dependency_edges"].append({"upstream_run_id": r2, "downstream_run_id": r1})
    with pytest.raises(IRValidationError, match="cycle"):
        validate_campaign(bad)

    # 7. Duplicate run_id detection
    bad = json.loads(json.dumps(base_dict))
    bad["experiments"][1]["run_id"] = bad["experiments"][0]["run_id"]
    with pytest.raises(IRValidationError, match="Duplicate run_id"):
        validate_campaign(bad)

    # 8. Non-finite float rejected
    bad = json.loads(json.dumps(base_dict))
    bad["experiments"][0]["params"]["bad_float"] = float("nan")
    with pytest.raises(IRValidationError, match="Non-finite"):
        validate_campaign(bad)

    # 9. Boolean masquerading as integer rejected
    bad = json.loads(json.dumps(base_dict))
    bad["experiments"][0]["resources"]["nodes"] = True
    with pytest.raises(IRValidationError, match="nodes"):
        validate_campaign(bad)

    # 10. Attempt ProvenanceBundleIR missing env_hash rejected
    with pytest.raises(ValueError, match="env_hash"):
        ProvenanceBundleIR(
            campaign_id=camp.campaign_id,
            run_id=camp.experiments[0].run_id,
            attempt=1,
            env_hash=None,
            experiment_spec_hash="sha256:" + "1" * 64,
        )


def test_schema_evolution_compat_vs_strict_and_migration():
    camp = _build_sample_campaign()
    v21_dict: dict[str, Any] = camp.to_dict()
    v21_dict["schema_version"] = "2.1.0"
    v21_dict["future_additive_flag"] = {"enabled": True, "budget": 42}

    # STRICT rejects unknown additive field with path annotation
    with pytest.raises(IRValidationError, match=r"\$\.future_additive_flag"):
        validate_ir(v21_dict, mode=ValidationMode.STRICT)

    # COMPAT accepts and preserves both reverse-DNS extensions and unknown field
    compat_camp = validate_ir(v21_dict, mode=ValidationMode.COMPAT)
    assert isinstance(compat_camp, CampaignIR)
    assert compat_camp.extensions["gov.llnl.benchpark"]["system"] == "slurm_h100"
    assert compat_camp.extensions["__unknown_2_1__"]["future_additive_flag"] == {
        "enabled": True,
        "budget": 42,
    }
    roundtripped = compat_camp.to_dict()
    assert roundtripped["extensions"]["gov.llnl.benchpark"]["system"] == "slurm_h100"
    assert roundtripped["extensions"]["__unknown_2_1__"]["future_additive_flag"] == {
        "enabled": True,
        "budget": 42,
    }

    # Upcaster registration and deterministic migration 2.0.0 -> 3.0.0
    def _upcast_2_to_3(doc: dict[str, Any]) -> dict[str, Any]:
        doc["migrated_to_v3"] = True
        return doc

    register_upcaster(2, 3, _upcast_2_to_3)
    try:
        migrated, audit = migrate_ir_dict(camp.to_dict(), target_version="3.0.0")
        assert migrated["schema_version"] == "3.0.0"
        assert migrated["migrated_to_v3"] is True
        assert audit == ["upcast:2->3"]

        with pytest.raises(IRMigrationError, match="downgrade"):
            migrate_ir_dict(migrated, target_version="2.0.0")
    finally:
        UPCASTERS.pop((2, 3), None)

    with pytest.raises(IRMigrationError, match="No upcaster"):
        migrate_ir_dict(camp.to_dict(), target_version="3.0.0")


def test_adr15_isolated_stdlib_only_import():
    """Verify `ramble.ir` imports and runs cleanly under `python -I -S` (stdlib only)."""
    lib_ramble_dir = Path(ir.__file__).resolve().parents[2]
    script = f"""
import sys
sys.path.insert(0, {str(lib_ramble_dir)!r})

import ramble.ir as ir
import ramble.ir.types
import ramble.ir.enums
import ramble.ir.ids
import ramble.ir.models
import ramble.ir.canonical
import ramble.ir.validate
import ramble.ir.migrate
import ramble.ir.inline
import ramble.ir.export

cid = ir.generate_uuidv7()
rid = ir.derive_static_run_id(cid, "app.wl.exp", 0)
layer = ir.LayerIR(name="user", kind=ir.LayerKind.USER_MANAGED, namespace="custom", order_index=0)
placeholder = ir.EnvironmentStackIR(stack_id="s1", layers=(layer,), env_hash="sha256:" + "0" * 64)
env_hash = ir.compute_env_hash(placeholder)
stack = ir.EnvironmentStackIR(stack_id="s1", layers=(layer,), env_hash=env_hash)
sys_prof = ir.SystemProfileIR(name="local", workflow_manager="local")
exe = ir.ExecutableIR(name="run", argv=("echo", "hi"))
wl = ir.WorkloadIR(name="wl", application="app", authoring_tier=1, executables=(exe,))
plan = ir.ExecutionPlanIR(
    run_id=rid,
    attempt=1,
    outer_launcher=ir.OuterLauncherIR(backend="local"),
)
exp = ir.ExperimentIR(
    campaign_id=cid,
    run_id=rid,
    name="app.wl.exp",
    workload=wl,
    system=sys_prof,
    environment=stack,
    env_hash=env_hash,
    execution_plan=plan,
)
camp = ir.CampaignIR(
    campaign_id=cid,
    name="isolated_test",
    systems={{"local": sys_prof}},
    shared_environments={{"s1": stack}},
    experiments=(exp,),
)
validated = ir.validate_ir(camp)
raw = ir.dumps_ir(validated)
reloaded = ir.loads_ir(raw)
assert reloaded == validated
assert ir.compute_ir_hash(reloaded) == ir.compute_ir_hash(validated)
assert ir.compute_experiment_spec_hash(exp).startswith("sha256:")
assert ir.compute_plan_hash(plan).startswith("sha256:")

stdlib_names = getattr(sys, "stdlib_module_names", frozenset())
third_party = []
for mod_name in sorted(sys.modules):
    top = mod_name.split(".", 1)[0]
    if top in ("ramble", "__main__", "builtins"):
        continue
    if top.startswith("_"):
        continue
    if stdlib_names and top not in stdlib_names:
        third_party.append(mod_name)
assert not third_party, f"Third-party modules leaked into ramble.ir: {{third_party}}"
print("STDLIB_ISOLATION_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-I", "-S", "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert (
        proc.returncode == 0
    ), f"Isolated stdlib check failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "STDLIB_ISOLATION_OK" in proc.stdout
