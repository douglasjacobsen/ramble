# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Tests for `ramble.env` (LayerContext, layers, compat rules, presets, env_hash parity)."""

from __future__ import annotations

import json
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from ramble.env import (
    CURATED_PRESETS,
    CommandSpec,
    ContainerLayer,
    EessiLayer,
    EnvironmentConflictError,
    EnvironmentStack,
    EnvironmentValidationError,
    EnvOp,
    EnvVarOp,
    ExecWrapper,
    GitOverlayLayer,
    HostFabricLayer,
    LauncherFlag,
    LayerContext,
    ModulesLayer,
    MountSpec,
    PythonPipLayer,
    PythonUvLayer,
    SpackLayer,
    UserManagedLayer,
    expand_preset,
    resolve_v1_package_manager,
    validate_environment_namespaces,
)
from ramble.ir import (
    EnvironmentStackIR,
    HardwareTopologyIR,
    LayerIR,
    LayerKind,
    SystemProfileIR,
)
from ramble.ir.canonical import compute_env_hash


def _slurm_gpu_system(*, air_gapped: bool = False) -> SystemProfileIR:
    return SystemProfileIR(
        name="hpc-h100",
        workflow_manager="slurm_pyxis",
        hardware=HardwareTopologyIR(
            arch="x86_64",
            os_family="linux",
            total_nodes=16,
            gpus_per_node=8,
            gpu_vendor="nvidia",
            interconnect="infiniband",
        ),
        air_gapped=air_gapped,
    )


def test_layer_context_immutability_and_no_double_env_or_cwd():
    """wrap_exec() nests container + shell preamble cleanly with zero double-env or double-cwd."""
    base_ctx = LayerContext(
        mounts=(MountSpec(source="/host/data", target="/data", mode="ro", stage="both"),),
        env_vars=(
            EnvOp(name="FOO", op="set", value="bar", stage="both", owner_layer="base"),
            EnvVarOp(name="BUILD_ONLY", op="set", value="1", stage="build", owner_layer="base"),
        ),
        exec_wrappers=(
            ExecWrapper(
                wrapper_id="container_exec:c0",
                owner_layer="c0",
                kind="container_exec",
                stage="both",
                metadata={
                    "runtime": "apptainer",
                    "image": "/images/pytorch.sif",
                    "gpu_passthrough": "nv",
                    "workdir": "/workspace",
                },
            ),
            ExecWrapper(
                wrapper_id="spack_env:s0",
                owner_layer="s0",
                kind="spack_env",
                stage="both",
                shell_preamble=('eval "$(spack -e /opt/env env activate --sh)"',),
            ),
        ),
    )

    wrapped = base_ctx.wrap_exec(
        ["python3", "train.py", "--msg", "hello world"],
        stage="build",
        extra_mounts=(MountSpec(source="/tmp/ov", target="/opt/ov", mode="rw", stage="build"),),
        extra_env=(EnvVarOp(name="EXTRA", op="set", value="42", stage="build"),),
        cwd="/workspace/run1",
    )

    # Container CLI + inner shell preamble consumed env & cwd completely (no double application)
    assert wrapped.cwd is None
    assert wrapped.env == ()
    assert wrapped.shell is False
    assert wrapped.argv[0] == "apptainer"
    assert "--nv" in wrapped.argv
    assert "--bind" in wrapped.argv
    assert "/tmp/ov:/opt/ov:rw" in wrapped.argv
    # Env & cwd were embedded in inner /bin/sh script, NOT duplicated in apptainer --env/--pwd
    assert "--env" not in wrapped.argv
    assert "--pwd" not in wrapped.argv
    assert wrapped.argv[-3:-1] == ("/bin/sh", "-c")
    inner_script = wrapped.argv[-1]
    assert "export FOO=bar" in inner_script
    assert "export BUILD_ONLY=1" in inner_script
    assert "export EXTRA=42" in inner_script
    assert "cd /workspace/run1 && exec python3 train.py --msg 'hello world'" in inner_script

    # Runtime stage excludes build-only env & mounts
    runtime_wrapped = base_ctx.wrap_exec(["python3", "train.py"], stage="runtime")
    assert "BUILD_ONLY" not in runtime_wrapped.argv[-1]
    assert "/tmp/ov:/opt/ov:rw" not in runtime_wrapped.argv


def test_layer_context_set_default_shell_injection_safety():
    """`LayerContext.wrap_exec` quotes `set_default` values safely against shell expansion."""
    hostile = 'a"$(echo INJECTED)`echo INJECTED`}'
    ctx = LayerContext(
        env_vars=(EnvVarOp(name="MY_DEF", op="set_default", value=hostile, stage="both"),),
        exec_wrappers=(
            ExecWrapper(
                wrapper_id="pre",
                owner_layer="base",
                kind="module_load",
                stage="both",
                shell_preamble=(":",),
            ),
        ),
    )
    cmd = ctx.wrap_exec(["/bin/sh", "-c", 'printf "%s" "$MY_DEF"'], stage="runtime")
    proc = subprocess.run(
        list(cmd.argv),
        env={"PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == hostile


def test_layer_context_rejects_nested_containers():
    c1 = ExecWrapper(
        wrapper_id="c1", owner_layer="c1", kind="container_exec", metadata={"image": "a.sif"}
    )
    c2 = ExecWrapper(
        wrapper_id="c2", owner_layer="c2", kind="container_exec", metadata={"image": "b.sif"}
    )
    ctx = LayerContext(exec_wrappers=(c1, c2))
    with pytest.raises(EnvironmentConflictError, match="Nested containers unsupported"):
        ctx.wrap_exec(["echo", "hi"], stage="build")


def test_mount_merge_invariants_and_conflict_detection():
    ctx = LayerContext(
        mounts=(MountSpec(source="/shared/ov", target="/opt/ov", mode="ro", stage="both"),)
    )
    # Promoting build to rw must keep runtime strictly ro
    ctx2 = ctx.derive(
        add_mounts=(MountSpec(source="/shared/ov", target="/opt/ov", mode="rw", stage="build"),)
    )
    build_mounts = [m for m in ctx2.mounts if m.stage == "build"]
    rt_mounts = [m for m in ctx2.mounts if m.stage == "runtime"]
    assert len(build_mounts) == 1 and build_mounts[0].mode == "rw"
    assert len(rt_mounts) == 1 and rt_mounts[0].mode == "ro"

    # Conflicting source on same target in overlapping stage must fail
    with pytest.raises(EnvironmentConflictError, match="Mount conflict"):
        ctx2.derive(
            add_mounts=(
                MountSpec(source="/other/ov", target="/opt/ov", mode="ro", stage="runtime"),
            )
        )


def test_launcher_flag_merge_strategies():
    ctx = LayerContext(
        launcher_flags=(
            LauncherFlag("slurm", "outer_launcher", "--mpi", "none", "override"),
            LauncherFlag("pyxis", "outer_launcher", "--container-mounts", "/a:/a:ro", "csv_join"),
            LauncherFlag("apptainer", "container_runtime", "--nv", None, "dedupe"),
            LauncherFlag("apptainer", "container_runtime", "--bind", "/a:/a:ro", "append"),
        )
    )
    merged = ctx.derive(
        add_launcher_flags=(
            LauncherFlag("slurm", "outer_launcher", "--mpi", "pmix", "override"),
            LauncherFlag(
                "pyxis",
                "outer_launcher",
                "--container-mounts",
                "/a:/a:ro,/b:/b:ro",
                "csv_join",
            ),
            LauncherFlag("apptainer", "container_runtime", "--nv", None, "dedupe"),
            LauncherFlag("apptainer", "container_runtime", "--bind", "/b:/b:ro", "append"),
        )
    )

    by_flag = {}
    for fl in merged.launcher_flags:
        by_flag.setdefault(fl.flag, []).append(fl)

    assert len(by_flag["--mpi"]) == 1 and by_flag["--mpi"][0].value == "pmix"
    assert len(by_flag["--container-mounts"]) == 1
    assert by_flag["--container-mounts"][0].value == "/a:/a:ro,/b:/b:ro"
    assert len(by_flag["--nv"]) == 1
    assert [f.value for f in by_flag["--bind"]] == ["/a:/a:ro", "/b:/b:ro"]


def test_all_curated_presets_and_v1_package_manager_mapping():
    expected_presets = {
        "spack",
        "spack-pip",
        "spack-uv",
        "container-uv",
        "container-pyxis-uv",
        "modules-uv",
        "pip",
        "user-managed",
    }
    assert expected_presets.issubset(set(CURATED_PRESETS.keys()))

    # Verify v1 package_manager resolver parity
    spack_ir = resolve_v1_package_manager("spack", spack_spec={"specs": ["gromacs@2024.1"]})
    assert [layer.kind for layer in spack_ir.layers] == [LayerKind.SPACK]
    assert spack_ir.env_hash == compute_env_hash(spack_ir)

    spack_pip_ir = resolve_v1_package_manager(
        "spack-pip",
        spack_spec={"specs": ["py-numpy@1.26.4"]},
        python_spec={"packages": ["scipy==1.13.0"]},
    )
    assert [layer.kind for layer in spack_pip_ir.layers] == [
        LayerKind.SPACK,
        LayerKind.PYTHON_PIP,
    ]
    assert "spack_python_abi_isolation" in spack_pip_ir.pairwise_rules

    pip_ir = resolve_v1_package_manager("pip", python_spec={"packages": ["pytest"]})
    assert [layer.kind for layer in pip_ir.layers] == [
        LayerKind.USER_MANAGED,
        LayerKind.PYTHON_PIP,
    ]

    eessi_ir = resolve_v1_package_manager("eessi", modules_spec={"eessi_version": "2023.06"})
    assert [layer.kind for layer in eessi_ir.layers] == [LayerKind.EESSI]

    none_ir = resolve_v1_package_manager(None)
    assert [layer.kind for layer in none_ir.layers] == [LayerKind.USER_MANAGED]

    # Namespace validation rejects unknown top-level & per-namespace keys
    diags = validate_environment_namespaces(
        {"bogus_top": {}, "spack": {"specs": [], "unknown_spack_key": 1}}
    )
    codes = {d.code for d in diags}
    assert "E_UNKNOWN_TOP_LEVEL_NAMESPACE" in codes
    assert "E_UNKNOWN_SPEC_KEY" in codes


def test_spack_uv_stack_abi_isolation_and_env_hash_parity(tmp_path: Path):
    spack_lock = tmp_path / "spack.lock"
    spack_lock.write_text(
        json.dumps(
            {
                "spack": {"version": "0.23.0"},
                "roots": [{"spec": "py-mpi4py@4.0.0"}],
                "concrete_specs": {
                    "abc123": {
                        "name": "py-mpi4py",
                        "version": "4.0.0",
                        "arch": {"platform": "linux"},
                        "hash": "abc123",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    uv_lock = tmp_path / "uv.lock"
    uv_lock.write_text("version = 1\n# mock uv.lock\n", encoding="utf-8")

    stack_ir = expand_preset(
        "spack-uv",
        {
            "spack": {
                "lockfile": str(spack_lock),
                "toolchain": {"mpicc": "/spack/view/bin/mpicc", "cuda_home": "/opt/cuda"},
            },
            "python": {
                "uv_lock": str(uv_lock),
            },
        },
    )

    stack = EnvironmentStack.from_ir(stack_ir, _slurm_gpu_system(air_gapped=True))
    resolved = stack.resolve_lock(tmp_path / "work")

    assert resolved.stack_ir.locked is True
    assert resolved.applied_rules == ("spack_python_abi_isolation",)
    assert resolved.build_context.compat_directives["python.system_site_packages"] is True
    assert resolved.build_context.compat_directives["python.build_isolation"] is False
    assert "mpi4py==4.0.0" in resolved.build_context.compat_directives["python.spack_constraints"]
    # Strict single normative env_hash delegation to ramble.ir.canonical.compute_env_hash
    assert resolved.env_hash == compute_env_hash(resolved.stack_ir)
    assert stack.fingerprint(resolved.stack_ir) == compute_env_hash(resolved.stack_ir)

    # Materialize twice -> second call hits atomic ready-marker cache
    env_root = tmp_path / "env_store"
    rt_ctx_1 = stack.materialize(resolved, env_root, mode="eager")
    hex_prefix = resolved.env_hash.split(":", 1)[1][:16]
    assert (env_root / hex_prefix / ".ramble_env_ready.json").is_file()
    rt_ctx_2 = stack.materialize(resolved, env_root, mode="eager")
    assert rt_ctx_1.target_arch == rt_ctx_2.target_arch

    # CAS provenance lock bundle export
    cas_refs = stack.export_lock_bundle(resolved, tmp_path / "cas")
    assert len(cas_refs) == 2
    assert all(
        ref.role.value == "lockfile" and ref.storage_mode.value == "cas" for ref in cas_refs
    )


def test_container_pyxis_uv_stack_rules_and_secret_invariance(tmp_path: Path):
    sqsh_file = tmp_path / "pytorch_25.01.sqsh"
    sqsh_file.write_bytes(b"fake-squashfs-content-v1")

    stack_ir = expand_preset(
        "container-pyxis-uv",
        {
            "container": {
                "image": str(sqsh_file),
                "runtime": "pyxis",
                "workdir": "/workspace",
                "env_vars": {"MY_API_TOKEN": "secret-value-1"},
            },
            "host_fabric": {
                "provider": "ofi_nccl",
                "pmi_mode": "pmix",
                "nccl_net_plugin": "/opt/aws-ofi-nccl/lib",
            },
            "python": {
                "packages": ["einops==0.8.0"],
                "venv_layout": "squashfs",
            },
        },
    )

    stack = EnvironmentStack.from_ir(stack_ir, _slurm_gpu_system())
    resolved = stack.resolve_lock(tmp_path / "work1")

    assert "container_host_fabric_injection" in resolved.applied_rules
    assert "container_python_nested_overlay" in resolved.applied_rules
    assert resolved.build_context.compat_directives["python.in_container_build"] is True
    assert resolved.env_hash == compute_env_hash(resolved.stack_ir)

    # Verify in-container build command used enroot wrapper
    build_cmds = resolved.build_context.metadata["python_build_commands"]
    assert any(cmd[0] == "enroot" for cmd in build_cmds)

    # Verify secret rotation in env_vars does NOT change compute_env_hash when redacted
    layer0 = resolved.stack_ir.layers[0]
    rotated_layer0 = replace(
        layer0, env_vars={**dict(layer0.env_vars), "MY_API_TOKEN": "secret-value-2"}
    )
    rotated_stack = replace(
        resolved.stack_ir, layers=(rotated_layer0, *resolved.stack_ir.layers[1:])
    )
    assert compute_env_hash(rotated_stack) == resolved.env_hash

    # Verify changing container digest DOES change env_hash
    sqsh_file.write_bytes(b"fake-squashfs-content-v2-rebuilt")
    resolved_v2 = stack.resolve_lock(tmp_path / "work2")
    assert resolved_v2.env_hash != resolved.env_hash


def test_airgapped_container_rejects_mutable_tag_without_digest(tmp_path: Path):
    stack_ir = expand_preset(
        "container-uv",
        {
            "container": {
                "image": "nvcr.io/nvidia/pytorch:25.01-py3",
                "runtime": "apptainer",
                "pull_policy": "never",
            },
            "host_fabric": {"provider": "ucx"},
            "python": {"packages": ["numpy"]},
        },
    )
    stack = EnvironmentStack.from_ir(stack_ir, _slurm_gpu_system(air_gapped=True))
    with pytest.raises(Exception, match="mutable container tag"):
        stack.resolve_lock(tmp_path / "airgap")


def test_modules_uv_and_git_overlay_layers(tmp_path: Path):
    # Create a real temporary git repo with 1 commit + dirty diff
    repo_dir = tmp_path / "research_repo"
    repo_dir.mkdir()
    subprocess.run(["git", "init", str(repo_dir)], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(repo_dir), "config", "user.email", "ci@ramble.local"],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(repo_dir), "config", "user.name", "Ramble CI"],
        check=True,
        capture_output=True,
    )
    src_file = repo_dir / "model.py"
    src_file.write_text("LR = 1e-3\n", encoding="utf-8")
    subprocess.run(
        ["git", "-C", str(repo_dir), "add", "model.py"], check=True, capture_output=True
    )
    subprocess.run(
        ["git", "-C", str(repo_dir), "commit", "-m", "initial"], check=True, capture_output=True
    )
    # Introduce dirty edit
    src_file.write_text("LR = 3e-4\n", encoding="utf-8")

    stack_ir = expand_preset(
        "modules-uv",
        {
            "modules": {
                "manager": "lmod",
                "loads": ["gcc/12.3", "cuda/12.4", "openmpi/5.0"],
                "toolchain": {"mpicc": "/opt/ompi/bin/mpicc", "cuda_home": "/opt/cuda/12.4"},
            },
            "python": {"packages": ["torch"]},
        },
        git_overlay={"repo": str(repo_dir), "include_dirty_patch": True},
    )

    stack = EnvironmentStack.from_ir(stack_ir, _slurm_gpu_system())
    resolved = stack.resolve_lock(tmp_path / "mod_work")

    assert "modules_python_toolchain_capture" in resolved.applied_rules
    assert resolved.build_context.compat_directives["python.system_site_packages"] is True
    assert resolved.build_context.compat_directives["python.build_isolation"] is False

    git_lock = resolved.locks[-1]
    assert git_lock.layer_kind == LayerKind.GIT_OVERLAY
    assert git_lock.canonical_payload["dirty"] is True
    assert git_lock.canonical_payload["patch_sha256"].startswith("sha256:")
    assert "LR = 3e-4" in (git_lock.raw_content or "")
    assert resolved.env_hash == compute_env_hash(resolved.stack_ir)


def test_stack_validation_rejects_invalid_layer_ordering():
    bad_ir = EnvironmentStackIR(
        stack_id="bad-order",
        layers=(
            LayerIR(name="uv", kind=LayerKind.PYTHON_UV, namespace="python", order_index=0),
            LayerIR(name="spack", kind=LayerKind.SPACK, namespace="spack", order_index=1),
        ),
        env_hash="sha256:" + ("0" * 64),
    )
    stack = EnvironmentStack.from_ir(bad_ir)
    diags = stack.validate()
    codes = {d.code for d in diags if d.severity == "error"}
    assert "E_BASE_LAYER_REQUIRED_FIRST" in codes
    assert "E_INVALID_LAYER_ORDER" in codes
    with pytest.raises(EnvironmentValidationError):
        stack.resolve_lock(Path("/tmp/should_not_run"))


def test_concrete_layer_protocols_and_docker_runtime(tmp_path: Path):
    layers = [
        UserManagedLayer(),
        SpackLayer(),
        ContainerLayer(),
        ModulesLayer(),
        EessiLayer(),
        HostFabricLayer(),
        PythonPipLayer(),
        PythonUvLayer(),
        GitOverlayLayer(),
    ]
    assert len(layers) == 9

    # Test Docker runtime CLI rendering via ContainerLayer + LayerContext.wrap_exec
    c_ir = LayerIR(
        name="docker_base",
        kind=LayerKind.CONTAINER,
        namespace="container",
        order_index=0,
        spec={
            "image": "ubuntu:22.04",
            "digest": "sha256:" + ("a" * 64),
            "runtime": "docker",
            "gpu_passthrough": "nv",
            "workdir": "/app",
        },
    )
    _, ctx = ContainerLayer().resolve_lock(c_ir, LayerContext(), tmp_path / "docker_work")
    cmd = ctx.wrap_exec(CommandSpec(argv=("python3", "-V")), stage="runtime")
    assert cmd.argv[:3] == ("docker", "run", "--rm")
    assert "--gpus" in cmd.argv
    assert "-w" in cmd.argv
    assert cmd.cwd is None
    assert cmd.env == ()
