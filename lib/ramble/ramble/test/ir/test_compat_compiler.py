# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Comprehensive tests for the Ramble v1 -> Canonical IR Compatibility Compiler."""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema
import pytest

import ramble.workspace
from ramble.ir import (
    SCHEMA_PATH,
    AssertionKind,
    CampaignMode,
    LayerKind,
    MaterializationMode,
    validate_campaign,
)
from ramble.ir.compat import (
    CompatCompileError,
    CompatConflictError,
    RambleDeprecationWarning,
    TwoPhaseExpander,
    V1PhaseHookBridge,
    compile_workspace,
    compile_workspace_object,
    compile_yaml,
    safe_eval_expr,
)


def _write_ws_files(ws_root: Path, ramble_yaml: str, *, custom_tpl: str | None = None) -> Path:
    cfg_dir = ws_root / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / "ramble.yaml").write_text(ramble_yaml, encoding="utf-8")
    if custom_tpl is not None:
        (cfg_dir / "execute_experiment.tpl").write_text(custom_tpl, encoding="utf-8")
    return ws_root


def test_real_v1_workspace_parity_with_experiment_set(tmp_path: Path):
    """Compile a real Ramble v1 Workspace and verify exact FQN parity with ExperimentSet."""
    ws_dir = tmp_path / "ws_hostname"
    ws = ramble.workspace.Workspace(str(ws_dir))
    ws.write()
    ramble_yaml = """
ramble:
  variants:
    package_manager: user-managed
    workflow_manager: user-managed
  variables:
    mpi_command: "mpirun -n {n_ranks}"
    batch_submit: "{execute_experiment}"
    processes_per_node: 4
    n_threads: 1
  config:
    upload:
      type: PrintOnly
      uri: "v1_project.v1_dataset.v1_results"
      push_failed: false
  applications:
    hostname:
      workloads:
        local:
          experiments:
            run_n{n_nodes}_{label}:
              variables:
                n_nodes: [1, 2]
                label: ["alpha", "beta"]
                tag_id: [10, 20]
              zips:
                pair:
                  - label
                  - tag_id
              matrices:
                - - n_nodes
                  - pair
              exclude:
                where:
                  - "{n_nodes} == 2 and '{label}' == 'alpha'"
              success_criteria:
                - name: has_output
                  mode: string
                  match: ".*"
                  file: "{log_file}"
"""
    (ws_dir / "configs" / "ramble.yaml").write_text(ramble_yaml, encoding="utf-8")

    # Build real Ramble v1 ExperimentSet
    with ws:
        ws._re_read()
        exp_set = ws.build_experiment_set(die_on_validate_error=False, check_environments=False)
        v1_fqns = [fqn for fqn, _, _ in exp_set.all_experiments()]

    # Compile through ramble.ir.compat
    camp = compile_workspace_object(ws)
    ir_fqns = [e.v1_compat.experiment_fqn for e in camp.experiments if e.v1_compat is not None]

    assert ir_fqns == v1_fqns
    assert len(ir_fqns) == 3  # 2x2 minus 1 excluded
    assert camp.mode == CampaignMode.MATRIX
    assert camp.materialize == MaterializationMode.EAGER
    assert camp.state_store_uri.startswith("file://")
    # Tier A verbatim upload config preserved
    assert camp.v1_compat is not None
    assert camp.v1_compat.v1_upload_config == {
        "type": "PrintOnly",
        "uri": "v1_project.v1_dataset.v1_results",
        "push_failed": False,
    }
    # Default execute_experiment.tpl is NOT flagged as custom
    assert camp.v1_compat.custom_template_path is None

    # Validate against Draft 2020-12 JSON Schema
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator(schema, format_checker=jsonschema.FormatChecker()).validate(
        camp.to_dict()
    )

    # Check math simplification & resource lowering (n_nodes=2, ppn=4 => total_ranks=8)
    by_fqn = {e.name: e for e in camp.experiments}
    exp_n2 = by_fqn["hostname.local.run_n2_beta"]
    assert exp_n2.resources.nodes == 2
    assert exp_n2.resources.ranks_per_node == 4
    assert exp_n2.resources.total_ranks == 8
    assert exp_n2.params["n_nodes"] == 2
    assert exp_n2.params["label"] == "beta"
    assert exp_n2.params["tag_id"] == 20
    # Curated appkit hostname FOM & success criteria lowered
    assert any(m.name == "possible hostname" for m in exp_n2.workload.metric_extractors)
    assert any(
        a.name == "has_output" and a.kind == AssertionKind.STRING for a in exp_n2.assertions
    )


def test_benchpark_style_lammps_includes_aux_files_custom_tpl_and_spack(tmp_path: Path):
    ws_dir = tmp_path / "benchpark_lammps"
    cfg_dir = ws_dir / "configs"
    aux_dir = cfg_dir / "auxiliary_software_files"
    aux_dir.mkdir(parents=True)
    (aux_dir / "packages.yaml").write_text(
        "packages:\n  mpi:\n    buildable: false\n", encoding="utf-8"
    )
    (cfg_dir / "variables.yaml").write_text(
        "ramble:\n  variables:\n    partition: gpu_h100\n    processes_per_node: 8\n",
        encoding="utf-8",
    )
    main_yaml = """
ramble:
  include:
    - "$workspace_configs/variables.yaml"
  variants:
    package_manager: spack
    workflow_manager: slurm
  variables:
    mpi_command: "srun -N {n_nodes} -n {n_ranks}"
    batch_submit: "sbatch {execute_experiment}"
    gpus_per_node: 8
    n_threads: 1
  modifiers:
    - name: lscpu
  applications:
    lammps:
      workloads:
        hjc:
          experiments:
            scale_n{n_nodes}:
              variables:
                n_nodes: [1, 2]
                timesteps: 2000
              success_criteria:
                - name: valid_loop_time
                  mode: string
                  match: "Loop time of"
                  file: "{log_file}"
                - name: perf_floor
                  mode: fom_comparison
                  fom_name: "Loop time"
                  formula: "{value} > 0"
  software:
    packages:
      lammps:
        pkg_spec: "lammps@20240829 +kokkos +cuda"
    environments:
      lammps:
        packages:
          - lammps
"""
    _write_ws_files(ws_dir, main_yaml, custom_tpl="#!/bin/bash\n#SBATCH -A custom\n{command}\n")

    camp = compile_workspace(ws_dir)
    assert len(camp.experiments) == 2
    assert len(camp.shared_environments) == 1  # Deduplicated across both experiments!
    env_stack = next(iter(camp.shared_environments.values()))
    assert env_stack.preset == "spack"
    assert env_stack.layers[0].kind == LayerKind.SPACK
    aux_map = env_stack.layers[0].spec["auxiliary_files"]
    assert isinstance(aux_map, dict) or hasattr(aux_map, "__contains__")
    assert "packages.yaml" in aux_map  # type: ignore[operator]
    assert camp.v1_compat is not None
    assert camp.v1_compat.custom_template_path is not None
    assert camp.v1_compat.custom_template_path.endswith("execute_experiment.tpl")

    # Mutating auxiliary_software_files MUST change env_hash (Benchpark contract)
    (aux_dir / "packages.yaml").write_text(
        "packages:\n  mpi:\n    buildable: true\n", encoding="utf-8"
    )
    camp_modified = compile_workspace(ws_dir)
    assert camp_modified.experiments[0].env_hash != camp.experiments[0].env_hash

    # Verify FOM comparison assertion & lscpu modifier lowered
    exp0 = camp.experiments[0]
    assert any(
        a.kind == AssertionKind.FOM_COMPARISON and a.name == "perf_floor" for a in exp0.assertions
    )
    assert any(m.name == "lscpu" for m in exp0.modifiers)
    assert exp0.system.workflow_manager == "slurm"
    assert exp0.execution_plan is not None
    assert exp0.execution_plan.outer_launcher.backend == "slurm"


def test_repeats_and_chained_experiments_dag(tmp_path: Path):
    yaml_path = tmp_path / "dag_and_repeats.yaml"
    yaml_path.write_text(
        """
ramble:
  variants:
    package_manager: user-managed
    workflow_manager: flux
  variables:
    mpi_command: "flux run -n {n_ranks}"
    batch_submit: "{execute_experiment}"
    processes_per_node: 2
    n_nodes: 1
  applications:
    hostname:
      workloads:
        local:
          experiments:
            prep_tpl:
              template: true
              variables:
                seed: 42
            main_run:
              n_repeats: 3
              variables:
                seed: 99
              chained_experiments:
                - name: "hostname.local.prep_tpl"
                  command: "{execute_experiment}"
                  order: before_root
                  inherit_variables:
                    - seed
                    - experiment_run_dir
""",
        encoding="utf-8",
    )
    camp = compile_yaml(yaml_path)
    assert camp.mode == CampaignMode.DAG
    # Template experiment omitted; 3 repeats + 3 chained children = 6 actionable runs
    assert len(camp.experiments) == 6
    assert len(camp.dependency_edges) == 3

    mains = [e for e in camp.experiments if ".chain." not in e.name]
    assert [m.repeat_index for m in mains] == [1, 2, 3]
    assert len({m.run_id for m in mains}) == 3
    for m in mains:
        assert m.run_id.startswith(f"{m.name}-")
        assert f"-r{m.repeat_index}-" not in m.run_id
    # All 3 repeats MUST have identical experiment_spec_hash!
    assert len({m.experiment_spec_hash for m in mains}) == 1

    # before_root => child is upstream of parent
    by_id = {e.run_id: e for e in camp.experiments}
    for edge in camp.dependency_edges:
        assert edge.v1_chain_order == "before_root"
        assert ".chain." in by_id[edge.upstream_run_id].name
        assert ".chain." not in by_id[edge.downstream_run_id].name
        assert edge.variable_bindings["seed"] == "seed"
        assert edge.artifact_bindings["experiment_run_dir"] == "experiment_run_dir"


def test_two_phase_expansion_no_expand_and_deferred_tokens():
    expander = TwoPhaseExpander(
        {
            "n_nodes": 4,
            "processes_per_node": 8,
            "literal_tpl": "keep {n_nodes} unexpanded",
            "cmd_str": (
                "run -n {n_ranks} --out {log_file} --dir {experiment_run_dir} --job $SLURM_JOB_ID"
            ),
        },
        no_expand_vars=frozenset({"literal_tpl"}),
    )
    expanded = expander.expand_all()
    assert expanded["n_ranks"] == 32
    # expandable=False stays verbatim!
    assert expanded["literal_tpl"] == "keep {n_nodes} unexpanded"
    # Phase B deferred tokens & shell vars preserved!
    assert expanded["cmd_str"] == (
        "run -n 32 --out {log_file} --dir {experiment_run_dir} --job $SLURM_JOB_ID"
    )

    # Safe AST evaluator handles expressions and rejects code injection
    assert safe_eval_expr("n_nodes * 2 == 8 and 'a' in ['a', 'b']", {"n_nodes": 4}) is True
    with pytest.raises(CompatCompileError):
        safe_eval_expr("__import__('os').system('echo pwned')")

    # Cycle detection
    cyc = TwoPhaseExpander({"a": "{b}", "b": "{a}"})
    with pytest.raises(CompatCompileError, match="Circular"):
        cyc.expand_all()


def test_legacy_spack_hoisting_presets_and_modifier_conflicts(tmp_path: Path):
    # Legacy top-level spack: block emits RambleDeprecationWarning
    legacy_yaml = tmp_path / "legacy_spack.yaml"
    legacy_yaml.write_text(
        """
spack:
  packages:
    zlib:
      pkg_spec: "zlib@1.3.1"
  environments:
    hostname:
      packages:
        - zlib
ramble:
  applications:
    hostname:
      workloads:
        local:
          experiments:
            e1: {}
""",
        encoding="utf-8",
    )
    with pytest.warns(RambleDeprecationWarning):
        camp = compile_yaml(legacy_yaml)
    assert camp.experiments[0].environment.preset == "spack"
    pkgs_map = camp.experiments[0].environment.layers[0].spec["packages"]
    assert "zlib" in pkgs_map  # type: ignore[operator]

    # Package manager presets: pip (BASE host at 0 + pip at 1) and spack-pip (pairwise rule)
    for pm, expected_kinds, expected_rules in (
        ("pip", [LayerKind.USER_MANAGED, LayerKind.PYTHON_PIP], ()),
        ("spack-pip", [LayerKind.SPACK, LayerKind.PYTHON_PIP], ("spack_python_abi_isolation",)),
        ("eessi", [LayerKind.EESSI], ()),
    ):
        p = tmp_path / f"pm_{pm}.yaml"
        p.write_text(
            f"""
ramble:
  variants:
    package_manager: {pm}
  applications:
    hostname:
      workloads:
        local:
          experiments:
            e1: {{}}
""",
            encoding="utf-8",
        )
        c = compile_yaml(p)
        env_ir = c.experiments[0].environment
        assert [layer.kind for layer in env_ir.layers] == expected_kinds
        assert env_ir.pairwise_rules == expected_rules

    # Conflicting exclusive claims (caliper:cuda + nsys both claim cupti_profiler)
    conflict_yaml = tmp_path / "conflict.yaml"
    conflict_yaml.write_text(
        """
ramble:
  modifiers:
    - name: caliper
      mode: cuda
    - name: nsys
  applications:
    hostname:
      workloads:
        local:
          experiments:
            e1: {}
""",
        encoding="utf-8",
    )
    with pytest.raises(CompatConflictError, match="cupti_profiler"):
        compile_yaml(conflict_yaml)

    # Mismatched zip lengths raise CompatCompileError
    bad_zip = tmp_path / "bad_zip.yaml"
    bad_zip.write_text(
        """
ramble:
  applications:
    hostname:
      workloads:
        local:
          experiments:
            e_{a}_{b}:
              variables:
                a: [1, 2]
                b: [10, 20, 30]
              zips:
                z: [a, b]
              matrices:
                - [z]
""",
        encoding="utf-8",
    )
    with pytest.raises(CompatCompileError, match="mismatched"):
        compile_yaml(bad_zip)


def test_workflow_managers_darshan_bridge_and_phase_hook_bridge(tmp_path: Path):
    # Verify pyxis + darshan executable_modifier bridge + gke-mpi + google-batch
    for wm, expected_backend, expected_runtime in (
        ("pyxis", "slurm", "pyxis"),
        ("gke-mpi", "k8s_kueue", "k8s_oci"),
        ("google-batch", "google_batch", None),
        ("pbs", "pbs", None),
    ):
        p = tmp_path / f"wm_{wm}.yaml"
        p.write_text(
            f"""
ramble:
  variants:
    workflow_manager: {wm}
  variables:
    container_image: "nvcr.io/nvidia/pytorch:25.01-py3"
  modifiers:
    - name: darshan
      mode: mpi
  applications:
    hostname:
      workloads:
        parallel:
          experiments:
            e1: {{}}
""",
            encoding="utf-8",
        )
        camp = compile_yaml(p)
        exp = camp.experiments[0]
        assert exp.execution_plan is not None
        assert exp.execution_plan.outer_launcher.backend == expected_backend
        assert exp.execution_plan.outer_launcher.container_runtime == expected_runtime
        assert any(m.name == "darshan" and m.priority == 30 for m in exp.modifiers)

    # Verify V1PhaseHookBridge discovers custom register_phase methods cleanly
    class _DummyApp:
        name = "custom_app"
        phase_definitions: dict[str, dict[str, dict[str, object]]] = {
            "setup": {"get_inputs": {}, "generate_custom_deck": {}},
            "analyze": {"analyze_experiments": {}, "post_verify": {}},
        }

    hooks = V1PhaseHookBridge.discover_custom_phase_hooks(_DummyApp())
    assert "app:custom_app:setup:_generate_custom_deck" in hooks
    assert "app:custom_app:analyze:_post_verify" in hooks


def test_scale_1000_experiments_deduplicates_env_and_validates(tmp_path: Path):
    p = tmp_path / "scale_1k.yaml"
    vals_a = list(range(25))
    vals_b = list(range(40))
    p.write_text(
        f"""
ramble:
  materialize: lazy
  variants:
    package_manager: spack
  applications:
    hostname:
      workloads:
        local:
          experiments:
            exp_{{a}}_{{b}}:
              variables:
                a: {vals_a}
                b: {vals_b}
              matrices:
                - [a, b]
""",
        encoding="utf-8",
    )
    camp = compile_yaml(p)
    assert len(camp.experiments) == 1000
    assert len(camp.shared_environments) == 1
    assert camp.materialize == MaterializationMode.LAZY
    assert validate_campaign(camp) == camp


def test_gromacs_range_expansion_workload_vars_and_env_vars(tmp_path: Path):
    """Regression test for range(), workload defaults, nested brace math, and env_vars."""
    gromacs_yaml = """
ramble:
  env_vars:
    set:
      OMP_NUM_THREADS: '{n_threads}'
  variants:
    system: user-managed
  variables:
    processes_per_node: 1
  config:
    n_repeats: 2
    materialize: lazy
  applications:
    gromacs:
      workloads:
        water_bare:
          experiments:
            tests-{n_nodes}-{processes_per_node}:
              variables:
                gromacs_path: "/not/a/path"
                n_nodes: [1, 2]
                n_ranks: '{processes_per_node}*{n_nodes}'
                processes_per_node: 'range(1, 5)'
              matrix:
                - n_nodes
                - processes_per_node
  software:
    packages: {}
    environments: {}
"""
    # 1. Compile as a real Ramble Workspace (Workspace.build_experiment_set path)
    ws_dir = tmp_path / "ws_gromacs_16"
    ws = ramble.workspace.Workspace(str(ws_dir))
    ws.write()
    (ws_dir / "configs" / "ramble.yaml").write_text(gromacs_yaml, encoding="utf-8")
    camp_ws = compile_workspace(ws_dir)

    # 2. Compile as standalone YAML (hardened compat/expander + application path)
    yaml_path = tmp_path / "standalone_gromacs_16.yaml"
    yaml_path.write_text(gromacs_yaml, encoding="utf-8")
    camp_yaml = compile_yaml(yaml_path)

    forbidden_tokens = (
        "{gmx}",
        "{grompp}",
        "{mdrun}",
        "{type}",
        "{dlb}",
        "{nsteps}",
        "{input_path}",
        "{notunepme}",
        "{verbose}",
        "{resetstep}",
        "{additional_args}",
        "{n_threads}",
        "{water_bare_hbonds}",
        "{size}",
        "{workload_input_dir}",
        "range(",
    )

    for camp in (camp_ws, camp_yaml):
        assert len(camp.experiments) == 16  # 2 * 4 * 2 repeats
        assert camp.materialize == MaterializationMode.LAZY
        assert len(camp.shared_environments) == 1

        by_name = {e.name: e for e in camp.experiments}
        exp_2_4_r1 = by_name["gromacs.water_bare.tests-2-4.1"]
        exp_2_4_r2 = by_name["gromacs.water_bare.tests-2-4.2"]

        # Concrete typed sweep params & resources
        assert exp_2_4_r1.params["n_nodes"] == 2
        assert exp_2_4_r1.params["processes_per_node"] == 4
        assert isinstance(exp_2_4_r1.params["processes_per_node"], int)
        assert exp_2_4_r1.resources.nodes == 2
        assert exp_2_4_r1.resources.ranks_per_node == 4
        assert exp_2_4_r1.resources.total_ranks == 8
        assert exp_2_4_r1.workload.variables["n_ranks"] == 8
        assert exp_2_4_r1.workload.variables["mpi_command"] == "mpirun -n 8"
        assert exp_2_4_r1.run_id.startswith("gromacs.water_bare.tests-2-4.1-")

        # Expanded env_vars (OMP_NUM_THREADS == "1", NOT "{n_threads}")
        assert exp_2_4_r1.workload.env_vars["OMP_NUM_THREADS"] == "1"
        assert exp_2_4_r1.execution_plan is not None
        assert exp_2_4_r1.execution_plan.env_vars["OMP_NUM_THREADS"] == "1"

        # Fully expanded executables with only canonical Phase B {input_dir} preserved
        exec_by_name = {ex.name: ex for ex in exp_2_4_r1.workload.executables}
        assert exec_by_name["print-binary-info"].shell_template == "gmx_mpi --version"
        pre = exec_by_name["pre-process"].shell_template or ""
        assert "gmx_mpi grompp" in pre
        assert "{input_dir}/gromacs/water_bare/water_bare_hbonds/1536/pme.mdp" in pre
        md = exec_by_name["execute-gen"].shell_template or ""
        assert "gmx_mpi mdrun -notunepme -dlb yes" in md
        assert "-resetstep 18000 -nsteps 20000 -s exp_input.tpr -noconfout" in md
        assert exec_by_name["execute-gen"].use_mpi is True
        assert exec_by_name["execute-gen"].redirect == "{log_file}"

        for ex in exp_2_4_r1.workload.executables:
            tpl = ex.shell_template or ""
            for tok in forbidden_tokens:
                assert tok not in tpl, f"Unexpected {tok} in {ex.name}: {tpl}"
        for ev_val in exp_2_4_r1.workload.env_vars.values():
            for tok in forbidden_tokens:
                assert tok not in ev_val

        # Repeats share identical spec hash (workspace-path & repeat-index independent)
        assert exp_2_4_r1.experiment_spec_hash == exp_2_4_r2.experiment_spec_hash

        # Verify all 1..4 processes_per_node values are concrete ints
        ppns = sorted(
            {
                v
                for e in camp.experiments
                for v in (e.params["processes_per_node"],)
                if isinstance(v, int)
            }
        )
        assert ppns == [1, 2, 3, 4]

    # Also verify pow2_range() and list(range(...)) in standalone YAML
    extra_yaml = tmp_path / "pow2_and_list.yaml"
    extra_yaml.write_text(
        """
ramble:
  applications:
    hostname:
      workloads:
        local:
          experiments:
            e_{a}_{b}:
              variables:
                a: 'pow2_range(1, 8)'
                b: 'list(range(2, 6, 2))'
              matrix: [a, b]
""",
        encoding="utf-8",
    )
    camp_extra = compile_yaml(extra_yaml)
    assert len(camp_extra.experiments) == 8  # [1, 2, 4, 8] x [2, 4]
    a_vals = sorted(
        {v for e in camp_extra.experiments for v in (e.params["a"],) if isinstance(v, int)}
    )
    b_vals = sorted(
        {v for e in camp_extra.experiments for v in (e.params["b"],) if isinstance(v, int)}
    )
    assert a_vals == [1, 2, 4, 8]
    assert b_vals == [2, 4]


def test_gromacs_8960_experiments_scale_and_range_65(tmp_path: Path):
    """Verify full 7 * 64 * 20 = 8,960-experiment GROMACS config compiles cleanly and fast."""
    full_yaml = """
ramble:
  env_vars:
    set:
      OMP_NUM_THREADS: '{n_threads}'
  variants:
    system: user-managed
  variables:
    processes_per_node: 1
  config:
    n_repeats: 20
    materialize: lazy
  applications:
    gromacs:
      workloads:
        water_bare:
          experiments:
            tests-{n_nodes}-{processes_per_node}:
              variables:
                gromacs_path: "/not/a/path"
                n_nodes: [1, 2, 4, 8, 16, 32, 64]
                n_ranks: '{processes_per_node}*{n_nodes}'
                processes_per_node: 'range(1, 65)'
              matrix:
                - n_nodes
                - processes_per_node
  software:
    packages: {}
    environments: {}
"""
    ws_dir = tmp_path / "ws_gromacs_8960"
    ws = ramble.workspace.Workspace(str(ws_dir))
    ws.write()
    (ws_dir / "configs" / "ramble.yaml").write_text(full_yaml, encoding="utf-8")

    camp = compile_workspace(ws_dir)
    assert len(camp.experiments) == 8960
    assert len(camp.shared_environments) == 1
    assert camp.materialize == MaterializationMode.LAZY

    by_name = {e.name: e for e in camp.experiments}
    e_sample = by_name["gromacs.water_bare.tests-2-16.1"]
    e_sample_r20 = by_name["gromacs.water_bare.tests-2-16.20"]
    e_max = by_name["gromacs.water_bare.tests-64-64.20"]

    assert e_sample.params == {"n_nodes": 2, "processes_per_node": 16}
    assert e_sample.resources.total_ranks == 32
    assert e_sample.workload.env_vars["OMP_NUM_THREADS"] == "1"
    assert e_sample.experiment_spec_hash == e_sample_r20.experiment_spec_hash
    assert e_max.params == {"n_nodes": 64, "processes_per_node": 64}
    assert e_max.resources.total_ranks == 4096
    assert e_max.workload.variables["mpi_command"] == "mpirun -n 4096"
