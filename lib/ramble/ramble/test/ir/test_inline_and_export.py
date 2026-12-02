# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Tests for Tier 1 Inline YAML/CLI Compiler (`ramble.ir.inline`) and Bidirectional Export."""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema
import pytest

import ramble.sdk as r
from ramble.ir import (
    SCHEMA_PATH,
    AssertionKind,
    MaterializationMode,
    compute_experiment_spec_hash,
    loads_ir,
)
from ramble.ir.compat import compile_yaml
from ramble.ir.export import (
    dump_yaml_str,
    export_experiment_bundle,
    export_experiment_ir_json,
    export_experiment_yaml,
)
from ramble.ir.inline import (
    build_cli_run_campaign,
    compile_inline_dict,
    compile_inline_yaml,
    interpolate_command,
    parse_mod_flag,
    parse_param_flag,
    parse_walltime_str,
)


def test_inline_yaml_compilation_matrix_zips_and_escaping(tmp_path: Path):
    uv_lock = tmp_path / "uv.lock"
    uv_lock.write_text("version = 1\n", encoding="utf-8")
    digest = "8f21e4a0c3d9b7f2104e8a9c6d1b2f30456789abcdef0123456789abcdef0123"
    inline_yaml = tmp_path / "proto_sweep.yaml"
    inline_yaml.write_text(
        f"""
ramble:
  system: gke_h100_kueue
  state_store: gs://my-lab-ramble/proto_sweep
  materialize: lazy
  environment:
    preset: container-uv
    container: "ghcr.io/org/pytorch-2.6@sha256:{digest}"
    uv_lock: ./uv.lock
  modifiers:
    - name: otel_telemetry
    - name: tfevents_bridge
  retry:
    max_attempts: 3
    walltime_chaining: true
  workloads:
    train_proto:
      command: "torchrun --nproc_per_node=8 train.py --lr={{lr}} --bs={{bs}}"
      resources:
        nodes: 1
        gpus_per_node: 8
        walltime_sec: 14400
      matrix:
        lr: [1e-4, 3e-4, 1e-3]
        bs: [32, 64]
      exclude:
        - "lr == 1e-3 and bs == 64"
      assertions:
        - name: convergence_gate
          kind: baseline_compare
          target_metric: eval/loss
          baseline_source: git_file
          baseline_ref: baselines/proto_h100.json
          stat_test: bootstrap_ci
          pct_tolerance: 2.0
          direction: lower_is_better
""",
        encoding="utf-8",
    )

    camp = compile_inline_yaml(inline_yaml)
    assert len(camp.experiments) == 5  # 3x2 minus 1 excluded
    assert camp.materialize == MaterializationMode.LAZY
    assert camp.state_store_uri == "gs://my-lab-ramble/proto_sweep"

    exp0 = camp.experiments[0]
    assert exp0.workload.application == "__inline__"
    assert exp0.workload.authoring_tier == 1
    assert exp0.environment.locked is True
    assert exp0.environment.preset == "container-uv"
    assert len(exp0.environment.layers) == 2
    assert exp0.environment.layers[0].lock_digest == f"sha256:{digest}"
    assert exp0.environment.layers[1].lock_digest is not None
    assert exp0.assertions[0].kind == AssertionKind.BASELINE_COMPARE
    assert exp0.retry_policy.max_attempts == 3
    assert exp0.retry_policy.walltime_chaining is True
    assert exp0.execution_plan is not None
    assert len(exp0.execution_plan.node_sidecars) == 1  # otel-collector sidecar

    # Validate against Draft 2020-12 JSON Schema
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator(schema, format_checker=jsonschema.FormatChecker()).validate(
        camp.to_dict()
    )

    # Shell injection safety vs {raw:param}
    safe_cmd = interpolate_command(
        "train.py --tag={tag} --flags={raw:flags}",
        {"tag": "a; rm -rf /", "flags": "--fp16 --fast"},
    )
    assert safe_cmd == "train.py --tag='a; rm -rf /' --flags=--fp16 --fast"


def test_cli_run_builder_and_flag_parsers(tmp_path: Path):
    assert parse_param_flag("lr=1e-4,3e-4") == ("lr", [1e-4, 3e-4])
    assert parse_param_flag("bs=32,64") == ("bs", [32, 64])
    assert parse_walltime_str("2h") == 7200
    assert parse_walltime_str("01:30:00") == 5400

    m = parse_mod_flag("caliper:cuda,sample_hz=100")
    assert m.name == "caliper"
    assert m.mode == "cuda"
    assert m.params["sample_hz"] == 100
    assert "cupti_profiler" in m.claims

    camp = build_cli_run_campaign(
        ["python", "train.py", "--lr={lr}", "--bs={bs}"],
        system="slurm_h100",
        preset="container-uv",
        container="ghcr.io/org/pytorch-2.6@sha256:" + "a" * 64,
        mods=["dcgm_telemetry", "otel_telemetry"],
        params=["lr=1e-4,3e-4", "bs=32,64"],
        nodes=2,
        gpus=8,
        walltime="4h",
        retry_attempts=3,
        walltime_chain=True,
        materialize="lazy",
        base_dir=tmp_path,
    )
    assert len(camp.experiments) == 4
    exp0 = camp.experiments[0]
    assert exp0.resources.nodes == 2
    assert exp0.resources.gpus_per_node == 8
    assert exp0.resources.walltime_sec == 14400
    assert exp0.workload.executables[0].argv == ("python", "train.py", "--lr=0.0001", "--bs=32")
    assert exp0.retry_policy.max_attempts == 3
    assert exp0.retry_policy.walltime_chaining is True
    assert exp0.workload.name == "inline.train"
    assert exp0.run_id.startswith("inline.train.bs_32_lr_0.0001-")

    # Readable CLI workload derivation for echo, module (-m), and inline (-c) commands
    camp_echo = build_cli_run_campaign(
        ["echo", "{lr}"], params={"lr": ["1e-4"]}, base_dir=tmp_path
    )
    assert camp_echo.experiments[0].run_id.startswith("inline.echo.lr_1e-4-")
    camp_mod = build_cli_run_campaign(["python3", "-m", "pkg.bench"], base_dir=tmp_path)
    assert camp_mod.experiments[0].run_id.startswith("inline.pkg.bench-")
    camp_c = build_cli_run_campaign(["python3", "-c", "print(1)"], base_dir=tmp_path)
    assert camp_c.experiments[0].run_id.startswith("inline.python3-")


def test_bidirectional_export_and_replay_roundtrip_tier1_and_tier2(tmp_path: Path):
    # 1. Tier 1 inline experiment -> export YAML + IR JSON + Bundle -> recompile -> exact hashes!
    uv_lock = tmp_path / "uv.lock"
    uv_lock.write_text("lock = 'v1'\n", encoding="utf-8")
    digest = "b" * 64
    camp_t1 = build_cli_run_campaign(
        ["torchrun", "--nproc_per_node=8", "train.py", "--lr={lr}"],
        system="slurm_h100",
        preset="container-uv",
        container=f"ghcr.io/org/pytorch@sha256:{digest}",
        uv_lock=uv_lock,
        mods=["dcgm_telemetry"],
        params=["lr=3e-4"],
        nodes=1,
        gpus=8,
        walltime="2h",
        retry_attempts=2,
        base_dir=tmp_path,
    )
    orig_t1 = camp_t1.experiments[0]

    yaml_out = export_experiment_yaml(orig_t1, tmp_path / "t1_repro.yaml")
    ir_out = export_experiment_ir_json(orig_t1, tmp_path / "t1_repro.ir.json")
    bundle_dir = export_experiment_bundle(
        orig_t1,
        tmp_path / "t1_bundle",
        lockfiles={"uv.lock": b"lock = 'v1'\n"},
    )

    assert "# ramble-export-meta:" in yaml_out.read_text(encoding="utf-8")
    assert loads_ir(ir_out.read_text(encoding="utf-8")) == orig_t1
    assert (bundle_dir / "ramble.yaml").is_file()
    assert (bundle_dir / "experiment.ir.json").is_file()
    assert (bundle_dir / "locks" / "uv.lock").is_file()
    crate = json.loads((bundle_dir / "ro-crate-metadata.json").read_text(encoding="utf-8"))
    assert crate["@context"] == "https://w3id.org/ro/crate/1.1/context"

    # Re-compile exported Tier 1 YAML -> MUST match env_hash & experiment_spec_hash!
    replayed_t1_camp = compile_yaml(yaml_out)
    replayed_t1 = replayed_t1_camp.experiments[0]
    assert replayed_t1.campaign_id != orig_t1.campaign_id
    assert replayed_t1.run_id != orig_t1.run_id
    assert replayed_t1.env_hash == orig_t1.env_hash
    assert replayed_t1.experiment_spec_hash == orig_t1.experiment_spec_hash
    assert compute_experiment_spec_hash(replayed_t1) == compute_experiment_spec_hash(orig_t1)

    # 2. Tier 2 curated v1 experiment -> export YAML -> recompile -> exact hashes!
    v1_yaml = tmp_path / "v1_hostname.yaml"
    v1_yaml.write_text(
        """
ramble:
  variants:
    package_manager: spack
    workflow_manager: slurm
  variables:
    processes_per_node: 4
    n_nodes: 2
  applications:
    hostname:
      workloads:
        local:
          experiments:
            e1: {}
  software:
    packages:
      zlib:
        pkg_spec: "zlib@1.3.1"
    environments:
      hostname:
        packages: [zlib]
""",
        encoding="utf-8",
    )
    orig_t2 = compile_yaml(v1_yaml).experiments[0]
    t2_yaml_out = export_experiment_yaml(orig_t2, tmp_path / "t2_repro.yaml")
    replayed_t2 = compile_yaml(t2_yaml_out).experiments[0]
    assert replayed_t2.env_hash == orig_t2.env_hash
    assert replayed_t2.experiment_spec_hash == orig_t2.experiment_spec_hash


def test_cross_tier_convergence_env_hash(tmp_path: Path):
    """Same container + uv.lock environment yields identical env_hash across Tiers 1 & 3."""
    uv_lock = tmp_path / "uv.lock"
    uv_lock.write_text("packages = []\n", encoding="utf-8")
    img = "ghcr.io/org/pytorch:2.6@sha256:" + "d" * 64

    # Tier 1 inline YAML
    t1_yaml = tmp_path / "t1.yaml"
    t1_yaml.write_text(
        f"""
ramble:
  system: slurm_h100
  environment:
    preset: container-uv
    container: "{img}"
    uv_lock: ./uv.lock
  workloads:
    train:
      argv: ["python", "train.py"]
""",
        encoding="utf-8",
    )
    camp_yaml = compile_inline_yaml(t1_yaml)

    # Tier 1 CLI builder
    camp_cli = build_cli_run_campaign(
        ["python", "train.py"],
        system="slurm_h100",
        preset="container-uv",
        container=img,
        uv_lock=uv_lock,
        base_dir=tmp_path,
    )

    # Tier 3 Python SDK
    sdk_env = r.env(preset="container-uv", container=img, uv_lock=uv_lock, base_dir=tmp_path)

    assert camp_yaml.experiments[0].env_hash == camp_cli.experiments[0].env_hash
    assert camp_cli.experiments[0].env_hash == sdk_env.env_hash


def test_inline_modifier_conflicts_env_dedup_and_trailing_colon_yaml(tmp_path: Path):
    # 1. Conflicting exclusive claims rejected in inline YAML & CLI builder
    with pytest.raises(ValueError, match="cupti_profiler"):
        compile_inline_dict(
            {
                "ramble": {
                    "modifiers": [{"name": "caliper", "mode": "cuda"}, {"name": "nsys"}],
                    "workloads": {"w": {"argv": ["echo", "hi"]}},
                }
            }
        )
    with pytest.raises(ValueError, match="conflicts with"):
        compile_inline_dict(
            {
                "ramble": {
                    "modifiers": [
                        {"name": "mod_a", "conflicts_with": ["mod_b"]},
                        {"name": "mod_b"},
                    ],
                    "workloads": {"w": {"argv": ["echo", "hi"]}},
                }
            }
        )

    # 2. Distinct environments with colliding default stack_id are both preserved
    camp_envs = compile_inline_dict(
        {
            "ramble": {
                "workloads": {
                    "w1": {
                        "argv": ["echo", "1"],
                        "environment": {"container": "ghcr.io/org/a:1"},
                    },
                    "w2": {
                        "argv": ["echo", "2"],
                        "environment": {"container": "ghcr.io/org/b:2"},
                    },
                }
            }
        }
    )
    assert len(camp_envs.experiments) == 2
    exp_hashes = {e.env_hash for e in camp_envs.experiments}
    shared_hashes = {s.env_hash for s in camp_envs.shared_environments.values()}
    assert len(exp_hashes) == 2
    assert exp_hashes == shared_hashes
    for e in camp_envs.experiments:
        assert camp_envs.shared_environments[e.environment.stack_id].env_hash == e.env_hash

    # 3. Trailing-colon scalars & YAML 1.1 keywords are quoted cleanly and parse back intact
    import ruamel.yaml as ryaml  # type: ignore[import-untyped]

    yaml_text = dump_yaml_str(
        {"trailing": "foo:", "nested_colon": "a:b:", "kw_upper": "YES", "plain": "ok_val"}
    )
    parsed = ryaml.safe_load(yaml_text)
    assert parsed == {
        "trailing": "foo:",
        "nested_colon": "a:b:",
        "kw_upper": "YES",
        "plain": "ok_val",
    }

    # Full export -> compile_yaml replay with trailing-colon parameter & variable
    camp_colon = build_cli_run_campaign(
        ["echo", "{label}"],
        params={"label": ["foo:"]},
        base_dir=tmp_path,
    )
    orig = camp_colon.experiments[0]
    exported = export_experiment_yaml(orig, tmp_path / "colon_repro.yaml")
    replayed = compile_yaml(exported).experiments[0]
    assert replayed.params["label"] == "foo:"
    assert replayed.env_hash == orig.env_hash
    assert replayed.experiment_spec_hash == orig.experiment_spec_hash
