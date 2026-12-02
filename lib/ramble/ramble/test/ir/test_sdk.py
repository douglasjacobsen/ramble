# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Tests for Tier 3 Typed Python SDK (`ramble.sdk`)."""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema
import pytest

import ramble.sdk as r
from ramble.ir import (
    SCHEMA_PATH,
    ArtifactRole,
    AssertionKind,
    CampaignMode,
    MaterializationMode,
    RunStatus,
    StorageMode,
    dumps_ir,
    loads_ir,
)
from ramble.ir.compat import compile_yaml


def test_sdk_active_learning_3_round_loop_and_export_replay(tmp_path: Path):
    """Execute a 3-round dynamic Tier 3 loop, check DAG edges, provenance & lossless export."""
    uv_lock = tmp_path / "uv.lock"
    uv_lock.write_text("version = 1\n", encoding="utf-8")

    train_env = r.env(
        preset="container-uv",
        container="ghcr.io/org/pytorch@sha256:" + "e" * 64,
        uv_lock=uv_lock,
        base_dir=tmp_path,
    )

    @r.workload(name="train_surrogate", use_mpi=True)
    def train_fn(lr: float, round_idx: int) -> list[str]:
        return ["torchrun", "train.py", f"--lr={lr}", f"--round={round_idx}"]

    camp = r.Campaign(
        name="active_learning_surrogate",
        state_store=str(tmp_path / ".ramble/state"),
        materialize=MaterializationMode.LAZY,
        system=r.system("slurm_h100"),
        environment=train_env,
        modifiers=[r.mod("dcgm_telemetry")],
        assertions=[
            r.assert_baseline(
                "loss_gate",
                metric="val_loss",
                baseline="baselines/surrogate.json",
                pct_tolerance=5.0,
                direction="lower_is_better",
            ),
            r.assert_invariant("min_efficiency", expr="scaling_efficiency >= 0.80"),
        ],
        retry_policy=r.retry(max_attempts=3, walltime_chaining=True),
        tags={"project": "al-2.0"},
    )

    @camp.workflow
    def run_al(wf: r.WorkflowContext, n_rounds: int = 3):
        dataset = wf.ref(
            "gs://datasets/surrogate_v1.parquet",
            role=ArtifactRole.INPUT,
            fingerprint="gcs_gen:42:crc32c:abcd",
            croissant="https://example.org/surrogate.croissant.json",
        )
        prev_best: r.RunFuture | None = None
        for rnd in range(n_rounds):
            grid = [
                {"lr": 1e-3 / (rnd + 1), "round_idx": rnd},
                {"lr": 3e-4 / (rnd + 1), "round_idx": rnd},
            ]
            inputs: dict[str, object] = {"dataset": dataset}
            if prev_best is not None:
                inputs["init_weights"] = prev_best
            futures = wf.map(train_fn, grid, inputs=inputs, stage=f"round_{rnd}")
            # Calling metric() flushes the batched frontier for this round!
            prev_best = min(futures, key=lambda f: f.metric("val_loss"))
        return prev_best.run_id if prev_best is not None else None

    # Mock frontier executor simulating decreasing loss across rounds + registering MODEL artifacts
    dispatched_batches: list[int] = []

    def mock_executor(frontier):
        dispatched_batches.append(len(frontier))
        out = {}
        for exp in frontier:
            lr = float(exp.params["lr"])
            rnd = int(exp.params["round_idx"])
            loss = round(1.0 / (rnd + 1) + lr * 100.0, 6)
            ctx = r.RunContext(
                campaign_id=exp.campaign_id,
                run_id=exp.run_id,
                attempt=1,
                params=exp.params,
            )
            ctx.log_metric("val_loss", loss, step=100)
            ctx.register_artifact(
                f"cas://sha256/{'f' * 64}",
                role=ArtifactRole.MODEL,
                storage_mode=StorageMode.CAS,
                sha256_or_fingerprint="sha256:" + "f" * 64,
            )
            ctx.set_value({"loss": loss, "round": rnd})
            out[exp.run_id] = ctx.to_outcome(status=RunStatus.SUCCEEDED)
        return out

    result = camp.run(executor=mock_executor, n_rounds=3)

    # 3 rounds * 2 trials per round = 6 runs dispatched in 3 batched frontiers of size 2!
    assert dispatched_batches == [2, 2, 2]
    assert len(result.runs()) == 6
    assert result.ir.mode == CampaignMode.POLICY
    assert len(result.ir.shared_environments) == 1
    assert (
        len(result.ir.dependency_edges) == 4
    )  # round 1 (2 runs) + round 2 (2 runs) depend on prev_best
    assert result.ir.campaign_assertions[0].kind == AssertionKind.CAMPAIGN_INVARIANT

    # Zero-pickle JSON round-trip + Draft 2020-12 JSON Schema conformance
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator(schema, format_checker=jsonschema.FormatChecker()).validate(
        result.ir.to_dict()
    )
    assert loads_ir(dumps_ir(result.ir)) == result.ir

    # Best run export + lossless replay invariant!
    best = result.best_run("val_loss", mode="min")
    assert best.run_id == result.workflow_return_value
    assert best.run_id.startswith("round_2.train_surrogate-t")
    assert all("-t000" in h.run_id for h in result.runs())
    assert best.provenance is not None
    assert len(best.provenance.parent_run_ids) == 1

    exported_yaml = best.export_yaml(tmp_path / "best_repro.yaml")
    bundle_dir = best.export_bundle(tmp_path / "best_bundle")
    assert (bundle_dir / "ro-crate-metadata.json").is_file()

    replayed_camp = compile_yaml(exported_yaml)
    replayed = replayed_camp.experiments[0]
    assert replayed.env_hash == best.ir.env_hash
    assert replayed.experiment_spec_hash == best.ir.experiment_spec_hash
    # Pinned input ArtifactRefIR fingerprints preserved (no Python callables!)
    assert any(
        inp.sha256_or_fingerprint == "gcs_gen:42:crc32c:abcd" for inp in replayed.workload.inputs
    )


def test_sdk_restart_memoization_and_curated_app_and_decorators(tmp_path: Path):
    # 1. Restart memoization avoids re-executing already completed identical runs
    call_count = 0

    def counting_executor(frontier):
        nonlocal call_count
        call_count += len(frontier)
        return {
            e.run_id: r.RunOutcome(run_id=e.run_id, metrics={"score": 0.95}, value="ok")
            for e in frontier
        }

    camp = r.Campaign("memo_test", state_store=str(tmp_path / ".ramble/state"))

    @camp.workflow
    def wf_body(wf: r.WorkflowContext):
        f1 = wf.submit(r.inline(["echo", "step1"]), params={"x": 1})
        assert f1.metric("score") == 0.95
        assert f1.value() == "ok"
        return f1.run_id

    res1 = camp.run(executor=counting_executor)
    res2 = camp.run(executor=counting_executor)
    assert call_count == 1  # Second run memoized!
    assert res1.runs()[0].run_id == res2.runs()[0].run_id

    # 2. Top-level @r.workflow decorator + curated Tier 2 r.app("hostname", "local")
    @r.workflow(name="curated_app_wf", system="local")
    def curated_wf(wf: r.WorkflowContext):
        fut = wf.submit(
            r.app("hostname", "local"),
            resources=r.resources(nodes=1, ranks_per_node=2, walltime="10m"),
            assertions=[r.assert_string("any_text", match=".*")],
        )
        return fut.run_id

    assert isinstance(curated_wf, r.Campaign)
    static_ir = curated_wf.compile_ir()
    assert static_ir.mode == CampaignMode.POLICY
    res = curated_wf.run()
    assert len(res.runs()) == 1
    exp = res.runs()[0].ir
    assert exp.workload.application == "hostname"
    assert exp.workload.name == "local"
    assert exp.resources.walltime_sec == 600
    assert any(m.name == "possible hostname" for m in exp.workload.metric_extractors)

    # 3. RunContext unit checks
    rctx = r.RunContext(campaign_id=static_ir.campaign_id, run_id=exp.run_id, attempt=2)
    rctx.log_metric("loss", 0.5, step=1)
    rctx.log_metric("loss", 0.25, step=2)
    art = rctx.register_artifact("file:///tmp/ckpt.pt", role=ArtifactRole.CHECKPOINT)
    assert art.attempt == 2
    assert rctx.metrics["loss"] == 0.25
    assert len(rctx.timeseries) == 2

    with pytest.raises(KeyError):
        res.best_run("nonexistent_metric")


def test_sdk_modifier_conflicts_and_colliding_env_stack_ids(tmp_path: Path):
    # 1. Conflicting exclusive claims rejected on submit()
    camp_conflict = r.Campaign("sdk_conflict", state_store=str(tmp_path / ".ramble/state"))

    @camp_conflict.workflow
    def bad_wf(wf: r.WorkflowContext):
        wf.submit(
            r.inline(["echo", "hi"]),
            modifiers=[r.mod("caliper", mode="cuda"), r.mod("nsys")],
        )

    with pytest.raises(ValueError, match="cupti_profiler"):
        camp_conflict.run()

    # 2. Explicit conflicts_with rejected on submit()
    camp_explicit = r.Campaign("sdk_explicit", state_store=str(tmp_path / ".ramble/state"))

    @camp_explicit.workflow
    def bad_explicit_wf(wf: r.WorkflowContext):
        wf.submit(
            r.inline(["echo", "hi"]),
            modifiers=[r.mod("alpha", conflicts_with=("beta",)), r.mod("beta")],
        )

    with pytest.raises(ValueError, match="conflicts with"):
        camp_explicit.run()

    # 3. Distinct environments sharing default stack_id are both retained in shared_environments
    env_a = r.env(container="ghcr.io/org/img_a:1")
    env_b = r.env(container="ghcr.io/org/img_b:2")
    assert env_a.stack_id == env_b.stack_id  # Both default to "inline_env"
    assert env_a.env_hash != env_b.env_hash

    camp_envs = r.Campaign("sdk_envs", state_store=str(tmp_path / ".ramble/state"))

    @camp_envs.workflow
    def multi_env_wf(wf: r.WorkflowContext):
        wf.submit(r.inline(["echo", "a"]), environment=env_a)
        wf.submit(r.inline(["echo", "b"]), environment=env_b)

    res = camp_envs.run()
    exp_hashes = {h.ir.env_hash for h in res.runs()}
    shared_hashes = {s.env_hash for s in res.ir.shared_environments.values()}
    assert len(exp_hashes) == 2
    assert exp_hashes.issubset(shared_hashes)
    for h in res.runs():
        assert res.ir.shared_environments[h.ir.environment.stack_id].env_hash == h.ir.env_hash
