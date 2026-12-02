# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Tests for `ramble.execution.faults` (8 classifiers, retry, lifecycle, checkpoint_resume)."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import pytest

from ramble.env.types import CommandSpec
from ramble.execution import (
    CheckpointResumeModifierBuilder,
    CompositeFaultClassifierChain,
    DcgmXidFaultClassifier,
    ExcludedNodeRegistry,
    ExecutionPlanBuilder,
    FaultDiagnosis,
    FaultEvidence,
    LifecycleTransitionError,
    PlanValidationError,
    ResourceClaim,
    ResourceSpec,
    RetryDecisionEngine,
    RunLifecycleEngine,
    RunLifecycleState,
)
from ramble.ir import (
    CheckpointContractIR,
    FaultClass,
    HardwareTopologyIR,
    RetryPolicyIR,
    RunStatus,
    SystemProfileIR,
)

CAMPAIGN_ID = "01948c7a-9b20-7000-8000-000000000001"


def _ev(**kwargs: Any) -> FaultEvidence:
    defaults: dict[str, Any] = {
        "campaign_id": CAMPAIGN_ID,
        "run_id": "run_fault_test",
        "attempt": 1,
        "backend": "slurm_pyxis",
        "scheduler_job_id": "12345",
        "scheduler_state": "FAILED",
    }
    defaults.update(kwargs)
    return FaultEvidence(**defaults)


def test_all_eight_canonical_fault_classes_classified():
    chain = CompositeFaultClassifierChain()

    # 1. WALLTIME_LIMIT (takes precedence over APP_ERROR when USR1 fired)
    d_wt = chain.classify(
        _ev(
            scheduler_state="TIMEOUT",
            signal_caught="USR1",
            exit_code=138,
            stderr_tail="Traceback (most recent call last): KeyboardInterrupt",
        )
    )
    assert d_wt.fault_class == FaultClass.WALLTIME_LIMIT
    assert d_wt.recommended_action == "walltime_chain"

    # 2. PREEMPTED (Slurm + K8s)
    d_pre = chain.classify(_ev(scheduler_state="PREEMPTED", exit_code=143))
    assert d_pre.fault_class == FaultClass.PREEMPTED
    assert d_pre.recommended_action == "retry_same"
    assert d_pre.suspect_nodes == ()

    d_k8s_pre = chain.classify(
        _ev(
            backend="k8s_jobset",
            scheduler_state="Evicted",
            scheduler_reason="EvictedDueToPreemption",
        )
    )
    assert d_k8s_pre.fault_class == FaultClass.PREEMPTED

    # 3. GPU_XID (Hardware XID 79 -> retry_exclude_nodes)
    d_xid = chain.classify(
        _ev(
            exit_code=1,
            nodes=("gpu-node-01", "gpu-node-02"),
            sidecar_health_events=(
                {"code": "DCGM_FR_XID_ERROR", "xid": 79, "node": "gpu-node-02"},
            ),
        )
    )
    assert d_xid.fault_class == FaultClass.GPU_XID
    assert d_xid.xid_code == 79
    assert d_xid.suspect_nodes == ("gpu-node-02",)
    assert d_xid.recommended_action == "retry_exclude_nodes"

    # 4. NCCL_TIMEOUT (extracts specific failing host when present)
    d_nccl = chain.classify(
        _ev(
            exit_code=1,
            stderr_tail=(
                "ProcessGroupNCCL: Watchdog caught collective operation timeout\n"
                "gpu-node-07:1234:1234 [0] NCCL WARN ibv_poll_cq failed"
            ),
        )
    )
    assert d_nccl.fault_class == FaultClass.NCCL_TIMEOUT
    assert d_nccl.suspect_nodes == ("gpu-node-07",)
    assert d_nccl.recommended_action == "retry_exclude_nodes"

    # 5. NODE_UNREACHABLE (NODE_FAIL and heartbeat timeout)
    d_node = chain.classify(_ev(scheduler_state="NODE_FAIL", nodes=("gpu-node-09",)))
    assert d_node.fault_class == FaultClass.NODE_UNREACHABLE
    assert d_node.suspect_nodes == ("gpu-node-09",)
    assert d_node.recommended_action == "retry_exclude_nodes"

    d_hb = chain.classify(
        _ev(
            scheduler_state="RUNNING",
            heartbeat_age_sec=450.0,
            heartbeat_timeout_sec=300.0,
            nodes=("gpu-node-10",),
        )
    )
    assert d_hb.fault_class == FaultClass.NODE_UNREACHABLE

    # 6. OOM (CUDA OOM and K8s OOMKilled)
    d_oom = chain.classify(
        _ev(exit_code=1, stderr_tail="torch.cuda.OutOfMemoryError: CUDA out of memory.")
    )
    assert d_oom.fault_class == FaultClass.OOM
    assert d_oom.retryable_hint is False
    assert d_oom.recommended_action == "fail_fast"

    d_k8s_oom = chain.classify(
        _ev(backend="k8s_jobset", scheduler_state="OOMKilled", exit_code=137)
    )
    assert d_k8s_oom.fault_class == FaultClass.OOM

    # 7. APP_ERROR
    d_app = chain.classify(
        _ev(
            exit_code=1,
            stderr_tail="Traceback (most recent call last):\nAssertionError: bad shape",
        )
    )
    assert d_app.fault_class == FaultClass.APP_ERROR
    assert d_app.retryable_hint is False
    assert d_app.recommended_action == "fail_fast"

    # 8. UNKNOWN fallback
    d_unk = chain.classify(_ev(exit_code=1, stderr_tail=""))
    assert d_unk.fault_class == FaultClass.UNKNOWN
    assert d_unk.retryable_hint is False
    assert d_unk.recommended_action == "fail_fast"


def test_app_induced_gpu_xid_disambiguation_across_attempts():
    """XID 31 retries at most once; recurring on another node demotes to APP_ERROR."""
    clf = DcgmXidFaultClassifier()

    # Attempt 1 on gpu-node-01: XID 31 -> retry_same without excluding healthy node
    d1 = clf.classify(
        _ev(
            attempt=1,
            nodes=("gpu-node-01",),
            dmesg_snippets={"gpu-node-01": "NVRM: Xid (PCI:0000:17:00): 31, Ch 00000010"},
        )
    )
    assert d1 is not None
    assert d1.fault_class == FaultClass.GPU_XID
    assert d1.xid_code == 31
    assert d1.recommended_action == "retry_same"
    assert d1.suspect_nodes == ()

    # Attempt 2 on gpu-node-02: same XID 31 -> demoted to APP_ERROR (fail_fast)
    d2 = clf.classify(
        _ev(
            attempt=2,
            nodes=("gpu-node-02",),
            dmesg_snippets={"gpu-node-02": "NVRM: Xid (PCI:0000:17:00): 31, Ch 00000012"},
            prior_attempt_diagnoses=(d1,),
        )
    )
    assert d2 is not None
    assert d2.fault_class == FaultClass.APP_ERROR
    assert d2.retryable_hint is False
    assert d2.recommended_action == "fail_fast"
    assert d2.suspect_nodes == ()


def test_retry_decision_engine_walltime_chaining_backoff_and_exclusion_breaker(tmp_path: Path):
    engine = RetryDecisionEngine()
    registry = ExcludedNodeRegistry()
    system = SystemProfileIR(
        name="cluster",
        workflow_manager="slurm_pyxis",
        hardware=HardwareTopologyIR(total_nodes=8),
    )
    policy = RetryPolicyIR(
        max_attempts=10,
        walltime_chaining=True,
        max_walltime_chains=3,
        backoff_initial_sec=10.0,
        backoff_multiplier=2.0,
        backoff_max_sec=60.0,
        jitter_ratio=0.1,
        exclude_faulty_nodes=True,
        extensions={
            "ramble.execution.faults": {
                "max_infra_retries": 3,
                "bad_node_ttl_sec": 300,
                "max_excluded_nodes_fraction": 0.25,  # max 2 of 8 nodes
                "require_checkpoint_for_walltime_chain": True,
                "min_step_progress_per_chain": 1,
            }
        },
    )

    wt_diag = FaultDiagnosis(
        fault_class=FaultClass.WALLTIME_LIMIT,
        confidence=0.98,
        retryable_hint=True,
        recommended_action="walltime_chain",
    )

    # Zero checkpoint progress guard trips when no checkpoint saved
    dec_no_ckpt = engine.decide(
        wt_diag,
        current_attempt=1,
        policy=policy,
        checkpoint_saved_in_attempt=False,
        now=1000.0,
    )
    assert dec_no_ckpt.should_retry is False
    assert dec_no_ckpt.error_code == "E_ZERO_CHECKPOINT_PROGRESS"

    # With checkpoint progress: chains immediately (delay=0.0), consumes walltime chain ONLY
    dec_wt = engine.decide(
        wt_diag,
        current_attempt=1,
        walltime_chains_used=0,
        infra_retries_used=0,
        policy=policy,
        checkpoint_saved_in_attempt=True,
        last_checkpoint_step=100,
        new_checkpoint_step=250,
        now=1000.0,
    )
    assert dec_wt.should_retry is True
    assert dec_wt.target_status == RunStatus.RESUMING
    assert dec_wt.next_attempt == 2
    assert dec_wt.delay_sec == 0.0
    assert dec_wt.not_before_ts == 1000.0
    assert dec_wt.consumes_walltime_chain is True
    assert dec_wt.consumes_infra_retry is False

    # Exponential backoff + jitter + bad-node exclusion on GPU_XID
    xid_1 = FaultDiagnosis(
        fault_class=FaultClass.GPU_XID,
        confidence=0.98,
        retryable_hint=True,
        suspect_nodes=("node-01",),
        xid_code=79,
        recommended_action="retry_exclude_nodes",
    )
    dec_xid1 = engine.decide(
        xid_1,
        current_attempt=2,
        infra_retries_used=0,
        policy=policy,
        excluded_registry=registry,
        system_profile=system,
        campaign_id=CAMPAIGN_ID,
        run_id="run1",
        now=1000.0,
        rng=random.Random(42),
    )
    assert dec_xid1.should_retry is True
    assert 9.0 <= dec_xid1.delay_sec <= 11.0
    assert dec_xid1.not_before_ts == pytest.approx(1000.0 + dec_xid1.delay_sec)
    assert dec_xid1.exclude_nodes == ("node-01",)
    assert dec_xid1.consumes_infra_retry is True

    # Second bad node -> 2/8 == 25% (allowed), exponential delay ~20s
    xid_2 = FaultDiagnosis(
        fault_class=FaultClass.GPU_XID,
        confidence=0.98,
        retryable_hint=True,
        suspect_nodes=("node-02",),
        xid_code=48,
        recommended_action="retry_exclude_nodes",
    )
    dec_xid2 = engine.decide(
        xid_2,
        current_attempt=3,
        infra_retries_used=1,
        policy=policy,
        excluded_registry=registry,
        system_profile=system,
        campaign_id=CAMPAIGN_ID,
        run_id="run1",
        now=1050.0,
        rng=random.Random(42),
    )
    assert dec_xid2.should_retry is True
    assert 18.0 <= dec_xid2.delay_sec <= 22.0
    assert dec_xid2.exclude_nodes == ("node-01", "node-02")

    # Third bad node -> 3/8 == 37.5% > 25% -> circuit breaker trips!
    xid_3 = FaultDiagnosis(
        fault_class=FaultClass.GPU_XID,
        confidence=0.98,
        retryable_hint=True,
        suspect_nodes=("node-03",),
        xid_code=79,
        recommended_action="retry_exclude_nodes",
    )
    dec_breaker = engine.decide(
        xid_3,
        current_attempt=4,
        infra_retries_used=2,
        policy=policy,
        excluded_registry=registry,
        system_profile=system,
        campaign_id=CAMPAIGN_ID,
        run_id="run1",
        now=1100.0,
    )
    assert dec_breaker.should_retry is False
    assert dec_breaker.error_code == "E_EXCLUSION_BREAKER_TRIPPED"

    # Registry TTL expiry + save/load round-trip
    reg_file = tmp_path / "excluded.json"
    registry.save(reg_file)
    reloaded = ExcludedNodeRegistry.load(reg_file)
    assert reloaded.active_nodes(campaign_id=CAMPAIGN_ID, now=1200.0) == ("node-01", "node-02")
    assert reloaded.active_nodes(campaign_id=CAMPAIGN_ID, now=1400.0) == ()


def test_run_lifecycle_engine_transitions_fencing_and_terminal_immutability():
    lc = RunLifecycleEngine()
    state = RunLifecycleState(campaign_id=CAMPAIGN_ID, run_id="run_lc")

    state = lc.transition(state, "FRONTIER_STAGED")
    assert state.status == RunStatus.STAGING
    state = lc.transition(state, "RUN_QUEUED", attempt=1, payload={"scheduler_job_id": "job1"})
    assert state.status == RunStatus.QUEUED and state.current_attempt == 1
    state = lc.transition(state, "RUN_STARTED", attempt=1, payload={"nodes": ["n1"]})
    assert state.status == RunStatus.RUNNING
    state = lc.transition(
        state, "CHECKPOINT_SAVED", attempt=1, payload={"uri": "/ckpt/s100", "step": 100}
    )
    assert state.last_checkpoint_step == 100

    # Attempt 1 hits WALLTIME_LIMIT -> RESUMING -> QUEUED (attempt 2)
    state = lc.transition(
        state, "ATTEMPT_FINISHED", attempt=1, payload={"exit_code": 138, "signal": "USR1"}
    )
    assert state.status == RunStatus.RUNNING  # ATTEMPT_FINISHED never directly marks terminal
    state = lc.transition(
        state, "FAULT_CLASSIFIED", attempt=1, payload={"fault_class": "WALLTIME_LIMIT"}
    )
    assert state.status == RunStatus.WALLTIME_LIMIT
    state = lc.transition(state, "RUN_RESUMING", attempt=1)
    assert state.status == RunStatus.RESUMING
    state = lc.transition(state, "RUN_QUEUED", attempt=2, payload={"scheduler_job_id": "job2"})
    assert state.status == RunStatus.QUEUED and state.current_attempt == 2

    # Late zombie event from attempt 1 must NOT regress attempt 2!
    fenced = lc.transition(
        state, "FAULT_CLASSIFIED", attempt=1, payload={"fault_class": "APP_ERROR"}
    )
    assert fenced.status == RunStatus.QUEUED and fenced.current_attempt == 2

    # Attempt 2 runs -> VERIFYING -> SUCCEEDED
    state = lc.transition(state, "RUN_STARTED", attempt=2, payload={"nodes": ["n2"]})
    state = lc.transition(state, "ATTEMPT_FINISHED", attempt=2, payload={"exit_code": 0})
    state = lc.transition(state, "RUN_VERIFYING", attempt=2)
    assert state.status == RunStatus.VERIFYING
    state = lc.transition(state, "RUN_COMPLETED", attempt=2)
    assert state.status == RunStatus.SUCCEEDED and state.is_terminal

    # Terminal immutability: subsequent events are no-ops
    after_terminal = lc.transition(state, "RUN_FAILED", attempt=2)
    assert after_terminal.status == RunStatus.SUCCEEDED

    # Illegal transition raises LifecycleTransitionError
    pending = RunLifecycleState(campaign_id=CAMPAIGN_ID, run_id="run_bad")
    with pytest.raises(LifecycleTransitionError):
        lc.transition(pending, "RUN_COMPLETED")


def test_lifecycle_allows_retryable_unknown_and_opt_in_retryable_oom():
    """Retryable UNKNOWN (`retry_unknown_max=1`) and opt-in OOM resume cleanly via lifecycle."""
    lc = RunLifecycleEngine()
    engine = RetryDecisionEngine()
    policy = RetryPolicyIR(
        max_attempts=4,
        retryable_faults=(
            FaultClass.WALLTIME_LIMIT,
            FaultClass.PREEMPTED,
            FaultClass.GPU_XID,
            FaultClass.NCCL_TIMEOUT,
            FaultClass.NODE_UNREACHABLE,
            FaultClass.OOM,
        ),
        non_retryable_faults=(FaultClass.APP_ERROR,),
        backoff_initial_sec=5.0,
        jitter_ratio=0.0,
        extensions={"ramble.execution.faults": {"retry_unknown_max": 1, "max_infra_retries": 2}},
    )

    state = RunLifecycleState(campaign_id=CAMPAIGN_ID, run_id="run_unk_retry")
    state = lc.transition(state, "FRONTIER_STAGED")
    state = lc.transition(state, "RUN_QUEUED", attempt=1)
    state = lc.transition(state, "RUN_STARTED", attempt=1)

    # Attempt 1 fails with UNKNOWN -> exploratory retry allowed (retry_unknown_max=1)
    unk_diag = FaultDiagnosis(
        fault_class=FaultClass.UNKNOWN,
        confidence=0.5,
        retryable_hint=False,
        recommended_action="fail_fast",
    )
    dec_unk = engine.decide(
        unk_diag,
        current_attempt=1,
        unknown_retries_used=state.unknown_retries_used,
        policy=policy,
        now=1000.0,
    )
    assert dec_unk.should_retry is True
    assert dec_unk.consumes_unknown_retry is True

    state = lc.transition(
        state, "FAULT_CLASSIFIED", attempt=1, diagnosis=unk_diag, decision=dec_unk
    )
    assert not state.is_terminal
    state = lc.transition(state, "RUN_RESUMING", attempt=1, decision=dec_unk)
    assert state.status == RunStatus.RESUMING
    assert state.unknown_retries_used == 1

    # Attempt 2 queued & started, then hits opt-in retryable OOM
    state = lc.transition(state, "RUN_QUEUED", attempt=2)
    state = lc.transition(state, "RUN_STARTED", attempt=2)
    oom_diag = FaultDiagnosis(
        fault_class=FaultClass.OOM,
        confidence=0.95,
        retryable_hint=True,
        recommended_action="retry_same",
    )
    dec_oom = engine.decide(
        oom_diag,
        current_attempt=2,
        infra_retries_used=state.infra_retries_used,
        policy=policy,
        now=1050.0,
    )
    assert dec_oom.should_retry is True
    state = lc.transition(
        state, "FAULT_CLASSIFIED", attempt=2, diagnosis=oom_diag, decision=dec_oom
    )
    assert not state.is_terminal
    state = lc.transition(state, "RUN_RESUMING", attempt=2, decision=dec_oom)
    assert state.status == RunStatus.RESUMING
    assert state.infra_retries_used == 1

    # Second UNKNOWN exhausts retry_unknown_max -> transitions to terminal FAILED
    state = lc.transition(state, "RUN_QUEUED", attempt=3)
    state = lc.transition(state, "RUN_STARTED", attempt=3)
    dec_unk2 = engine.decide(
        unk_diag,
        current_attempt=3,
        unknown_retries_used=state.unknown_retries_used,
        policy=policy,
        now=1100.0,
    )
    assert dec_unk2.should_retry is False
    state = lc.transition(
        state, "FAULT_CLASSIFIED", attempt=3, diagnosis=unk_diag, decision=dec_unk2
    )
    assert state.status == RunStatus.FAILED and state.is_terminal


def test_checkpoint_resume_modifier_builder_contract_and_signal_claim():
    contract = CheckpointContractIR(
        checkpoint_dir_var="RAMBLE_CHECKPOINT_DIR",
        attempt_var="RAMBLE_ATTEMPT",
        preempt_signal="USR1",
        grace_period_sec=240,
    )
    ckpt_builder = CheckpointResumeModifierBuilder(
        contract=contract,
        checkpoint_dir="/shared/ckpts/run_1",
        latest_checkpoint="/shared/ckpts/run_1/step_1000",
        signal_file="/tmp/ramble_run_1.signal",
    )

    builder = ExecutionPlanBuilder(
        campaign_id=CAMPAIGN_ID,
        run_id="run_1",
        attempt=2,
        backend_family="slurm_pyxis",
    )
    builder.set_resources(ResourceSpec(walltime_sec=3600))
    ckpt_builder.apply(builder, campaign_id=CAMPAIGN_ID, run_id="run_1", attempt=2)
    builder.set_workload_cmd(CommandSpec(argv=("python3", "train.py")))
    plan = builder.build()

    assert plan.outer_launcher.signal_config.pre_walltime_signal == "USR1"
    assert plan.outer_launcher.signal_config.lead_time_sec == 240
    wrapper = next(w for w in plan.rank_wrappers if w.wrapper_id == "checkpoint_resume")
    assert wrapper.priority == 25
    env_map = {e.name: e.value for e in wrapper.env}
    assert env_map["RAMBLE_CHECKPOINT_DIR"] == "/shared/ckpts/run_1"
    assert env_map["RAMBLE_ATTEMPT"] == "2"
    assert env_map["RAMBLE_IS_RESUME"] == "1"
    assert env_map["RAMBLE_LATEST_CHECKPOINT"] == "/shared/ckpts/run_1/step_1000"
    assert env_map["RAMBLE_SIGNAL_LEAD_TIME_SEC"] == "240"

    # Conflicting SIGUSR1 claim is rejected at compile time
    builder.add_claim(ResourceClaim("signal_usr1_handler", "custom_trap", "exclusive"))
    with pytest.raises(PlanValidationError) as err:
        builder.build()
    assert err.value.code == "E_CLAIM_CONFLICT"
