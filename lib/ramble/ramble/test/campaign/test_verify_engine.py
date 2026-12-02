# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Unit tests for `ramble.verify` (ADR-13, all 6 AssertionKinds, stats, v1 readers, CI reports)."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pytest

from ramble.ir import (
    ArtifactRefIR,
    ArtifactRole,
    AssertionIR,
    AssertionKind,
    AssertionScope,
    AssertionSeverity,
    BaselineSourceKind,
    HardwareTopologyIR,
    StatTestKind,
    StorageMode,
    SystemProfileIR,
)
from ramble.verify import (
    BigQueryV1ResultsReader,
    SqlV1ResultsReader,
    UnsafeQueryError,
    VerificationConfigError,
    VerificationContext,
    VerificationEngine,
    VerificationExitCode,
    benjamini_hochberg_adjust,
    bootstrap_ci_test,
    compute_exit_code,
    format_json_report,
    format_junit_xml,
    format_markdown_report,
    format_sarif_json,
    mann_whitney_u_test,
    safe_eval_formula,
    update_git_baseline,
    validate_readonly_select_sql,
    welch_t_test,
)

# ---------------------------------------------------------------------------
# 1. v1 Compat Modes: string, fom_comparison, application_function
# ---------------------------------------------------------------------------


def test_v1_compat_string_fom_and_app_function(tmp_path: Path) -> None:
    log_file = tmp_path / "run.out"
    log_file.write_text("Step 1 ok\nTotal wall time: 12.4 s\nDone\n", encoding="utf-8")

    engine = VerificationEngine()
    ctx = VerificationContext(
        campaign_id="camp_01",
        run_id="run_01",
        run_dir=tmp_path,
        variables={"log_file": str(log_file)},
        metrics_summary={"default": {"timesteps/s": {"value": 1520.5}}, "timesteps/s": 1520.5},
        callable_registry={"custom_ok": lambda c: c.metrics_summary["timesteps/s"] > 1000.0},
    )

    # string pass + anti_match pass
    a_str = AssertionIR(
        name="log_ok",
        kind=AssertionKind.STRING,
        match_regex=r"Total wall time",
        anti_match=r"FATAL|SEGFAULT",
        file_path="{log_file}",
    )
    res_str = engine.evaluate_assertion(a_str, ctx)
    assert len(res_str) == 1 and res_str[0].status == "PASS"

    # anti_match violation -> FAIL
    log_err = tmp_path / "err.out"
    log_err.write_text("Total wall time: 1.0\nFATAL error occurred\n", encoding="utf-8")
    a_anti = AssertionIR(
        name="no_fatal",
        kind=AssertionKind.STRING,
        match_regex=r"Total wall time",
        anti_match=r"FATAL",
        file_path=str(log_err),
    )
    assert engine.evaluate_assertion(a_anti, ctx)[0].status == "FAIL"

    # fom_comparison safe AST formula
    a_fom = AssertionIR(
        name="fom_floor",
        kind=AssertionKind.FOM_COMPARISON,
        fom_name="timesteps/s",
        fom_context="default",
        fom_expression="{value} >= 1200.0 and {value} < 5000.0",
    )
    assert engine.evaluate_assertion(a_fom, ctx)[0].status == "PASS"

    # Safe AST blocks code execution / attribute traversal
    with pytest.raises(VerificationConfigError):
        safe_eval_formula("__import__('os').system('echo pwned')", {"value": 1.0})
    with pytest.raises(VerificationConfigError):
        safe_eval_formula("value.__class__", {"value": 1.0})

    # application_function via app_instance AND callable_ref
    class _App:
        def evaluate_success(self) -> bool:
            return True

    ctx.app_instance = _App()
    a_app1 = AssertionIR(name="app_hook", kind=AssertionKind.APPLICATION_FUNCTION)
    a_app2 = AssertionIR(
        name="callable_hook",
        kind=AssertionKind.APPLICATION_FUNCTION,
        callable_ref="custom_ok",
    )
    assert engine.evaluate_assertion(a_app1, ctx)[0].status == "PASS"
    assert engine.evaluate_assertion(a_app2, ctx)[0].status == "PASS"


# ---------------------------------------------------------------------------
# 2. numerical_diff (Scalar, Array/NumPy, Bitwise, eval_suite)
# ---------------------------------------------------------------------------


def test_numerical_diff_modes(tmp_path: Path) -> None:
    engine = VerificationEngine()
    ckpt = tmp_path / "ckpt.bin"
    ckpt.write_bytes(b"deterministic-checkpoint-bytes")
    expected_sha = f"sha256:{hashlib.sha256(ckpt.read_bytes()).hexdigest()}"

    eval_json = tmp_path / "eval_results.json"
    eval_json.write_text(
        json.dumps(
            {
                "results": {
                    "mmlu": {"acc,none": 0.680, "acc_stderr,none": 0.005},
                    "gsm8k": {"exact_match,strict-match": 0.750},
                }
            }
        ),
        encoding="utf-8",
    )

    ctx = VerificationContext(
        campaign_id="camp_num",
        run_id="run_num",
        run_dir=tmp_path,
        metrics_summary={
            "potential_energy": -428194.0002,
            "field_vec": [1.0, 2.0, 3.0001, 4.0],
        },
        artifacts=(
            ArtifactRefIR(
                artifact_id="ckpt_1",
                role=ArtifactRole.CHECKPOINT,
                storage_mode=StorageMode.CAS,
                uri=f"file://{ckpt}",
                sha256_or_fingerprint=expected_sha,
            ),
        ),
    )

    # Scalar allclose PASS and NaN FAIL
    a_scalar = AssertionIR(
        name="energy_close",
        kind=AssertionKind.NUMERICAL_DIFF,
        target_metric="potential_energy",
        expected_value=-428194.0,
        atol=1e-3,
        rtol=1e-5,
    )
    assert engine.evaluate_assertion(a_scalar, ctx)[0].status == "PASS"

    # Array with l2_rel_err + outlier fraction
    a_arr = AssertionIR(
        name="field_close",
        kind=AssertionKind.NUMERICAL_DIFF,
        target_metric="field_vec",
        expected_value=[1.0, 2.0, 3.0, 4.0],
        atol=1e-3,
        rtol=1e-4,
        params={"target_type": "array", "max_l2_rel_err": 1e-3},
    )
    res_arr = engine.evaluate_assertion(a_arr, ctx)[0]
    assert res_arr.status == "PASS"
    assert res_arr.diagnostics["cosine_similarity"] > 0.9999

    # Bitwise artifact SHA match
    a_bit = AssertionIR(
        name="ckpt_bitwise",
        kind=AssertionKind.NUMERICAL_DIFF,
        target_artifact_role=ArtifactRole.CHECKPOINT,
        expected_value=expected_sha,
        bitwise_exact=True,
    )
    assert engine.evaluate_assertion(a_bit, ctx)[0].status == "PASS"

    # eval_suite with stderr margin (0.680 + 1.96*0.005 = 0.6898 >= 0.685 -> PASS)
    a_eval = AssertionIR(
        name="llm_eval",
        kind=AssertionKind.NUMERICAL_DIFF,
        params={
            "target_type": "eval_suite",
            "path": str(eval_json),
            "tasks": {
                "mmlu": {"metric": "acc,none", "min": 0.685, "use_stderr_margin": 1.96},
                "gsm8k": {"metric": "exact_match,strict-match", "min": 0.740},
            },
        },
    )
    res_eval = engine.evaluate_assertion(a_eval, ctx)
    assert len(res_eval) == 2
    assert all(r.status == "PASS" for r in res_eval)


# ---------------------------------------------------------------------------
# 3. Statistical Edge Cases (Zero Variance, Min Samples, Deterministic Seed, BH FDR)
# ---------------------------------------------------------------------------


def test_statistical_edge_cases_and_bh_fdr() -> None:
    # Welch zero-variance directional guard:
    # 1) Identical constants -> PASS, p=1.0
    r_eq = welch_t_test(
        [100.0] * 5, [100.0] * 5, direction="higher_is_better", max_regression_pct=3.0
    )
    assert not r_eq.regressed and r_eq.p_value == 1.0 and r_eq.zero_variance

    # 2) Deterministic SPEEDUP (+20%) in higher_is_better -> NEVER fails!
    r_fast = welch_t_test(
        [100.0] * 5, [120.0] * 5, direction="higher_is_better", max_regression_pct=3.0
    )
    assert (
        not r_fast.regressed and r_fast.delta_pct == pytest.approx(20.0) and r_fast.p_value == 1.0
    )

    # 3) Deterministic REGRESSION (-10%) in higher_is_better -> FAILS!
    r_slow = welch_t_test(
        [100.0] * 5, [90.0] * 5, direction="higher_is_better", max_regression_pct=3.0
    )
    assert r_slow.regressed and r_slow.delta_pct == pytest.approx(-10.0) and r_slow.p_value == 0.0

    # 4) Two-sided constant shift beyond tolerance -> FAILS
    r_2s = welch_t_test([100.0] * 5, [110.0] * 5, direction="two_sided", max_regression_pct=3.0)
    assert r_2s.regressed

    # Min-sample guard: n=2 < 3 for welch_t
    r_small = welch_t_test([100.0, 101.0], [90.0, 91.0])
    assert r_small.insufficient_samples

    # Mann-Whitney U identical + clear regression
    mw_eq = mann_whitney_u_test([50.0] * 6, [50.0] * 6)
    assert not mw_eq.regressed and mw_eq.p_value == 1.0
    mw_reg = mann_whitney_u_test(
        [100.0, 101.0, 99.0, 102.0, 100.5, 99.5],
        [88.0, 89.0, 87.5, 90.0, 88.5, 89.2],
        direction="higher_is_better",
        max_regression_pct=3.0,
    )
    assert mw_reg.regressed and mw_reg.p_value is not None and mw_reg.p_value < 0.01

    # Deterministic seeded bootstrap_ci produces bit-identical CI across runs
    b1 = bootstrap_ci_test(
        [100.0, 102.0, 98.0, 101.0, 99.0, 100.5],
        [91.0, 92.0, 90.5, 91.5, 90.0, 92.5],
        direction="higher_is_better",
        max_regression_pct=3.0,
        n_resamples=2000,
        seed=20260101,
    )
    b2 = bootstrap_ci_test(
        [100.0, 102.0, 98.0, 101.0, 99.0, 100.5],
        [91.0, 92.0, 90.5, 91.5, 90.0, 92.5],
        direction="higher_is_better",
        max_regression_pct=3.0,
        n_resamples=2000,
        seed=20260101,
    )
    assert b1.regressed
    assert b1.ci_low == b2.ci_low and b1.ci_high == b2.ci_high and b1.p_value == b2.p_value

    # Benjamini-Hochberg FDR preserves None slots & monotonic adjustment
    adj = benjamini_hochberg_adjust([0.001, None, 0.04, 0.20])
    assert adj[1] is None
    assert adj[0] == pytest.approx(0.003)
    assert adj[2] == pytest.approx(0.06)
    assert adj[3] == pytest.approx(0.20)


# ---------------------------------------------------------------------------
# 4. baseline_compare Across All 4 BaselineSourceKinds (incl. Read-Only V1 DBs)
# ---------------------------------------------------------------------------


def test_baseline_compare_all_four_sources_and_readonly_v1_readers(tmp_path: Path) -> None:
    engine = VerificationEngine()

    cand_runs = [
        {
            "campaign_id": "camp_curr",
            "run_id": f"r_{i}",
            "workload": "lammps.lj",
            "system": "h200",
            "status": "SUCCEEDED",
            "params": {"n_nodes": 4},
            "metrics": {"timesteps_per_sec": v},
        }
        for i, v in enumerate([900.0, 905.0, 895.0, 902.0, 898.0, 901.0])
    ]

    # (a) git_file baseline (via update_git_baseline)
    base_runs = [
        {
            "workload": "lammps.lj",
            "status": "SUCCEEDED",
            "params": {"n_nodes": 4},
            "metrics": {"timesteps_per_sec": v},
        }
        for v in [1000.0, 1005.0, 995.0, 1002.0, 998.0, 1001.0]
    ]
    git_base_path = tmp_path / "baselines" / "h200.json"
    update_git_baseline(
        git_base_path,
        base_runs,
        metric_names=["timesteps_per_sec"],
        group_param_keys=["n_nodes"],
        git_sha="abc1234",
        system="h200",
    )

    a_git = AssertionIR(
        name="git_reg",
        kind=AssertionKind.BASELINE_COMPARE,
        scope=AssertionScope.CAMPAIGN,
        target_metric="timesteps_per_sec",
        direction="higher_is_better",
        baseline_source=BaselineSourceKind.GIT_FILE,
        baseline_ref=str(git_base_path),
        stat_test=StatTestKind.BOOTSTRAP_CI,
        pct_tolerance=3.0,
        params={"group_by": ["workload", "params.n_nodes"], "bootstrap_resamples": 1000},
    )
    ctx_git = VerificationContext(campaign_id="camp_curr", runs_data=cand_runs)
    res_git = engine.evaluate_assertion(a_git, ctx_git)
    assert len(res_git) == 1
    assert res_git[0].status == "FAIL"
    assert res_git[0].assertion_name == "git_reg[workload=lammps.lj,n_nodes=4]"
    assert res_git[0].baseline_ref is not None and "@abc1234" in res_git[0].baseline_ref

    # (b) lakehouse_query + (c) rolling_last with iqr_3x anomaly filter
    lh_rows = [
        {
            "campaign_id": f"camp_hist_{i}",
            "tag": "release-2.4",
            "workload": "lammps.lj",
            "system": "h200",
            "run_status": "SUCCEEDED",
            "params": {"n_nodes": 4},
            "metric_name": "timesteps_per_sec",
            "value": v,
            "end_ts": f"2026-11-{10 + i:02d}T00:00:00Z",
        }
        for i, v in enumerate(
            [1000.0, 1002.0, 999.0, 1001.0, 1003.0, 50.0]
        )  # 50.0 is extreme outlier
    ]
    ctx_lh = VerificationContext(
        campaign_id="camp_curr",
        runs_data=cand_runs,
        lakehouse_baseline_rows=lh_rows,
    )
    a_roll = AssertionIR(
        name="rolling_reg",
        kind=AssertionKind.BASELINE_COMPARE,
        scope=AssertionScope.CAMPAIGN,
        target_metric="timesteps_per_sec",
        direction="higher_is_better",
        baseline_source=BaselineSourceKind.ROLLING_LAST,
        rolling_window=6,
        stat_test=StatTestKind.WELCH_T,
        pct_tolerance=3.0,
        params={"group_by": ["workload", "params.n_nodes"], "exclude_anomalies": "iqr_3x"},
    )
    res_roll = engine.evaluate_assertion(a_roll, ctx_lh)
    assert res_roll[0].status == "FAIL"
    assert res_roll[0].n_baseline == 5  # Extreme outlier 50.0 excluded by iqr_3x!

    # (d1) v1_results_db via JsonV1ResultsReader
    v1_json_path = tmp_path / "results.latest.json"
    v1_json_path.write_text(
        json.dumps(
            {
                "experiments": [
                    {
                        "name": f"lammps.lj.exp_{i}",
                        "application_name": "lammps",
                        "workload_name": "lj",
                        "EXPERIMENT_STATUS": "SUCCESS",
                        "RAMBLE_VARIABLES": {"n_nodes": 4},
                        "CONTEXTS": [
                            {
                                "name": "null",
                                "foms": [{"name": "timesteps_per_sec", "value": str(v)}],
                            }
                        ],
                    }
                    for i, v in enumerate([1000.0, 1002.0, 998.0, 1004.0, 999.0, 1001.0])
                ]
            }
        ),
        encoding="utf-8",
    )
    a_v1_json = AssertionIR(
        name="v1_json_reg",
        kind=AssertionKind.BASELINE_COMPARE,
        scope=AssertionScope.CAMPAIGN,
        target_metric="timesteps_per_sec",
        direction="higher_is_better",
        baseline_source=BaselineSourceKind.V1_RESULTS_DB,
        baseline_ref=str(v1_json_path),
        stat_test=StatTestKind.MANN_WHITNEY_U,
        pct_tolerance=3.0,
        params={"v1_reader": "json_v1", "group_by": ["workload", "params.n_nodes"]},
    )
    res_v1_json = engine.evaluate_assertion(a_v1_json, ctx_git)
    assert res_v1_json[0].status == "FAIL"
    assert res_v1_json[0].baseline_ref is not None and res_v1_json[0].baseline_ref.startswith(
        "v1_results_db:"
    )

    # (d2) v1_results_db via SqlV1ResultsReader against Ramble's v1 SQLite schema
    v1_db = tmp_path / "ramble_v1.sqlite"
    conn = sqlite3.connect(str(v1_db))
    with conn:
        conn.execute("""
            CREATE TABLE experiments (
                id INTEGER PRIMARY KEY,
                name TEXT,
                data TEXT,
                application_name TEXT,
                workspace_name TEXT,
                workload_name TEXT,
                n_nodes INTEGER,
                processes_per_node INTEGER,
                status TEXT,
                timestamp TEXT
            )
            """)
        conn.execute("""
            CREATE TABLE foms (
                name TEXT,
                value TEXT,
                unit TEXT,
                context TEXT,
                experiment_id INTEGER,
                experiment_name TEXT
            )
            """)
        for i, v in enumerate([1000.0, 1003.0, 997.0, 1001.0, 999.0, 1002.0], start=1):
            conn.execute(
                "INSERT INTO experiments VALUES "
                "(?, ?, ?, 'lammps', 'ws_v1', 'lj', 4, 8, 'SUCCESS', ?)",
                (
                    i,
                    f"exp_{i}",
                    json.dumps({"RAMBLE_VARIABLES": {"n_nodes": 4}}),
                    f"2026-10-0{i}T00:00:00",
                ),
            )
            conn.execute(
                "INSERT INTO foms VALUES ('timesteps_per_sec', ?, 'steps/s', 'null', ?, ?)",
                (str(v), i, f"exp_{i}"),
            )
    conn.close()

    sql_reader = SqlV1ResultsReader()
    samples = sql_reader.query_baseline_samples(
        uri=str(v1_db),
        table="experiments",
        metric="timesteps_per_sec",
        group_by=["workload", "params.n_nodes"],
        query="application_name = 'lammps' AND status = 'SUCCEEDED'",
    )
    assert len(samples[("lammps.lj", 4)]) == 6

    # (d3) v1_results_db via BigQueryV1ResultsReader verifying strictly SELECT-only SQL
    bq_mock_rows = [
        {
            "name": f"bq_{i}",
            "application_name": "lammps",
            "workload_name": "lj",
            "n_nodes": 4,
            "status": "SUCCESS",
            "fom_name": "timesteps_per_sec",
            "fom_value": v,
        }
        for i, v in enumerate([1000.0, 1002.0, 998.0, 1001.0, 999.0])
    ]
    bq_reader = BigQueryV1ResultsReader(query_executor=lambda sql: bq_mock_rows)
    bq_samples = bq_reader.query_baseline_samples(
        uri="bq://my-proj.ramble_v1_results",
        table="experiments",
        metric="timesteps_per_sec",
        group_by=["workload", "params.n_nodes"],
        query="application_name = 'lammps' AND status = 'SUCCESS'",
    )
    assert len(bq_samples[("lammps.lj", 4)]) == 5
    assert all(q.upper().startswith("SELECT ") for q in bq_reader.executed_queries)

    # Injection / DDL guards MUST raise UnsafeQueryError
    with pytest.raises(UnsafeQueryError):
        validate_readonly_select_sql("DROP TABLE experiments")
    with pytest.raises(UnsafeQueryError):
        bq_reader.query_baseline_samples(
            uri="bq://my-proj.ds",
            table="experiments",
            metric="x",
            group_by=(),
            query="1=1; DELETE FROM experiments",
        )


# ---------------------------------------------------------------------------
# 5. campaign_invariant (scaling_efficiency w/ Karp-Flatt, mfu_floor, variance_cap, pareto_bound)
# ---------------------------------------------------------------------------


def test_campaign_invariants_all_four() -> None:
    engine = VerificationEngine()
    h200 = SystemProfileIR(
        name="gke_h200",
        workflow_manager="k8s",
        hardware=HardwareTopologyIR(peak_tflops={"bf16": 989.0}),
    )
    runs: list[dict[str, Any]] = [
        # Scaling: N0=2->100s; N=4 (p=2)->55s (S=1.818, E=0.909, KF=(1/1.818-0.5)/0.5=0.1)
        {
            "run_id": "s_n2",
            "workload": "lammps.lj",
            "system": "gke_h200",
            "env_hash": "sha256:" + "a" * 64,
            "status": "SUCCEEDED",
            "params": {"n_nodes": 2, "lr": 1e-3, "seed": 1},
            "metrics": {
                "wall_time_sec": 100.0,
                "train/achieved_tflops": 500.0,
                "eval/accuracy": 0.88,
                "cost_usd": 40.0,
            },
        },
        {
            "run_id": "s_n4",
            "workload": "lammps.lj",
            "system": "gke_h200",
            "env_hash": "sha256:" + "a" * 64,
            "status": "SUCCEEDED",
            "params": {"n_nodes": 4, "lr": 1e-3, "seed": 2},
            "metrics": {
                "wall_time_sec": 55.0,
                "train/achieved_tflops": 480.0,
                "eval/accuracy": 0.89,
                "cost_usd": 65.0,
            },
        },
        {
            "run_id": "s_n4_seed3",
            "workload": "lammps.lj",
            "system": "gke_h200",
            "env_hash": "sha256:" + "a" * 64,
            "status": "SUCCEEDED",
            "params": {"n_nodes": 4, "lr": 1e-3, "seed": 3},
            "metrics": {
                "wall_time_sec": 55.0,
                "train/achieved_tflops": 490.0,
                "eval/accuracy": 0.87,
                "cost_usd": 68.0,
            },
        },
    ]
    ctx = VerificationContext(
        campaign_id="camp_inv",
        runs_data=runs,
        system_profiles={"gke_h200": h200},
    )

    # 1. scaling_efficiency with Karp-Flatt p = N / N_0 (N0=2, N=4 -> p=2)
    a_scale = AssertionIR(
        name="strong_scale",
        kind=AssertionKind.CAMPAIGN_INVARIANT,
        scope=AssertionScope.CAMPAIGN,
        target_metric="wall_time_sec",
        params={
            "invariant": "scaling_efficiency",
            "mode": "strong",
            "higher_is_better": False,
            "scale_param": "params.n_nodes",
            "baseline_scale": 2,
            "group_by": ["workload"],
            "min_efficiency": 0.85,
        },
    )
    r_scale = engine.evaluate_assertion(a_scale, ctx)[0]
    assert r_scale.status == "PASS"
    curve = r_scale.diagnostics["curve"]
    pt_n4 = next(c for c in curve if c["scale"] == 4.0)
    assert pt_n4["p_ratio"] == pytest.approx(2.0)
    assert pt_n4["karp_flatt_serial_fraction"] == pytest.approx(0.1, rel=1e-4)

    # 2. mfu_floor (480 / 989 = 0.4853 >= 0.45 -> PASS)
    a_mfu = AssertionIR(
        name="mfu_gate",
        kind=AssertionKind.CAMPAIGN_INVARIANT,
        scope=AssertionScope.CAMPAIGN,
        params={
            "invariant": "mfu_floor",
            "tflops_metric": "train/achieved_tflops",
            "dtype": "bf16",
            "min_mfu": 0.45,
        },
    )
    r_mfu = engine.evaluate_assertion(a_mfu, ctx)[0]
    assert r_mfu.status == "PASS"
    assert r_mfu.observed == pytest.approx(480.0 / 989.0)

    # 3. variance_cap (CV of [0.88, 0.89, 0.87] = 0.01 / 0.88 = 0.01136 <= 0.025 -> PASS)
    a_var = AssertionIR(
        name="seed_stability",
        kind=AssertionKind.CAMPAIGN_INVARIANT,
        scope=AssertionScope.CAMPAIGN,
        target_metric="eval/accuracy",
        params={
            "invariant": "variance_cap",
            "group_by": ["params.lr"],
            "max_cv": 0.025,
            "min_seeds": 3,
        },
    )
    assert engine.evaluate_assertion(a_var, ctx)[0].status == "PASS"

    # 4. pareto_bound
    a_par = AssertionIR(
        name="sla_pareto",
        kind=AssertionKind.CAMPAIGN_INVARIANT,
        scope=AssertionScope.CAMPAIGN,
        params={
            "invariant": "pareto_bound",
            "objectives": [
                {"metric": "cost_usd", "direction": "minimize", "max": 75.0},
                {"metric": "eval/accuracy", "direction": "maximize", "min": 0.86},
            ],
            "min_feasible_runs": 2,
        },
    )
    assert engine.evaluate_assertion(a_par, ctx)[0].status == "PASS"


# ---------------------------------------------------------------------------
# 6. CI Exit Codes (0..4) & Report Formatters (JUnit XML, SARIF v2.1.0, Markdown, JSON)
# ---------------------------------------------------------------------------


def test_ci_exit_codes_and_report_formatters() -> None:
    engine = VerificationEngine()
    ctx = VerificationContext(
        campaign_id="019a7c80-4c11-7000-8000-000000000001",
        run_id="run_01",
        metrics_summary={"throughput": 95.0},
        source_location="ramble.yaml:42",
    )
    a_pass = AssertionIR(
        name="ok_check",
        kind=AssertionKind.FOM_COMPARISON,
        fom_name="throughput",
        fom_expression="{value} >= 90.0",
    )
    a_warn = AssertionIR(
        name="warn_check",
        kind=AssertionKind.FOM_COMPARISON,
        severity=AssertionSeverity.WARN,
        fom_name="throughput",
        fom_expression="{value} >= 100.0",
    )
    a_fail = AssertionIR(
        name="fail_check",
        kind=AssertionKind.FOM_COMPARISON,
        severity=AssertionSeverity.FAIL,
        fom_name="throughput",
        fom_expression="{value} >= 100.0",
    )

    code0, res0, _ = engine.run_ci_gate([a_pass], ctx)
    assert code0 == int(VerificationExitCode.OK)

    code_warn_ok, res_w, _ = engine.run_ci_gate([a_pass, a_warn], ctx, strict=False)
    assert code_warn_ok == int(VerificationExitCode.OK)
    assert compute_exit_code(res_w, strict=True) == int(VerificationExitCode.STRICT_WARN)

    code1, res1, _ = engine.run_ci_gate([a_pass, a_fail], ctx)
    assert code1 == int(VerificationExitCode.ASSERTION_FAIL)

    a_bad_cfg = AssertionIR(
        name="bad_cfg",
        kind=AssertionKind.BASELINE_COMPARE,
        target_metric="throughput",
        baseline_source=BaselineSourceKind.GIT_FILE,
        baseline_ref="/nonexistent/baseline.json",
    )
    code3, _, err3 = engine.run_ci_gate([a_bad_cfg], ctx)
    assert code3 == int(VerificationExitCode.CONFIG_ERROR) and err3 is not None

    code4, _, _ = engine.run_ci_gate([a_pass], ctx, campaign_incomplete=True)
    assert code4 == int(VerificationExitCode.CAMPAIGN_INCOMPLETE)

    # JUnit XML
    junit_xml = format_junit_xml(
        res1,
        campaign_id="019a7c80-4c11-7000-8000-000000000001",
        campaign_name="lammps-ci",
        env_hash="sha256:9f3a81",
    )
    root = ET.fromstring(junit_xml)
    assert root.tag == "testsuites"
    assert root.attrib["tests"] == "2"
    assert root.attrib["failures"] == "1"
    assert root.find(".//failure") is not None

    # SARIF v2.1.0 JSON
    sarif_str = format_sarif_json(res1, campaign_id="019a7c80-4c11-7000-8000-000000000001")
    sarif = json.loads(sarif_str)
    assert sarif["version"] == "2.1.0"
    assert sarif["runs"][0]["tool"]["driver"]["name"] == "ramble-verify"
    assert len(sarif["runs"][0]["results"]) == 2
    assert sarif["runs"][0]["results"][1]["level"] == "error"
    assert (
        sarif["runs"][0]["results"][1]["locations"][0]["physicalLocation"]["region"]["startLine"]
        == 42
    )

    # PR Markdown diff table
    md = format_markdown_report(
        res1,
        campaign_id="019a7c80",
        system="gke_h200",
        env_hash="sha256:9f3a81e2c4",
        diff_hint="ramble diff runA runB",
    )
    assert "### Ramble Verification Report — **FAIL**" in md
    assert "`fail_check`" in md
    assert "ramble diff runA runB" in md

    # Structured JSON report
    jrep = json.loads(format_json_report(res1, campaign_id="019a7c80", exit_code=code1))
    assert jrep["summary"]["fail"] == 1 and jrep["summary"]["pass"] == 1
    assert res1[0].to_lakehouse_row()["assertion_name"] == "ok_check"
