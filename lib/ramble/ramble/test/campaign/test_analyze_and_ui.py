# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Unit tests for `ramble.analyze` SDK, DuckDB/SQLite fallback, TUI, and read-only `ramble ui`."""

from __future__ import annotations

import http.client
import json
import os
import socket
import stat
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

import ramble.analyze as ra
from ramble.analyze import (
    CampaignAnalysis,
    RambleUIServer,
    format_query_results,
    load,
    load_many,
    load_v1_results,
    lttb_downsample,
    parse_kineto_trace,
    render_sparkline,
    render_watch_dashboard,
)
from ramble.campaign import InMemoryStateStore
from ramble.verify import UnsafeQueryError, welch_t_test


def _sample_v2_analysis(*, prefer_duckdb: bool = True) -> CampaignAnalysis:
    env_a = "sha256:" + "a" * 64
    env_b = "sha256:" + "b" * 64
    campaigns = [
        {
            "campaign_id": "camp_v2",
            "name": "lammps_scaling",
            "mode": "matrix",
            "ir_json": "{}",
            "state_store_uri": "file:///ws/.ramble/state",
            "status": "SUCCEEDED",
        }
    ]
    runs = [
        {
            "run_id": "r_n2",
            "campaign_id": "camp_v2",
            "application": "lammps",
            "workload": "lammps.lj",
            "system": "gke_h200",
            "env_hash": env_a,
            "params": json.dumps({"n_nodes": 2, "n_gpus": 8, "lr": 1e-3}),
            "status": "SUCCEEDED",
            "attempts": 2,
            "wall_sec": 100.0,
            "cost_usd": 20.0,
            "energy_kwh": 2.0,
        },
        {
            "run_id": "r_n4",
            "campaign_id": "camp_v2",
            "application": "lammps",
            "workload": "lammps.lj",
            "system": "gke_h200",
            "env_hash": env_a,
            "params": json.dumps({"n_nodes": 4, "n_gpus": 16, "lr": 1e-3}),
            "status": "SUCCEEDED",
            "attempts": 1,
            "wall_sec": 55.0,
            "cost_usd": 35.0,
            "energy_kwh": 3.5,
        },
        {
            "run_id": "r_n8",
            "campaign_id": "camp_v2",
            "application": "lammps",
            "workload": "lammps.lj",
            "system": "gke_h200",
            "env_hash": env_b,
            "params": json.dumps({"n_nodes": 8, "n_gpus": 32, "lr": 2e-3}),
            "status": "SUCCEEDED",
            "attempts": 1,
            "wall_sec": 30.0,
            "cost_usd": 60.0,
            "energy_kwh": 6.0,
        },
        {
            "run_id": "r_dom",
            "campaign_id": "camp_v2",
            "application": "lammps",
            "workload": "lammps.lj",
            "system": "gke_h200",
            "env_hash": env_b,
            "params": json.dumps({"n_nodes": 8, "n_gpus": 32, "lr": 5e-3}),
            "status": "SUCCEEDED",
            "attempts": 1,
            "wall_sec": 45.0,
            "cost_usd": 70.0,
            "energy_kwh": 7.0,
        },
    ]
    attempts = [
        {
            "campaign_id": "camp_v2",
            "run_id": "r_n2",
            "attempt": 1,
            "status": "WALLTIME_LIMIT",
            "nodes": ["node01", "node02"],
            "excluded_nodes": [],
            "fault_class": "WALLTIME_LIMIT",
        },
        {
            "campaign_id": "camp_v2",
            "run_id": "r_n2",
            "attempt": 2,
            "status": "SUCCEEDED",
            "nodes": ["node01", "node02"],
            "excluded_nodes": ["node09"],
        },
        {
            "campaign_id": "camp_v2",
            "run_id": "r_n8",
            "attempt": 1,
            "status": "SUCCEEDED",
            "nodes": ["node10", "node11"],
            "excluded_nodes": [],
        },
    ]
    metrics_summary = [
        {
            "campaign_id": "camp_v2",
            "run_id": "r_n2",
            "metric_name": "wall_time_sec",
            "value": 100.0,
            "context": "fom",
            "source": "regex",
        },
        {
            "campaign_id": "camp_v2",
            "run_id": "r_n2",
            "metric_name": "accuracy",
            "value": 0.80,
            "context": "eval",
            "source": "sdk",
        },
        {
            "campaign_id": "camp_v2",
            "run_id": "r_n2",
            "metric_name": "tokens_per_sec",
            "value": 40000.0,
            "context": "train",
            "source": "sdk",
        },
        {
            "campaign_id": "camp_v2",
            "run_id": "r_n4",
            "metric_name": "wall_time_sec",
            "value": 55.0,
            "context": "fom",
            "source": "regex",
        },
        {
            "campaign_id": "camp_v2",
            "run_id": "r_n4",
            "metric_name": "accuracy",
            "value": 0.90,
            "context": "eval",
            "source": "sdk",
        },
        {
            "campaign_id": "camp_v2",
            "run_id": "r_n4",
            "metric_name": "tokens_per_sec",
            "value": 80000.0,
            "context": "train",
            "source": "sdk",
        },
        {
            "campaign_id": "camp_v2",
            "run_id": "r_n8",
            "metric_name": "wall_time_sec",
            "value": 30.0,
            "context": "fom",
            "source": "regex",
        },
        {
            "campaign_id": "camp_v2",
            "run_id": "r_n8",
            "metric_name": "accuracy",
            "value": 0.94,
            "context": "eval",
            "source": "sdk",
        },
        {
            "campaign_id": "camp_v2",
            "run_id": "r_n8",
            "metric_name": "tokens_per_sec",
            "value": 160000.0,
            "context": "train",
            "source": "sdk",
        },
        {
            "campaign_id": "camp_v2",
            "run_id": "r_dom",
            "metric_name": "wall_time_sec",
            "value": 45.0,
            "context": "fom",
            "source": "regex",
        },
        {
            "campaign_id": "camp_v2",
            "run_id": "r_dom",
            "metric_name": "accuracy",
            "value": 0.85,
            "context": "eval",
            "source": "sdk",
        },
        {
            "campaign_id": "camp_v2",
            "run_id": "r_dom",
            "metric_name": "tokens_per_sec",
            "value": 90000.0,
            "context": "train",
            "source": "sdk",
        },
    ]
    # Overlapping rollback steps between attempt 1 (step 102) and attempt 2 (resumed step 100)
    metrics_timeseries = [
        {
            "campaign_id": "camp_v2",
            "run_id": "r_n2",
            "attempt": 1,
            "step": 100,
            "timestamp": "2026-11-19T10:00:00Z",
            "metric_name": "loss",
            "value": 2.5,
            "scope": "global",
        },
        {
            "campaign_id": "camp_v2",
            "run_id": "r_n2",
            "attempt": 1,
            "step": 101,
            "timestamp": "2026-11-19T10:01:00Z",
            "metric_name": "loss",
            "value": 2.4,
            "scope": "global",
        },
        {
            "campaign_id": "camp_v2",
            "run_id": "r_n2",
            "attempt": 1,
            "step": 102,
            "timestamp": "2026-11-19T10:02:00Z",
            "metric_name": "loss",
            "value": 9.9,
            "scope": "global",
        },
        {
            "campaign_id": "camp_v2",
            "run_id": "r_n2",
            "attempt": 2,
            "step": 101,
            "timestamp": "2026-11-19T10:10:00Z",
            "metric_name": "loss",
            "value": 2.35,
            "scope": "global",
        },
        {
            "campaign_id": "camp_v2",
            "run_id": "r_n2",
            "attempt": 2,
            "step": 102,
            "timestamp": "2026-11-19T10:11:00Z",
            "metric_name": "loss",
            "value": 2.20,
            "scope": "global",
        },
        {
            "campaign_id": "camp_v2",
            "run_id": "r_n2",
            "attempt": 2,
            "step": 103,
            "timestamp": "2026-11-19T10:12:00Z",
            "metric_name": "loss",
            "value": 2.10,
            "scope": "global",
        },
    ]
    assertions = [
        {
            "campaign_id": "camp_v2",
            "run_id": "r_n2",
            "assertion_name": "energy_ok",
            "scope": "run",
            "status": "PASS",
        },
        {
            "campaign_id": "camp_v2",
            "run_id": "r_n8",
            "assertion_name": "energy_ok",
            "scope": "run",
            "status": "FAIL",
        },
    ]
    artifacts = [
        {
            "campaign_id": "camp_v2",
            "run_id": "r_n2",
            "artifact_id": "art_1",
            "role": "model",
            "storage_mode": "cas",
            "sha256_or_fingerprint": "sha256:1111",
            "uri": "cas://sha256/1111",
            "status": "ACTIVE",
        },
        {
            "campaign_id": "camp_v2",
            "run_id": "r_n8",
            "artifact_id": "art_2",
            "role": "model",
            "storage_mode": "cas",
            "sha256_or_fingerprint": "sha256:2222",
            "uri": "cas://sha256/2222",
            "status": "ACTIVE",
        },
    ]
    return CampaignAnalysis.from_tables(
        campaigns=campaigns,
        runs=runs,
        attempts=attempts,
        metrics_summary=metrics_summary,
        metrics_timeseries=metrics_timeseries,
        assertions=assertions,
        artifacts=artifacts,
        prefer_duckdb=prefer_duckdb,
        peak_tflops_by_system={"gke_h200": {"bf16": 989.0}},
    )


# ---------------------------------------------------------------------------
# 1. DuckDB & SQLite Fallback Parity, Stitched Timeseries, Exports
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("prefer_duckdb", [True, False])
def test_query_duckdb_and_sqlite_fallback_and_stitched_timeseries(prefer_duckdb: bool) -> None:
    camp = _sample_v2_analysis(prefer_duckdb=prefer_duckdb)
    assert camp.engine_name == ("duckdb" if prefer_duckdb else "sqlite")

    # Query v_runs_wide
    rows = camp.query("SELECT run_id, pass_count, fail_count FROM v_runs_wide ORDER BY run_id")
    assert len(rows) == 4
    by_id = {r["run_id"]: r for r in rows}
    assert by_id["r_n2"]["pass_count"] == 1 and by_id["r_n8"]["fail_count"] == 1

    # Write/DDL SQL is strictly blocked
    with pytest.raises(UnsafeQueryError):
        camp.query("DELETE FROM runs")

    # v_timeseries_stitched eliminates rollback duplicate steps (attempt 2 supersedes attempt 1!)
    ts_rows = camp.timeseries(
        metrics=["loss"], run_ids=["r_n2"], concat_attempts=True, backend="records"
    )
    steps = [r["step"] for r in ts_rows]
    assert steps == [100, 101, 102, 103]
    val_by_step = {r["step"]: r["value"] for r in ts_rows}
    assert val_by_step[101] == pytest.approx(2.35)
    assert val_by_step[102] == pytest.approx(2.20)

    # Arrow and Pandas exports
    arrow_tbl = camp.to_arrow("v_runs_wide")
    assert arrow_tbl.num_rows == 4
    pdf = camp.to_pandas("v_runs_wide")
    assert len(pdf) == 4
    camp.close()


# ---------------------------------------------------------------------------
# 2. Scaling Efficiency (Karp-Flatt), MFU/HFU, Pareto Frontier (2D & 3D), 5-Axis Diff
# ---------------------------------------------------------------------------


def test_scaling_mfu_pareto_and_five_axis_diff() -> None:
    camp = _sample_v2_analysis()

    # Scaling efficiency + Karp-Flatt serial fraction (p = N / N_0)
    sdf = camp.scaling_efficiency(
        "wall_time_sec",
        scale_param="n_nodes",
        mode="strong",
        higher_is_better=False,
        group_by=("workload", "system"),
        baseline_scale=2,
    )
    row_n4 = sdf[sdf["scale_value"] == 4.0].iloc[0]
    assert row_n4["ideal_speedup"] == pytest.approx(2.0)
    assert row_n4["actual_speedup"] == pytest.approx(100.0 / 55.0)
    assert row_n4["efficiency"] == pytest.approx((100.0 / 55.0) / 2.0)
    assert row_n4["karp_flatt_serial_fraction"] == pytest.approx(0.1, rel=1e-4)

    # MFU + HFU + $/1M tokens + J/token
    mdf = camp.mfu_summary(
        tokens_per_sec_metric="tokens_per_sec",
        model_flops_per_token=6e10,  # 10B dense approx
        accel_count_param="n_gpus",
        dtype="bf16",
        activation_checkpointing=True,
    )
    r_n2_mfu = mdf[mdf["run_id"] == "r_n2"].iloc[0]
    expected_tflops = (40000.0 * 6e10) / (1e12 * 8.0)  # 300 TFLOP/s
    assert r_n2_mfu["achieved_tflops_per_accel"] == pytest.approx(expected_tflops)
    assert r_n2_mfu["mfu_pct"] == pytest.approx(100.0 * expected_tflops / 989.0)
    assert r_n2_mfu["hfu_pct"] == pytest.approx(r_n2_mfu["mfu_pct"] * (4.0 / 3.0))
    assert r_n2_mfu["usd_per_1m_tokens"] == pytest.approx(
        20.0 / 4.0
    )  # 40k * 100s = 4M tokens -> $5/1M
    assert r_n2_mfu["joules_per_token"] == pytest.approx((2.0 * 3.6e6) / 4e6)

    # 2D Pareto: min cost_usd, max accuracy; r_dom dominated by r_n4 and r_n8
    pres = camp.pareto_frontier("cost_usd", "accuracy", minimize_x=True, maximize_y=True)
    assert set(pres.frontier_run_ids) == {"r_n2", "r_n4", "r_n8"}
    assert "r_dom" not in pres.frontier_run_ids
    assert pres.knee_run_id == "r_n4"
    assert pres.hypervolume is not None and pres.hypervolume > 0.0

    # 3D Pareto frontier with extra objective + constraint
    pres_3d = camp.pareto_frontier(
        "cost_usd",
        "accuracy",
        minimize_x=True,
        maximize_y=True,
        extra_objectives=[("wall_time_sec", "min")],
        constraints={"accuracy": ">= 0.85"},
        ref_point=(100.0, 0.5, 200.0),
    )
    assert set(pres_3d.frontier_run_ids) == {"r_n4", "r_n8"}
    assert pres_3d.hypervolume is not None and pres_3d.hypervolume > 0.0

    # 5-axis structural run diff
    d = camp.diff_runs("r_n2", "r_n8")
    assert d.environment["identical"] is False
    assert d.ir_and_params["changed"]["n_nodes"] == {"run_a": 2, "run_b": 8}
    assert d.assertions_and_artifacts["assertion_flips"]["energy_ok"] == {
        "run_a": "PASS",
        "run_b": "FAIL",
    }
    assert "model" in d.assertions_and_artifacts["artifact_fingerprint_changes"]
    assert "### Ramble 5-Axis Run Diff" in d.format_markdown()
    assert "1. IR & Parameters" in d.format_text()

    # Identical env_hash short-circuit
    d_same_env = camp.diff_runs("r_n2", "r_n4")
    assert d_same_env.environment["identical"] is True
    assert d_same_env.environment["summary"].startswith("IDENTICAL")
    camp.close()


# ---------------------------------------------------------------------------
# 3. v1 Results Union, compare_with_v1 (INV-5), and to_thicket(join_params=True)
# ---------------------------------------------------------------------------


def test_v1_union_compare_and_thicket_integration(tmp_path: Path) -> None:
    v1_json = tmp_path / "hist_v1.json"
    v1_json.write_text(
        json.dumps(
            {
                "experiments": [
                    {
                        "name": f"v1_exp_{i}",
                        "application_name": "lammps",
                        "workload_name": "lj",
                        "EXPERIMENT_STATUS": "SUCCESS",
                        "RAMBLE_VARIABLES": {"n_nodes": 4},
                        "CONTEXTS": [
                            {"name": "null", "foms": [{"name": "throughput", "value": str(v)}]}
                        ],
                    }
                    for i, v in enumerate([1000.0, 1005.0, 995.0, 1002.0, 998.0])
                ]
            }
        ),
        encoding="utf-8",
    )

    hist_v1 = load_v1_results(v1_json, reader="json_v1")
    assert hist_v1.schema_origin == "v1_results_db"

    curr_v2 = CampaignAnalysis.from_tables(
        runs=[
            {
                "run_id": f"v2_{i}",
                "campaign_id": "camp_2",
                "workload": "lammps.lj",
                "system": "h200",
                "env_hash": "sha256:" + "c" * 64,
                "params": json.dumps({"n_nodes": 4}),
                "status": "SUCCEEDED",
                "attempts": 1,
            }
            for i in range(5)
        ],
        metrics_summary=[
            {
                "campaign_id": "camp_2",
                "run_id": f"v2_{i}",
                "metric_name": "throughput",
                "value": v,
                "context": "fom",
                "source": "regex",
            }
            for i, v in enumerate([900.0, 905.0, 895.0, 902.0, 898.0])
        ],
    )

    # union_with produces mixed schema_origin combining both v1 + v2 runs
    combined = curr_v2.union_with(hist_v1)
    assert combined.schema_origin == "mixed"
    assert len(combined.to_records("runs")) == 10

    # load_many works across handles
    combined2 = load_many([curr_v2, hist_v1])
    assert len(combined2.to_records("runs")) == 10

    # compare_with_v1 matches ramble.verify.stats bit-for-bit (INV-5)
    diff = curr_v2.compare_with_v1(
        hist_v1,
        metrics=["throughput"],
        method="welch_t",
        max_regression_pct=3.0,
        group_by=("workload",),
    )
    assert len(diff.rows) == 1
    assert diff.rows[0]["status"] == "FAIL"
    direct_stat = welch_t_test(
        [1000.0, 1005.0, 995.0, 1002.0, 998.0],
        [900.0, 905.0, 895.0, 902.0, 898.0],
        direction="higher_is_better",
        max_regression_pct=3.0,
    )
    assert diff.rows[0]["p_value"] == pytest.approx(direct_stat.p_value)
    assert diff.rows[0]["delta_pct"] == pytest.approx(direct_stat.delta_pct)

    # Kineto trace parser + to_thicket(join_params=True) via mock Thicket module
    trace_file = tmp_path / "kineto.json"
    trace_file.write_text(
        json.dumps(
            {
                "traceEvents": [
                    {"name": "ncclKernel_AllReduce", "cat": "kernel", "ph": "X", "dur": 45000},
                    {"name": "aten::mm", "cat": "cuda_op", "ph": "X", "dur": 12000},
                ]
            }
        ),
        encoding="utf-8",
    )
    ops = parse_kineto_trace(trace_file)
    assert ops[0]["name"] == "ncclKernel_AllReduce"
    assert ops[0]["comm_time"] == pytest.approx(0.045)

    class _FakeThicketObj:
        def __init__(self, traces: Any) -> None:
            self.traces = traces
            self.metadata: list[dict[str, Any]] = []

    class _FakeThicketClass:
        @staticmethod
        def from_ramble_traces(traces: Any) -> _FakeThicketObj:
            return _FakeThicketObj(traces)

    class _FakeThicketMod:
        Thicket = _FakeThicketClass

    camp_prof = CampaignAnalysis.from_tables(
        runs=[
            {
                "run_id": "prof_r1",
                "campaign_id": "camp_p",
                "workload": "gpt.train",
                "system": "h200",
                "env_hash": "sha256:" + "d" * 64,
                "params": json.dumps({"n_nodes": 8}),
                "status": "SUCCEEDED",
                "attempts": 1,
            }
        ],
        metrics_summary=[
            {"campaign_id": "camp_p", "run_id": "prof_r1", "metric_name": "mfu", "value": 0.52}
        ],
        artifacts=[
            {
                "campaign_id": "camp_p",
                "run_id": "prof_r1",
                "artifact_id": "tr1",
                "role": "trace_kineto",
                "uri": f"file://{trace_file}",
                "status": "ACTIVE",
            }
        ],
    )
    th = camp_prof.to_thicket(join_params=True, thicket_module=_FakeThicketMod)
    assert len(th.metadata) == 1
    assert th.metadata[0]["param.n_nodes"] == 8
    assert th.metadata[0]["metric.mfu"] == pytest.approx(0.52)

    # Without thicket installed, raises actionable ImportError
    with pytest.raises(ImportError, match="llnl-thicket"):
        camp_prof.to_thicket(join_params=True)

    # TUI sparkline & table formatting
    spark = render_sparkline([1.0, 2.0, 4.0, 8.0])
    assert len(spark) == 4 and spark[0] == "▁" and spark[-1] == "█"
    tbl_txt = format_query_results(["a", "b"], [{"a": 1, "b": "x"}], fmt="table")
    assert "a | b" in tbl_txt
    csv_txt = format_query_results(["a", "b"], [{"a": 1, "b": "x"}], fmt="csv")
    assert "a,b" in csv_txt

    # Live watch dashboard rendering from StateStore snapshot
    st = InMemoryStateStore()
    from datetime import datetime, timezone

    from ramble.campaign import EventType, StateEvent
    from ramble.ir import generate_uuidv7

    cid_w = generate_uuidv7()
    st.append_event(
        StateEvent(
            event_id=generate_uuidv7(),
            campaign_id=cid_w,
            event_type=EventType.CAMPAIGN_CREATED,
            timestamp_utc=datetime.now(timezone.utc),
            producer_id="p",
            producer_seq=1,
            payload={"name": "demo", "mode": "policy"},
        )
    )
    st.append_event(
        StateEvent(
            event_id=generate_uuidv7(),
            campaign_id=cid_w,
            event_type=EventType.RUN_STARTED,
            timestamp_utc=datetime.now(timezone.utc),
            producer_id="p",
            producer_seq=2,
            run_id="trial_1",
            attempt=1,
        )
    )
    snap_w = st.get_campaign_snapshot(cid_w)
    dash = render_watch_dashboard(
        snap_w, metric_name="loss", metrics_history={"trial_1": [3.0, 2.0, 1.5]}
    )
    assert "Ramble Watch" in dash and "trial_1" in dash

    # Load from Parquet lakehouse directory on disk
    import pyarrow as pa
    import pyarrow.parquet as pq

    lh_dir = (
        tmp_path / "ws" / ".ramble" / "lakehouse" / "tables" / "v2" / "runs" / "campaign_id=c1"
    )
    lh_dir.mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "schema_version": "2.0.0",
                    "run_id": "pq_r1",
                    "campaign_id": "c1",
                    "workload": "w1",
                    "system": "s1",
                    "env_hash": "sha256:" + "0" * 64,
                    "params": "{}",
                    "status": "SUCCEEDED",
                    "attempts": 1,
                }
            ]
        ),
        lh_dir / "part-0.parquet",
    )
    loaded = load(tmp_path / "ws")
    assert len(loaded.to_records("runs")) == 1
    assert loaded.to_records("runs")[0]["run_id"] == "pq_r1"
    loaded.close()


# ---------------------------------------------------------------------------
# 4. Read-Only Local `ramble ui` HTTP Server (Security, LTTB, Unix Socket 0600)
# ---------------------------------------------------------------------------


def test_ramble_ui_server_security_endpoints_lttb_and_unix_socket(tmp_path: Path) -> None:
    camp = _sample_v2_analysis()

    # Refuses non-loopback 0.0.0.0 bind by default
    with pytest.raises(ValueError, match="Refusing to bind non-loopback"):
        RambleUIServer(camp, host="0.0.0.0", port=0)

    # LTTB downsampling reduces 5000 points to <= 200 preserving endpoints
    dense = [(float(i), float((i % 50) ** 2)) for i in range(5000)]
    down = lttb_downsample(dense, max_points=200)
    assert len(down) == 200
    assert down[0] == dense[0] and down[-1] == dense[-1]

    # TCP Loopback Server with ephemeral 256-bit bearer token
    with RambleUIServer(camp, host="127.0.0.1", port=0) as srv:
        base = f"http://127.0.0.1:{srv.port}"

        # Unauthorized request MUST return 403 Forbidden
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(f"{base}/api/runs", timeout=5)  # noqa: S310
        assert exc_info.value.code == 403

        # Wrong token MUST return 403 Forbidden
        with pytest.raises(urllib.error.HTTPError) as exc_info2:
            urllib.request.urlopen(f"{base}/api/runs?token=wrong", timeout=5)  # noqa: S310
        assert exc_info2.value.code == 403

        # Valid Bearer header succeeds on HTML & JSON endpoints
        req_html = urllib.request.Request(
            f"{base}/", headers={"Authorization": f"Bearer {srv.token}"}
        )
        with urllib.request.urlopen(req_html, timeout=5) as resp:  # noqa: S310
            assert resp.status == 200
            html_body = resp.read().decode("utf-8")
            assert "Ramble 2.0 Local Explorer" in html_body

        req_ts = urllib.request.Request(
            f"{base}/api/timeseries?run_id=r_n2&metric=loss&max_points=10",
            headers={"Authorization": f"Bearer {srv.token}"},
        )
        with urllib.request.urlopen(req_ts, timeout=5) as resp:  # noqa: S310
            ts_data = json.loads(resp.read().decode("utf-8"))
            assert len(ts_data["series"]) == 1
            assert len(ts_data["series"][0]["points"]) == 4

        # Read-only POST /api/query succeeds for SELECT
        req_q = urllib.request.Request(
            f"{base}/api/query",
            data=json.dumps({"sql": "SELECT run_id FROM runs ORDER BY run_id"}).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {srv.token}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(req_q, timeout=5) as resp:  # noqa: S310
            q_data = json.loads(resp.read().decode("utf-8"))
            assert len(q_data["rows"]) == 4

        # Mutating SQL rejected with 403 Forbidden
        req_bad_sql = urllib.request.Request(
            f"{base}/api/query",
            data=json.dumps({"sql": "DROP TABLE runs"}).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {srv.token}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_sql:
            urllib.request.urlopen(req_bad_sql, timeout=5)  # noqa: S310
        assert exc_sql.value.code == 403

        # DELETE method rejected with 405 Method Not Allowed
        req_del = urllib.request.Request(
            f"{base}/api/runs",
            headers={"Authorization": f"Bearer {srv.token}"},
            method="DELETE",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_del:
            urllib.request.urlopen(req_del, timeout=5)  # noqa: S310
        assert exc_del.value.code == 405

    # Unix Domain Socket mode enforces chmod 0600 and serves authenticated requests
    # Use a short /tmp path because macOS AF_UNIX sun_path limit is 104 bytes.
    import tempfile

    with tempfile.TemporaryDirectory(dir="/tmp", prefix="rui_") as short_dir:
        sock_path = Path(short_dir) / "ui.sock"
        with RambleUIServer(camp, unix_socket=sock_path) as usrv:
            mode = stat.S_IMODE(os.stat(sock_path).st_mode)
            assert mode == 0o600

            class _UnixHTTPConnection(http.client.HTTPConnection):
                def connect(self) -> None:
                    self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    self.sock.connect(str(sock_path))

            conn = _UnixHTTPConnection("localhost")
            conn.request("GET", "/api/health", headers={"Authorization": f"Bearer {usrv.token}"})
            resp = conn.getresponse()
            assert resp.status == 200
            body = json.loads(resp.read().decode("utf-8"))
            assert body["read_only"] is True
            conn.close()

    camp.close()
    assert hasattr(ra, "CampaignAnalysis")


# ---------------------------------------------------------------------------
# 5. Live LakehouseWriter SQLite Fallback Views, Parquet Manifest/Dedup & Views
# ---------------------------------------------------------------------------


def test_lakehouse_sqlite_fallback_views_parquet_manifest_and_dedup(tmp_path: Path) -> None:
    from ramble.lakehouse import LakehouseWriter

    # 1. SQLite fallback exposes deduplicated canonical tables as SQLite VIEWs over raw_*
    sqlite_lh = tmp_path / "lh_sqlite"
    writer_sq = LakehouseWriter(sqlite_lh, force_sqlite_only=True)
    writer_sq.append_rows(
        "campaigns",
        [
            {
                "campaign_id": "c_sq",
                "name": "sq_camp",
                "mode": "matrix",
                "ir_json": "{}",
                "state_store_uri": "file:///tmp/sq_state",
                "status": "SUCCEEDED",
            }
        ],
    )
    writer_sq.append_rows(
        "runs",
        [
            {
                "campaign_id": "c_sq",
                "run_id": "r1",
                "application": "lammps",
                "workload": "lj",
                "system": "local",
                "env_hash": "sha256:0001",
                "params": "{}",
                "status": "RUNNING",
                "attempts": 1,
                "updated_at": "2026-11-19T00:00:01Z",
            },
            {
                "campaign_id": "c_sq",
                "run_id": "r1",
                "application": "lammps",
                "workload": "lj",
                "system": "local",
                "env_hash": "sha256:0001",
                "params": "{}",
                "status": "SUCCEEDED",
                "attempts": 1,
                "updated_at": "2026-11-19T00:00:05Z",
            },
        ],
    )
    writer_sq.append_rows(
        "metrics_summary",
        [
            {
                "campaign_id": "c_sq",
                "run_id": "r1",
                "attempt": 1,
                "metric_name": "fom_tps",
                "value": 123.5,
                "context": "fom",
                "source": "regex",
                "recorded_at": "2026-11-19T00:00:05Z",
            }
        ],
    )

    for prefer_duckdb in (False, True):
        ca_sq = ra.load(sqlite_lh, prefer_duckdb=prefer_duckdb)
        try:
            runs = ca_sq.to_records("runs")
            assert len(runs) == 1
            assert runs[0]["run_id"] == "r1"
            assert runs[0]["status"] == "SUCCEEDED"
            wide = ca_sq.to_records("v_runs_wide")
            assert len(wide) == 1
            mmap = wide[0]["metrics_map"]
            parsed = json.loads(mmap) if isinstance(mmap, str) else dict(mmap)
            assert parsed == {"fom_tps": pytest.approx(123.5)}
        finally:
            ca_sq.close()

    # 2. Parquet loader honors _manifest.json (skipping superseded parts) and deduplicates rows
    pq_lh = tmp_path / "lh_parquet"
    writer_pq = LakehouseWriter(pq_lh)
    writer_pq.append_rows(
        "campaigns",
        [
            {
                "campaign_id": "c_pq",
                "name": "pq_camp",
                "mode": "matrix",
                "ir_json": "{}",
                "state_store_uri": "file:///tmp/pq_state",
                "status": "SUCCEEDED",
            }
        ],
    )
    writer_pq.append_rows(
        "runs",
        [
            {
                "campaign_id": "c_pq",
                "run_id": "r1",
                "application": "lammps",
                "workload": "lj",
                "system": "local",
                "env_hash": "sha256:0002",
                "params": "{}",
                "status": "RUNNING",
                "attempts": 1,
                "updated_at": "2026-11-19T00:00:01Z",
            }
        ],
    )
    writer_pq.append_rows(
        "runs",
        [
            {
                "campaign_id": "c_pq",
                "run_id": "r1",
                "application": "lammps",
                "workload": "lj",
                "system": "local",
                "env_hash": "sha256:0002",
                "params": "{}",
                "status": "SUCCEEDED",
                "attempts": 1,
                "updated_at": "2026-11-19T00:00:05Z",
            }
        ],
    )
    # Write a bogus part that is then superseded in _manifest.json (still present on disk!)
    superseded_paths = writer_pq.append_rows(
        "runs",
        [
            {
                "campaign_id": "c_pq",
                "run_id": "r_superseded",
                "application": "lammps",
                "workload": "lj",
                "system": "local",
                "env_hash": "sha256:0002",
                "params": "{}",
                "status": "FAILED",
                "attempts": 1,
                "updated_at": "2026-11-19T00:00:09Z",
            }
        ],
    )
    runs_dir = pq_lh / "tables" / "v2" / "runs"
    manifest_path = runs_dir / "_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sup_rel = superseded_paths[0].relative_to(runs_dir).as_posix()
    manifest["files"] = [f for f in manifest["files"] if f != sup_rel]
    manifest["superseded_files"].append({"path": sup_rel, "superseded_at": 1700000000.0})
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    ca_pq = ra.load(pq_lh)
    try:
        pq_runs = ca_pq.to_records("runs")
        assert len(pq_runs) == 1
        assert pq_runs[0]["run_id"] == "r1"
        assert pq_runs[0]["status"] == "SUCCEEDED"
    finally:
        ca_pq.close()


@pytest.mark.parametrize("prefer_duckdb", [True, False])
def test_v_runs_wide_latest_attempt_metrics_map_and_v1_export_filter(
    prefer_duckdb: bool,
) -> None:
    from ramble.analyze.backend import AnalyticalDataset

    ds = AnalyticalDataset(
        campaigns=[
            {"campaign_id": "c_v", "name": "view_parity", "mode": "matrix", "status": "SUCCEEDED"}
        ],
        runs=[
            {
                "campaign_id": "c_v",
                "run_id": "r1",
                "application": "train",
                "workload": "llm",
                "experiment_name": "exp_r1",
                "system": "gpu_a",
                "env_hash": "sha256:aaa",
                "status": "SUCCEEDED",
                "attempts": 2,
            },
            {
                "campaign_id": "c_v",
                "run_id": "r2",
                "application": "train",
                "workload": "llm",
                "experiment_name": "exp_r2",
                "system": "gpu_a",
                "env_hash": "sha256:aaa",
                "status": "SUCCEEDED",
                "attempts": 1,
            },
            {
                "campaign_id": "c_v",
                "run_id": "r_staging",
                "application": "train",
                "workload": "llm",
                "experiment_name": "exp_staging",
                "system": "gpu_a",
                "env_hash": "sha256:aaa",
                "status": "STAGING",
                "attempts": 0,
            },
            {
                "campaign_id": "c_v",
                "run_id": "r_canceled",
                "application": "train",
                "workload": "llm",
                "experiment_name": "exp_canceled",
                "system": "gpu_a",
                "env_hash": "sha256:aaa",
                "status": "CANCELED",
                "attempts": 0,
            },
            {
                "campaign_id": "c_v",
                "run_id": "r_null_status",
                "application": "train",
                "workload": "llm",
                "experiment_name": "exp_null",
                "system": "gpu_a",
                "env_hash": "sha256:aaa",
                "status": None,
                "attempts": 0,
            },
        ],
        attempts=[
            {
                "campaign_id": "c_v",
                "run_id": "r1",
                "attempt": 1,
                "status": "PREEMPTED",
                "scheduler_job_id": "job_999",
                "fault_class": "PREEMPTED",
                "queue_wait_sec": 10.0,
            },
            {
                "campaign_id": "c_v",
                "run_id": "r1",
                "attempt": 2,
                "status": "SUCCEEDED",
                "scheduler_job_id": "job_100",
                "fault_class": None,
                "queue_wait_sec": 5.0,
            },
        ],
        metrics_summary=[
            {
                "campaign_id": "c_v",
                "run_id": "r1",
                "attempt": 1,
                "metric_name": "throughput",
                "value": 40.0,
                "context": "fom",
                "source": "regex",
                "recorded_at": "2026-11-19T00:00:01Z",
            },
            {
                "campaign_id": "c_v",
                "run_id": "r1",
                "attempt": 2,
                "metric_name": "throughput",
                "value": 45.0,
                "context": "fom",
                "source": "regex",
                "recorded_at": "2026-11-19T00:00:05Z",
            },
            {
                "campaign_id": "c_v",
                "run_id": "r1",
                "attempt": 2,
                "metric_name": "val_loss",
                "value": 0.12,
                "context": "eval",
                "source": "sdk",
                "recorded_at": "2026-11-19T00:00:05Z",
            },
            {
                "campaign_id": "c_v",
                "run_id": "r1",
                "attempt": 2,
                "metric_name": "gpu_temp",
                "value": 74.0,
                "context": "hw",
                "source": "nvml",
                "recorded_at": "2026-11-19T00:00:05Z",
            },
        ],
    )
    ca = CampaignAnalysis(ds, prefer_duckdb=prefer_duckdb)
    try:
        wide_by_id = {r["run_id"]: r for r in ca.to_records("v_runs_wide")}
        r1 = wide_by_id["r1"]
        r2 = wide_by_id["r2"]
        assert r1["max_attempt"] == 2
        assert r1["last_scheduler_job_id"] == "job_100"
        assert r1["last_fault_class"] is None
        assert r1["total_queue_wait_sec"] == pytest.approx(15.0)
        mmap_raw = r1["metrics_map"]
        mmap = json.loads(mmap_raw) if isinstance(mmap_raw, str) else dict(mmap_raw)
        assert mmap == {
            "gpu_temp": pytest.approx(74.0),
            "throughput": pytest.approx(45.0),
            "val_loss": pytest.approx(0.12),
        }
        assert r2["metrics_map"] is None

        # v_v1_results_export MUST filter metrics_summary to context IN ('fom', 'eval', 'train')
        # and map STAGING -> 'SETUP' (matching ramble.lakehouse canonical views).
        v1_rows = ca.to_records("v_v1_results_export")
        r1_foms = {r["fom_name"] for r in v1_rows if r["run_id"] == "r1" and r["fom_name"]}
        assert r1_foms == {"throughput", "val_loss"}
        assert "gpu_temp" not in r1_foms
        v1_status_by_run = {r["run_id"]: r["ramble_status"] for r in v1_rows}
        assert v1_status_by_run["r1"] == "SUCCESS"
        assert v1_status_by_run["r_staging"] == "SETUP"
        assert v1_status_by_run["r_canceled"] == "CANCELED"
        assert v1_status_by_run["r_null_status"] == "UNRESOLVED"

        # v_active_runs MUST exclude CANCELED runs while keeping active and NULL-status rows
        active_ids = {r["run_id"] for r in ca.to_records("v_active_runs")}
        assert active_ids == {"r1", "r2", "r_staging", "r_null_status"}
        assert "r_canceled" not in active_ids
        q_active = ca.query("SELECT run_id, status FROM v_active_runs ORDER BY run_id")
        assert [r["run_id"] for r in q_active] == ["r1", "r2", "r_null_status", "r_staging"]
    finally:
        ca.close()
