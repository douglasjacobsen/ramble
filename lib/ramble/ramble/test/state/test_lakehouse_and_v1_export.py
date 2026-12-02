# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Comprehensive tests for `ramble.lakehouse` (7 Parquet tables, 6 DuckDB views,
SQLite fallback, Tier A v1 Results DB zero-schema-change contract, and Dual Materialization)."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone

import jsonschema
import pytest

import ramble.uploader
from ramble.artifacts import ArtifactRole, HybridArtifactRegistry
from ramble.ir import (
    CampaignIR,
    CampaignMode,
    EnvironmentStackIR,
    ExecutableIR,
    ExperimentIR,
    LayerIR,
    LayerKind,
    MaterializationMode,
    SystemProfileIR,
    WorkloadIR,
    compute_env_hash,
    dumps_ir,
    generate_ulid,
)
from ramble.lakehouse import (
    ALL_TABLE_SCHEMAS,
    TABLE_NAMES,
    VIEW_NAMES,
    LakehouseCatalog,
    LakehouseWriter,
    MaterializationConfig,
    SqliteFallbackCatalog,
    clean_materialized_dirs,
    finalize_attempt_scratch,
    materialize_frontier_eager,
    materialize_frontier_lazy,
    materialize_run_on_demand,
    open_catalog,
    project_v1_results,
    prune_superseded_staging,
    resolve_experiment_run_dir,
    resolve_materialization_mode,
    resolve_scratch_root,
    retire_superseded_staging_campaigns,
    stage_attempt_scratch,
)
from ramble.schema.db import db_schema_version
from ramble.schema.experiment import experiment_schema, experiment_schema_version
from ramble.schema.experiments_metadata import (
    experiments_metadata_schema,
    experiments_metadata_schema_version,
)
from ramble.schema.fom import fom_schema, fom_schema_version
from ramble.schema.metadata import metadata_schema, metadata_schema_version
from ramble.schema.software_db import software_db_schema, software_db_schema_version
from ramble.state import FileStateStore


def _populate_sample_lakehouse(writer: LakehouseWriter, cid: str) -> tuple[str, str]:
    """Populate all 7 Lakehouse tables including a walltime-chained retry & a hw-only run."""
    t0 = datetime(2026, 11, 19, 14, 0, 0, tzinfo=timezone.utc)
    r_fom = generate_ulid()
    r_hw_only = generate_ulid()

    v1_compat = {
        "workspace_hash": "ws_hash_abc12345",
        "benchpark_metadata": {"site": "frontier_lab", "cluster": "h200"},
        "software": {
            "spack": [
                {
                    "name": "gromacs",
                    "version": "2024.3",
                    "compiler": "gcc",
                    "compiler_version": "12.2.0",
                    "target": "zen4",
                    "variants": "+mpi+cuda",
                }
            ]
        },
    }
    camp_ir_json = json.dumps(
        {"schema_version": "2.0.0", "campaign_id": cid, "v1_compat": v1_compat}
    )

    writer.append_rows(
        "campaigns",
        [
            {
                "campaign_id": cid,
                "name": "bench_ws_v2",
                "mode": "matrix",
                "ir_json": camp_ir_json,
                "state_store_uri": "file:///tmp/state",
                "git_sha": "abcdef1234567890",
                "git_dirty": False,
                "created_at": t0,
                "updated_at": t0 + timedelta(minutes=10),
                "status": "SUCCEEDED",
                "tags": {"suite": "smoke", "release": "2.0"},
            }
        ],
    )

    writer.append_rows(
        "runs",
        [
            {
                "run_id": r_fom,
                "campaign_id": cid,
                "application": "gromacs",
                "workload": "water_gmx50",
                "experiment_name": "gromacs.water_gmx50.n2",
                "system": "h200_slurm",
                "env_hash": "sha256:" + "a" * 64,
                "params": {"n_nodes": 2, "processes_per_node": 4, "n_ranks": 8, "n_threads": 2},
                "status": "SUCCEEDED",
                "attempts": 2,
                "start_ts": t0,
                "end_ts": t0 + timedelta(minutes=5),
                "wall_sec": 300.0,
                "cost_usd": 12.5,
                "energy_kwh": 2.4,
                "materialize_mode": "lazy",
                "tags": {"tier": "perf"},
                "updated_at": t0 + timedelta(minutes=5),
            },
            {
                # Hardware-only run: has ONLY context='hw' summary metrics!
                # Tests met_v1 CTE ensuring hw-only runs are NOT dropped in v_v1_results_export!
                "run_id": r_hw_only,
                "campaign_id": cid,
                "application": None,  # inline workload with NULL application
                "workload": "gpu_burn_inline",
                "experiment_name": "gpu_burn_inline.r1",
                "system": "h200_slurm",
                "env_hash": "sha256:" + "b" * 64,
                "params": {"n_nodes": 1, "processes_per_node": 1, "n_ranks": 1, "n_threads": 1},
                "status": "SUCCEEDED",
                "attempts": 1,
                "start_ts": t0,
                "end_ts": t0 + timedelta(minutes=2),
                "wall_sec": 120.0,
                "materialize_mode": "ephemeral",
                "updated_at": t0 + timedelta(minutes=2),
            },
        ],
    )

    # Attempt 1 preempted at step 150, Attempt 2 resumed from step 100 and succeeded
    writer.append_rows(
        "attempts",
        [
            {
                "campaign_id": cid,
                "run_id": r_fom,
                "attempt": 1,
                "status": "PREEMPTED",
                "scheduler_job_id": "slurm-1001",
                "scheduler_backend": "slurm",
                "nodes": ["node01", "node02"],
                "excluded_nodes": [],
                "exit_code": 143,
                "fault_class": "PREEMPTED",
                "fault_detail": "spot preemption",
                "start_ts": t0,
                "end_ts": t0 + timedelta(minutes=2),
                "queue_wait_sec": 15.0,
                "wall_sec": 120.0,
                "checkpoint_ref": "gs://ckpt/step_100",
                "updated_at": t0 + timedelta(minutes=2),
            },
            {
                "campaign_id": cid,
                "run_id": r_fom,
                "attempt": 2,
                "status": "SUCCEEDED",
                "scheduler_job_id": "slurm-1002",
                "scheduler_backend": "slurm",
                "nodes": ["node03", "node04"],
                "excluded_nodes": ["node01"],
                "exit_code": 0,
                "start_ts": t0 + timedelta(minutes=2, seconds=30),
                "end_ts": t0 + timedelta(minutes=5),
                "queue_wait_sec": 10.0,
                "wall_sec": 150.0,
                "checkpoint_ref": "gs://ckpt/step_200",
                "updated_at": t0 + timedelta(minutes=5),
            },
        ],
    )

    writer.append_rows(
        "metrics_summary",
        [
            {
                "campaign_id": cid,
                "run_id": r_fom,
                "attempt": 2,
                "metric_name": "ns_per_day",
                "value": 142.75,
                "value_str": None,
                "unit": "ns/day",
                "context": "fom",
                "source": "regex",
                "fom_context": "null",
                "fom_type": "THROUGHPUT",
                "higher_is_better": True,
                "recorded_at": t0 + timedelta(minutes=5),
            },
            {
                "campaign_id": cid,
                "run_id": r_fom,
                "attempt": 2,
                "metric_name": "machine-type",
                "value": None,
                "value_str": "a3-highgpu-8g",
                "unit": "",
                "context": "fom",
                "source": "regex",
                "fom_context": "sysinfo",
                "fom_type": "INFO",
                "higher_is_better": None,
                "recorded_at": t0 + timedelta(minutes=5),
            },
            {
                # Hardware-only metric on r_hw_only (excluded by met_v1, run still preserved!)
                "campaign_id": cid,
                "run_id": r_hw_only,
                "attempt": 1,
                "metric_name": "hw.energy_kwh",
                "value": 0.95,
                "unit": "kWh",
                "context": "hw",
                "source": "parser",
                "recorded_at": t0 + timedelta(minutes=2),
            },
        ],
    )

    # Rolled-back steps on attempt 1 (step 100=2.0) superseded by attempt 2 (step 100=1.9)
    writer.append_rows(
        "metrics_timeseries",
        [
            {
                "campaign_id": cid,
                "run_id": r_fom,
                "attempt": 1,
                "step": 50,
                "timestamp": t0 + timedelta(seconds=30),
                "wall_rel_sec": 30.0,
                "metric_name": "loss",
                "value": 2.5,
                "context": "train",
                "source": "sdk",
                "scope": "global",
            },
            {
                "campaign_id": cid,
                "run_id": r_fom,
                "attempt": 1,
                "step": 100,
                "timestamp": t0 + timedelta(seconds=60),
                "wall_rel_sec": 60.0,
                "metric_name": "loss",
                "value": 2.0,
                "context": "train",
                "source": "sdk",
                "scope": "global",
            },
            {
                "campaign_id": cid,
                "run_id": r_fom,
                "attempt": 2,
                "step": 100,
                "timestamp": t0 + timedelta(seconds=180),
                "wall_rel_sec": 60.0,
                "metric_name": "loss",
                "value": 1.9,
                "context": "train",
                "source": "sdk",
                "scope": "global",
            },
            {
                "campaign_id": cid,
                "run_id": r_fom,
                "attempt": 2,
                "step": 150,
                "timestamp": t0 + timedelta(seconds=240),
                "wall_rel_sec": 120.0,
                "metric_name": "loss",
                "value": 1.2,
                "context": "train",
                "source": "sdk",
                "scope": "global",
            },
        ],
    )

    writer.append_rows(
        "assertions",
        [
            {
                "assertion_id": generate_ulid(),
                "run_id": r_fom,
                "campaign_id": cid,
                "assertion_name": "throughput_floor",
                "assertion_type": "fom_comparison",
                "scope": "run",
                "status": "PASS",
                "metric_name": "ns_per_day",
                "observed": 142.75,
                "expected": 100.0,
                "evaluated_at": t0 + timedelta(minutes=5),
            }
        ],
    )

    writer.append_rows(
        "artifacts",
        [
            {
                "artifact_id": "art-ckpt-old",
                "campaign_id": cid,
                "run_id": r_fom,
                "attempt": 1,
                "name": "step_100",
                "role": "checkpoint",
                "storage_mode": "reference",
                "fingerprint_scheme": "gcs_generation",
                "sha256_or_fingerprint": "gcs_gen:100:crc32c:AAA=",
                "uri": "gs://ckpt/step_100",
                "status": "PRUNED",
                "created_at": t0 + timedelta(minutes=1),
                "pruned_at": t0 + timedelta(minutes=6),
                "updated_at": t0 + timedelta(minutes=6),
            },
            {
                "artifact_id": "art-ckpt-latest",
                "campaign_id": cid,
                "run_id": r_fom,
                "attempt": 2,
                "name": "step_200",
                "role": "checkpoint",
                "storage_mode": "reference",
                "fingerprint_scheme": "gcs_generation",
                "sha256_or_fingerprint": "gcs_gen:200:crc32c:BBB=",
                "uri": "gs://ckpt/step_200",
                "status": "ACTIVE",
                "created_at": t0 + timedelta(minutes=4),
                "updated_at": t0 + timedelta(minutes=4),
            },
        ],
    )

    return r_fom, r_hw_only


def test_lakehouse_7_tables_6_views_bucketed_evolution_and_compaction(tmp_path):
    assert len(TABLE_NAMES) == 7
    assert len(VIEW_NAMES) == 7
    assert "v_active_runs" in VIEW_NAMES
    assert set(ALL_TABLE_SCHEMAS.keys()) == set(TABLE_NAMES)

    lh_root = tmp_path / "lakehouse"
    writer = LakehouseWriter(lh_root, mirror_sqlite_fallback=True)
    cid = generate_ulid()
    r_fom, r_hw_only = _populate_sample_lakehouse(writer, cid)

    # Append high-scale bucketed timeseries into same table (tests mixed union_by_name)
    writer.append_rows(
        "metrics_timeseries",
        [
            {
                "campaign_id": cid,
                "run_id": r_hw_only,
                "attempt": 1,
                "step": 1,
                "timestamp": datetime(2026, 11, 19, 14, 1, 0, tzinfo=timezone.utc),
                "metric_name": "hw.gpu.power_w",
                "value": 610.0,
                "context": "hw",
                "source": "parser",
                "scope": "node",
                "entity_id": "node01:gpu0",
            }
        ],
        bucketed=True,
    )
    bucket_dirs = list(
        (lh_root / "tables" / "v2" / "metrics_timeseries" / f"campaign_id={cid}").glob(
            "run_bucket=*"
        )
    )
    assert len(bucket_dirs) == 1

    # Query all 6 derived views via DuckDB
    conn = open_catalog(lh_root)
    try:
        # 1. v_timeseries_stitched drops rolled-back step 100 from attempt 1 -> keeps 1.9
        stitched = conn.execute(
            "SELECT step, attempt, value FROM v_timeseries_stitched "
            "WHERE run_id = ? ORDER BY step",
            [r_fom],
        ).fetchall()
        assert stitched == [(50, 1, 2.5), (100, 2, 1.9), (150, 2, 1.2)]

        # 2. v_latest_attempts
        latest = conn.execute(
            "SELECT latest_attempt, attempt_status, scheduler_job_id "
            "FROM v_latest_attempts WHERE run_id = ?",
            [r_fom],
        ).fetchone()
        assert latest == (2, "SUCCEEDED", "slurm-1002")

        # 3. v_runs_wide
        wide = conn.execute(
            "SELECT pass_count, fail_count, active_checkpoints, "
            "latest_checkpoint_uri, total_queue_wait_sec "
            "FROM v_runs_wide WHERE run_id = ?",
            [r_fom],
        ).fetchone()
        assert wide == (1, 0, 1, "gs://ckpt/step_200", 25.0)

        # 4. v_artifacts_active filters out PRUNED tombstone
        active_arts = conn.execute("SELECT artifact_id FROM v_artifacts_active").fetchall()
        assert [r[0] for r in active_arts] == ["art-ckpt-latest"]

        # 5. v_baseline_metrics
        base_rows = conn.execute(
            "SELECT metric_name, value FROM v_baseline_metrics WHERE run_id = ?",
            [r_fom],
        ).fetchall()
        assert base_rows == [("ns_per_day", 142.75)]

        # 6. v_v1_results_export preserves BOTH r_fom AND hw-only r_hw_only!
        v1_runs = {
            r[0]
            for r in conn.execute("SELECT DISTINCT run_id FROM v_v1_results_export").fetchall()
        }
        assert v1_runs == {r_fom, r_hw_only}
    finally:
        conn.close()

    # Verify single-writer lease-fenced compaction merges multiple part files cleanly
    writer.append_rows(
        "runs",
        [
            {
                "run_id": r_hw_only,
                "campaign_id": cid,
                "workload": "gpu_burn_inline",
                "experiment_name": "gpu_burn_inline.r1",
                "system": "h200_slurm",
                "env_hash": "sha256:" + "b" * 64,
                "params": {"n_nodes": 1, "processes_per_node": 1, "n_ranks": 1, "n_threads": 1},
                "status": "SUCCEEDED",
                "attempts": 1,
                "wall_sec": 125.0,
                "updated_at": datetime(2026, 11, 19, 14, 15, 0, tzinfo=timezone.utc),
            }
        ],
    )
    state_store = FileStateStore(tmp_path / "state")
    compacted = writer.compact(cid, state_store=state_store, gc_grace_sec=0.0)
    assert "runs" in compacted
    manifest = writer.read_manifest("runs")
    assert manifest["schema_version"] == "2.0.0"
    assert len(manifest["files"]) == 1

    # Verify SQLite fallback catalog also answers all 6 derived views identically
    sq = SqliteFallbackCatalog(lh_root)
    sq_stitched = sq.query(
        "SELECT step, attempt, value FROM v_timeseries_stitched WHERE run_id = ? ORDER BY step",
        (r_fom,),
    )
    assert [(r["step"], r["attempt"], r["value"]) for r in sq_stitched] == [
        (50, 1, 2.5),
        (100, 2, 1.9),
        (150, 2, 1.2),
    ]
    assert [r["artifact_id"] for r in sq.query("SELECT artifact_id FROM v_artifacts_active")] == [
        "art-ckpt-latest"
    ]


def test_tier_a_zero_results_db_schema_change_with_real_sqlite_uploader(tmp_path):
    """CRITICAL Tier A Contract: DuckDB & SQLite fallback produce byte-identical v1 payloads
    accepted verbatim by Ramble's REAL `SQLiteUploader` and REAL `schema/*.py`."""
    lh_root = tmp_path / "lakehouse"
    writer = LakehouseWriter(lh_root, mirror_sqlite_fallback=True)
    cid = generate_ulid()
    _populate_sample_lakehouse(writer, cid)

    payload_duckdb = project_v1_results(lh_root, campaign_id=cid, prefer_duckdb=True)
    payload_sqlite = project_v1_results(lh_root, campaign_id=cid, prefer_duckdb=False)

    dict_duckdb = payload_duckdb.to_v1_dict()
    dict_sqlite = payload_sqlite.to_v1_dict()

    # Byte-identical JSON projection across DuckDB and pure-stdlib SQLite fallback!
    assert json.dumps(dict_duckdb, sort_keys=True) == json.dumps(dict_sqlite, sort_keys=True)

    # Both experiments present (including hardware-only run with CONTEXTS=[])
    assert len(dict_duckdb["experiments"]) == 2
    by_name = {e["name"]: e for e in dict_duckdb["experiments"]}
    assert "gromacs.water_gmx50.n2" in by_name
    assert "gpu_burn_inline.r1" in by_name
    assert by_name["gpu_burn_inline.r1"]["CONTEXTS"] == []
    assert by_name["gromacs.water_gmx50.n2"]["RAMBLE_STATUS"] == "SUCCESS"

    # Feed projected output DIRECTLY into Ramble's REAL uploader & REAL SQLiteUploader!
    formatted = ramble.uploader.format_data(dict_duckdb)
    assert len(formatted) == 2

    db_path = str(tmp_path / "v1_results.sqlite")
    uploader = ramble.uploader.SQLiteUploader()
    uploader.create_tables(db_path)
    # SQLiteUploader.perform_upload runs jsonschema.validate(..., additionalProperties: False)
    uploader.perform_upload(db_path, formatted)

    # Independently inspect SQLite tables and re-validate against Ramble's real schema/*.py
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        meta_rows = [dict(r) for r in conn.execute("SELECT * FROM metadata").fetchall()]
        meta_map = {r["key"]: r["value"] for r in meta_rows}
        assert meta_map["db_schema_version"] == db_schema_version
        for row in meta_rows:
            jsonschema.validate(row, metadata_schema[metadata_schema_version])

        exp_rows = [dict(r) for r in conn.execute("SELECT * FROM experiments").fetchall()]
        assert len(exp_rows) == 2
        for row in exp_rows:
            jsonschema.validate(row, experiment_schema[experiment_schema_version])
        # Verify machine-type FOM populated node_type via Ramble v1 determine_node_type
        gmx_exp = next(r for r in exp_rows if r["name"] == "gromacs.water_gmx50.n2")
        assert gmx_exp["node_type"] == "a3-highgpu-8g"
        assert gmx_exp["n_nodes"] == 2
        assert gmx_exp["n_ranks"] == 8

        fom_rows = [dict(r) for r in conn.execute("SELECT * FROM foms").fetchall()]
        assert len(fom_rows) == 2
        for row in fom_rows:
            jsonschema.validate(row, fom_schema[fom_schema_version])

        exp_meta_rows = [
            dict(r) for r in conn.execute("SELECT * FROM experiments_metadata").fetchall()
        ]
        assert len(exp_meta_rows) == 4  # 2 metadata keys x 2 experiments
        for row in exp_meta_rows:
            jsonschema.validate(
                row, experiments_metadata_schema[experiments_metadata_schema_version]
            )

        sw_rows = [dict(r) for r in conn.execute("SELECT * FROM software").fetchall()]
        assert len(sw_rows) == 2  # 1 spack package x 2 experiments
        for row in sw_rows:
            jsonschema.validate(row, software_db_schema[software_db_schema_version])
    finally:
        conn.close()


def _make_sample_experiment_ir(cid: str, name: str, idx: int) -> ExperimentIR:
    layer = LayerIR(name="user", kind=LayerKind.USER_MANAGED, namespace="custom", order_index=0)
    placeholder_hash = "sha256:" + "0" * 64
    tmp_stack = EnvironmentStackIR(
        stack_id="user-managed-0",
        preset="user-managed",
        layers=(layer,),
        env_hash=placeholder_hash,
    )
    env_hash = compute_env_hash(tmp_stack)
    env_stack = EnvironmentStackIR(
        stack_id="user-managed-0",
        preset="user-managed",
        layers=(layer,),
        env_hash=env_hash,
    )
    sys_prof = SystemProfileIR(name="local_sys", workflow_manager="local")
    wl = WorkloadIR(
        name="bench_wl",
        application="my_app",
        authoring_tier=2,
        executables=(ExecutableIR(name="run", argv=("echo", f"hello-{idx}")),),
    )
    return ExperimentIR(
        campaign_id=cid,
        run_id=generate_ulid(),
        name=name,
        workload=wl,
        system=sys_prof,
        environment=env_stack,
        env_hash=env_hash,
        params={"idx": idx, "n_nodes": 1},
    )


def test_dual_materialization_eager_lazy_ephemeral_and_inspect_materialize(tmp_path):
    # Policy resolution
    assert (
        resolve_materialization_mode("auto", CampaignMode.MATRIX, 50) == MaterializationMode.EAGER
    )
    assert (
        resolve_materialization_mode("auto", CampaignMode.MATRIX, 1500) == MaterializationMode.LAZY
    )
    assert resolve_materialization_mode("auto", CampaignMode.DAG, 5) == MaterializationMode.LAZY
    assert (
        resolve_materialization_mode("ephemeral", CampaignMode.MATRIX, 5)
        == MaterializationMode.EPHEMERAL
    )

    # Scratch root priority resolution
    custom_scratch = tmp_path / "nvme_scratch"
    resolved = resolve_scratch_root(
        ("$UNSET_VAR", "$SLURM_TMPDIR", "/tmp"),
        env={"SLURM_TMPDIR": str(custom_scratch)},
    )
    assert resolved == custom_scratch.resolve()

    # Build sample campaign & registry
    cid = generate_ulid()
    exps = tuple(_make_sample_experiment_ir(cid, f"exp_{i}", i) for i in range(5))
    camp = CampaignIR(
        campaign_id=cid,
        name="mat_test",
        mode=CampaignMode.MATRIX,
        materialize=MaterializationMode.LAZY,
        experiments=exps,
    )

    # Eager creates human-inspectable experiments/<app>/<workload>/<exp>/execute_experiment
    eager_ws = tmp_path / "eager_ws"
    eager_dirs = materialize_frontier_eager(eager_ws, camp)
    assert len(eager_dirs) == 5
    exp0 = exps[0]
    eager_script = (eager_dirs[exp0.run_id] / "execute_experiment").read_text(encoding="utf-8")

    # Lazy creates ZERO per-experiment directories on shared FS
    lazy_ws = tmp_path / "lazy_ws"
    reg = HybridArtifactRegistry(lazy_ws / ".ramble" / "cas")
    ir_refs = materialize_frontier_lazy(lazy_ws, reg, camp, frontier_id="F0")
    assert len(ir_refs) == 5
    assert not (lazy_ws / "experiments").exists()
    assert (lazy_ws / ".ramble" / "frontiers" / "dispatch_F0.json").is_file()

    # Stage on node-local scratch with a reference input and a CAS lockfile
    input_file = tmp_path / "big_dataset.bin"
    input_file.write_bytes(b"dataset-content-1234")
    in_rec = reg.register_reference(
        f"file://{input_file}",
        campaign_id=cid,
        run_id=exp0.run_id,
        attempt=1,
        role=ArtifactRole.INPUT,
        name="big_dataset.bin",
    )
    lock_rec = reg.put_cas(
        b'{"spack_lock": true}',
        campaign_id=cid,
        run_id=exp0.run_id,
        attempt=1,
        role=ArtifactRole.LOCKFILE,
        name="spack.lock",
    )

    scratch_dir = stage_attempt_scratch(
        custom_scratch, cid, exp0.run_id, 1, exp0, artifact_registry=reg, input_records=[in_rec]
    )
    assert (scratch_dir / "inputs" / "big_dataset.bin").is_symlink()
    assert (scratch_dir / "execute_experiment").read_text(encoding="utf-8") == eager_script

    # Ephemeral failure captures bounded failure tarball in CAS and unconditionally removes scratch
    (scratch_dir / "stderr.log").write_text("boom traceback\n" * 50, encoding="utf-8")
    bundle = finalize_attempt_scratch(
        scratch_dir,
        mode=MaterializationMode.EPHEMERAL,
        exit_code=1,
        artifact_registry=reg,
        campaign_id=cid,
        run_id=exp0.run_id,
        attempt=1,
        config=MaterializationConfig(log_tail_bytes_on_ephemeral=256),
    )
    assert bundle is not None
    assert bundle.storage_mode == "cas"
    assert not scratch_dir.exists()

    # Record run & artifacts in Lakehouse and reconstruct via materialize_run_on_demand
    lh_root = lazy_ws / ".ramble" / "lakehouse"
    writer = LakehouseWriter(lh_root)
    ir_sha = ir_refs[exp0.run_id].replace("cas:", "")
    writer.append_rows(
        "campaigns",
        [
            {
                "campaign_id": cid,
                "name": "mat_test",
                "mode": "matrix",
                "ir_json": dumps_ir(camp),
                "state_store_uri": "file:///tmp/s",
                "status": "FAILED",
            }
        ],
    )
    writer.append_rows(
        "runs",
        [
            {
                "run_id": exp0.run_id,
                "campaign_id": cid,
                "application": "my_app",
                "workload": "bench_wl",
                "experiment_name": exp0.name,
                "system": "local_sys",
                "env_hash": exp0.env_hash,
                "params": {"idx": 0},
                "status": "FAILED",
                "attempts": 1,
                "materialize_mode": "ephemeral",
                "ir_sha256": ir_sha,
            }
        ],
    )
    writer.append_rows(
        "artifacts",
        [in_rec.to_lakehouse_row(), lock_rec.to_lakehouse_row(), bundle.to_lakehouse_row()],
    )

    reconstructed = materialize_run_on_demand(
        lh_root,
        reg,
        exp0.run_id,
        dest_dir=tmp_path / "inspected_out",
        include_artifacts="cas",
        verify_hashes=True,
    )
    # Reconstructed execute_experiment is BYTE-IDENTICAL to eager script!
    assert (reconstructed / "execute_experiment").read_text(encoding="utf-8") == eager_script
    assert (reconstructed / ".ramble_provenance" / "spack.lock").is_file()
    assert (reconstructed / "inputs" / "big_dataset.bin").is_symlink()
    manifest = json.loads(
        (reconstructed / "RECONSTRUCTED_MANIFEST.json").read_text(encoding="utf-8")
    )
    assert manifest["run_id"] == exp0.run_id
    assert manifest["verified_hashes"]["experiment_ir.json"] is True
    assert manifest["verified_hashes"][".ramble_provenance/spack.lock"] is True

    # Catalog backend inspection
    cat = LakehouseCatalog(lh_root, prefer_duckdb=True)
    assert cat.backend_name() == "duckdb"


def test_lakehouse_minor_schema_evolution_spool_ingestion_and_sqlite_flush(tmp_path):
    """Verify MINOR additive column evolution via union_by_name=true, spool `.jsonl.gz`
    ingestion into Parquet, `ingest_state_events`, and SQLite fallback -> Parquet flush."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from ramble.state import EventType, StateEvent
    from ramble.track import DiskRingBuffer, Priority

    lh_root = tmp_path / "lh_evo"
    cid = generate_ulid()
    rid = generate_ulid()
    t0 = datetime(2026, 11, 19, 17, 0, 0, tzinfo=timezone.utc)

    # 1. Start in pure-stdlib SQLite-only mode, then flush losslessly to Parquet!
    sqlite_writer = LakehouseWriter(lh_root, force_sqlite_only=True)
    sqlite_writer.ingest_state_events(
        cid,
        [
            StateEvent(
                event_id=generate_ulid(),
                campaign_id=cid,
                event_type=EventType.CAMPAIGN_CREATED,
                timestamp_utc=t0,
                producer_id="ctrl:1",
                producer_seq=1,
                payload={"name": "evo_camp", "mode": "matrix", "state_store_uri": "file:///s"},
            ),
            StateEvent(
                event_id=generate_ulid(),
                campaign_id=cid,
                event_type=EventType.RUN_REGISTERED,
                timestamp_utc=t0 + timedelta(seconds=1),
                producer_id="ctrl:1",
                producer_seq=2,
                run_id=rid,
                payload={
                    "workload": "lammps",
                    "application": "lammps",
                    "system": "hpc",
                    "env_hash": "sha256:" + "1" * 64,
                    "params": {"n_nodes": 1},
                },
            ),
            StateEvent(
                event_id=generate_ulid(),
                campaign_id=cid,
                event_type=EventType.RUN_STARTED,
                timestamp_utc=t0 + timedelta(seconds=2),
                producer_id=f"run:{rid}:a1:r0",
                producer_seq=1,
                run_id=rid,
                attempt=1,
                payload={"nodes": ["n01"]},
            ),
            StateEvent(
                event_id=generate_ulid(),
                campaign_id=cid,
                event_type=EventType.RUN_COMPLETED,
                timestamp_utc=t0 + timedelta(seconds=10),
                producer_id="ctrl:1",
                producer_seq=3,
                run_id=rid,
                attempt=1,
                payload={"wall_sec": 8.0},
            ),
        ],
    )
    pq_writer = LakehouseWriter(lh_root)
    flushed_counts = pq_writer.flush_sqlite_to_parquet(cid)
    assert flushed_counts["campaigns"] == 1
    assert flushed_counts["runs"] == 1

    # 2. Spool telemetry via DiskRingBuffer -> compact() ingests `.jsonl.gz` into Parquet!
    ring = DiskRingBuffer(tmp_path / "ring", lh_root / "spool")
    ring.enqueue(
        {
            "record_type": "timeseries",
            "campaign_id": cid,
            "run_id": rid,
            "attempt": 1,
            "step": 10,
            "timestamp": "2026-11-19T17:00:05Z",
            "metric_name": "loss",
            "value": 0.77,
            "context": "train",
            "source": "sdk",
            "scope": "global",
        },
        priority=Priority.P1,
    )
    ring.flush(cid, rid, 1)
    pq_writer.compact(cid)

    # 3. MINOR additive column evolution: write an extra nullable v2.1.0 column to `runs`
    extra_part = (
        lh_root
        / "tables"
        / "v2"
        / "runs"
        / f"campaign_id={cid}"
        / "system=hpc"
        / "part-v21.parquet"
    )
    rid2 = generate_ulid()
    evolved_tbl = pa.table(
        {
            "schema_version": ["2.1.0"],
            "run_id": [rid2],
            "parent_run_id": pa.array([None], type=pa.string()),
            "campaign_id": [cid],
            "frontier_id": pa.array([None], type=pa.string()),
            "application": ["lammps"],
            "workload": ["lammps"],
            "experiment_name": ["exp_v21"],
            "system": ["hpc"],
            "env_hash": ["sha256:" + "2" * 64],
            "params": ['{"n_nodes":2}'],
            "status": ["SUCCEEDED"],
            "attempts": pa.array([1], type=pa.int32()),
            "start_ts": pa.array([t0], type=pa.timestamp("us", tz="UTC")),
            "end_ts": pa.array([t0], type=pa.timestamp("us", tz="UTC")),
            "wall_sec": [12.0],
            "cost_usd": pa.array([None], type=pa.float64()),
            "energy_kwh": pa.array([None], type=pa.float64()),
            "prov_artifact_id": pa.array([None], type=pa.string()),
            "materialize_mode": ["lazy"],
            "ir_sha256": pa.array([None], type=pa.string()),
            "tags": pa.array([None], type=pa.map_(pa.string(), pa.string())),
            "updated_at": pa.array([t0], type=pa.timestamp("us", tz="UTC")),
            "scheduler_priority": ["high"],  # New MINOR 2.1.0 nullable column!
        }
    )
    pq.write_table(evolved_tbl, str(extra_part))

    cat = LakehouseCatalog(lh_root, prefer_duckdb=True)
    runs_rows = cat.query(
        "SELECT run_id, schema_version, scheduler_priority FROM runs ORDER BY schema_version"
    )
    assert len(runs_rows) == 2
    assert runs_rows[0]["schema_version"] == "2.0.0" and runs_rows[0]["scheduler_priority"] is None
    assert (
        runs_rows[1]["schema_version"] == "2.1.0" and runs_rows[1]["scheduler_priority"] == "high"
    )
    ts_rows = cat.query(
        "SELECT metric_name, value FROM metrics_timeseries WHERE run_id = ?", (rid,)
    )
    assert len(ts_rows) == 1 and ts_rows[0]["value"] == pytest.approx(0.77)


def test_sqlite_fallback_v_runs_wide_metrics_map_parity_with_duckdb(tmp_path):
    """Regression test: SQLite fallback `v_runs_wide` exposes `metrics_map` with exact
    key/value parity against DuckDB `v_runs_wide.metrics_map` (including latest-value
    dedup and NULL when a run has no numeric summary metrics)."""
    lh_root = tmp_path / "lh_wide_parity"
    writer = LakehouseWriter(lh_root, mirror_sqlite_fallback=True)
    cid = generate_ulid()
    r_fom, r_hw_only = _populate_sample_lakehouse(writer, cid)

    t0 = datetime(2026, 11, 19, 14, 0, 0, tzinfo=timezone.utc)
    # Add an older value for the same metric_key on r_fom to verify latest recorded_at wins
    writer.append_rows(
        "metrics_summary",
        [
            {
                "campaign_id": cid,
                "run_id": r_fom,
                "attempt": 1,
                "metric_name": "ns_per_day",
                "value": 99.0,
                "value_str": None,
                "unit": "ns/day",
                "context": "fom",
                "source": "regex",
                "fom_context": "null",
                "fom_type": "THROUGHPUT",
                "higher_is_better": True,
                "recorded_at": t0 + timedelta(minutes=1),
            }
        ],
    )
    # Add a 3rd run with zero summary metrics
    r_empty = generate_ulid()
    writer.append_rows(
        "runs",
        [
            {
                "run_id": r_empty,
                "campaign_id": cid,
                "application": "noop",
                "workload": "empty",
                "experiment_name": "noop.empty.r1",
                "system": "h200_slurm",
                "env_hash": "sha256:" + "c" * 64,
                "params": {"n_nodes": 1},
                "status": "SUCCEEDED",
                "attempts": 1,
                "updated_at": t0 + timedelta(minutes=3),
            }
        ],
    )

    duck_cat = LakehouseCatalog(lh_root, prefer_duckdb=True)
    assert duck_cat.backend_name() == "duckdb"
    sq_cat = SqliteFallbackCatalog(lh_root)

    duck_rows = {
        r["run_id"]: r["metrics_map"]
        for r in duck_cat.query("SELECT run_id, metrics_map FROM v_runs_wide")
    }
    sq_rows = {
        r["run_id"]: (
            json.loads(r["metrics_map"]) if isinstance(r["metrics_map"], str) else r["metrics_map"]
        )
        for r in sq_cat.query("SELECT run_id, metrics_map FROM v_runs_wide")
    }

    assert set(duck_rows.keys()) == {r_fom, r_hw_only, r_empty}
    assert duck_rows == sq_rows
    assert sq_rows[r_fom] == {"null.ns_per_day": pytest.approx(142.75)}
    assert sq_rows[r_hw_only] == {"hw.energy_kwh": pytest.approx(0.95)}
    assert sq_rows[r_empty] is None


def test_resolve_experiment_run_dir_and_materialize_default_targets(tmp_path):
    """Verify `resolve_experiment_run_dir` strips FQN prefixes cleanly, eager materialization
    uses identical layout, and `materialize_run_on_demand(..., dest_dir=None)` defaults to
    `<ws>/experiments/<app>/<workload>/<exp_leaf>/` in live workspaces while falling back to
    `.ramble/inspected/...` for archive snapshots and standalone lakehouses."""
    import shutil

    ws = tmp_path / "test_archive_foo" / "ws"
    ws.mkdir(parents=True)

    # 1. resolve_experiment_run_dir prefix stripping & leaf preservation
    assert (
        resolve_experiment_run_dir(ws, "gromacs", "water_bare", "gromacs.water_bare.generated")
        == ws.resolve() / "experiments" / "gromacs" / "water_bare" / "generated"
    )
    assert (
        resolve_experiment_run_dir(ws, "gromacs", "water_bare", "generated")
        == ws.resolve() / "experiments" / "gromacs" / "water_bare" / "generated"
    )
    assert (
        resolve_experiment_run_dir(ws, "echo", "echo", "echo.run1")
        == ws.resolve() / "experiments" / "echo" / "echo" / "run1"
    )
    assert (
        resolve_experiment_run_dir(ws, "echo", "echo", "echo.echo.run1")
        == ws.resolve() / "experiments" / "echo" / "echo" / "run1"
    )
    assert (
        resolve_experiment_run_dir(ws, None, "gpu_burn", "gpu_burn.r1")
        == ws.resolve() / "experiments" / "gpu_burn" / "gpu_burn" / "r1"
    )

    # Build a GROMACS experiment with FQN name (`gromacs.water_bare.generated`)
    cid = generate_ulid()
    layer = LayerIR(name="user", kind=LayerKind.USER_MANAGED, namespace="custom", order_index=0)
    tmp_stack = EnvironmentStackIR(
        stack_id="user-managed-0",
        preset="user-managed",
        layers=(layer,),
        env_hash="sha256:" + "0" * 64,
    )
    env_hash = compute_env_hash(tmp_stack)
    env_stack = EnvironmentStackIR(
        stack_id="user-managed-0",
        preset="user-managed",
        layers=(layer,),
        env_hash=env_hash,
    )
    exp = ExperimentIR(
        campaign_id=cid,
        run_id="gromacs.water_bare.generated-deadbeef",
        name="gromacs.water_bare.generated",
        workload=WorkloadIR(
            name="water_bare",
            application="gromacs",
            authoring_tier=2,
            executables=(ExecutableIR(name="run", argv=("echo", "gmx")),),
        ),
        system=SystemProfileIR(name="local_sys", workflow_manager="local"),
        environment=env_stack,
        env_hash=env_hash,
        params={"n_nodes": 1},
    )
    camp = CampaignIR(
        campaign_id=cid,
        name="gmx_ws",
        mode=CampaignMode.MATRIX,
        materialize=MaterializationMode.LAZY,
        experiments=(exp,),
    )

    # 2. Eager materialization uses exact v1 path (no duplicated FQN leaf)
    eager_root = tmp_path / "eager_ws"
    eager_dirs = materialize_frontier_eager(eager_root, camp)
    assert (
        eager_dirs[exp.run_id]
        == eager_root.resolve() / "experiments" / "gromacs" / "water_bare" / "generated"
    )

    # 3. Live workspace (`<ws>/configs/ramble.yaml` present; parent dir name `test_archive_foo`
    #    must NOT trigger false-positive archive detection!)
    (ws / "configs").mkdir(parents=True)
    (ws / "configs" / "ramble.yaml").write_text("ramble: {}\n", encoding="utf-8")

    reg = HybridArtifactRegistry(ws / ".ramble" / "cas")
    ir_refs = materialize_frontier_lazy(ws, reg, camp, frontier_id="F0")
    lh_root = ws / ".ramble" / "lakehouse"
    writer = LakehouseWriter(lh_root)
    writer.append_rows(
        "campaigns",
        [
            {
                "campaign_id": cid,
                "name": "gmx_ws",
                "mode": "matrix",
                "ir_json": dumps_ir(camp),
                "state_store_uri": f"file://{ws / '.ramble' / 'state'}",
                "status": "STAGING",
            }
        ],
    )
    writer.append_rows(
        "runs",
        [
            {
                "run_id": exp.run_id,
                "campaign_id": cid,
                "application": "gromacs",
                "workload": "water_bare",
                "experiment_name": "gromacs.water_bare.generated",
                "system": "local_sys",
                "env_hash": exp.env_hash,
                "params": {"n_nodes": 1},
                "status": "STAGING",
                "attempts": 0,
                "materialize_mode": "lazy",
                "ir_sha256": ir_refs[exp.run_id].replace("cas:", ""),
            }
        ],
    )

    # Auto-detected live workspace defaults to <ws>/experiments/gromacs/water_bare/generated
    mat_live = materialize_run_on_demand(lh_root, reg, exp.run_id, verify_hashes=True)
    expected_live = ws.resolve() / "experiments" / "gromacs" / "water_bare" / "generated"
    assert mat_live == expected_live
    assert (mat_live / "execute_experiment").is_file()
    assert (mat_live / "experiment_ir.json").is_file()
    assert (mat_live / "RECONSTRUCTED_MANIFEST.json").is_file()

    # Explicit workspace_root without configs/ramble.yaml also targets experiments/...
    explicit_ws = tmp_path / "explicit_ws"
    explicit_ws.mkdir()
    mat_explicit_ws = materialize_run_on_demand(
        lh_root, reg, exp.run_id, workspace_root=explicit_ws
    )
    assert (
        mat_explicit_ws
        == explicit_ws.resolve() / "experiments" / "gromacs" / "water_bare" / "generated"
    )

    # 4. Archived snapshot (`archive/archive.<ts>` + `archive/archive.latest` symlink) does NOT
    #    mutate `archive/.../experiments/` when dest_dir is omitted
    arch_snap = ws / "archive" / "archive.2026-11-19_15.30.00"
    shutil.copytree(ws / "configs", arch_snap / "configs")
    shutil.copytree(ws / ".ramble" / "lakehouse", arch_snap / ".ramble" / "lakehouse")
    shutil.copytree(ws / ".ramble" / "cas", arch_snap / ".ramble" / "cas")
    arch_latest = ws / "archive" / "archive.latest"
    arch_latest.symlink_to(arch_snap)

    arch_reg = HybridArtifactRegistry(arch_latest / ".ramble" / "cas")
    mat_arch = materialize_run_on_demand(
        arch_latest / ".ramble" / "lakehouse", arch_reg, exp.run_id
    )
    assert (
        mat_arch
        == arch_snap.resolve()
        / ".ramble"
        / "inspected"
        / "gromacs.water_bare.generated-deadbeef_a1"
    )
    assert not (arch_snap / "experiments").exists()

    # 5. Standalone non-workspace lakehouse (no configs/ramble.yaml) uses .ramble/inspected/...
    standalone = tmp_path / "standalone_store"
    shutil.copytree(ws / ".ramble" / "lakehouse", standalone / ".ramble" / "lakehouse")
    shutil.copytree(ws / ".ramble" / "cas", standalone / ".ramble" / "cas")
    st_reg = HybridArtifactRegistry(standalone / ".ramble" / "cas")
    mat_standalone = materialize_run_on_demand(
        standalone / ".ramble" / "lakehouse", st_reg, exp.run_id
    )
    assert (
        mat_standalone
        == standalone.resolve()
        / ".ramble"
        / "inspected"
        / "gromacs.water_bare.generated-deadbeef_a1"
    )

    # 6. Explicit dest_dir always wins even inside a live workspace
    custom_dest = tmp_path / "custom_dest"
    mat_custom = materialize_run_on_demand(
        lh_root, reg, exp.run_id, dest_dir=custom_dest, workspace_root=ws
    )
    assert mat_custom == custom_dest.resolve()


def test_render_execute_experiment_script_phase_b_env_vars_mpi_and_redirects(tmp_path):
    """Verify `render_execute_experiment_script()` expands Phase B path tokens and
    `workload.variables`, emits `env_vars` exports, respects `use_mpi`/`mpi_command` and
    `redirect`/`output_capture`, preserves bash `${VAR}` syntax, and wires cleanly through
    eager, scratch, and on-demand materialization."""
    from ramble.ir import (
        ExecutionPlanIR,
        OuterLauncherIR,
        RankWrapperIR,
        ScopeCommandIR,
    )
    from ramble.lakehouse import render_execute_experiment_script

    ws = tmp_path / "gmx_render_ws"
    (ws / "configs").mkdir(parents=True)
    (ws / "configs" / "ramble.yaml").write_text("ramble: {}\n", encoding="utf-8")

    cid = generate_ulid()
    layer = LayerIR(name="user", kind=LayerKind.USER_MANAGED, namespace="custom", order_index=0)
    tmp_stack = EnvironmentStackIR(
        stack_id="user-managed-0",
        preset="user-managed",
        layers=(layer,),
        env_hash="sha256:" + "0" * 64,
    )
    env_hash = compute_env_hash(tmp_stack)
    env_stack = EnvironmentStackIR(
        stack_id="user-managed-0",
        preset="user-managed",
        layers=(layer,),
        env_hash=env_hash,
    )

    run_id = "gromacs.water_bare.tests-2-4.1-1234abcd"
    plan = ExecutionPlanIR(
        run_id=run_id,
        attempt=1,
        outer_launcher=OuterLauncherIR(backend="local"),
        allocation_setup=(
            ScopeCommandIR(
                name="prep",
                owner="test",
                shell="mkdir -p {checkpoint_dir} # script={execute_experiment}",
                priority=10,
            ),
        ),
        rank_wrappers=(
            RankWrapperIR(
                name="bind",
                owner="test",
                priority=30,
                prefix_argv=("numactl", "--localalloc"),
                on_executables=("mdrun",),
            ),
        ),
        epilogue=(
            ScopeCommandIR(
                name="done",
                owner="test",
                shell="echo done-in-{experiment_run_dir} > {experiment_run_dir}/done.flag",
                priority=10,
            ),
        ),
        env_vars={"GMX_MAXBACKUP": "-1"},
    )
    exp = ExperimentIR(
        campaign_id=cid,
        run_id=run_id,
        name="gromacs.water_bare.tests-2-4.1",
        workload=WorkloadIR(
            name="water_bare",
            application="gromacs",
            authoring_tier=2,
            variables={
                "n_threads": "1",
                "mpi_command": "mpirun -n {n_ranks}",
                "input_path": "{input_dir}/gromacs/water_bare/water_bare_hbonds",
                "experiment_run_dir": "{experiment_run_dir}",
                "log_file": "{log_file}",
            },
            env_vars={
                "OMP_NUM_THREADS": "{n_threads}",
                "SW_PREFIX": "{software_dir}",
            },
            executables=(
                ExecutableIR(
                    name="gmx_version",
                    shell_template="/not/a/path/bin/gmx --version && echo ${HOME}",
                    use_mpi=False,
                    redirect="{log_file}",
                    output_capture="redirect",
                ),
                ExecutableIR(
                    name="grompp",
                    shell_template=(
                        "/not/a/path/bin/gmx grompp -f {input_path}/pme.mdp -o exp_input.tpr"
                    ),
                    use_mpi=False,
                    redirect="{log_file}",
                    output_capture="tee",
                ),
                ExecutableIR(
                    name="mdrun",
                    shell_template="/not/a/path/bin/gmx mdrun -nsteps 100 -s exp_input.tpr",
                    use_mpi=True,
                    redirect="{log_file}",
                    output_capture="redirect",
                    env_vars={"GMX_GPU_DD_COMMS": "true"},
                ),
                ExecutableIR(
                    name="already_mpi",
                    shell_template="mpirun -n 8 /not/a/path/bin/gmx check",
                    use_mpi=True,
                    redirect="{log_file}",
                    output_capture="none",
                ),
            ),
        ),
        system=SystemProfileIR(name="local", workflow_manager="local"),
        environment=env_stack,
        env_hash=env_hash,
        params={"n_nodes": 2, "processes_per_node": 4, "n_ranks": 8},
        execution_plan=plan,
    )

    run_dir = ws.resolve() / "experiments" / "gromacs" / "water_bare" / "tests-2-4.1"
    expected_log = run_dir / "tests-2-4.1.out"
    expected_input_dir = ws.resolve() / "inputs"

    script = render_execute_experiment_script(exp, target_dir=run_dir, workspace_root=ws)

    # Concrete params & env_vars exported
    assert "export RAMBLE_PARAM_N_NODES=2" in script
    assert "export RAMBLE_PARAM_PROCESSES_PER_NODE=4" in script
    assert "export RAMBLE_PARAM_N_RANKS=8" in script
    assert "export OMP_NUM_THREADS=1" in script
    assert "export GMX_MAXBACKUP=-1" in script
    assert f"export SW_PREFIX={ws.resolve() / 'software'}" in script

    # Phase B deferred paths substituted in setup, executables, epilogue; bash ${HOME} preserved!
    assert (
        f"mkdir -p {run_dir / 'checkpoints'} # script={run_dir / 'execute_experiment'}" in script
    )
    assert f"echo done-in-{run_dir} > {run_dir}/done.flag" in script
    assert "echo ${HOME}" in script
    assert f"-f {expected_input_dir}/gromacs/water_bare/water_bare_hbonds/pme.mdp" in script

    # Redirects & output_capture
    assert f"/not/a/path/bin/gmx --version && echo ${{HOME}} >> {expected_log} 2>&1" in script
    assert f"2>&1 | tee -a {expected_log}" in script

    # use_mpi prepends expanded mpi_command + rank_wrapper + per-executable env_vars
    assert (
        f"GMX_GPU_DD_COMMS=true mpirun -n 8 numactl --localalloc "
        f"/not/a/path/bin/gmx mdrun -nsteps 100 -s exp_input.tpr >> {expected_log} 2>&1"
    ) in script
    # output_capture="none" omits redirect; no double mpirun prefix when already prefixed
    assert "mpirun -n 8 mpirun -n 8" not in script
    assert f"gmx check >> {expected_log}" not in script

    # ZERO unexpanded Ramble tokens left anywhere in rendered script
    for bad_token in (
        "{experiment_run_dir}",
        "{log_file}",
        "{input_dir}",
        "{input_path}",
        "{software_dir}",
        "{checkpoint_dir}",
        "{execute_experiment}",
        "{n_threads}",
        "{n_ranks}",
    ):
        assert bad_token not in script

    # Verify materialize_run_on_demand wires target_dir + workspace_root identically!
    camp = CampaignIR(
        campaign_id=cid,
        name="gmx_render_ws",
        mode=CampaignMode.MATRIX,
        materialize=MaterializationMode.LAZY,
        experiments=(exp,),
    )
    reg = HybridArtifactRegistry(ws / ".ramble" / "cas")
    ir_refs = materialize_frontier_lazy(ws, reg, camp, frontier_id="F0")
    lh_root = ws / ".ramble" / "lakehouse"
    writer = LakehouseWriter(lh_root)
    writer.append_rows(
        "campaigns",
        [
            {
                "campaign_id": cid,
                "name": "gmx_render_ws",
                "mode": "matrix",
                "ir_json": dumps_ir(camp),
                "state_store_uri": f"file://{ws / '.ramble' / 'state'}",
                "status": "STAGING",
            }
        ],
    )
    writer.append_rows(
        "runs",
        [
            {
                "run_id": run_id,
                "campaign_id": cid,
                "application": "gromacs",
                "workload": "water_bare",
                "experiment_name": "gromacs.water_bare.tests-2-4.1",
                "system": "local",
                "env_hash": env_hash,
                "params": {"n_nodes": 2, "processes_per_node": 4, "n_ranks": 8},
                "status": "STAGING",
                "attempts": 0,
                "materialize_mode": "lazy",
                "ir_sha256": ir_refs[run_id].replace("cas:", ""),
            }
        ],
    )
    mat_dir = materialize_run_on_demand(lh_root, reg, run_id, verify_hashes=True)
    assert mat_dir == run_dir
    assert (mat_dir / "execute_experiment").read_text(encoding="utf-8") == script


@pytest.mark.parametrize("backend_mode", ["parquet", "sqlite", "mirrored"])
def test_retire_superseded_staging_campaigns_and_v_active_runs(tmp_path, backend_mode):
    """Verify `retire_superseded_staging_campaigns()` retires ONLY un-executed `STAGING`
    campaigns, preserves `SUCCEEDED`/`FAILED` and partially-executed campaigns, and
    `v_active_runs` excludes retired `CANCELED` runs across both DuckDB and SQLite."""
    lh_root = tmp_path / f"lh_retire_{backend_mode}"
    writer = LakehouseWriter(
        lh_root,
        mirror_sqlite_fallback=(backend_mode == "mirrored"),
        force_sqlite_only=(backend_mode == "sqlite"),
    )
    prefer_duckdb = backend_mode != "sqlite"

    # Use a synthetic future timestamp on stale staging to prove retire_ts strictly wins
    t_base = datetime(2030, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    cid_ok = generate_ulid()
    cid_fail = generate_ulid()
    cid_partial = generate_ulid()
    cid_stale = generate_ulid()
    cid_active = generate_ulid()

    def _camp_row(cid: str, status: str, ts: datetime) -> dict:
        return {
            "campaign_id": cid,
            "name": f"camp_{cid[:6]}",
            "mode": "matrix",
            "ir_json": "{}",
            "state_store_uri": "file:///tmp/s",
            "git_dirty": False,
            "created_at": ts,
            "updated_at": ts,
            "status": status,
            "tags": {"env": "test"},
        }

    def _run_row(cid: str, rid: str, status: str, attempts: int, ts: datetime) -> dict:
        return {
            "run_id": rid,
            "campaign_id": cid,
            "application": "gromacs",
            "workload": "water_bare",
            "experiment_name": f"gromacs.water_bare.{rid[:8]}",
            "system": "local",
            "env_hash": "sha256:" + "a" * 64,
            "params": {"n_nodes": 1},
            "status": status,
            "attempts": attempts,
            "updated_at": ts,
        }

    writer.append_rows(
        "campaigns",
        [
            _camp_row(cid_ok, "SUCCEEDED", t_base),
            _camp_row(cid_fail, "FAILED", t_base),
            _camp_row(cid_partial, "STAGING", t_base),
            _camp_row(cid_stale, "STAGING", t_base + timedelta(minutes=5)),
            _camp_row(cid_active, "STAGING", t_base + timedelta(minutes=6)),
        ],
    )
    writer.append_rows(
        "runs",
        [
            _run_row(cid_ok, "run-ok-1", "SUCCEEDED", 1, t_base),
            _run_row(cid_fail, "run-fail-1", "FAILED", 1, t_base),
            _run_row(cid_partial, "run-partial-1", "STAGING", 0, t_base),
            _run_row(cid_stale, "run-stale-1", "STAGING", 0, t_base + timedelta(minutes=5)),
            _run_row(cid_stale, "run-stale-2", "STAGING", 0, t_base + timedelta(minutes=5)),
            _run_row(cid_active, "run-active-1", "STAGING", 0, t_base + timedelta(minutes=6)),
        ],
    )
    writer.append_rows(
        "attempts",
        [
            {
                "campaign_id": cid_ok,
                "run_id": "run-ok-1",
                "attempt": 1,
                "status": "SUCCEEDED",
                "updated_at": t_base,
            },
            {
                "campaign_id": cid_fail,
                "run_id": "run-fail-1",
                "attempt": 1,
                "status": "FAILED",
                "updated_at": t_base,
            },
            {
                # cid_partial has an executed attempt despite STAGING status -> MUST NOT retire!
                "campaign_id": cid_partial,
                "run_id": "run-partial-1",
                "attempt": 1,
                "status": "RUNNING",
                "updated_at": t_base,
            },
        ],
    )

    retired = retire_superseded_staging_campaigns(lh_root, cid_active, prefer_duckdb=prefer_duckdb)
    assert retired == [cid_stale]

    # Idempotent: calling again retires nothing
    assert (
        retire_superseded_staging_campaigns(lh_root, cid_active, prefer_duckdb=prefer_duckdb) == []
    )

    cat = LakehouseCatalog(lh_root, prefer_duckdb=prefer_duckdb)
    camp_statuses = {
        r["campaign_id"]: r["status"]
        for r in cat.query("SELECT campaign_id, status FROM campaigns")
    }
    assert camp_statuses == {
        cid_ok: "SUCCEEDED",
        cid_fail: "FAILED",
        cid_partial: "STAGING",
        cid_stale: "CANCELED",
        cid_active: "STAGING",
    }

    active_runs = {
        (r["campaign_id"], r["run_id"])
        for r in cat.query("SELECT campaign_id, run_id FROM v_active_runs")
    }
    assert active_runs == {
        (cid_ok, "run-ok-1"),
        (cid_fail, "run-fail-1"),
        (cid_partial, "run-partial-1"),
        (cid_active, "run-active-1"),
    }

    if backend_mode == "mirrored":
        sq_active = {
            (r["campaign_id"], r["run_id"])
            for r in SqliteFallbackCatalog(lh_root).query(
                "SELECT campaign_id, run_id FROM v_active_runs"
            )
        }
        assert sq_active == active_runs


@pytest.mark.parametrize("backend_mode", ["mirrored", "sqlite"])
def test_prune_superseded_staging_dry_run_and_execute(tmp_path, backend_mode):
    """Verify `prune_superseded_staging(dry_run=True/False)` removes only superseded
    staging partitions, SQLite rows, frontier manifests, and exclusive CAS blobs while
    preserving active + executed campaigns and shared/inventory CAS blobs."""
    from ramble.lakehouse import CatalogCASInventoryStore

    ws = tmp_path / f"ws_prune_{backend_mode}"
    ramble_dir = ws / ".ramble"
    lh_root = ramble_dir / "lakehouse"
    cas_root = ramble_dir / "cas"
    frontiers_dir = ramble_dir / "frontiers"
    ir_dir = ramble_dir / "ir"
    frontiers_dir.mkdir(parents=True)
    ir_dir.mkdir(parents=True)

    writer = LakehouseWriter(
        lh_root,
        mirror_sqlite_fallback=(backend_mode == "mirrored"),
        force_sqlite_only=(backend_mode == "sqlite"),
    )
    prefer_duckdb = backend_mode != "sqlite"

    reg = HybridArtifactRegistry(cas_root)
    stale_only_digest, _, _ = reg.cas.put(b'{"stale_only": true}')
    shared_digest, _, _ = reg.cas.put(b'{"shared_blob": true}')
    active_digest, _, _ = reg.cas.put(b'{"active_only": true}')
    exec_digest, _, _ = reg.cas.put(b'{"executed_only": true}')

    inv_store = CatalogCASInventoryStore(ws)
    inv_digest = inv_store.put_inventory("gromacs.water_bare.exp1", {"inputs": []}, "a" * 64)

    t0 = datetime(2026, 11, 19, 19, 0, 0, tzinfo=timezone.utc)
    cid_stale_canceled = generate_ulid()
    cid_stale_staging = generate_ulid()
    cid_exec = generate_ulid()
    cid_active = generate_ulid()

    # Record active campaign in .ramble/ir/campaign.ir.json (tests auto-detection too)
    (ir_dir / "campaign.ir.json").write_text(
        json.dumps({"campaign_id": cid_active, "materialize": "lazy"}),
        encoding="utf-8",
    )

    writer.append_rows(
        "campaigns",
        [
            {
                "campaign_id": cid_stale_canceled,
                "name": "stale_c",
                "mode": "matrix",
                "ir_json": "{}",
                "state_store_uri": "file:///s",
                "status": "CANCELED",
                "updated_at": t0,
            },
            {
                "campaign_id": cid_stale_staging,
                "name": "stale_s",
                "mode": "matrix",
                "ir_json": "{}",
                "state_store_uri": "file:///s",
                "status": "STAGING",
                "updated_at": t0,
            },
            {
                "campaign_id": cid_exec,
                "name": "exec",
                "mode": "matrix",
                "ir_json": "{}",
                "state_store_uri": "file:///s",
                "status": "SUCCEEDED",
                "updated_at": t0,
            },
            {
                "campaign_id": cid_active,
                "name": "active",
                "mode": "matrix",
                "ir_json": "{}",
                "state_store_uri": "file:///s",
                "status": "STAGING",
                "updated_at": t0,
            },
        ],
    )
    writer.append_rows(
        "runs",
        [
            {
                "run_id": "r-stale-c",
                "campaign_id": cid_stale_canceled,
                "application": "gromacs",
                "workload": "water_bare",
                "experiment_name": "gromacs.water_bare.e1",
                "system": "local",
                "env_hash": "sha256:" + "1" * 64,
                "params": {"n_nodes": 1},
                "status": "CANCELED",
                "attempts": 0,
                "ir_sha256": f"sha256:{stale_only_digest}",
                "updated_at": t0,
            },
            {
                "run_id": "r-stale-s",
                "campaign_id": cid_stale_staging,
                "application": "gromacs",
                "workload": "water_bare",
                "experiment_name": "gromacs.water_bare.e2",
                "system": "local",
                "env_hash": "sha256:" + "1" * 64,
                "params": {"n_nodes": 1},
                "status": "STAGING",
                "attempts": 0,
                "ir_sha256": f"sha256:{shared_digest}",
                "updated_at": t0,
            },
            {
                "run_id": "r-exec",
                "campaign_id": cid_exec,
                "application": "gromacs",
                "workload": "water_bare",
                "experiment_name": "gromacs.water_bare.e3",
                "system": "local",
                "env_hash": "sha256:" + "1" * 64,
                "params": {"n_nodes": 1},
                "status": "SUCCEEDED",
                "attempts": 1,
                "ir_sha256": f"sha256:{exec_digest}",
                "updated_at": t0,
            },
            {
                "run_id": "r-active",
                "campaign_id": cid_active,
                "application": "gromacs",
                "workload": "water_bare",
                "experiment_name": "gromacs.water_bare.e4",
                "system": "local",
                "env_hash": "sha256:" + "1" * 64,
                "params": {"n_nodes": 1},
                "status": "STAGING",
                "attempts": 0,
                "ir_sha256": f"sha256:{active_digest}",
                "updated_at": t0,
            },
            {
                "run_id": "r-active-shared",
                "campaign_id": cid_active,
                "application": "gromacs",
                "workload": "water_bare",
                "experiment_name": "gromacs.water_bare.e5",
                "system": "local",
                "env_hash": "sha256:" + "1" * 64,
                "params": {"n_nodes": 1},
                "status": "STAGING",
                "attempts": 0,
                "ir_sha256": f"sha256:{shared_digest}",
                "updated_at": t0,
            },
        ],
    )
    writer.append_rows(
        "attempts",
        [
            {
                "campaign_id": cid_exec,
                "run_id": "r-exec",
                "attempt": 1,
                "status": "SUCCEEDED",
                "updated_at": t0,
            }
        ],
    )

    # Dispatch manifests for pruned & kept campaigns
    (frontiers_dir / "dispatch_stale_c.json").write_text(
        json.dumps({"campaign_id": cid_stale_canceled, "experiment_ir_refs": {}}),
        encoding="utf-8",
    )
    (frontiers_dir / "dispatch_stale_s.json").write_text(
        json.dumps({"campaign_id": cid_stale_staging, "experiment_ir_refs": {}}),
        encoding="utf-8",
    )
    (frontiers_dir / "dispatch_exec.json").write_text(
        json.dumps({"campaign_id": cid_exec, "experiment_ir_refs": {}}),
        encoding="utf-8",
    )
    (frontiers_dir / "dispatch_F0.json").write_text(
        json.dumps({"campaign_id": cid_active, "experiment_ir_refs": {}}),
        encoding="utf-8",
    )

    expected_pruned = sorted([cid_stale_canceled, cid_stale_staging])

    # 1. dry_run=True previews exact counts without deleting anything
    dry = prune_superseded_staging(
        lh_root,
        cas_root=cas_root,
        frontiers_dir=frontiers_dir,
        dry_run=True,
        prefer_duckdb=prefer_duckdb,
    )
    assert dry["dry_run"] is True
    assert dry["pruned_campaigns"] == expected_pruned
    assert dry["pruned_manifests"] == 2
    assert dry["pruned_cas_blobs"] == 1
    if backend_mode == "mirrored":
        assert dry["pruned_partitions"] == 4  # 2 campaigns x (campaigns + runs)
    assert (frontiers_dir / "dispatch_stale_c.json").is_file()
    assert reg.cas.exists(stale_only_digest)

    # 2. dry_run=False physically prunes superseded staging while preserving active & executed
    real = prune_superseded_staging(
        lh_root,
        cas_root=cas_root,
        frontiers_dir=frontiers_dir,
        dry_run=False,
        prefer_duckdb=prefer_duckdb,
    )
    assert real["dry_run"] is False
    assert real["pruned_campaigns"] == expected_pruned
    assert real["pruned_manifests"] == 2
    assert real["pruned_cas_blobs"] == 1

    # Stale manifests & exclusive CAS blob removed; active/executed/shared/inventory preserved
    assert not (frontiers_dir / "dispatch_stale_c.json").exists()
    assert not (frontiers_dir / "dispatch_stale_s.json").exists()
    assert (frontiers_dir / "dispatch_exec.json").is_file()
    assert (frontiers_dir / "dispatch_F0.json").is_file()
    assert not reg.cas.exists(stale_only_digest)
    assert reg.cas.exists(shared_digest)
    assert reg.cas.exists(active_digest)
    assert reg.cas.exists(exec_digest)
    assert reg.cas.exists(inv_digest)

    cat = LakehouseCatalog(lh_root, prefer_duckdb=prefer_duckdb)
    remaining_cids = {r["campaign_id"] for r in cat.query("SELECT campaign_id FROM campaigns")}
    assert remaining_cids == {cid_exec, cid_active}
    remaining_runs = {r["run_id"] for r in cat.query("SELECT run_id FROM v_active_runs")}
    assert remaining_runs == {"r-exec", "r-active", "r-active-shared"}

    if backend_mode == "mirrored":
        assert not (
            lh_root / "tables" / "v2" / "runs" / f"campaign_id={cid_stale_canceled}"
        ).exists()
        assert not (
            lh_root / "tables" / "v2" / "runs" / f"campaign_id={cid_stale_staging}"
        ).exists()
        runs_manifest = writer.read_manifest("runs")
        assert all(cid_stale_canceled not in f for f in runs_manifest["files"])
        assert all(cid_stale_staging not in f for f in runs_manifest["files"])
        assert runs_manifest["row_count"] == 3
        sq_cids = {
            r["campaign_id"]
            for r in SqliteFallbackCatalog(lh_root).query("SELECT campaign_id FROM campaigns")
        }
        assert sq_cids == {cid_exec, cid_active}


def test_clean_materialized_dirs_stale_materialized_experiments_and_symlinks(tmp_path):
    """Verify `clean_materialized_dirs()` across all 3 modes (`stale`, `materialized`,
    `experiments`), empty-parent pruning, and external symlink safety."""
    ws = tmp_path / "ws_clean_dirs"
    ramble_dir = ws / ".ramble"
    lh_root = ramble_dir / "lakehouse"
    ir_dir = ramble_dir / "ir"
    ir_dir.mkdir(parents=True)

    cid_active = generate_ulid()
    cid_exec = generate_ulid()
    cid_stale_c = generate_ulid()
    cid_stale_s = generate_ulid()
    cid_orphan = generate_ulid()  # Already pruned from Lakehouse DB

    (ir_dir / "campaign.ir.json").write_text(
        json.dumps({"campaign_id": cid_active, "materialize": "lazy"}),
        encoding="utf-8",
    )

    t0 = datetime(2026, 11, 20, 13, 0, 0, tzinfo=timezone.utc)
    writer = LakehouseWriter(lh_root, mirror_sqlite_fallback=True)
    writer.append_rows(
        "campaigns",
        [
            {
                "campaign_id": cid_active,
                "name": "active",
                "mode": "matrix",
                "ir_json": "{}",
                "state_store_uri": "file:///s",
                "status": "STAGING",
                "updated_at": t0,
            },
            {
                "campaign_id": cid_exec,
                "name": "exec",
                "mode": "matrix",
                "ir_json": "{}",
                "state_store_uri": "file:///s",
                "status": "SUCCEEDED",
                "updated_at": t0,
            },
            {
                "campaign_id": cid_stale_c,
                "name": "stale_c",
                "mode": "matrix",
                "ir_json": "{}",
                "state_store_uri": "file:///s",
                "status": "CANCELED",
                "updated_at": t0,
            },
            {
                "campaign_id": cid_stale_s,
                "name": "stale_s",
                "mode": "matrix",
                "ir_json": "{}",
                "state_store_uri": "file:///s",
                "status": "STAGING",
                "updated_at": t0,
            },
        ],
    )
    writer.append_rows(
        "attempts",
        [
            {
                "campaign_id": cid_exec,
                "run_id": "exec-r1",
                "attempt": 1,
                "status": "SUCCEEDED",
                "updated_at": t0,
            }
        ],
    )

    def _mk_manifest_dir(path, cid: str, run_id: str) -> None:
        path.mkdir(parents=True, exist_ok=True)
        (path / "execute_experiment").write_text("#!/usr/bin/env bash\n", encoding="utf-8")
        (path / "RECONSTRUCTED_MANIFEST.json").write_text(
            json.dumps({"campaign_id": cid, "run_id": run_id}),
            encoding="utf-8",
        )

    # Create external directory to prove symlinks never delete outside workspace_root
    outside_dir = tmp_path / "external_precious"
    outside_dir.mkdir()
    precious_file = outside_dir / "precious.dat"
    precious_file.write_text("do-not-delete", encoding="utf-8")

    # Reconstructed dirs under experiments/
    d_active = ws / "experiments" / "gromacs" / "water_bare" / "active_exp"
    d_exec = ws / "experiments" / "gromacs" / "water_bare" / "exec_exp"
    d_stale_c = ws / "experiments" / "old_app" / "wl1" / "stale_canceled"
    d_orphan = ws / "experiments" / "old_app" / "wl2" / "orphan_exp"
    _mk_manifest_dir(d_active, cid_active, "r-act")
    _mk_manifest_dir(d_exec, cid_exec, "r-exec")
    _mk_manifest_dir(d_stale_c, cid_stale_c, "r-sc")
    _mk_manifest_dir(d_orphan, cid_orphan, "r-orph")
    (d_stale_c / "ext_input_link").symlink_to(outside_dir)

    # Hand-created eager v1 dir (NO RECONSTRUCTED_MANIFEST.json!)
    d_eager = ws / "experiments" / "hostname" / "local" / "eager_v1"
    d_eager.mkdir(parents=True)
    (d_eager / "execute_experiment").write_text(
        "#!/usr/bin/env bash\nhostname\n", encoding="utf-8"
    )
    (d_eager / "ext_link").symlink_to(outside_dir)

    # Reconstructed dirs under .ramble/inspected/
    i_stale_s = ramble_dir / "inspected" / "stale_s_a1"
    i_orphan = ramble_dir / "inspected" / "orphan_a1"
    i_exec = ramble_dir / "inspected" / "exec_a1"
    _mk_manifest_dir(i_stale_s, cid_stale_s, "r-ss")
    _mk_manifest_dir(i_orphan, cid_orphan, "r-orph-i")
    _mk_manifest_dir(i_exec, cid_exec, "r-exec-i")

    # Symlink directly under experiments/ pointing outside workspace
    top_link = ws / "experiments" / "outside_symlink"
    top_link.symlink_to(outside_dir)

    # 1. mode="stale" dry-run previews 4 stale/orphaned dirs and touches nothing
    dry_stale = clean_materialized_dirs(ws, mode="stale", dry_run=True)
    expected_stale = sorted([str(d_stale_c), str(d_orphan), str(i_stale_s), str(i_orphan)])
    assert dry_stale["dry_run"] is True
    assert dry_stale["removed_dirs"] == expected_stale
    assert dry_stale["removed_count"] == 4
    assert dry_stale["pruned_empty_parents"] >= 3  # wl1, wl2, old_app
    assert d_stale_c.is_dir() and i_stale_s.is_dir()

    # Execute mode="stale": deletes stale & orphan + empty old_app tree; keeps active/exec/eager
    res_stale = clean_materialized_dirs(ws, mode="stale", dry_run=False)
    assert res_stale["removed_dirs"] == expected_stale
    assert res_stale["removed_count"] == 4
    assert not d_stale_c.exists()
    assert not d_orphan.exists()
    assert not (ws / "experiments" / "old_app").exists()  # empty parent dirs pruned!
    assert not i_stale_s.exists()
    assert not i_orphan.exists()
    assert d_active.is_dir()
    assert d_exec.is_dir()
    assert d_eager.is_dir()
    assert i_exec.is_dir()
    assert precious_file.is_file()

    # 2. mode="materialized": removes ALL remaining manifest dirs (incl. active & exec!)
    #    while preserving hand-created eager_v1 dir without RECONSTRUCTED_MANIFEST.json
    res_mat = clean_materialized_dirs(ws, mode="materialized", dry_run=False)
    expected_mat = sorted([str(d_active), str(d_exec), str(i_exec)])
    assert res_mat["removed_dirs"] == expected_mat
    assert res_mat["removed_count"] == 3
    assert not (ws / "experiments" / "gromacs").exists()
    assert not (ramble_dir / "inspected").exists()  # stop root removed once empty!
    assert d_eager.is_dir()
    assert precious_file.is_file()

    # 3. mode="experiments": removes eager dir + top-level symlink without touching outside_dir!
    dry_exp = clean_materialized_dirs(ws, mode="experiments", dry_run=True)
    assert dry_exp["removed_count"] == 2
    assert d_eager.is_dir() and top_link.is_symlink()

    res_exp = clean_materialized_dirs(ws, mode="experiments", dry_run=False)
    assert res_exp["removed_count"] == 2
    assert not (ws / "experiments").exists()
    assert outside_dir.is_dir()
    assert precious_file.read_text(encoding="utf-8") == "do-not-delete"

    # 4. Guard when `experiments/` ITSELF is a symlink pointing outside the workspace
    (ws / "experiments").symlink_to(outside_dir)
    res_link_root = clean_materialized_dirs(ws, mode="experiments", dry_run=False)
    assert res_link_root["removed_count"] == 0
    assert precious_file.read_text(encoding="utf-8") == "do-not-delete"

    with pytest.raises(ValueError, match="Unsupported clean_materialized_dirs mode"):
        clean_materialized_dirs(ws, mode="invalid")  # type: ignore[arg-type]


def test_retire_avoids_ir_json_duplication_prune_cleans_orphans_and_vacuums_sqlite(tmp_path):
    """Verify `retire_superseded_staging_campaigns()` stores lightweight `ir_json="{}"`
    instead of duplicating multi-MB blobs, `SqliteFallbackCatalog.delete_campaigns()` runs
    `VACUUM` to physically reclaim disk space, and `prune_superseded_staging()` removes
    orphaned `RECONSTRUCTED_MANIFEST.json` dirs even when `pruned_cids == []`."""
    ws = tmp_path / "ws_vacuum"
    ramble_dir = ws / ".ramble"
    lh_root = ramble_dir / "lakehouse"
    ir_dir = ramble_dir / "ir"
    ir_dir.mkdir(parents=True)

    writer = LakehouseWriter(lh_root, mirror_sqlite_fallback=True)
    big_ir_blob = json.dumps({"payload": "x" * (1024 * 1024)})  # ~1 MiB
    t0 = datetime(2026, 11, 20, 13, 0, 0, tzinfo=timezone.utc)
    cid_stale = generate_ulid()
    cid_active = generate_ulid()

    writer.append_rows(
        "campaigns",
        [
            {
                "campaign_id": cid_stale,
                "name": "huge_stale",
                "mode": "matrix",
                "ir_json": big_ir_blob,
                "state_store_uri": "file:///s",
                "status": "STAGING",
                "updated_at": t0,
            },
            {
                "campaign_id": cid_active,
                "name": "active",
                "mode": "matrix",
                "ir_json": "{}",
                "state_store_uri": "file:///s",
                "status": "STAGING",
                "updated_at": t0 + timedelta(seconds=10),
            },
        ],
    )
    writer.append_rows(
        "runs",
        [
            {
                "run_id": "r-stale",
                "campaign_id": cid_stale,
                "application": "gromacs",
                "workload": "water_bare",
                "experiment_name": "gromacs.water_bare.t1",
                "system": "local",
                "env_hash": "sha256:" + "a" * 64,
                "params": {"n_nodes": 1},
                "status": "STAGING",
                "attempts": 0,
                "updated_at": t0,
            },
            {
                "run_id": "r-active",
                "campaign_id": cid_active,
                "application": "gromacs",
                "workload": "water_bare",
                "experiment_name": "gromacs.water_bare.t2",
                "system": "local",
                "env_hash": "sha256:" + "a" * 64,
                "params": {"n_nodes": 1},
                "status": "STAGING",
                "attempts": 0,
                "updated_at": t0 + timedelta(seconds=10),
            },
        ],
    )
    (ir_dir / "campaign.ir.json").write_text(
        json.dumps({"campaign_id": cid_active, "materialize": "lazy"}),
        encoding="utf-8",
    )

    # 1. Retiring stale campaign MUST NOT duplicate the ~1 MiB ir_json blob!
    retired = retire_superseded_staging_campaigns(lh_root, cid_active)
    assert retired == [cid_stale]

    db_path = lh_root / "_catalog" / "catalog_fallback.sqlite"
    conn = sqlite3.connect(str(db_path))
    try:
        tombstone_len = conn.execute(
            "SELECT LENGTH(ir_json) FROM raw_campaigns "
            "WHERE campaign_id = ? AND status = 'CANCELED'",
            (cid_stale,),
        ).fetchone()[0]
    finally:
        conn.close()
    assert tombstone_len == 2  # "{}" instead of ~1 MiB!

    # Also verify DuckDB v_v1_results_export stays valid against tombstone "{}"
    duck_cat = LakehouseCatalog(lh_root, prefer_duckdb=True)
    assert len(duck_cat.query("SELECT run_id, v1_compat_json FROM v_v1_results_export")) == 2

    size_before_vacuum = db_path.stat().st_size
    assert size_before_vacuum > 900_000

    # Place a reconstructed dir for the stale campaign under experiments/
    stale_dir = ws / "experiments" / "gromacs" / "water_bare" / "t1"
    stale_dir.mkdir(parents=True)
    (stale_dir / "RECONSTRUCTED_MANIFEST.json").write_text(
        json.dumps({"campaign_id": cid_stale, "run_id": "r-stale"}),
        encoding="utf-8",
    )

    # clean_stale_dirs=False leaves the stale dir intact during dry_run preview
    res_skip_dirs = prune_superseded_staging(lh_root, clean_stale_dirs=False, dry_run=True)
    assert res_skip_dirs["removed_dirs"] == []
    assert res_skip_dirs["removed_dir_count"] == 0

    # Full prune deletes campaign rows, VACUUMs SQLite to reclaim disk, AND deletes stale_dir
    res = prune_superseded_staging(lh_root, dry_run=False)
    assert res["pruned_campaigns"] == [cid_stale]
    assert res["removed_dirs"] == [str(stale_dir)]
    assert res["removed_dir_count"] == 1
    assert not (ws / "experiments").exists()

    size_after_vacuum = db_path.stat().st_size
    assert size_after_vacuum < size_before_vacuum // 4

    # 2. Repeat prune when DB already clean, with an orphaned dir left behind
    orphan_dir = ramble_dir / "inspected" / "orphan_run_a1"
    orphan_dir.mkdir(parents=True)
    (orphan_dir / "RECONSTRUCTED_MANIFEST.json").write_text(
        json.dumps({"campaign_id": "already-pruned-cid", "run_id": "r-old"}),
        encoding="utf-8",
    )
    res_orphan = prune_superseded_staging(lh_root, dry_run=False)
    assert res_orphan["pruned_campaigns"] == []
    assert res_orphan["removed_dirs"] == [str(orphan_dir)]
    assert res_orphan["removed_dir_count"] == 1
    assert not (ramble_dir / "inspected").exists()


@pytest.mark.parametrize("prefer_duckdb", [True, False])
def test_materialize_run_on_demand_reuses_catalog_session(tmp_path, monkeypatch, prefer_duckdb):
    """Verify passing `catalog=` into `materialize_run_on_demand()` inside `catalog.session()`
    opens DuckDB/SQLite exactly ONCE across multiple materialized runs."""
    import ramble.lakehouse.duckdb_catalog as cat_mod

    ws = tmp_path / f"ws_batch_mat_{prefer_duckdb}"
    (ws / "configs").mkdir(parents=True)
    (ws / "configs" / "ramble.yaml").write_text("ramble: {}\n", encoding="utf-8")

    cid = generate_ulid()
    exps = tuple(_make_sample_experiment_ir(cid, f"exp_{i}", i) for i in range(4))
    camp = CampaignIR(
        campaign_id=cid,
        name="batch_mat",
        mode=CampaignMode.MATRIX,
        materialize=MaterializationMode.LAZY,
        experiments=exps,
    )
    reg = HybridArtifactRegistry(ws / ".ramble" / "cas")
    ir_refs = materialize_frontier_lazy(ws, reg, camp, frontier_id="F0")

    lh_root = ws / ".ramble" / "lakehouse"
    writer = LakehouseWriter(lh_root, force_sqlite_only=(not prefer_duckdb))
    writer.append_rows(
        "campaigns",
        [
            {
                "campaign_id": cid,
                "name": "batch_mat",
                "mode": "matrix",
                "ir_json": "{}",
                "state_store_uri": "file:///s",
                "status": "STAGING",
            }
        ],
    )
    writer.append_rows(
        "runs",
        [
            {
                "run_id": exp.run_id,
                "campaign_id": cid,
                "application": "my_app",
                "workload": "bench_wl",
                "experiment_name": exp.name,
                "system": "local_sys",
                "env_hash": exp.env_hash,
                "params": {"idx": i, "n_nodes": 1},
                "status": "STAGING",
                "attempts": 0,
                "materialize_mode": "lazy",
                "ir_sha256": ir_refs[exp.run_id].replace("cas:", ""),
            }
            for i, exp in enumerate(exps)
        ],
    )

    open_count = 0
    cat = LakehouseCatalog(lh_root, prefer_duckdb=prefer_duckdb)
    if prefer_duckdb:
        real_open = cat_mod.open_catalog

        def _count_open(*args, **kwargs):
            nonlocal open_count
            open_count += 1
            return real_open(*args, **kwargs)

        monkeypatch.setattr(cat_mod, "open_catalog", _count_open)
    else:
        real_open_ro = cat._sqlite.open_readonly

        def _count_open_ro():
            nonlocal open_count
            open_count += 1
            return real_open_ro()

        monkeypatch.setattr(cat._sqlite, "open_readonly", _count_open_ro)

    with cat.session():
        for exp in exps:
            out_dir = materialize_run_on_demand(
                lh_root,
                reg,
                exp.run_id,
                workspace_root=ws,
                verify_hashes=True,
                prefer_duckdb=prefer_duckdb,
                catalog=cat,
            )
            assert out_dir == ws.resolve() / "experiments" / "my_app" / "bench_wl" / exp.name
            assert (out_dir / "execute_experiment").is_file()
            assert (out_dir / "RECONSTRUCTED_MANIFEST.json").is_file()

    assert open_count == 1
    assert cat._session_conn is None
    assert cat._session_depth == 0
