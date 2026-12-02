# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Tests for `ramble.lakehouse.analyze_ingest` and filtered `project_v1_results`."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import subprocess
import sys
from datetime import timedelta
from pathlib import Path

import jsonschema
import pytest
import yaml

import ramble.uploader
from ramble.ir import (
    EnvironmentStackIR,
    ExecutableIR,
    ExperimentIR,
    LayerIR,
    LayerKind,
    MetricExtractorIR,
    SystemProfileIR,
    WorkloadIR,
    compute_env_hash,
    generate_ulid,
)
from ramble.ir.ids import CAMPAIGN_ID_RE
from ramble.lakehouse import (
    LakehouseCatalog,
    LakehouseWriter,
    V1ResultsPayload,
    extract_foms_from_experiment,
    ingest_v1_results_to_lakehouse,
    project_v1_results,
    render_v1_results_files,
    render_v1_results_text,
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
from ramble.state.models import utc_now


class _MockSoftwareInfo:
    """Duck-typed Ramble v1 SoftwareInfo object exposing `to_dict()`."""

    def __init__(self, name: str, version: str, compiler: str = "gcc", variants: str = "") -> None:
        self.name = name
        self.version = version
        self.compiler = compiler
        self.compiler_version = "12.2.0"
        self.target = "x86_64"
        self.variants = variants

    def to_dict(self) -> dict[str, str]:
        return {
            "name": self.name,
            "version": self.version,
            "compiler": self.compiler,
            "compiler_version": self.compiler_version,
            "target": self.target,
            "variants": self.variants,
        }


def _make_experiment_ir(
    cid: str,
    name: str,
    *,
    application: str = "gromacs",
    workload: str = "water_gmx50",
    extractors: tuple[MetricExtractorIR, ...] = (),
) -> ExperimentIR:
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
    sys_prof = SystemProfileIR(name="cluster_a", workflow_manager="local")
    wl = WorkloadIR(
        name=workload,
        application=application,
        authoring_tier=2,
        executables=(ExecutableIR(name="run", argv=("echo", "ok")),),
        metric_extractors=extractors,
    )
    return ExperimentIR(
        campaign_id=cid,
        run_id=generate_ulid(),
        name=name,
        workload=wl,
        system=sys_prof,
        environment=env_stack,
        env_hash=env_hash,
        params={"n_nodes": 2, "processes_per_node": 4, "n_ranks": 8, "n_threads": 1},
    )


def _sample_v1_results(
    ws_name: str = "classic_bench",
    ws_hash: str = "abc123def4567890",
    *,
    perf_val: str = "42.5",
    setup_status: str = "SETUP",
) -> dict[str, object]:
    return {
        "workspace_name": ws_name,
        "workspace_hash": ws_hash,
        "ramble_version": "0.9.0",
        "metadata": {
            "benchpark_system": "frontier",
            "site": "ornl",
        },
        "experiments": [
            {
                "name": "gromacs.water_gmx50.n2",
                "application_name": "gromacs",
                "workload_name": "water_gmx50",
                "RAMBLE_STATUS": "SUCCESS",
                "EXPERIMENT_STATUS": "SUCCESS",
                "N_REPEATS": 1,
                "n_nodes": 2,
                "processes_per_node": 4,
                "n_ranks": 8,
                "n_threads": 2,
                "TAGS": ["scaling", "tier=gold"],
                "RAMBLE_VARIABLES": {
                    "n_nodes": 2,
                    "processes_per_node": 4,
                    "n_ranks": 8,
                    "n_threads": 2,
                    "system": "frontier",
                },
                "SOFTWARE": {
                    "spack": [
                        {
                            "name": "gromacs",
                            "version": "2024.1",
                            "compiler": "gcc",
                            "compiler_version": "12.2.0",
                            "target": "x86_64",
                            "variants": "+mpi",
                        },
                        _MockSoftwareInfo("openmpi", "5.0.2", variants="+cuda"),
                    ]
                },
                "CONTEXTS": [
                    {
                        "name": "null",
                        "display_name": "default (null) context",
                        "foms": [
                            {
                                "name": "Performance",
                                "value": perf_val,
                                "units": "ns/day",
                                "origin": "gromacs",
                                "origin_type": "application",
                                "fom_type": "THROUGHPUT",
                            },
                            {
                                "name": "machine-type",
                                "value": "a3-highgpu-8g",
                                "units": "",
                                "origin": "gcp-metadata",
                                "origin_type": "modifier",
                                "fom_type": "INFO",
                            },
                        ],
                    },
                    {
                        "name": "steady",
                        "display_name": "steady context",
                        "foms": [
                            {
                                "name": "Wall Time",
                                "value": "11.25",
                                "units": "s",
                                "origin": "gromacs",
                                "origin_type": "application",
                                "fom_type": "TIME",
                            }
                        ],
                    },
                ],
            },
            {
                "name": "hostname.local.r1",
                "application_name": "hostname",
                "workload_name": "local",
                "RAMBLE_STATUS": setup_status,
                "EXPERIMENT_STATUS": setup_status,
                "N_REPEATS": 0,
                "n_nodes": 1,
                "processes_per_node": 1,
                "n_ranks": 1,
                "n_threads": 1,
                "TAGS": [],
                "RAMBLE_VARIABLES": {"n_nodes": 1, "processes_per_node": 1},
                "SOFTWARE": {},
                "CONTEXTS": (
                    [
                        {
                            "name": "null",
                            "display_name": "default (null) context",
                            "foms": [
                                {
                                    "name": "Possible hostname",
                                    "value": "node-42.cluster.local",
                                    "units": "",
                                    "origin": "hostname",
                                    "origin_type": "application",
                                    "fom_type": "INFO",
                                }
                            ],
                        }
                    ]
                    if setup_status == "SUCCESS"
                    else []
                ),
            },
            {
                "name": "gromacs.water_gmx50.failed_case",
                "application_name": "gromacs",
                "workload_name": "water_gmx50",
                "RAMBLE_STATUS": "FAILED",
                "EXPERIMENT_STATUS": "FAILED",
                "N_REPEATS": 1,
                "n_nodes": 4,
                "processes_per_node": 4,
                "n_ranks": 16,
                "n_threads": 1,
                "TAGS": ["failure-check"],
                "RAMBLE_VARIABLES": {"n_nodes": 4, "processes_per_node": 4},
                "SOFTWARE": {},
                "CONTEXTS": [],
            },
            {
                "name": "gromacs.water_gmx50.unknown_case",
                "application_name": "gromacs",
                "workload_name": "water_gmx50",
                "RAMBLE_STATUS": "UNRESOLVED",
                "EXPERIMENT_STATUS": "UNRESOLVED",
                "N_REPEATS": 0,
                "n_nodes": 1,
                "processes_per_node": 1,
                "n_ranks": 1,
                "n_threads": 1,
                "TAGS": [],
                "RAMBLE_VARIABLES": {"n_nodes": 1},
                "SOFTWARE": {},
                "CONTEXTS": [],
            },
        ],
    }


@pytest.mark.parametrize("force_sqlite_only", [False, True])
def test_extract_foms_from_experiment_numeric_string_contexts_and_runtime(
    tmp_path: Path, force_sqlite_only: bool
) -> None:
    """Verify `extract_foms_from_experiment` handles numeric/string FOMs, contexts,
    `extra_foms`, `wall_sec` runtime isolation, empty logs, and Lakehouse persistence."""
    cid = generate_ulid()
    extractors = (
        MetricExtractorIR(
            name="Performance",
            source="regex",
            context="fom",
            pattern=r"Performance:\s+(?P<perf>[0-9.]+)\s+ns/day",
            group_name="perf",
            unit="ns/day",
            fom_type="THROUGHPUT",
        ),
        MetricExtractorIR(
            name="Step Time",
            source="regex",
            context="fom",
            pattern=r"Step time:\s+(?P<sec>[0-9.]+)\s+s",
            group_name="sec",
            unit="s",
            fom_type="TIME",
            fom_context_regex=r"^Phase:\s+(?P<phase>\S+)",
        ),
        MetricExtractorIR(
            name="Possible hostname",
            source="regex",
            context="fom",
            pattern=r"^HOST=(?P<hostname>[A-Za-z0-9._-]+)$",
            group_name="hostname",
            unit="",
            fom_type="INFO",
        ),
        MetricExtractorIR(
            name="Ignored SDK Metric",
            source="sdk",
            context="fom",
            pattern=r"HOST=(?P<hostname>\S+)",
        ),
    )
    exp = _make_experiment_ir(cid, "gromacs.water_gmx50.n2", extractors=extractors)

    # Empty log with no wall_sec produces zero rows
    assert extract_foms_from_experiment(exp, "") == []
    # Empty log with wall_sec produces only runtime wall_sec row
    only_wall = extract_foms_from_experiment(exp, "", wall_sec=3.25)
    assert len(only_wall) == 1
    assert only_wall[0]["metric_name"] == "wall_sec"
    assert only_wall[0]["context"] == "runtime"
    assert only_wall[0]["value"] == pytest.approx(3.25)

    log_text = "\n".join(
        [
            "HOST=compute-node-07.internal",
            "Phase: warmup",
            "Step time: 4.50 s",
            "Phase: steady",
            "Step time: 1.25 s",
            "Performance: 58.75 ns/day",
            "CPU_MODEL: AMD-EPYC-9654",
            "APP_EXTRA: 99.5",
        ]
    )
    extra_foms: list[dict[str, object]] = [
        {
            "name": "CPU Model",
            "regex": r"^CPU_MODEL:\s+(?P<model>\S+)$",
            "group": "model",
            "units": "",
            "fom_type": "info",
            "origin": "lscpu",
        },
        {
            "name": "App Extra Score",
            "regex": r"^APP_EXTRA:\s+([0-9.]+)$",
            "group": 1,
            "units": "pts",
            "fom_type": "measure",
            "origin": "gromacs",
            "origin_type": "application",
        },
    ]

    rows = extract_foms_from_experiment(
        exp,
        log_text,
        attempt=2,
        wall_sec=12.75,
        exit_code=0,
        extra_foms=extra_foms,
    )

    by_key = {(r["metric_name"], r["fom_context"]): r for r in rows}
    assert ("Performance", "null") in by_key
    perf = by_key[("Performance", "null")]
    assert perf["value"] == pytest.approx(58.75)
    assert perf["value_str"] == "58.75"
    assert perf["unit"] == "ns/day"
    assert perf["fom_type"] == "THROUGHPUT"
    assert perf["higher_is_better"] is True
    assert perf["context"] == "fom"
    assert perf["source"] == "regex"
    assert perf["attempt"] == 2

    # Distinct context rows from context_regex transitions
    assert by_key[("Step Time", "warmup")]["value"] == pytest.approx(4.5)
    assert by_key[("Step Time", "steady")]["value"] == pytest.approx(1.25)
    assert by_key[("Step Time", "steady")]["higher_is_better"] is False

    # Non-numeric string FOM (value=None, value_str populated)
    host_row = by_key[("Possible hostname", "null")]
    assert host_row["value"] is None
    assert host_row["value_str"] == "compute-node-07.internal"
    assert host_row["fom_type"] == "INFO"

    # Extra FOMs: modifier keeps its origin; application maps to source="regex"
    cpu_row = by_key[("CPU Model", "null")]
    assert cpu_row["value"] is None
    assert cpu_row["value_str"] == "AMD-EPYC-9654"
    assert cpu_row["source"] == "lscpu"
    assert cpu_row["fom_type"] == "INFO"

    app_extra = by_key[("App Extra Score", "null")]
    assert app_extra["value"] == pytest.approx(99.5)
    assert app_extra["source"] == "regex"
    assert app_extra["unit"] == "pts"

    # wall_sec row uses context="runtime"
    wall_row = by_key[("wall_sec", "null")]
    assert wall_row["context"] == "runtime"
    assert wall_row["source"] == "ramble"
    assert wall_row["unit"] == "s"
    assert wall_row["value"] == pytest.approx(12.75)

    # Persist into Lakehouse and verify wall_sec is queryable in metrics_summary
    # while excluded from v1 FOM projection (`met_v1` CTE)!
    lh_root = tmp_path / f"lh_{'sqlite' if force_sqlite_only else 'duckdb'}"
    writer = LakehouseWriter(lh_root, force_sqlite_only=force_sqlite_only)
    now = utc_now()
    writer.append_rows(
        "campaigns",
        [
            {
                "campaign_id": cid,
                "name": "extract_ws",
                "mode": "matrix",
                "ir_json": json.dumps({"schema_version": "2.0.0", "campaign_id": cid}),
                "state_store_uri": f"file://{tmp_path}",
                "created_at": now,
                "updated_at": now,
                "status": "SUCCEEDED",
            }
        ],
    )
    writer.append_rows(
        "runs",
        [
            {
                "run_id": exp.run_id,
                "campaign_id": cid,
                "application": exp.workload.application,
                "workload": exp.workload.name,
                "experiment_name": exp.name,
                "system": exp.system.name,
                "env_hash": exp.env_hash,
                "params": dict(exp.params),
                "status": "SUCCEEDED",
                "attempts": 2,
                "updated_at": now,
            }
        ],
    )
    writer.append_rows("metrics_summary", rows)

    cat = LakehouseCatalog(lh_root, prefer_duckdb=(not force_sqlite_only))
    runtime_rows = cat.query(
        "SELECT metric_name, value FROM metrics_summary WHERE context = 'runtime'"
    )
    assert len(runtime_rows) == 1
    assert runtime_rows[0]["metric_name"] == "wall_sec"
    assert float(runtime_rows[0]["value"]) == pytest.approx(12.75)

    projected = project_v1_results(
        lh_root, campaign_id=cid, prefer_duckdb=(not force_sqlite_only)
    ).to_v1_dict()
    assert len(projected["experiments"]) == 1
    fom_entries = [f for ctx in projected["experiments"][0]["CONTEXTS"] for f in ctx["foms"]]
    fom_names = {f["name"] for f in fom_entries}
    assert "wall_sec" not in fom_names
    assert {"Performance", "Step Time", "Possible hostname", "CPU Model", "App Extra Score"} == (
        fom_names
    )
    fom_by_name = {f["name"]: f for f in fom_entries}
    assert fom_by_name["CPU Model"]["origin_type"] == "modifier"
    assert fom_by_name["CPU Model"]["origin"] == "lscpu"
    assert fom_by_name["App Extra Score"]["origin_type"] == "application"
    assert fom_by_name["App Extra Score"]["origin"] == "gromacs"


def test_ingest_v1_results_roundtrip_parity_idempotency_and_real_sqlite_uploader(
    tmp_path: Path,
) -> None:
    """Verify DuckDB vs SQLite parity for `ingest_v1_results_to_lakehouse` -> `project_v1_results`,
    active campaign/run_id preservation, idempotent re-ingest, and real v1 `SQLiteUploader`."""
    v1_results = _sample_v1_results()

    # 1. Pure DuckDB/Parquet vs Pure SQLite fallback (deterministic UUIDv7 campaign_id)
    lh_duck = tmp_path / "ws_duck" / ".ramble" / "lakehouse"
    lh_sqlite = tmp_path / "ws_sqlite" / ".ramble" / "lakehouse"

    res_duck = ingest_v1_results_to_lakehouse(lh_duck, v1_results, force_sqlite_only=False)
    res_sqlite = ingest_v1_results_to_lakehouse(lh_sqlite, v1_results, force_sqlite_only=True)

    assert res_duck == res_sqlite
    assert res_duck["runs_ingested"] == 4
    assert res_duck["metrics_ingested"] == 3
    assert CAMPAIGN_ID_RE.match(res_duck["campaign_id"])

    proj_duck = project_v1_results(
        lh_duck, campaign_id=res_duck["campaign_id"], prefer_duckdb=True
    ).to_v1_dict()
    proj_sqlite = project_v1_results(
        lh_sqlite, campaign_id=res_sqlite["campaign_id"], prefer_duckdb=False
    ).to_v1_dict()

    # Byte-identical JSON projection across DuckDB and SQLite fallback!
    assert json.dumps(proj_duck, sort_keys=True) == json.dumps(proj_sqlite, sort_keys=True)

    assert proj_duck["workspace_name"] == "classic_bench"
    assert proj_duck["workspace_hash"] == "abc123def4567890"
    assert proj_duck["metadata"] == {"benchpark_system": "frontier", "site": "ornl"}

    by_name = {e["name"]: e for e in proj_duck["experiments"]}
    assert by_name["gromacs.water_gmx50.n2"]["RAMBLE_STATUS"] == "SUCCESS"
    assert by_name["hostname.local.r1"]["RAMBLE_STATUS"] == "SETUP"
    assert by_name["gromacs.water_gmx50.failed_case"]["RAMBLE_STATUS"] == "FAILED"
    assert by_name["gromacs.water_gmx50.unknown_case"]["RAMBLE_STATUS"] == "UNRESOLVED"
    assert sorted(p["name"] for p in by_name["gromacs.water_gmx50.n2"]["SOFTWARE"]["spack"]) == [
        "gromacs",
        "openmpi",
    ]
    assert by_name["hostname.local.r1"]["SOFTWARE"] == {}

    # 2. Idempotent re-ingest with updated FOM & status transition (SETUP -> SUCCESS)
    v1_updated = _sample_v1_results(perf_val="61.0", setup_status="SUCCESS")
    res_duck_2 = ingest_v1_results_to_lakehouse(lh_duck, v1_updated, force_sqlite_only=False)
    res_sqlite_2 = ingest_v1_results_to_lakehouse(lh_sqlite, v1_updated, force_sqlite_only=True)
    assert res_duck_2["campaign_id"] == res_duck["campaign_id"]
    assert res_sqlite_2["campaign_id"] == res_sqlite["campaign_id"]

    # Zero duplicate runs in either catalog!
    duck_runs = LakehouseCatalog(lh_duck, prefer_duckdb=True).query("SELECT run_id FROM runs")
    sqlite_runs = LakehouseCatalog(lh_sqlite, prefer_duckdb=False).query("SELECT run_id FROM runs")
    assert len(duck_runs) == 4
    assert len(sqlite_runs) == 4

    proj_duck_2 = project_v1_results(
        lh_duck, campaign_id=res_duck["campaign_id"], prefer_duckdb=True
    ).to_v1_dict()
    proj_sqlite_2 = project_v1_results(
        lh_sqlite, campaign_id=res_sqlite["campaign_id"], prefer_duckdb=False
    ).to_v1_dict()
    assert json.dumps(proj_duck_2, sort_keys=True) == json.dumps(proj_sqlite_2, sort_keys=True)

    by_name_2 = {e["name"]: e for e in proj_duck_2["experiments"]}
    assert by_name_2["hostname.local.r1"]["RAMBLE_STATUS"] == "SUCCESS"
    host_foms = [f for c in by_name_2["hostname.local.r1"]["CONTEXTS"] for f in c["foms"]]
    assert host_foms[0]["name"] == "Possible hostname"
    assert host_foms[0]["value"] == "node-42.cluster.local"
    assert host_foms[0]["origin_type"] == "application"

    gmx_foms = {
        f["name"]: f for c in by_name_2["gromacs.water_gmx50.n2"]["CONTEXTS"] for f in c["foms"]
    }
    assert gmx_foms["Performance"]["value"] == "61.0"

    # 3. Feed projected output DIRECTLY into Ramble's REAL unchanged v1 SQLiteUploader!
    formatted = ramble.uploader.format_data(proj_duck_2)
    assert len(formatted) == 4

    db_path = str(tmp_path / "v1_roundtrip.sqlite")
    uploader = ramble.uploader.SQLiteUploader()
    uploader.create_tables(db_path)
    uploader.perform_upload(db_path, formatted)

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        meta_rows = [dict(r) for r in conn.execute("SELECT * FROM metadata").fetchall()]
        meta_map = {r["key"]: r["value"] for r in meta_rows}
        assert meta_map["db_schema_version"] == db_schema_version
        for row in meta_rows:
            jsonschema.validate(row, metadata_schema[metadata_schema_version])

        exp_rows = [dict(r) for r in conn.execute("SELECT * FROM experiments").fetchall()]
        assert len(exp_rows) == 4
        for row in exp_rows:
            jsonschema.validate(row, experiment_schema[experiment_schema_version])
        gmx_db = next(r for r in exp_rows if r["name"] == "gromacs.water_gmx50.n2")
        assert gmx_db["node_type"] == "a3-highgpu-8g"
        assert gmx_db["n_nodes"] == 2
        assert gmx_db["n_ranks"] == 8

        fom_rows = [dict(r) for r in conn.execute("SELECT * FROM foms").fetchall()]
        assert len(fom_rows) == 4
        for row in fom_rows:
            jsonschema.validate(row, fom_schema[fom_schema_version])

        exp_meta_rows = [
            dict(r) for r in conn.execute("SELECT * FROM experiments_metadata").fetchall()
        ]
        assert len(exp_meta_rows) == 8  # 2 metadata keys x 4 experiments
        for row in exp_meta_rows:
            jsonschema.validate(
                row, experiments_metadata_schema[experiments_metadata_schema_version]
            )

        sw_rows = [dict(r) for r in conn.execute("SELECT * FROM software").fetchall()]
        assert len(sw_rows) == 2  # 2 spack packages on gromacs.water_gmx50.n2 only
        for row in sw_rows:
            jsonschema.validate(row, software_db_schema[software_db_schema_version])
    finally:
        conn.close()


@pytest.mark.parametrize("force_sqlite_only", [False, True])
def test_ingest_reuses_active_campaign_id_and_staged_run_ids(
    tmp_path: Path, force_sqlite_only: bool
) -> None:
    """Verify `ingest_v1_results_to_lakehouse` reuses active `campaign_id` from
    `<ws>/.ramble/ir/campaign.ir.json` and preserves existing staged `run_id`s."""
    ws_root = tmp_path / f"hybrid_ws_{'sqlite' if force_sqlite_only else 'duckdb'}"
    ir_dir = ws_root / ".ramble" / "ir"
    ir_dir.mkdir(parents=True)
    lh_root = ws_root / ".ramble" / "lakehouse"

    active_cid = generate_ulid()
    staged_run_id = generate_ulid()
    (ir_dir / "campaign.ir.json").write_text(
        json.dumps({"schema_version": "2.0.0", "campaign_id": active_cid}),
        encoding="utf-8",
    )

    t0 = utc_now() - timedelta(seconds=10)
    writer = LakehouseWriter(lh_root, force_sqlite_only=force_sqlite_only)
    writer.append_rows(
        "campaigns",
        [
            {
                "campaign_id": active_cid,
                "name": "classic_bench",
                "mode": "matrix",
                "ir_json": json.dumps({"schema_version": "2.0.0", "campaign_id": active_cid}),
                "state_store_uri": f"file://{ws_root / '.ramble' / 'state'}",
                "created_at": t0,
                "updated_at": t0,
                "status": "STAGING",
            }
        ],
    )
    writer.append_rows(
        "runs",
        [
            {
                "run_id": staged_run_id,
                "campaign_id": active_cid,
                "application": "gromacs",
                "workload": "water_gmx50",
                "experiment_name": "gromacs.water_gmx50.n2",
                "system": "frontier",
                "env_hash": "sha256:" + "a" * 64,
                "params": {"n_nodes": 2},
                "status": "STAGING",
                "attempts": 0,
                "materialize_mode": "lazy",
                "updated_at": t0,
            }
        ],
    )

    res = ingest_v1_results_to_lakehouse(
        lh_root,
        _sample_v1_results(),
        workspace_root=ws_root,
        force_sqlite_only=force_sqlite_only,
    )
    assert res["campaign_id"] == active_cid

    cat = LakehouseCatalog(lh_root, prefer_duckdb=(not force_sqlite_only))
    runs = cat.query(
        "SELECT run_id, experiment_name, status, materialize_mode FROM runs WHERE campaign_id = ?",
        (active_cid,),
    )
    by_name = {r["experiment_name"]: r for r in runs}
    assert len(runs) == 4
    assert by_name["gromacs.water_gmx50.n2"]["run_id"] == staged_run_id
    assert by_name["gromacs.water_gmx50.n2"]["status"] == "SUCCEEDED"
    assert by_name["gromacs.water_gmx50.n2"]["materialize_mode"] == "lazy"


def test_project_v1_results_run_ids_filtering_parity(tmp_path: Path) -> None:
    """Verify `project_v1_results(run_ids=...)` filters identically on DuckDB & SQLite
    and preserves `workspace_name`, `workspace_hash`, and `metadata` even for empty subsets."""
    lh_root = tmp_path / "lakehouse"
    writer = LakehouseWriter(lh_root, mirror_sqlite_fallback=True)
    cid = generate_ulid()
    now = utc_now()
    r1, r2, r3 = generate_ulid(), generate_ulid(), generate_ulid()

    ir_doc = {
        "schema_version": "2.0.0",
        "campaign_id": cid,
        "v1_compat": {
            "workspace_hash": "deadbeef12345678",
            "benchpark_metadata": {"cluster": "aurora", "project": "exascale"},
        },
    }
    writer.append_rows(
        "campaigns",
        [
            {
                "campaign_id": cid,
                "name": "filtered_ws",
                "mode": "matrix",
                "ir_json": json.dumps(ir_doc),
                "state_store_uri": f"file://{tmp_path}",
                "created_at": now,
                "updated_at": now,
                "status": "RUNNING",
            }
        ],
    )
    writer.append_rows(
        "runs",
        [
            {
                "run_id": r1,
                "campaign_id": cid,
                "application": "hostname",
                "workload": "local",
                "experiment_name": "hostname.local.r1",
                "system": "local",
                "env_hash": "sha256:" + "1" * 64,
                "params": {"n_nodes": 1},
                "status": "SUCCEEDED",
                "attempts": 1,
                "updated_at": now,
            },
            {
                "run_id": r2,
                "campaign_id": cid,
                "application": "hostname",
                "workload": "local",
                "experiment_name": "hostname.local.r2",
                "system": "local",
                "env_hash": "sha256:" + "2" * 64,
                "params": {"n_nodes": 2},
                "status": "STAGING",
                "attempts": 0,
                "updated_at": now,
            },
            {
                "run_id": r3,
                "campaign_id": cid,
                "application": "hostname",
                "workload": "local",
                "experiment_name": "hostname.local.r3",
                "system": "local",
                "env_hash": "sha256:" + "3" * 64,
                "params": {"n_nodes": 4},
                "status": "FAILED",
                "attempts": 1,
                "updated_at": now,
            },
        ],
    )

    for subset, expected_names in (
        (None, ["hostname.local.r1", "hostname.local.r2", "hostname.local.r3"]),
        ([r1, r3], ["hostname.local.r1", "hostname.local.r3"]),
        ([r2], ["hostname.local.r2"]),
        ([], []),
        (["missing-run-id"], []),
    ):
        d_duck = project_v1_results(
            lh_root, campaign_id=cid, run_ids=subset, prefer_duckdb=True
        ).to_v1_dict()
        d_sqlite = project_v1_results(
            lh_root, campaign_id=cid, run_ids=subset, prefer_duckdb=False
        ).to_v1_dict()
        assert json.dumps(d_duck, sort_keys=True) == json.dumps(d_sqlite, sort_keys=True)
        assert sorted(e["name"] for e in d_duck["experiments"]) == sorted(expected_names)
        assert d_duck["workspace_name"] == "filtered_ws"
        assert d_duck["workspace_hash"] == "deadbeef12345678"
        assert d_duck["metadata"] == {"cluster": "aurora", "project": "exascale"}

    # Confirm STAGING maps to SETUP identically on both backends
    only_r2 = project_v1_results(
        lh_root, campaign_id=cid, run_ids=[r2], prefer_duckdb=True
    ).to_v1_dict()
    assert only_r2["experiments"][0]["RAMBLE_STATUS"] == "SETUP"


def test_render_v1_results_files_text_json_yaml_and_print(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify `render_v1_results_files` writes timestamped + `results.latest.*` files for
    `text`, `json`, and `yaml`, parses cleanly, and prints when `print_results=True`."""
    lh_root = tmp_path / "lakehouse"
    res = ingest_v1_results_to_lakehouse(lh_root, _sample_v1_results(), force_sqlite_only=True)
    payload = project_v1_results(lh_root, campaign_id=res["campaign_id"], prefer_duckdb=False)

    out_dir = tmp_path / "results_out"
    written = render_v1_results_files(
        payload,
        out_dir,
        output_formats=("text", "json", "yaml"),
        print_results=True,
    )
    assert [p.name for p in written] == [
        "results.latest.txt",
        "results.latest.json",
        "results.latest.yaml",
    ]

    for latest_path in written:
        assert latest_path.exists()
        ext = latest_path.suffix.lstrip(".")
        stamped = [
            p
            for p in out_dir.glob(f"results.*.{ext}")
            if p.name != latest_path.name
            and re.match(rf"^results\.\d{{8}}-\d{{6}}\.{ext}$", p.name)
        ]
        assert len(stamped) == 1
        if latest_path.is_symlink():
            assert os.readlink(latest_path) == stamped[0].name

    # JSON & YAML parse back identically to payload.to_v1_dict()
    expected_dict = payload.to_v1_dict()
    parsed_json = json.loads((out_dir / "results.latest.json").read_text(encoding="utf-8"))
    parsed_yaml = yaml.safe_load((out_dir / "results.latest.yaml").read_text(encoding="utf-8"))
    assert parsed_json == expected_dict
    assert parsed_yaml == expected_dict

    # Text rendering and stdout capture match verbatim
    text_out = (out_dir / "results.latest.txt").read_text(encoding="utf-8")
    captured = capsys.readouterr()
    assert captured.out == text_out
    assert "From Workspace: classic_bench (hash: abc123def4567890)" in text_out
    assert "Experiment gromacs.water_gmx50.n2 figures of merit:" in text_out
    assert "Status = SUCCESS" in text_out
    assert "Status = SETUP" in text_out
    assert "Performance = 42.5 ns/day" in text_out
    assert "modifier::gcp-metadata::machine-type = a3-highgpu-8g" in text_out
    assert "steady context figures of merit:" in text_out
    assert "Wall Time = 11.25 s" in text_out
    assert "gromacs@2024.1 +mpi" in text_out

    # Empty payload rendering & invalid format rejection
    empty_payload = V1ResultsPayload(
        experiments=[], workspace_name="empty_ws", workspace_hash="0011223344556677"
    )
    empty_text = render_v1_results_text(empty_payload)
    assert "No experiments found." in empty_text

    with pytest.raises(ValueError, match="Unsupported results output format"):
        render_v1_results_files(payload, out_dir, output_formats=("xml",))


def test_analyze_ingest_stdlib_only_import() -> None:
    """ADR-15: `ramble.lakehouse.analyze_ingest` must import cleanly under `python -I -S`."""
    ramble_lib = Path(__file__).resolve().parents[3]
    code = (
        f"import sys; sys.path.insert(0, {str(ramble_lib)!r}); "
        "import ramble.lakehouse.analyze_ingest as m; "
        "assert hasattr(m, 'extract_foms_from_experiment'); "
        "assert hasattr(m, 'ingest_v1_results_to_lakehouse'); "
        "assert hasattr(m, 'render_v1_results_files')"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-S", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdlib-only import failed: {proc.stderr}"
