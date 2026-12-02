# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Comprehensive tests for `ramble.artifacts` (CAS, fast fingerprinting, retention GC,
RO-Crate JSON-LD) and `ramble.track` (ring buffer backpressure, bridges, OTel GenAI spans, sinks).
"""

from __future__ import annotations

import gzip
import json
import sqlite3
import zipfile
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any
from urllib.request import Request, urlopen

import pytest

import ramble.ir
import ramble.track as track
from ramble.artifacts import (
    ArtifactRole,
    CheckpointRetentionPolicy,
    HybridArtifactRegistry,
    RetentionPolicyKind,
    StorageMode,
    compute_fast_fingerprint,
    compute_stat_manifest,
    export_ro_crate_zip,
)
from ramble.ir.enums import RunStatus
from ramble.ir.ids import generate_ulid
from ramble.ir.models import HardwareTopologyIR, ProvenanceBundleIR
from ramble.lakehouse import LakehouseWriter
from ramble.state import EventType, FileStateStore
from ramble.track import (
    DiskRingBuffer,
    FomContextSpec,
    FomPatternSpec,
    JsonlBridge,
    LoopbackOtlpReceiver,
    Priority,
    RegexFomCollector,
    TfeventsBridge,
    encode_tfevents_scalar_record,
    integrate_power_kwh,
    parse_nvidia_smi_csv_line,
)
from ramble.track.sinks import (
    AimSink,
    BigQueryLakehouseSink,
    MlflowSink,
    PrometheusSink,
    SinkSyncRunner,
    V1UploaderSink,
    V1UriCollisionError,
    WandbSink,
    load_sink,
)


class _Clock:
    def __init__(self, start: datetime | None = None) -> None:
        self.now = start or datetime(2026, 11, 19, 15, 0, 0, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> datetime:
        self.now = self.now + timedelta(seconds=seconds)
        return self.now


# ---------------------------------------------------------------------------
# 1. `ramble.artifacts`: CAS, Reference Fingerprinting, Retention GC, RO-Crate
# ---------------------------------------------------------------------------


def test_artifacts_hybrid_cas_and_all_7_fingerprints(tmp_path):
    assert ArtifactRole is ramble.ir.ArtifactRole
    assert StorageMode is ramble.ir.StorageMode

    # Small threshold (1 KiB) for testing auto promotion > threshold -> reference
    remote_meta = {
        "gs://bkt/data/train.parquet": {
            "generation": "1732034510",
            "crc32c": "4p8A9Q==",
            "size": 4096,
        },
        "gs://bkt/prefix/": {
            "prefix_entries": [
                {"name": "a.bin", "generation": "1", "size": 100},
                {"name": "b.bin", "generation": "2", "size": 200},
            ]
        },
        "s3://bkt/ckpt/model.pt": {
            "etag": '"d41d8cd98f00b204e9800998ecf8427e-8"',
            "version_id": "v2",
            "size": 999999,
        },
        "az://cont/blob.bin": {"etag": '"0x8DC123"', "version_id": None, "size": 512},
        "hf://meta-llama/Llama-3@main/weights": {
            "repo_id": "meta-llama/Llama-3",
            "commit_sha": "a" * 40,
            "subpath": "weights",
            "size": 1024,
        },
    }
    reg = HybridArtifactRegistry(
        tmp_path / "cas",
        cas_max_file_bytes=1024,
        remote_metadata_resolver=lambda u: remote_meta[u],
    )
    cid = generate_ulid()
    rid = generate_ulid()

    # Small log <= 1 KiB -> CAS (deduplicated)
    small_log = tmp_path / "small.log"
    small_log.write_bytes(b"ok log line\n")
    rec1 = reg.register_auto(
        small_log, campaign_id=cid, run_id=rid, attempt=1, role=ArtifactRole.LOG, name="small.log"
    )
    rec1_dup = reg.put_cas(
        b"ok log line\n",
        campaign_id=cid,
        run_id=rid,
        attempt=1,
        role=ArtifactRole.LOG,
        name="dup.log",
    )
    assert rec1.storage_mode == "cas"
    assert rec1.sha256_or_fingerprint == rec1_dup.sha256_or_fingerprint
    assert reg.verify_artifact(rec1, deep=True) is True
    # Hardlink materialization
    mat_dest = tmp_path / "mat" / "small.log"
    reg.materialize_cas(rec1.sha256_or_fingerprint, mat_dest)
    assert mat_dest.read_bytes() == b"ok log line\n"

    # Large log > 1 KiB -> auto-promotes to zero-copy reference (`stat_manifest`)
    big_log = tmp_path / "big.log"
    big_log.write_bytes(b"z" * 2048)
    rec_big = reg.register_auto(
        big_log, campaign_id=cid, run_id=rid, attempt=1, role=ArtifactRole.LOG, name="big.log"
    )
    assert rec_big.storage_mode == "reference"
    assert rec_big.fingerprint_scheme == "stat_manifest"
    assert rec_big.sha256_or_fingerprint.startswith("stat_v1:sha256:")
    assert reg.verify_artifact(rec_big) is True
    # Mutating referenced file is detected immediately!
    big_log.write_bytes(b"q" * 2048)
    assert reg.verify_artifact(rec_big) is False

    # Directory stat_manifest cap (`max_stat_entries`) prevents Lustre MDS storm
    many_dir = tmp_path / "many_files"
    many_dir.mkdir()
    for i in range(10):
        (many_dir / f"f_{i}.txt").write_text(f"val-{i}", encoding="utf-8")
    fp_capped, sz_capped = compute_stat_manifest(many_dir, max_stat_entries=5)
    assert fp_capped.startswith("stat_v1:sha256:")
    assert sz_capped > 0

    # Cloud & HF fast fingerprints
    s_gcs, fp_gcs, sz_gcs = reg.compute_fast_fingerprint("gs://bkt/data/train.parquet")
    assert (
        s_gcs == "gcs_generation"
        and fp_gcs == "gcs_gen:1732034510:crc32c:4p8A9Q=="
        and sz_gcs == 4096
    )
    _, fp_gpre, sz_gpre = reg.compute_fast_fingerprint("gs://bkt/prefix/")
    assert fp_gpre.startswith("gcs_prefix_v1:sha256:") and sz_gpre == 300
    s_s3, fp_s3, _ = reg.compute_fast_fingerprint("s3://bkt/ckpt/model.pt")
    assert s_s3 == "s3_etag" and fp_s3 == "s3_etag:d41d8cd98f00b204e9800998ecf8427e-8:ver:v2"
    s_az, fp_az, _ = reg.compute_fast_fingerprint("az://cont/blob.bin")
    assert s_az == "az_etag" and fp_az == "az_etag:0x8DC123:ver:none"
    s_hf, fp_hf, _ = reg.compute_fast_fingerprint("hf://meta-llama/Llama-3@main/weights")
    assert s_hf == "hf_sha" and fp_hf == f"hf_sha:meta-llama/Llama-3@{'a' * 40}:weights"

    # Croissant manifest validation + CAS caching
    croissant_file = tmp_path / "dataset.croissant.json"
    croissant_file.write_text(
        json.dumps(
            {
                "@context": {
                    "@vocab": "https://schema.org/",
                    "cr": "http://mlcommons.org/croissant/",
                },
                "@type": "sc:Dataset",
                "name": "cfd_meshes",
                "distribution": [
                    {
                        "@type": "cr:FileObject",
                        "name": "mesh.tar",
                        "contentSize": "4096 B",
                        "sha256": "deadbeef",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    rec_cr = reg.register_reference(
        "gs://bkt/data/train.parquet",
        campaign_id=cid,
        run_id=rid,
        attempt=1,
        role=ArtifactRole.INPUT,
        name="cfd_meshes",
        croissant_uri=f"file://{croissant_file}",
    )
    assert rec_cr.fingerprint_scheme == "croissant"
    assert rec_cr.sha256_or_fingerprint.startswith("croissant:sha256:")
    # Verify Croissant JSON itself was cached in CAS!
    cr_sha = rec_cr.sha256_or_fingerprint.split("croissant:sha256:", 1)[1]
    assert reg.cas.exists(cr_sha)

    # Full sha256 scheme on small local file
    s_sha, fp_sha, _ = compute_fast_fingerprint(f"file://{small_log}", force_full_sha256=True)
    assert s_sha == "sha256" and fp_sha.startswith("sha256:")

    # CAS GC removes unreferenced old blobs and keeps referenced ones
    keep_digest = rec1.sha256_or_fingerprint
    orphan_digest, _, _ = reg.cas.put(b"orphan-blob-xyz")
    removed = reg.cas.gc(
        {keep_digest, cr_sha},
        grace_period_sec=0.0,
        now=datetime.now(timezone.utc) + timedelta(seconds=10),
    )
    assert orphan_digest in removed
    assert not reg.cas.exists(orphan_digest)
    assert reg.cas.exists(keep_digest)


def test_checkpoint_retention_gc_all_4_modes_and_rocrate(tmp_path):
    clock = _Clock()
    state_store = FileStateStore(tmp_path / "state", clock=clock)
    cid = generate_ulid()
    rid = generate_ulid()
    parent_rid = generate_ulid()
    state_store.append_event(
        ramble.state.StateEvent(
            event_id=generate_ulid(),
            campaign_id=cid,
            event_type=EventType.CAMPAIGN_CREATED,
            timestamp_utc=clock(),
            producer_id="ctrl:test",
            producer_seq=1,
            payload={"name": "ckpt_camp", "mode": "dag"},
        )
    )

    reg = HybridArtifactRegistry(tmp_path / "cas", state_store=state_store, clock=clock)
    ckpt_root = tmp_path / "managed_ckpts"
    ext_root = tmp_path / "external_readonly"
    ckpt_root.mkdir()
    ext_root.mkdir()

    # Create 4 managed checkpoints at steps 100..400 with val/loss metrics
    losses = {100: 1.5, 200: 0.4, 300: 0.9, 400: 0.7}  # best is step 200 (0.4), latest is 400
    ckpt_recs = {}
    for step, loss in losses.items():
        cdir = ckpt_root / f"step_{step}"
        cdir.mkdir()
        (cdir / "weights.bin").write_bytes(f"ckpt-{step}".encode())
        ckpt_recs[step] = reg.register_reference(
            f"file://{cdir}",
            campaign_id=cid,
            run_id=rid,
            attempt=1,
            role=ArtifactRole.CHECKPOINT,
            name=f"step_{step}",
            metadata={"step": step, "metrics": {"val/loss": loss}},
        )
        clock.advance(60.0)

    # Also register an external checkpoint outside managed_root_prefixes and an external input
    ext_ckpt = ext_root / "ext_step_50"
    ext_ckpt.mkdir()
    (ext_ckpt / "w.bin").write_bytes(b"ext")
    ext_ckpt_rec = reg.register_reference(
        f"file://{ext_ckpt}",
        campaign_id=cid,
        run_id=rid,
        attempt=1,
        role=ArtifactRole.CHECKPOINT,
        name="ext_step_50",
        metadata={"step": 50, "metrics": {"val/loss": 9.9}},
    )
    ext_input = ext_root / "input.dat"
    ext_input.write_bytes(b"immutable-input")
    reg.register_reference(
        f"file://{ext_input}",
        campaign_id=cid,
        run_id=rid,
        attempt=1,
        role=ArtifactRole.INPUT,
        name="input.dat",
    )

    clock.advance(300.0)  # All checkpoints older than min_age_sec=120

    # 1. keep_all prunes nothing
    p_all = CheckpointRetentionPolicy.from_kind(
        RetentionPolicyKind.KEEP_ALL, managed_root_prefixes=(f"file://{ckpt_root}",)
    )
    assert reg.apply_retention_policy(cid, rid, p_all, dry_run=True) == []

    # 2. keep_latest(k=2) dry_run proposes pruning steps 100 and 200 (refuses ext_step_50!)
    p_latest = CheckpointRetentionPolicy.from_kind(
        RetentionPolicyKind.KEEP_LATEST, k=2, managed_root_prefixes=(f"file://{ckpt_root}",)
    )
    dry_pruned = reg.apply_retention_policy(cid, rid, p_latest, dry_run=True)
    assert set(dry_pruned) == {ckpt_recs[100].artifact_id, ckpt_recs[200].artifact_id}
    assert ext_ckpt_rec.artifact_id not in dry_pruned

    # 3. keep_best_k(1, val/loss) + prune_on_success + protected DAG checkpoint (step 300)
    p_best_prune = CheckpointRetentionPolicy.from_kind(
        RetentionPolicyKind.PRUNE_ON_SUCCESS,
        k=1,
        metric_name="val/loss",
        mode="min",
        managed_root_prefixes=(f"file://{ckpt_root}",),
    )
    pruned = reg.apply_retention_policy(
        cid,
        rid,
        p_best_prune,
        protected_artifact_ids={ckpt_recs[300].artifact_id},
        run_status=RunStatus.SUCCEEDED,
        all_assertions_passed=True,
    )
    # Step 200 kept (best val/loss=0.4), step 300 kept (DAG protected),
    # ext_step_50 untouched (outside managed root)
    # Steps 100 and 400 pruned physically AND tombstoned as status="PRUNED"!
    assert set(pruned) == {ckpt_recs[100].artifact_id, ckpt_recs[400].artifact_id}
    assert not (ckpt_root / "step_100").exists()
    assert not (ckpt_root / "step_400").exists()
    assert (ckpt_root / "step_200").exists()
    assert (ckpt_root / "step_300").exists()
    assert ext_ckpt.exists()
    assert ext_input.exists()
    assert reg.get_record(ckpt_recs[100].artifact_id).status == "PRUNED"

    # ARTIFACT_PRUNED events recorded in StateStore
    pruned_events, _ = state_store.read_events_since(cid, event_types=[EventType.ARTIFACT_PRUNED])
    assert len(pruned_events) == 2

    # 4. Build W3C PROV-O / RO-Crate 1.1 JSON-LD bundle covering all 6 provenance layers
    ir_rec = reg.put_cas(
        b'{"schema_version":"2.0.0"}',
        campaign_id=cid,
        run_id=rid,
        attempt=2,
        role=ArtifactRole.LOCKFILE,
        name="experiment_ir.json",
        media_type="application/json",
    )
    reg.put_cas(
        b"lock-spack",
        campaign_id=cid,
        run_id=rid,
        attempt=2,
        role=ArtifactRole.LOCKFILE,
        name="spack.lock",
    )
    reg.put_cas(
        b'{"gpu":"H200"}',
        campaign_id=cid,
        run_id=rid,
        attempt=2,
        role=ArtifactRole.LOCKFILE,
        name="hw_topology.json",
    )
    prov = ProvenanceBundleIR(
        campaign_id=cid,
        run_id=rid,
        attempt=2,
        env_hash="sha256:" + "c" * 64,
        experiment_spec_hash="sha256:" + "d" * 64,
        hardware_snapshot=HardwareTopologyIR(
            gpu_vendor="nvidia", gpu_model="H200", gpus_per_node=8
        ),
        git_commit_sha="deadbeef1234",
        git_dirty=True,
        resolved_ir_artifact_id=ir_rec.artifact_id,
        parent_run_ids=(parent_rid,),
        decision_driver="asha_hpo",
        decision_metadata={"round": 3},
    )
    ro_rec = reg.build_ro_crate(
        cid,
        rid,
        provenance_bundle=prov,
        run_metadata={"status": "SUCCEEDED", "system": "gke_h200", "wall_sec": 120.5},
        attempts=[
            {"attempt": 1, "status": "PREEMPTED", "fault_class": "PREEMPTED"},
            {"attempt": 2, "status": "SUCCEEDED"},
        ],
    )
    assert ro_rec.role == ArtifactRole.RO_CRATE
    assert ro_rec.storage_mode == "cas"
    doc = json.loads(reg.get_cas(ro_rec.sha256_or_fingerprint).decode("utf-8"))
    assert "https://w3id.org/ro/crate/1.1/context" in doc["@context"]
    by_id = {node["@id"]: node for node in doc["@graph"]}
    assert "ro-crate-metadata.json" in by_id
    assert "./" in by_id
    assert f"#run-{rid}" in by_id
    assert by_id[f"#run-{rid}"]["prov:wasInformedBy"] == {"@id": f"#run-{parent_rid}"}
    assert "#attempt-1" in by_id and "#attempt-2" in by_id
    assert by_id["#attempt-2"]["prov:wasInformedBy"] == {"@id": "#attempt-1"}
    assert "#env-stack" in by_id

    # Portable FAIR zip bundles CAS blobs without copying reference checkpoints/inputs
    zip_path = export_ro_crate_zip(
        doc,
        reg.cas,
        tmp_path / "fair_bundle.zip",
        artifacts=reg.list_records(campaign_id=cid, run_id=rid),
    )
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        assert "ro-crate-metadata.json" in names
        assert any("spack.lock" in n for n in names)
        assert not any("weights.bin" in n for n in names)


# ---------------------------------------------------------------------------
# 2. `ramble.track`: Ring Buffer Backpressure, Bridges, OTel GenAI Spans & Sinks
# ---------------------------------------------------------------------------


def test_ring_buffer_3_tier_backpressure_and_otlp_loopback(tmp_path):
    cid = generate_ulid()
    rid = generate_ulid()
    # Tiny 2048-byte max_ring_bytes to deterministically trigger 80%/90%/95% thresholds
    ring = DiskRingBuffer(
        tmp_path / "ring",
        tmp_path / "spool",
        segment_bytes=512,
        max_ring_bytes=2048,
    )

    # Fill to ~82% with P1 records
    for i in range(15):
        ring.enqueue(
            {
                "record_type": "timeseries",
                "campaign_id": cid,
                "run_id": rid,
                "attempt": 1,
                "step": i,
                "metric_name": "loss",
                "value": 1.0 / (i + 1),
                "context": "train",
                "source": "sdk",
                "scope": "global",
                "timestamp": "2026-11-19T15:00:00Z",
            },
            priority=Priority.P1,
        )

    # Push many P2 hw samples -> must shed under >=80%/90% backpressure
    p2_accepted = 0
    for i in range(20):
        ok = ring.enqueue(
            {
                "record_type": "timeseries",
                "campaign_id": cid,
                "run_id": rid,
                "attempt": 1,
                "metric_name": "hw.gpu.power_w",
                "value": 450.0 + i,
                "context": "hw",
                "source": "parser",
                "scope": "node",
                "timestamp": "2026-11-19T15:00:00Z",
            },
            priority=Priority.P2,
        )
        if ok:
            p2_accepted += 1
    assert ring.dropped_p2_samples > 0
    assert p2_accepted < 20

    # P0 lifecycle/summary records MUST ALWAYS succeed even when ring > 100% full!
    for i in range(5):
        assert (
            ring.enqueue(
                {
                    "record_type": "summary",
                    "campaign_id": cid,
                    "run_id": rid,
                    "attempt": 1,
                    "metric_name": f"critical_fom_{i}",
                    "value": float(i),
                    "context": "fom",
                    "source": "sdk",
                    "recorded_at": "2026-11-19T15:00:00Z",
                },
                priority=Priority.P0,
            )
            is True
        )

    flushed = ring.flush(cid, rid, 1, node="node01")
    assert len(flushed) == 1
    assert flushed[0].name.endswith(".jsonl.gz")
    lines = [
        json.loads(ln)
        for ln in gzip.decompress(flushed[0].read_bytes()).decode("utf-8").splitlines()
    ]
    summary_names = {r["metric_name"] for r in lines if r.get("record_type") == "summary"}
    for i in range(5):
        assert f"critical_fom_{i}" in summary_names
    assert "telemetry.dropped_samples" in summary_names

    # Loopback OTLP/HTTP JSON receiver ingests /v1/metrics and /v1/traces
    ring2 = DiskRingBuffer(tmp_path / "ring2", tmp_path / "spool2")
    spans_seen: list[dict] = []
    with LoopbackOtlpReceiver(
        ring2, campaign_id=cid, run_id=rid, attempt=1, on_span=spans_seen.append
    ) as recv:
        req_m = Request(
            f"{recv.endpoint}/v1/metrics",
            data=json.dumps(
                {
                    "resourceMetrics": [
                        {
                            "scopeMetrics": [
                                {
                                    "metrics": [
                                        {
                                            "name": "tokens_per_sec",
                                            "unit": "tok/s",
                                            "gauge": {"dataPoints": [{"asDouble": 128.5}]},
                                        }
                                    ]
                                }
                            ]
                        }
                    ]
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req_m, timeout=5.0) as resp:
            assert resp.status == 200

        req_t = Request(
            f"{recv.endpoint}/v1/traces",
            data=json.dumps(
                {"resourceSpans": [{"scopeSpans": [{"spans": [{"name": "llm.chat"}]}]}]}
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req_t, timeout=5.0) as resp:
            assert resp.status == 200

    assert len(spans_seen) == 1
    out2 = ring2.flush(cid, rid, 1)
    recs2 = [
        json.loads(ln) for ln in gzip.decompress(out2[0].read_bytes()).decode("utf-8").splitlines()
    ]
    assert any(r.get("metric_name") == "tokens_per_sec" and r.get("value") == 128.5 for r in recs2)


def test_zero_code_bridges_regex_jsonl_tfevents_and_hw(tmp_path):
    cid = generate_ulid()
    rid = generate_ulid()

    # 1. RegexFomCollector
    log_file = tmp_path / "app.log"
    log_file.write_text(
        "=== Phase: warmup ===\n"
        "Throughput: 55.2 GFLOP/s\n"
        "=== Phase: steady ===\n"
        "Throughput: 98.4 GFLOP/s\n",
        encoding="utf-8",
    )
    rc = RegexFomCollector(
        patterns=[
            FomPatternSpec(
                "throughput",
                r"Throughput:\s+(?P<val>[0-9.]+)",
                "val",
                unit="GFLOP/s",
                fom_type="THROUGHPUT",
            )
        ],
        contexts=[FomContextSpec("phase", r"Phase:\s+(?P<p>\w+)", "{p}")],
        campaign_id=cid,
        run_id=rid,
    )
    foms = rc.parse_file(log_file)
    assert len(foms) == 2
    assert foms[0]["fom_context"] == "warmup" and foms[0]["value"] == pytest.approx(55.2)
    assert foms[1]["fom_context"] == "steady" and foms[1]["value"] == pytest.approx(98.4)

    # 2. JsonlBridge with torn-line safety + CSV mode
    jlog = tmp_path / "train.jsonl"
    jlog.write_text('{"step": 1, "loss": 1.5}\n{"step": 2, "lo', encoding="utf-8")
    jb = JsonlBridge(jlog, campaign_id=cid, run_id=rid, metric_keys=["loss"])
    rows1 = jb.poll()
    assert len(rows1) == 1 and rows1[0]["step"] == 1 and rows1[0]["value"] == 1.5
    with open(jlog, "a", encoding="utf-8") as fh:
        fh.write('ss": 0.8}\n')
    rows2 = jb.poll()
    assert len(rows2) == 1 and rows2[0]["step"] == 2 and rows2[0]["value"] == 0.8

    csv_log = tmp_path / "metrics.csv"
    csv_log.write_text("step,acc\n10,0.85\n20,0.92\n", encoding="utf-8")
    cb = JsonlBridge(csv_log, campaign_id=cid, run_id=rid, fmt="csv")
    crows = cb.poll()
    assert len(crows) == 2 and crows[1]["value"] == pytest.approx(0.92)

    # 3. Pure-stdlib TfeventsBridge (simple_value AND scalar TensorProto!)
    tf_dir = tmp_path / "tb_logs"
    tf_dir.mkdir()
    tf_file = tf_dir / "events.out.tfevents.1700000000.node01"
    rec_simple = encode_tfevents_scalar_record(
        "train/loss", 0.42, step=100, wall_time=1700000001.0
    )
    rec_tensor = encode_tfevents_scalar_record(
        "val/loss", 0.31, step=100, wall_time=1700000002.0, use_tensor=True
    )
    tf_file.write_bytes(rec_simple + rec_tensor)
    tb = TfeventsBridge(tf_dir, campaign_id=cid, run_id=rid)
    tf_rows = tb.poll()
    assert len(tf_rows) == 2
    assert tf_rows[0]["metric_name"] == "train/loss" and tf_rows[0]["value"] == pytest.approx(
        0.42, rel=1e-5
    )
    assert tf_rows[1]["metric_name"] == "val/loss" and tf_rows[1]["context"] == "eval"
    assert tf_rows[1]["value"] == pytest.approx(0.31, rel=1e-5)

    # 4. Hardware trapezoidal energy integration & nvidia-smi parsing
    # 1000 W for 3600 s = 1.0 kWh
    assert integrate_power_kwh(
        [(0.0, 1000.0), (1800.0, 1000.0), (3600.0, 1000.0)]
    ) == pytest.approx(1.0)
    hw_rows = parse_nvidia_smi_csv_line(
        "0, 95, 40960, 81920, 620.5, 68", hostname="n01", campaign_id=cid, run_id=rid
    )
    assert any(
        r["metric_name"] == "hw.gpu.power_w"
        and r["value"] == 620.5
        and r["entity_id"] == "n01:gpu0"
        for r in hw_rows
    )


def test_track_sdk_noop_genai_spans_and_should_stop(tmp_path, monkeypatch):
    track.reset()
    monkeypatch.delenv("RAMBLE_RUN_ID", raising=False)
    monkeypatch.delenv("RAMBLE_TRACK_LOCAL_DIR", raising=False)
    monkeypatch.delenv("RAMBLE_EARLY_STOP_FILE", raising=False)

    # Safe no-op outside Ramble
    track.log("loss", 0.5, step=1)
    assert track.should_stop() is False
    assert track.flush() == []

    # Active tracking with OTel GenAI spans, traceparent propagation, and early-stop sentinel
    cid = generate_ulid()
    rid = generate_ulid()
    sig_file = tmp_path / "early_stop.json"
    parent_trace_id = "0123456789abcdef0123456789abcdef"
    parent_span_id = "fedcba9876543210"
    monkeypatch.setenv("RAMBLE_TRACEPARENT", f"00-{parent_trace_id}-{parent_span_id}-01")

    track.init(
        campaign_id=cid,
        run_id=rid,
        attempt=2,
        ring_dir=tmp_path / "ring",
        spool_dir=tmp_path / "spool",
        signal_file=sig_file,
        env_hash="sha256:" + "e" * 64,
    )
    try:
        track.log({"loss": 0.35, "acc": 0.91}, step=50)
        track.log_summary("final_acc", 0.94, unit="fraction", higher_is_better=True)

        with track.genai_span(
            "chat", system="vllm", model="llama-3-70b", temperature=0.2, max_tokens=512
        ) as usage:
            usage["input_tokens"] = 120
            usage["output_tokens"] = 45
            usage["finish_reasons"] = ["stop"]
            usage["cost_usd"] = 0.002

        spans = track.get_recorded_spans()
        assert len(spans) == 1
        sp = spans[0]
        assert sp["trace_id"] == parent_trace_id
        assert sp["parent_span_id"] == parent_span_id
        attrs = sp["attributes"]
        assert attrs["gen_ai.operation.name"] == "chat"
        assert attrs["gen_ai.system"] == "vllm"
        assert attrs["gen_ai.request.model"] == "llama-3-70b"
        assert attrs["gen_ai.usage.input_tokens"] == 120
        assert attrs["gen_ai.usage.output_tokens"] == 45
        assert attrs["gen_ai.response.finish_reasons"] == ["stop"]
        assert attrs["ramble.campaign_id"] == cid
        assert attrs["ramble.run_id"] == rid

        assert track.should_stop() is False
        sig_file.write_text('{"reason":"ASHA"}', encoding="utf-8")
        assert track.should_stop() is True

        flushed = track.flush()
        assert len(flushed) == 1
    finally:
        track.reset()


def test_external_sinks_checkpointed_runner_and_guardrails(tmp_path):
    lh_root = tmp_path / "lakehouse"
    writer = LakehouseWriter(lh_root, mirror_sqlite_fallback=True)
    cid = generate_ulid()
    rid = generate_ulid()
    t0 = datetime(2026, 11, 19, 16, 0, 0, tzinfo=timezone.utc)

    writer.append_rows(
        "campaigns",
        [
            {
                "campaign_id": cid,
                "name": "sink_ws",
                "mode": "matrix",
                "ir_json": "{}",
                "state_store_uri": "file:///tmp/s",
                "status": "SUCCEEDED",
                "git_sha": "abc123",
            }
        ],
    )
    writer.append_rows(
        "runs",
        [
            {
                "run_id": rid,
                "campaign_id": cid,
                "application": "lammps",
                "workload": "lj",
                "experiment_name": "lammps.lj.n1",
                "system": "h200",
                "env_hash": "sha256:" + "f" * 64,
                "params": {
                    "n_nodes": 1,
                    "processes_per_node": 2,
                    "n_ranks": 2,
                    "n_threads": 1,
                    "lr": 0.001,
                },
                "status": "SUCCEEDED",
                "attempts": 1,
                "wall_sec": 42.5,
                "updated_at": t0,
            }
        ],
    )
    writer.append_rows(
        "metrics_summary",
        [
            {
                "campaign_id": cid,
                "run_id": rid,
                "attempt": 1,
                "metric_name": "steps_per_sec",
                "value": 512.0,
                "unit": "steps/s",
                "context": "fom",
                "source": "regex",
                "fom_context": "null",
                "fom_type": "THROUGHPUT",
                "recorded_at": t0,
            }
        ],
    )
    writer.append_rows(
        "metrics_timeseries",
        [
            {
                "campaign_id": cid,
                "run_id": rid,
                "attempt": 1,
                "step": 1,
                "timestamp": t0,
                "metric_name": "loss",
                "value": 1.1,
                "context": "train",
                "source": "sdk",
                "scope": "global",
            },
            {
                "campaign_id": cid,
                "run_id": rid,
                "attempt": 1,
                "step": None,
                "timestamp": t0,
                "metric_name": "hw.gpu.power_w",
                "value": 550.0,
                "context": "hw",
                "source": "parser",
                "scope": "node",
                "entity_id": "node01:gpu0",
            },
        ],
    )
    writer.append_rows(
        "artifacts",
        [
            {
                "artifact_id": "art-1",
                "campaign_id": cid,
                "run_id": rid,
                "attempt": 1,
                "name": "ckpt_1",
                "role": "checkpoint",
                "storage_mode": "reference",
                "fingerprint_scheme": "gcs_generation",
                "sha256_or_fingerprint": "gcs_gen:1:crc32c:AA==",
                "uri": "gs://ckpts/1",
                "status": "ACTIVE",
                "created_at": t0,
                "updated_at": t0,
            }
        ],
    )

    runner = SinkSyncRunner(lh_root)

    # 1. V1UploaderSink uploads directly to real Ramble SQLiteUploader!
    v1_db = str(tmp_path / "v1_sink_out.sqlite")
    v1_sink = load_sink(
        "v1_uploader",
        {
            "lakehouse_root": str(lh_root),
            "uploader_type": "SQLite",
            "uri": v1_db,
            "create_tables": True,
        },
    )
    assert isinstance(v1_sink, V1UploaderSink)
    ckpt_v1 = runner.sync_once(v1_sink, cid)
    assert ckpt_v1.synced_run_rows == 1
    assert v1_sink.uploaded_count == 1
    conn = sqlite3.connect(v1_db)
    try:
        assert conn.execute("SELECT count(*) FROM experiments").fetchone()[0] == 1
        assert conn.execute("SELECT count(*) FROM foms").fetchone()[0] == 1
    finally:
        conn.close()

    # 2. BigQueryLakehouseSink: hard v1-URI collision guardrail + 7-table opt-in export
    with pytest.raises(V1UriCollisionError):
        load_sink(
            "bigquery_lakehouse",
            {"dataset": "my-proj.ramble_v1_results", "v1_upload_uri": "my-proj.ramble_v1_results"},
        )
    # Allowed when isolated via explicit table_prefix
    prefixed_bq = load_sink(
        "bigquery_lakehouse",
        {
            "dataset": "my-proj.ramble_v1_results",
            "v1_upload_uri": "my-proj.ramble_v1_results",
            "table_prefix": "v2_",
        },
    )
    assert isinstance(prefixed_bq, BigQueryLakehouseSink)
    assert prefixed_bq.table_id("runs") == "my-proj.ramble_v1_results.v2_runs"
    assert "MERGE `my-proj.ramble_v1_results.v2_runs`" in prefixed_bq.build_merge_sql(
        "runs", "stg.runs"
    )

    class _FakeBqClient:
        def __init__(self) -> None:
            self.inserts: list[tuple[str, list[dict]]] = []

        def insert_rows_json(self, table_id: str, rows: list[dict]):
            self.inserts.append((table_id, rows))
            return []

    fake_bq = _FakeBqClient()
    bq_sink = load_sink(
        "bigquery_lakehouse",
        {
            "dataset": "my-proj.ramble_v2_lakehouse",
            "v1_upload_uri": "my-proj.ramble_v1_results",
            "client": fake_bq,
        },
    )
    assert isinstance(bq_sink, BigQueryLakehouseSink)
    runner.sync_once(bq_sink, cid)
    table_ids = {tid for tid, _ in fake_bq.inserts}
    assert "my-proj.ramble_v2_lakehouse.campaigns" in table_ids
    assert "my-proj.ramble_v2_lakehouse.runs" in table_ids
    assert "my-proj.ramble_v2_lakehouse.metrics_summary" in table_ids
    assert "my-proj.ramble_v2_lakehouse.metrics_timeseries" in table_ids
    assert "my-proj.ramble_v2_lakehouse.artifacts" in table_ids
    # Re-running with no new rows is a checkpointed idempotent no-op!
    prev_len = len(fake_bq.inserts)
    runner.sync_once(bq_sink, cid)
    assert len(fake_bq.inserts) == prev_len

    # 3. PrometheusSink strict cardinality guardrail (no run_id / step labels!)
    prom = load_sink("prometheus", {})
    assert isinstance(prom, PrometheusSink)
    runner.sync_once(prom, cid)
    expo = prom.last_exposition
    assert "ramble_campaign_runs_total" in expo
    assert "ramble_gpu_power_watts" in expo
    assert "run_id=" not in expo and "step=" not in expo

    # 4. MlflowSink (batched log_batch + URI artifact tags)
    class _FakeMlflow:
        def __init__(self) -> None:
            self.batches: list[dict] = []

        def get_experiment_by_name(self, name: str):
            return None

        def create_experiment(self, name: str, tags: dict):
            return "exp-1"

        def create_run(self, experiment_id: str, tags: dict, run_name: str):
            return SimpleNamespace(info=SimpleNamespace(run_id=f"ml-{run_name}"))

        def log_batch(self, run_id: str, metrics: list, params: list, tags: list):
            self.batches.append(
                {"run_id": run_id, "metrics": metrics, "params": params, "tags": tags}
            )

    fake_ml = _FakeMlflow()
    ml_sink = load_sink("mlflow", {"client": fake_ml})
    assert isinstance(ml_sink, MlflowSink)
    runner.sync_once(ml_sink, cid)
    assert len(fake_ml.batches) == 1
    assert any(t["value"] == "gs://ckpts/1" for t in fake_ml.batches[0]["tags"])

    # 5. AimSink
    aim_runs: list[dict] = []

    class _FakeAimRun(dict):
        def __init__(self, run_hash: str, repo, experiment: str) -> None:
            super().__init__()
            self.run_hash = run_hash
            self.experiment = experiment
            self.tracked: list[tuple] = []
            aim_runs.append(self)

        def track(self, value: float, name: str, step=None, context=None) -> None:
            self.tracked.append((name, value, step, context))

    aim_sink = load_sink("aim", {"run_factory": _FakeAimRun})
    assert isinstance(aim_sink, AimSink)
    runner.sync_once(aim_sink, cid)
    assert len(aim_runs) == 1
    assert aim_runs[0]["hparams"]["lr"] == 0.001
    assert len(aim_runs[0].tracked) >= 2

    # 6. WandbSink (resume='allow', define_metric, zero-copy add_reference)
    wb_runs: list[Any] = []

    class _FakeWbArtifact:
        def __init__(self, name: str, type: str) -> None:
            self.name = name
            self.type = type
            self.refs: list[str] = []

        def add_reference(self, uri: str) -> None:
            self.refs.append(uri)

    class _FakeWbRun:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs
            self.summary: dict = {}
            self.logged: list[dict] = []
            self.artifacts: list[_FakeWbArtifact] = []
            self.defined_metrics: list[tuple] = []

        def define_metric(self, pattern: str, step_metric: str) -> None:
            self.defined_metrics.append((pattern, step_metric))

        def log(self, payload: dict) -> None:
            self.logged.append(payload)

        def log_artifact(self, art: _FakeWbArtifact) -> None:
            self.artifacts.append(art)

        def finish(self) -> None:
            pass

    class _FakeWbModule:
        Artifact = _FakeWbArtifact

        @staticmethod
        def init(**kwargs):
            r = _FakeWbRun(**kwargs)
            wb_runs.append(r)
            return r

    wb_sink = load_sink("wandb", {"project": "test-p", "wandb_module": _FakeWbModule})
    assert isinstance(wb_sink, WandbSink)
    runner.sync_once(wb_sink, cid)
    assert len(wb_runs) == 1
    assert wb_runs[0].kwargs["resume"] == "allow"
    assert wb_runs[0].defined_metrics == [("*", "step")]
    assert wb_runs[0].artifacts[0].refs == ["gs://ckpts/1"]


def test_v1_uploader_sink_and_runner_idempotent_noop_resync(tmp_path):
    """Regression test: repeated `SinkSyncRunner.sync_once()` and `V1UploaderSink.flush()`
    with zero Lakehouse changes must NOT duplicate rows in the v1 results DB."""
    lh_root = tmp_path / "lh_v1_idem"
    writer = LakehouseWriter(lh_root, mirror_sqlite_fallback=True)
    cid = generate_ulid()
    rid = generate_ulid()
    t0 = datetime(2026, 11, 19, 18, 0, 0, tzinfo=timezone.utc)

    writer.append_rows(
        "campaigns",
        [
            {
                "campaign_id": cid,
                "name": "idem_ws",
                "mode": "matrix",
                "ir_json": "{}",
                "state_store_uri": "file:///tmp/s",
                "status": "SUCCEEDED",
            }
        ],
    )
    writer.append_rows(
        "runs",
        [
            {
                "run_id": rid,
                "campaign_id": cid,
                "application": "lammps",
                "workload": "lj",
                "experiment_name": "lammps.lj.n1",
                "system": "h200",
                "env_hash": "sha256:" + "a" * 64,
                "params": {"n_nodes": 1, "processes_per_node": 1, "n_ranks": 1, "n_threads": 1},
                "status": "SUCCEEDED",
                "attempts": 1,
                "wall_sec": 10.0,
                "updated_at": t0,
            }
        ],
    )
    writer.append_rows(
        "metrics_summary",
        [
            {
                "campaign_id": cid,
                "run_id": rid,
                "attempt": 1,
                "metric_name": "steps_per_sec",
                "value": 250.0,
                "unit": "steps/s",
                "context": "fom",
                "source": "regex",
                "fom_context": "null",
                "fom_type": "THROUGHPUT",
                "recorded_at": t0,
            }
        ],
    )

    v1_db = str(tmp_path / "v1_idem.sqlite")
    sink_cfg = {
        "lakehouse_root": str(lh_root),
        "uploader_type": "SQLite",
        "uri": v1_db,
        "create_tables": True,
    }
    runner = SinkSyncRunner(lh_root)
    v1_sink = load_sink("v1_uploader", sink_cfg)
    assert isinstance(v1_sink, V1UploaderSink)

    # First sync uploads once
    runner.sync_once(v1_sink, cid)
    assert v1_sink.uploaded_count == 1

    # Second sync with zero Lakehouse changes MUST be a complete no-op
    runner.sync_once(v1_sink, cid)
    assert v1_sink.uploaded_count == 1

    # Direct repeated flush() and force_flush=True on unchanged data MUST also not duplicate
    v1_sink.flush()
    runner.sync_once(v1_sink, cid, force_flush=True)
    assert v1_sink.uploaded_count == 1

    # Simulated process restart: fresh runner + fresh sink loads checkpoint -> no-op!
    runner2 = SinkSyncRunner(lh_root)
    v1_sink2 = load_sink("v1_uploader", {**sink_cfg, "create_tables": False})
    assert isinstance(v1_sink2, V1UploaderSink)
    runner2.sync_once(v1_sink2, cid)
    assert v1_sink2.uploaded_count == 0

    conn = sqlite3.connect(v1_db)
    try:
        assert conn.execute("SELECT count(*) FROM experiments").fetchone()[0] == 1
        assert conn.execute("SELECT count(*) FROM foms").fetchone()[0] == 1
    finally:
        conn.close()
