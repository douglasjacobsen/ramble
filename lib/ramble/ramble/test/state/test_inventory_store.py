# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Unit tests for `ramble.lakehouse.inventory_store` and lazy inventory hydration."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import ramble.util.hashing as ramble_hashing
import ramble.util.json_util as json_util
from ramble.artifacts import HybridArtifactRegistry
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
    DEFAULT_INVENTORY_FILENAME,
    INVENTORY_INDEX_FILENAME,
    CatalogCASInventoryStore,
    LakehouseWriter,
    is_lazy_inventory_workspace,
    materialize_frontier_lazy,
    materialize_run_on_demand,
    stage_attempt_scratch,
)


def _sample_inventory(n_ranks: int = 2) -> dict:
    return {
        "object_configuration": [
            {
                "name": "gromacs",
                "object_type": "applications",
                "type": "applications",
                "digest": "a" * 64,
            }
        ],
        "attributes": [
            {
                "name": "variables",
                "digest": hashlib.sha256(f"ranks={n_ranks}".encode()).hexdigest(),
            }
        ],
        "inputs": [{"name": "water_bare", "digest": "b" * 64}],
        "software": [],
        "templates": [{"name": "execute_experiment", "digest": "c" * 64}],
    }


def _make_experiment(cid: str, fqn: str) -> ExperimentIR:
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
    return ExperimentIR(
        campaign_id=cid,
        run_id=generate_ulid(),
        name=fqn,
        workload=WorkloadIR(
            name="water_bare",
            application="gromacs",
            authoring_tier=2,
            executables=(ExecutableIR(name="run", argv=("echo", "gmx")),),
        ),
        system=SystemProfileIR(name="local_sys", workflow_manager="local"),
        environment=env_stack,
        env_hash=env_hash,
        params={"n_nodes": 1, "n_ranks": 2},
    )


def test_catalog_cas_inventory_store_crud_dedup_and_v1_hash_parity(tmp_path):
    ws = tmp_path / "lazy_ws"
    ws.mkdir()
    store = CatalogCASInventoryStore(ws)

    # Read-only lookups on empty workspace create ZERO directories or files
    assert store.get_entry("gromacs.water_bare.exp1") is None
    assert store.get_inventory("gromacs.water_bare.exp1") == (None, None)
    assert store.list_entries() == {}
    assert store.hydrate_inventory_file("gromacs.water_bare.exp1", tmp_path / "empty_out") is None
    assert not (ws / ".ramble").exists()
    assert not (ws / "experiments").exists()

    inv1 = _sample_inventory(n_ranks=2)
    exp_hash1 = ramble_hashing.hash_json(inv1)

    digest1 = store.put_inventory("gromacs.water_bare.exp1", inv1, exp_hash1)
    assert len(digest1) == 64
    assert (
        digest1 == exp_hash1
    )  # Formatting matches ramble.util.json_util.dumps(..., sort_keys=True)
    assert (ws / ".ramble" / INVENTORY_INDEX_FILENAME).is_file()
    assert (ws / ".ramble" / "cas" / "sha256" / digest1[:2] / digest1[2:4] / digest1).is_file()
    # Zero directories or lockfiles created under experiments/
    assert not (ws / "experiments").exists()

    # Identical inventory for a second experiment deduplicates to the exact same CAS blob
    digest2 = store.put_inventory("gromacs.water_bare.exp2", inv1, exp_hash1)
    assert digest2 == digest1
    cas_blobs = [
        p
        for p in (ws / ".ramble" / "cas" / "sha256").rglob("*")
        if p.is_file() and len(p.name) == 64
    ]
    assert len(cas_blobs) == 1

    # Retrieve and verify byte-identical v1 hash_json parity
    loaded_inv, loaded_digest = store.get_inventory("gromacs.water_bare.exp1")
    assert loaded_digest == digest1
    assert loaded_inv == inv1
    assert ramble_hashing.hash_json(loaded_inv) == exp_hash1

    entry = store.get_entry("gromacs.water_bare.exp1")
    assert entry is not None
    assert entry["experiment_hash"] == exp_hash1
    assert entry["cas_digest"] == digest1
    assert "updated_at" in entry

    entries = store.list_entries()
    assert sorted(entries.keys()) == ["gromacs.water_bare.exp1", "gromacs.water_bare.exp2"]

    # Overwriting an experiment updates its index entry atomically
    inv1_v2 = _sample_inventory(n_ranks=4)
    exp_hash1_v2 = ramble_hashing.hash_json(inv1_v2)
    assert exp_hash1_v2 != exp_hash1
    digest1_v2 = store.put_inventory("gromacs.water_bare.exp1", inv1_v2, exp_hash1_v2)
    assert digest1_v2 != digest1
    assert store.get_entry("gromacs.water_bare.exp1")["experiment_hash"] == exp_hash1_v2

    # Hydrate to disk and verify round-trip with Ramble v1 json_util & hash_json
    out_dir = tmp_path / "hydrated"
    hydrated = store.hydrate_inventory_file("gromacs.water_bare.exp1", out_dir, verify_hash=True)
    assert hydrated == out_dir.resolve() / DEFAULT_INVENTORY_FILENAME
    assert hydrated.is_file()
    with open(hydrated, encoding="utf-8") as fh:
        disk_inv = json_util.load(fh)
    assert disk_inv == inv1_v2
    assert ramble_hashing.hash_json(disk_inv) == exp_hash1_v2

    # Tampered CAS blob is caught when verify_hash=True
    blob_path = ws / ".ramble" / "cas" / "sha256" / digest1_v2[:2] / digest1_v2[2:4] / digest1_v2
    os.chmod(blob_path, 0o644)
    blob_path.write_bytes(b'{"tampered": true}')
    with pytest.raises(ValueError, match="SHA-256 verification failed"):
        store.hydrate_inventory_file("gromacs.water_bare.exp1", out_dir, verify_hash=True)


def test_is_lazy_inventory_workspace_all_triggers(tmp_path):
    # 1. Fresh workspace -> False unless explicit_mode is lazy/ephemeral
    ws1 = tmp_path / "ws_fresh"
    ws1.mkdir()
    assert is_lazy_inventory_workspace(ws1) is False
    assert is_lazy_inventory_workspace(ws1, explicit_mode="eager") is False
    assert is_lazy_inventory_workspace(ws1, explicit_mode="auto") is False
    assert is_lazy_inventory_workspace(ws1, explicit_mode="lazy") is True
    assert is_lazy_inventory_workspace(ws1, explicit_mode="ephemeral") is True

    # 2. Presence of .ramble/inventory_index.json -> True
    ws2 = tmp_path / "ws_indexed"
    ws2.mkdir()
    inv = _sample_inventory()
    CatalogCASInventoryStore(ws2).put_inventory(
        "gromacs.water_bare.e1", inv, ramble_hashing.hash_json(inv)
    )
    assert is_lazy_inventory_workspace(ws2) is True
    assert is_lazy_inventory_workspace(ws2, explicit_mode="auto") is True

    # 3. Presence of .ramble/ir/campaign.ir.json with materialize in (lazy, ephemeral)
    ws3 = tmp_path / "ws_ir_lazy"
    ir_file = ws3 / ".ramble" / "ir" / "campaign.ir.json"
    ir_file.parent.mkdir(parents=True)
    ir_file.write_text(json.dumps({"materialize": "lazy"}), encoding="utf-8")
    assert is_lazy_inventory_workspace(ws3) is True

    ir_file.write_text(json.dumps({"materialize": "ephemeral"}), encoding="utf-8")
    assert is_lazy_inventory_workspace(ws3) is True

    ir_file.write_text(json.dumps({"materialize": "eager"}), encoding="utf-8")
    assert is_lazy_inventory_workspace(ws3) is False

    # Malformed campaign.ir.json safely returns False
    ir_file.write_text("{not-valid-json", encoding="utf-8")
    assert is_lazy_inventory_workspace(ws3) is False


def test_stage_attempt_scratch_and_materialize_run_on_demand_hydrate_inventory(tmp_path):
    ws = tmp_path / "ws_full"
    ws.mkdir()
    cid = generate_ulid()
    fqn = "gromacs.water_bare.generated"
    exp = _make_experiment(cid, fqn)
    camp = CampaignIR(
        campaign_id=cid,
        name="ws_full",
        mode=CampaignMode.MATRIX,
        materialize=MaterializationMode.LAZY,
        experiments=(exp,),
    )

    # Populate CatalogCASInventoryStore + lazy frontier + Lakehouse (ZERO experiments/ dir!)
    inv = _sample_inventory(n_ranks=2)
    exp_hash = ramble_hashing.hash_json(inv)
    inv_store = CatalogCASInventoryStore(ws)
    inv_digest = inv_store.put_inventory(fqn, inv, exp_hash)

    reg = HybridArtifactRegistry(ws / ".ramble" / "cas")
    ir_refs = materialize_frontier_lazy(ws, reg, camp, frontier_id="F0")
    assert not (ws / "experiments").exists()

    # 1. stage_attempt_scratch automatically hydrates ramble_app_inventory.json via CAS registry
    scratch_root = tmp_path / "scratch"
    scratch_dir = stage_attempt_scratch(
        scratch_root, cid, exp.run_id, 1, exp, artifact_registry=reg
    )
    scratch_inv = scratch_dir / DEFAULT_INVENTORY_FILENAME
    assert scratch_inv.is_file()
    assert json.loads(scratch_inv.read_text(encoding="utf-8")) == inv
    assert (
        ramble_hashing.hash_json(json.loads(scratch_inv.read_text(encoding="utf-8"))) == exp_hash
    )

    # 2. materialize_run_on_demand hydrates ramble_app_inventory.json & verifies CAS SHA-256
    lh_root = ws / ".ramble" / "lakehouse"
    writer = LakehouseWriter(lh_root)
    ir_sha = ir_refs[exp.run_id].replace("cas:", "")
    writer.append_rows(
        "campaigns",
        [
            {
                "campaign_id": cid,
                "name": "ws_full",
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
                "experiment_name": fqn,
                "system": "local_sys",
                "env_hash": exp.env_hash,
                "params": {"n_nodes": 1, "n_ranks": 2},
                "status": "STAGING",
                "attempts": 0,
                "materialize_mode": "lazy",
                "ir_sha256": ir_sha,
            }
        ],
    )

    inspected = materialize_run_on_demand(
        lh_root,
        reg,
        exp.run_id,
        dest_dir=tmp_path / "inspected",
        verify_hashes=True,
    )
    hydrated_inv = inspected / DEFAULT_INVENTORY_FILENAME
    assert hydrated_inv.is_file()
    assert json.loads(hydrated_inv.read_text(encoding="utf-8")) == inv
    manifest = json.loads((inspected / "RECONSTRUCTED_MANIFEST.json").read_text(encoding="utf-8"))
    assert DEFAULT_INVENTORY_FILENAME in manifest["hydrated_files"]
    assert manifest["verified_hashes"][DEFAULT_INVENTORY_FILENAME] is True

    # 3. Straight-from-archive reconstruction (copied .ramble/{lakehouse,cas,inventory_index.json})
    archive_dir = tmp_path / "archived_ws"
    shutil.copytree(ws / ".ramble" / "lakehouse", archive_dir / ".ramble" / "lakehouse")
    shutil.copytree(ws / ".ramble" / "cas" / "sha256", archive_dir / ".ramble" / "cas" / "sha256")
    shutil.copy2(
        ws / ".ramble" / INVENTORY_INDEX_FILENAME,
        archive_dir / ".ramble" / INVENTORY_INDEX_FILENAME,
    )
    arch_reg = HybridArtifactRegistry(archive_dir / ".ramble" / "cas")
    from_arch = materialize_run_on_demand(
        archive_dir / ".ramble" / "lakehouse",
        arch_reg,
        exp.run_id,
        dest_dir=tmp_path / "inspected_from_archive",
        verify_hashes=True,
    )
    assert (from_arch / DEFAULT_INVENTORY_FILENAME).is_file()
    assert json.loads((from_arch / DEFAULT_INVENTORY_FILENAME).read_text(encoding="utf-8")) == inv
    arch_manifest = json.loads(
        (from_arch / "RECONSTRUCTED_MANIFEST.json").read_text(encoding="utf-8")
    )
    assert DEFAULT_INVENTORY_FILENAME in arch_manifest["hydrated_files"]
    assert arch_manifest["verified_hashes"][DEFAULT_INVENTORY_FILENAME] is True

    # 4. Corrupted inventory CAS blob fails verify_hashes=True in materialize_run_on_demand
    arch_blob = (
        archive_dir / ".ramble" / "cas" / "sha256" / inv_digest[:2] / inv_digest[2:4] / inv_digest
    )
    os.chmod(arch_blob, 0o644)
    arch_blob.write_bytes(b'{"corrupt": 1}')
    with pytest.raises(ValueError, match="SHA-256 verification failed"):
        materialize_run_on_demand(
            archive_dir / ".ramble" / "lakehouse",
            arch_reg,
            exp.run_id,
            dest_dir=tmp_path / "inspected_corrupt",
            verify_hashes=True,
        )


def test_inventory_store_adr15_stdlib_only_import():
    """Verify `ramble.lakehouse.inventory_store` imports cleanly under `python -I -S`."""
    lib_root = Path(__file__).resolve().parents[3]
    code = (
        f"import sys; sys.path.insert(0, {str(lib_root)!r}); "
        "from ramble.lakehouse.inventory_store import ("
        "CatalogCASInventoryStore, INVENTORY_INDEX_FILENAME, is_lazy_inventory_workspace); "
        "assert INVENTORY_INDEX_FILENAME == 'inventory_index.json'; "
        "print('INV_STDLIB_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-S", "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "INV_STDLIB_OK" in proc.stdout


def test_catalog_cas_inventory_store_batch_and_put_many_scale(tmp_path, monkeypatch):
    """Verify `batch()` and `put_many()` flush `.ramble/inventory_index.json` exactly ONCE,
    support nesting + rollback on exception, and stay fast at 8,960-experiment scale."""
    import time

    import ramble.lakehouse.inventory_store as inv_mod

    ws = tmp_path / "batch_ws"
    ws.mkdir()
    store = CatalogCASInventoryStore(ws)

    flush_calls = 0
    real_write = inv_mod._atomic_write_json

    def _counting_write(path, payload):
        nonlocal flush_calls
        flush_calls += 1
        return real_write(path, payload)

    monkeypatch.setattr(inv_mod, "_atomic_write_json", _counting_write)

    # 1. Nested batch commits once on outermost exit; uncommitted writes visible inside batch
    inv_a = _sample_inventory(n_ranks=2)
    hash_a = ramble_hashing.hash_json(inv_a)
    inv_b = _sample_inventory(n_ranks=4)
    hash_b = ramble_hashing.hash_json(inv_b)

    with store.batch():
        store.put_inventory("gromacs.water_bare.a", inv_a, hash_a)
        assert flush_calls == 0
        assert store.get_entry("gromacs.water_bare.a")["experiment_hash"] == hash_a
        with store.batch():
            store.put_inventory("gromacs.water_bare.b", inv_b, hash_b)
        # Inner exit must NOT flush early
        assert flush_calls == 0

    assert flush_calls == 1
    assert sorted(store.list_entries().keys()) == ["gromacs.water_bare.a", "gromacs.water_bare.b"]

    # 2. Exception inside batch rolls back uncommitted index entries without flushing
    inv_bad = _sample_inventory(n_ranks=99)
    with pytest.raises(RuntimeError, match="abort"):
        with store.batch():
            store.put_inventory(
                "gromacs.water_bare.bad", inv_bad, ramble_hashing.hash_json(inv_bad)
            )
            raise RuntimeError("abort")

    assert flush_calls == 1
    assert store.get_entry("gromacs.water_bare.bad") is None

    # 3. 8,960-experiment batch (7 * 64 * 20 repeats) via put_many() flushes ONCE & is fast!
    ws_scale = tmp_path / "scale_8960"
    ws_scale.mkdir()
    scale_store = CatalogCASInventoryStore(ws_scale)
    flush_calls = 0

    # Pre-build 448 unique (n_nodes, ppn) inventories repeated 20 times -> 8,960 experiments
    entries = []
    for n_nodes in (1, 2, 4, 8, 16, 32, 64):
        for ppn in range(1, 65):
            inv = _sample_inventory(n_ranks=n_nodes * ppn)
            h = ramble_hashing.hash_json(inv)
            entries.extend(
                (f"gromacs.water_bare.tests-{n_nodes}-{ppn}.{rep}", inv, h) for rep in range(1, 21)
            )
    assert len(entries) == 8960

    t0 = time.perf_counter()
    digests = scale_store.put_many(entries)
    elapsed = time.perf_counter() - t0

    assert len(digests) == 8960
    assert flush_calls == 1
    assert len(scale_store.list_entries()) == 8960
    assert not (ws_scale / "experiments").exists()
    assert elapsed < 10.0  # Typically < 0.5s with O(N) single flush + CAS dedup
