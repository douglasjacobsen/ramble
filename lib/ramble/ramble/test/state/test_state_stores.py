# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Comprehensive unit tests for `ramble.state` (Tiers 1, 2, 3, folding, fencing, isolation)."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

import ramble.ir
from ramble.ir.ids import generate_ulid
from ramble.state import (
    EventCursor,
    EventType,
    FaultClass,
    FileStateStore,
    FirestoreStateStore,
    FrontierAssignment,
    FrontierStatus,
    GcsStateStore,
    HttpStateStore,
    InMemoryObjectTransport,
    LibSqlStateStore,
    LocalHttpStateGateway,
    LocalSqliteLiveStateStore,
    PostgresStateStore,
    RunStatus,
    S3StateStore,
    StaleFencingTokenError,
    StateEvent,
    StateStore,
    open_state_store,
    pg_notify_channel_name,
)


class _MutableClock:
    def __init__(self, start: datetime | None = None) -> None:
        self.now = start or datetime(2026, 11, 19, 12, 0, 0, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> datetime:
        self.now = self.now + timedelta(seconds=seconds)
        return self.now


def _ev(
    cid: str,
    etype: EventType,
    ts: datetime,
    *,
    producer_id: str = "ctrl:host:1",
    seq: int = 1,
    run_id: str | None = None,
    attempt: int | None = None,
    fencing_token: int | None = None,
    payload: dict | None = None,
    event_id: str | None = None,
) -> StateEvent:
    return StateEvent(
        event_id=event_id or generate_ulid(),
        campaign_id=cid,
        event_type=etype,
        timestamp_utc=ts,
        producer_id=producer_id,
        producer_seq=seq,
        run_id=run_id,
        attempt=attempt,
        fencing_token=fencing_token,
        payload=dict(payload or {}),
    )


def test_canonical_enum_identity_with_ir():
    assert RunStatus is ramble.ir.RunStatus
    assert FaultClass is ramble.ir.FaultClass


def test_adr15_stdlib_only_isolation():
    """Verify `ramble.state`, `ramble.artifacts`, `ramble.track` import under `python -I -S`."""
    lib_root = Path(__file__).resolve().parents[3]
    code = (
        f"import sys; sys.path.insert(0, {str(lib_root)!r}); "
        "import ramble.ir, ramble.state, ramble.artifacts, ramble.track; "
        "assert ramble.state.RunStatus is ramble.ir.RunStatus; "
        "assert ramble.artifacts.ArtifactRole is ramble.ir.ArtifactRole; "
        "print('STDLIB_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-S", "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "STDLIB_OK" in proc.stdout


def test_tier1_journals_spill_torn_tail_and_terminal_immutability(tmp_path):
    clock = _MutableClock()
    store = FileStateStore(tmp_path / "state", clock=clock)
    assert isinstance(store, StateStore)
    assert store.capabilities().tier == 1

    cid = generate_ulid()
    rid = generate_ulid()

    # Campaign creation & run registration
    e_create = _ev(
        cid, EventType.CAMPAIGN_CREATED, clock(), seq=1, payload={"name": "c1", "mode": "matrix"}
    )
    store.append_event(e_create)
    # Idempotency check (INV-1)
    assert store.append_event(e_create).event_id == e_create.event_id

    # Oversized payload (> 3584 bytes) triggers spill blob
    big_blob = {
        "big": "x" * 5000,
        "workload": "lammps",
        "system": "hpc",
        "env_hash": "sha256:" + "a" * 64,
    }
    e_reg = _ev(
        cid, EventType.RUN_REGISTERED, clock.advance(1), seq=2, run_id=rid, payload=big_blob
    )
    store.append_event(e_reg)
    blobs = list((store.campaign_dir(cid) / "events" / "_blobs").glob("*.json"))
    assert len(blobs) == 1

    # Attempt 1 lifecycle: per-attempt journal path + ATTEMPT_FINISHED does NOT mark run terminal
    w_prod = f"run:{rid}:a1:r0"
    store.append_event(
        _ev(
            cid,
            EventType.RUN_STARTED,
            clock.advance(1),
            producer_id=w_prod,
            seq=1,
            run_id=rid,
            attempt=1,
            payload={"nodes": ["n01"]},
        )
    )
    # Sidecar event goes to separate file
    store.append_event(
        _ev(
            cid,
            EventType.METRIC_STEP,
            clock.advance(1),
            producer_id="sidecar:n01",
            seq=1,
            run_id=rid,
            attempt=1,
            payload={"step": 10, "metrics": {"loss": 1.25}},
        )
    )
    # Clock-skewed producer_seq (INV-2): seq=2 has later ts than seq=3, yet applies first
    t_later = clock.advance(10)
    t_earlier = t_later - timedelta(seconds=5)
    store.append_event(
        _ev(
            cid,
            EventType.METRIC_STEP,
            t_later,
            producer_id=w_prod,
            seq=2,
            run_id=rid,
            attempt=1,
            payload={"step": 20, "metrics": {"loss": 0.9}},
        )
    )
    store.append_event(
        _ev(
            cid,
            EventType.METRIC_STEP,
            t_earlier,
            producer_id=w_prod,
            seq=3,
            run_id=rid,
            attempt=1,
            payload={"step": 30, "metrics": {"loss": 0.4}},
        )
    )
    store.append_event(
        _ev(
            cid,
            EventType.ATTEMPT_FINISHED,
            clock.advance(1),
            producer_id=w_prod,
            seq=4,
            run_id=rid,
            attempt=1,
            payload={"exit_code": 0, "wall_sec": 42.0},
        )
    )

    # Check per-attempt & sidecar journal files exist separately
    run_events_dir = store.campaign_dir(cid) / "events" / rid
    assert (run_events_dir / "1.jsonl").is_file()
    assert (run_events_dir / "1.sidecar.n01.jsonl").is_file()

    snap_mid = store.get_campaign_snapshot(cid)
    assert snap_mid is not None
    assert snap_mid.runs[rid].status == RunStatus.RUNNING  # ATTEMPT_FINISHED is NOT terminal!
    assert snap_mid.runs[rid].attempts[1].exit_code == 0
    assert snap_mid.runs[rid].latest_metrics["loss"] == pytest.approx(0.4)  # seq=3 won over seq=2!

    # Now mark run terminal SUCCEEDED
    store.append_event(
        _ev(cid, EventType.RUN_COMPLETED, clock.advance(1), seq=3, run_id=rid, attempt=1)
    )

    # Late-arriving straggler HEARTBEAT & RUN_STARTED MUST NOT regress terminal status
    store.append_event(
        _ev(
            cid,
            EventType.HEARTBEAT,
            clock.advance(5),
            producer_id=w_prod,
            seq=5,
            run_id=rid,
            attempt=1,
        )
    )
    store.append_event(
        _ev(
            cid,
            EventType.RUN_STARTED,
            clock.advance(1),
            producer_id=w_prod,
            seq=6,
            run_id=rid,
            attempt=1,
        )
    )
    snap_final = store.get_campaign_snapshot(cid)
    assert snap_final is not None
    assert snap_final.runs[rid].status == RunStatus.SUCCEEDED
    assert snap_final.runs[rid].attempts[1].last_heartbeat_ts is not None

    # Torn-tail recovery: append partial line without trailing newline
    evs1, cur1 = store.read_events_since(cid)
    assert len(evs1) >= 8
    journal_file = run_events_dir / "1.jsonl"
    partial_ev = _ev(
        cid,
        EventType.HEARTBEAT,
        clock.advance(1),
        producer_id=w_prod,
        seq=7,
        run_id=rid,
        attempt=1,
    )
    import json

    full_line = (json.dumps(partial_ev.to_dict(), separators=(",", ":")) + "\n").encode("utf-8")
    with open(journal_file, "ab") as fh:
        fh.write(full_line[:30])  # Torn write (no newline)
    evs2, cur2 = store.read_events_since(cid, cur1)
    assert evs2 == []
    # Complete the write
    with open(journal_file, "ab") as fh:
        fh.write(full_line[30:])
    evs3, cur3 = store.read_events_since(cid, cur2)
    assert len(evs3) == 1
    assert evs3[0].event_id == partial_ev.event_id


def test_tier1_leases_concurrency_init_grace_frontiers_and_compaction(tmp_path):
    clock = _MutableClock()
    store = FileStateStore(
        tmp_path / "state", clock=clock, clock_skew_margin_sec=5.0, init_grace_sec=10.0
    )
    cid = generate_ulid()
    store.append_event(
        _ev(cid, EventType.CAMPAIGN_CREATED, clock(), payload={"name": "c2", "mode": "dag"})
    )

    # 8 racing threads contend for the initial controller lease -> exactly 1 wins token=1
    def _contend(idx: int):
        return store.try_acquire_lease(cid, "controller", f"ctrl-{idx}", ttl_sec=30.0)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_contend, range(8)))
    winners = [r for r in results if r is not None]
    assert len(winners) == 1
    lease_a = winners[0]
    assert lease_a.fencing_token == 1

    # Renew succeeds while active
    lease_a = store.renew_lease(lease_a, ttl_sec=30.0)

    # Publish frontier F_0 under active lease_a
    f0 = FrontierAssignment(
        frontier_id=generate_ulid(),
        campaign_id=cid,
        frontier_seq=0,
        target_system="slurm_a",
        dispatch_mode="pull_relay",
        fencing_token=lease_a.fencing_token,
        run_ids=("r1", "r2"),
        experiment_ir_refs={"r1": "cas:sha256:" + "1" * 64, "r2": "cas:sha256:" + "2" * 64},
    )
    store.publish_frontier(f0, lease=lease_a)

    # Before TTL + clock_skew_margin expires, another contender cannot steal
    clock.advance(32.0)  # Past 30s TTL but within 5s skew margin!
    assert store.try_acquire_lease(cid, "controller", "ctrl-B", ttl_sec=30.0) is None

    # After TTL + skew margin, Controller B takes over with token=2
    clock.advance(5.0)
    lease_b = store.try_acquire_lease(cid, "controller", "ctrl-B", ttl_sec=60.0)
    assert lease_b is not None
    assert lease_b.fencing_token == 2

    # Stale Controller A is rejected on renew, append_event, and publish_frontier
    with pytest.raises(StaleFencingTokenError):
        store.renew_lease(lease_a)
    with pytest.raises(StaleFencingTokenError):
        store.append_event(
            _ev(cid, EventType.CONTROLLER_CHECKPOINT, clock(), fencing_token=1, payload={"seq": 1})
        )
    f1_stale = FrontierAssignment(
        frontier_id=generate_ulid(),
        campaign_id=cid,
        frontier_seq=1,
        target_system="slurm_a",
        dispatch_mode="pull_relay",
        fencing_token=1,
        run_ids=("r_stale",),
        experiment_ir_refs={},
    )
    with pytest.raises(StaleFencingTokenError):
        store.publish_frontier(f1_stale, lease=lease_a)

    # Relay MUST NOT claim stale F_0 (token=1 < active controller epoch 2)
    assert store.claim_frontier(cid, "slurm_a", "relay-1") is None

    # Controller B supersedes/publishes fresh frontier with token=2 -> relay claims it cleanly
    f0_fresh = FrontierAssignment(
        frontier_id=generate_ulid(),
        campaign_id=cid,
        frontier_seq=0,
        target_system="slurm_a",
        dispatch_mode="pull_relay",
        fencing_token=lease_b.fencing_token,
        run_ids=("r1", "r2"),
        experiment_ir_refs={"r1": "cas:sha256:" + "1" * 64},
    )
    store.publish_frontier(f0_fresh, lease=lease_b)
    claimed = store.claim_frontier(cid, "slurm_a", "relay-1", lease_ttl_sec=20.0)
    assert claimed is not None
    assert claimed.frontier_id == f0_fresh.frontier_id
    assert claimed.status == FrontierStatus.CLAIMED
    assert claimed.claimed_by == "relay-1"
    # Second relay cannot double-claim while active
    assert store.claim_frontier(cid, "slurm_a", "relay-2", lease_ttl_sec=20.0) is None

    # After claim TTL + skew expires, relay-2 can take over
    clock.advance(26.0)
    reclaimed = store.claim_frontier(cid, "slurm_a", "relay-2", lease_ttl_sec=20.0)
    assert reclaimed is not None
    assert reclaimed.claimed_by == "relay-2"

    # Zero-byte crashed lease file respects init_grace_sec
    ldir = store.campaign_dir(cid) / "leases" / "crash_test"
    ldir.mkdir(parents=True, exist_ok=True)
    zero_file = ldir / "epoch_0000000001.json"
    zero_file.write_bytes(b"")
    os.utime(zero_file, (clock().timestamp(), clock().timestamp()))
    assert store.try_acquire_lease(cid, "crash_test", "o1", ttl_sec=30.0) is None
    clock.advance(11.0)
    recovered = store.try_acquire_lease(cid, "crash_test", "o1", ttl_sec=30.0)
    assert recovered is not None
    assert recovered.fencing_token == 2

    # Early-stop sentinel written atomically on EARLY_STOP_REQUESTED
    store.append_event(
        _ev(
            cid,
            EventType.EARLY_STOP_REQUESTED,
            clock(),
            run_id="r1",
            fencing_token=2,
            payload={"reason": "ASHA"},
        )
    )
    assert store.early_stop_signal_path(cid, "r1").is_file()

    # Single-writer compaction produces snapshots/latest.json and compacted/index.sqlite
    comp_lease = store.try_acquire_lease(cid, "compactor", "comp-1", ttl_sec=60.0)
    assert comp_lease is not None
    snap_comp = store.compact(cid, lease=comp_lease)
    assert snap_comp is not None
    assert (store.campaign_dir(cid) / "snapshots" / "latest.json").is_file()
    assert (store.campaign_dir(cid) / "compacted" / "index.sqlite").is_file()

    # Release lease allows immediate re-acquisition with token + 1
    assert store.release_lease(comp_lease) is True
    assert store.release_lease(comp_lease) is False
    comp_lease_2 = store.try_acquire_lease(cid, "compactor", "comp-2", ttl_sec=60.0)
    assert comp_lease_2 is not None
    assert comp_lease_2.fencing_token == comp_lease.fencing_token + 1


def test_tier2_object_store_fencing_squatter_recovery_and_legacy_s3():
    clock = _MutableClock()
    transport = InMemoryObjectTransport(clock=clock, supports_match_version=True)
    store = GcsStateStore(
        "gs://test-bucket/ramble-state", transport=transport, clock_skew_margin_sec=5.0
    )
    assert isinstance(store, StateStore)
    assert store.capabilities().tier == 2

    cid = generate_ulid()
    store.append_event(
        _ev(
            cid,
            EventType.CAMPAIGN_CREATED,
            clock(),
            payload={"name": "gcs_camp", "mode": "policy"},
        )
    )

    # Controller A acquires token=1
    lease_a = store.try_acquire_lease(cid, "controller", "ctrl-A", ttl_sec=30.0)
    assert lease_a is not None and lease_a.fencing_token == 1

    # Simulate stale-squatter scenario: Controller A writes seq_0 before Controller B takes over
    f0_squatter = FrontierAssignment(
        frontier_id=generate_ulid(),
        campaign_id=cid,
        frontier_seq=0,
        target_system="gke_h200",
        dispatch_mode="pull_relay",
        fencing_token=1,
        run_ids=("r_old",),
        experiment_ir_refs={},
    )
    store.publish_frontier(f0_squatter, lease=lease_a)

    # Controller A freezes past TTL + skew -> Controller B acquires token=2
    clock.advance(40.0)
    lease_b = store.try_acquire_lease(cid, "controller", "ctrl-B", ttl_sec=60.0)
    assert lease_b is not None and lease_b.fencing_token == 2

    # Controller B publishes at seq=0 and atomically supersedes stale unclaimed squatter!
    f0_new = FrontierAssignment(
        frontier_id=generate_ulid(),
        campaign_id=cid,
        frontier_seq=0,
        target_system="gke_h200",
        dispatch_mode="pull_relay",
        fencing_token=2,
        run_ids=("r_new",),
        experiment_ir_refs={"r_new": "cas:sha256:" + "b" * 64},
    )
    published = store.publish_frontier(f0_new, lease=lease_b)
    assert published.frontier_id == f0_new.frontier_id

    # Stale Controller A wakes up and is rejected on publish_frontier & renew_lease
    with pytest.raises(StaleFencingTokenError):
        store.publish_frontier(
            FrontierAssignment(
                frontier_id=generate_ulid(),
                campaign_id=cid,
                frontier_seq=1,
                target_system="gke_h200",
                dispatch_mode="pull_relay",
                fencing_token=1,
                run_ids=("r_bad",),
                experiment_ir_refs={},
            ),
            lease=lease_a,
        )
    with pytest.raises(StaleFencingTokenError):
        store.renew_lease(lease_a)

    # Relay claims superseded F_0
    claimed = store.claim_frontier(cid, "gke_h200", "relay-gke", lease_ttl_sec=60.0)
    assert claimed is not None and claimed.frontier_id == f0_new.frontier_id

    # Legacy S3 fallback mode (no If-Match / MatchVersion)
    legacy_transport = InMemoryObjectTransport(clock=clock, supports_match_version=False)
    s3_legacy = S3StateStore(
        "s3://legacy-bucket/state", transport=legacy_transport, clock_skew_margin_sec=5.0
    )
    l1 = s3_legacy.try_acquire_lease(cid, "controller", "owner1", ttl_sec=20.0)
    assert l1 is not None and l1.fencing_token == 1
    assert s3_legacy.try_acquire_lease(cid, "controller", "owner2", ttl_sec=20.0) is None
    l1_ren = s3_legacy.renew_lease(l1, ttl_sec=20.0)
    assert l1_ren.fencing_token == 2
    assert s3_legacy.release_lease(l1_ren) is True
    l2 = s3_legacy.try_acquire_lease(cid, "controller", "owner2", ttl_sec=20.0)
    assert l2 is not None and l2.fencing_token > l1_ren.fencing_token

    # Also verify AzureBlobStateStore & S3StateStore native conditional writes
    from ramble.state import AzureBlobStateStore

    az_store = AzureBlobStateStore(
        "az://ramble-container/prefix",
        transport=InMemoryObjectTransport(clock=clock, supports_match_version=True),
    )
    az_lease = az_store.try_acquire_lease(cid, "controller", "az-ctrl", ttl_sec=30.0)
    assert az_lease is not None and az_lease.fencing_token == 1
    assert az_store.release_lease(az_lease) is True


def test_tier1_pagination_all_terminal_statuses_and_snapshot_replay_determinism(tmp_path):
    """Verify cursor pagination with small `limit` never drops events, all 4 terminal
    statuses enforce immutability, and deleting snapshots/compacted reproduces exact state."""
    clock = _MutableClock()
    store = FileStateStore(tmp_path / "state_det", clock=clock)
    cid = generate_ulid()
    store.append_event(
        _ev(
            cid,
            EventType.CAMPAIGN_CREATED,
            clock(),
            seq=1,
            payload={"name": "det", "mode": "policy"},
        )
    )

    r_fail = generate_ulid()
    r_es = generate_ulid()
    r_can = generate_ulid()
    seq = 2
    for rid, term_ev, _expected in (
        (r_fail, EventType.RUN_FAILED, RunStatus.FAILED),
        (r_es, EventType.RUN_EARLY_STOPPED, RunStatus.EARLY_STOPPED),
        (r_can, EventType.RUN_CANCELED, RunStatus.CANCELED),
    ):
        store.append_event(
            _ev(
                cid,
                EventType.RUN_REGISTERED,
                clock.advance(1),
                seq=seq,
                run_id=rid,
                payload={"workload": "w", "system": "s", "env_hash": "sha256:" + "0" * 64},
            )
        )
        seq += 1
        store.append_event(
            _ev(
                cid,
                EventType.RUN_STARTED,
                clock.advance(1),
                producer_id=f"run:{rid}:a1:r0",
                seq=1,
                run_id=rid,
                attempt=1,
            )
        )
        store.append_event(
            _ev(
                cid,
                term_ev,
                clock.advance(1),
                seq=seq,
                run_id=rid,
                attempt=1,
                payload={"reason": "done"},
            )
        )
        seq += 1
        # Late straggler events after terminal status MUST NOT regress status
        store.append_event(
            _ev(
                cid,
                EventType.RUN_STAGING,
                clock.advance(1),
                producer_id=f"run:{rid}:a1:r0",
                seq=2,
                run_id=rid,
                attempt=1,
            )
        )
        store.append_event(
            _ev(
                cid,
                EventType.HEARTBEAT,
                clock.advance(1),
                producer_id=f"run:{rid}:a1:r0",
                seq=3,
                run_id=rid,
                attempt=1,
            )
        )

    # Paginate with limit=2 across multiple shard files without losing a single event
    collected: list[StateEvent] = []
    cur: EventCursor | None = None
    for _ in range(30):
        batch, cur = store.read_events_since(cid, cur, limit=2)
        if not batch:
            break
        collected.extend(batch)
    all_evs, _ = store.read_events_since(cid, limit=1000)
    assert {e.event_id for e in collected} == {e.event_id for e in all_evs}

    snap1 = store.get_campaign_snapshot(cid)
    assert snap1 is not None
    assert snap1.runs[r_fail].status == RunStatus.FAILED
    assert snap1.runs[r_es].status == RunStatus.EARLY_STOPPED
    assert snap1.runs[r_can].status == RunStatus.CANCELED

    # Compact, then delete snapshots/ and compacted/ -> replay reproduces identical snapshot
    lease = store.try_acquire_lease(cid, "compactor", "c1", ttl_sec=60.0)
    assert lease is not None
    snap_comp = store.compact(cid, lease=lease)
    assert snap_comp is not None
    import shutil

    shutil.rmtree(store.campaign_dir(cid) / "snapshots")
    shutil.rmtree(store.campaign_dir(cid) / "compacted")
    snap2 = store.get_campaign_snapshot(cid)
    assert snap2 is not None
    assert snap2.to_dict()["runs"] == snap1.to_dict()["runs"]


def test_tier3_sqlite_concurrency_push_subscribe_and_http_gateway():
    clock = _MutableClock()
    store = LocalSqliteLiveStateStore("memory://", clock=clock)
    assert isinstance(store, StateStore)
    assert store.capabilities().tier == 3
    assert store.capabilities().supports_global_sequence is True

    cid = generate_ulid()
    e0 = store.append_event(
        _ev(cid, EventType.CAMPAIGN_CREATED, clock(), payload={"name": "live", "mode": "policy"})
    )
    assert e0.store_seq == 1
    # Idempotency preserves original store_seq
    assert store.append_event(e0).store_seq == 1

    lease = store.try_acquire_lease(cid, "controller", "ctrl-live", ttl_sec=60.0)
    assert lease is not None

    # Publish 3 frontiers and race 10 threads calling claim_frontier -> each claimed exactly once
    f_ids = []
    for seq in range(3):
        fid = generate_ulid()
        f_ids.append(fid)
        store.publish_frontier(
            FrontierAssignment(
                frontier_id=fid,
                campaign_id=cid,
                frontier_seq=seq,
                target_system="k8s",
                dispatch_mode="pull_relay",
                fencing_token=lease.fencing_token,
                run_ids=(f"run-{seq}",),
                experiment_ir_refs={},
            ),
            lease=lease,
        )

    def _claim(idx: int):
        return store.claim_frontier(cid, "k8s", f"relay-{idx}", lease_ttl_sec=60.0)

    with ThreadPoolExecutor(max_workers=10) as pool:
        claimed_all = [c for c in pool.map(_claim, range(10)) if c is not None]
    assert len(claimed_all) == 3
    assert sorted(c.frontier_id for c in claimed_all) == sorted(f_ids)

    # Sub-second push subscribe() delivers EARLY_STOP_REQUESTED immediately
    _, cursor_before = store.read_events_since(cid)
    received: list[StateEvent] = []

    def _sub():
        for ev in store.subscribe(
            cid, cursor_before, event_types=[EventType.EARLY_STOP_REQUESTED], poll_interval_sec=5.0
        ):
            received.append(ev)
            break

    t = threading.Thread(target=_sub, daemon=True)
    t.start()
    time.sleep(0.05)
    t0 = time.monotonic()
    store.append_event(
        _ev(
            cid,
            EventType.EARLY_STOP_REQUESTED,
            clock.advance(1),
            run_id="run-0",
            fencing_token=lease.fencing_token,
            payload={"reason": "ASHA"},
        )
    )
    t.join(timeout=2.0)
    elapsed = time.monotonic() - t0
    assert len(received) == 1
    assert received[0].event_type == EventType.EARLY_STOP_REQUESTED
    assert elapsed < 1.0  # Woke via Condition push, NOT 5.0s poll!

    # Live loopback HTTP + SSE Gateway round-trip with Bearer auth
    with LocalHttpStateGateway(store, bearer_token="secret-tok") as gw:
        http_store = HttpStateStore(gw.url, bearer_token="secret-tok")
        snap = http_store.get_campaign_snapshot(cid)
        assert snap is not None
        assert snap.name == "live"
        assert snap.runs["run-0"].early_stop_requested is True

        # Acquire a separate lease over HTTP, renew, and release
        comp = http_store.try_acquire_lease(cid, "compactor", "http-comp", ttl_sec=60.0)
        assert comp is not None and comp.fencing_token == 1
        assert http_store.try_acquire_lease(cid, "compactor", "other", ttl_sec=60.0) is None
        comp2 = http_store.renew_lease(comp, ttl_sec=90.0)
        assert comp2.fencing_token == 1
        assert http_store.release_lease(comp2) is True

        # SSE subscribe catches up from empty cursor
        sse_events = []
        for ev in http_store.subscribe(
            cid,
            EventCursor.empty(),
            event_types=[EventType.EARLY_STOP_REQUESTED],
            poll_interval_sec=0.05,
        ):
            sse_events.append(ev)
            break
        assert len(sse_events) == 1
        assert sse_events[0].run_id == "run-0"

    store.close()


def test_uri_factory_and_tier3_adapters(tmp_path):
    # file:// and bare local path
    s_file = open_state_store(f"file://{tmp_path / 'f1'}")
    assert isinstance(s_file, FileStateStore)
    s_bare = open_state_store(tmp_path / "f2")
    assert isinstance(s_bare, FileStateStore)

    # memory:// and libsql://
    s_mem = open_state_store("memory://")
    assert isinstance(s_mem, LocalSqliteLiveStateStore)
    s_mem.close()
    s_lib = open_state_store("libsql://localhost/:memory:")
    assert isinstance(s_lib, LibSqlStateStore)
    s_lib.close()

    # gs:// with injected transport
    s_gs = open_state_store("gs://my-bkt/p", transport=InMemoryObjectTransport())
    assert isinstance(s_gs, GcsStateStore)

    # http://
    s_http = open_state_store("http://127.0.0.1:9999")
    assert isinstance(s_http, HttpStateStore)

    # Postgres & Firestore adapter contracts
    pg = PostgresStateStore("postgres://localhost/ramble", auto_init_schema=False)
    assert "CREATE TABLE IF NOT EXISTS ramble_state_events" in pg.DDL_SQL
    assert "pg_notify" in pg.DDL_SQL
    ch = pg_notify_channel_name("01J9Z1A0B2C3D4E5F6G7H8J9K0")
    assert ch.startswith("ramble_ev_") and len(ch) <= 63

    fs = FirestoreStateStore("firestore://projects/p/databases/d/ramble")
    assert fs.capabilities().scheme == "firestore"


def test_early_stop_preserved_across_controller_lease_failover(tmp_path):
    """Regression test: controller lease failover (token 1 -> 2) must preserve legitimate
    epoch-1 EARLY_STOP_REQUESTED signals while still rejecting post-failover stale signals."""
    from ramble.state.fold import fold_campaign_snapshot

    clock = _MutableClock()
    store = FileStateStore(tmp_path / "state_es", clock=clock, clock_skew_margin_sec=5.0)
    cid = generate_ulid()
    rid = generate_ulid()
    rid_stale = generate_ulid()

    lease1 = store.try_acquire_lease(cid, "controller", "ctrl-1", ttl_sec=30.0)
    assert lease1 is not None and lease1.fencing_token == 1

    store.append_event(
        _ev(
            cid,
            EventType.CAMPAIGN_CREATED,
            clock(),
            producer_id="ctrl:ctrl-1",
            seq=1,
            fencing_token=1,
            payload={"name": "es_failover", "mode": "policy"},
        )
    )
    store.append_event(
        _ev(
            cid,
            EventType.RUN_REGISTERED,
            clock.advance(1),
            producer_id="ctrl:ctrl-1",
            seq=2,
            run_id=rid,
            fencing_token=1,
            payload={"workload": "w", "system": "s", "env_hash": "sha256:" + "0" * 64},
        )
    )
    store.append_event(
        _ev(
            cid,
            EventType.RUN_STARTED,
            clock.advance(1),
            producer_id=f"run:{rid}:a1:r0",
            seq=1,
            run_id=rid,
            attempt=1,
        )
    )
    store.append_event(
        _ev(
            cid,
            EventType.EARLY_STOP_REQUESTED,
            clock.advance(1),
            producer_id="ctrl:ctrl-1",
            seq=3,
            run_id=rid,
            fencing_token=1,
            payload={"reason": "ASHA_rung_1"},
        )
    )

    snap1 = store.get_campaign_snapshot(cid)
    assert snap1 is not None
    assert snap1.runs[rid].early_stop_requested is True
    assert snap1.runs[rid].early_stop_reason == "ASHA_rung_1"
    assert snap1.highest_fencing_token == 1

    # Lease 1 expires -> Controller 2 acquires fencing token 2 and writes a checkpoint
    clock.advance(40.0)
    lease2 = store.try_acquire_lease(cid, "controller", "ctrl-2", ttl_sec=60.0)
    assert lease2 is not None and lease2.fencing_token == 2

    snap2 = store.get_campaign_snapshot(cid)
    assert snap2 is not None
    assert snap2.runs[rid].early_stop_requested is True
    assert snap2.runs[rid].early_stop_reason == "ASHA_rung_1"
    assert snap2.highest_fencing_token == 2

    store.append_event(
        _ev(
            cid,
            EventType.CONTROLLER_CHECKPOINT,
            clock.advance(1),
            producer_id="ctrl:ctrl-2",
            seq=1,
            fencing_token=2,
            payload={"round": 2},
        )
    )
    snap3 = store.get_campaign_snapshot(cid)
    assert snap3 is not None
    assert snap3.runs[rid].early_stop_requested is True
    assert snap3.highest_fencing_token == 2

    # Direct fold check: a zombie token=1 EARLY_STOP_REQUESTED ordered AFTER token=2 is rejected
    all_evs, cur = store.read_events_since(cid)
    all_evs.append(
        _ev(
            cid,
            EventType.RUN_REGISTERED,
            clock.advance(1),
            producer_id="ctrl:ctrl-2",
            seq=2,
            run_id=rid_stale,
            fencing_token=2,
            payload={"workload": "w", "system": "s", "env_hash": "sha256:" + "0" * 64},
        )
    )
    all_evs.append(
        _ev(
            cid,
            EventType.EARLY_STOP_REQUESTED,
            clock.advance(1),
            producer_id="ctrl:ctrl-1-zombie",
            seq=99,
            run_id=rid_stale,
            fencing_token=1,
            payload={"reason": "zombie"},
        )
    )
    snap_raw = fold_campaign_snapshot(cid, all_evs, cur)
    assert snap_raw is not None
    assert snap_raw.runs[rid].early_stop_requested is True
    assert snap_raw.runs[rid_stale].early_stop_requested is False


def test_tier1_compact_archive_sealed_preserves_incremental_cursor(tmp_path):
    """Regression test: `compact(..., archive_sealed=True)` moving `<run_id>/1.jsonl` into
    `.archived/<run_id>/1.jsonl` must not cause `read_events_since(cid, cur)` to re-emit
    already-read events."""
    clock = _MutableClock()
    store = FileStateStore(tmp_path / "state_arch", clock=clock)
    cid = generate_ulid()
    r1 = generate_ulid()
    r2 = generate_ulid()

    store.append_event(
        _ev(
            cid,
            EventType.CAMPAIGN_CREATED,
            clock(),
            seq=1,
            payload={"name": "arch_test", "mode": "matrix"},
        )
    )
    for idx, rid in enumerate((r1, r2), start=2):
        store.append_event(
            _ev(
                cid,
                EventType.RUN_REGISTERED,
                clock.advance(1),
                seq=idx,
                run_id=rid,
                payload={"workload": "w", "system": "s", "env_hash": "sha256:" + "0" * 64},
            )
        )
    store.append_event(
        _ev(
            cid,
            EventType.RUN_STARTED,
            clock.advance(1),
            producer_id=f"run:{r1}:a1:r0",
            seq=1,
            run_id=r1,
            attempt=1,
        )
    )
    store.append_event(
        _ev(
            cid,
            EventType.ATTEMPT_FINISHED,
            clock.advance(1),
            producer_id=f"run:{r1}:a1:r0",
            seq=2,
            run_id=r1,
            attempt=1,
            payload={"exit_code": 0},
        )
    )
    store.append_event(
        _ev(
            cid,
            EventType.RUN_COMPLETED,
            clock.advance(1),
            seq=4,
            run_id=r1,
            attempt=1,
        )
    )

    evs_before, cur = store.read_events_since(cid)
    assert len(evs_before) == 6

    comp_lease = store.try_acquire_lease(cid, "compactor", "comp-1", ttl_sec=60.0)
    assert comp_lease is not None
    store.compact(cid, lease=comp_lease, archive_sealed=True)

    events_dir = store.campaign_dir(cid) / "events"
    assert not (events_dir / r1 / "1.jsonl").exists()
    assert (events_dir / ".archived" / r1 / "1.jsonl").is_file()

    # Incremental read with pre-compaction cursor MUST return zero duplicate events
    evs_after_compact, cur2 = store.read_events_since(cid, cur)
    assert evs_after_compact == []

    # Subsequent new event on r2 is delivered normally without duplicates
    store.append_event(
        _ev(
            cid,
            EventType.RUN_STARTED,
            clock.advance(1),
            producer_id=f"run:{r2}:a1:r0",
            seq=1,
            run_id=r2,
            attempt=1,
        )
    )
    evs_new, _ = store.read_events_since(cid, cur2)
    assert [(e.event_type, e.run_id) for e in evs_new] == [(EventType.RUN_STARTED, r2)]

    # Fresh read from cursor=None still recovers full history including archived r1
    evs_full, _ = store.read_events_since(cid, None)
    assert len(evs_full) == 7
