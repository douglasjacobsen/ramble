# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Tests for `ramble.runtime` (ADR-15 `python -I -S` stdlib isolation, events, signals, zipapp)."""

from __future__ import annotations

import http.server
import io
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from ramble.runtime import (
    INLINE_MAX_BYTES,
    AttemptEventEmitter,
    AttemptRunner,
    build_runtime_pyz,
    commit_checkpoint_marker,
    flush_telemetry,
    resolve_latest_checkpoint,
)

CAMPAIGN_ID = "01948c7a-9b20-7000-8000-000000000001"
LIB_RAMBLE = str(Path(__file__).resolve().parents[3])


def test_runtime_stdlib_only_isolation_under_python_I_S():
    """HARD ADR-15 RULE: `ramble.runtime` imports cleanly under `python -I -S`."""
    code = (
        f"import sys; sys.path.insert(0, {LIB_RAMBLE!r}); "
        "import ramble.runtime, ramble.runtime.attempt_runner, ramble.runtime.packager; "
        "print(ramble.runtime.SCHEMA_VERSION)"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-S", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}"
    assert proc.stdout.strip() == "2.0.0"


def test_build_runtime_pyz_executes_under_python_I_S_without_ramble_on_sys_path(tmp_path: Path):
    """Packaged `ramble-runtime.pyz` runs completely standalone under `python -I -S`."""
    pyz_path = build_runtime_pyz(tmp_path / "ramble-runtime.pyz")
    assert pyz_path.is_file()
    # RFC 003 Section 5.1 target: < 150 KB
    assert pyz_path.stat().st_size < 150 * 1024

    state_root = tmp_path / "state"
    proc = subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            str(pyz_path),
            "emit-event",
            "--state-uri",
            f"file://{state_root}",
            "--campaign-id",
            CAMPAIGN_ID,
            "--run-id",
            "run_pyz",
            "--attempt",
            "1",
            "--event",
            "ATTEMPT_FINISHED",
            "--exit-code",
            "0",
            "--nodes",
            "node01,node02",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}"

    jpath = state_root / "campaigns" / CAMPAIGN_ID / "events" / "run_pyz" / "1.jsonl"
    assert jpath.is_file()
    record = json.loads(jpath.read_text(encoding="utf-8").strip())
    assert record["schema_version"] == "2.0.0"
    assert record["event_type"] == "ATTEMPT_FINISHED"
    assert record["payload"]["exit_code"] == 0
    assert record["payload"]["nodes"] == ["node01", "node02"]


def test_file_emitter_events_blob_spill_and_terminal_immutability_guard(tmp_path: Path):
    state_root = tmp_path / "state"
    emitter = AttemptEventEmitter(
        state_store_uri=f"file://{state_root}",
        campaign_id=CAMPAIGN_ID,
        run_id="run_emit",
        attempt=2,
    )

    e1 = emitter.emit("ATTEMPT_STARTED", {"nodes": ["n1"]})
    e2 = emitter.emit("HEARTBEAT", {"step": 10})
    e3 = emitter.emit("CHECKPOINT_SAVED", {"step": 10, "uri": "/ckpt/10"})
    e4 = emitter.emit("ATTEMPT_FINISHED", {"exit_code": 0})
    assert [e1["producer_seq"], e2["producer_seq"], e3["producer_seq"], e4["producer_seq"]] == [
        1,
        2,
        3,
        4,
    ]

    # Oversized payload (> 3584 bytes) spills atomically to events/_blobs/<event_id>.json
    big = emitter.emit("HEARTBEAT", {"blob_data": "x" * (INLINE_MAX_BYTES + 1000)})
    jpath = emitter.journal_path()
    lines = jpath.read_text(encoding="utf-8").splitlines()
    last = json.loads(lines[-1])
    assert "$blob" in last
    blob_file = jpath.parent.parent / "_blobs" / last["$blob"]
    assert blob_file.is_file()
    assert json.loads(blob_file.read_text(encoding="utf-8"))["blob_data"] == "x" * (
        INLINE_MAX_BYTES + 1000
    )
    assert big["event_id"] == last["event_id"]

    # Terminal Immutability Guard: compute nodes MUST NOT emit terminal run events
    for forbidden in ("RUN_COMPLETED", "RUN_FAILED", "RUN_EARLY_STOPPED", "RUN_CANCELED"):
        with pytest.raises(ValueError, match="Terminal Immutability Rule"):
            emitter.emit(forbidden, {})


def test_http_and_gcs_stdlib_urllib_transports():
    received: list[dict[str, Any]] = []

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            received.append({"path": self.path, "body": body})
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"ok":true}')

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return None

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        http_emitter = AttemptEventEmitter(
            state_store_uri=f"http://127.0.0.1:{port}",
            campaign_id=CAMPAIGN_ID,
            run_id="run_http",
            attempt=1,
        )
        http_emitter.emit("HEARTBEAT", {"step": 5})
    finally:
        server.shutdown()
        server.server_close()

    assert len(received) == 1
    assert received[0]["path"] == "/events"
    assert received[0]["body"]["event_type"] == "HEARTBEAT"

    # GCS stdlib urllib transport test (mocked urlopen verifying metadata token + upload URL)
    gcs_calls: list[tuple[str, dict[str, str]]] = []

    class _FakeResp(io.BytesIO):
        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    def _fake_urlopen(req: Any, timeout: float = 15.0) -> _FakeResp:
        hdrs = {k.lower(): v for k, v in req.header_items()}
        gcs_calls.append((req.full_url, hdrs))
        if "computeMetadata" in req.full_url:
            return _FakeResp(b'{"access_token":"tok-abc"}')
        return _FakeResp(b'{"name":"ok"}')

    gcs_emitter = AttemptEventEmitter(
        state_store_uri="gs://my-bucket/ramble-prefix",
        campaign_id=CAMPAIGN_ID,
        run_id="run_gcs",
        attempt=1,
        urlopen_fn=_fake_urlopen,
    )
    gcs_emitter.emit("ATTEMPT_FINISHED", {"exit_code": 0})
    assert len(gcs_calls) == 2
    assert gcs_calls[0][1].get("metadata-flavor") == "Google"
    assert "storage.googleapis.com/upload/storage/v1/b/my-bucket/o" in gcs_calls[1][0]
    assert gcs_calls[1][1].get("authorization") == "Bearer tok-abc"


def test_atomic_checkpoint_commit_ignores_uncommitted_partials(tmp_path: Path):
    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir()

    # Partial/uncommitted checkpoints MUST be ignored
    (ckpt_dir / "step_2000").mkdir()
    (ckpt_dir / "step_3000.tmp").mkdir()
    assert resolve_latest_checkpoint(ckpt_dir) == ("", None)

    # Commit step 500 and step 1000 atomically
    commit_checkpoint_marker(ckpt_dir / "step_500", step=500, attempt=1)
    commit_checkpoint_marker(ckpt_dir / "step_1000", step=1000, attempt=1)

    latest_path, latest_step = resolve_latest_checkpoint(ckpt_dir)
    assert latest_step == 1000
    assert Path(latest_path) == ckpt_dir / "step_1000"


def test_attempt_runner_signal_forwarding_and_epilogue_flush(tmp_path: Path):
    """Send real SIGUSR1 to AttemptRunner; verify signal file, forwarding, flush, and events."""
    state_dir = tmp_path / "state"
    ring_dir = tmp_path / "ring"
    spool_dir = tmp_path / "spool"
    ckpt_dir = tmp_path / "ckpts"
    signal_file = tmp_path / "ramble.signal"
    ring_dir.mkdir()
    (ring_dir / "metrics.jsonl").write_text('{"step":1,"loss":0.42}\n', encoding="utf-8")

    # Child script traps SIGUSR1, writes committed checkpoint, and exits cleanly with code 0
    child_code = (
        "import os, pathlib, signal, sys, time\n"
        f"ckpt_root = pathlib.Path({str(ckpt_dir)!r})\n"
        "got = []\n"
        "def h(signum, frame):\n"
        "    got.append(signum)\n"
        "    p = ckpt_root / 'step_42'\n"
        "    p.mkdir(parents=True, exist_ok=True)\n"
        "    (p / '_COMPLETE').write_text('{\"step\": 42}', encoding='utf-8')\n"
        "    sys.exit(0)\n"
        "signal.signal(signal.SIGUSR1, h)\n"
        f"pathlib.Path({str(tmp_path / 'child.ready')!r}).write_text('ready', encoding='utf-8')\n"
        "for _ in range(100):\n"
        "    time.sleep(0.05)\n"
        "sys.exit(2)\n"
    )

    runner = AttemptRunner(
        state_store_uri=f"file://{state_dir}",
        campaign_id=CAMPAIGN_ID,
        run_id="run_sig",
        attempt=1,
        checkpoint_dir=ckpt_dir,
        ring_dir=ring_dir,
        telemetry_dest=f"file://{spool_dir}",
        signal_file=signal_file,
        signal_lead_time_sec=120,
        epilogue_reserve_sec=20,
        start_event_type="ATTEMPT_STARTED",
    )

    def _send_usr1_when_ready() -> None:
        ready = tmp_path / "child.ready"
        for _ in range(100):
            if ready.is_file():
                time.sleep(0.05)
                os.kill(os.getpid(), signal.SIGUSR1)
                return
            time.sleep(0.02)

    sender = threading.Thread(target=_send_usr1_when_ready, daemon=True)
    sender.start()
    result = runner.run([sys.executable, "-c", child_code])
    sender.join(timeout=2.0)

    assert result.exit_code == 0
    assert result.signal_caught == "USR1"
    assert signal_file.is_file()
    assert signal_file.read_text(encoding="utf-8").startswith("USR1:")
    assert result.flush_summary["files_flushed"] == 1
    assert result.flush_summary["records_flushed"] == 1
    assert len(list(spool_dir.glob("*.jsonl"))) == 1

    # Check emitted events in JSONL journal
    jpath = runner.emitter.journal_path()
    events = [json.loads(line) for line in jpath.read_text(encoding="utf-8").splitlines() if line]
    event_types = [e["event_type"] for e in events]
    assert event_types[0] == "ATTEMPT_STARTED"
    assert "CHECKPOINT_SAVED" in event_types
    assert event_types[-1] == "ATTEMPT_FINISHED"
    assert events[-1]["payload"]["signal"] == "USR1"

    # Also test direct flush_telemetry helper on empty dir
    empty_res = flush_telemetry(tmp_path / "missing_ring", f"file://{spool_dir}")
    assert empty_res["files_flushed"] == 0


def test_runtime_tier1_jsonl_and_blob_interop_with_file_state_store(tmp_path: Path):
    """Cross-package check: `ramble.runtime` JSONL + `$blob` ingest cleanly in `ramble.state`."""
    import importlib

    try:
        mod = importlib.import_module("ramble.state.file_store")
    except ImportError:
        pytest.skip("ramble.state not yet installed")
    file_state_store_cls = mod.FileStateStore

    state_root = tmp_path / "interop_state"
    emitter = AttemptEventEmitter(
        state_store_uri=f"file://{state_root}",
        campaign_id=CAMPAIGN_ID,
        run_id="run_interop",
        attempt=1,
    )
    emitter.emit("RUN_STARTED", {"nodes": ["gpu01"]})
    emitter.emit("HEARTBEAT", {"step": 5, "blob": "z" * (INLINE_MAX_BYTES + 512)})
    emitter.emit("ATTEMPT_FINISHED", {"exit_code": 0, "wall_sec": 12.5})

    store = file_state_store_cls(f"file://{state_root}")
    events, _ = store.read_events_since(CAMPAIGN_ID)
    assert [e.event_type.value for e in events] == [
        "RUN_STARTED",
        "HEARTBEAT",
        "ATTEMPT_FINISHED",
    ]
    assert events[1].payload["blob"] == "z" * (INLINE_MAX_BYTES + 512)
    assert events[2].payload["exit_code"] == 0
