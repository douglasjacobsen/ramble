# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Self-contained stdlib-only compute-node runtime helper (`ramble.runtime.attempt_runner`).

HARD ADR-15 INVARIANT:
  This module MUST ONLY import Python 3.10+ standard library modules.
  Zero third-party packages and zero imports from outside `ramble.runtime`.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import http.server
import json
import operator
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "2.0.0"
INLINE_MAX_BYTES = 3584

# RFC 002 Terminal Immutability Rule: compute nodes MUST NEVER emit terminal run events.
FORBIDDEN_TERMINAL_EVENTS: frozenset[str] = frozenset(
    {
        "RUN_COMPLETED",
        "RUN_FAILED",
        "RUN_EARLY_STOPPED",
        "RUN_CANCELED",
    }
)

CRITICAL_FSYNC_EVENTS: frozenset[str] = frozenset(
    {
        "RUN_STARTED",
        "ATTEMPT_STARTED",
        "CHECKPOINT_SAVED",
        "ATTEMPT_FINISHED",
    }
)

ALLOWED_COMPUTE_EVENTS: frozenset[str] = frozenset(
    {
        "RUN_STARTED",
        "ATTEMPT_STARTED",
        "HEARTBEAT",
        "METRIC_STEP",
        "CHECKPOINT_SAVED",
        "ARTIFACT_REGISTERED",
        "EARLY_STOP_ACK",
        "ATTEMPT_FINISHED",
    }
)

_STEP_RE = re.compile(r"(?:step[_-]?|ckpt[_-]?|iter[_-]?)(\d+)", re.IGNORECASE)
_GCS_METADATA_TOKEN_URL = (
    "http://169.254.169.254/computeMetadata/v1/instance/service-accounts/default/token"
)


def generate_uuidv7(timestamp_ms: int | None = None) -> str:
    """Pure-stdlib RFC 9562 UUIDv7 generator (Python 3.10+ compatible)."""
    ts_ms = int(time.time_ns() // 1_000_000) if timestamp_ms is None else timestamp_ms
    rand_bytes = os.urandom(10)
    rand_a = int.from_bytes(rand_bytes[0:2], "big") & 0x0FFF
    rand_b = int.from_bytes(rand_bytes[2:10], "big") & 0x3FFFFFFFFFFFFFFF
    val = (ts_ms << 80) | (0x7 << 76) | (rand_a << 64) | (0x2 << 62) | rand_b
    return str(uuid.UUID(int=val))


def utc_now_iso() -> str:
    """Return timezone-aware ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat()


def _atomic_write_bytes(target_path: Path, data: bytes) -> None:
    """Write bytes via temp file + fsync + atomic os.replace (RFC 002 INV-8)."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target_path.parent), prefix=f".tmp.{target_path.name}."
    )
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, target_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _resolve_local_root(uri: str) -> Path:
    parsed = urllib.parse.urlparse(uri)
    if parsed.scheme == "file":
        return Path(urllib.request.url2pathname(parsed.path))
    if not parsed.scheme:
        return Path(uri)
    raise ValueError(f"URI {uri!r} is not a local file:// path")


def _fetch_gcs_access_token(
    *,
    urlopen_fn: Callable[..., Any] = urllib.request.urlopen,
    timeout_sec: float = 5.0,
) -> str:
    """Obtain GCS Bearer token from env or GKE Workload Identity metadata server."""
    env_token = os.environ.get("RAMBLE_GCS_TOKEN") or os.environ.get("GOOGLE_OAUTH_ACCESS_TOKEN")
    if env_token:
        return env_token.strip()
    token_file = os.environ.get("RAMBLE_GCS_TOKEN_FILE")
    if token_file and Path(token_file).is_file():
        return Path(token_file).read_text(encoding="utf-8").strip()
    req = urllib.request.Request(
        _GCS_METADATA_TOKEN_URL,
        headers={"Metadata-Flavor": "Google"},
        method="GET",
    )
    with urlopen_fn(req, timeout=timeout_sec) as resp:
        body = json.loads(resp.read().decode("utf-8"))
        token = body.get("access_token")
        if not token:
            raise RuntimeError("GCS metadata server response missing access_token")
        return str(token)


def _fetch_http_auth_headers() -> dict[str, str]:
    headers: dict[str, str] = {"Content-Type": "application/json"}
    token = os.environ.get("RAMBLE_AUTH_TOKEN")
    if not token:
        token_file = os.environ.get("RAMBLE_AUTH_TOKEN_FILE")
        if token_file and Path(token_file).is_file():
            token = Path(token_file).read_text(encoding="utf-8").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


class AttemptEventEmitter:
    """Stdlib-only compute-node event emitter supporting Tier 1 `file://`, HTTP, and GCS."""

    def __init__(
        self,
        *,
        state_store_uri: str,
        campaign_id: str,
        run_id: str,
        attempt: int,
        producer_id: str | None = None,
        urlopen_fn: Callable[..., Any] | None = None,
        http_timeout_sec: float = 15.0,
    ) -> None:
        if attempt < 1:
            raise ValueError(f"attempt must be >= 1, got {attempt}")
        self.state_store_uri = state_store_uri
        self.campaign_id = campaign_id
        self.run_id = run_id
        self.attempt = attempt
        self.producer_id = (
            producer_id or f"run:{run_id}:a{attempt}:{socket.gethostname()}:{os.getpid()}"
        )
        self._seq = 0
        self._lock = threading.Lock()
        self._urlopen = urlopen_fn or urllib.request.urlopen
        self._http_timeout_sec = http_timeout_sec

    @property
    def current_seq(self) -> int:
        return self._seq

    def _next_seq(self) -> int:
        with self._lock:
            self._seq += 1
            return self._seq

    def journal_path(self) -> Path:
        """Return Tier 1 lock-free per-attempt JSONL path (`events/<run_id>/<attempt>.jsonl`)."""
        root = _resolve_local_root(self.state_store_uri)
        return (
            root
            / "campaigns"
            / self.campaign_id
            / "events"
            / self.run_id
            / f"{self.attempt}.jsonl"
        )

    def build_event(
        self,
        event_type: str,
        payload: Mapping[str, Any] | None = None,
        *,
        event_id: str | None = None,
        timestamp_utc: str | None = None,
    ) -> dict[str, Any]:
        """Construct an RFC 002 wire-compatible `StateEvent` dict."""
        if event_type in FORBIDDEN_TERMINAL_EVENTS:
            raise ValueError(
                f"Compute-node runtime MUST NOT emit terminal event {event_type!r} "
                "(violates RFC 002 Terminal Immutability Rule; emit ATTEMPT_FINISHED instead)."
            )
        if event_type not in ALLOWED_COMPUTE_EVENTS:
            raise ValueError(
                f"Unsupported compute-node event_type {event_type!r}. "
                f"Allowed: {', '.join(sorted(ALLOWED_COMPUTE_EVENTS))}."
            )
        return {
            "schema_version": SCHEMA_VERSION,
            "event_id": event_id or generate_uuidv7(),
            "campaign_id": self.campaign_id,
            "event_type": event_type,
            "timestamp_utc": timestamp_utc or utc_now_iso(),
            "producer_id": self.producer_id,
            "producer_seq": self._next_seq(),
            "run_id": self.run_id,
            "attempt": self.attempt,
            "fencing_token": None,
            "store_seq": None,
            "payload": dict(payload or {}),
        }

    def emit(
        self,
        event_type: str,
        payload: Mapping[str, Any] | None = None,
        *,
        event_id: str | None = None,
    ) -> dict[str, Any]:
        """Emit a single compute-node `StateEvent` to Tier 1 `file://`, HTTP(S), or GCS."""
        event = self.build_event(event_type, payload, event_id=event_id)
        parsed = urllib.parse.urlparse(self.state_store_uri)
        scheme = parsed.scheme.lower()

        if scheme in ("", "file"):
            self._emit_file(event)
        elif scheme in ("http", "https"):
            self._emit_http(event)
        elif scheme == "gs":
            self._emit_gcs(event, parsed)
        else:
            raise ValueError(f"Unsupported StateStore URI scheme for stdlib runtime: {scheme!r}")
        return event

    def _emit_file(self, event: dict[str, Any]) -> None:
        jpath = self.journal_path()
        jpath.parent.mkdir(parents=True, exist_ok=True)
        raw_line = (json.dumps(event, separators=(",", ":"), sort_keys=True) + "\n").encode(
            "utf-8"
        )

        if len(raw_line) > INLINE_MAX_BYTES:
            # Spill oversized payload to events/_blobs/<event_id>.json via atomic replace
            blobs_dir = jpath.parent.parent / "_blobs"
            blob_name = f"{event['event_id']}.json"
            blob_path = blobs_dir / blob_name
            _atomic_write_bytes(
                blob_path,
                json.dumps(event["payload"], separators=(",", ":"), sort_keys=True).encode(
                    "utf-8"
                ),
            )
            pointer = dict(event)
            pointer["payload"] = {}
            pointer["$blob"] = blob_name
            raw_line = (json.dumps(pointer, separators=(",", ":"), sort_keys=True) + "\n").encode(
                "utf-8"
            )

        fd = os.open(str(jpath), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            written = os.write(fd, raw_line)
            if written != len(raw_line):
                raise OSError(f"Short atomic write to {jpath}: wrote {written}/{len(raw_line)}")
            if event["event_type"] in CRITICAL_FSYNC_EVENTS:
                os.fsync(fd)
        finally:
            os.close(fd)

    def _emit_http(self, event: dict[str, Any]) -> None:
        url = f"{self.state_store_uri.rstrip('/')}/events"
        data = json.dumps(event, separators=(",", ":"), sort_keys=True).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers=_fetch_http_auth_headers(),
            method="POST",
        )
        with self._urlopen(req, timeout=self._http_timeout_sec) as resp:
            resp.read()

    def _emit_gcs(self, event: dict[str, Any], parsed: urllib.parse.ParseResult) -> None:
        bucket = parsed.netloc
        prefix = parsed.path.lstrip("/").rstrip("/")
        rel_key = (
            f"campaigns/{self.campaign_id}/events/{self.run_id}/"
            f"a{self.attempt}_{event['event_id']}.json"
        )
        object_name = f"{prefix}/{rel_key}" if prefix else rel_key
        query = urllib.parse.urlencode({"uploadType": "media", "name": object_name})
        url = f"https://storage.googleapis.com/upload/storage/v1/b/{bucket}/o?{query}"
        token = _fetch_gcs_access_token(
            urlopen_fn=self._urlopen,
            timeout_sec=self._http_timeout_sec,
        )
        data = json.dumps(event, separators=(",", ":"), sort_keys=True).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {token}",
            },
            method="POST",
        )
        with self._urlopen(req, timeout=self._http_timeout_sec) as resp:
            resp.read()


def _parse_step_from_name(name: str) -> int:
    m = _STEP_RE.search(name)
    return int(m.group(1)) if m else 0


def commit_checkpoint_marker(
    checkpoint_path: str | Path,
    *,
    step: int,
    attempt: int = 1,
    metrics: Mapping[str, float] | None = None,
    checkpoint_dir: str | Path | None = None,
) -> Path:
    """Atomically write `_COMPLETE` marker and update `.ramble_checkpoints.json` manifest."""
    ckpt = Path(checkpoint_path)
    ckpt.mkdir(parents=True, exist_ok=True)
    complete_marker = ckpt / "_COMPLETE"
    marker_body = json.dumps(
        {
            "schema_version": SCHEMA_VERSION,
            "step": step,
            "attempt": attempt,
            "committed_at_utc": utc_now_iso(),
            "metrics": dict(metrics or {}),
        },
        sort_keys=True,
    ).encode("utf-8")
    _atomic_write_bytes(complete_marker, marker_body)

    root_dir = Path(checkpoint_dir) if checkpoint_dir is not None else ckpt.parent
    manifest_path = root_dir / ".ramble_checkpoints.json"
    entries: list[dict[str, Any]] = []
    if manifest_path.is_file():
        try:
            raw = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("checkpoints"), list):
                entries = list(raw["checkpoints"])
        except (OSError, ValueError):
            entries = []

    entries = [e for e in entries if e.get("path") != str(ckpt)]
    entries.append(
        {
            "path": str(ckpt),
            "step": step,
            "attempt": attempt,
            "complete": True,
            "metrics": dict(metrics or {}),
            "committed_at_utc": utc_now_iso(),
        }
    )
    entries.sort(
        key=lambda e: (int(e.get("step", 0)), int(e.get("attempt", 0)), str(e.get("path")))
    )
    manifest_bytes = json.dumps(
        {"schema_version": SCHEMA_VERSION, "checkpoints": entries},
        sort_keys=True,
        indent=2,
    ).encode("utf-8")
    _atomic_write_bytes(manifest_path, manifest_bytes)
    return complete_marker


def resolve_latest_checkpoint(checkpoint_dir: str | Path) -> tuple[str, int | None]:
    """Return `(path, step)` of highest-step verified committed checkpoint, ignoring partials."""
    root = Path(checkpoint_dir)
    if not root.is_dir():
        return "", None

    candidates: list[tuple[int, int, str]] = []

    manifest_path = root / ".ramble_checkpoints.json"
    if manifest_path.is_file():
        try:
            raw = json.loads(manifest_path.read_text(encoding="utf-8"))
            for item in raw.get("checkpoints", []):
                if not isinstance(item, dict) or not item.get("complete"):
                    continue
                p = Path(str(item.get("path", "")))
                if not p.exists():
                    continue
                if p.is_dir() and not (p / "_COMPLETE").is_file():
                    continue
                step = int(item.get("step", 0))
                attempt = int(item.get("attempt", 0))
                candidates.append((step, attempt, str(p)))
        except (OSError, ValueError):
            pass

    for child in sorted(root.iterdir()):
        if child.name.startswith(".") or child.name.endswith(".tmp"):
            continue
        if child.is_dir() and (child / "_COMPLETE").is_file():
            step = _parse_step_from_name(child.name)
            attempt = 0
            try:
                meta = json.loads((child / "_COMPLETE").read_text(encoding="utf-8"))
                if isinstance(meta, dict):
                    if "step" in meta:
                        step = int(meta["step"])
                    if "attempt" in meta:
                        attempt = int(meta["attempt"])
            except (OSError, ValueError):
                pass
            candidates.append((step, attempt, str(child)))

    if not candidates:
        return "", None

    candidates.sort(key=operator.itemgetter(0, 1, 2))
    best_step, _, best_path = candidates[-1]
    return best_path, best_step


def register_artifacts(
    checkpoint_dir: str | Path | None = None,
    *,
    trace_glob: str = "",
    emitter: AttemptEventEmitter | None = None,
) -> list[dict[str, Any]]:
    """Discover verified checkpoints and trace files and optionally emit StateEvents."""
    registered: list[dict[str, Any]] = []

    if checkpoint_dir:
        ckpt_path, step = resolve_latest_checkpoint(checkpoint_dir)
        if ckpt_path:
            fp_input = f"{ckpt_path}:{step}".encode("utf-8")
            fp = f"sha256:{hashlib.sha256(fp_input).hexdigest()}"
            rec = {
                "role": "checkpoint",
                "artifact_id": f"ckpt-{fp.split(':', 1)[1][:16]}",
                "uri": ckpt_path,
                "step": step or 0,
                "fingerprint": fp,
            }
            registered.append(rec)
            if emitter is not None:
                emitter.emit("CHECKPOINT_SAVED", rec)

    if trace_glob:
        for match in sorted(glob.glob(trace_glob)):
            p = Path(match)
            if not p.is_file():
                continue
            h = hashlib.sha256()
            with p.open("rb") as fh:
                while True:
                    chunk = fh.read(65536)
                    if not chunk:
                        break
                    h.update(chunk)
            fp = f"sha256:{h.hexdigest()}"
            role = "trace_nsys" if p.name.endswith(".nsys-rep") else "otel_spans"
            rec = {
                "role": role,
                "artifact_id": f"art-{fp.split(':', 1)[1][:16]}",
                "uri": str(p),
                "size_bytes": p.stat().st_size,
                "fingerprint": fp,
            }
            registered.append(rec)
            if emitter is not None:
                emitter.emit("ARTIFACT_REGISTERED", rec)

    return registered


def flush_telemetry(
    ring_dir: str | Path,
    dest_uri: str,
    *,
    run_id: str = "",
    attempt: int = 1,
    urlopen_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Flush local JSONL telemetry ring-buffer files atomically into `dest_uri`."""
    ring = Path(ring_dir)
    if not ring.is_dir():
        return {"files_flushed": 0, "records_flushed": 0, "dest_paths": []}

    parsed = urllib.parse.urlparse(dest_uri)
    scheme = parsed.scheme.lower()
    host = socket.gethostname()
    files_flushed = 0
    records_flushed = 0
    dest_paths: list[str] = []
    opener = urlopen_fn or urllib.request.urlopen

    for src in sorted(ring.glob("*.jsonl")):
        if not src.is_file():
            continue
        raw_bytes = src.read_bytes()
        if not raw_bytes:
            continue
        line_count = sum(1 for line in raw_bytes.splitlines() if line.strip())
        out_name = f"{run_id or 'run'}_a{attempt}_{host}_{src.name}"

        if scheme in ("", "file"):
            dest_root = _resolve_local_root(dest_uri)
            target = dest_root / out_name
            _atomic_write_bytes(target, raw_bytes)
            dest_paths.append(str(target))
        elif scheme in ("http", "https"):
            url = f"{dest_uri.rstrip('/')}/{out_name}"
            req = urllib.request.Request(
                url,
                data=raw_bytes,
                headers={"Content-Type": "application/x-ndjson"},
                method="PUT",
            )
            with opener(req, timeout=15.0) as resp:
                resp.read()
            dest_paths.append(url)
        elif scheme == "gs":
            bucket = parsed.netloc
            prefix = parsed.path.lstrip("/").rstrip("/")
            obj_name = f"{prefix}/{out_name}" if prefix else out_name
            query = urllib.parse.urlencode({"uploadType": "media", "name": obj_name})
            url = f"https://storage.googleapis.com/upload/storage/v1/b/{bucket}/o?{query}"
            token = _fetch_gcs_access_token(urlopen_fn=opener)
            req = urllib.request.Request(
                url,
                data=raw_bytes,
                headers={
                    "Content-Type": "application/x-ndjson",
                    "Authorization": f"Bearer {token}",
                },
                method="POST",
            )
            with opener(req, timeout=15.0) as resp:
                resp.read()
            dest_paths.append(f"gs://{bucket}/{obj_name}")
        else:
            raise ValueError(f"Unsupported flush_telemetry destination scheme: {scheme!r}")

        files_flushed += 1
        records_flushed += line_count

    return {
        "files_flushed": files_flushed,
        "records_flushed": records_flushed,
        "dest_paths": dest_paths,
    }


def wait_ready(
    *,
    tcp_targets: Sequence[str] = (),
    http_targets: Sequence[str] = (),
    file_targets: Sequence[str] = (),
    timeout_sec: float = 30.0,
    poll_interval_sec: float = 0.25,
) -> bool:
    """Wait until all TCP, HTTP, and file readiness targets pass before `timeout_sec`."""
    deadline = time.monotonic() + timeout_sec
    pending_tcp = list(tcp_targets)
    pending_http = list(http_targets)
    pending_files = list(file_targets)

    while True:
        still_tcp: list[str] = []
        for target in pending_tcp:
            host, port_str = target.rsplit(":", 1)
            try:
                with socket.create_connection((host, int(port_str)), timeout=1.0):
                    pass
            except OSError:
                still_tcp.append(target)
        pending_tcp = still_tcp

        still_http: list[str] = []
        for url in pending_http:
            try:
                with urllib.request.urlopen(url, timeout=1.0) as resp:
                    if resp.status >= 400:
                        still_http.append(url)
            except (urllib.error.URLError, OSError):
                still_http.append(url)
        pending_http = still_http

        pending_files = [f for f in pending_files if not Path(f).exists()]

        if not (pending_tcp or pending_http or pending_files):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(min(poll_interval_sec, max(0.01, deadline - time.monotonic())))


@dataclass(frozen=True)
class AttemptRunResult:
    """Result summary returned by `AttemptRunner.run()`."""

    exit_code: int
    signal_caught: str
    wall_sec: float
    events_emitted: tuple[dict[str, Any], ...] = ()
    flush_summary: Mapping[str, Any] = field(default_factory=dict)
    registered_artifacts: tuple[dict[str, Any], ...] = ()


class AttemptRunner:
    """Supervises a compute-node attempt with signal forwarding, heartbeats, and epilogue."""

    def __init__(
        self,
        *,
        state_store_uri: str,
        campaign_id: str,
        run_id: str,
        attempt: int,
        scheduler_job_id: str = "",
        nodes: Sequence[str] = (),
        checkpoint_dir: str | Path | None = None,
        ring_dir: str | Path | None = None,
        telemetry_dest: str | None = None,
        signal_file: str | Path | None = None,
        signal_lead_time_sec: int = 300,
        epilogue_reserve_sec: int = 45,
        forward_signal: int = signal.SIGUSR1,
        heartbeat_interval_sec: float = 0.0,
        start_event_type: str = "RUN_STARTED",
        urlopen_fn: Callable[..., Any] | None = None,
    ) -> None:
        self.emitter = AttemptEventEmitter(
            state_store_uri=state_store_uri,
            campaign_id=campaign_id,
            run_id=run_id,
            attempt=attempt,
            urlopen_fn=urlopen_fn,
        )
        self.scheduler_job_id = scheduler_job_id
        self.nodes = tuple(nodes) if nodes else (socket.gethostname(),)
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
        self.ring_dir = Path(ring_dir) if ring_dir else None
        self.telemetry_dest = telemetry_dest
        self.signal_file = Path(signal_file) if signal_file else None
        self.signal_lead_time_sec = signal_lead_time_sec
        self.epilogue_reserve_sec = epilogue_reserve_sec
        self.forward_signal = forward_signal
        self.heartbeat_interval_sec = heartbeat_interval_sec
        self.start_event_type = start_event_type
        self._urlopen = urlopen_fn

    def emit_started(self) -> dict[str, Any]:
        return self.emitter.emit(
            self.start_event_type,
            {
                "scheduler_job_id": self.scheduler_job_id,
                "nodes": list(self.nodes),
                "start_ts": utc_now_iso(),
            },
        )

    def emit_heartbeat(
        self, *, step: int | None = None, wall_rel_sec: float = 0.0
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"wall_rel_sec": round(wall_rel_sec, 3)}
        if step is not None:
            payload["step"] = step
        return self.emitter.emit("HEARTBEAT", payload)

    def emit_checkpoint_saved(
        self,
        *,
        uri: str,
        step: int,
        artifact_id: str | None = None,
        fingerprint: str | None = None,
        metrics: Mapping[str, float] | None = None,
    ) -> dict[str, Any]:
        fp = fingerprint or f"sha256:{hashlib.sha256(f'{uri}:{step}'.encode('utf-8')).hexdigest()}"
        return self.emitter.emit(
            "CHECKPOINT_SAVED",
            {
                "artifact_id": artifact_id or f"ckpt-{fp.split(':', 1)[1][:16]}",
                "uri": uri,
                "step": step,
                "fingerprint": fp,
                "metrics": dict(metrics or {}),
            },
        )

    def emit_finished(
        self,
        *,
        exit_code: int,
        signal_caught: str = "",
        wall_sec: float = 0.0,
    ) -> dict[str, Any]:
        return self.emitter.emit(
            "ATTEMPT_FINISHED",
            {
                "exit_code": exit_code,
                "signal": signal_caught,
                "wall_sec": round(wall_sec, 3),
                "scheduler_job_id": self.scheduler_job_id,
                "nodes": list(self.nodes),
                "end_ts": utc_now_iso(),
            },
        )

    def run(
        self,
        command: Sequence[str],
        *,
        env: Mapping[str, str] | None = None,
        cwd: str | Path | None = None,
    ) -> AttemptRunResult:
        """Execute `command`, forwarding SIGUSR1/SIGTERM and guaranteeing epilogue flush."""
        events: list[dict[str, Any]] = []
        started_monotonic = time.monotonic()
        events.append(self.emit_started())

        child_env = dict(os.environ)
        if env:
            child_env.update(env)
        child_env["RAMBLE_CAMPAIGN_ID"] = self.emitter.campaign_id
        child_env["RAMBLE_RUN_ID"] = self.emitter.run_id
        child_env["RAMBLE_ATTEMPT"] = str(self.emitter.attempt)
        child_env["RAMBLE_STATE_STORE_URI"] = self.emitter.state_store_uri
        if self.checkpoint_dir:
            child_env["RAMBLE_CHECKPOINT_DIR"] = str(self.checkpoint_dir)
            latest_ckpt, _ = resolve_latest_checkpoint(self.checkpoint_dir)
            child_env["RAMBLE_LATEST_CHECKPOINT"] = latest_ckpt
            child_env["RAMBLE_IS_RESUME"] = "1" if latest_ckpt else "0"
        if self.signal_file:
            child_env["RAMBLE_SIGNAL_FILE"] = str(self.signal_file)
        child_env["RAMBLE_SIGNAL_LEAD_TIME_SEC"] = str(self.signal_lead_time_sec)

        signal_caught = ""
        proc: subprocess.Popen[Any] | None = None
        stop_hb = threading.Event()
        hb_thread: threading.Thread | None = None

        def _write_signal_file(sig_name: str) -> None:
            if self.signal_file is None:
                return
            deadline = int(time.time()) + max(
                0, self.signal_lead_time_sec - self.epilogue_reserve_sec
            )
            _atomic_write_bytes(self.signal_file, f"{sig_name}:{deadline}\n".encode("utf-8"))

        def _handle_signal(signum: int, _frame: Any) -> None:
            nonlocal signal_caught
            sig_name = signal.Signals(signum).name.removeprefix("SIG")
            if not signal_caught:
                signal_caught = sig_name
                _write_signal_file(sig_name)
            if proc is not None and proc.poll() is None:
                fwd = self.forward_signal if signum == signal.SIGUSR1 else signum
                try:
                    os.killpg(proc.pid, fwd)
                except OSError:
                    try:
                        proc.send_signal(fwd)
                    except OSError:
                        pass

        can_install_signals = threading.current_thread() is threading.main_thread()
        prev_usr1: Any = None
        prev_term: Any = None
        if can_install_signals:
            if hasattr(signal, "SIGUSR1"):
                prev_usr1 = signal.getsignal(signal.SIGUSR1)
                signal.signal(signal.SIGUSR1, _handle_signal)
            prev_term = signal.getsignal(signal.SIGTERM)
            signal.signal(signal.SIGTERM, _handle_signal)

        exit_code = 1
        flush_summary: dict[str, Any] = {}
        registered_artifacts: list[dict[str, Any]] = []
        try:
            proc = subprocess.Popen(
                list(command),
                env=child_env,
                cwd=str(cwd) if cwd else None,
                start_new_session=True,
            )

            if self.heartbeat_interval_sec > 0:

                def _hb_loop() -> None:
                    while not stop_hb.wait(self.heartbeat_interval_sec):
                        if proc is not None and proc.poll() is None:
                            events.append(
                                self.emit_heartbeat(
                                    wall_rel_sec=time.monotonic() - started_monotonic
                                )
                            )

                hb_thread = threading.Thread(target=_hb_loop, daemon=True)
                hb_thread.start()

            exit_code = proc.wait()
            if exit_code < 0:
                sig_num = -exit_code
                if not signal_caught:
                    try:
                        signal_caught = signal.Signals(sig_num).name.removeprefix("SIG")
                    except ValueError:
                        signal_caught = str(sig_num)
                exit_code = 128 + sig_num
        finally:
            stop_hb.set()
            if hb_thread is not None:
                hb_thread.join(timeout=2.0)
            if can_install_signals:
                if hasattr(signal, "SIGUSR1") and prev_usr1 is not None:
                    signal.signal(signal.SIGUSR1, prev_usr1)
                if prev_term is not None:
                    signal.signal(signal.SIGTERM, prev_term)

            # Guaranteed epilogue: flush telemetry, register checkpoints, emit ATTEMPT_FINISHED
            if self.ring_dir and self.telemetry_dest:
                flush_summary = flush_telemetry(
                    self.ring_dir,
                    self.telemetry_dest,
                    run_id=self.emitter.run_id,
                    attempt=self.emitter.attempt,
                    urlopen_fn=self._urlopen,
                )
            if self.checkpoint_dir:
                registered_artifacts = register_artifacts(
                    self.checkpoint_dir,
                    emitter=self.emitter,
                )
            wall_sec = time.monotonic() - started_monotonic
            events.append(
                self.emit_finished(
                    exit_code=exit_code,
                    signal_caught=signal_caught,
                    wall_sec=wall_sec,
                )
            )

        return AttemptRunResult(
            exit_code=exit_code,
            signal_caught=signal_caught,
            wall_sec=time.monotonic() - started_monotonic,
            events_emitted=tuple(events),
            flush_summary=flush_summary,
            registered_artifacts=tuple(registered_artifacts),
        )


def run_sidecar_otel_ring(listen: str, ring_dir: str | Path) -> None:
    """Tiny stdlib HTTP sidecar accepting `/healthz` and `/v1/metrics` into a JSONL ring file."""
    host, port_str = listen.rsplit(":", 1)
    ring_path = Path(ring_dir)
    ring_path.mkdir(parents=True, exist_ok=True)
    out_file = ring_path / "otel_metrics.jsonl"

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/healthz":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok\n")
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b"{}"
            record = {
                "timestamp_utc": utc_now_iso(),
                "path": self.path,
                "body": body.decode("utf-8", errors="replace"),
            }
            line = (json.dumps(record, separators=(",", ":")) + "\n").encode("utf-8")
            fd = os.open(str(out_file), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
            try:
                os.write(fd, line)
            finally:
                os.close(fd)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"status":"accepted"}\n')

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return None

    server = http.server.ThreadingHTTPServer((host, int(port_str)), _Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ramble-runtime",
        description="Zero-dependency stdlib-only compute-node micro-runtime for Ramble 2.0.",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_emit = sub.add_parser("emit-event", help="Emit a single non-terminal compute StateEvent.")
    p_emit.add_argument("--state-uri", default=os.environ.get("RAMBLE_STATE_STORE_URI", ""))
    p_emit.add_argument("--campaign-id", default=os.environ.get("RAMBLE_CAMPAIGN_ID", ""))
    p_emit.add_argument("--run-id", default=os.environ.get("RAMBLE_RUN_ID", ""))
    p_emit.add_argument("--attempt", type=int, default=int(os.environ.get("RAMBLE_ATTEMPT", "1")))
    p_emit.add_argument("--event", required=True)
    p_emit.add_argument("--exit-code", type=int, default=None)
    p_emit.add_argument("--signal", default="")
    p_emit.add_argument("--scheduler-job-id", default="")
    p_emit.add_argument("--nodes", default="")
    p_emit.add_argument("--payload-json", default="{}")

    p_hb = sub.add_parser("heartbeat", help="Emit a HEARTBEAT event.")
    p_hb.add_argument("--state-uri", default=os.environ.get("RAMBLE_STATE_STORE_URI", ""))
    p_hb.add_argument("--campaign-id", default=os.environ.get("RAMBLE_CAMPAIGN_ID", ""))
    p_hb.add_argument("--run-id", default=os.environ.get("RAMBLE_RUN_ID", ""))
    p_hb.add_argument("--attempt", type=int, default=int(os.environ.get("RAMBLE_ATTEMPT", "1")))
    p_hb.add_argument("--step", type=int, default=None)

    p_ckpt = sub.add_parser("resolve-checkpoint", help="Print latest verified checkpoint path.")
    p_ckpt.add_argument("--checkpoint-dir", required=True)

    p_reg = sub.add_parser("register-artifacts", help="Register verified checkpoints and traces.")
    p_reg.add_argument("--checkpoint-dir", default="")
    p_reg.add_argument("--trace-glob", default="")
    p_reg.add_argument("--state-uri", default=os.environ.get("RAMBLE_STATE_STORE_URI", ""))
    p_reg.add_argument("--campaign-id", default=os.environ.get("RAMBLE_CAMPAIGN_ID", ""))
    p_reg.add_argument("--run-id", default=os.environ.get("RAMBLE_RUN_ID", ""))
    p_reg.add_argument("--attempt", type=int, default=int(os.environ.get("RAMBLE_ATTEMPT", "1")))

    p_flush = sub.add_parser(
        "flush-telemetry", help="Flush local ring-buffer JSONL to destination."
    )
    p_flush.add_argument("--ring-dir", required=True)
    p_flush.add_argument("--dest", required=True)
    p_flush.add_argument("--run-id", default=os.environ.get("RAMBLE_RUN_ID", ""))
    p_flush.add_argument("--attempt", type=int, default=int(os.environ.get("RAMBLE_ATTEMPT", "1")))

    p_wait = sub.add_parser("wait-ready", help="Wait for sidecar readiness targets.")
    p_wait.add_argument("--tcp", action="append", default=[])
    p_wait.add_argument("--http", action="append", default=[])
    p_wait.add_argument("--file", action="append", default=[])
    p_wait.add_argument("--timeout", type=float, default=30.0)

    p_otel = sub.add_parser("sidecar-otel-ring", help="Run lightweight stdlib OTLP ring sidecar.")
    p_otel.add_argument("--listen", default="127.0.0.1:4318")
    p_otel.add_argument("--ring-dir", required=True)

    p_run = sub.add_parser("run", help="Supervise a workload command with signals & epilogue.")
    p_run.add_argument("--state-uri", default=os.environ.get("RAMBLE_STATE_STORE_URI", ""))
    p_run.add_argument("--campaign-id", default=os.environ.get("RAMBLE_CAMPAIGN_ID", ""))
    p_run.add_argument("--run-id", default=os.environ.get("RAMBLE_RUN_ID", ""))
    p_run.add_argument("--attempt", type=int, default=int(os.environ.get("RAMBLE_ATTEMPT", "1")))
    p_run.add_argument("--checkpoint-dir", default=os.environ.get("RAMBLE_CHECKPOINT_DIR", ""))
    p_run.add_argument("--ring-dir", default="")
    p_run.add_argument("--telemetry-dest", default="")
    p_run.add_argument("--signal-file", default=os.environ.get("RAMBLE_SIGNAL_FILE", ""))
    p_run.add_argument("--start-event", default="RUN_STARTED")
    p_run.add_argument("cmd", nargs=argparse.REMAINDER)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `ramble-runtime` and `ramble-runtime.pyz`."""
    parser = _build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.subcommand == "emit-event":
        payload = json.loads(args.payload_json)
        if args.exit_code is not None:
            payload["exit_code"] = args.exit_code
        if args.signal:
            payload["signal"] = args.signal
        if args.scheduler_job_id:
            payload["scheduler_job_id"] = args.scheduler_job_id
        if args.nodes:
            payload["nodes"] = [n for n in args.nodes.split(",") if n]
        emitter = AttemptEventEmitter(
            state_store_uri=args.state_uri,
            campaign_id=args.campaign_id,
            run_id=args.run_id,
            attempt=args.attempt,
        )
        emitter.emit(args.event, payload)
        return 0

    if args.subcommand == "heartbeat":
        emitter = AttemptEventEmitter(
            state_store_uri=args.state_uri,
            campaign_id=args.campaign_id,
            run_id=args.run_id,
            attempt=args.attempt,
        )
        hb_payload: dict[str, Any] = {}
        if args.step is not None:
            hb_payload["step"] = args.step
        emitter.emit("HEARTBEAT", hb_payload)
        return 0

    if args.subcommand == "resolve-checkpoint":
        path, _ = resolve_latest_checkpoint(args.checkpoint_dir)
        sys.stdout.write(path)
        return 0

    if args.subcommand == "register-artifacts":
        emitter_opt: AttemptEventEmitter | None = None
        if args.state_uri and args.campaign_id and args.run_id:
            emitter_opt = AttemptEventEmitter(
                state_store_uri=args.state_uri,
                campaign_id=args.campaign_id,
                run_id=args.run_id,
                attempt=args.attempt,
            )
        register_artifacts(
            args.checkpoint_dir or None,
            trace_glob=args.trace_glob,
            emitter=emitter_opt,
        )
        return 0

    if args.subcommand == "flush-telemetry":
        flush_telemetry(
            args.ring_dir,
            args.dest,
            run_id=args.run_id,
            attempt=args.attempt,
        )
        return 0

    if args.subcommand == "wait-ready":
        ok = wait_ready(
            tcp_targets=args.tcp,
            http_targets=args.http,
            file_targets=args.file,
            timeout_sec=args.timeout,
        )
        return 0 if ok else 1

    if args.subcommand == "sidecar-otel-ring":
        run_sidecar_otel_ring(args.listen, args.ring_dir)
        return 0

    if args.subcommand == "run":
        cmd = list(args.cmd)
        if cmd and cmd[0] == "--":
            cmd = cmd[1:]
        if not cmd:
            parser.error("run subcommand requires a command after --")
        runner = AttemptRunner(
            state_store_uri=args.state_uri,
            campaign_id=args.campaign_id,
            run_id=args.run_id,
            attempt=args.attempt,
            checkpoint_dir=args.checkpoint_dir or None,
            ring_dir=args.ring_dir or None,
            telemetry_dest=args.telemetry_dest or None,
            signal_file=args.signal_file or None,
            start_event_type=args.start_event,
        )
        res = runner.run(cmd)
        return res.exit_code

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
