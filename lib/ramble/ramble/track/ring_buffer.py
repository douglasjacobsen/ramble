# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Node-local bounded disk ring buffer & loopback OTLP/HTTP JSON receiver (ADR-11, ADR-15).

Implements RFC 002 Section 5.2:
- Rotating JSONL segments in `<scratch>/ramble_ring/` with 3-tier priority shedding:
  - P0 (lifecycle, checkpoints, faults, summary FOMs, assertions): NEVER dropped.
  - P1 (train/eval timeseries, OTel spans): dropped only when ring >= 95% full.
  - P2 (high-frequency hardware counters): downsampled at >= 80%, dropped at >= 90%,
    emitting monotonic `telemetry.dropped_samples` into `metrics_summary`.
- Atomic flush to `spool/jsonl/<cid>/<rid>_a<n>_<node>_<seq>.jsonl.gz` (stdlib gzip)
  or optional Parquet when `pyarrow` is installed.
- Pure-stdlib loopback OTLP/HTTP JSON receiver (`127.0.0.1:<ephemeral_port>`).

Hard ADR-15 rule: Python 3.10+ stdlib only.
"""

from __future__ import annotations

import gzip
import json
import os
import re
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import IntEnum
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from ramble.ir.ids import generate_ulid
from ramble.state.models import (
    SCHEMA_VERSION,
    EventType,
    StateEvent,
    format_utc_iso,
    utc_now,
)
from ramble.state.protocol import StateStore

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_name(value: str) -> str:
    cleaned = _SAFE_NAME_RE.sub("_", value.strip())
    return cleaned[:120] if cleaned else "node"


class Priority(IntEnum):
    """3-tier ring-buffer backpressure shedding priority (RFC 002 Section 5.2)."""

    P0 = 0  # Lifecycle, checkpoints, faults, metrics_summary, assertions (NEVER dropped)
    P1 = 1  # train/eval timeseries, otel_spans (drop only >= 95% full)
    P2 = 2  # High-frequency hw counters (downsample at >= 80%, drop at >= 90%)


@dataclass(frozen=True, slots=True)
class RingBufferConfig:
    """Configuration for `DiskRingBuffer`."""

    ring_dir: Path
    spool_dir: Path
    segment_bytes: int = 16 * 1024 * 1024  # 16 MiB
    max_ring_bytes: int = 512 * 1024 * 1024  # 512 MiB
    flush_interval_sec: float = 30.0


class DiskRingBuffer:
    """Non-blocking, bounded disk-backed JSONL ring buffer with priority shedding."""

    def __init__(
        self,
        ring_dir: Path | str,
        spool_dir: Path | str,
        *,
        segment_bytes: int = 16 * 1024 * 1024,
        max_ring_bytes: int = 512 * 1024 * 1024,
        live_sync_metrics: frozenset[str] | set[str] | None = None,
        state_store: StateStore | None = None,
    ) -> None:
        self._ring_dir = Path(ring_dir).expanduser().resolve()
        self._spool_dir = Path(spool_dir).expanduser().resolve()
        self._ring_dir.mkdir(parents=True, exist_ok=True)
        self._spool_dir.mkdir(parents=True, exist_ok=True)

        self._segment_bytes = max(256, int(segment_bytes))
        self._max_ring_bytes = max(512, int(max_ring_bytes))
        self._live_sync_metrics = frozenset(live_sync_metrics or ())
        self._state_store = state_store

        self._lock = threading.RLock()
        self._seg_seq = 1
        self._flush_seq = 0
        self._producer_seq = 0
        self._current_seg_bytes = 0
        self._total_ring_bytes = self._scan_ring_bytes()
        self._p2_downsample_toggle = False
        self._dropped_p1 = 0
        self._dropped_p2 = 0
        self._current_seg_path = self._ring_dir / f"seg_{self._seg_seq:08d}.jsonl"

    @property
    def ring_dir(self) -> Path:
        return self._ring_dir

    @property
    def spool_dir(self) -> Path:
        return self._spool_dir

    @property
    def dropped_samples(self) -> int:
        with self._lock:
            return self._dropped_p1 + self._dropped_p2

    @property
    def dropped_p2_samples(self) -> int:
        with self._lock:
            return self._dropped_p2

    @property
    def dropped_p1_samples(self) -> int:
        with self._lock:
            return self._dropped_p1

    @property
    def total_ring_bytes(self) -> int:
        with self._lock:
            return self._total_ring_bytes

    def _scan_ring_bytes(self) -> int:
        total = 0
        if not self._ring_dir.exists():
            return 0
        for p in self._ring_dir.glob("seg_*.jsonl"):
            try:
                total += p.stat().st_size
            except OSError:
                continue
        return total

    def enqueue(
        self,
        record: Mapping[str, Any],
        *,
        priority: Priority = Priority.P1,
    ) -> bool:
        """Non-blocking enqueue into rotating segment files with 3-tier priority shedding.

        Returns True if accepted and written, False if shed under backpressure.
        """
        raw_line = (json.dumps(record, separators=(",", ":"), sort_keys=True) + "\n").encode(
            "utf-8"
        )
        line_len = len(raw_line)

        with self._lock:
            fill_ratio = self._total_ring_bytes / float(self._max_ring_bytes)

            if priority == Priority.P2:
                if fill_ratio >= 0.90:
                    self._dropped_p2 += 1
                    return False
                if fill_ratio >= 0.80:
                    self._p2_downsample_toggle = not self._p2_downsample_toggle
                    if self._p2_downsample_toggle:
                        self._dropped_p2 += 1
                        return False
            elif priority == Priority.P1:
                if fill_ratio >= 0.95:
                    self._dropped_p1 += 1
                    return False
            # Priority.P0 is NEVER dropped regardless of fill_ratio

            if self._current_seg_bytes > 0 and (
                self._current_seg_bytes + line_len > self._segment_bytes
            ):
                self._seg_seq += 1
                self._current_seg_path = self._ring_dir / f"seg_{self._seg_seq:08d}.jsonl"
                self._current_seg_bytes = 0

            with open(self._current_seg_path, "ab") as fh:
                fh.write(raw_line)
            self._current_seg_bytes += line_len
            self._total_ring_bytes += line_len

        # Forward selected live scalar metrics to StateStore (non-fatal)
        if (
            self._state_store is not None
            and self._live_sync_metrics
            and record.get("record_type") == "timeseries"
            and record.get("metric_name") in self._live_sync_metrics
            and record.get("campaign_id")
            and record.get("run_id")
        ):
            try:
                with self._lock:
                    self._producer_seq += 1
                    seq = self._producer_seq
                self._state_store.append_event(
                    StateEvent(
                        event_id=generate_ulid(),
                        campaign_id=str(record["campaign_id"]),
                        event_type=EventType.METRIC_STEP,
                        timestamp_utc=utc_now(),
                        producer_id=f"run:{record['run_id']}:a{record.get('attempt', 1)}:ring",
                        producer_seq=seq,
                        run_id=str(record["run_id"]),
                        attempt=int(record.get("attempt", 1)),
                        payload={
                            "step": record.get("step"),
                            "metrics": {str(record["metric_name"]): float(record["value"])},
                            "scope": str(record.get("scope", "global")),
                            "entity_id": record.get("entity_id"),
                            "context": str(record.get("context", "train")),
                            "unit": record.get("unit"),
                        },
                    )
                )
            except Exception:
                # Never crash or block workload due to transient state store error
                pass

        return True

    def flush(
        self,
        campaign_id: str,
        run_id: str,
        attempt: int,
        *,
        node: str = "localhost",
        prefer_parquet: bool = False,
    ) -> list[Path]:
        """Atomically flush all buffered ring segments to spool (`.jsonl.gz` or `.parquet`)."""
        with self._lock:
            seg_files = sorted(self._ring_dir.glob("seg_*.jsonl"))
            if not seg_files and self.dropped_samples == 0:
                return []
            # Rotate active segment so concurrent writers open a clean new file
            self._seg_seq += 1
            self._current_seg_path = self._ring_dir / f"seg_{self._seg_seq:08d}.jsonl"
            self._current_seg_bytes = 0
            dropped = self._dropped_p1 + self._dropped_p2

        all_lines: list[bytes] = []
        parsed_records: list[dict[str, Any]] = []
        for seg in seg_files:
            try:
                raw = seg.read_bytes()
            except OSError:
                continue
            for line in raw.splitlines():
                if not line.strip():
                    continue
                all_lines.append(line + b"\n")
                if prefer_parquet:
                    try:
                        parsed_records.append(json.loads(line.decode("utf-8")))
                    except json.JSONDecodeError:
                        pass

        # Emit monotonic telemetry.dropped_samples into metrics_summary if any shedding occurred
        if dropped > 0:
            drop_rec = {
                "schema_version": SCHEMA_VERSION,
                "record_type": "summary",
                "campaign_id": campaign_id,
                "run_id": run_id,
                "attempt": attempt,
                "metric_name": "telemetry.dropped_samples",
                "value": float(dropped),
                "value_str": None,
                "unit": "samples",
                "context": "hw",
                "source": "sdk",
                "fom_context": None,
                "fom_type": "MEASURE",
                "higher_is_better": False,
                "recorded_at": format_utc_iso(utc_now()),
            }
            all_lines.append(
                (json.dumps(drop_rec, separators=(",", ":"), sort_keys=True) + "\n").encode(
                    "utf-8"
                )
            )
            if prefer_parquet:
                parsed_records.append(drop_rec)

        if not all_lines:
            return []

        with self._lock:
            self._flush_seq += 1
            seq = self._flush_seq

        out_paths: list[Path] = []
        safe_cid = _safe_name(campaign_id)
        safe_rid = _safe_name(run_id)
        safe_node = _safe_name(node)

        if prefer_parquet:
            try:
                import pyarrow as pa
                import pyarrow.parquet as pq

                ts_rows = [r for r in parsed_records if r.get("record_type") == "timeseries"]
                if ts_rows:
                    pq_dir = self._spool_dir / "parquet" / safe_cid
                    pq_dir.mkdir(parents=True, exist_ok=True)
                    target_pq = pq_dir / f"{safe_rid}_a{attempt}_{seq:06d}.parquet"
                    tmp_pq = pq_dir / f".tmp.{target_pq.name}.{os.getpid()}"
                    tbl = pa.Table.from_pylist(ts_rows)
                    pq.write_table(tbl, str(tmp_pq), compression="zstd")
                    os.replace(str(tmp_pq), str(target_pq))
                    out_paths.append(target_pq)
            except ImportError:
                pass

        # Always emit stdlib .jsonl.gz spool when not exclusively written to parquet
        if not out_paths:
            gz_dir = self._spool_dir / "jsonl" / safe_cid
            gz_dir.mkdir(parents=True, exist_ok=True)
            target_gz = gz_dir / f"{safe_rid}_a{attempt}_{safe_node}_{seq:06d}.jsonl.gz"
            tmp_gz = gz_dir / f".tmp.{target_gz.name}.{os.getpid()}"
            compressed = gzip.compress(b"".join(all_lines))
            fd = os.open(str(tmp_gz), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            try:
                os.write(fd, compressed)
                os.fsync(fd)
            finally:
                os.close(fd)
            os.replace(str(tmp_gz), str(target_gz))
            out_paths.append(target_gz)

        with self._lock:
            for seg in seg_files:
                try:
                    sz = seg.stat().st_size
                    seg.unlink(missing_ok=True)
                    self._total_ring_bytes = max(0, self._total_ring_bytes - sz)
                except OSError:
                    pass

        return out_paths


class LoopbackOtlpReceiver:
    """Pure-stdlib loopback OTLP/HTTP JSON receiver (`127.0.0.1:<port>`) -> `DiskRingBuffer`."""

    def __init__(
        self,
        ring_buffer: DiskRingBuffer,
        *,
        campaign_id: str,
        run_id: str,
        attempt: int = 1,
        host: str = "127.0.0.1",
        port: int = 0,
        on_span: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self._ring = ring_buffer
        self._campaign_id = campaign_id
        self._run_id = run_id
        self._attempt = attempt
        self._on_span = on_span
        self._server = ThreadingHTTPServer((host, port), self._build_handler())
        self._server.daemon_threads = True
        self._thread: threading.Thread | None = None

    @property
    def endpoint(self) -> str:
        host, port = self._server.server_address[:2]
        host_str = host.decode("utf-8") if isinstance(host, bytes) else str(host)
        return f"http://{host_str}:{port}"

    def start(self) -> str:
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self.endpoint

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def __enter__(self) -> LoopbackOtlpReceiver:
        self.start()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.stop()

    def _build_handler(self) -> type[BaseHTTPRequestHandler]:
        ring = self._ring
        cid = self._campaign_id
        rid = self._run_id
        attempt = self._attempt
        on_span = self._on_span

        class _OtlpHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                del format, args

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    payload = json.loads(raw.decode("utf-8"))
                except json.JSONDecodeError:
                    self.send_response(400)
                    self.end_headers()
                    return

                now_iso = format_utc_iso(utc_now())
                if self.path.startswith("/v1/metrics"):
                    for rm in payload.get("resourceMetrics", []):
                        for sm in rm.get("scopeMetrics", []):
                            for m in sm.get("metrics", []):
                                name = str(m.get("name", "metric"))
                                unit = m.get("unit")
                                gauge_or_sum = m.get("gauge") or m.get("sum") or {}
                                for dp in gauge_or_sum.get("dataPoints", []):
                                    val = dp.get("asDouble")
                                    if val is None:
                                        val = dp.get("asInt")
                                    if val is None:
                                        continue
                                    ring.enqueue(
                                        {
                                            "schema_version": SCHEMA_VERSION,
                                            "record_type": "timeseries",
                                            "campaign_id": cid,
                                            "run_id": rid,
                                            "attempt": attempt,
                                            "step": None,
                                            "timestamp": now_iso,
                                            "metric_name": name,
                                            "value": float(val),
                                            "unit": unit,
                                            "context": "train",
                                            "source": "sdk",
                                            "scope": "global",
                                            "entity_id": None,
                                        },
                                        priority=Priority.P1,
                                    )
                elif self.path.startswith("/v1/traces"):
                    for rs in payload.get("resourceSpans", []):
                        for ss in rs.get("scopeSpans", []):
                            for sp in ss.get("spans", []):
                                span_rec = {
                                    "schema_version": SCHEMA_VERSION,
                                    "record_type": "otel_span",
                                    "campaign_id": cid,
                                    "run_id": rid,
                                    "attempt": attempt,
                                    "timestamp": now_iso,
                                    "span": sp,
                                }
                                ring.enqueue(span_rec, priority=Priority.P1)
                                if on_span is not None:
                                    on_span(span_rec)
                else:
                    ring.enqueue(
                        {
                            "schema_version": SCHEMA_VERSION,
                            "record_type": "otlp_raw",
                            "path": self.path,
                            "timestamp": now_iso,
                            "payload": payload,
                        },
                        priority=Priority.P1,
                    )

                body = b"{}"
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        return _OtlpHandler


__all__ = [
    "Priority",
    "RingBufferConfig",
    "DiskRingBuffer",
    "LoopbackOtlpReceiver",
]
