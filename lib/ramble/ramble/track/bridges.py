# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Zero-code stdlib telemetry collectors & bridges (RFC 002 Section 5.3, ADR-11, ADR-15).

Includes:
- `RegexFomCollector`: streaming + epilogue v1 `figure_of_merit` & context regex matcher.
- `JsonlBridge`: line-delimited JSON / CSV metric log tailer with torn-line safety.
- `TfeventsBridge`: air-gapped pure-stdlib TFRecord (masked CRC32C Castagnoli) + minimal
  protobuf wire-type decoder for TensorBoard `events.out.tfevents.*` scalar summaries.
- `HardwareEnergyRollup`: trapezoidal quadrature power-to-kWh integrator & XID fault parser.

Hard ADR-15 rule: Python 3.10+ stdlib only.
"""

from __future__ import annotations

import csv
import json
import operator
import re
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ramble.state.models import SCHEMA_VERSION, format_utc_iso, utc_now
from ramble.track.ring_buffer import DiskRingBuffer, Priority

# ---------------------------------------------------------------------------
# 1. Regex FOM Collector (`regex_fom` — Full v1 Compatibility)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FomPatternSpec:
    """Compiled or declarative v1 figure_of_merit specification."""

    name: str
    regex: str
    group_name: str
    unit: str = ""
    fom_type: str = "MEASURE"
    higher_is_better: bool | None = None
    context_name: str | None = None


@dataclass(frozen=True, slots=True)
class FomContextSpec:
    """Declarative v1 figure_of_merit_context specification."""

    name: str
    regex: str
    output_format: str = "{match}"


class RegexFomCollector:
    """Streaming & epilogue v1 `figure_of_merit` regex matcher."""

    def __init__(
        self,
        patterns: Sequence[FomPatternSpec],
        contexts: Sequence[FomContextSpec] = (),
        *,
        campaign_id: str = "",
        run_id: str = "",
        attempt: int = 1,
        ring_buffer: DiskRingBuffer | None = None,
    ) -> None:
        self._patterns = [(spec, re.compile(spec.regex)) for spec in patterns]
        self._contexts = [(ctx, re.compile(ctx.regex)) for ctx in contexts]
        self._campaign_id = campaign_id
        self._run_id = run_id
        self._attempt = attempt
        self._ring = ring_buffer
        self._active_context: str | None = None
        self._results: list[dict[str, Any]] = []

    @property
    def results(self) -> list[dict[str, Any]]:
        return list(self._results)

    def feed_line(self, line: str) -> list[dict[str, Any]]:
        """Process a single log line and return any extracted summary FOM rows."""
        for ctx_spec, ctx_re in self._contexts:
            m = ctx_re.search(line)
            if m:
                gd = m.groupdict()
                if gd:
                    try:
                        self._active_context = ctx_spec.output_format.format(**gd)
                    except KeyError:
                        self._active_context = ctx_spec.name
                else:
                    self._active_context = ctx_spec.name

        emitted: list[dict[str, Any]] = []
        now_iso = format_utc_iso(utc_now())
        for spec, pat_re in self._patterns:
            m = pat_re.search(line)
            if not m:
                continue
            raw_val = m.group(spec.group_name)
            num_val: float | None
            try:
                num_val = float(raw_val)
            except (TypeError, ValueError):
                num_val = None
            row = {
                "schema_version": SCHEMA_VERSION,
                "record_type": "summary",
                "campaign_id": self._campaign_id,
                "run_id": self._run_id,
                "attempt": self._attempt,
                "metric_name": spec.name,
                "value": num_val,
                "value_str": str(raw_val),
                "unit": spec.unit,
                "context": "fom",
                "source": "regex",
                "fom_context": spec.context_name or self._active_context,
                "fom_type": spec.fom_type,
                "higher_is_better": spec.higher_is_better,
                "recorded_at": now_iso,
            }
            self._results.append(row)
            emitted.append(row)
            if self._ring is not None:
                self._ring.enqueue(row, priority=Priority.P0)
        return emitted

    def parse_file(self, path: Path | str) -> list[dict[str, Any]]:
        """Deterministically parse a complete log file for FOMs."""
        emitted: list[dict[str, Any]] = []
        with open(path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                emitted.extend(self.feed_line(line))
        return emitted


# ---------------------------------------------------------------------------
# 2. JSONL / CSV Structured Log Bridge (`jsonl_bridge`)
# ---------------------------------------------------------------------------


class JsonlBridge:
    """Tails line-delimited JSON or CSV metric logs with byte-offset torn-line safety."""

    def __init__(
        self,
        path: Path | str,
        *,
        campaign_id: str,
        run_id: str,
        attempt: int = 1,
        step_key: str = "step",
        metric_keys: Sequence[str] | None = None,
        timestamp_key: str | None = "timestamp",
        unit_map: Mapping[str, str] | None = None,
        context: str = "train",
        fmt: str = "jsonl",
        ring_buffer: DiskRingBuffer | None = None,
    ) -> None:
        self._path = Path(path)
        self._campaign_id = campaign_id
        self._run_id = run_id
        self._attempt = attempt
        self._step_key = step_key
        self._metric_keys = set(metric_keys) if metric_keys is not None else None
        self._timestamp_key = timestamp_key
        self._unit_map = dict(unit_map or {})
        self._context = context
        self._fmt = fmt
        self._ring = ring_buffer
        self._offset = 0
        self._csv_headers: list[str] | None = None

    def poll(self) -> list[dict[str, Any]]:
        """Read any newly completed lines since last poll and emit timeseries rows."""
        if not self._path.is_file():
            return []
        size = self._path.stat().st_size
        if size <= self._offset:
            return []

        with open(self._path, "rb") as fh:
            fh.seek(self._offset)
            data = fh.read()

        last_nl = data.rfind(b"\n")
        if last_nl == -1:
            return []  # Torn trailing line; wait for newline

        complete_chunk = data[: last_nl + 1]
        self._offset += len(complete_chunk)
        text = complete_chunk.decode("utf-8", errors="replace")

        emitted: list[dict[str, Any]] = []
        if self._fmt == "csv":
            for row_cells in csv.reader(text.splitlines()):
                if not row_cells:
                    continue
                if self._csv_headers is None:
                    self._csv_headers = [c.strip() for c in row_cells]
                    continue
                obj: dict[str, Any] = {}
                for h, cell in zip(self._csv_headers, row_cells):
                    try:
                        obj[h] = float(cell)
                    except ValueError:
                        obj[h] = cell
                emitted.extend(self._emit_mapping(obj))
        else:
            for line in text.splitlines():
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, Mapping):
                    emitted.extend(self._emit_mapping(obj))

        return emitted

    def _emit_mapping(self, obj: Mapping[str, Any]) -> list[dict[str, Any]]:
        raw_step = obj.get(self._step_key)
        step: int | None = None
        if isinstance(raw_step, (int, float)) and not isinstance(raw_step, bool):
            step = int(raw_step)
        elif isinstance(raw_step, str) and raw_step.isdigit():
            step = int(raw_step)

        ts_iso = format_utc_iso(utc_now())
        if self._timestamp_key and obj.get(self._timestamp_key) is not None:
            raw_ts = obj[self._timestamp_key]
            if isinstance(raw_ts, (int, float)):
                ts_iso = format_utc_iso(datetime.fromtimestamp(float(raw_ts), tz=timezone.utc))
            else:
                ts_iso = str(raw_ts)

        rows: list[dict[str, Any]] = []
        for k, v in obj.items():
            if k in (self._step_key, self._timestamp_key):
                continue
            if self._metric_keys is not None and k not in self._metric_keys:
                continue
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                continue
            row = {
                "schema_version": SCHEMA_VERSION,
                "record_type": "timeseries",
                "campaign_id": self._campaign_id,
                "run_id": self._run_id,
                "attempt": self._attempt,
                "step": step,
                "timestamp": ts_iso,
                "wall_rel_sec": None,
                "metric_name": str(k),
                "value": float(v),
                "unit": self._unit_map.get(str(k)),
                "context": self._context,
                "source": "parser",
                "scope": "global",
                "entity_id": None,
            }
            rows.append(row)
            if self._ring is not None:
                self._ring.enqueue(row, priority=Priority.P1)
        return rows


# ---------------------------------------------------------------------------
# 3. Pure-Stdlib TFRecord + Protobuf `tfevents` Bridge (RFC 002 Sec 5.3)
# ---------------------------------------------------------------------------


def _build_crc32c_table() -> tuple[int, ...]:
    poly = 0x82F63B78  # Castagnoli reversed polynomial
    table: list[int] = []
    for i in range(256):
        crc = i
        for _ in range(8):
            crc = (crc >> 1) ^ poly if (crc & 1) else (crc >> 1)
        table.append(crc)
    return tuple(table)


_CRC32C_TABLE: tuple[int, ...] = _build_crc32c_table()


def crc32c(data: bytes) -> int:
    """Compute pure-Python CRC32C (Castagnoli) checksum."""
    crc = 0xFFFFFFFF
    tbl = _CRC32C_TABLE
    for b in data:
        crc = tbl[(crc ^ b) & 0xFF] ^ (crc >> 8)
    return crc ^ 0xFFFFFFFF


def masked_crc32c(data: bytes) -> int:
    """Compute TensorFlow TFRecord masked CRC32C."""
    c = crc32c(data)
    return (((c >> 15) | (c << 17)) + 0xA282EAD8) & 0xFFFFFFFF


def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while pos < len(buf):
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7
        if shift > 70:
            raise ValueError("Malformed protobuf varint")
    raise ValueError("Truncated protobuf varint")


def _encode_varint(val: int) -> bytes:
    if val < 0:
        val &= (1 << 64) - 1
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _iter_pb_fields(buf: bytes) -> list[tuple[int, int, Any]]:
    """Minimal protobuf wire decoder returning `(field_number, wire_type, raw_value)`."""
    fields: list[tuple[int, int, Any]] = []
    pos = 0
    end = len(buf)
    while pos < end:
        tag, pos = _read_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 0x7
        if wire_type == 0:  # varint
            val, pos = _read_varint(buf, pos)
            fields.append((field_num, wire_type, val))
        elif wire_type == 1:  # 64-bit fixed
            val_b = buf[pos : pos + 8]
            if len(val_b) < 8:
                raise ValueError("Truncated fixed64")
            pos += 8
            fields.append((field_num, wire_type, val_b))
        elif wire_type == 2:  # length-delimited
            length, pos = _read_varint(buf, pos)
            val_b = buf[pos : pos + length]
            if len(val_b) < length:
                raise ValueError("Truncated length-delimited field")
            pos += length
            fields.append((field_num, wire_type, val_b))
        elif wire_type == 5:  # 32-bit fixed
            val_b = buf[pos : pos + 4]
            if len(val_b) < 4:
                raise ValueError("Truncated fixed32")
            pos += 4
            fields.append((field_num, wire_type, val_b))
        else:
            raise ValueError(f"Unsupported protobuf wire_type: {wire_type}")
    return fields


def _decode_tensor_scalar(tensor_bytes: bytes) -> float | None:
    """Extract scalar float from TensorProto (`float_val`=5, `double_val`=6, `tensor_content`)."""
    dtype = 0
    tensor_content: bytes | None = None
    for fnum, wtype, val in _iter_pb_fields(tensor_bytes):
        if fnum == 1 and wtype == 0:
            dtype = int(val)
        elif fnum == 5 and wtype == 5:  # float_val (single)
            return float(struct.unpack("<f", val)[0])
        elif fnum == 5 and wtype == 2 and len(val) >= 4:  # packed float_val
            return float(struct.unpack("<f", val[:4])[0])
        elif fnum == 6 and wtype == 1:  # double_val (single)
            return float(struct.unpack("<d", val)[0])
        elif fnum == 6 and wtype == 2 and len(val) >= 8:  # packed double_val
            return float(struct.unpack("<d", val[:8])[0])
        elif fnum == 4 and wtype == 2:  # tensor_content
            tensor_content = val
    if tensor_content is not None:
        if dtype == 2 and len(tensor_content) == 8:  # DT_DOUBLE
            return float(struct.unpack("<d", tensor_content)[0])
        if len(tensor_content) == 4:  # DT_FLOAT (dtype == 1 or unspecified)
            return float(struct.unpack("<f", tensor_content)[0])
    return None


def decode_tfevents_event_payload(payload: bytes) -> list[tuple[float, int, str, float]]:
    """Decode a protobuf `tensorflow.Event` into `(wall_time, step, tag, value)` tuples."""
    wall_time = 0.0
    step = 0
    summary_blobs: list[bytes] = []
    for fnum, wtype, val in _iter_pb_fields(payload):
        if fnum == 1 and wtype == 1:  # wall_time (double)
            wall_time = float(struct.unpack("<d", val)[0])
        elif fnum == 2 and wtype == 0:  # step (int64)
            step = int(val)
        elif fnum == 5 and wtype == 2:  # summary
            summary_blobs.append(val)

    extracted: list[tuple[float, int, str, float]] = []
    for sblob in summary_blobs:
        for sfnum, swtype, sval in _iter_pb_fields(sblob):
            if sfnum == 1 and swtype == 2:  # Summary.Value
                tag: str | None = None
                scalar: float | None = None
                for vfnum, vwtype, vval in _iter_pb_fields(sval):
                    if vfnum == 1 and vwtype == 2:
                        tag = vval.decode("utf-8", errors="replace")
                    elif vfnum == 2 and vwtype == 5:  # simple_value (field 2 in TF Summary.Value)
                        scalar = float(struct.unpack("<f", vval)[0])
                    elif vfnum == 7 and vwtype == 5:  # simple_value (compat alt field 7)
                        scalar = float(struct.unpack("<f", vval)[0])
                    elif vfnum == 8 and vwtype == 2:  # tensor (TensorProto)
                        scalar = _decode_tensor_scalar(vval)
                if tag is not None and scalar is not None:
                    extracted.append((wall_time, step, tag, scalar))
    return extracted


def encode_tfevents_scalar_record(
    tag: str,
    value: float,
    *,
    step: int = 0,
    wall_time: float | None = None,
    use_tensor: bool = False,
) -> bytes:
    """Encode a valid TFRecord-framed `tensorflow.Event` scalar record (pure stdlib)."""
    wt = wall_time if wall_time is not None else utc_now().timestamp()
    tag_bytes = tag.encode("utf-8")
    # Summary.Value: field 1 = tag (wire 2), field 2 = simple_value (wire 5) OR field 8 = tensor
    val_parts = [bytes([(1 << 3) | 2]) + _encode_varint(len(tag_bytes)) + tag_bytes]
    if use_tensor:
        # TensorProto: field 1 = DT_FLOAT(1), field 4 = tensor_content (4-byte float32)
        t_content = struct.pack("<f", float(value))
        tensor_pb = (
            bytes([(1 << 3) | 0])
            + _encode_varint(1)
            + bytes([(4 << 3) | 2])
            + _encode_varint(len(t_content))
            + t_content
        )
        val_parts.append(bytes([(8 << 3) | 2]) + _encode_varint(len(tensor_pb)) + tensor_pb)
    else:
        val_parts.append(bytes([(2 << 3) | 5]) + struct.pack("<f", float(value)))
    value_pb = b"".join(val_parts)
    summary_pb = bytes([(1 << 3) | 2]) + _encode_varint(len(value_pb)) + value_pb
    event_pb = (
        bytes([(1 << 3) | 1])
        + struct.pack("<d", float(wt))
        + bytes([(2 << 3) | 0])
        + _encode_varint(int(step))
        + bytes([(5 << 3) | 2])
        + _encode_varint(len(summary_pb))
        + summary_pb
    )
    len_bytes = struct.pack("<Q", len(event_pb))
    return (
        len_bytes
        + struct.pack("<I", masked_crc32c(len_bytes))
        + event_pb
        + struct.pack("<I", masked_crc32c(event_pb))
    )


class TfeventsBridge:
    """Air-gapped pure-stdlib TensorBoard `tfevents` TFRecord tailer & parser."""

    def __init__(
        self,
        watch_dir: Path | str,
        *,
        campaign_id: str,
        run_id: str,
        attempt: int = 1,
        context: str = "train",
        ring_buffer: DiskRingBuffer | None = None,
    ) -> None:
        self._watch_dir = Path(watch_dir)
        self._campaign_id = campaign_id
        self._run_id = run_id
        self._attempt = attempt
        self._context = context
        self._ring = ring_buffer
        self._offsets: dict[Path, int] = {}

    def poll(self) -> list[dict[str, Any]]:
        """Incrementally read completed TFRecords across `events.out.tfevents.*` files."""
        if not self._watch_dir.exists():
            return []
        emitted: list[dict[str, Any]] = []
        for tf_file in sorted(self._watch_dir.rglob("events.out.tfevents.*")):
            if not tf_file.is_file():
                continue
            emitted.extend(self._poll_file(tf_file))
        return emitted

    def _poll_file(self, path: Path) -> list[dict[str, Any]]:
        offset = self._offsets.get(path, 0)
        size = path.stat().st_size
        if size <= offset:
            return []
        with open(path, "rb") as fh:
            fh.seek(offset)
            data = fh.read()

        pos = 0
        total = len(data)
        emitted: list[dict[str, Any]] = []
        while pos + 12 <= total:
            len_bytes = data[pos : pos + 8]
            expected_len_crc = struct.unpack("<I", data[pos + 8 : pos + 12])[0]
            if masked_crc32c(len_bytes) != expected_len_crc:
                raise ValueError(
                    f"TFRecord length CRC32C mismatch in {path} at offset {offset + pos}"
                )
            rec_len = struct.unpack("<Q", len_bytes)[0]
            record_end = pos + 12 + rec_len + 4
            if record_end > total:
                break  # Incomplete record at tail; wait for next poll
            payload = data[pos + 12 : pos + 12 + rec_len]
            expected_data_crc = struct.unpack("<I", data[pos + 12 + rec_len : record_end])[0]
            if masked_crc32c(payload) != expected_data_crc:
                raise ValueError(
                    f"TFRecord data CRC32C mismatch in {path} at offset {offset + pos}"
                )
            pos = record_end

            for wall_time, step, tag, value in decode_tfevents_event_payload(payload):
                ts = (
                    datetime.fromtimestamp(wall_time, tz=timezone.utc)
                    if wall_time > 0
                    else utc_now()
                )
                ctx = "eval" if tag.startswith(("eval/", "val/")) else self._context
                row = {
                    "schema_version": SCHEMA_VERSION,
                    "record_type": "timeseries",
                    "campaign_id": self._campaign_id,
                    "run_id": self._run_id,
                    "attempt": self._attempt,
                    "step": step,
                    "timestamp": format_utc_iso(ts),
                    "wall_rel_sec": None,
                    "metric_name": tag,
                    "value": float(value),
                    "unit": None,
                    "context": ctx,
                    "source": "parser",
                    "scope": "global",
                    "entity_id": None,
                }
                emitted.append(row)
                if self._ring is not None:
                    self._ring.enqueue(row, priority=Priority.P1)

        self._offsets[path] = offset + pos
        return emitted


# ---------------------------------------------------------------------------
# 4. Hardware Energy Rollup & XID Helper (`dcgm_telemetry`)
# ---------------------------------------------------------------------------


def integrate_power_kwh(samples: Sequence[tuple[float, float]]) -> float:
    """Integrate `(timestamp_sec, power_watts)` samples into kWh via trapezoidal quadrature."""
    if len(samples) < 2:
        return 0.0
    ordered = sorted(samples, key=operator.itemgetter(0))
    joules = 0.0
    for (t0, p0), (t1, p1) in zip(ordered, ordered[1:]):
        dt = max(0.0, float(t1) - float(t0))
        joules += 0.5 * (float(p0) + float(p1)) * dt
    return joules / 3_600_000.0


def parse_nvidia_smi_csv_line(
    line: str,
    *,
    hostname: str,
    campaign_id: str,
    run_id: str,
    attempt: int = 1,
) -> list[dict[str, Any]]:
    """Parse one `nvidia-smi --query-gpu=...` CSV output line into canonical `hw.gpu.*` rows."""
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 6:
        return []
    gpu_idx = parts[0]
    entity = f"{hostname}:gpu{gpu_idx}"
    now_iso = format_utc_iso(utc_now())
    mapping = [
        ("hw.gpu.utilization_pct", float(parts[1]), "%"),
        ("hw.gpu.mem_used_bytes", float(parts[2]) * 1024.0 * 1024.0, "bytes"),
        ("hw.gpu.mem_total_bytes", float(parts[3]) * 1024.0 * 1024.0, "bytes"),
        ("hw.gpu.power_w", float(parts[4]), "W"),
        ("hw.gpu.temp_c", float(parts[5]), "C"),
    ]
    return [
        {
            "schema_version": SCHEMA_VERSION,
            "record_type": "timeseries",
            "campaign_id": campaign_id,
            "run_id": run_id,
            "attempt": attempt,
            "step": None,
            "timestamp": now_iso,
            "wall_rel_sec": None,
            "metric_name": m_name,
            "value": m_val,
            "unit": unit,
            "context": "hw",
            "source": "parser",
            "scope": "node",
            "entity_id": entity,
        }
        for m_name, m_val, unit in mapping
    ]


__all__ = [
    "FomPatternSpec",
    "FomContextSpec",
    "RegexFomCollector",
    "JsonlBridge",
    "crc32c",
    "masked_crc32c",
    "decode_tfevents_event_payload",
    "encode_tfevents_scalar_record",
    "TfeventsBridge",
    "integrate_power_kwh",
    "parse_nvidia_smi_csv_line",
]
