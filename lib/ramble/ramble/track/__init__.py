# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Ramble 2.0 Air-Gapped Multi-Modal Telemetry SDK & Ring Buffer (`ramble.track`).

Hard ADR-15 rule: importing `ramble.track` uses Python 3.10+ stdlib only.
Out-of-band external exporters live under `ramble.track.sinks` (not eagerly imported).
"""

from __future__ import annotations

from ramble.track.bridges import (
    FomContextSpec,
    FomPatternSpec,
    JsonlBridge,
    RegexFomCollector,
    TfeventsBridge,
    crc32c,
    decode_tfevents_event_payload,
    encode_tfevents_scalar_record,
    integrate_power_kwh,
    masked_crc32c,
    parse_nvidia_smi_csv_line,
)
from ramble.track.ring_buffer import (
    DiskRingBuffer,
    LoopbackOtlpReceiver,
    Priority,
    RingBufferConfig,
)
from ramble.track.sdk import (
    checkpoint_saved,
    flush,
    genai_span,
    get_recorded_spans,
    init,
    log,
    log_artifact,
    log_metric,
    log_metrics,
    log_summary,
    reset,
    should_stop,
    span,
)

__all__ = [
    # SDK
    "init",
    "reset",
    "log",
    "log_metric",
    "log_metrics",
    "log_summary",
    "log_artifact",
    "checkpoint_saved",
    "span",
    "genai_span",
    "get_recorded_spans",
    "should_stop",
    "flush",
    # Ring buffer & OTLP loopback
    "Priority",
    "RingBufferConfig",
    "DiskRingBuffer",
    "LoopbackOtlpReceiver",
    # Zero-code bridges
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
