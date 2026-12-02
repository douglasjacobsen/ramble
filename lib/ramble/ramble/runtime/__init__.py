# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Ramble 2.0 compute-node micro-runtime (`ramble.runtime`, ADR-15 stdlib-only)."""

from __future__ import annotations

from .attempt_runner import (
    ALLOWED_COMPUTE_EVENTS,
    CRITICAL_FSYNC_EVENTS,
    FORBIDDEN_TERMINAL_EVENTS,
    INLINE_MAX_BYTES,
    SCHEMA_VERSION,
    AttemptEventEmitter,
    AttemptRunner,
    AttemptRunResult,
    commit_checkpoint_marker,
    flush_telemetry,
    generate_uuidv7,
    main,
    register_artifacts,
    resolve_latest_checkpoint,
    run_sidecar_otel_ring,
    wait_ready,
)
from .packager import build_runtime_pyz

__all__ = [
    "ALLOWED_COMPUTE_EVENTS",
    "CRITICAL_FSYNC_EVENTS",
    "FORBIDDEN_TERMINAL_EVENTS",
    "INLINE_MAX_BYTES",
    "SCHEMA_VERSION",
    "AttemptEventEmitter",
    "AttemptRunResult",
    "AttemptRunner",
    "build_runtime_pyz",
    "commit_checkpoint_marker",
    "flush_telemetry",
    "generate_uuidv7",
    "main",
    "register_artifacts",
    "resolve_latest_checkpoint",
    "run_sidecar_otel_ring",
    "wait_ready",
]
