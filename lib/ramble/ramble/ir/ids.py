# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Pure-stdlib time-ordered identifier generators and regex patterns for Ramble 2.0 IR.

Hard ADR-15 rule: stdlib-only imports. Zero third-party dependencies.
"""

from __future__ import annotations

import hashlib
import os
import re
import time
import uuid

# RFC 9562 UUIDv7 (lowercase canonical) OR Crockford Base32 26-char ULID (uppercase canonical)
UUIDV7_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-7[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$")
ULID_RE = re.compile(r"^[0-7][0-9A-HJKMNP-TV-Z]{25}$")
CAMPAIGN_ID_RE = re.compile(
    r"^(?:[0-9a-f]{8}-[0-9a-f]{4}-7[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}"
    r"|[0-7][0-9A-HJKMNP-TV-Z]{25})$"
)
RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{1,127}$")
ENV_HASH_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
SEMVER_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)(?:-[0-9A-Za-z.-]+)?$")

# Fixed DNS-derived namespace for deterministic static run_id derivation
RAMBLE_RUN_NAMESPACE = uuid.UUID("6f9d6b2e-9a4b-5e1a-9f88-20a8c7e1f402")

_CROCKFORD_ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
_SLUG_INVALID_RE = re.compile(r"[^A-Za-z0-9._-]+")
_MULTI_UNDERSCORE_RE = re.compile(r"_+")
_MAX_RUN_ID_LEN = 120  # Safely within RUN_ID_RE's 128-character limit
_MAX_DYNAMIC_NAME_LEN = 80


def _sanitize_run_slug(raw: str | None, *, fallback: str) -> str:
    """Normalize an arbitrary name/FQN into a filesystem-safe `[A-Za-z0-9._-]` slug."""
    if not raw:
        return fallback
    slug = _SLUG_INVALID_RE.sub("_", str(raw))
    slug = _MULTI_UNDERSCORE_RE.sub("_", slug).strip("._-")
    if not slug:
        return fallback
    if not slug[0].isalnum():
        slug = f"{fallback}_{slug}"
    return slug


def _truncate_run_slug(slug: str, *, fallback: str, max_len: int) -> str:
    """Truncate a sanitized slug cleanly without leaving trailing separators."""
    if len(slug) <= max_len:
        return slug
    trimmed = slug[:max_len].rstrip("._-")
    if not trimmed or not trimmed[0].isalnum():
        return fallback[:max_len]
    return trimmed


def _encode_crockford(value: int, length: int) -> str:
    chars = ["0"] * length
    for idx in range(length - 1, -1, -1):
        chars[idx] = _CROCKFORD_ALPHABET[value & 0x1F]
        value >>= 5
    return "".join(chars)


def generate_uuidv7(timestamp_ms: int | None = None) -> str:
    """Pure-stdlib RFC 9562 UUIDv7 generator (compatible with Python 3.10+)."""
    ts_ms = int(time.time_ns() // 1_000_000) if timestamp_ms is None else timestamp_ms
    if ts_ms < 0 or ts_ms >= (1 << 48):
        raise ValueError(f"UUIDv7 timestamp_ms out of 48-bit range: {ts_ms}")
    rand_bytes = os.urandom(10)
    rand_a = int.from_bytes(rand_bytes[0:2], "big") & 0x0FFF
    rand_b = int.from_bytes(rand_bytes[2:10], "big") & 0x3FFFFFFFFFFFFFFF
    val = (ts_ms << 80) | (0x7 << 76) | (rand_a << 64) | (0x2 << 62) | rand_b
    return str(uuid.UUID(int=val))


def generate_ulid(timestamp_ms: int | None = None) -> str:
    """Pure-stdlib Crockford Base32 26-character ULID generator."""
    ts_ms = int(time.time_ns() // 1_000_000) if timestamp_ms is None else timestamp_ms
    if ts_ms < 0 or ts_ms >= (1 << 48):
        raise ValueError(f"ULID timestamp_ms out of 48-bit range: {ts_ms}")
    rand_int = int.from_bytes(os.urandom(10), "big")
    return _encode_crockford(ts_ms, 10) + _encode_crockford(rand_int, 16)


def derive_static_run_id(campaign_id: str, experiment_fqn: str, repeat_index: int = 0) -> str:
    """Deterministic, human-readable logical run_id for static matrix/DAG experiments.

    Format: `<slug>[-r<repeat_index>]-<short8>` (strictly <= 120 chars, matching `RUN_ID_RE`).
    Remains invariant across retries (attempt=1, 2, ...) and re-materializations while
    staying unique across campaigns and long/sanitized FQNs via an 8-hex SHA-256 suffix.
    """
    payload = f"{campaign_id}:{experiment_fqn}:{repeat_index}".encode("utf-8")
    short8 = hashlib.sha256(payload).hexdigest()[:8]

    full_slug = _sanitize_run_slug(experiment_fqn, fallback="exp")
    max_without_repeat = _MAX_RUN_ID_LEN - 9  # reserve "-" + 8 hex chars
    if repeat_index > 0 and not (
        full_slug.endswith(f".{repeat_index}") and len(full_slug) <= max_without_repeat
    ):
        repeat_suffix = f"-r{repeat_index}"
    else:
        repeat_suffix = ""

    max_slug_len = max(1, _MAX_RUN_ID_LEN - len(repeat_suffix) - 9)
    slug = _truncate_run_slug(full_slug, fallback="exp", max_len=max_slug_len)
    return f"{slug}{repeat_suffix}-{short8}"


def generate_dynamic_run_id(
    name: str | None = None,
    *,
    trial_index: int | None = None,
) -> str:
    """Human-readable logical run_id for dynamically spawned policy/SDK trials.

    Format: `<slug>[-t<04d>]-<short8>` (all arguments optional for backward compatibility).
    Derives `<short8>` by hashing a fresh RFC 9562 UUIDv7 (mixing timestamp + CSPRNG bits)
    so concurrent dynamic runs never collide while staying concise and filesystem-safe.
    """
    if trial_index is not None and trial_index < 0:
        raise ValueError(f"trial_index must be >= 0, got {trial_index}")

    trial_suffix = f"-t{trial_index:04d}" if trial_index is not None else ""
    max_slug_len = min(_MAX_DYNAMIC_NAME_LEN, max(1, _MAX_RUN_ID_LEN - len(trial_suffix) - 9))
    slug = _truncate_run_slug(
        _sanitize_run_slug(name, fallback="run"),
        fallback="run",
        max_len=max_slug_len,
    )
    short8 = hashlib.sha256(generate_uuidv7().encode("utf-8")).hexdigest()[:8]
    return f"{slug}{trial_suffix}-{short8}"
