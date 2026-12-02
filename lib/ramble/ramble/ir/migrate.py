# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""SemVer schema evolution and major-version upcaster registry for Ramble 2.0 IR.

Hard ADR-15 rule: stdlib-only imports. Zero third-party dependencies.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping
from typing import Any

from ramble.ir.ids import SEMVER_RE
from ramble.ir.types import IR_SCHEMA_VERSION

UpcasterFn = Callable[[dict[str, Any]], dict[str, Any]]

#: Registry mapping (from_major, to_major) -> pure-Python dict upcaster function.
UPCASTERS: dict[tuple[int, int], UpcasterFn] = {}


class IRMigrationError(ValueError):
    """Raised when an IR document cannot be migrated to the target schema version."""


def parse_semver(version: str) -> tuple[int, int, int, str | None]:
    """Parse a SemVer string into (major, minor, patch, prerelease)."""
    if not isinstance(version, str) or not SEMVER_RE.match(version):
        raise IRMigrationError(f"Invalid SemVer schema_version: {version!r}")
    core, _, prerelease = version.partition("-")
    major_s, minor_s, patch_s = core.split(".")
    return (int(major_s), int(minor_s), int(patch_s), prerelease or None)


def register_upcaster(from_major: int, to_major: int, fn: UpcasterFn) -> None:
    """Register a major-version upcaster (from_major -> to_major)."""
    if to_major != from_major + 1:
        raise ValueError(
            f"Upcasters must increment major version by 1, got ({from_major}, {to_major})"
        )
    UPCASTERS[(from_major, to_major)] = fn


def migrate_ir_dict(
    data: Mapping[str, Any],
    *,
    target_version: str = IR_SCHEMA_VERSION,
) -> tuple[dict[str, Any], list[str]]:
    """Migrate a raw IR dict to target_version using registered major upcasters.

    Returns `(migrated_dict, audit_log)` without mutating the caller's mapping.
    """
    if not isinstance(data, Mapping):
        raise IRMigrationError(f"Expected mapping, got {type(data).__name__}")
    raw_version = data.get("schema_version")
    if not isinstance(raw_version, str):
        raise IRMigrationError("IR payload is missing string 'schema_version'")

    src_major, src_minor, src_patch, _ = parse_semver(raw_version)
    dst_major, dst_minor, dst_patch, _ = parse_semver(target_version)

    if src_major > dst_major:
        raise IRMigrationError(
            f"Cannot downgrade IR schema major version from {raw_version} to {target_version}"
        )

    current: dict[str, Any] = copy.deepcopy(dict(data))
    audit_log: list[str] = []

    if src_major == dst_major:
        if (src_minor, src_patch) != (dst_minor, dst_patch):
            audit_log.append(f"compat_read:{raw_version}->{target_version}")
        return current, audit_log

    cur_major = src_major
    while cur_major < dst_major:
        key = (cur_major, cur_major + 1)
        upcaster = UPCASTERS.get(key)
        if upcaster is None:
            raise IRMigrationError(
                f"No upcaster registered for major transition {cur_major} -> {cur_major + 1}"
            )
        current = upcaster(current)
        next_major = cur_major + 1
        current["schema_version"] = (
            target_version if next_major == dst_major else f"{next_major}.0.0"
        )
        audit_log.append(f"upcast:{cur_major}->{next_major}")
        cur_major = next_major

    return current, audit_log
