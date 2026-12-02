# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""`EnvironmentLayer` Protocol and reusable ABC base (`ramble.env.layers.base`)."""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from ramble.env.context import LayerContext
from ramble.env.types import (
    NAMESPACE_ALLOWED_KEYS,
    LayerLockArtifact,
    LayerNamespace,
    LayerRole,
    ValidationDiagnostic,
)
from ramble.ir import LayerIR, LayerKind
from ramble.ir.canonical import canonical_json_bytes


def spec_seq(spec_map: Mapping[str, Any], key: str) -> tuple[Any, ...]:
    """Safely extract a list/tuple value from a typed `JSONValue` spec mapping."""
    val = spec_map.get(key)
    if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
        return tuple(val)
    return ()


def utc_now_iso() -> str:
    """Return ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat()


def canonical_layer_digest(domain_tag: str, payload: Mapping[str, Any]) -> str:
    """Compute a deterministic RFC 8785 canonical `sha256:<64-hex>` layer lock digest."""
    h = hashlib.sha256()
    h.update(f"ramble:layer:{domain_tag}:v2\n".encode("ascii"))
    h.update(canonical_json_bytes(payload))
    return f"sha256:{h.hexdigest()}"


def sha256_file(path: Path) -> str:
    """Compute streaming `sha256:<64-hex>` of a file on disk."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return f"sha256:{h.hexdigest()}"


def validate_namespace_keys(spec: LayerIR) -> list[ValidationDiagnostic]:
    """Validate that all keys in `spec.spec` belong to its explicit namespace."""
    allowed = NAMESPACE_ALLOWED_KEYS.get(spec.namespace)
    if allowed is None:
        return [
            ValidationDiagnostic(
                severity="error",
                layer_name=spec.name,
                code="E_UNKNOWN_NAMESPACE",
                message=f"Unsupported spec namespace {spec.namespace!r} for layer {spec.name!r}.",
                remediation=(f"Use one of: {', '.join(sorted(NAMESPACE_ALLOWED_KEYS.keys()))}."),
            )
        ]
    return [
        ValidationDiagnostic(
            severity="error",
            layer_name=spec.name,
            code="E_UNKNOWN_SPEC_KEY",
            message=(
                f"Unknown key {key!r} in namespace {spec.namespace!r} " f"for layer {spec.name!r}."
            ),
            remediation=(f"Allowed keys for {spec.namespace!r}: {', '.join(sorted(allowed))}."),
        )
        for key in sorted(spec.spec.keys())
        if key not in allowed
    ]


@runtime_checkable
class EnvironmentLayer(Protocol):
    """Plugin protocol for a single layer in the nested environment stack (`ramble.env_layers`)."""

    layer_kind: LayerKind
    namespace: LayerNamespace
    allowed_roles: frozenset[LayerRole]

    def validate_spec(
        self,
        spec: LayerIR,
        parent_ctx: LayerContext | None,
    ) -> list[ValidationDiagnostic]:
        """Validate namespace config (`spec.spec`) and outer-layer prerequisites."""
        ...

    def resolve_lock(
        self,
        spec: LayerIR,
        parent_ctx: LayerContext,
        workdir: Path,
    ) -> tuple[LayerLockArtifact, LayerContext]:
        """Resolve exact versions/digests into `workdir` without mutating shared roots."""
        ...

    def materialize(
        self,
        spec: LayerIR,
        lock: LayerLockArtifact,
        parent_ctx: LayerContext,
        target_dir: Path,
        *,
        mode: Literal["eager", "lazy"] = "eager",
    ) -> LayerContext:
        """Build/install/stage environment artifacts into `target_dir` keyed by `env_hash`."""
        ...

    def fingerprint(
        self,
        spec: LayerIR,
        lock: LayerLockArtifact,
        parent_fingerprint: str | None,
    ) -> str:
        """Return deterministic canonical sha256 digest (`sha256:<hex>`) for this layer."""
        ...

    def contribute_to_plan(
        self,
        lock: LayerLockArtifact,
        runtime_ctx: LayerContext,
        plan_builder: Any,
    ) -> None:
        """Contribute mounts, env_vars, container specs, launcher flags, and rank wrappers."""
        ...


class BaseEnvironmentLayer(ABC):
    """Abstract base implementing common validation, fingerprinting, and plan contribution."""

    layer_kind: LayerKind
    namespace: LayerNamespace
    allowed_roles: frozenset[LayerRole]

    def validate_spec(
        self,
        spec: LayerIR,
        parent_ctx: LayerContext | None,
    ) -> list[ValidationDiagnostic]:
        diagnostics = validate_namespace_keys(spec)
        if spec.kind != self.layer_kind:
            diagnostics.append(
                ValidationDiagnostic(
                    severity="error",
                    layer_name=spec.name,
                    code="E_LAYER_KIND_MISMATCH",
                    message=(
                        f"Layer {spec.name!r} has kind={spec.kind.value!r}, "
                        f"expected {self.layer_kind.value!r}."
                    ),
                )
            )
        if spec.namespace != self.namespace and self.namespace != "custom":
            diagnostics.append(
                ValidationDiagnostic(
                    severity="error",
                    layer_name=spec.name,
                    code="E_LAYER_NAMESPACE_MISMATCH",
                    message=(
                        f"Layer {spec.name!r} has namespace={spec.namespace!r}, "
                        f"expected {self.namespace!r}."
                    ),
                )
            )
        return diagnostics

    @abstractmethod
    def resolve_lock(
        self,
        spec: LayerIR,
        parent_ctx: LayerContext,
        workdir: Path,
    ) -> tuple[LayerLockArtifact, LayerContext]:
        raise NotImplementedError

    @abstractmethod
    def materialize(
        self,
        spec: LayerIR,
        lock: LayerLockArtifact,
        parent_ctx: LayerContext,
        target_dir: Path,
        *,
        mode: Literal["eager", "lazy"] = "eager",
    ) -> LayerContext:
        raise NotImplementedError

    def fingerprint(
        self,
        spec: LayerIR,
        lock: LayerLockArtifact,
        parent_fingerprint: str | None,
    ) -> str:
        """Return canonical digest chaining optional parent fingerprint with lock digest."""
        if parent_fingerprint is None:
            return lock.digest
        return canonical_layer_digest(
            self.layer_kind.value,
            {
                "layer_name": spec.name,
                "layer_kind": spec.kind.value,
                "lock_digest": lock.digest,
                "parent_fingerprint": parent_fingerprint,
            },
        )

    def contribute_to_plan(
        self,
        lock: LayerLockArtifact,
        runtime_ctx: LayerContext,
        plan_builder: Any,
    ) -> None:
        """Default contribution: register layer-owned runtime mounts, env vars, and flags."""
        for m in runtime_ctx.mounts:
            if m.owner_layer == lock.layer_name and m.stage in ("runtime", "both"):
                plan_builder.add_mount(m)
        for e in runtime_ctx.env_vars:
            if e.owner_layer == lock.layer_name and e.stage in ("runtime", "both"):
                plan_builder.add_env(e)
        for f in runtime_ctx.launcher_flags:
            if f.owner_layer == lock.layer_name:
                plan_builder.add_launcher_flag(f)
