# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""`EnvironmentStack` orchestrator: validate, resolve_lock, materialize, fingerprint (ADR-08)."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

from ramble.env.compat.rules import CompatibilityRule, default_compat_rules
from ramble.env.context import LayerContext, project_runtime_context
from ramble.env.errors import EnvironmentMaterializationError, EnvironmentValidationError
from ramble.env.layers import BUILTIN_LAYERS_BY_KIND
from ramble.env.layers.base import EnvironmentLayer, utc_now_iso
from ramble.env.types import (
    LAYER_KIND_ROLE,
    EnvVarOp,
    LayerLockArtifact,
    LayerRole,
    MountSpec,
    ResolvedEnvStack,
    ValidationDiagnostic,
)
from ramble.ir import (
    ArtifactRefIR,
    ArtifactRole,
    EnvironmentStackIR,
    LayerIR,
    LayerKind,
    MountSpecIR,
    StorageMode,
    SystemProfileIR,
)
from ramble.ir.canonical import compute_env_hash

_EPHEMERAL_MOUNT_PREFIXES = (
    "/tmp",
    "$SLURM_TMPDIR",
    "${SLURM_TMPDIR}",
    "$TMPDIR",
    "${TMPDIR}",
    "/ramble_scratch",
)


def _is_ephemeral_mount_spec(mount: MountSpec) -> bool:
    return mount.kind == "tmpfs" or mount.target.startswith(_EPHEMERAL_MOUNT_PREFIXES)


def _project_layer_env_vars(env_ops: Sequence[EnvVarOp], layer_name: str) -> dict[str, str]:
    """Project runtime-relevant `EnvVarOp`s for `layer_name` into a redacted `str -> str` map."""
    projected: dict[str, str] = {}
    for op in env_ops:
        if op.owner_layer != layer_name or op.stage not in ("runtime", "both"):
            continue
        if op.op == "unset":
            projected.pop(op.name, None)
            continue
        val = "<REDACTED>" if op.sensitive else op.value
        if op.op == "prepend_path" and op.name in projected:
            projected[op.name] = f"{val}{op.separator}{projected[op.name]}"
        elif op.op == "append_path" and op.name in projected:
            projected[op.name] = f"{projected[op.name]}{op.separator}{val}"
        elif op.op == "set_default" and op.name in projected:
            continue
        else:
            projected[op.name] = val
    return projected


def _build_locked_stack_ir(
    base_stack_ir: EnvironmentStackIR,
    locks: tuple[LayerLockArtifact, ...],
    applied_rules: tuple[str, ...],
    runtime_ctx: LayerContext,
) -> EnvironmentStackIR:
    """Build updated locked `EnvironmentStackIR` from per-layer locks and runtime context."""
    lock_by_name = {lk.layer_name: lk for lk in locks}
    updated_layers: list[LayerIR] = []

    for layer_ir in base_stack_ir.layers:
        lk = lock_by_name[layer_ir.name]
        # Project non-ephemeral runtime mounts owned by this layer
        layer_mounts: list[MountSpecIR] = list(layer_ir.mounts)
        seen_mounts = {(m.source, m.target, m.read_only, m.kind) for m in layer_mounts}
        for m in runtime_ctx.mounts:
            if (
                m.owner_layer == layer_ir.name
                and m.stage in ("runtime", "both")
                and not _is_ephemeral_mount_spec(m)
            ):
                m_ir = m.to_ir()
                key = (m_ir.source, m_ir.target, m_ir.read_only, m_ir.kind)
                if key not in seen_mounts:
                    seen_mounts.add(key)
                    layer_mounts.append(m_ir)

        # Merge pre-existing LayerIR.env_vars with projected redacted runtime env ops
        merged_env = dict(layer_ir.env_vars)
        merged_env.update(_project_layer_env_vars(runtime_ctx.env_vars, layer_ir.name))

        # Project launcher flags owned by this layer
        merged_flags = list(layer_ir.launcher_flags)
        for fl in runtime_ctx.launcher_flags:
            if fl.owner_layer == layer_ir.name:
                rendered = fl.render_str()
                if rendered not in merged_flags:
                    merged_flags.append(rendered)

        tc_dict = dict(layer_ir.toolchain_paths)
        if layer_ir.order_index == 0:
            tc_dict.update(runtime_ctx.toolchain_paths.to_ir_dict())

        updated_layers.append(
            LayerIR(
                name=layer_ir.name,
                kind=layer_ir.kind,
                namespace=layer_ir.namespace,
                order_index=layer_ir.order_index,
                spec=layer_ir.spec,
                mounts=tuple(layer_mounts),
                env_vars=merged_env,
                launcher_flags=tuple(merged_flags),
                toolchain_paths=tc_dict,
                lock_digest=lk.digest,
                lock_artifact_id=lk.lock_artifact_id,
            )
        )

    return EnvironmentStackIR(
        stack_id=base_stack_ir.stack_id,
        layers=tuple(updated_layers),
        env_hash=base_stack_ir.env_hash,
        target_arch=runtime_ctx.target_arch,
        target_os=runtime_ctx.target_os,
        locked=True,
        preset=base_stack_ir.preset,
        pairwise_rules=applied_rules,
        lock_artifacts=base_stack_ir.lock_artifacts,
        schema_version=base_stack_ir.schema_version,
        extensions=base_stack_ir.extensions,
    )


class EnvironmentStack:
    """Composes ordered EnvironmentLayers + CompatibilityRules into a locked, hashable stack."""

    def __init__(
        self,
        stack_ir: EnvironmentStackIR,
        layers: Sequence[EnvironmentLayer],
        compat_rules: Sequence[CompatibilityRule] | None = None,
        system_profile: SystemProfileIR | None = None,
    ) -> None:
        if len(stack_ir.layers) != len(layers):
            raise EnvironmentValidationError(
                f"Layer count mismatch: EnvironmentStackIR has {len(stack_ir.layers)} layers, "
                f"got {len(layers)} layer implementations."
            )
        self.stack_ir = stack_ir
        self.layers = tuple(layers)
        resolved_rules = default_compat_rules() if compat_rules is None else compat_rules
        self.compat_rules = tuple(sorted(resolved_rules, key=lambda r: (r.priority, r.rule_id)))
        self.system_profile = system_profile or SystemProfileIR(
            name="local",
            workflow_manager="local",
        )

    @classmethod
    def from_ir(
        cls,
        stack_ir: EnvironmentStackIR,
        system_profile: SystemProfileIR | None = None,
        *,
        layer_overrides: Mapping[LayerKind, EnvironmentLayer] | None = None,
        compat_rules: Sequence[CompatibilityRule] | None = None,
    ) -> EnvironmentStack:
        """Instantiate an `EnvironmentStack` from canonical `EnvironmentStackIR`."""
        overrides = dict(layer_overrides or {})
        resolved_layers: list[EnvironmentLayer] = []
        for layer_ir in stack_ir.layers:
            if layer_ir.kind in overrides:
                resolved_layers.append(overrides[layer_ir.kind])
                continue
            layer_cls = BUILTIN_LAYERS_BY_KIND.get(layer_ir.kind)
            if layer_cls is None:
                raise EnvironmentValidationError(
                    f"No EnvironmentLayer registered for LayerKind {layer_ir.kind.value!r}."
                )
            resolved_layers.append(layer_cls())
        return cls(
            stack_ir=stack_ir,
            layers=resolved_layers,
            compat_rules=compat_rules,
            system_profile=system_profile,
        )

    def validate(self) -> list[ValidationDiagnostic]:
        """Validate role ordering (`BASE -> FABRIC? -> OVERLAY*`) and every layer spec."""
        diagnostics: list[ValidationDiagnostic] = []
        if not self.stack_ir.layers:
            diagnostics.append(
                ValidationDiagnostic(
                    severity="error",
                    layer_name="<stack>",
                    code="E_EMPTY_STACK",
                    message="EnvironmentStack must contain at least one BASE layer.",
                )
            )
            return diagnostics

        role_rank = {LayerRole.BASE: 0, LayerRole.FABRIC: 1, LayerRole.OVERLAY: 2}
        max_seen_rank = -1
        base_count = 0
        seen_names: set[str] = set()

        base_ctx = LayerContext(
            target_arch=self.system_profile.hardware.arch or self.stack_ir.target_arch,
            target_os=self.system_profile.hardware.os_family or self.stack_ir.target_os,
            air_gapped=self.system_profile.air_gapped,
        )

        for idx, (layer_ir, layer_impl) in enumerate(zip(self.stack_ir.layers, self.layers)):
            if layer_ir.name in seen_names:
                diagnostics.append(
                    ValidationDiagnostic(
                        severity="error",
                        layer_name=layer_ir.name,
                        code="E_DUPLICATE_LAYER_NAME",
                        message=f"Duplicate layer name {layer_ir.name!r} in EnvironmentStack.",
                    )
                )
            seen_names.add(layer_ir.name)

            role = LAYER_KIND_ROLE.get(layer_ir.kind, LayerRole.OVERLAY)
            if role not in layer_impl.allowed_roles:
                diagnostics.append(
                    ValidationDiagnostic(
                        severity="error",
                        layer_name=layer_ir.name,
                        code="E_ROLE_DISALLOWED",
                        message=(
                            f"Layer {layer_ir.name!r} (kind={layer_ir.kind.value}) cannot act as "
                            f"role {role.value!r}."
                        ),
                    )
                )
            if idx == 0 and role != LayerRole.BASE:
                diagnostics.append(
                    ValidationDiagnostic(
                        severity="error",
                        layer_name=layer_ir.name,
                        code="E_BASE_LAYER_REQUIRED_FIRST",
                        message=(
                            f"Layer at order_index 0 must be a BASE layer, got {layer_ir.name!r} "
                            f"({role.value})."
                        ),
                    )
                )
            if role == LayerRole.BASE:
                base_count += 1
                if base_count > 1:
                    diagnostics.append(
                        ValidationDiagnostic(
                            severity="error",
                            layer_name=layer_ir.name,
                            code="E_MULTIPLE_BASE_LAYERS",
                            message=(
                                f"At most one BASE layer is permitted; found extra BASE layer "
                                f"{layer_ir.name!r}."
                            ),
                        )
                    )
            cur_rank = role_rank[role]
            if cur_rank < max_seen_rank:
                diagnostics.append(
                    ValidationDiagnostic(
                        severity="error",
                        layer_name=layer_ir.name,
                        code="E_INVALID_LAYER_ORDER",
                        message=(
                            f"Layer {layer_ir.name!r} (role={role.value}) violates "
                            "BASE -> FABRIC -> OVERLAY ordering."
                        ),
                    )
                )
            max_seen_rank = max(max_seen_rank, cur_rank)

            diagnostics.extend(layer_impl.validate_spec(layer_ir, base_ctx if idx == 0 else None))

        return diagnostics

    def resolve_lock(self, workdir: Path) -> ResolvedEnvStack:
        """Resolve layers strictly outer -> inner, applying pairwise CompatibilityRules."""
        diagnostics = self.validate()
        errors = [d for d in diagnostics if d.severity == "error"]
        if errors:
            raise EnvironmentValidationError(
                "EnvironmentStack validation failed: " + "; ".join(e.message for e in errors)
            )

        workdir = Path(workdir)
        workdir.mkdir(parents=True, exist_ok=True)

        ctx = LayerContext(
            target_arch=self.system_profile.hardware.arch or self.stack_ir.target_arch,
            target_os=self.system_profile.hardware.os_family or self.stack_ir.target_os,
            air_gapped=self.system_profile.air_gapped,
        )
        locks: list[LayerLockArtifact] = []
        applied_rules: list[str] = []
        prior_specs: list[LayerIR] = []

        for layer_ir, layer_impl in zip(self.stack_ir.layers, self.layers):
            for prev_spec in prior_specs:
                for rule in self.compat_rules:
                    if rule.matches(prev_spec, layer_ir, ctx, self.system_profile):
                        ctx = rule.apply_pre_resolve(prev_spec, layer_ir, ctx, self.system_profile)
                        applied_rules.append(rule.rule_id)

            lock, ctx = layer_impl.resolve_lock(layer_ir, ctx, workdir / layer_ir.name)
            locks.append(lock)
            prior_specs.append(layer_ir)

        dedup_rules = tuple(dict.fromkeys(applied_rules))
        runtime_ctx = project_runtime_context(ctx)
        prelim_stack_ir = _build_locked_stack_ir(
            self.stack_ir,
            tuple(locks),
            dedup_rules,
            runtime_ctx,
        )
        env_hash = self.fingerprint(prelim_stack_ir)
        locked_stack_ir = replace(prelim_stack_ir, env_hash=env_hash, locked=True)

        return ResolvedEnvStack(
            stack_ir=locked_stack_ir,
            locks=tuple(locks),
            applied_rules=dedup_rules,
            env_hash=env_hash,
            build_context=ctx,
            runtime_context=runtime_ctx,
        )

    def materialize(
        self,
        resolved: ResolvedEnvStack,
        env_store_root: Path,
        *,
        mode: Literal["eager", "lazy"] = "eager",
    ) -> LayerContext:
        """Materialize stack into `<env_store_root>/<env_hash_hex[:16]>` with atomic ready-marker.

        Subsequent calls with the same `env_hash` hit the verified cache directly.
        """
        hex_part = resolved.env_hash.split(":", 1)[-1]
        env_dir = Path(env_store_root) / hex_part[:16]
        ready_marker = env_dir / ".ramble_env_ready.json"

        if ready_marker.is_file():
            try:
                marker_data = json.loads(ready_marker.read_text(encoding="utf-8"))
                if marker_data.get("env_hash") == resolved.env_hash:
                    return resolved.runtime_context
            except (OSError, ValueError):
                pass

        env_dir.mkdir(parents=True, exist_ok=True)
        ctx: LayerContext = resolved.build_context
        for layer_ir, layer_impl, lock in zip(
            resolved.stack_ir.layers, self.layers, resolved.locks
        ):
            try:
                ctx = layer_impl.materialize(
                    layer_ir,
                    lock,
                    ctx,
                    env_dir / layer_ir.name,
                    mode=mode,
                )
            except Exception as exc:
                raise EnvironmentMaterializationError(
                    f"Failed to materialize layer {layer_ir.name!r}: {exc}"
                ) from exc

        # Atomic temp + fsync + os.replace ready-marker commit
        marker_payload = json.dumps(
            {
                "schema_version": resolved.stack_ir.schema_version,
                "env_hash": resolved.env_hash,
                "mode": mode,
                "applied_rules": list(resolved.applied_rules),
                "materialized_at": utc_now_iso(),
            },
            sort_keys=True,
            indent=2,
        )
        fd, tmp_name = tempfile.mkstemp(dir=str(env_dir), prefix=".tmp_ready_")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(marker_payload)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, ready_marker)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

        return project_runtime_context(ctx)

    def export_lock_bundle(
        self,
        resolved: ResolvedEnvStack,
        cas_root: Path,
    ) -> tuple[ArtifactRefIR, ...]:
        """Write raw per-layer lockfiles into CAS as `ArtifactRefIR(role=LOCKFILE, cas)`."""
        cas_dir = Path(cas_root) / "objects" / "sha256"
        cas_dir.mkdir(parents=True, exist_ok=True)
        refs: list[ArtifactRefIR] = []

        for lock in resolved.locks:
            raw_bytes = (
                lock.raw_content
                if lock.raw_content is not None
                else json.dumps(dict(lock.canonical_payload), sort_keys=True, indent=2)
            ).encode("utf-8")
            content_hex = hashlib.sha256(raw_bytes).hexdigest()
            obj_dir = cas_dir / content_hex[:2]
            obj_dir.mkdir(parents=True, exist_ok=True)
            obj_path = obj_dir / content_hex
            if not obj_path.exists():
                fd, tmp_name = tempfile.mkstemp(dir=str(obj_dir), prefix=".tmp_cas_")
                try:
                    with os.fdopen(fd, "wb") as fh:
                        fh.write(raw_bytes)
                        fh.flush()
                        os.fsync(fh.fileno())
                    os.replace(tmp_name, obj_path)
                except Exception:
                    if os.path.exists(tmp_name):
                        os.unlink(tmp_name)
                    raise

            refs.append(
                ArtifactRefIR(
                    artifact_id=f"lock:{lock.layer_name}:{content_hex[:16]}",
                    role=ArtifactRole.LOCKFILE,
                    storage_mode=StorageMode.CAS,
                    uri=f"cas://sha256/{content_hex}",
                    sha256_or_fingerprint=f"sha256:{content_hex}",
                    size_bytes=len(raw_bytes),
                    media_type="application/json",
                    metadata={
                        "layer_name": lock.layer_name,
                        "layer_kind": lock.layer_kind.value,
                        "lock_format": lock.lock_format,
                        "filename": lock.raw_filename or f"{lock.layer_name}.lock",
                    },
                )
            )
        return tuple(refs)

    def contribute_to_plan(
        self,
        resolved: ResolvedEnvStack,
        plan_builder: Any,
    ) -> None:
        """Apply all layer contributions to an `ExecutionPlanBuilder`."""
        for layer_impl, lock in zip(self.layers, resolved.locks):
            layer_impl.contribute_to_plan(lock, resolved.runtime_context, plan_builder)

    def fingerprint(self, stack_ir: EnvironmentStackIR) -> str:
        """Delegate strictly to RFC 001's canonical `ramble.ir.canonical.compute_env_hash`."""
        return compute_env_hash(stack_ir)
