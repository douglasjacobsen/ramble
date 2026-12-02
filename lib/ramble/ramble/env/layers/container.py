# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""`ContainerLayer` — Apptainer/Singularity, Enroot, Docker/Podman, Pyxis, K8s (ADR-08)."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Literal

from ramble.env.context import LayerContext
from ramble.env.errors import EnvironmentResolutionError
from ramble.env.layers.base import (
    BaseEnvironmentLayer,
    canonical_layer_digest,
    sha256_file,
    spec_seq,
    utc_now_iso,
)
from ramble.env.types import (
    EnvVarOp,
    ExecWrapper,
    LayerLockArtifact,
    LayerNamespace,
    LayerRole,
    MountSpec,
    ValidationDiagnostic,
)
from ramble.ir import LayerIR, LayerKind

_OCI_DIGEST_RE = re.compile(r"@(sha256:[0-9a-f]{64})$")
_RAW_SHA256_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_VALID_RUNTIMES = frozenset(
    {"auto", "pyxis", "enroot", "apptainer", "singularity", "docker", "podman", "k8s"}
)
_VALID_PULL_POLICIES = frozenset({"if_not_present", "always", "never"})


def _parse_mount_entry(raw: Any, owner_layer: str) -> MountSpec:
    if isinstance(raw, MountSpec):
        return raw
    if isinstance(raw, Mapping):
        return MountSpec(
            source=str(raw["source"]),
            target=str(raw["target"]),
            mode=raw.get("mode", "ro"),
            kind=raw.get("kind", "bind"),
            stage=raw.get("stage", "both"),
            owner_layer=owner_layer,
            size_limit_mb=raw.get("size_limit_mb"),
        )
    if isinstance(raw, str):
        parts = raw.split(":")
        if len(parts) == 2:
            return MountSpec(source=parts[0], target=parts[1], mode="ro", owner_layer=owner_layer)
        if len(parts) >= 3:
            mode: Literal["ro", "rw"] = "rw" if parts[2] == "rw" else "ro"
            return MountSpec(source=parts[0], target=parts[1], mode=mode, owner_layer=owner_layer)
    raise EnvironmentResolutionError(f"Invalid container mount specification: {raw!r}")


class ContainerLayer(BaseEnvironmentLayer):
    """Base layer wrapping inner build/runtime contexts inside an immutable container image."""

    layer_kind: LayerKind = LayerKind.CONTAINER
    namespace: LayerNamespace = "container"
    allowed_roles: frozenset[LayerRole] = frozenset({LayerRole.BASE})

    def __init__(
        self,
        *,
        digest_resolver: Callable[[str], str] | None = None,
    ) -> None:
        self._digest_resolver = digest_resolver

    def validate_spec(
        self,
        spec: LayerIR,
        parent_ctx: LayerContext | None,
    ) -> list[ValidationDiagnostic]:
        diagnostics = super().validate_spec(spec, parent_ctx)
        image = spec.spec.get("image")
        if not isinstance(image, str) or not image.strip():
            diagnostics.append(
                ValidationDiagnostic(
                    severity="error",
                    layer_name=spec.name,
                    code="E_CONTAINER_IMAGE_REQUIRED",
                    message=f"Container layer {spec.name!r} requires a non-empty `image`.",
                    remediation="Specify `container.image` (OCI reference or .sqsh/.sif path).",
                )
            )
        runtime = str(spec.spec.get("runtime", "auto"))
        if runtime not in _VALID_RUNTIMES:
            diagnostics.append(
                ValidationDiagnostic(
                    severity="error",
                    layer_name=spec.name,
                    code="E_CONTAINER_INVALID_RUNTIME",
                    message=f"Unsupported container runtime {runtime!r} in layer {spec.name!r}.",
                    remediation=f"Choose one of: {', '.join(sorted(_VALID_RUNTIMES))}.",
                )
            )
        pull_policy = str(spec.spec.get("pull_policy", "if_not_present"))
        if pull_policy not in _VALID_PULL_POLICIES:
            diagnostics.append(
                ValidationDiagnostic(
                    severity="error",
                    layer_name=spec.name,
                    code="E_CONTAINER_INVALID_PULL_POLICY",
                    message=f"Unsupported pull_policy {pull_policy!r} in layer {spec.name!r}.",
                )
            )
        if parent_ctx is not None and parent_ctx.air_gapped and pull_policy == "always":
            diagnostics.append(
                ValidationDiagnostic(
                    severity="error",
                    layer_name=spec.name,
                    code="E_AIRGAPPED_PULL_FORBIDDEN",
                    message=(
                        f"Container layer {spec.name!r} sets pull_policy='always' on an "
                        "air-gapped system."
                    ),
                    remediation="Set `pull_policy: never` and stage a local .sqsh/.sif image.",
                )
            )
        return diagnostics

    def _resolve_image_digest(
        self,
        image: str,
        explicit_digest: str | None,
        *,
        air_gapped: bool,
        pull_policy: str,
    ) -> tuple[str, str | None]:
        """Resolve an immutable `sha256:<64-hex>` digest and optional local sqsh/sif path."""
        local_path = Path(image)
        if local_path.is_file():
            file_digest = sha256_file(local_path)
            if explicit_digest and explicit_digest != file_digest:
                raise EnvironmentResolutionError(
                    f"Explicit digest {explicit_digest} does not match local file "
                    f"{image!r} ({file_digest})."
                )
            return file_digest, str(local_path)

        if explicit_digest:
            if not _RAW_SHA256_RE.match(explicit_digest):
                raise EnvironmentResolutionError(
                    f"Invalid explicit container digest format: {explicit_digest!r}"
                )
            return explicit_digest, None

        m = _OCI_DIGEST_RE.search(image)
        if m:
            return m.group(1), None

        if self._digest_resolver is not None:
            resolved = self._digest_resolver(image)
            if not _RAW_SHA256_RE.match(resolved):
                raise EnvironmentResolutionError(
                    f"Digest resolver returned invalid sha256 digest: {resolved!r}"
                )
            return resolved, None

        if air_gapped or pull_policy == "never":
            raise EnvironmentResolutionError(
                f"Cannot resolve mutable container tag {image!r} when air_gapped={air_gapped} "
                f"and pull_policy={pull_policy!r}: pin an immutable '@sha256:...' digest, "
                "provide `container.digest`, or reference a local .sqsh/.sif file."
            )

        # Deterministic offline tag-to-digest synthesis when no registry client is injected
        tag_hash = hashlib.sha256(f"oci-tag:{image}".encode("utf-8")).hexdigest()
        return f"sha256:{tag_hash}", None

    def resolve_lock(
        self,
        spec: LayerIR,
        parent_ctx: LayerContext,
        workdir: Path,
    ) -> tuple[LayerLockArtifact, LayerContext]:
        workdir.mkdir(parents=True, exist_ok=True)
        image = str(spec.spec.get("image") or "")
        if not image:
            raise EnvironmentResolutionError(
                f"Container layer {spec.name!r} requires a non-empty `image`."
            )
        runtime = str(spec.spec.get("runtime", "auto"))
        if runtime == "auto":
            runtime = "apptainer"

        pull_policy = (
            "never"
            if parent_ctx.air_gapped
            else str(spec.spec.get("pull_policy", "if_not_present"))
        )
        explicit_digest_raw = spec.spec.get("digest")
        explicit_digest = str(explicit_digest_raw) if explicit_digest_raw else None
        resolved_digest, local_artifact_path = self._resolve_image_digest(
            image,
            explicit_digest,
            air_gapped=parent_ctx.air_gapped,
            pull_policy=pull_policy,
        )

        # Construct immutable pinned OCI ref if image is an OCI reference
        if local_artifact_path is None:
            base_ref = image.split("@", 1)[0]
            pinned_image = f"{base_ref}@{resolved_digest}"
        else:
            pinned_image = local_artifact_path

        workdir_in_container = str(spec.spec.get("workdir") or "/workspace")
        gpu_passthrough = str(spec.spec.get("gpu_passthrough", "auto"))
        writable_tmpfs = bool(spec.spec.get("writable_tmpfs", False))
        python_bin = str(spec.spec.get("python_bin") or "/usr/bin/python3")

        raw_mounts = spec_seq(spec.spec, "mounts")
        parsed_mounts = tuple(_parse_mount_entry(m, spec.name) for m in raw_mounts)

        env_ops: list[EnvVarOp] = []
        raw_env = spec.spec.get("env_vars")
        if isinstance(raw_env, Mapping):
            for k, v in sorted(raw_env.items()):
                env_ops.append(
                    EnvVarOp(
                        name=str(k),
                        op="set",
                        value=str(v),
                        stage="both",
                        owner_layer=spec.name,
                    )
                )

        payload: dict[str, Any] = {
            "image": pinned_image,
            "image_digest": resolved_digest,
            "runtime": runtime,
            "pull_policy": pull_policy,
            "workdir": workdir_in_container,
            "writable_tmpfs": writable_tmpfs,
            "gpu_passthrough": gpu_passthrough,
            "target_arch": parent_ctx.target_arch,
            "target_os": parent_ctx.target_os,
        }
        digest = canonical_layer_digest("container", payload)
        manifest_text = json.dumps(payload, sort_keys=True, indent=2)
        (workdir / "container_manifest.json").write_text(manifest_text, encoding="utf-8")

        wrapper = ExecWrapper(
            wrapper_id=f"container_exec:{spec.name}",
            owner_layer=spec.name,
            kind="container_exec",
            stage="both",
            metadata={
                "runtime": runtime,
                "image": local_artifact_path or pinned_image,
                "digest": resolved_digest,
                "workdir": workdir_in_container,
                "writable_tmpfs": writable_tmpfs,
                "gpu_passthrough": gpu_passthrough,
            },
        )

        lock = LayerLockArtifact(
            layer_name=spec.name,
            layer_kind=self.layer_kind,
            namespace=self.namespace,
            digest=digest,
            lock_format="oci-digest",
            canonical_payload=payload,
            captured_at=utc_now_iso(),
            raw_content=manifest_text,
            raw_filename="container_manifest.json",
        )
        next_ctx = parent_ctx.derive(
            add_mounts=parsed_mounts,
            add_env_vars=env_ops,
            toolchain_updates={"python_bin": python_bin},
            add_wrappers=(wrapper,),
            update_metadata={
                "container_runtime": runtime,
                "container_image": pinned_image,
                "container_digest": resolved_digest,
                "container_sqsh_or_sif": local_artifact_path,
                "container_workdir": workdir_in_container,
                "container_writable_tmpfs": writable_tmpfs,
                "container_gpu_passthrough": gpu_passthrough,
            },
        )
        return lock, next_ctx

    def materialize(
        self,
        spec: LayerIR,
        lock: LayerLockArtifact,
        parent_ctx: LayerContext,
        target_dir: Path,
        *,
        mode: Literal["eager", "lazy"] = "eager",
    ) -> LayerContext:
        target_dir.mkdir(parents=True, exist_ok=True)
        (target_dir / "container_manifest.json").write_text(
            lock.raw_content or json.dumps(dict(lock.canonical_payload), sort_keys=True, indent=2),
            encoding="utf-8",
        )
        return parent_ctx

    def contribute_to_plan(
        self,
        lock: LayerLockArtifact,
        runtime_ctx: LayerContext,
        plan_builder: Any,
    ) -> None:
        super().contribute_to_plan(lock, runtime_ctx, plan_builder)
        from ramble.execution.plan import ContainerRuntimeSpec

        runtime = str(runtime_ctx.metadata.get("container_runtime") or "apptainer")
        if runtime == "docker":
            runtime = "podman"
        if runtime not in ("pyxis", "enroot", "apptainer", "singularity", "podman", "k8s"):
            runtime = "apptainer"
        image = str(runtime_ctx.metadata.get("container_image") or "")
        digest = str(runtime_ctx.metadata.get("container_digest") or lock.digest)
        sqsh_or_sif = runtime_ctx.metadata.get("container_sqsh_or_sif")
        workdir = str(runtime_ctx.metadata.get("container_workdir") or "/workspace")
        writable_tmpfs = bool(runtime_ctx.metadata.get("container_writable_tmpfs", False))
        gpu_pt = str(runtime_ctx.metadata.get("container_gpu_passthrough") or "auto")
        if gpu_pt not in ("auto", "nv", "rocm", "none"):
            gpu_pt = "auto"

        runtime_mounts = tuple(m for m in runtime_ctx.mounts if m.stage in ("runtime", "both"))
        container_spec = ContainerRuntimeSpec(
            image=image,
            digest=digest,
            runtime=runtime,  # type: ignore[arg-type]
            sqsh_or_sif_path=str(sqsh_or_sif) if sqsh_or_sif else None,
            workdir=workdir,
            writable_tmpfs=writable_tmpfs,
            gpu_passthrough=gpu_pt,  # type: ignore[arg-type]
            mounts=runtime_mounts,
        )
        plan_builder.set_container_spec(container_spec)
