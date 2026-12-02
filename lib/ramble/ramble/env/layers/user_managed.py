# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""`UserManagedLayer` — host/user-managed base layer capturing provenance without builds."""

from __future__ import annotations

import json
import shutil
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from ramble.env.context import LayerContext
from ramble.env.layers.base import (
    BaseEnvironmentLayer,
    canonical_layer_digest,
    sha256_file,
    utc_now_iso,
)
from ramble.env.types import EnvVarOp, LayerLockArtifact, LayerNamespace, LayerRole
from ramble.ir import LayerIR, LayerKind


class UserManagedLayer(BaseEnvironmentLayer):
    """Base layer recording host Python/executables for provenance without building software."""

    layer_kind: LayerKind = LayerKind.USER_MANAGED
    namespace: LayerNamespace = "custom"
    allowed_roles: frozenset[LayerRole] = frozenset({LayerRole.BASE})

    def resolve_lock(
        self,
        spec: LayerIR,
        parent_ctx: LayerContext,
        workdir: Path,
    ) -> tuple[LayerLockArtifact, LayerContext]:
        workdir.mkdir(parents=True, exist_ok=True)
        raw_tc = spec.spec.get("toolchain")
        tc_map: dict[str, Any] = dict(raw_tc) if isinstance(raw_tc, Mapping) else {}
        python_bin = str(tc_map.get("python_bin") or sys.executable)

        raw_bins = spec.spec.get("binaries")
        binaries: list[str] = list(raw_bins) if isinstance(raw_bins, (list, tuple)) else []
        binary_digests: dict[str, str | None] = {}
        for bin_name in sorted(set(binaries)):
            resolved = shutil.which(str(bin_name))
            if resolved and Path(resolved).is_file():
                binary_digests[str(bin_name)] = sha256_file(Path(resolved))
            else:
                binary_digests[str(bin_name)] = None

        env_vars_spec = spec.spec.get("env_vars")
        env_ops: list[EnvVarOp] = []
        if isinstance(env_vars_spec, Mapping):
            for k, v in sorted(env_vars_spec.items()):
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
            "layer": spec.name,
            "kind": self.layer_kind.value,
            "python_bin": python_bin,
            "binaries": binary_digests,
            "description": str(spec.spec.get("description") or ""),
            "target_arch": parent_ctx.target_arch,
            "target_os": parent_ctx.target_os,
        }
        digest = canonical_layer_digest("user_managed", payload)
        snapshot_json = json.dumps(payload, sort_keys=True, indent=2)
        (workdir / "user_managed_snapshot.json").write_text(snapshot_json, encoding="utf-8")

        lock = LayerLockArtifact(
            layer_name=spec.name,
            layer_kind=self.layer_kind,
            namespace=spec.namespace,
            digest=digest,
            lock_format="user-managed-snapshot",
            canonical_payload=payload,
            captured_at=utc_now_iso(),
            raw_content=snapshot_json,
            raw_filename="user_managed_snapshot.json",
        )
        tc_updates: dict[str, Any] = {"python_bin": python_bin}
        for key in ("cc", "cxx", "mpicc", "mpicxx", "cuda_home", "rocm_path", "cmake_bin"):
            if tc_map.get(key):
                tc_updates[key] = str(tc_map[key])

        next_ctx = parent_ctx.derive(
            add_env_vars=env_ops,
            toolchain_updates=tc_updates,
            update_metadata={"user_managed_python": python_bin},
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
        marker = target_dir / f"{spec.name}.lock.json"
        marker.write_text(
            json.dumps(dict(lock.canonical_payload), sort_keys=True, indent=2),
            encoding="utf-8",
        )
        return parent_ctx
