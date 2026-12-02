# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""`GitOverlayLayer` — Git commit + dirty working-tree patch overlay layer (ADR-08)."""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from ramble.env.context import LayerContext
from ramble.env.layers.base import (
    BaseEnvironmentLayer,
    canonical_layer_digest,
    utc_now_iso,
)
from ramble.env.types import (
    EnvVarOp,
    LayerLockArtifact,
    LayerNamespace,
    LayerRole,
    MountSpec,
    ValidationDiagnostic,
)
from ramble.ir import LayerIR, LayerKind


def _probe_git_repo(repo_path: Path, include_dirty_patch: bool) -> tuple[str | None, str]:
    """Capture `git rev-parse HEAD` and optional `git diff HEAD` text from a local repo."""
    if not (repo_path / ".git").exists():
        return None, ""
    head_proc = subprocess.run(
        ["git", "-C", str(repo_path), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    commit_sha = head_proc.stdout.strip() if head_proc.returncode == 0 else None
    patch_text = ""
    if include_dirty_patch and commit_sha:
        diff_proc = subprocess.run(
            ["git", "-C", str(repo_path), "diff", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        if diff_proc.returncode == 0:
            patch_text = diff_proc.stdout
    return commit_sha, patch_text


class GitOverlayLayer(BaseEnvironmentLayer):
    """Overlay layer pinning a Git repository ref + dirty patch for research code overlays."""

    layer_kind: LayerKind = LayerKind.GIT_OVERLAY
    namespace: LayerNamespace = "python"
    allowed_roles: frozenset[LayerRole] = frozenset({LayerRole.OVERLAY})

    def validate_spec(
        self,
        spec: LayerIR,
        parent_ctx: LayerContext | None,
    ) -> list[ValidationDiagnostic]:
        diagnostics = super().validate_spec(spec, parent_ctx)
        # Allow either namespace="python" or namespace="custom"
        diagnostics = [d for d in diagnostics if d.code != "E_LAYER_NAMESPACE_MISMATCH"]
        if spec.namespace not in ("python", "custom"):
            diagnostics.append(
                ValidationDiagnostic(
                    severity="error",
                    layer_name=spec.name,
                    code="E_LAYER_NAMESPACE_MISMATCH",
                    message=(
                        f"GitOverlayLayer {spec.name!r} requires namespace 'python' or 'custom'."
                    ),
                )
            )
        nested_spec = spec.spec.get("git_overlay")
        repo = spec.spec.get("repo") or (
            nested_spec.get("repo") if isinstance(nested_spec, Mapping) else None
        )
        if not repo:
            diagnostics.append(
                ValidationDiagnostic(
                    severity="error",
                    layer_name=spec.name,
                    code="E_GIT_OVERLAY_REPO_REQUIRED",
                    message=f"GitOverlayLayer {spec.name!r} requires `repo`.",
                )
            )
        return diagnostics

    def resolve_lock(
        self,
        spec: LayerIR,
        parent_ctx: LayerContext,
        workdir: Path,
    ) -> tuple[LayerLockArtifact, LayerContext]:
        workdir.mkdir(parents=True, exist_ok=True)
        nested = spec.spec.get("git_overlay")
        cfg: dict[str, Any] = dict(nested) if isinstance(nested, Mapping) else dict(spec.spec)
        repo = str(cfg.get("repo") or "")
        ref = str(cfg.get("ref") or "HEAD")
        include_dirty = bool(cfg.get("include_dirty_patch", True))

        commit_sha: str | None = None
        patch_text = ""
        repo_path = Path(repo)
        if repo and repo_path.is_dir():
            commit_sha, patch_text = _probe_git_repo(repo_path, include_dirty)

        resolved_commit = commit_sha or ref
        explicit_patch_hash = cfg.get("patch_sha256")
        if patch_text:
            patch_sha256: str | None = (
                f"sha256:{hashlib.sha256(patch_text.encode('utf-8')).hexdigest()}"
            )
            (workdir / "git_dirty.patch").write_text(patch_text, encoding="utf-8")
        elif isinstance(explicit_patch_hash, str) and explicit_patch_hash:
            patch_sha256 = explicit_patch_hash
        else:
            patch_sha256 = None

        install_dir = str(cfg.get("install_dir") or f"/opt/ramble/src/{spec.name}")
        mounts: list[MountSpec] = []
        if (
            repo
            and repo_path.is_dir()
            and parent_ctx.compat_directives.get("python.in_container_build")
        ):
            mounts.append(
                MountSpec(
                    source=str(repo_path.resolve()),
                    target=install_dir,
                    mode="ro",
                    kind="bind",
                    stage="runtime",
                    owner_layer=spec.name,
                )
            )
            pythonpath_target = install_dir
        else:
            pythonpath_target = str(repo_path.resolve()) if repo_path.is_dir() else install_dir

        env_ops = [
            EnvVarOp(
                name="PYTHONPATH",
                op="prepend_path",
                value=pythonpath_target,
                stage="runtime",
                owner_layer=spec.name,
            )
        ]

        payload: dict[str, Any] = {
            "repo": repo,
            "ref": ref,
            "commit_sha": resolved_commit,
            "dirty": bool(patch_sha256),
            "patch_sha256": patch_sha256,
        }
        digest = canonical_layer_digest("git_overlay", payload)
        raw_text = patch_text if patch_text else json.dumps(payload, sort_keys=True, indent=2)
        raw_filename = "git_dirty.patch" if patch_text else "git_overlay.json"

        lock = LayerLockArtifact(
            layer_name=spec.name,
            layer_kind=self.layer_kind,
            namespace=spec.namespace,
            digest=digest,
            lock_format="git-commit-patch",
            canonical_payload=payload,
            captured_at=utc_now_iso(),
            raw_content=raw_text,
            raw_filename=raw_filename,
        )
        next_ctx = parent_ctx.derive(
            add_mounts=mounts,
            add_env_vars=env_ops,
            update_metadata={
                f"git_overlay:{spec.name}": {
                    "commit_sha": resolved_commit,
                    "dirty": bool(patch_sha256),
                    "patch_sha256": patch_sha256,
                }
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
        fname = lock.raw_filename or "git_overlay.json"
        (target_dir / fname).write_text(
            lock.raw_content or json.dumps(dict(lock.canonical_payload), sort_keys=True, indent=2),
            encoding="utf-8",
        )
        return parent_ctx
