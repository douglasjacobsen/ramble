# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Immutable nested execution context (`LayerContext`) and merge invariants (ADR-08)."""

from __future__ import annotations

import shlex
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from ramble.env.errors import EnvironmentConflictError
from ramble.env.types import (
    CommandSpec,
    EnvVarOp,
    ExecWrapper,
    LauncherFlag,
    MountSpec,
    ToolchainPaths,
)
from ramble.ir import FrozenMap


def _expand_mount_stages(mount: MountSpec) -> list[tuple[Literal["build", "runtime"], MountSpec]]:
    if mount.stage == "both":
        return [
            ("build", replace(mount, stage="build")),
            ("runtime", replace(mount, stage="runtime")),
        ]
    return [(mount.stage, mount)]


def _merge_mounts(
    existing: Sequence[MountSpec],
    added: Sequence[MountSpec],
) -> tuple[MountSpec, ...]:
    """Merge mounts enforcing conflict detection and build-rw / runtime-ro invariants.

    Invariants:
    - Identical `(source, target, stage)` triples are deduplicated.
    - Two mounts targeting the same `target` in an overlapping stage with different
      `source` values raise `EnvironmentConflictError`.
    - When the same `(source, target)` is requested `ro` and `rw` during `build`,
      promote to `rw` for `build` only while preserving `runtime` strictly `ro`
      unless `rw` was explicitly requested for `runtime`.
    """
    target_order: list[str] = []
    # Map target -> {"build": MountSpec, "runtime": MountSpec}
    slots: dict[str, dict[Literal["build", "runtime"], MountSpec]] = {}

    for incoming in (*existing, *added):
        if incoming.target not in slots:
            slots[incoming.target] = {}
            target_order.append(incoming.target)
        target_slots = slots[incoming.target]

        for st, piece in _expand_mount_stages(incoming):
            current = target_slots.get(st)
            if current is None:
                target_slots[st] = piece
                continue
            if current.source != piece.source:
                raise EnvironmentConflictError(
                    f"Mount conflict on target {piece.target!r}: "
                    f"{current.source!r} (layer={current.owner_layer or 'unknown'}, "
                    f"stage={st}) vs {piece.source!r} "
                    f"(layer={piece.owner_layer or 'unknown'}, stage={st})"
                )
            mode: Literal["ro", "rw"] = (
                "rw" if (current.mode == "rw" or piece.mode == "rw") else "ro"
            )
            chosen_kind = current.kind if current.kind != "bind" else piece.kind
            chosen_size = (
                piece.size_limit_mb if piece.size_limit_mb is not None else current.size_limit_mb
            )
            target_slots[st] = replace(
                current,
                mode=mode,
                kind=chosen_kind,
                size_limit_mb=chosen_size,
                optional=(current.optional and piece.optional),
            )

    merged: list[MountSpec] = []
    for target in target_order:
        t_slots = slots[target]
        b = t_slots.get("build")
        r = t_slots.get("runtime")
        if (
            b is not None
            and r is not None
            and b.source == r.source
            and b.mode == r.mode
            and b.kind == r.kind
            and b.propagation == r.propagation
            and b.size_limit_mb == r.size_limit_mb
        ):
            merged.append(replace(b, stage="both"))
        else:
            if b is not None:
                merged.append(b)
            if r is not None:
                merged.append(r)
    return tuple(merged)


def _merge_launcher_flags(
    existing: Sequence[LauncherFlag],
    added: Sequence[LauncherFlag],
) -> tuple[LauncherFlag, ...]:
    """Merge typed launcher flags per `(backend, scope, flag)` according to `merge_strategy`."""
    flags: list[LauncherFlag] = list(existing)

    for incoming in added:
        key = (incoming.backend, incoming.scope, incoming.flag)
        matching_indices = [
            idx for idx, f in enumerate(flags) if (f.backend, f.scope, f.flag) == key
        ]

        if not matching_indices:
            flags.append(incoming)
            continue

        strategy = incoming.merge_strategy
        if strategy == "override":
            # Replace first occurrence and remove any other older duplicates
            first_idx = matching_indices[0]
            flags = [f for idx, f in enumerate(flags) if idx not in matching_indices[1:]]
            flags[first_idx] = incoming
        elif strategy == "csv_join":
            first_idx = matching_indices[0]
            parts: list[str] = []
            seen_parts: set[str] = set()
            for idx in matching_indices:
                val = flags[idx].value
                if val:
                    for item in val.split(","):
                        if item and item not in seen_parts:
                            seen_parts.add(item)
                            parts.append(item)
            if incoming.value:
                for item in incoming.value.split(","):
                    if item and item not in seen_parts:
                        seen_parts.add(item)
                        parts.append(item)
            merged_val = ",".join(parts) if parts else None
            flags = [f for idx, f in enumerate(flags) if idx not in matching_indices[1:]]
            flags[first_idx] = replace(incoming, value=merged_val)
        elif strategy == "dedupe":
            already_present = any(flags[idx].value == incoming.value for idx in matching_indices)
            if not already_present:
                flags.append(incoming)
        elif strategy == "append":
            flags.append(incoming)
        else:
            raise EnvironmentConflictError(
                f"Unsupported LauncherFlag merge_strategy: {strategy!r}"
            )

    return tuple(flags)


def _render_posix_env_ops(env_ops: Sequence[EnvVarOp]) -> list[str]:
    """Render structured `EnvVarOp` entries into safe POSIX shell export/unset statements."""
    lines: list[str] = []
    for op in env_ops:
        name = op.name
        if (
            not name
            or not (name[0].isalpha() or name[0] == "_")
            or not all(c.isalnum() or c == "_" for c in name)
        ):
            raise EnvironmentConflictError(f"Invalid POSIX environment variable name: {name!r}")
        q_val = shlex.quote(op.value)
        q_sep = shlex.quote(op.separator)
        if op.op == "set":
            lines.append(f"export {name}={q_val}")
        elif op.op == "unset":
            lines.append(f"unset {name}")
        elif op.op == "set_default":
            lines.append(f'if [ -z "${{{name}:-}}" ]; then export {name}={q_val}; fi')
        elif op.op == "prepend_path":
            lines.append(
                f'if [ -n "${{{name}:-}}" ]; then '
                f'export {name}={q_val}{q_sep}"${{{name}}}"; '
                f"else export {name}={q_val}; fi"
            )
        elif op.op == "append_path":
            lines.append(
                f'if [ -n "${{{name}:-}}" ]; then '
                f'export {name}="${{{name}}}"{q_sep}{q_val}; '
                f"else export {name}={q_val}; fi"
            )
        else:
            raise EnvironmentConflictError(f"Unsupported EnvVarOp.op: {op.op!r}")
    return lines


def _format_env_op_value(op: EnvVarOp) -> str | None:
    """Collapse an EnvVarOp into a static value suitable for container CLI `--env` flags."""
    if op.op == "unset":
        return None
    return op.value


def _apply_container_wrapper(
    wrapper: ExecWrapper,
    inner_argv: tuple[str, ...],
    *,
    mounts: Sequence[MountSpec],
    env_ops: Sequence[EnvVarOp],
    stage: Literal["build", "runtime"],
    cwd: str | None,
    cwd_already_applied: bool = False,
) -> tuple[str, ...]:
    """Wrap `inner_argv` with the concrete container CLI (Apptainer, Enroot/Pyxis, Docker/Podman).

    Consumes `mounts`, `env_ops`, and `cwd` completely so the caller never double-applies them.
    """
    runtime = str(wrapper.metadata.get("runtime", "apptainer"))
    image = str(wrapper.metadata.get("image", ""))
    gpu_passthrough = str(wrapper.metadata.get("gpu_passthrough", "auto"))
    writable_tmpfs = bool(wrapper.metadata.get("writable_tmpfs", False))
    default_workdir = wrapper.metadata.get("workdir")
    effective_cwd = (
        None
        if cwd_already_applied
        else (cwd or (str(default_workdir) if default_workdir else None))
    )

    container_env_ops = [e for e in env_ops if e.export_to_container]
    # If any env op is a path prepend/append/unset/set_default, evaluate it cleanly inside the
    # container via POSIX sh rather than losing path semantics in static --env flags.
    needs_inner_sh_env = any(e.op != "set" for e in container_env_ops)
    cmd_argv = inner_argv
    cli_env_ops = container_env_ops
    if needs_inner_sh_env:
        env_lines = _render_posix_env_ops(container_env_ops)
        quoted_inner = " ".join(shlex.quote(a) for a in inner_argv)
        script = "\n".join(["set -eu", *env_lines, f"exec {quoted_inner}"])
        cmd_argv = ("/bin/sh", "-c", script)
        cli_env_ops = []

    if runtime in ("apptainer", "singularity"):
        binary = str(wrapper.metadata.get("binary", runtime))
        argv: list[str] = [binary, "exec"]
        if gpu_passthrough == "nv":
            argv.append("--nv")
        elif gpu_passthrough == "rocm":
            argv.append("--rocm")
        if writable_tmpfs:
            argv.append("--writable-tmpfs")
        for m in mounts:
            if m.kind == "overlay_sqsh":
                argv.extend(["--overlay", f"{m.source}:{m.mode}"])
            elif m.kind == "tmpfs":
                continue
            else:
                argv.extend(["--bind", f"{m.source}:{m.target}:{m.mode}"])
        for op in cli_env_ops:
            val = _format_env_op_value(op)
            if val is not None:
                argv.extend(["--env", f"{op.name}={val}"])
        if effective_cwd:
            argv.extend(["--pwd", effective_cwd])
        argv.append(image)
        argv.extend(cmd_argv)
        return tuple(argv)

    if runtime in ("enroot", "pyxis"):
        argv = ["enroot", "start"]
        if stage == "build" or writable_tmpfs:
            argv.append("--rw")
        for m in mounts:
            if m.kind == "tmpfs":
                continue
            argv.extend(["--mount", f"{m.source}:{m.target}"])
        for op in cli_env_ops:
            val = _format_env_op_value(op)
            if val is not None:
                argv.extend(["--env", f"{op.name}={val}"])
        if effective_cwd:
            quoted_cmd = " ".join(shlex.quote(a) for a in cmd_argv)
            cmd_argv = (
                "/bin/sh",
                "-c",
                f"cd {shlex.quote(effective_cwd)} && exec {quoted_cmd}",
            )
        argv.append(image)
        argv.extend(cmd_argv)
        return tuple(argv)

    if runtime in ("docker", "podman"):
        binary = str(wrapper.metadata.get("binary", runtime))
        argv = [binary, "run", "--rm"]
        if gpu_passthrough == "nv" and runtime == "docker":
            argv.extend(["--gpus", "all"])
        for m in mounts:
            if m.kind == "tmpfs":
                tmpfs_spec = m.target
                if m.size_limit_mb:
                    tmpfs_spec = f"{m.target}:size={m.size_limit_mb}m"
                argv.extend(["--tmpfs", tmpfs_spec])
            else:
                argv.extend(["-v", f"{m.source}:{m.target}:{m.mode}"])
        for op in cli_env_ops:
            val = _format_env_op_value(op)
            if val is not None:
                argv.extend(["-e", f"{op.name}={val}"])
        if effective_cwd:
            argv.extend(["-w", effective_cwd])
        argv.append(image)
        argv.extend(cmd_argv)
        return tuple(argv)

    # Generic fallback (e.g. k8s local build stub or custom container_exec prefix_argv)
    prefix = list(wrapper.argv_prefix)
    if effective_cwd:
        quoted_cmd = " ".join(shlex.quote(a) for a in cmd_argv)
        cmd_argv = ("/bin/sh", "-c", f"cd {shlex.quote(effective_cwd)} && exec {quoted_cmd}")
    if prefix:
        return (*prefix, *cmd_argv)
    return cmd_argv


@dataclass(frozen=True)
class LayerContext:
    """Immutable nested execution context propagated outer -> inner across EnvironmentLayers."""

    mounts: tuple[MountSpec, ...] = ()
    env_vars: tuple[EnvVarOp, ...] = ()
    launcher_flags: tuple[LauncherFlag, ...] = ()
    toolchain_paths: ToolchainPaths = field(default_factory=ToolchainPaths)
    exec_wrappers: tuple[ExecWrapper, ...] = ()
    compat_directives: Mapping[str, Any] = field(default_factory=FrozenMap)
    metadata: Mapping[str, Any] = field(default_factory=FrozenMap)
    target_arch: str = "x86_64"
    target_os: str = "linux"
    air_gapped: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "mounts", tuple(self.mounts))
        object.__setattr__(self, "env_vars", tuple(self.env_vars))
        object.__setattr__(self, "launcher_flags", tuple(self.launcher_flags))
        object.__setattr__(self, "exec_wrappers", tuple(self.exec_wrappers))
        if not isinstance(self.compat_directives, FrozenMap):
            object.__setattr__(self, "compat_directives", FrozenMap(self.compat_directives))
        if not isinstance(self.metadata, FrozenMap):
            object.__setattr__(self, "metadata", FrozenMap(self.metadata))

    def wrap_exec(
        self,
        cmd: Sequence[str] | CommandSpec,
        *,
        stage: Literal["build", "runtime"] = "build",
        extra_mounts: Sequence[MountSpec] = (),
        extra_env: Sequence[EnvVarOp] = (),
        cwd: str | None = None,
    ) -> CommandSpec:
        """Wrap an inner command so it executes cleanly inside all outer layer contexts.

        Guarantees zero double-env and zero double-cwd application across nested
        container, shell-preamble (Spack/Modules), and prefix wrappers.
        """
        if isinstance(cmd, CommandSpec):
            spec = cmd if cwd is None else replace(cmd, cwd=cwd)
        else:
            spec = CommandSpec(argv=tuple(cmd), cwd=cwd)

        if not spec.argv:
            raise ValueError("Cannot wrap an empty command argv")

        active_mounts = _merge_mounts(
            tuple(m for m in self.mounts if m.stage in (stage, "both")),
            tuple(m for m in extra_mounts if m.stage in (stage, "both")),
        )
        active_env = tuple(
            e for e in (*self.env_vars, *spec.env, *extra_env) if e.stage in (stage, "both")
        )

        inner_argv: tuple[str, ...] = spec.argv
        remaining_env: tuple[EnvVarOp, ...] = active_env
        remaining_cwd: str | None = spec.cwd
        shell_preambles: list[str] = []
        container_wrapper: ExecWrapper | None = None
        prefix_wrappers: list[ExecWrapper] = []

        for w in self.exec_wrappers:
            if w.stage not in (stage, "both"):
                continue
            if w.kind == "container_exec":
                if container_wrapper is not None:
                    raise EnvironmentConflictError(
                        "Nested containers unsupported: "
                        f"{container_wrapper.wrapper_id} and {w.wrapper_id}"
                    )
                container_wrapper = w
            elif w.shell_preamble:
                shell_preambles.extend(w.shell_preamble)
            elif w.argv_prefix:
                prefix_wrappers.append(w)

        for pw in reversed(prefix_wrappers):
            inner_argv = (*pw.argv_prefix, *inner_argv)

        cwd_already_applied = False
        if shell_preambles:
            env_exports = _render_posix_env_ops(remaining_env)
            quoted_cmd = " ".join(shlex.quote(a) for a in inner_argv)
            cwd_prefix = f"cd {shlex.quote(remaining_cwd)} && " if remaining_cwd else ""
            script = "\n".join(
                ["set -eu", *env_exports, *shell_preambles, f"{cwd_prefix}exec {quoted_cmd}"]
            )
            inner_argv = ("/bin/sh", "-c", script)
            # Clear embedded env & cwd so neither container CLI nor caller double-applies them
            cwd_already_applied = remaining_cwd is not None
            remaining_env = ()
            remaining_cwd = None
        elif remaining_cwd and container_wrapper is None:
            quoted_cmd = " ".join(shlex.quote(a) for a in inner_argv)
            inner_argv = (
                "/bin/sh",
                "-c",
                f"cd {shlex.quote(remaining_cwd)} && exec {quoted_cmd}",
            )
            remaining_cwd = None

        if container_wrapper is not None:
            inner_argv = _apply_container_wrapper(
                container_wrapper,
                inner_argv,
                mounts=active_mounts,
                env_ops=remaining_env,
                stage=stage,
                cwd=remaining_cwd,
                cwd_already_applied=cwd_already_applied,
            )
            # Container CLI (or embedded inner shell) has consumed env & cwd completely
            return CommandSpec(argv=inner_argv, cwd=None, env=(), shell=False)

        return CommandSpec(argv=inner_argv, cwd=remaining_cwd, env=remaining_env, shell=False)

    def derive(
        self,
        *,
        add_mounts: Sequence[MountSpec] = (),
        add_env_vars: Sequence[EnvVarOp] = (),
        add_launcher_flags: Sequence[LauncherFlag] = (),
        toolchain_updates: Mapping[str, Any] | None = None,
        add_wrappers: Sequence[ExecWrapper] = (),
        update_compat_directives: Mapping[str, Any] | None = None,
        update_metadata: Mapping[str, Any] | None = None,
    ) -> LayerContext:
        """Return a new immutable LayerContext with validated merges."""
        merged_mounts = _merge_mounts(self.mounts, add_mounts)
        merged_flags = _merge_launcher_flags(self.launcher_flags, add_launcher_flags)
        new_tc = (
            replace(self.toolchain_paths, **dict(toolchain_updates))
            if toolchain_updates
            else self.toolchain_paths
        )
        new_compat = FrozenMap({**self.compat_directives, **(update_compat_directives or {})})
        new_meta = FrozenMap({**self.metadata, **(update_metadata or {})})
        return replace(
            self,
            mounts=merged_mounts,
            env_vars=(*self.env_vars, *add_env_vars),
            launcher_flags=merged_flags,
            toolchain_paths=new_tc,
            exec_wrappers=(*self.exec_wrappers, *add_wrappers),
            compat_directives=new_compat,
            metadata=new_meta,
        )


def project_runtime_context(ctx: LayerContext) -> LayerContext:
    """Filter a build+runtime LayerContext down to strictly runtime-stage components."""
    return replace(
        ctx,
        mounts=tuple(m for m in ctx.mounts if m.stage in ("runtime", "both")),
        env_vars=tuple(e for e in ctx.env_vars if e.stage in ("runtime", "both")),
        exec_wrappers=tuple(w for w in ctx.exec_wrappers if w.stage in ("runtime", "both")),
    )
