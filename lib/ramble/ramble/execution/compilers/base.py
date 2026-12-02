# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Shared compiler protocol, `CompiledArtifact`, and POSIX/YAML rendering helpers (ADR-09)."""

from __future__ import annotations

import json
import re
import shlex
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

from ramble.env.types import CommandSpec, EnvVarOp
from ramble.execution.plan import ExecutionPlan, NodeSidecarSpec, RankWrapperSpec
from ramble.ir import ExecutionPlanIR, FrozenMap


@dataclass(frozen=True)
class CompiledArtifact:
    """Output produced by an `ExecutionPlanCompiler`."""

    backend: str
    format: Literal["bash", "json", "yaml"]
    content: str
    filename: str
    structured: Mapping[str, Any] | None = None
    extra_files: Mapping[str, str] = field(default_factory=FrozenMap)

    def __post_init__(self) -> None:
        if not isinstance(self.extra_files, FrozenMap):
            object.__setattr__(self, "extra_files", FrozenMap(self.extra_files))


@runtime_checkable
class ExecutionPlanCompiler(Protocol):
    """Protocol for pluggable execution plan compilers (`ramble.execution_compilers`)."""

    backend_name: str
    supported_families: frozenset[str]

    def compile(
        self,
        plan: ExecutionPlan | ExecutionPlanIR,
        **options: Any,
    ) -> CompiledArtifact:
        """Render an `ExecutionPlan` or `ExecutionPlanIR` into a backend submission artifact."""
        ...


def coerce_plan(plan: ExecutionPlan | ExecutionPlanIR) -> ExecutionPlan:
    """Accept either a hydrated `ExecutionPlan` or canonical `ExecutionPlanIR`."""
    if isinstance(plan, ExecutionPlan):
        return plan
    if isinstance(plan, ExecutionPlanIR):
        return ExecutionPlan.from_ir(plan)
    raise TypeError(f"Expected ExecutionPlan or ExecutionPlanIR, got {type(plan).__name__}")


def format_walltime_hms(walltime_sec: int) -> str:
    """Format integer seconds as `HH:MM:SS` for Slurm `--time`."""
    total = max(1, int(walltime_sec))
    hours, rem = divmod(total, 3600)
    minutes, seconds = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def format_walltime_minutes(walltime_sec: int) -> str:
    """Format integer seconds as `<N>m` (ceiling minutes) for Flux `-t`."""
    minutes = max(1, (int(walltime_sec) + 59) // 60)
    return f"{minutes}m"


def quote_command(cmd: CommandSpec) -> str:
    """Quote a `CommandSpec` safely for POSIX shell execution."""
    if cmd.shell and len(cmd.argv) == 1:
        return cmd.argv[0]
    return " ".join(shlex.quote(arg) for arg in cmd.argv)


def render_env_op_posix(op: EnvVarOp) -> str:
    """Render a single `EnvVarOp` into a safe POSIX export/unset statement."""
    q_val = shlex.quote(op.value)
    q_sep = shlex.quote(op.separator)
    if op.op == "set":
        return f"export {op.name}={q_val}"
    if op.op == "unset":
        return f"unset {op.name}"
    if op.op == "set_default":
        return f'if [ -z "${{{op.name}:-}}" ]; then export {op.name}={q_val}; fi'
    if op.op == "prepend_path":
        return f'export {op.name}={q_val}"${{{op.name}:+{q_sep}${{{op.name}}}}}"'
    if op.op == "append_path":
        return f'export {op.name}="${{{op.name}:+${{{op.name}}}{q_sep}}}"{q_val}'
    return f"export {op.name}={q_val}"


_FILTER_EQ_RE = re.compile(r"^(rank|node_rank|local_rank)\s*==\s*(\d+)$")
_FILTER_RANGE_RE = re.compile(r"^(rank|node_rank|local_rank)\s+in\s+(\d+)\.\.(\d+)$")
_FILTER_SET_RE = re.compile(r"^(rank|node_rank|local_rank)\s+in\s*\{([\d,\s]+)\}$")

_DIM_TO_ENV = {
    "rank": "RAMBLE_RANK",
    "node_rank": "RAMBLE_NODE_RANK",
    "local_rank": "RAMBLE_LOCAL_RANK",
}


def render_rank_filter_bash_cond(rank_filter: str) -> str | None:
    """Translate a `rank_filter` into a bash `[[ ... ]]` condition (or None if 'all')."""
    expr = rank_filter.strip()
    if not expr or expr == "all":
        return None
    m_eq = _FILTER_EQ_RE.match(expr)
    if m_eq:
        var = _DIM_TO_ENV[m_eq.group(1)]
        return f'[[ "${{{var}:-0}}" -eq {m_eq.group(2)} ]]'
    m_range = _FILTER_RANGE_RE.match(expr)
    if m_range:
        var = _DIM_TO_ENV[m_range.group(1)]
        return (
            f'[[ "${{{var}:-0}}" -ge {m_range.group(2)} '
            f'&& "${{{var}:-0}}" -le {m_range.group(3)} ]]'
        )
    m_set = _FILTER_SET_RE.match(expr)
    if m_set:
        var = _DIM_TO_ENV[m_set.group(1)]
        vals = [x.strip() for x in m_set.group(2).split(",") if x.strip()]
        checks = " || ".join(f'[[ "${{{var}:-0}}" -eq {v} ]]' for v in vals)
        return f"( {checks} )"
    return None


def render_rank_wrapper_chain_bash(
    wrappers: Sequence[RankWrapperSpec],
    workload_cmd: CommandSpec,
    *,
    rank_var_expr: str = "${RAMBLE_RANK:-0}",
    node_rank_var_expr: str = "${RAMBLE_NODE_RANK:-0}",
    local_rank_var_expr: str = "${RAMBLE_LOCAL_RANK:-0}",
    exec_mode: Literal["exec", "background_wait"] = "exec",
    pid_file: str | None = None,
) -> list[str]:
    """Render Scope 4 deterministic priority-ordered `rank_wrapper` chain + terminal workload.

    Outer-to-inner priority ordering (0..99 -> 100):
    - `env_inject`, `ld_preload`, and `subshell_preamble` apply in ascending priority order.
    - `prefix_argv` wrappers compose around `CMD=(workload_cmd ...)` in reverse (inner-to-outer)
      order so the lowest-priority wrapper ends up outermost at `exec "${CMD[@]}"`!
    """
    lines: list[str] = [
        f'export RAMBLE_NODE_RANK="{node_rank_var_expr}"',
        f'export RAMBLE_RANK="{rank_var_expr}"',
        f'export RAMBLE_LOCAL_RANK="{local_rank_var_expr}"',
    ]

    # 1. Apply env_inject, ld_preload, and subshell_preamble wrappers in ascending priority order
    for w in wrappers:
        if w.mode == "prefix_argv":
            continue
        cond = render_rank_filter_bash_cond(w.rank_filter)
        lines.append(f"# Wrapper [{w.priority}]: {w.wrapper_id} (mode={w.mode})")
        body_lines: list[str] = [render_env_op_posix(op) for op in w.env]
        for lib in w.ld_preload_libs:
            q_lib = shlex.quote(lib)
            body_lines.append(f'export LD_PRELOAD={q_lib}"${{LD_PRELOAD:+:${{LD_PRELOAD}}}}"')
        body_lines.extend(w.preamble_lines)

        if not body_lines:
            continue
        if cond:
            lines.append(f"if {cond}; then")
            lines.extend(f"    {bl}" for bl in body_lines)
            lines.append("fi")
        else:
            lines.extend(body_lines)

    # 2. Initialize CMD array with terminal workload_cmd (priority 100)
    if workload_cmd.env:
        lines.extend(render_env_op_posix(op) for op in workload_cmd.env)
    if workload_cmd.cwd:
        lines.append(f"cd {shlex.quote(workload_cmd.cwd)}")

    quoted_workload = " ".join(shlex.quote(a) for a in workload_cmd.argv)
    lines.append("# Workload [100]: terminal workload_cmd")
    lines.append(f"CMD=({quoted_workload})")

    # 3. Compose prefix_argv wrappers from highest priority (innermost) down to lowest (outermost)
    prefix_wrappers = [w for w in wrappers if w.mode == "prefix_argv" and w.argv_prefix]
    for w in reversed(prefix_wrappers):
        cond = render_rank_filter_bash_cond(w.rank_filter)
        quoted_prefix = " ".join(shlex.quote(a) for a in w.argv_prefix)
        lines.append(f"# Wrapper [{w.priority}]: {w.wrapper_id} (rank_filter={w.rank_filter})")
        env_prefix_lines = [render_env_op_posix(op) for op in w.env]
        if cond:
            lines.append(f"if {cond}; then")
            lines.extend(f"    {el}" for el in env_prefix_lines)
            lines.append(f'    CMD=({quoted_prefix} "${{CMD[@]}}")')
            lines.append("fi")
        else:
            lines.extend(env_prefix_lines)
            lines.append(f'CMD=({quoted_prefix} "${{CMD[@]}}")')

    if exec_mode == "background_wait":
        lines.append('"${CMD[@]}" &')
        if pid_file:
            lines.append(f'echo "$!" > {shlex.quote(pid_file)}')
        lines.append('wait "$!" || RC=$?')
    else:
        lines.append('exec "${CMD[@]}"')

    return lines


def render_readiness_wait_args(sidecars: Sequence[NodeSidecarSpec]) -> tuple[list[str], int]:
    """Build `ramble-runtime wait-ready` CLI arguments and max timeout from sidecars."""
    args: list[str] = []
    max_timeout = 30
    for sc in sidecars:
        probe = sc.readiness_probe
        if probe.kind == "tcp" and probe.target:
            args.extend(["--tcp", probe.target])
            max_timeout = max(max_timeout, probe.timeout_sec)
        elif probe.kind == "http" and probe.target:
            args.extend(["--http", probe.target])
            max_timeout = max(max_timeout, probe.timeout_sec)
        elif probe.kind == "file_exists" and probe.target:
            args.extend(["--file", probe.target])
            max_timeout = max(max_timeout, probe.timeout_sec)
    return args, max_timeout


def sanitize_k8s_name(raw: str, *, max_len: int = 63) -> str:
    """Normalize an arbitrary string into a valid RFC 1123 Kubernetes DNS label."""
    lowered = re.sub(r"[^a-z0-9-]+", "-", raw.lower()).strip("-")
    if not lowered:
        lowered = "ramble"
    return lowered[:max_len].rstrip("-") or "ramble"


_YAML_KEYWORDS = frozenset({"true", "false", "null", "yes", "no", "on", "off", "y", "n", "~"})
_YAML_SPECIAL_CHARS = frozenset(":#{}[],&*!|>'\"%@`?\t")


def _looks_numeric(text: str) -> bool:
    try:
        float(text)
        return True
    except ValueError:
        return False


def _yaml_scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    text = str(value)
    if (
        text == ""
        or text.lower() in _YAML_KEYWORDS
        or _looks_numeric(text)
        or any(ch in _YAML_SPECIAL_CHARS for ch in text)
        or text.startswith("-")
        or text.endswith(":")
        or text.strip() != text
    ):
        return json.dumps(text)
    return text


def render_yaml(data: Any, *, indent: int = 0) -> str:
    """Deterministic pure-stdlib YAML serializer for Kubernetes manifests."""
    pad = " " * indent
    if isinstance(data, Mapping):
        if not data:
            return "{}"
        lines: list[str] = []
        for k, v in data.items():
            key_str = _yaml_scalar(str(k))
            if isinstance(v, Mapping):
                if not v:
                    lines.append(f"{pad}{key_str}: {{}}")
                else:
                    lines.append(f"{pad}{key_str}:")
                    lines.append(render_yaml(v, indent=indent + 2))
            elif isinstance(v, (list, tuple)):
                if not v:
                    lines.append(f"{pad}{key_str}: []")
                else:
                    lines.append(f"{pad}{key_str}:")
                    lines.append(render_yaml(v, indent=indent + 2))
            elif isinstance(v, str) and "\n" in v:
                lines.append(f"{pad}{key_str}: |")
                lines.extend(f"{pad}  {sub_line}" for sub_line in v.rstrip("\n").splitlines())
            else:
                lines.append(f"{pad}{key_str}: {_yaml_scalar(v)}")
        return "\n".join(lines)

    if isinstance(data, (list, tuple)):
        if not data:
            return "[]"
        lines = []
        for item in data:
            if isinstance(item, Mapping):
                if not item:
                    lines.append(f"{pad}- {{}}")
                else:
                    item_lines = render_yaml(item, indent=indent + 2).splitlines()
                    first = item_lines[0].lstrip()
                    lines.append(f"{pad}- {first}")
                    lines.extend(item_lines[1:])
            elif isinstance(item, (list, tuple)):
                lines.append(f"{pad}-")
                lines.append(render_yaml(item, indent=indent + 2))
            elif isinstance(item, str) and "\n" in item:
                lines.append(f"{pad}- |")
                for sub_line in item.rstrip("\n").splitlines():
                    lines.append(f"{pad}  {sub_line}")
            else:
                lines.append(f"{pad}- {_yaml_scalar(item)}")
        return "\n".join(lines)

    return f"{pad}{_yaml_scalar(data)}"
