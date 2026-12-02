# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Pass 4 of v1 -> IR Compatibility Compiler: ExperimentSet Expansion & Two-Phase Expander."""

from __future__ import annotations

import ast
import copy
import fnmatch
import itertools
import operator
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ramble.ir.compat.workspace import CompatCompileError, WorkspaceSnapshot, merge_scope_chain

#: Phase B path/runtime tokens kept symbolic at compile time so `experiment_spec_hash`
#: remains workspace-path independent across eager and lazy materialization modes.
DEFERRED_MATERIALIZATION_TOKENS: frozenset[str] = frozenset(
    {
        "experiment_run_dir",
        "log_file",
        "input_dir",
        "software_dir",
        "checkpoint_dir",
        "execute_experiment",
        "workspace_root",
    }
)

_TOKEN_RE = re.compile(r"(?<!\$)\{([A-Za-z_][A-Za-z0-9_.:-]*)\}")
_INNERMOST_BRACE_RE = re.compile(r"(?<!\$)\{([^{}]+)\}")
_SIMPLE_VAR_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.:-]*$")
_DYNAMIC_LIST_START_RE = re.compile(r"^\s*(?:list\s*\(|(?:range|pow2_range|power2_range)\s*\()")
_MAX_DYNAMIC_LIST_LEN = 1_000_000


def _pow2_range(start: int, stop: int | None = None, inclusive: bool | str = True) -> list[int]:
    """Generate powers of 2 matching `ramble.expander.pow2_range` semantics."""
    if stop is None:
        start, stop = 1, start
    start_i = int(start)
    stop_i = int(stop)
    inc = (
        inclusive.lower() in ("true", "1", "yes")
        if isinstance(inclusive, str)
        else bool(inclusive)
    )
    if start_i <= 0 or stop_i < start_i:
        return []
    values: list[int] = []
    cur = start_i
    while cur <= stop_i if inc else cur < stop_i:
        values.append(cur)
        cur *= 2
        if len(values) > _MAX_DYNAMIC_LIST_LEN:
            raise CompatCompileError("pow2_range exceeded maximum expansion length")
    return values


def _safe_range(*args: Any) -> list[int]:
    r = range(*(int(a) for a in args))
    if len(r) > _MAX_DYNAMIC_LIST_LEN:
        raise CompatCompileError(
            f"range({', '.join(str(a) for a in args)}) exceeds max length {_MAX_DYNAMIC_LIST_LEN}"
        )
    return list(r)


def _safe_list(arg: Any = ()) -> list[Any]:
    out = list(arg)
    if len(out) > _MAX_DYNAMIC_LIST_LEN:
        raise CompatCompileError(f"list(...) exceeds max length {_MAX_DYNAMIC_LIST_LEN}")
    return out


_LIST_FUNCS: dict[str, Callable[..., Any]] = {
    "range": _safe_range,
    "pow2_range": _pow2_range,
    "power2_range": _pow2_range,
    "list": _safe_list,
}

_BIN_OPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
    ast.Not: operator.not_,
}

_CMP_OPS: dict[type[ast.cmpop], Callable[[Any, Any], bool]] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
    ast.Is: operator.is_,
    ast.IsNot: operator.is_not,
}

_SAFE_FUNCS: dict[str, Callable[..., Any]] = {
    "int": int,
    "float": float,
    "str": str,
    "bool": bool,
    "abs": abs,
    "min": min,
    "max": max,
    "round": round,
    "len": len,
}


def safe_eval_expr(expr: str, context: Mapping[str, Any] | None = None) -> Any:
    """Safely evaluate a Ramble boolean predicate or math expression via `ast` (no `eval()`)."""
    ctx = context or {}
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError as exc:
        raise CompatCompileError(f"Invalid expression syntax {expr!r}: {exc}") from exc

    def _eval(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in ctx:
                return ctx[node.id]
            raise CompatCompileError(f"Unknown identifier {node.id!r} in expression {expr!r}")
        if isinstance(node, ast.List):
            return [_eval(el) for el in node.elts]
        if isinstance(node, ast.Tuple):
            return tuple(_eval(el) for el in node.elts)
        if isinstance(node, ast.Set):
            return {_eval(el) for el in node.elts}
        if isinstance(node, ast.UnaryOp):
            u_fn = _UNARY_OPS.get(type(node.op))
            if u_fn is None:
                raise CompatCompileError(f"Unsupported unary operator in {expr!r}")
            return u_fn(_eval(node.operand))
        if isinstance(node, ast.BinOp):
            b_fn = _BIN_OPS.get(type(node.op))
            if b_fn is None:
                raise CompatCompileError(f"Unsupported binary operator in {expr!r}")
            return b_fn(_eval(node.left), _eval(node.right))
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                res: Any = True
                for val in node.values:
                    res = _eval(val)
                    if not res:
                        return res
                return res
            if isinstance(node.op, ast.Or):
                res = False
                for val in node.values:
                    res = _eval(val)
                    if res:
                        return res
                return res
            raise CompatCompileError(f"Unsupported boolean operator in {expr!r}")
        if isinstance(node, ast.Compare):
            left = _eval(node.left)
            for op, comp in zip(node.ops, node.comparators):
                c_fn = _CMP_OPS.get(type(op))
                if c_fn is None:
                    raise CompatCompileError(f"Unsupported comparison operator in {expr!r}")
                right = _eval(comp)
                if not c_fn(left, right):
                    return False
                left = right
            return True
        if isinstance(node, ast.IfExp):
            return _eval(node.body) if _eval(node.test) else _eval(node.orelse)
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_FUNCS:
                raise CompatCompileError(f"Disallowed function call in expression {expr!r}")
            if node.keywords:
                raise CompatCompileError(f"Keyword arguments disallowed in expression {expr!r}")
            return _SAFE_FUNCS[node.func.id](*(_eval(arg) for arg in node.args))
        raise CompatCompileError(f"Disallowed AST node {type(node).__name__} in {expr!r}")

    return _eval(tree)


def _try_simplify_math(text: str) -> Any:
    stripped = text.strip()
    if not stripped or "{" in stripped or "}" in stripped or "$" in stripped:
        return text
    if not re.match(r"^[0-9\s+\-*/().,%]+$", stripped) and not stripped.startswith(
        ("int(", "float(", "min(", "max(", "abs(", "round(")
    ):
        return text
    try:
        tree = ast.parse(stripped, mode="eval")
        if isinstance(tree.body, (ast.BinOp, ast.UnaryOp, ast.Call)):
            return safe_eval_expr(stripped)
    except Exception:
        return text
    return text


def _try_eval_brace_expr(expr: str) -> str | None:
    """Safely evaluate an inner Ramble brace expression like `str(int(0.9*20000))`."""
    stripped = expr.strip()
    if not stripped or "$" in stripped:
        return None
    try:
        tree = ast.parse(stripped, mode="eval")
        if isinstance(
            tree.body, (ast.BinOp, ast.UnaryOp, ast.Call, ast.IfExp, ast.Compare, ast.BoolOp)
        ):
            return str(safe_eval_expr(stripped))
    except Exception:
        return None
    return None


def expand_dynamic_list_value(value: Any, context: Mapping[str, Any] | None = None) -> Any:
    """Expand Ramble list expressions (`range(...)`, `pow2_range(...)`, `list(...)`) safely."""
    if not isinstance(value, str) or "(" not in value:
        return value
    stripped = value.strip()
    if not _DYNAMIC_LIST_START_RE.match(stripped):
        return value

    # Pre-substitute any scalar `{var}` placeholders inside e.g. `range(1, {max_ppn})`
    expr = stripped
    if "{" in expr and context:
        scalar_ctx = {
            k: v
            for k, v in context.items()
            if isinstance(v, (int, float, str, bool))
            and not (isinstance(v, str) and _DYNAMIC_LIST_START_RE.match(v.strip()))
        }
        if scalar_ctx:
            expr = _TOKEN_RE.sub(
                lambda m: str(scalar_ctx[m.group(1)]) if m.group(1) in scalar_ctx else m.group(0),
                expr,
            )
    if "{" in expr or "}" in expr:
        return value

    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return value

    allowed_funcs = {**_SAFE_FUNCS, **_LIST_FUNCS}

    def _eval_list(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _eval_list(node.body)
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.List):
            return [_eval_list(el) for el in node.elts]
        if isinstance(node, ast.Tuple):
            return tuple(_eval_list(el) for el in node.elts)
        if isinstance(node, ast.UnaryOp):
            u_fn = _UNARY_OPS.get(type(node.op))
            if u_fn is None:
                raise CompatCompileError(f"Unsupported unary op in list expression {expr!r}")
            return u_fn(_eval_list(node.operand))
        if isinstance(node, ast.BinOp):
            b_fn = _BIN_OPS.get(type(node.op))
            if b_fn is None:
                raise CompatCompileError(f"Unsupported binary op in list expression {expr!r}")
            return b_fn(_eval_list(node.left), _eval_list(node.right))
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in allowed_funcs:
                raise CompatCompileError(f"Disallowed call in list expression {expr!r}")
            args = [_eval_list(a) for a in node.args]
            kwargs = {
                str(kw.arg): _eval_list(kw.value) for kw in node.keywords if kw.arg is not None
            }
            if kwargs and node.func.id not in ("pow2_range", "power2_range"):
                raise CompatCompileError(f"Keyword arguments disallowed in {expr!r}")
            return allowed_funcs[node.func.id](*args, **kwargs)
        raise CompatCompileError(f"Disallowed AST node {type(node).__name__} in {expr!r}")

    try:
        result = _eval_list(tree)
    except CompatCompileError:
        return value
    except Exception:
        return value

    if isinstance(result, (list, tuple)):
        return list(result)
    return value


def _maybe_coerce_scalar(text: str) -> Any:
    stripped = text.strip()
    if re.match(r"^-?[0-9]+$", stripped):
        try:
            return int(stripped)
        except ValueError:
            return text
    return text


class TwoPhaseExpander:
    """Two-phase variable expander preserving `expandable=False` and Phase B deferred tokens."""

    def __init__(
        self,
        variables: Mapping[str, Any],
        *,
        no_expand_vars: frozenset[str] = frozenset(),
        deferred_tokens: frozenset[str] = DEFERRED_MATERIALIZATION_TOKENS,
    ) -> None:
        self.variables: dict[str, Any] = dict(variables)
        self.no_expand_vars: frozenset[str] = frozenset(no_expand_vars)
        self.deferred_tokens: frozenset[str] = frozenset(deferred_tokens)
        self._apply_mpi_defaults()

    def _apply_mpi_defaults(self) -> None:
        v = self.variables
        has_nodes = v.get("n_nodes") is not None
        has_ppn = v.get("processes_per_node") is not None
        has_ranks = v.get("n_ranks") is not None
        if has_nodes and has_ppn and not has_ranks:
            v["n_ranks"] = "int({n_nodes} * {processes_per_node})"
        elif has_ranks and has_nodes and not has_ppn:
            v["processes_per_node"] = "int({n_ranks} / {n_nodes})"
        elif has_ranks and has_ppn and not has_nodes:
            v["n_nodes"] = "int({n_ranks} / {processes_per_node})"

    def expand_var_name(self, name: str, *, _stack: tuple[str, ...] = ()) -> Any:
        if name in self.deferred_tokens:
            return f"{{{name}}}"
        if name not in self.variables:
            return f"{{{name}}}"
        raw = self.variables[name]
        if name in self.no_expand_vars:
            return raw
        if name in _stack:
            raise CompatCompileError(
                f"Circular variable expansion detected: {' -> '.join((*_stack, name))}"
            )
        return self.expand_value(raw, _stack=(*_stack, name))

    def expand_value(
        self,
        value: Any,
        *,
        _stack: tuple[str, ...] = (),
        typed: bool = False,
    ) -> Any:
        if not isinstance(value, str):
            return value
        exact = re.fullmatch(r"(?<!\$)\{([A-Za-z_][A-Za-z0-9_.:-]*)\}", value)
        if exact is not None:
            tok = exact.group(1)
            if tok in self.deferred_tokens or tok not in self.variables:
                return value
            return self.expand_var_name(tok, _stack=_stack)

        def _replace_innermost(match: re.Match[str]) -> str:
            inner = match.group(1)
            if _SIMPLE_VAR_RE.fullmatch(inner):
                if inner in self.deferred_tokens or inner not in self.variables:
                    return match.group(0)
                return str(self.expand_var_name(inner, _stack=_stack))
            evaluated = _try_eval_brace_expr(inner)
            if evaluated is not None:
                return evaluated
            return match.group(0)

        expanded = _INNERMOST_BRACE_RE.sub(_replace_innermost, value)
        for _ in range(16):
            nxt = _INNERMOST_BRACE_RE.sub(_replace_innermost, expanded)
            if nxt == expanded:
                break
            expanded = nxt

        simplified = _try_simplify_math(expanded)
        if typed and isinstance(simplified, str):
            return _maybe_coerce_scalar(simplified)
        return simplified

    def expand_all(self) -> dict[str, Any]:
        """Expand compile-time variables while preserving `no_expand_vars` & Phase B tokens."""
        result: dict[str, Any] = {}
        for k, raw in self.variables.items():
            if k in self.deferred_tokens:
                result[k] = f"{{{k}}}"
            elif k in self.no_expand_vars:
                result[k] = raw
            else:
                result[k] = self.expand_var_name(k)
        return result

    def evaluate_predicate(self, expr: str) -> bool:
        """Evaluate a v1 `exclude.where` boolean predicate safely via AST."""

        def _sub_quoted(match: re.Match[str]) -> str:
            quote, tok = match.group(1), match.group(2)
            if tok in self.variables:
                return f"{quote}{self.expand_var_name(tok)}{quote}"
            return match.group(0)

        def _sub_pred(match: re.Match[str]) -> str:
            tok = match.group(1)
            if tok in self.variables:
                val = self.expand_var_name(tok)
                return repr(_maybe_coerce_scalar(val) if isinstance(val, str) else val)
            return match.group(0)

        expanded = re.sub(r"(['\"])\{([A-Za-z_][A-Za-z0-9_.:-]*)\}\1", _sub_quoted, expr)
        expanded = _TOKEN_RE.sub(_sub_pred, expanded)
        ctx: dict[str, Any] = {}
        for k in self.variables:
            if k not in self.deferred_tokens and k.isidentifier():
                val = self.expand_var_name(k)
                ctx[k] = _maybe_coerce_scalar(val) if isinstance(val, str) else val
        return bool(safe_eval_expr(expanded, ctx))


@dataclass
class ExpandedExperimentRecord:
    """Intermediate expanded experiment record emitted by Pass 4."""

    app_name: str
    app_version: str | None
    workload_name: str
    exp_template_name: str
    exp_name: str
    fqn: str
    repeat_index: int = 0
    is_template: bool = False
    sweep_params: dict[str, Any] = field(default_factory=dict)
    variables: dict[str, Any] = field(default_factory=dict)
    variants: dict[str, Any] = field(default_factory=dict)
    env_vars: dict[str, Any] = field(default_factory=dict)
    modifiers: list[dict[str, Any]] = field(default_factory=list)
    success_criteria: list[dict[str, Any]] = field(default_factory=list)
    assertions: list[dict[str, Any]] = field(default_factory=list)
    chained_experiments: list[dict[str, Any]] = field(default_factory=list)
    formatted_executables: dict[str, Any] = field(default_factory=dict)
    internals: dict[str, Any] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)
    resources: dict[str, Any] = field(default_factory=dict)
    retry: dict[str, Any] = field(default_factory=dict)
    environment: dict[str, Any] = field(default_factory=dict)
    no_expand_vars: set[str] = field(default_factory=set)
    parent_fqn: str | None = None
    chain_order: str | None = None
    chain_command: str | None = None
    chain_variable_bindings: dict[str, str] = field(default_factory=dict)
    chain_artifact_bindings: dict[str, str] = field(default_factory=dict)
    app_inst: Any = None


@dataclass
class ChainEdgeSpec:
    """Symbolic dependency edge between expanded FQNs emitted by Pass 4."""

    upstream_fqn: str
    downstream_fqn: str
    v1_chain_order: str
    variable_bindings: dict[str, str] = field(default_factory=dict)
    artifact_bindings: dict[str, str] = field(default_factory=dict)


def _normalize_chain_order(raw_order: str | None) -> str:
    order = raw_order or "after_root"
    mapping = {
        "after_chain": "after_parent",
        "before_chain": "before_parent",
        "after_parent": "after_parent",
        "before_parent": "before_parent",
        "after_root": "after_root",
        "before_root": "before_root",
    }
    if order not in mapping:
        raise CompatCompileError(f"Unsupported chained_experiments order: {order!r}")
    return mapping[order]


def _normalize_dynamic_list_vars(variables: Mapping[str, Any]) -> dict[str, Any]:
    """Expand dynamic list expressions (`range(...)`, `pow2_range(...)`, `list(...)`) in place."""
    norm: dict[str, Any] = {}
    for k, v in variables.items():
        norm[str(k)] = expand_dynamic_list_value(v, context=variables)
    return norm


def expand_matrix_dimensions(
    variables: Mapping[str, Any],
    zips: Mapping[str, Sequence[str]],
    matrices: Sequence[Sequence[str]],
) -> tuple[list[dict[str, Any]], set[str]]:
    """Expand Ramble v1 variables, dynamic ranges, zips, and matrices into parameter bindings."""
    norm_vars = _normalize_dynamic_list_vars(variables)
    zip_tuples: dict[str, list[dict[str, Any]]] = {}
    zipped_vars: set[str] = set()
    for zip_name, var_names in zips.items():
        var_list = [str(v) for v in var_names]
        if not var_list:
            continue
        lengths: list[tuple[str, int]] = []
        values_by_var: dict[str, list[Any]] = {}
        for var_name in var_list:
            if var_name not in norm_vars:
                raise CompatCompileError(
                    f"Zip {zip_name!r} references undefined variable {var_name!r}"
                )
            val = norm_vars[var_name]
            seq = list(val) if isinstance(val, (list, tuple)) else [val]
            values_by_var[var_name] = seq
            lengths.append((var_name, len(seq)))
            zipped_vars.add(var_name)
        unique_lens = {length for _, length in lengths}
        if len(unique_lens) > 1:
            detail = ", ".join(f"{n}={ln}" for n, ln in lengths)
            raise CompatCompileError(
                f"Zip {zip_name!r} contains mismatched list lengths ({detail})"
            )
        length = unique_lens.pop()
        zip_tuples[zip_name] = [
            {var_name: values_by_var[var_name][i] for var_name in var_list} for i in range(length)
        ]

    sweep_keys: set[str] = set()
    expanded_rows: list[dict[str, Any]] = []

    if matrices:
        for matrix_spec in matrices:
            dim_options: list[list[dict[str, Any]]] = []
            for entry in matrix_spec:
                entry_s = str(entry)
                if entry_s in zip_tuples:
                    dim_options.append(zip_tuples[entry_s])
                    sweep_keys.update(str(v) for v in zips[entry_s])
                elif entry_s in norm_vars:
                    val = norm_vars[entry_s]
                    seq = list(val) if isinstance(val, (list, tuple)) else [val]
                    dim_options.append([{entry_s: item} for item in seq])
                    sweep_keys.add(entry_s)
                else:
                    raise CompatCompileError(
                        f"Matrix references undefined variable or zip {entry_s!r}"
                    )
            for combo in itertools.product(*dim_options):
                row: dict[str, Any] = {}
                for part in combo:
                    row.update(part)
                expanded_rows.append(row)
    else:
        list_vars = [
            (k, list(v))
            for k, v in norm_vars.items()
            if isinstance(v, (list, tuple)) and k not in zipped_vars
        ]
        if not list_vars and not zip_tuples:
            return [{}], set()
        groups: list[list[dict[str, Any]]] = []
        if list_vars:
            lens = {len(vals) for _, vals in list_vars}
            if len(lens) == 1:
                length = lens.pop()
                groups.append([{k: vals[i] for k, vals in list_vars} for i in range(length)])
                sweep_keys.update(k for k, _ in list_vars)
            else:
                for k, vals in list_vars:
                    groups.append([{k: item} for item in vals])
                    sweep_keys.add(k)
        for zip_name, rows in zip_tuples.items():
            groups.append(rows)
            sweep_keys.update(str(v) for v in zips[zip_name])
        for combo in itertools.product(*groups):
            row = {}
            for part in combo:
                row.update(part)
            expanded_rows.append(row)

    unmatrixed = [
        (k, list(v))
        for k, v in norm_vars.items()
        if isinstance(v, (list, tuple)) and k not in sweep_keys
    ]
    if matrices and unmatrixed:
        lens = {len(vals) for _, vals in unmatrixed}
        if len(lens) == 1:
            length = lens.pop()
            extra_rows = [{k: vals[i] for k, vals in unmatrixed} for i in range(length)]
            sweep_keys.update(k for k, _ in unmatrixed)
            expanded_rows = [
                {**base_row, **extra} for base_row in expanded_rows for extra in extra_rows
            ]

    return expanded_rows, sweep_keys


def compute_sweep_keys_by_template(
    snapshot: WorkspaceSnapshot,
) -> dict[tuple[str, str, str], set[str]]:
    """Return sweep/matrix/zip/list parameter keys per `(app_name, workload_name, exp_tpl)`."""
    result: dict[tuple[str, str, str], set[str]] = {}
    ramble_cfg = snapshot.ramble_config
    apps_cfg = ramble_cfg.get("applications")
    if not isinstance(apps_cfg, Mapping):
        return result
    for raw_app_key, app_body in apps_cfg.items():
        if not isinstance(app_body, Mapping):
            continue
        app_name, _, _ = str(raw_app_key).partition("@")
        workloads_cfg = app_body.get("workloads")
        if not isinstance(workloads_cfg, Mapping):
            continue
        for wl_name, wl_body in workloads_cfg.items():
            if not isinstance(wl_body, Mapping):
                continue
            experiments_cfg = wl_body.get("experiments")
            if not isinstance(experiments_cfg, Mapping):
                continue
            for exp_tpl, exp_body in experiments_cfg.items():
                exp_map = exp_body if isinstance(exp_body, Mapping) else {}
                scoped = merge_scope_chain(ramble_cfg, app_body, wl_body, exp_map)
                norm_vars = _normalize_dynamic_list_vars(scoped["variables"])
                keys: set[str] = set()
                for zip_vars in scoped["zips"].values():
                    keys.update(str(v) for v in zip_vars)
                for matrix_spec in scoped["matrices"]:
                    for entry in matrix_spec:
                        entry_s = str(entry)
                        if entry_s in scoped["zips"]:
                            keys.update(str(v) for v in scoped["zips"][entry_s])
                        else:
                            keys.add(entry_s)
                for k, v in norm_vars.items():
                    if isinstance(v, (list, tuple)):
                        keys.add(str(k))
                result[(app_name, str(wl_name), str(exp_tpl))] = keys
    return result


def _build_excluded_combos(
    base_variables: Mapping[str, Any],
    base_zips: Mapping[str, Sequence[str]],
    exclude_cfg: Mapping[str, Any],
) -> list[dict[str, Any]]:
    if not exclude_cfg:
        return []
    exc_vars = dict(base_variables)
    if isinstance(exclude_cfg.get("variables"), Mapping):
        exc_vars.update(exclude_cfg["variables"])
    exc_zips = dict(base_zips)
    if isinstance(exclude_cfg.get("zips"), Mapping):
        exc_zips.update(exclude_cfg["zips"])
    if isinstance(exclude_cfg.get("matrices"), list) and exclude_cfg["matrices"]:
        rows, _ = expand_matrix_dimensions(exc_vars, exc_zips, exclude_cfg["matrices"])
        return rows
    if isinstance(exclude_cfg.get("matrix"), list) and exclude_cfg["matrix"]:
        rows, _ = expand_matrix_dimensions(exc_vars, exc_zips, [exclude_cfg["matrix"]])
        return rows
    if isinstance(exclude_cfg.get("variables"), Mapping) and exclude_cfg["variables"]:
        rows, _ = expand_matrix_dimensions(exclude_cfg["variables"], exc_zips, [])
        return rows
    return []


def _row_matches_excluded(
    expanded_vars: Mapping[str, Any], excluded_combos: Sequence[Mapping[str, Any]]
) -> bool:
    for combo in excluded_combos:
        if combo and all(
            str(expanded_vars.get(k)) == str(v) or expanded_vars.get(k) == v
            for k, v in combo.items()
        ):
            return True
    return False


def expand_experiments_from_snapshot(
    snapshot: WorkspaceSnapshot,
    *,
    app_defaults_lookup: (
        Callable[[str, str, Mapping[str, Any]], tuple[dict[str, Any], set[str]]] | None
    ) = None,
    modifier_var_mod_lookup: (
        Callable[
            [Sequence[Mapping[str, Any]], Mapping[str, Any], Mapping[str, Any]],
            tuple[dict[str, Any], set[str]],
        ]
        | None
    ) = None,
) -> tuple[list[ExpandedExperimentRecord], list[ChainEdgeSpec]]:
    """Run Pass 4 expansion over `WorkspaceSnapshot`, returning actionable records + DAG edges."""
    ramble_cfg = snapshot.ramble_config
    apps_cfg = ramble_cfg.get("applications")
    if not isinstance(apps_cfg, Mapping):
        return [], []

    global_config = ramble_cfg.get("config")
    global_n_repeats = (
        int(global_config["n_repeats"])
        if isinstance(global_config, Mapping) and global_config.get("n_repeats")
        else 0
    )

    all_primary_records: dict[str, ExpandedExperimentRecord] = {}
    primary_order: list[str] = []

    for raw_app_key, app_body in apps_cfg.items():
        if not isinstance(app_body, Mapping):
            continue
        app_name, _, app_version = str(raw_app_key).partition("@")
        version_opt = app_version or None
        workloads_cfg = app_body.get("workloads")
        if not isinstance(workloads_cfg, Mapping):
            continue

        for wl_name, wl_body in workloads_cfg.items():
            if not isinstance(wl_body, Mapping):
                continue
            experiments_cfg = wl_body.get("experiments")
            if not isinstance(experiments_cfg, Mapping):
                continue

            for exp_template_name, exp_body in experiments_cfg.items():
                exp_map = exp_body if isinstance(exp_body, Mapping) else {}
                scoped = merge_scope_chain(ramble_cfg, app_body, wl_body, exp_map)
                n_repeats = scoped["n_repeats"] or global_n_repeats
                is_template = bool(scoped["template"])

                app_defaults: dict[str, Any] = {}
                no_expand: set[str] = set()
                if app_defaults_lookup is not None:
                    app_defaults, no_expand = app_defaults_lookup(
                        app_name, str(wl_name), scoped["variants"]
                    )

                base_vars = copy.deepcopy(app_defaults)
                base_vars.update(copy.deepcopy(scoped["variables"]))
                base_vars.setdefault("application_name", app_name)
                base_vars.setdefault("application_spec", str(raw_app_key))
                base_vars.setdefault("workload_name", str(wl_name))
                base_vars.setdefault("workspace_name", snapshot.name)
                base_vars.setdefault("application_input_dir", f"{{input_dir}}/{app_name}")
                base_vars.setdefault("workload_input_dir", f"{{input_dir}}/{app_name}/{wl_name}")
                base_vars.setdefault("log_dir", "{experiment_run_dir}")
                base_vars.setdefault("n_threads", 1)

                param_rows, sweep_keys = expand_matrix_dimensions(
                    base_vars, scoped["zips"], scoped["matrices"]
                )
                excluded_combos = _build_excluded_combos(
                    base_vars, scoped["zips"], scoped["exclude"]
                )
                exclude_where: list[str] = []
                if isinstance(scoped["exclude"], Mapping):
                    raw_where = scoped["exclude"].get("where")
                    if isinstance(raw_where, str):
                        exclude_where = [raw_where]
                    elif isinstance(raw_where, list):
                        exclude_where = [str(w) for w in raw_where]

                # Hoist immutable-per-template config copies outside the repeat loop for O(1) cost
                tpl_variants = copy.deepcopy(scoped["variants"])
                tpl_env_vars = copy.deepcopy(scoped["env_vars"])
                tpl_modifiers = copy.deepcopy(scoped["modifiers"])
                tpl_success_criteria = copy.deepcopy(scoped["success_criteria"])
                tpl_assertions = copy.deepcopy(scoped["assertions"])
                tpl_chained = copy.deepcopy(scoped["chained_experiments"])
                tpl_formatted = copy.deepcopy(scoped["formatted_executables"])
                tpl_internals = copy.deepcopy(scoped["internals"])
                tpl_tags = list(scoped["tags"])
                tpl_resources = copy.deepcopy(scoped["resources"])
                tpl_retry = copy.deepcopy(scoped["retry"])
                tpl_environment = copy.deepcopy(scoped["environment"])
                sorted_sweep_keys = sorted(sweep_keys)

                for param_row in param_rows:
                    row_vars = dict(base_vars)
                    row_vars.update(param_row)

                    mod_no_expand: set[str] = set()
                    if modifier_var_mod_lookup is not None and tpl_modifiers:
                        mod_vars, mod_no_expand = modifier_var_mod_lookup(
                            tpl_modifiers, row_vars, tpl_variants
                        )
                        row_vars.update(mod_vars)

                    combined_no_expand = frozenset(no_expand | mod_no_expand)
                    expander = TwoPhaseExpander(row_vars, no_expand_vars=combined_no_expand)
                    expanded_vars = expander.expand_all()

                    if _row_matches_excluded(expanded_vars, excluded_combos):
                        continue
                    if any(expander.evaluate_predicate(pred) for pred in exclude_where):
                        continue

                    base_exp_name = str(expander.expand_value(str(exp_template_name)))
                    repeat_indices = list(range(1, n_repeats + 1)) if n_repeats > 0 else [0]
                    sweep_params = {
                        k: expanded_vars[k] for k in sorted_sweep_keys if k in expanded_vars
                    }

                    for rep_idx in repeat_indices:
                        exp_name = f"{base_exp_name}.{rep_idx}" if rep_idx > 0 else base_exp_name
                        fqn = f"{raw_app_key}.{wl_name}.{exp_name}"
                        rep_vars = dict(expanded_vars)
                        rep_vars["experiment_name"] = exp_name
                        rep_vars["experiment_namespace"] = fqn
                        rep_vars["repeat_index"] = rep_idx
                        rep_vars["is_repeat_child"] = rep_idx > 0
                        rep_vars["is_repeat_parent"] = False

                        record = ExpandedExperimentRecord(
                            app_name=app_name,
                            app_version=version_opt,
                            workload_name=str(wl_name),
                            exp_template_name=str(exp_template_name),
                            exp_name=exp_name,
                            fqn=fqn,
                            repeat_index=rep_idx,
                            is_template=is_template,
                            sweep_params=dict(sweep_params),
                            variables=rep_vars,
                            variants=tpl_variants,
                            env_vars=tpl_env_vars,
                            modifiers=tpl_modifiers,
                            success_criteria=tpl_success_criteria,
                            assertions=tpl_assertions,
                            chained_experiments=tpl_chained,
                            formatted_executables=tpl_formatted,
                            internals=tpl_internals,
                            tags=tpl_tags,
                            resources=tpl_resources,
                            retry=tpl_retry,
                            environment=tpl_environment,
                            no_expand_vars=set(combined_no_expand),
                        )
                        all_primary_records[fqn] = record
                        primary_order.append(fqn)

    actionable: list[ExpandedExperimentRecord] = []
    edges: list[ChainEdgeSpec] = []

    for fqn in primary_order:
        rec = all_primary_records[fqn]
        if rec.is_template:
            continue
        actionable.append(rec)
        if not rec.chained_experiments:
            continue

        chain_idx = 0
        for chain_def in rec.chained_experiments:
            if not isinstance(chain_def, Mapping) or "name" not in chain_def:
                raise CompatCompileError(
                    f"Invalid chained_experiments entry on {fqn}: missing 'name'"
                )
            pattern = str(chain_def["name"])
            matched_targets = fnmatch.filter(primary_order, pattern)
            if not matched_targets:
                raise CompatCompileError(
                    f"Chained experiment pattern {pattern!r} on {fqn} matched no experiments"
                )
            norm_order = _normalize_chain_order(
                str(chain_def["order"]) if chain_def.get("order") is not None else None
            )
            chain_cmd = str(chain_def.get("command", "{execute_experiment}"))
            inherit_vars = chain_def.get("inherit_variables") or []
            raw_explicit = chain_def.get("variables")
            explicit_vars: Mapping[str, Any] = (
                raw_explicit if isinstance(raw_explicit, Mapping) else {}
            )

            for target_fqn in matched_targets:
                if target_fqn == fqn:
                    raise CompatCompileError(f"Cycle detected: {fqn} chains to itself")
                target_rec = all_primary_records[target_fqn]
                child_fqn = f"{fqn}.chain.{chain_idx}.{target_fqn}"
                chain_idx += 1

                child_vars = copy.deepcopy(target_rec.variables)
                var_bindings: dict[str, str] = {}
                art_bindings: dict[str, str] = {}

                for inh_var in inherit_vars:
                    inh_name = str(inh_var)
                    if inh_name in DEFERRED_MATERIALIZATION_TOKENS:
                        art_bindings[inh_name] = inh_name
                    elif inh_name in rec.variables:
                        child_vars[inh_name] = rec.variables[inh_name]
                        var_bindings[inh_name] = inh_name

                for k, v in explicit_vars.items():
                    child_vars[str(k)] = v
                    var_bindings[str(k)] = str(v)

                child_exp = TwoPhaseExpander(
                    child_vars, no_expand_vars=frozenset(target_rec.no_expand_vars)
                ).expand_all()
                child_exp["experiment_name"] = child_fqn
                child_exp["experiment_namespace"] = child_fqn

                child_rec = ExpandedExperimentRecord(
                    app_name=target_rec.app_name,
                    app_version=target_rec.app_version,
                    workload_name=target_rec.workload_name,
                    exp_template_name=target_rec.exp_template_name,
                    exp_name=child_fqn,
                    fqn=child_fqn,
                    repeat_index=0,
                    is_template=False,
                    sweep_params=copy.deepcopy(target_rec.sweep_params),
                    variables=child_exp,
                    variants=copy.deepcopy(target_rec.variants),
                    env_vars=copy.deepcopy(target_rec.env_vars),
                    modifiers=copy.deepcopy(target_rec.modifiers),
                    success_criteria=copy.deepcopy(target_rec.success_criteria),
                    assertions=copy.deepcopy(target_rec.assertions),
                    chained_experiments=[],
                    formatted_executables=copy.deepcopy(target_rec.formatted_executables),
                    internals=copy.deepcopy(target_rec.internals),
                    tags=list(target_rec.tags),
                    resources=copy.deepcopy(target_rec.resources),
                    retry=copy.deepcopy(target_rec.retry),
                    environment=copy.deepcopy(target_rec.environment),
                    no_expand_vars=set(target_rec.no_expand_vars),
                    parent_fqn=fqn,
                    chain_order=norm_order,
                    chain_command=chain_cmd,
                    chain_variable_bindings=var_bindings,
                    chain_artifact_bindings=art_bindings,
                )
                actionable.append(child_rec)

                if norm_order in ("before_parent", "before_root"):
                    edges.append(
                        ChainEdgeSpec(
                            upstream_fqn=child_fqn,
                            downstream_fqn=fqn,
                            v1_chain_order=norm_order,
                            variable_bindings=var_bindings,
                            artifact_bindings=art_bindings,
                        )
                    )
                else:
                    edges.append(
                        ChainEdgeSpec(
                            upstream_fqn=fqn,
                            downstream_fqn=child_fqn,
                            v1_chain_order=norm_order,
                            variable_bindings=var_bindings,
                            artifact_bindings=art_bindings,
                        )
                    )

    return actionable, edges
