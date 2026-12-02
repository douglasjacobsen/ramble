# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Shared safe AST filter evaluator for Ramble 2.0 CLI commands (`--where`, tags, groups)."""

import ast
import json
import os
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from ramble.util.logger import logger

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_PLACEHOLDER_RE = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")
_INT_RE = re.compile(r"^-?(?:0|[1-9][0-9]*)$")
_FLOAT_RE = re.compile(r"^-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?$")
_SAFE_DIR_RE = re.compile(r"[^A-Za-z0-9._-]+")
_AUTO_TAG_KEY_RE = re.compile(r"^(?:wl_)?tag_[0-9]+$")
_REPEAT_SUFFIX_RE = re.compile(r"\.([0-9]+)$")

_SAFE_BUILTINS: Dict[str, Callable[..., Any]] = {
    "abs": abs,
    "bool": bool,
    "float": float,
    "int": int,
    "len": len,
    "max": max,
    "min": min,
    "round": round,
    "str": str,
}

_SAFE_STR_METHODS: Set[str] = {
    "count",
    "endswith",
    "find",
    "isalnum",
    "isalpha",
    "isdigit",
    "lower",
    "lstrip",
    "rstrip",
    "split",
    "startswith",
    "strip",
    "upper",
}

_RESERVED_NAMES: Set[str] = {"True", "False", "None"}


def safe_dir_name(value: str) -> str:
    cleaned = _SAFE_DIR_RE.sub("_", value.strip())
    if not cleaned or cleaned in (".", ".."):
        return "_unnamed"
    return cleaned[:160]


def coerce_scalar(val: Any) -> Any:
    """Coerce numeric string scalars to int/float without altering leading-zero strings."""
    if isinstance(val, (bool, int, float)) or val is None:
        return val
    if not isinstance(val, str):
        return val
    s = val.strip()
    if not s:
        return val
    if _INT_RE.match(s):
        try:
            return int(s)
        except ValueError:
            return val
    if ("." in s or "e" in s or "E" in s) and _FLOAT_RE.match(s):
        try:
            return float(s)
        except ValueError:
            return val
    return val


def strip_experiment_parts(
    application: Optional[str],
    workload: Optional[str],
    experiment_name: Optional[str],
    fallback_run_id: str,
) -> Tuple[str, str, str, str]:
    """Return `(app, workload, leaf_name, full_namespace)` using Ramble v1 conventions."""
    app_raw = (application or "").strip()
    wl_raw = (workload or "").strip()
    exp_raw = (experiment_name or "").strip()

    if not app_raw and wl_raw and "." in wl_raw:
        parts = wl_raw.split(".", 1)
        app_raw, wl_raw = parts[0], parts[1]
    if not wl_raw:
        wl_raw = "default"
    if not app_raw:
        app_raw = wl_raw

    leaf = exp_raw or fallback_run_id
    prefix_full = f"{app_raw}.{wl_raw}."
    prefix_wl = f"{wl_raw}."
    if exp_raw.startswith(prefix_full):
        leaf = exp_raw[len(prefix_full) :]
        namespace = exp_raw
    elif (app_raw == wl_raw or not application) and exp_raw.startswith(prefix_wl):
        leaf = exp_raw[len(prefix_wl) :]
        namespace = f"{app_raw}.{exp_raw}" if app_raw != wl_raw else exp_raw
    elif exp_raw:
        namespace = f"{app_raw}.{wl_raw}.{exp_raw}"
    else:
        namespace = f"{app_raw}.{wl_raw}.{fallback_run_id}"

    return app_raw, wl_raw, leaf, namespace


class CompiledFilterExpr:
    """Safe, pre-parsed AST filter predicate supporting `{var}`, `'{var}'`, and bare `var`."""

    def __init__(
        self,
        raw_expr: str,
        tree: ast.Expression,
        placeholders: Dict[str, Tuple[str, str]],
        templates: Dict[str, str],
        referenced_vars: Set[str],
    ) -> None:
        self.raw_expr = raw_expr
        self.tree = tree
        self.placeholders = placeholders  # synth_name -> (kind: 'u'|'q', var_name)
        self.templates = templates  # synth_name -> template string containing {var}
        self.referenced_vars = referenced_vars

    def evaluate(self, ctx: Dict[str, Any]) -> bool:
        try:
            return bool(self._eval_node(self.tree.body, ctx))
        except ValueError as exc:
            logger.die(f"Filter expression {self.raw_expr!r} failed: {exc}")
        return False  # pragma: no cover

    def _lookup_var(self, name: str, ctx: Dict[str, Any]) -> Any:
        return ctx.get(name, None)

    def _eval_node(self, node: ast.AST, ctx: Dict[str, Any]) -> Any:
        if isinstance(node, ast.Constant):
            return node.value

        if isinstance(node, ast.Name):
            ident = node.id
            if ident in self.placeholders:
                kind, var_name = self.placeholders[ident]
                val = self._lookup_var(var_name, ctx)
                if kind == "q":
                    return "" if val is None else str(val)
                return val
            if ident in self.templates:
                tpl = self.templates[ident]
                return _PLACEHOLDER_RE.sub(
                    lambda m: (
                        "" if ctx.get(m.group(1), None) is None else str(ctx.get(m.group(1)))
                    ),
                    tpl,
                )
            if ident == "True":
                return True
            if ident == "False":
                return False
            if ident == "None":
                return None
            return self._lookup_var(ident, ctx)

        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                result: Any = True
                for v in node.values:
                    result = self._eval_node(v, ctx)
                    if not result:
                        return result
                return result
            if isinstance(node.op, ast.Or):
                result = False
                for v in node.values:
                    result = self._eval_node(v, ctx)
                    if result:
                        return result
                return result
            raise ValueError(f"Unsupported boolean operator: {type(node.op).__name__}")

        if isinstance(node, ast.UnaryOp):
            operand = self._eval_node(node.operand, ctx)
            if isinstance(node.op, ast.Not):
                return not operand
            if operand is None:
                return None
            if isinstance(node.op, ast.USub):
                return -operand
            if isinstance(node.op, ast.UAdd):
                return +operand
            if isinstance(node.op, ast.Invert):
                return ~operand
            raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")

        if isinstance(node, ast.BinOp):
            left = self._eval_node(node.left, ctx)
            right = self._eval_node(node.right, ctx)
            if left is None or right is None:
                return None
            try:
                if isinstance(node.op, ast.Add):
                    return left + right
                if isinstance(node.op, ast.Sub):
                    return left - right
                if isinstance(node.op, ast.Mult):
                    return left * right
                if isinstance(node.op, ast.Div):
                    return left / right
                if isinstance(node.op, ast.FloorDiv):
                    return left // right
                if isinstance(node.op, ast.Mod):
                    return left % right
                if isinstance(node.op, ast.Pow):
                    return left**right
            except (TypeError, ZeroDivisionError):
                return None
            raise ValueError(f"Unsupported binary operator: {type(node.op).__name__}")

        if isinstance(node, ast.Compare):
            left = self._eval_node(node.left, ctx)
            for op, comp_node in zip(node.ops, node.comparators):
                right = self._eval_node(comp_node, ctx)
                if not _eval_compare_op(op, left, right):
                    return False
                left = right
            return True

        if isinstance(node, ast.IfExp):
            cond = self._eval_node(node.test, ctx)
            return self._eval_node(node.body if cond else node.orelse, ctx)

        if isinstance(node, ast.List):
            return [self._eval_node(e, ctx) for e in node.elts]

        if isinstance(node, ast.Tuple):
            return tuple(self._eval_node(e, ctx) for e in node.elts)

        if isinstance(node, ast.Set):
            return {self._eval_node(e, ctx) for e in node.elts}

        if isinstance(node, ast.Subscript):
            obj = self._eval_node(node.value, ctx)
            if obj is None:
                return None
            sl = node.slice
            if isinstance(sl, ast.Slice):
                lower = self._eval_node(sl.lower, ctx) if sl.lower is not None else None
                upper = self._eval_node(sl.upper, ctx) if sl.upper is not None else None
                step = self._eval_node(sl.step, ctx) if sl.step is not None else None
                try:
                    return obj[slice(lower, upper, step)]
                except (KeyError, IndexError, TypeError):
                    return None
            idx = self._eval_node(sl, ctx)
            try:
                return obj[idx]
            except (KeyError, IndexError, TypeError):
                return None

        if isinstance(node, ast.Call):
            fn = node.func
            call_args = [self._eval_node(a, ctx) for a in node.args]
            if isinstance(fn, ast.Name) and fn.id in _SAFE_BUILTINS:
                try:
                    return _SAFE_BUILTINS[fn.id](*call_args)
                except (ValueError, TypeError):
                    return None
            if isinstance(fn, ast.Attribute) and fn.attr in _SAFE_STR_METHODS:
                target_obj = self._eval_node(fn.value, ctx)
                if target_obj is None:
                    return False if fn.attr in ("startswith", "endswith") else ""
                method = getattr(str(target_obj), fn.attr)
                try:
                    return method(*call_args)
                except (ValueError, TypeError):
                    return None
            raise ValueError("Unsupported function call in filter expression")

        raise ValueError(f"Unsupported expression construct: {type(node).__name__}")


def _eval_compare_op(op: ast.cmpop, left: Any, right: Any) -> bool:
    if isinstance(op, ast.Eq):
        return bool(left == right)
    if isinstance(op, ast.NotEq):
        return bool(left != right)
    if isinstance(op, ast.Is):
        return left is right
    if isinstance(op, ast.IsNot):
        return left is not right
    if isinstance(op, ast.In):
        if right is None:
            return False
        try:
            if isinstance(right, str) and not isinstance(left, str):
                return False if left is None else str(left) in right
            return bool(left in right)
        except TypeError:
            return False
    if isinstance(op, ast.NotIn):
        if right is None:
            return True
        try:
            if isinstance(right, str) and not isinstance(left, str):
                return True if left is None else str(left) not in right
            return bool(left not in right)
        except TypeError:
            return True

    if left is None or right is None:
        return False
    try:
        if isinstance(op, ast.Lt):
            return bool(left < right)
        if isinstance(op, ast.LtE):
            return bool(left <= right)
        if isinstance(op, ast.Gt):
            return bool(left > right)
        if isinstance(op, ast.GtE):
            return bool(left >= right)
    except TypeError:
        c_left = coerce_scalar(left)
        c_right = coerce_scalar(right)
        if type(c_left) is not type(left) or type(c_right) is not type(right):
            try:
                if isinstance(op, ast.Lt):
                    return bool(c_left < c_right)
                if isinstance(op, ast.LtE):
                    return bool(c_left <= c_right)
                if isinstance(op, ast.Gt):
                    return bool(c_left > c_right)
                if isinstance(op, ast.GtE):
                    return bool(c_left >= c_right)
            except TypeError:
                return False
        return False
    return False


def _rewrite_filter_expr(
    raw_expr: str,
) -> Tuple[str, Dict[str, Tuple[str, str]], Dict[str, str], Set[str]]:
    """Replace `{var}` / `'{var}'` tokens with unique Python identifiers before AST parsing."""
    out: List[str] = []
    placeholders: Dict[str, Tuple[str, str]] = {}
    templates: Dict[str, str] = {}
    referenced_vars: Set[str] = set()
    counter = 0
    n = len(raw_expr)
    i = 0

    while i < n:
        ch = raw_expr[i]
        if ch in ("'", '"'):
            quote = ch
            if raw_expr[i : i + 3] == ch * 3:
                quote = ch * 3
            qlen = len(quote)
            start = i
            j = i + qlen
            while j < n:
                if raw_expr[j] == "\\" and qlen in (1, 3):
                    j += 2
                    continue
                if raw_expr[j : j + qlen] == quote:
                    j += qlen
                    break
                j += 1
            literal_token = raw_expr[start:j]
            try:
                inner_val = ast.literal_eval(literal_token)
            except (SyntaxError, ValueError):
                out.append(literal_token)
                i = j
                continue
            if isinstance(inner_val, str) and "{" in inner_val and not (out and out[-1].isalpha()):
                m_exact = _PLACEHOLDER_RE.fullmatch(inner_val)
                if m_exact is not None:
                    var_name = m_exact.group(1)
                    synth = f"__ramble_q_{counter}__"
                    counter += 1
                    placeholders[synth] = ("q", var_name)
                    referenced_vars.add(var_name)
                    out.append(synth)
                    i = j
                    continue
                matches = _PLACEHOLDER_RE.findall(inner_val)
                if matches:
                    synth = f"__ramble_tpl_{counter}__"
                    counter += 1
                    templates[synth] = inner_val
                    referenced_vars.update(matches)
                    out.append(synth)
                    i = j
                    continue
            out.append(literal_token)
            i = j
            continue

        if ch == "{":
            close_idx = raw_expr.find("}", i + 1)
            if close_idx != -1:
                candidate = raw_expr[i + 1 : close_idx]
                if _IDENT_RE.match(candidate):
                    synth = f"__ramble_u_{counter}__"
                    counter += 1
                    placeholders[synth] = ("u", candidate)
                    referenced_vars.add(candidate)
                    out.append(synth)
                    i = close_idx + 1
                    continue

        out.append(ch)
        i += 1

    return "".join(out), placeholders, templates, referenced_vars


def _validate_ast_and_collect_vars(
    node: ast.AST,
    placeholders: Dict[str, Tuple[str, str]],
    templates: Dict[str, str],
    referenced_vars: Set[str],
    raw_expr: str,
) -> None:
    """Reject any unsafe/unsupported AST construct and collect bare variable identifiers."""
    if isinstance(node, ast.Expression):
        _validate_ast_and_collect_vars(
            node.body, placeholders, templates, referenced_vars, raw_expr
        )
        return

    if isinstance(node, ast.Constant):
        if isinstance(node.value, (str, bytes, int, float, bool)) or node.value is None:
            return
        logger.die(f"Unsupported literal in filter expression {raw_expr!r}: {node.value!r}")

    if isinstance(node, ast.Name):
        ident = node.id
        if ident in placeholders or ident in templates or ident in _RESERVED_NAMES:
            return
        if ident.startswith("__"):
            logger.die(f"Disallowed identifier {ident!r} in filter expression {raw_expr!r}")
        if ident not in _SAFE_BUILTINS:
            referenced_vars.add(ident)
        return

    if isinstance(node, ast.BoolOp):
        if not isinstance(node.op, (ast.And, ast.Or)):
            logger.die(f"Unsupported boolean op in filter expression {raw_expr!r}")
        for v in node.values:
            _validate_ast_and_collect_vars(v, placeholders, templates, referenced_vars, raw_expr)
        return

    if isinstance(node, ast.UnaryOp):
        if not isinstance(node.op, (ast.Not, ast.USub, ast.UAdd, ast.Invert)):
            logger.die(f"Unsupported unary op in filter expression {raw_expr!r}")
        _validate_ast_and_collect_vars(
            node.operand, placeholders, templates, referenced_vars, raw_expr
        )
        return

    if isinstance(node, ast.BinOp):
        if not isinstance(
            node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow)
        ):
            logger.die(f"Unsupported binary op in filter expression {raw_expr!r}")
        _validate_ast_and_collect_vars(
            node.left, placeholders, templates, referenced_vars, raw_expr
        )
        _validate_ast_and_collect_vars(
            node.right, placeholders, templates, referenced_vars, raw_expr
        )
        return

    if isinstance(node, ast.Compare):
        allowed_ops = (
            ast.Eq,
            ast.NotEq,
            ast.Lt,
            ast.LtE,
            ast.Gt,
            ast.GtE,
            ast.In,
            ast.NotIn,
            ast.Is,
            ast.IsNot,
        )
        for op in node.ops:
            if not isinstance(op, allowed_ops):
                logger.die(f"Unsupported comparison operator in filter expression {raw_expr!r}")
        _validate_ast_and_collect_vars(
            node.left, placeholders, templates, referenced_vars, raw_expr
        )
        for c in node.comparators:
            _validate_ast_and_collect_vars(c, placeholders, templates, referenced_vars, raw_expr)
        return

    if isinstance(node, ast.IfExp):
        for part in (node.test, node.body, node.orelse):
            _validate_ast_and_collect_vars(
                part, placeholders, templates, referenced_vars, raw_expr
            )
        return

    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        for elt in node.elts:
            _validate_ast_and_collect_vars(elt, placeholders, templates, referenced_vars, raw_expr)
        return

    if isinstance(node, ast.Subscript):
        _validate_ast_and_collect_vars(
            node.value, placeholders, templates, referenced_vars, raw_expr
        )
        sl = node.slice
        if isinstance(sl, ast.Slice):
            for bound in (sl.lower, sl.upper, sl.step):
                if bound is not None:
                    _validate_ast_and_collect_vars(
                        bound, placeholders, templates, referenced_vars, raw_expr
                    )
        else:
            _validate_ast_and_collect_vars(sl, placeholders, templates, referenced_vars, raw_expr)
        return

    if isinstance(node, ast.Call):
        if node.keywords:
            logger.die(f"Keyword arguments are not supported in filter expression {raw_expr!r}")
        fn = node.func
        if isinstance(fn, ast.Name) and fn.id in _SAFE_BUILTINS:
            for a in node.args:
                _validate_ast_and_collect_vars(
                    a, placeholders, templates, referenced_vars, raw_expr
                )
            return
        if isinstance(fn, ast.Attribute):
            if fn.attr.startswith("_") or fn.attr not in _SAFE_STR_METHODS:
                logger.die(f"Disallowed method call {fn.attr!r} in filter expression {raw_expr!r}")
            _validate_ast_and_collect_vars(
                fn.value, placeholders, templates, referenced_vars, raw_expr
            )
            for a in node.args:
                _validate_ast_and_collect_vars(
                    a, placeholders, templates, referenced_vars, raw_expr
                )
            return
        logger.die(f"Disallowed call in filter expression {raw_expr!r}")

    logger.die(f"Unsupported construct {type(node).__name__} in filter expression {raw_expr!r}")


def compile_filter_expr(raw_expr: str) -> CompiledFilterExpr:
    """Compile a `--where` / `--exclude-where` expression into a validated AST evaluator."""
    stripped = raw_expr.strip()
    if not stripped:
        logger.die("Empty filter expression is not allowed")
    rewritten, placeholders, templates, referenced_vars = _rewrite_filter_expr(stripped)
    try:
        tree = ast.parse(rewritten, mode="eval")
    except SyntaxError as exc:
        logger.die(f"Invalid filter expression {raw_expr!r}: {exc}")
    _validate_ast_and_collect_vars(tree, placeholders, templates, referenced_vars, raw_expr)
    return CompiledFilterExpr(stripped, tree, placeholders, templates, referenced_vars)


def parse_params_dict(raw_params: Any) -> Dict[str, Any]:
    if isinstance(raw_params, dict):
        return raw_params
    if isinstance(raw_params, str) and raw_params.strip():
        try:
            parsed = json.loads(raw_params)
            if isinstance(parsed, dict):
                return parsed
        except ValueError:
            return {}
    return {}


def extract_tags_from_value(raw_tags: Any) -> Set[str]:
    out: Set[str] = set()
    if raw_tags is None:
        return out
    if isinstance(raw_tags, str):
        s = raw_tags.strip()
        if not s:
            return out
        try:
            parsed = json.loads(s)
        except ValueError:
            out.add(s)
            return out
        return extract_tags_from_value(parsed)
    if isinstance(raw_tags, dict):
        for k, v in raw_tags.items():
            if v is not None and str(v):
                out.add(str(v))
            ks = str(k)
            if ks and not _AUTO_TAG_KEY_RE.match(ks):
                out.add(ks)
        return out
    if isinstance(raw_tags, (list, tuple, set)):
        for item in raw_tags:
            if isinstance(item, (list, tuple)) and len(item) == 2:
                ks, vs = str(item[0]), str(item[1])
                if vs:
                    out.add(vs)
                if ks and not _AUTO_TAG_KEY_RE.match(ks):
                    out.add(ks)
            elif item is not None and str(item):
                out.add(str(item))
    return out


def build_base_run_ctx(row: Dict[str, Any]) -> Tuple[Dict[str, Any], Set[str]]:
    """Build the cheap per-run filter context from a Lakehouse `runs` row (no CAS I/O)."""
    run_id = str(row.get("run_id") or "")
    app_raw, wl_raw, leaf, namespace = strip_experiment_parts(
        row.get("application"),
        row.get("workload"),
        row.get("experiment_name"),
        run_id,
    )
    status = str(row.get("status") or "")
    ctx: Dict[str, Any] = {
        "run_id": run_id,
        "campaign_id": str(row.get("campaign_id") or ""),
        "application": app_raw,
        "application_name": app_raw,
        "workload": wl_raw,
        "workload_name": wl_raw,
        "experiment_name": leaf,
        "experiment_namespace": namespace,
        "system": str(row.get("system") or ""),
        "env_hash": str(row.get("env_hash") or ""),
        "status": status,
        "experiment_status": status,
        "attempts": int(row.get("attempts") or 0),
        "materialize_mode": row.get("materialize_mode"),
    }

    params = parse_params_dict(row.get("params"))
    for k, v in params.items():
        ctx[str(k)] = coerce_scalar(v)

    if "repeat_index" not in ctx:
        rm = _REPEAT_SUFFIX_RE.search(leaf)
        if rm is not None:
            ctx["repeat_index"] = int(rm.group(1))

    if "n_ranks" not in ctx and "n_nodes" in ctx and "processes_per_node" in ctx:
        nn = ctx["n_nodes"]
        ppn = ctx["processes_per_node"]
        if (
            isinstance(nn, (int, float))
            and not isinstance(nn, bool)
            and isinstance(ppn, (int, float))
            and not isinstance(ppn, bool)
        ):
            prod = nn * ppn
            ctx["n_ranks"] = int(prod) if isinstance(nn, int) and isinstance(ppn, int) else prod

    tags_set = extract_tags_from_value(row.get("tags"))
    if tags_set:
        ctx["tags"] = sorted(tags_set)
    return ctx, tags_set


def build_experiment_ir_ctx(
    exp: Any,
    *,
    status: str = "STAGING",
) -> Tuple[Dict[str, Any], Set[str]]:
    """Build per-experiment filter context directly from an in-memory `ExperimentIR`."""
    run_id = str(exp.run_id)
    app_raw, wl_raw, leaf, namespace = strip_experiment_parts(
        exp.workload.application,
        exp.workload.name,
        exp.name,
        run_id,
    )
    ctx: Dict[str, Any] = {
        "run_id": run_id,
        "campaign_id": str(exp.campaign_id),
        "application": app_raw,
        "application_name": app_raw,
        "workload": wl_raw,
        "workload_name": wl_raw,
        "experiment_name": leaf,
        "experiment_namespace": namespace,
        "system": str(exp.system.name),
        "env_hash": str(exp.env_hash),
        "status": status,
        "experiment_status": status,
    }

    wl_vars = getattr(exp.workload, "variables", None) or {}
    for k, v in wl_vars.items():
        ks = str(k)
        if ks not in ("experiment_name", "experiment_namespace"):
            ctx[ks] = coerce_scalar(v)

    raw_params = exp.params.to_dict() if hasattr(exp.params, "to_dict") else dict(exp.params)
    for k, v in raw_params.items():
        ctx[str(k)] = coerce_scalar(v)

    if "repeat_index" not in ctx:
        rm = _REPEAT_SUFFIX_RE.search(leaf)
        if rm is not None:
            ctx["repeat_index"] = int(rm.group(1))

    if "n_ranks" not in ctx and "n_nodes" in ctx and "processes_per_node" in ctx:
        nn = ctx["n_nodes"]
        ppn = ctx["processes_per_node"]
        if (
            isinstance(nn, (int, float))
            and not isinstance(nn, bool)
            and isinstance(ppn, (int, float))
            and not isinstance(ppn, bool)
        ):
            prod = nn * ppn
            ctx["n_ranks"] = int(prod) if isinstance(nn, int) and isinstance(ppn, int) else prod

    tags_set: Set[str] = set()
    if getattr(exp, "tags", None):
        tags_set.update(extract_tags_from_value(dict(exp.tags)))
    for wt in getattr(exp.workload, "tags", ()) or ():
        if wt is not None and str(wt):
            tags_set.add(str(wt))
    ctx["tags"] = sorted(tags_set)
    return ctx, tags_set


class LazyCASIRCache:
    """Lazy raw-JSON reader for `ExperimentIR` blobs in CAS (with campaign table fallback)."""

    def __init__(self, catalog: Any, cas_root: Optional[Path]) -> None:
        self._catalog = catalog
        self._cas_root = cas_root
        self._registry: Any = None
        self._normalize_hex: Any = None
        self._by_digest: Dict[str, Optional[Dict[str, Any]]] = {}
        self._by_campaign: Dict[str, Dict[str, Dict[str, Any]]] = {}

    def _ensure_registry(self) -> Any:
        if self._registry is None and self._cas_root is not None:
            from ramble.artifacts import HybridArtifactRegistry
            from ramble.artifacts.cas import normalize_sha256_hex

            self._normalize_hex = normalize_sha256_hex
            self._registry = HybridArtifactRegistry(cas_root=self._cas_root)
        return self._registry

    def get_raw_ir(self, row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        ir_sha = row.get("ir_sha256")
        if ir_sha and self._cas_root is not None:
            reg = self._ensure_registry()
            if reg is not None:
                try:
                    digest = self._normalize_hex(str(ir_sha))
                except ValueError:
                    digest = ""
                if digest:
                    if digest in self._by_digest:
                        return self._by_digest[digest]
                    if reg.cas.exists(digest):
                        try:
                            parsed = json.loads(reg.get_cas(digest).decode("utf-8"))
                            if isinstance(parsed, dict):
                                self._by_digest[digest] = parsed
                                return parsed
                        except (OSError, UnicodeDecodeError, ValueError):
                            pass
                    self._by_digest[digest] = None

        if self._catalog is None:
            return None
        cid = str(row.get("campaign_id") or "")
        rid = str(row.get("run_id") or "")
        if not cid or not rid:
            return None
        if cid not in self._by_campaign:
            by_run: Dict[str, Dict[str, Any]] = {}
            c_rows = self._catalog.query(
                "SELECT ir_json FROM campaigns WHERE campaign_id = ?", (cid,)
            )
            for cr in c_rows:
                raw_json = cr.get("ir_json")
                if raw_json and raw_json != "{}":
                    try:
                        cdoc = json.loads(str(raw_json))
                    except ValueError:
                        continue
                    for exp_dict in cdoc.get("experiments") or ():
                        if isinstance(exp_dict, dict) and exp_dict.get("run_id"):
                            by_run[str(exp_dict["run_id"])] = exp_dict
                    if by_run:
                        break
            self._by_campaign[cid] = by_run
        return self._by_campaign[cid].get(rid)


def enrich_ctx_from_ir(
    ctx: Dict[str, Any],
    tags_set: Set[str],
    ir_doc: Dict[str, Any],
) -> None:
    """Merge lazy CAS `ExperimentIR` workload variables and tags into `ctx`/`tags_set`."""
    wl = ir_doc.get("workload")
    if isinstance(wl, dict):
        wl_vars = wl.get("variables")
        if isinstance(wl_vars, dict):
            for k, v in wl_vars.items():
                ks = str(k)
                if ks not in ctx:
                    ctx[ks] = coerce_scalar(v)
        wl_tags = wl.get("tags")
        if isinstance(wl_tags, list):
            for t in wl_tags:
                if t is not None and str(t):
                    tags_set.add(str(t))
    ir_params = ir_doc.get("params")
    if isinstance(ir_params, dict):
        for k, v in ir_params.items():
            ks = str(k)
            if ks not in ctx:
                ctx[ks] = coerce_scalar(v)
    ir_tags = ir_doc.get("tags")
    if ir_tags is not None:
        tags_set.update(extract_tags_from_value(ir_tags))
    ctx["tags"] = sorted(tags_set)


def has_any_filter_args(args: Any, *, include_env_filter_group: bool = False) -> bool:
    """Return True if any standard Ramble filter flag is present on `args`."""
    explicit = bool(
        getattr(args, "where", None)
        or getattr(args, "exclude_where", None)
        or getattr(args, "filter_tags", None)
        or getattr(args, "filter_group", None)
        or getattr(args, "exclude_filter_group", None)
    )
    if explicit:
        return True
    return bool(include_env_filter_group and os.environ.get("RAMBLE_ACTIVE_FILTER_GROUP"))


def resolve_filters(args: Any, *, ws: Any = None) -> Tuple[List[str], List[str], Set[str]]:
    """Flatten `--where`, `--exclude-where`, `--filter-tags`, and filter group flags."""
    import ramble.filters

    where_raw = getattr(args, "where", None)
    where_copy: Optional[List[List[str]]] = (
        [list(group) for group in where_raw] if where_raw else None
    )
    resolved_where = ramble.filters.resolve_and_apply_filter_groups(args, where_copy)
    filters = ramble.filters.Filters(
        include_where_filters=resolved_where,
        exclude_where_filters=getattr(args, "exclude_where", None),
        tags=getattr(args, "filter_tags", None),
    )
    return (
        list(filters.include_where or ()),
        list(filters.exclude_where or ()),
        set(filters.tags or ()),
    )


def filter_lakehouse_runs_with_ctx(
    rows: Sequence[Dict[str, Any]],
    args: Any,
    *,
    ws: Any = None,
    catalog: Any = None,
    cas_root: Optional[Path] = None,
) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """Filter Lakehouse `runs` rows and return matched `(row, ctx)` pairs."""
    include_exprs, exclude_exprs, required_tags = resolve_filters(args, ws=ws)
    compiled_includes = [compile_filter_expr(e) for e in include_exprs]
    compiled_excludes = [compile_filter_expr(e) for e in exclude_exprs]

    referenced_vars: Set[str] = set()
    for ce in compiled_includes:
        referenced_vars.update(ce.referenced_vars)
    for ce in compiled_excludes:
        referenced_vars.update(ce.referenced_vars)

    ir_cache = LazyCASIRCache(catalog, cas_root)
    matched: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []

    for row in rows:
        ctx, tags_set = build_base_run_ctx(row)
        enriched = False

        if referenced_vars:
            missing_vars = [v for v in referenced_vars if v not in ctx]
            if missing_vars:
                ir_doc = ir_cache.get_raw_ir(row)
                if ir_doc is not None:
                    enrich_ctx_from_ir(ctx, tags_set, ir_doc)
                    enriched = True

        if compiled_includes and not all(ce.evaluate(ctx) for ce in compiled_includes):
            continue

        if compiled_excludes and any(ce.evaluate(ctx) for ce in compiled_excludes):
            continue

        if required_tags:
            if not required_tags.issubset(tags_set) and not enriched:
                ir_doc = ir_cache.get_raw_ir(row)
                if ir_doc is not None:
                    enrich_ctx_from_ir(ctx, tags_set, ir_doc)
            if not required_tags.issubset(tags_set):
                continue

        matched.append((row, ctx))

    return matched


def filter_lakehouse_runs(
    rows: Sequence[Dict[str, Any]],
    args: Any,
    *,
    ws: Any = None,
    catalog: Any = None,
    cas_root: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Filter Lakehouse `runs` rows using Ramble's standard CLI filter flags."""
    return [
        row
        for row, _ in filter_lakehouse_runs_with_ctx(
            rows,
            args,
            ws=ws,
            catalog=catalog,
            cas_root=cas_root,
        )
    ]


def filter_campaign_experiments(
    campaign_ir: Any,
    args: Any,
    *,
    ws: Any = None,
    run_status_by_id: Optional[Dict[str, str]] = None,
) -> List[Any]:
    """Filter `campaign_ir.experiments` directly in memory using Ramble CLI filter flags."""
    include_exprs, exclude_exprs, required_tags = resolve_filters(args, ws=ws)
    compiled_includes = [compile_filter_expr(e) for e in include_exprs]
    compiled_excludes = [compile_filter_expr(e) for e in exclude_exprs]

    if not compiled_includes and not compiled_excludes and not required_tags:
        return list(campaign_ir.experiments)

    status_map = run_status_by_id or {}
    matched: List[Any] = []
    for exp in campaign_ir.experiments:
        status = str(status_map.get(str(exp.run_id), "STAGING"))
        ctx, tags_set = build_experiment_ir_ctx(exp, status=status)

        if compiled_includes and not all(ce.evaluate(ctx) for ce in compiled_includes):
            continue
        if compiled_excludes and any(ce.evaluate(ctx) for ce in compiled_excludes):
            continue
        if required_tags and not required_tags.issubset(tags_set):
            continue
        matched.append(exp)
    return matched
