# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""All 6 built-in AssertionEvaluator implementations + safe AST formula evaluator (ADR-13)."""

from __future__ import annotations

import ast
import fnmatch
import hashlib
import importlib
import inspect
import json
import math
import operator
import re
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ramble.ir import (
    IR_SCHEMA_VERSION,
    AssertionIR,
    AssertionKind,
    BaselineSourceKind,
)
from ramble.verify.models import (
    AssertionResult,
    AssertionStatus,
    VerificationConfigError,
    VerificationContext,
    map_condition_to_status,
)
from ramble.verify.stats import (
    SummaryStats,
    benjamini_hochberg_adjust,
    iqr_anomaly_filter,
    run_statistical_comparison,
)
from ramble.verify.v1_readers import (
    evaluate_safe_predicate,
    get_v1_results_reader,
)

# ---------------------------------------------------------------------------
# Safe AST Formula Evaluator (Never Uses Unsandboxed eval())
# ---------------------------------------------------------------------------

_SAFE_BIN_OPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_SAFE_UNARY_OPS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
    ast.Not: operator.not_,
}

_SAFE_CMP_OPS: dict[type[ast.cmpop], Callable[[Any, Any], bool]] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
}

_SAFE_FUNCS: dict[str, Callable[..., Any]] = {
    "abs": abs,
    "min": min,
    "max": max,
    "round": round,
    "float": float,
    "int": int,
    "len": len,
    "isnan": math.isnan,
    "isfinite": math.isfinite,
    "isinf": math.isinf,
    "sqrt": math.sqrt,
    "log": math.log,
    "exp": math.exp,
}

_PLACEHOLDER_RE = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")


def safe_eval_formula(expression: str, variables: Mapping[str, Any]) -> Any:
    """Safely evaluate arithmetic/comparison expressions via Python AST whitelist.

    Supports `{var}` template placeholders (e.g., `"{value} >= 1200.0"`) and rejects
    attribute access, imports, lambdas, comprehensions, and non-whitelisted calls.
    """
    normalized = _PLACEHOLDER_RE.sub(r"\1", expression.strip())
    if not normalized:
        raise VerificationConfigError("Empty formula expression")
    try:
        tree = ast.parse(normalized, mode="eval")
    except SyntaxError as exc:
        raise VerificationConfigError(f"Invalid formula syntax {expression!r}: {exc}") from exc

    def _eval(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float, str, bool)) or node.value is None:
                return node.value
            raise VerificationConfigError(f"Disallowed constant type: {type(node.value).__name__}")
        if isinstance(node, ast.Name):
            if node.id in variables:
                return variables[node.id]
            raise VerificationConfigError(f"Unknown variable in formula: {node.id!r}")
        if isinstance(node, ast.UnaryOp):
            op = _SAFE_UNARY_OPS.get(type(node.op))
            if op is None:
                raise VerificationConfigError(
                    f"Disallowed unary operator: {type(node.op).__name__}"
                )
            return op(_eval(node.operand))
        if isinstance(node, ast.BinOp):
            op = _SAFE_BIN_OPS.get(type(node.op))
            if op is None:
                raise VerificationConfigError(
                    f"Disallowed binary operator: {type(node.op).__name__}"
                )
            return op(_eval(node.left), _eval(node.right))
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                val: Any = True
                for v in node.values:
                    val = _eval(v)
                    if not val:
                        return val
                return val
            if isinstance(node.op, ast.Or):
                val = False
                for v in node.values:
                    val = _eval(v)
                    if val:
                        return val
                return val
            raise VerificationConfigError(f"Disallowed boolean op: {type(node.op).__name__}")
        if isinstance(node, ast.Compare):
            left = _eval(node.left)
            for cmp_op, comparator in zip(node.ops, node.comparators):
                fn = _SAFE_CMP_OPS.get(type(cmp_op))
                if fn is None:
                    raise VerificationConfigError(
                        f"Disallowed comparison operator: {type(cmp_op).__name__}"
                    )
                right = _eval(comparator)
                if not fn(left, right):
                    return False
                left = right
            return True
        if isinstance(node, (ast.List, ast.Tuple)):
            return [_eval(elt) for elt in node.elts]
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_FUNCS:
                raise VerificationConfigError("Disallowed function call in formula")
            if node.keywords:
                raise VerificationConfigError("Keyword arguments not allowed in formula calls")
            fn = _SAFE_FUNCS[node.func.id]
            return fn(*(_eval(arg) for arg in node.args))
        raise VerificationConfigError(f"Disallowed AST node in formula: {type(node).__name__}")

    return _eval(tree)


# ---------------------------------------------------------------------------
# Helpers for Metric / Parameter Extraction
# ---------------------------------------------------------------------------


def _extract_run_field(run: Mapping[str, Any], key: str) -> Any:
    if key in run:
        return run[key]
    if key.startswith("params."):
        sub = key[len("params.") :]
        params = run.get("params", {})
        if isinstance(params, str):
            try:
                params = json.loads(params)
            except json.JSONDecodeError:
                params = {}
        if isinstance(params, Mapping) and sub in params:
            return params[sub]
        return run.get(sub)
    if key.startswith("metrics."):
        sub = key[len("metrics.") :]
        metrics = run.get("metrics", {})
        if isinstance(metrics, Mapping) and sub in metrics:
            return metrics[sub]
    params = run.get("params", {})
    if isinstance(params, Mapping) and key in params:
        return params[key]
    metrics = run.get("metrics", {})
    if isinstance(metrics, Mapping) and key in metrics:
        return metrics[key]
    return None


def _extract_run_metric(run: Mapping[str, Any], metric_name: str) -> float | None:
    metrics = run.get("metrics", {})
    if isinstance(metrics, Mapping) and metric_name in metrics:
        val = metrics[metric_name]
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return float(val)
    val = run.get(metric_name)
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    return None


def _format_group_suffix(group_by: Sequence[str], group_key: tuple[Any, ...]) -> str:
    if not group_by:
        return ""
    parts = []
    for k, v in zip(group_by, group_key):
        short_k = k[len("params.") :] if k.startswith("params.") else k
        parts.append(f"{short_k}={v}")
    return "[" + ",".join(parts) + "]"


# ---------------------------------------------------------------------------
# 1. StringAssertionEvaluator (v1 compat: mode="string")
# ---------------------------------------------------------------------------


class StringAssertionEvaluator:
    """Line-streaming regex assertion evaluator (v1 `string` + `anti_match`)."""

    kind = AssertionKind.STRING.value

    def _resolve_file(self, file_path: str | None, ctx: VerificationContext) -> Path:
        raw = file_path or "{log_file}"
        rendered = _PLACEHOLDER_RE.sub(
            lambda m: str(ctx.variables.get(m.group(1), m.group(0))), raw
        )
        p = Path(rendered)
        if not p.is_absolute() and ctx.run_dir is not None:
            p = ctx.run_dir / p
        return p

    def evaluate(self, assertion: AssertionIR, ctx: VerificationContext) -> list[AssertionResult]:
        if assertion.match_regex is None and assertion.anti_match is None:
            raise VerificationConfigError(
                f"String assertion '{assertion.name}' requires match_regex or anti_match"
            )
        target = self._resolve_file(assertion.file_path, ctx)
        if not target.exists():
            status = map_condition_to_status(False, assertion.severity)
            return [
                AssertionResult(
                    schema_version=IR_SCHEMA_VERSION,
                    campaign_id=ctx.campaign_id,
                    run_id=ctx.run_id,
                    assertion_name=assertion.name,
                    assertion_type=self.kind,
                    scope=assertion.scope.value,  # type: ignore[arg-type]
                    status=status,
                    observed=None,
                    expected=assertion.match_regex or f"!{assertion.anti_match}",
                    message=f"Target log file not found: {target}",
                    test_method="string",
                    source_location=ctx.source_location,
                )
            ]

        match_re = re.compile(assertion.match_regex) if assertion.match_regex is not None else None
        anti_re = re.compile(assertion.anti_match) if assertion.anti_match is not None else None
        match_mode = str(assertion.params.get("match_mode", "first"))

        match_hits = 0
        anti_hits = 0
        first_match_line: str | None = None
        first_anti_line: str | None = None

        with open(target, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if anti_re is not None and anti_re.search(line):
                    anti_hits += 1
                    if first_anti_line is None:
                        first_anti_line = line.strip()[:120]
                    if match_mode == "first":
                        break
                if match_re is not None and match_re.search(line):
                    match_hits += 1
                    if first_match_line is None:
                        first_match_line = line.strip()[:120]
                    if match_mode == "first" and anti_re is None:
                        break

        match_ok = True if match_re is None else (match_hits > 0)
        anti_ok = True if anti_re is None else (anti_hits == 0)
        met = match_ok and anti_ok
        status = map_condition_to_status(met, assertion.severity)

        if not anti_ok:
            msg = f"anti_match '{assertion.anti_match}' matched ({anti_hits}x): {first_anti_line}"
        elif not match_ok:
            msg = f"match_regex '{assertion.match_regex}' not found in {target.name}"
        else:
            msg = f"String assertion passed (matches={match_hits}, anti_matches={anti_hits})"

        return [
            AssertionResult(
                schema_version=IR_SCHEMA_VERSION,
                campaign_id=ctx.campaign_id,
                run_id=ctx.run_id,
                assertion_name=assertion.name,
                assertion_type=self.kind,
                scope=assertion.scope.value,  # type: ignore[arg-type]
                status=status,
                observed=first_anti_line if not anti_ok else first_match_line,
                expected=assertion.match_regex or f"NOT({assertion.anti_match})",
                message=msg,
                test_method="string",
                source_location=ctx.source_location,
                diagnostics={
                    "file": str(target),
                    "match_hits": match_hits,
                    "anti_hits": anti_hits,
                    "match_mode": match_mode,
                },
            )
        ]


# ---------------------------------------------------------------------------
# 2. FomComparisonEvaluator (v1 compat: mode="fom_comparison")
# ---------------------------------------------------------------------------


class FomComparisonEvaluator:
    """Safe AST formula evaluator over extracted FOMs (v1 `fom_comparison`)."""

    kind = AssertionKind.FOM_COMPARISON.value

    def _find_matching_foms(
        self,
        fom_name_glob: str,
        fom_context_glob: str | None,
        metrics_summary: Mapping[str, Any],
    ) -> list[tuple[str, str, Any]]:
        matches: list[tuple[str, str, Any]] = []
        ctx_pat = fom_context_glob or "*"
        for key, val in metrics_summary.items():
            if isinstance(val, Mapping) and "value" not in val:
                # Nested {context: {fom_name: val_or_dict}}
                if fnmatch.fnmatch(str(key), ctx_pat):
                    for fname, fval in val.items():
                        if fnmatch.fnmatch(str(fname), fom_name_glob):
                            actual = (
                                fval["value"]
                                if isinstance(fval, Mapping) and "value" in fval
                                else fval
                            )
                            matches.append((str(key), str(fname), actual))
            elif isinstance(key, tuple) and len(key) == 2:
                ckey, fname = str(key[0]), str(key[1])
                if fnmatch.fnmatch(ckey, ctx_pat) and fnmatch.fnmatch(fname, fom_name_glob):
                    actual = val["value"] if isinstance(val, Mapping) and "value" in val else val
                    matches.append((ckey, fname, actual))
            else:
                # Flat {fom_name: value}
                if (
                    fom_context_glob is None or fom_context_glob in ("*", "null")
                ) and fnmatch.fnmatch(str(key), fom_name_glob):
                    actual = val["value"] if isinstance(val, Mapping) and "value" in val else val
                    matches.append(("null", str(key), actual))
        return matches

    def evaluate(self, assertion: AssertionIR, ctx: VerificationContext) -> list[AssertionResult]:
        fom_name = assertion.fom_name or assertion.target_metric
        expr = assertion.fom_expression
        if not fom_name or not expr:
            raise VerificationConfigError(
                f"fom_comparison '{assertion.name}' requires fom_name and fom_expression"
            )
        matched = self._find_matching_foms(fom_name, assertion.fom_context, ctx.metrics_summary)
        if not matched:
            status = map_condition_to_status(False, assertion.severity)
            return [
                AssertionResult(
                    schema_version=IR_SCHEMA_VERSION,
                    campaign_id=ctx.campaign_id,
                    run_id=ctx.run_id,
                    assertion_name=assertion.name,
                    assertion_type=self.kind,
                    scope=assertion.scope.value,  # type: ignore[arg-type]
                    status=status,
                    metric_name=fom_name,
                    observed=None,
                    expected=expr,
                    message=f"No FOM matched name={fom_name!r}, context={assertion.fom_context!r}",
                    test_method="fom_comparison",
                    source_location=ctx.source_location,
                )
            ]

        all_ok = True
        failed_msg = ""
        last_val: Any = None
        for ckey, fname, raw_val in matched:
            val: Any = raw_val
            if isinstance(raw_val, str):
                try:
                    val = float(raw_val)
                except ValueError:
                    val = raw_val
            last_val = val
            eval_vars = dict(ctx.variables)
            eval_vars["value"] = val
            ok = bool(safe_eval_formula(expr, eval_vars))
            if not ok:
                all_ok = False
                failed_msg = f"FOM {ckey}.{fname}={val!r} failed formula {expr!r}"
                break

        status = map_condition_to_status(all_ok, assertion.severity)
        obs: float | str | None = (
            float(last_val)
            if isinstance(last_val, (int, float)) and not isinstance(last_val, bool)
            else (str(last_val) if last_val is not None else None)
        )
        return [
            AssertionResult(
                schema_version=IR_SCHEMA_VERSION,
                campaign_id=ctx.campaign_id,
                run_id=ctx.run_id,
                assertion_name=assertion.name,
                assertion_type=self.kind,
                scope=assertion.scope.value,  # type: ignore[arg-type]
                status=status,
                metric_name=fom_name,
                observed=obs,
                expected=expr,
                message="FOM comparison passed" if all_ok else failed_msg,
                test_method="fom_comparison",
                source_location=ctx.source_location,
                diagnostics={"matched_count": len(matched)},
            )
        ]


# ---------------------------------------------------------------------------
# 3. ApplicationFunctionEvaluator (v1 compat: mode="application_function")
# ---------------------------------------------------------------------------


class ApplicationFunctionEvaluator:
    """Invokes legacy `ApplicationBase.evaluate_success()` or registered callable."""

    kind = AssertionKind.APPLICATION_FUNCTION.value

    def _resolve_callable(self, ref: str, ctx: VerificationContext) -> Callable[..., Any]:
        if ref in ctx.callable_registry:
            return ctx.callable_registry[ref]
        if ":" in ref:
            mod_name, attr_name = ref.split(":", 1)
            mod = importlib.import_module(mod_name)
            fn = getattr(mod, attr_name)
            if callable(fn):
                return fn
        raise VerificationConfigError(f"Cannot resolve application_function callable_ref: {ref!r}")

    def evaluate(self, assertion: AssertionIR, ctx: VerificationContext) -> list[AssertionResult]:
        fn: Callable[..., Any] | None = None
        if assertion.callable_ref:
            fn = self._resolve_callable(assertion.callable_ref, ctx)
        elif ctx.app_instance is not None and hasattr(ctx.app_instance, "evaluate_success"):
            fn = ctx.app_instance.evaluate_success
        else:
            raise VerificationConfigError(
                f"application_function '{assertion.name}' requires "
                "app_instance.evaluate_success() or callable_ref"
            )

        sig = inspect.signature(fn)
        params = [
            p
            for p in sig.parameters.values()
            if p.kind
            in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        raw_res = fn(ctx) if len(params) >= 1 else fn()
        met = bool(raw_res)
        status = map_condition_to_status(met, assertion.severity)
        return [
            AssertionResult(
                schema_version=IR_SCHEMA_VERSION,
                campaign_id=ctx.campaign_id,
                run_id=ctx.run_id,
                assertion_name=assertion.name,
                assertion_type=self.kind,
                scope=assertion.scope.value,  # type: ignore[arg-type]
                status=status,
                observed=str(met),
                expected="True",
                message=(
                    "application_function returned True"
                    if met
                    else "application_function returned False"
                ),
                test_method="application_function",
                source_location=ctx.source_location,
            )
        ]


# ---------------------------------------------------------------------------
# 4. NumericalDiffEvaluator (`numerical_diff`)
# ---------------------------------------------------------------------------


def _sha256_file_streaming(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return f"sha256:{h.hexdigest()}"


def _flatten_numeric(obj: Any) -> list[float]:
    if isinstance(obj, (int, float)) and not isinstance(obj, bool):
        return [float(obj)]
    if isinstance(obj, (list, tuple)):
        out: list[float] = []
        for item in obj:
            out.extend(_flatten_numeric(item))
        return out
    try:
        import numpy as np

        if isinstance(obj, np.ndarray):
            return [float(x) for x in obj.ravel().tolist()]
    except ImportError:
        pass
    raise VerificationConfigError(
        f"Unsupported numerical array payload type: {type(obj).__name__}"
    )


def _compare_elementwise_sequences(
    obs: Sequence[float],
    ref: Sequence[float],
    *,
    atol: float,
    rtol: float,
    nan_equal: bool,
    bitwise_exact: bool,
    max_l2_rel_err: float | None,
    max_outlier_fraction: float,
) -> tuple[bool, dict[str, Any]]:
    if len(obs) != len(ref):
        return False, {"error": f"Shape/length mismatch: observed={len(obs)} vs ref={len(ref)}"}
    n = len(obs)
    if n == 0:
        return True, {"count": 0, "max_abs_err": 0.0, "max_rel_err": 0.0, "l2_rel_err": 0.0}

    max_abs = 0.0
    max_rel = 0.0
    sq_diff_sum = 0.0
    sq_ref_sum = 0.0
    sq_obs_sum = 0.0
    dot_sum = 0.0
    outliers = 0

    for x, r in zip(obs, ref):
        if math.isnan(x) or math.isnan(r):
            if nan_equal and math.isnan(x) and math.isnan(r):
                continue
            outliers += 1
            max_abs = float("inf")
            continue
        if math.isinf(x) or math.isinf(r):
            if x == r:
                continue
            outliers += 1
            max_abs = float("inf")
            continue
        diff = abs(x - r)
        if bitwise_exact:
            if x != r:
                outliers += 1
        else:
            if diff > atol + rtol * abs(r):
                outliers += 1
        if diff > max_abs:
            max_abs = diff
        rel = diff / (abs(r) + 1e-30)
        if rel > max_rel:
            max_rel = rel
        sq_diff_sum += diff * diff
        sq_ref_sum += r * r
        sq_obs_sum += x * x
        dot_sum += x * r

    l2_rel = math.sqrt(sq_diff_sum) / (math.sqrt(sq_ref_sum) + 1e-30)
    cos_sim = (
        dot_sum / (math.sqrt(sq_obs_sum) * math.sqrt(sq_ref_sum))
        if (sq_obs_sum > 0.0 and sq_ref_sum > 0.0)
        else 1.0
    )
    outlier_frac = outliers / n
    passed = outlier_frac <= max_outlier_fraction
    if max_l2_rel_err is not None and l2_rel > max_l2_rel_err:
        passed = False
    return passed, {
        "count": n,
        "max_abs_err": max_abs,
        "max_rel_err": max_rel,
        "l2_rel_err": l2_rel,
        "cosine_similarity": cos_sim,
        "outlier_count": outliers,
        "outlier_fraction": outlier_frac,
    }


class NumericalDiffEvaluator:
    """Numerical correctness evaluator (scalar, array/tensor, HDF5, bitwise, eval_suite)."""

    kind = AssertionKind.NUMERICAL_DIFF.value

    def _load_array_from_path(self, path: Path) -> Any:
        suffix = path.suffix.lower()
        if suffix == ".json":
            return json.loads(path.read_text(encoding="utf-8"))
        if suffix in (".npy", ".npz"):
            try:
                import numpy as np
            except ImportError as exc:
                raise VerificationConfigError("Comparing .npy/.npz arrays requires numpy") from exc
            loaded = np.load(path)
            if isinstance(loaded, np.ndarray):
                return loaded
            # .npz archive: return first array
            keys = list(loaded.files)
            return loaded[keys[0]] if keys else []
        raise VerificationConfigError(f"Unsupported array file format: {path}")

    def _eval_hdf5(
        self,
        obs_path: Path,
        ref_path: Path,
        datasets: Sequence[str],
        *,
        atol: float,
        rtol: float,
        nan_equal: bool,
        max_l2_rel_err: float | None,
        max_outlier_fraction: float,
        chunk_bytes: int,
    ) -> tuple[bool, dict[str, Any]]:
        try:
            import h5py  # type: ignore[import-not-found]
            import numpy as np
        except ImportError as exc:
            raise VerificationConfigError(
                "HDF5 numerical_diff requires optional dependencies 'h5py' and 'numpy' "
                "(pip install 'ramble[analysis]')."
            ) from exc

        overall_ok = True
        ds_reports: dict[str, Any] = {}
        with h5py.File(obs_path, "r") as f_obs, h5py.File(ref_path, "r") as f_ref:
            ds_names = list(datasets) if datasets else list(f_ref.keys())
            for ds_name in ds_names:
                d_obs = f_obs[ds_name]
                d_ref = f_ref[ds_name]
                if d_obs.shape != d_ref.shape:
                    overall_ok = False
                    ds_reports[ds_name] = {"error": f"shape {d_obs.shape} != {d_ref.shape}"}
                    continue
                total_elems = int(math.prod(d_obs.shape)) if d_obs.shape else 1
                itemsize = max(1, int(d_obs.dtype.itemsize))
                # Slice along axis 0 keeping chunk memory <= chunk_bytes
                row_elems = max(1, int(math.prod(d_obs.shape[1:])) if len(d_obs.shape) > 1 else 1)
                rows_per_chunk = max(1, chunk_bytes // (row_elems * itemsize * 2))
                n_axis0 = d_obs.shape[0] if d_obs.shape else 1

                max_abs = 0.0
                sq_diff = 0.0
                sq_ref = 0.0
                outliers = 0

                for start in range(0, n_axis0, rows_per_chunk):
                    end = min(n_axis0, start + rows_per_chunk)
                    a = np.asarray(d_obs[start:end], dtype=np.float64)
                    b = np.asarray(d_ref[start:end], dtype=np.float64)
                    diff = np.abs(a - b)
                    if nan_equal:
                        both_nan = np.isnan(a) & np.isnan(b)
                        viol = ~both_nan & (
                            np.isnan(a) | np.isnan(b) | (diff > atol + rtol * np.abs(b))
                        )
                    else:
                        viol = np.isnan(a) | np.isnan(b) | (diff > atol + rtol * np.abs(b))
                    outliers += int(np.sum(viol))
                    finite_diff = np.where(np.isfinite(diff), diff, 0.0)
                    max_abs = max(max_abs, float(np.max(finite_diff)) if finite_diff.size else 0.0)
                    sq_diff += float(np.sum(finite_diff * finite_diff))
                    finite_b = np.where(np.isfinite(b), b, 0.0)
                    sq_ref += float(np.sum(finite_b * finite_b))

                l2_rel = math.sqrt(sq_diff) / (math.sqrt(sq_ref) + 1e-30)
                outlier_frac = outliers / max(1, total_elems)
                ds_ok = outlier_frac <= max_outlier_fraction and (
                    max_l2_rel_err is None or l2_rel <= max_l2_rel_err
                )
                if not ds_ok:
                    overall_ok = False
                ds_reports[ds_name] = {
                    "passed": ds_ok,
                    "max_abs_err": max_abs,
                    "l2_rel_err": l2_rel,
                    "outlier_fraction": outlier_frac,
                }
        return overall_ok, {"datasets": ds_reports, "chunk_bytes": chunk_bytes}

    def evaluate(self, assertion: AssertionIR, ctx: VerificationContext) -> list[AssertionResult]:
        params: dict[str, Any] = dict(assertion.params)
        target_type = str(
            params.get(
                "target_type",
                (
                    "bitwise"
                    if assertion.bitwise_exact and assertion.target_artifact_role
                    else "scalar"
                ),
            )
        )
        atol = 0.0 if assertion.atol is None else float(assertion.atol)
        rtol = 0.0 if assertion.rtol is None else float(assertion.rtol)
        nan_equal = bool(params.get("nan_equal", False))
        max_l2_rel_err = (
            float(params["max_l2_rel_err"]) if params.get("max_l2_rel_err") is not None else None
        )
        max_outlier_fraction = float(params.get("max_outlier_fraction", 0.0))

        # 1. Bitwise artifact digest comparison
        if target_type == "bitwise":
            expected_sha = str(assertion.expected_value or params.get("reference_sha256", ""))
            obs_sha: str | None = None
            if assertion.target_artifact_role is not None:
                for art in ctx.artifacts:
                    if art.role == assertion.target_artifact_role:
                        obs_sha = art.sha256_or_fingerprint
                        if obs_sha is None and art.uri:
                            p = Path(art.uri.replace("file://", ""))
                            if p.exists():
                                obs_sha = _sha256_file_streaming(p)
                        break
            elif assertion.file_path:
                p = Path(assertion.file_path)
                if not p.is_absolute() and ctx.run_dir is not None:
                    p = ctx.run_dir / p
                if p.exists():
                    obs_sha = _sha256_file_streaming(p)
            met = obs_sha is not None and obs_sha == expected_sha
            return [
                AssertionResult(
                    schema_version=IR_SCHEMA_VERSION,
                    campaign_id=ctx.campaign_id,
                    run_id=ctx.run_id,
                    assertion_name=assertion.name,
                    assertion_type=self.kind,
                    scope=assertion.scope.value,  # type: ignore[arg-type]
                    status=map_condition_to_status(met, assertion.severity),
                    observed=obs_sha,
                    expected=expected_sha,
                    message=(
                        "Bitwise SHA-256 matched"
                        if met
                        else f"Bitwise mismatch: {obs_sha} != {expected_sha}"
                    ),
                    test_method="numerical_diff:bitwise",
                    source_location=ctx.source_location,
                )
            ]

        # 2. eval_suite (lm_eval / custom_json)
        if target_type == "eval_suite":
            eval_path_raw = str(params.get("path") or assertion.file_path or "eval_results.json")
            eval_path = Path(eval_path_raw)
            if not eval_path.is_absolute() and ctx.run_dir is not None:
                eval_path = ctx.run_dir / eval_path
            if not eval_path.exists():
                raise VerificationConfigError(f"eval_suite results file not found: {eval_path}")
            payload = json.loads(eval_path.read_text(encoding="utf-8"))
            task_results = payload.get("results", payload)
            tasks_spec = params.get("tasks", {})
            results_out: list[AssertionResult] = []
            for task_name, tspec in tasks_spec.items():
                metric_key = str(tspec["metric"])
                min_val = float(tspec["min"])
                margin_z = float(tspec.get("use_stderr_margin", 0.0))
                trow = task_results.get(task_name, {})
                obs_val = trow.get(metric_key)
                stderr_key = metric_key.replace("acc", "acc_stderr").replace(
                    "exact_match", "exact_match_stderr"
                )
                stderr_val = float(trow.get(stderr_key, 0.0)) if margin_z > 0.0 else 0.0
                if obs_val is None:
                    met = False
                    msg = f"Missing eval_suite metric {task_name}.{metric_key}"
                else:
                    eff = float(obs_val) + margin_z * stderr_val
                    met = eff >= min_val
                    msg = (
                        f"{task_name}.{metric_key}={float(obs_val):.4f} "
                        f"(margin={margin_z * stderr_val:.4f}) vs min {min_val:.4f}"
                    )
                results_out.append(
                    AssertionResult(
                        schema_version=IR_SCHEMA_VERSION,
                        campaign_id=ctx.campaign_id,
                        run_id=ctx.run_id,
                        assertion_name=f"{assertion.name}[{task_name}]",
                        assertion_type=self.kind,
                        scope=assertion.scope.value,  # type: ignore[arg-type]
                        status=map_condition_to_status(met, assertion.severity),
                        metric_name=f"{task_name}.{metric_key}",
                        observed=float(obs_val) if obs_val is not None else None,
                        expected=min_val,
                        message=msg,
                        test_method="numerical_diff:eval_suite",
                        source_location=ctx.source_location,
                    )
                )
            return results_out

        # 3. HDF5 chunked comparison
        if target_type == "hdf5":
            obs_p = Path(str(params.get("observed_path") or assertion.file_path or ""))
            ref_p = Path(str(params.get("reference_path") or assertion.baseline_ref or ""))
            if not obs_p.is_absolute() and ctx.run_dir is not None:
                obs_p = ctx.run_dir / obs_p
            if not ref_p.is_absolute() and ctx.baseline_dir is not None:
                ref_p = ctx.baseline_dir / ref_p
            datasets = params.get("datasets", ())
            chunk_bytes = int(params.get("chunk_bytes", 64 * 1024 * 1024))
            met, diag = self._eval_hdf5(
                obs_p,
                ref_p,
                datasets,
                atol=atol,
                rtol=rtol,
                nan_equal=nan_equal,
                max_l2_rel_err=max_l2_rel_err,
                max_outlier_fraction=max_outlier_fraction,
                chunk_bytes=chunk_bytes,
            )
            return [
                AssertionResult(
                    schema_version=IR_SCHEMA_VERSION,
                    campaign_id=ctx.campaign_id,
                    run_id=ctx.run_id,
                    assertion_name=assertion.name,
                    assertion_type=self.kind,
                    scope=assertion.scope.value,  # type: ignore[arg-type]
                    status=map_condition_to_status(met, assertion.severity),
                    observed=str(obs_p),
                    expected=str(ref_p),
                    message="HDF5 numerical_diff passed" if met else "HDF5 numerical_diff failed",
                    test_method="numerical_diff:hdf5",
                    source_location=ctx.source_location,
                    diagnostics=diag,
                )
            ]

        # 4. Array / Tensor comparison
        if target_type in ("array", "tensor") or isinstance(
            assertion.expected_value, (list, tuple)
        ):
            if assertion.file_path:
                obs_p = Path(assertion.file_path)
                if not obs_p.is_absolute() and ctx.run_dir is not None:
                    obs_p = ctx.run_dir / obs_p
                obs_raw = self._load_array_from_path(obs_p)
            else:
                mname = assertion.target_metric or assertion.fom_name or ""
                obs_raw = ctx.metrics_summary.get(mname)
            if params.get("reference_path"):
                ref_p = Path(str(params["reference_path"]))
                if not ref_p.is_absolute() and ctx.baseline_dir is not None:
                    ref_p = ctx.baseline_dir / ref_p
                ref_raw = self._load_array_from_path(ref_p)
            else:
                ref_raw = assertion.expected_value
            if obs_raw is None or ref_raw is None:
                raise VerificationConfigError(
                    f"numerical_diff '{assertion.name}' missing observed or reference array"
                )
            obs_flat = _flatten_numeric(obs_raw)
            ref_flat = _flatten_numeric(ref_raw)
            met, diag = _compare_elementwise_sequences(
                obs_flat,
                ref_flat,
                atol=atol,
                rtol=rtol,
                nan_equal=nan_equal,
                bitwise_exact=assertion.bitwise_exact,
                max_l2_rel_err=max_l2_rel_err,
                max_outlier_fraction=max_outlier_fraction,
            )
            return [
                AssertionResult(
                    schema_version=IR_SCHEMA_VERSION,
                    campaign_id=ctx.campaign_id,
                    run_id=ctx.run_id,
                    assertion_name=assertion.name,
                    assertion_type=self.kind,
                    scope=assertion.scope.value,  # type: ignore[arg-type]
                    status=map_condition_to_status(met, assertion.severity),
                    metric_name=assertion.target_metric,
                    observed=diag.get("max_abs_err"),
                    expected=atol,
                    message=(
                        f"Array diff passed (max_abs={diag.get('max_abs_err', 0.0):.3e}, "
                        f"l2_rel={diag.get('l2_rel_err', 0.0):.3e})"
                        if met
                        else f"Array diff failed: {diag}"
                    ),
                    test_method="numerical_diff:array",
                    source_location=ctx.source_location,
                    diagnostics=diag,
                )
            ]

        # 5. Scalar comparison
        metric_name = assertion.target_metric or assertion.fom_name
        if not metric_name or assertion.expected_value is None:
            raise VerificationConfigError(
                f"Scalar numerical_diff '{assertion.name}' requires "
                "target_metric and expected_value"
            )
        obs_val_raw = ctx.metrics_summary.get(metric_name)
        if obs_val_raw is None:
            status = map_condition_to_status(False, assertion.severity)
            return [
                AssertionResult(
                    schema_version=IR_SCHEMA_VERSION,
                    campaign_id=ctx.campaign_id,
                    run_id=ctx.run_id,
                    assertion_name=assertion.name,
                    assertion_type=self.kind,
                    scope=assertion.scope.value,  # type: ignore[arg-type]
                    status=status,
                    metric_name=metric_name,
                    observed=None,
                    expected=float(assertion.expected_value),  # type: ignore[arg-type]
                    message=f"Target metric '{metric_name}' not found",
                    test_method="numerical_diff:scalar",
                    source_location=ctx.source_location,
                )
            ]
        obs_val = float(obs_val_raw)
        ref_val = float(assertion.expected_value)  # type: ignore[arg-type]
        met, diag = _compare_elementwise_sequences(
            [obs_val],
            [ref_val],
            atol=atol,
            rtol=rtol,
            nan_equal=nan_equal,
            bitwise_exact=assertion.bitwise_exact,
            max_l2_rel_err=None,
            max_outlier_fraction=0.0,
        )
        return [
            AssertionResult(
                schema_version=IR_SCHEMA_VERSION,
                campaign_id=ctx.campaign_id,
                run_id=ctx.run_id,
                assertion_name=assertion.name,
                assertion_type=self.kind,
                scope=assertion.scope.value,  # type: ignore[arg-type]
                status=map_condition_to_status(met, assertion.severity),
                metric_name=metric_name,
                observed=obs_val,
                expected=ref_val,
                message=(
                    f"{metric_name}={obs_val} within tolerance of {ref_val} "
                    f"(atol={atol}, rtol={rtol})"
                    if met
                    else (
                        f"{metric_name}={obs_val} diverged from {ref_val} "
                        f"(abs_err={diag['max_abs_err']:.3e})"
                    )
                ),
                test_method="numerical_diff:scalar",
                source_location=ctx.source_location,
                diagnostics=diag,
            )
        ]


# ---------------------------------------------------------------------------
# 5. BaselineCompareEvaluator (`baseline_compare`, all 4 BaselineSourceKinds)
# ---------------------------------------------------------------------------


def update_git_baseline(
    baseline_path: Path | str,
    runs_data: Sequence[Mapping[str, Any]],
    *,
    metric_names: Sequence[str],
    group_param_keys: Sequence[str] = (),
    baseline_id: str | None = None,
    git_sha: str | None = None,
    system: str | None = None,
    env_hash: str | None = None,
) -> dict[str, Any]:
    """Create or update a git-versioned golden baseline JSON file (RFC 004 Section 4.4)."""
    path = Path(baseline_path)
    existing: dict[str, Any] = {}
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))

    grouped: dict[tuple[str, tuple[tuple[str, Any], ...]], dict[str, list[float]]] = {}
    for run in runs_data:
        if str(run.get("status", "SUCCEEDED")).upper() != "SUCCEEDED":
            continue
        wl = str(run.get("workload", "unknown"))
        params_key = tuple(
            (k, _extract_run_field(run, f"params.{k}")) for k in sorted(group_param_keys)
        )
        for mname in metric_names:
            val = _extract_run_metric(run, mname)
            if val is not None:
                grouped.setdefault((wl, params_key), {}).setdefault(mname, []).append(val)

    entries_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for entry in existing.get("entries", ()):
        ek = (str(entry.get("workload", "")), json.dumps(entry.get("params", {}), sort_keys=True))
        entries_by_key[ek] = dict(entry)

    for (wl, ptuple), metrics_map in sorted(grouped.items()):
        pdict = dict(ptuple)
        ek = (wl, json.dumps(pdict, sort_keys=True))
        entry = entries_by_key.setdefault(ek, {"workload": wl, "params": pdict, "metrics": {}})
        for mname, samples in metrics_map.items():
            n = len(samples)
            mean_v = sum(samples) / n
            std_v = math.sqrt(sum((x - mean_v) ** 2 for x in samples) / (n - 1)) if n > 1 else 0.0
            s = sorted(samples)
            med_v = s[n // 2] if n % 2 == 1 else 0.5 * (s[n // 2 - 1] + s[n // 2])
            entry["metrics"][mname] = {
                "n": n,
                "mean": mean_v,
                "std": std_v,
                "median": med_v,
                "samples": list(samples),
            }

    doc = {
        "schema_version": IR_SCHEMA_VERSION,
        "baseline_id": baseline_id or existing.get("baseline_id", path.stem),
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "git_sha": git_sha or existing.get("git_sha"),
        "system": system or existing.get("system"),
        "env_hash": env_hash or existing.get("env_hash"),
        "entries": list(entries_by_key.values()),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return doc


class BaselineCompareEvaluator:
    """Noise-resilient statistical regression evaluator across all 4 BaselineSourceKinds."""

    kind = AssertionKind.BASELINE_COMPARE.value

    def _collect_candidate_groups(
        self,
        metric: str,
        group_by: Sequence[str],
        ctx: VerificationContext,
    ) -> dict[tuple[Any, ...], list[float]]:
        if ctx.runs_data:
            grouped: dict[tuple[Any, ...], list[float]] = {}
            for run in ctx.runs_data:
                if str(run.get("status", "SUCCEEDED")).upper() != "SUCCEEDED":
                    continue
                val = _extract_run_metric(run, metric)
                if val is None:
                    continue
                gkey = tuple(_extract_run_field(run, gk) for gk in group_by)
                grouped.setdefault(gkey, []).append(val)
            return grouped

        # Fallback: single run metrics_summary
        val = ctx.metrics_summary.get(metric)
        if val is None:
            return {}
        gkey = tuple(ctx.variables.get(gk.replace("params.", ""), None) for gk in group_by)
        return {gkey: [float(val)]}

    def _load_baseline_groups(
        self,
        assertion: AssertionIR,
        metric: str,
        group_by: Sequence[str],
        ctx: VerificationContext,
    ) -> tuple[dict[tuple[Any, ...], tuple[list[float], SummaryStats | None]], str]:
        source = assertion.baseline_source
        params: dict[str, Any] = dict(assertion.params)
        if source is None:
            raise VerificationConfigError(
                f"baseline_compare '{assertion.name}' requires baseline_source"
            )

        if source == BaselineSourceKind.GIT_FILE:
            ref = assertion.baseline_ref or str(params.get("path", ""))
            if not ref:
                raise VerificationConfigError(f"git_file baseline '{assertion.name}' missing path")
            p = Path(ref)
            if not p.is_absolute() and ctx.baseline_dir is not None:
                p = ctx.baseline_dir / p
            if not p.exists():
                raise VerificationConfigError(f"Git baseline file not found: {p}")
            doc = json.loads(p.read_text(encoding="utf-8"))
            out: dict[tuple[Any, ...], tuple[list[float], SummaryStats | None]] = {}
            for entry in doc.get("entries", ()):
                metrics_block = entry.get("metrics", {})
                if metric not in metrics_block:
                    continue
                mdata = metrics_block[metric]
                row_view = {
                    "workload": entry.get("workload"),
                    "system": doc.get("system"),
                    "env_hash": doc.get("env_hash"),
                    "params": entry.get("params", {}),
                }
                gkey = tuple(_extract_run_field(row_view, gk) for gk in group_by)
                samples = [float(x) for x in mdata.get("samples", ())]
                summary: SummaryStats | None = None
                if "mean" in mdata and "n" in mdata:
                    summary = SummaryStats(
                        mean=float(mdata["mean"]),
                        std=float(mdata.get("std", 0.0)),
                        n=int(mdata["n"]),
                    )
                out[gkey] = (samples, summary)
            git_sha = doc.get("git_sha")
            ref_label = f"git:{ref}" + (f"@{git_sha}" if git_sha else "")
            return out, ref_label

        if source == BaselineSourceKind.LAKEHOUSE_QUERY:
            query_pred = assertion.baseline_ref or params.get("query")
            rows = (
                ctx.lakehouse_query_fn(str(query_pred) if query_pred else None)
                if ctx.lakehouse_query_fn is not None
                else [
                    r
                    for r in ctx.lakehouse_baseline_rows
                    if evaluate_safe_predicate(r, str(query_pred) if query_pred else None)
                ]
            )
            grouped_lh: dict[tuple[Any, ...], list[float]] = {}
            for r in rows:
                if str(r.get("run_status", r.get("status", "SUCCEEDED"))).upper() != "SUCCEEDED":
                    continue
                if "metric_name" in r and str(r["metric_name"]) != metric:
                    continue
                val = r.get("value") if "value" in r else _extract_run_metric(r, metric)
                if val is None:
                    continue
                gkey = tuple(_extract_run_field(r, gk) for gk in group_by)
                grouped_lh.setdefault(gkey, []).append(float(val))
            return (
                {gk: (vals, None) for gk, vals in grouped_lh.items()},
                f"lakehouse:{query_pred or '*'}",
            )

        if source == BaselineSourceKind.ROLLING_LAST:
            window = assertion.rolling_window or int(params.get("rolling_last", 10))
            exclude_anom = str(params.get("exclude_anomalies", ""))
            rows = (
                ctx.lakehouse_query_fn(None)
                if ctx.lakehouse_query_fn is not None
                else list(ctx.lakehouse_baseline_rows)
            )
            eligible = [
                r
                for r in rows
                if str(r.get("campaign_id", "")) != ctx.campaign_id
                and str(r.get("run_status", r.get("status", "SUCCEEDED"))).upper() == "SUCCEEDED"
                and ("metric_name" not in r or str(r["metric_name"]) == metric)
            ]
            eligible.sort(key=lambda r: str(r.get("end_ts", "")), reverse=True)
            grouped_roll: dict[tuple[Any, ...], list[float]] = {}
            for r in eligible:
                val = r.get("value") if "value" in r else _extract_run_metric(r, metric)
                if val is None:
                    continue
                gkey = tuple(_extract_run_field(r, gk) for gk in group_by)
                bucket = grouped_roll.setdefault(gkey, [])
                if len(bucket) < window:
                    bucket.append(float(val))
            if exclude_anom == "iqr_3x":
                grouped_roll = {
                    gk: iqr_anomaly_filter(vs, factor=3.0) for gk, vs in grouped_roll.items()
                }
            return (
                {gk: (vals, None) for gk, vals in grouped_roll.items()},
                f"lakehouse:rolling_last={window}",
            )

        if source == BaselineSourceKind.V1_RESULTS_DB:
            reader_kind = str(params.get("v1_reader", params.get("reader", "json_v1")))
            reader = get_v1_results_reader(reader_kind, overrides=ctx.v1_readers)
            uri = str(params.get("uri") or assertion.baseline_ref or "")
            if not uri:
                raise VerificationConfigError(
                    f"v1_results_db baseline '{assertion.name}' requires uri or baseline_ref"
                )
            table = params.get("table")
            query_str = params.get("query")
            col_map = (
                dict(params["column_map"])
                if isinstance(params.get("column_map"), Mapping)
                else None
            )
            rolling = assertion.rolling_window or (
                int(params["rolling_last"]) if params.get("rolling_last") is not None else None
            )
            raw_groups = reader.query_baseline_samples(
                uri=uri,
                table=str(table) if table is not None else None,
                metric=metric,
                group_by=group_by,
                query=str(query_str) if query_str is not None else None,
                rolling_last=rolling,
                column_map=col_map,
            )
            suffix_parts = []
            if query_str:
                suffix_parts.append(f"query={query_str}")
            if rolling is not None:
                suffix_parts.append(f"rolling_last={rolling}")
            ref_label = f"v1_results_db:{uri}" + (
                f"?{'&'.join(suffix_parts)}" if suffix_parts else ""
            )
            return ({gk: (vals, None) for gk, vals in raw_groups.items()}, ref_label)

        raise VerificationConfigError(f"Unsupported BaselineSourceKind: {source!r}")

    def evaluate(self, assertion: AssertionIR, ctx: VerificationContext) -> list[AssertionResult]:
        metric = assertion.target_metric or assertion.fom_name
        if not metric:
            raise VerificationConfigError(
                f"baseline_compare '{assertion.name}' requires target_metric"
            )
        params: dict[str, Any] = dict(assertion.params)
        group_by = tuple(str(g) for g in params.get("group_by", ()))
        max_reg_pct = float(
            assertion.pct_tolerance
            if assertion.pct_tolerance is not None
            else params.get("max_regression_pct", 3.0)
        )
        max_improv_pct = (
            float(params["max_improvement_pct"])
            if params.get("max_improvement_pct") is not None
            else None
        )
        on_insuff = str(params.get("on_insufficient_samples", "fallback_pct"))
        fdr_mode = str(params.get("fdr_correction", "bh"))
        boot_resamples = int(params.get("bootstrap_resamples", 10000))
        boot_seed = int(params.get("bootstrap_seed", 20260101))
        boot_est = str(params.get("bootstrap_estimator", "mean"))
        ci_rule = str(params.get("ci_rule", "standard"))

        cand_groups = self._collect_candidate_groups(metric, group_by, ctx)
        base_groups, baseline_ref_label = self._load_baseline_groups(
            assertion, metric, group_by, ctx
        )

        if not cand_groups:
            raise VerificationConfigError(
                f"No candidate observations found for metric '{metric}' in '{assertion.name}'"
            )

        # Evaluate each group
        per_group: list[tuple[tuple[Any, ...], Any]] = []
        for gkey in sorted(cand_groups.keys(), key=lambda t: tuple(str(x) for x in t)):
            c_vals = cand_groups[gkey]
            b_vals, b_summary = base_groups.get(gkey, ([], None))
            stat_res = run_statistical_comparison(
                b_vals,
                c_vals,
                method=assertion.stat_test.value,  # type: ignore[arg-type]
                baseline_summary=b_summary,
                direction=assertion.direction,
                alpha=assertion.alpha,
                max_regression_pct=max_reg_pct,
                bootstrap_resamples=boot_resamples,
                bootstrap_seed=boot_seed,
                bootstrap_estimator=boot_est,  # type: ignore[arg-type]
                ci_rule=ci_rule,  # type: ignore[arg-type]
                on_insufficient_samples=on_insuff,  # type: ignore[arg-type]
                atol=assertion.atol,
            )
            per_group.append((gkey, stat_res))

        # Apply Benjamini-Hochberg FDR across grouped hypotheses when M > 1
        raw_pvals = [sr.p_value for _, sr in per_group]
        if fdr_mode == "bh" and sum(1 for p in raw_pvals if p is not None) > 1:
            adj_pvals = benjamini_hochberg_adjust(raw_pvals)
        else:
            adj_pvals = list(raw_pvals)

        results: list[AssertionResult] = []
        for (gkey, sr), adj_p in zip(per_group, adj_pvals):
            qual_name = assertion.name + _format_group_suffix(group_by, gkey)
            eff_p = adj_p if adj_p is not None else sr.p_value

            # Determine status honoring on_insufficient_samples, FDR-adjusted p-value, and severity
            if sr.insufficient_samples and sr.details.get("fallback") != "pct_tolerance":
                if on_insuff == "skip":
                    continue
                if on_insuff == "fail":
                    status: AssertionStatus = "FAIL"
                else:
                    status = "WARN"
                msg = (
                    f"Insufficient samples for {assertion.stat_test.value} "
                    f"(n_base={sr.n_baseline}, n_cand={sr.n_candidate})"
                )
            else:
                regressed = sr.regressed
                # Re-check statistical significance with BH-adjusted p-value when applicable
                if (
                    fdr_mode == "bh"
                    and eff_p is not None
                    and sr.method in ("welch_t", "mann_whitney_u")
                    and not sr.zero_variance
                ):
                    regressed = bool(regressed and eff_p < assertion.alpha)

                if regressed:
                    status = map_condition_to_status(False, assertion.severity)
                elif sr.insufficient_samples and sr.details.get("fallback") == "pct_tolerance":
                    status = "WARN"
                elif sr.warning == "zero_baseline":
                    status = "WARN"
                elif (
                    max_improv_pct is not None
                    and sr.delta_pct is not None
                    and assertion.direction != "two_sided"
                    and sr.delta_pct > max_improv_pct
                ):
                    status = "WARN"
                else:
                    status = "PASS"

                delta_str = f"{sr.delta_pct:+.2f}%" if sr.delta_pct is not None else "N/A"
                p_str = f", p={eff_p:.4g}" if eff_p is not None else ""
                ci_str = (
                    f", CI=[{sr.ci_low:+.2f}%, {sr.ci_high:+.2f}%]"
                    if sr.ci_low is not None and sr.ci_high is not None
                    else ""
                )
                msg = (
                    f"{metric} delta {delta_str}{ci_str}{p_str} "
                    f"(limit -{max_reg_pct:.1f}%, method={sr.method})"
                )
                if sr.warning:
                    msg += f" [{sr.warning}]"

            results.append(
                AssertionResult(
                    schema_version=IR_SCHEMA_VERSION,
                    campaign_id=ctx.campaign_id,
                    run_id=ctx.run_id if assertion.scope.value == "run" else None,
                    assertion_name=qual_name,
                    assertion_type=self.kind,
                    scope=assertion.scope.value,  # type: ignore[arg-type]
                    status=status,
                    metric_name=metric,
                    observed=None if math.isnan(sr.candidate_est) else sr.candidate_est,
                    expected=None if math.isnan(sr.baseline_est) else sr.baseline_est,
                    p_value=eff_p,
                    baseline_ref=baseline_ref_label,
                    message=msg,
                    effect_size_pct=sr.delta_pct,
                    ci_low=sr.ci_low,
                    ci_high=sr.ci_high,
                    n_baseline=sr.n_baseline,
                    n_candidate=sr.n_candidate,
                    test_method=sr.method,
                    source_location=ctx.source_location,
                    diagnostics={
                        "raw_p_value": sr.p_value,
                        "fdr_adjusted_p_value": eff_p,
                        "zero_variance": sr.zero_variance,
                        "warning": sr.warning,
                    },
                )
            )
        return results


# ---------------------------------------------------------------------------
# 6. CampaignInvariantEvaluator (`campaign_invariant`)
# ---------------------------------------------------------------------------


class CampaignInvariantEvaluator:
    """Evaluates multi-run invariants: scaling, mfu_floor, variance_cap, pareto_bound."""

    kind = AssertionKind.CAMPAIGN_INVARIANT.value

    def _succeeded_runs(self, ctx: VerificationContext) -> list[Mapping[str, Any]]:
        return [
            r for r in ctx.runs_data if str(r.get("status", "SUCCEEDED")).upper() == "SUCCEEDED"
        ]

    def _eval_scaling_efficiency(
        self, assertion: AssertionIR, ctx: VerificationContext
    ) -> list[AssertionResult]:
        params: dict[str, Any] = dict(assertion.params)
        metric = str(assertion.target_metric or params.get("metric", ""))
        mode = str(params.get("mode", "strong"))
        higher_is_better = bool(
            params.get("higher_is_better", assertion.direction == "higher_is_better")
        )
        scale_param = str(params.get("scale_param", "params.n_nodes"))
        baseline_scale_cfg = params.get("baseline_scale")
        group_by = tuple(str(g) for g in params.get("group_by", ()))
        min_eff = float(params.get("min_efficiency", assertion.expected_value or 0.75))

        runs = self._succeeded_runs(ctx)
        groups: dict[tuple[Any, ...], dict[float, list[float]]] = {}
        for r in runs:
            scale_raw = _extract_run_field(r, scale_param)
            val = _extract_run_metric(r, metric)
            if scale_raw is None or val is None:
                continue
            gkey = tuple(_extract_run_field(r, gk) for gk in group_by)
            groups.setdefault(gkey, {}).setdefault(float(scale_raw), []).append(val)

        if not groups:
            raise VerificationConfigError(
                f"scaling_efficiency '{assertion.name}' found no matching SUCCEEDED runs"
            )

        results: list[AssertionResult] = []
        for gkey, scale_map in sorted(groups.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
            scales = sorted(scale_map.keys())
            n0 = float(baseline_scale_cfg) if baseline_scale_cfg is not None else scales[0]
            if n0 not in scale_map:
                raise VerificationConfigError(f"Baseline scale {n0} not present in group {gkey}")
            base_mean = sum(scale_map[n0]) / len(scale_map[n0])
            worst_eff = float("inf")
            curve: list[dict[str, Any]] = []
            for n_val in scales:
                m_val = sum(scale_map[n_val]) / len(scale_map[n_val])
                p_ratio = n_val / n0  # Relative processor ratio p = N / N_0
                if mode == "strong":
                    speedup = (m_val / base_mean) if higher_is_better else (base_mean / m_val)
                    eff = speedup / p_ratio
                else:
                    eff = (
                        ((m_val / n_val) / (base_mean / n0))
                        if higher_is_better
                        else (base_mean / m_val)
                    )
                    speedup = eff * p_ratio
                # Karp-Flatt serial fraction: e = (1/S(N) - 1/p) / (1 - 1/p) for N > N_0
                kf: float | None = None
                if n_val > n0 and speedup > 0.0 and p_ratio > 1.0:
                    kf = ((1.0 / speedup) - (1.0 / p_ratio)) / (1.0 - (1.0 / p_ratio))
                worst_eff = min(worst_eff, eff)
                curve.append(
                    {
                        "scale": n_val,
                        "p_ratio": p_ratio,
                        "mean": m_val,
                        "speedup": speedup,
                        "efficiency": eff,
                        "karp_flatt_serial_fraction": kf,
                    }
                )
            met = worst_eff >= min_eff
            qname = assertion.name + _format_group_suffix(group_by, gkey)
            results.append(
                AssertionResult(
                    schema_version=IR_SCHEMA_VERSION,
                    campaign_id=ctx.campaign_id,
                    run_id=None,
                    assertion_name=qname,
                    assertion_type=self.kind,
                    scope="campaign",
                    status=map_condition_to_status(met, assertion.severity),
                    metric_name=metric,
                    observed=worst_eff,
                    expected=min_eff,
                    message=(
                        f"Min {mode} scaling efficiency={worst_eff:.3f} vs floor {min_eff:.3f}"
                    ),
                    test_method="campaign_invariant:scaling_efficiency",
                    source_location=ctx.source_location,
                    diagnostics={"curve": curve, "baseline_scale": n0, "mode": mode},
                )
            )
        return results

    def _eval_mfu_floor(
        self, assertion: AssertionIR, ctx: VerificationContext
    ) -> list[AssertionResult]:
        params: dict[str, Any] = dict(assertion.params)
        tflops_metric = str(params.get("tflops_metric") or assertion.target_metric or "")
        dtype = str(params.get("dtype", "bf16"))
        min_mfu = float(params.get("min_mfu", assertion.expected_value or 0.45))
        peak_override = (
            float(params["peak_tflops_override"])
            if params.get("peak_tflops_override") is not None
            else None
        )

        runs = self._succeeded_runs(ctx)
        mfus: list[tuple[str, float]] = []
        for r in runs:
            achieved = _extract_run_metric(r, tflops_metric)
            if achieved is None:
                continue
            sys_name = str(r.get("system", ""))
            peak = peak_override
            if peak is None and sys_name in ctx.system_profiles:
                peak = ctx.system_profiles[sys_name].hardware.peak_tflops.get(dtype)
            if peak is None and isinstance(r.get("peak_tflops"), Mapping):
                peak = r["peak_tflops"].get(dtype)
            if peak is None or float(peak) <= 0.0:
                raise VerificationConfigError(
                    f"mfu_floor '{assertion.name}': missing "
                    f"peak_tflops[{dtype!r}] for system {sys_name!r}"
                )
            mfu = achieved / float(peak)
            mfus.append((str(r.get("run_id", "")), mfu))

        if not mfus:
            raise VerificationConfigError(
                f"mfu_floor '{assertion.name}': no SUCCEEDED runs with metric '{tflops_metric}'"
            )
        worst_rid, worst_mfu = min(mfus, key=operator.itemgetter(1))
        met = worst_mfu >= min_mfu
        return [
            AssertionResult(
                schema_version=IR_SCHEMA_VERSION,
                campaign_id=ctx.campaign_id,
                run_id=None,
                assertion_name=assertion.name,
                assertion_type=self.kind,
                scope="campaign",
                status=map_condition_to_status(met, assertion.severity),
                metric_name=tflops_metric,
                observed=worst_mfu,
                expected=min_mfu,
                message=f"Min MFU={worst_mfu:.3f} (run={worst_rid}) vs floor {min_mfu:.3f}",
                test_method="campaign_invariant:mfu_floor",
                source_location=ctx.source_location,
                diagnostics={"per_run_mfu": dict(mfus), "dtype": dtype},
            )
        ]

    def _eval_variance_cap(
        self, assertion: AssertionIR, ctx: VerificationContext
    ) -> list[AssertionResult]:
        params: dict[str, Any] = dict(assertion.params)
        metric = str(assertion.target_metric or params.get("metric", ""))
        group_by = tuple(str(g) for g in params.get("group_by", ()))
        max_cv = float(params.get("max_cv", assertion.expected_value or 0.05))
        min_seeds = int(params.get("min_seeds", assertion.min_samples or 3))

        runs = self._succeeded_runs(ctx)
        grouped: dict[tuple[Any, ...], list[float]] = {}
        for r in runs:
            val = _extract_run_metric(r, metric)
            if val is None:
                continue
            gkey = tuple(_extract_run_field(r, gk) for gk in group_by)
            grouped.setdefault(gkey, []).append(val)

        if not grouped:
            raise VerificationConfigError(
                f"variance_cap '{assertion.name}': no SUCCEEDED runs with metric '{metric}'"
            )

        results: list[AssertionResult] = []
        for gkey, vals in sorted(grouped.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
            qname = assertion.name + _format_group_suffix(group_by, gkey)
            n = len(vals)
            if n < min_seeds:
                results.append(
                    AssertionResult(
                        schema_version=IR_SCHEMA_VERSION,
                        campaign_id=ctx.campaign_id,
                        run_id=None,
                        assertion_name=qname,
                        assertion_type=self.kind,
                        scope="campaign",
                        status="WARN",
                        metric_name=metric,
                        observed=None,
                        expected=max_cv,
                        n_candidate=n,
                        message=f"Only {n} seed(s) < min_seeds={min_seeds}",
                        test_method="campaign_invariant:variance_cap",
                        source_location=ctx.source_location,
                    )
                )
                continue
            mean_v = sum(vals) / n
            std_v = math.sqrt(sum((x - mean_v) ** 2 for x in vals) / (n - 1)) if n > 1 else 0.0
            cv = (
                (std_v / abs(mean_v)) if mean_v != 0.0 else (0.0 if std_v == 0.0 else float("inf"))
            )
            met = cv <= max_cv
            results.append(
                AssertionResult(
                    schema_version=IR_SCHEMA_VERSION,
                    campaign_id=ctx.campaign_id,
                    run_id=None,
                    assertion_name=qname,
                    assertion_type=self.kind,
                    scope="campaign",
                    status=map_condition_to_status(met, assertion.severity),
                    metric_name=metric,
                    observed=cv,
                    expected=max_cv,
                    n_candidate=n,
                    message=(
                        f"CV={cv:.4f} (mean={mean_v:.4g}, std={std_v:.4g}, n={n}) "
                        f"vs max_cv={max_cv}"
                    ),
                    test_method="campaign_invariant:variance_cap",
                    source_location=ctx.source_location,
                    diagnostics={"mean": mean_v, "std": std_v, "n": n},
                )
            )
        return results

    def _eval_pareto_bound(
        self, assertion: AssertionIR, ctx: VerificationContext
    ) -> list[AssertionResult]:
        params: dict[str, Any] = dict(assertion.params)
        objectives = params.get("objectives", ())
        min_feasible = int(params.get("min_feasible_runs", 1))
        if not objectives:
            raise VerificationConfigError(f"pareto_bound '{assertion.name}' requires objectives")

        runs = self._succeeded_runs(ctx)
        feasible_ids: list[str] = []
        for r in runs:
            ok = True
            for obj in objectives:
                mname = str(obj["metric"])
                val = _extract_run_metric(r, mname)
                if val is None:
                    ok = False
                    break
                if "max" in obj and obj["max"] is not None and val > float(obj["max"]):
                    ok = False
                    break
                if "min" in obj and obj["min"] is not None and val < float(obj["min"]):
                    ok = False
                    break
            if ok:
                feasible_ids.append(str(r.get("run_id", "")))

        met = len(feasible_ids) >= min_feasible
        return [
            AssertionResult(
                schema_version=IR_SCHEMA_VERSION,
                campaign_id=ctx.campaign_id,
                run_id=None,
                assertion_name=assertion.name,
                assertion_type=self.kind,
                scope="campaign",
                status=map_condition_to_status(met, assertion.severity),
                observed=float(len(feasible_ids)),
                expected=float(min_feasible),
                n_candidate=len(runs),
                message=(
                    f"{len(feasible_ids)}/{len(runs)} runs satisfy Pareto SLA bounds "
                    f"(required >= {min_feasible})"
                ),
                test_method="campaign_invariant:pareto_bound",
                source_location=ctx.source_location,
                diagnostics={"feasible_run_ids": feasible_ids},
            )
        ]

    def evaluate(self, assertion: AssertionIR, ctx: VerificationContext) -> list[AssertionResult]:
        inv_kind = str(assertion.params.get("invariant", ""))
        if inv_kind == "scaling_efficiency":
            return self._eval_scaling_efficiency(assertion, ctx)
        if inv_kind == "mfu_floor":
            return self._eval_mfu_floor(assertion, ctx)
        if inv_kind == "variance_cap":
            return self._eval_variance_cap(assertion, ctx)
        if inv_kind == "pareto_bound":
            return self._eval_pareto_bound(assertion, ctx)
        if assertion.invariant_expr:
            runs = self._succeeded_runs(ctx)
            ok = bool(
                safe_eval_formula(
                    assertion.invariant_expr,
                    {"n_succeeded": len(runs), "n_total": len(ctx.runs_data), **ctx.variables},
                )
            )
            return [
                AssertionResult(
                    schema_version=IR_SCHEMA_VERSION,
                    campaign_id=ctx.campaign_id,
                    run_id=None,
                    assertion_name=assertion.name,
                    assertion_type=self.kind,
                    scope="campaign",
                    status=map_condition_to_status(ok, assertion.severity),
                    observed=str(ok),
                    expected=assertion.invariant_expr,
                    message=f"Invariant expression '{assertion.invariant_expr}' -> {ok}",
                    test_method="campaign_invariant:expr",
                    source_location=ctx.source_location,
                )
            ]
        raise VerificationConfigError(
            f"Unsupported campaign_invariant '{inv_kind}' in '{assertion.name}'"
        )


__all__ = [
    "safe_eval_formula",
    "StringAssertionEvaluator",
    "FomComparisonEvaluator",
    "ApplicationFunctionEvaluator",
    "NumericalDiffEvaluator",
    "update_git_baseline",
    "BaselineCompareEvaluator",
    "CampaignInvariantEvaluator",
]
