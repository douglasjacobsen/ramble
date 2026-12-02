# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Tier 1 Ad-Hoc Inline YAML & `ramble on` CLI -> `CampaignIR` Compiler (`ramble.ir.inline`).

Strictly stdlib-only at import time (ADR-15). YAML parsing lazily imports `ruamel.yaml`
only inside `compile_inline_yaml()`.
"""

from __future__ import annotations

import ast
import copy
import dataclasses
import hashlib
import itertools
import operator
import re
import shlex
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ramble.ir.canonical import (
    compute_env_hash,
    compute_experiment_spec_hash,
    compute_ir_hash,
    compute_plan_hash,
)
from ramble.ir.enums import (
    AssertionScope,
    AssertionSeverity,
    BaselineSourceKind,
    CampaignMode,
    DispatchMode,
    FaultClass,
    LayerKind,
    MaterializationMode,
    StatTestKind,
    ValidationMode,
)
from ramble.ir.ids import derive_static_run_id, generate_uuidv7
from ramble.ir.models import (
    ArtifactRefIR,
    AssertionIR,
    CampaignIR,
    CheckpointContractIR,
    EnvironmentStackIR,
    ExecutableIR,
    ExecutionPlanIR,
    ExperimentIR,
    HardwareTopologyIR,
    LayerIR,
    MetricExtractorIR,
    ModifierIR,
    MountSpecIR,
    OuterLauncherIR,
    ProvenanceBundleIR,
    ResourceRequestIR,
    RetryPolicyIR,
    SidecarSpecIR,
    SystemProfileIR,
    V1CompatMetadataIR,
    WorkloadIR,
)
from ramble.ir.validate import validate_campaign

_PLACEHOLDER_HASH = "sha256:" + "0" * 64
_SHELL_META_RE = re.compile(r"[^A-Za-z0-9_./:@+=,-]")
_INTERP_RE = re.compile(r"\{(?:(raw):)?([A-Za-z_][A-Za-z0-9_.:-]*)\}")
_DEFERRED_TOKENS = frozenset(
    {
        "experiment_run_dir",
        "log_file",
        "input_dir",
        "workload_input_dir",
        "software_dir",
        "checkpoint_dir",
        "execute_experiment",
    }
)

_KNOWN_MOD_DEFAULTS: dict[str, dict[str, Any]] = {
    "darshan": {"priority": 30, "claims": ("io_interposer",), "requires": ()},
    "caliper": {"priority": 50, "claims": (), "requires": ()},
    "nsys": {"priority": 50, "claims": ("cupti_profiler",), "requires": ()},
    "otel_telemetry": {
        "priority": 20,
        "claims": (),
        "requires": ("node_sidecar",),
        "sidecar": ("otel-collector", ("otelcol", "--config=/etc/otel.yaml")),
    },
    "dcgm_telemetry": {
        "priority": 20,
        "claims": (),
        "requires": ("node_sidecar",),
        "sidecar": ("dcgm-exporter", ("dcgm-exporter",)),
    },
    "tfevents_bridge": {"priority": 40, "claims": (), "requires": ()},
}


def _coerce_scalar_token(token: str) -> Any:
    s = token.strip()
    if s.lower() == "true":
        return True
    if s.lower() == "false":
        return False
    if s.lower() == "none" or s.lower() == "null":
        return None
    if re.fullmatch(r"-?[0-9]+", s):
        return int(s)
    if re.fullmatch(r"-?[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?", s) and (
        "." in s or "e" in s.lower()
    ):
        try:
            return float(s)
        except ValueError:
            return s
    return s


def parse_walltime_str(value: Any) -> int | None:
    """Parse walltime strings ('2h', '30m', '01:30:00', '3600') into integer seconds."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 1 else None
    text = str(value).strip().lower()
    if not text:
        return None
    if text.isdigit():
        return int(text) if int(text) >= 1 else None
    for suffix, mult in (("d", 86400), ("h", 3600), ("m", 60), ("s", 1)):
        if text.endswith(suffix) and text[:-1].isdigit():
            return int(text[:-1]) * mult
    parts = text.split(":")
    if all(p.isdigit() for p in parts):
        nums = [int(p) for p in parts]
        if len(nums) == 3:
            return nums[0] * 3600 + nums[1] * 60 + nums[2]
        if len(nums) == 2:
            return nums[0] * 60 + nums[1]
    raise ValueError(f"Unrecognized walltime specification: {value!r}")


def parse_param_flag(flag: str) -> tuple[str, list[Any]]:
    """Parse CLI `-p k=v1,v2,...` into `(key, [typed_values...])`."""
    if "=" not in flag:
        raise ValueError(f"Invalid --param flag {flag!r}; expected key=val1,val2")
    key, raw_vals = flag.split("=", 1)
    key = key.strip()
    if not key:
        raise ValueError(f"Empty parameter key in {flag!r}")
    vals = [_coerce_scalar_token(part) for part in raw_vals.split(",")]
    return key, vals


def parse_mod_flag(flag: str) -> ModifierIR:
    """Parse CLI `--mod name[:mode][,k=v,...]` into a `ModifierIR`."""
    parts = [p.strip() for p in flag.split(",") if p.strip()]
    if not parts:
        raise ValueError(f"Empty --mod specification: {flag!r}")
    head = parts[0]
    if ":" in head:
        name, mode = head.split(":", 1)
    else:
        name, mode = head, "standard"
    name = name.strip()
    mode = mode.strip() or "standard"
    params: dict[str, Any] = {}
    for kv in parts[1:]:
        if "=" not in kv:
            raise ValueError(f"Invalid modifier parameter {kv!r} in {flag!r}; expected k=v")
        k, v = kv.split("=", 1)
        params[k.strip()] = _coerce_scalar_token(v)
    meta = _KNOWN_MOD_DEFAULTS.get(name, {})
    claims = tuple(meta.get("claims", ()))
    if name == "caliper" and mode == "cuda":
        claims = ("cupti_profiler",)
    return ModifierIR(
        name=name,
        mode=mode,
        priority=int(meta.get("priority", 50)),
        params=params,
        claims=claims,
        requires=tuple(meta.get("requires", ())),
    )


def _quote_shell_value(value: Any) -> str:
    text = str(value)
    if _SHELL_META_RE.search(text):
        return shlex.quote(text)
    return text


def interpolate_command(template: str, params: Mapping[str, Any]) -> str:
    """Substitute `{param}` in shell template safely (`shlex.quote` unless `{raw:param}`)."""

    def _repl(match: re.Match[str]) -> str:
        is_raw = match.group(1) == "raw"
        key = match.group(2)
        if key in _DEFERRED_TOKENS or key not in params:
            return match.group(0)
        val = params[key]
        return str(val) if is_raw else _quote_shell_value(val)

    return _INTERP_RE.sub(_repl, template)


def interpolate_argv(argv: Sequence[str], params: Mapping[str, Any]) -> tuple[str, ...]:
    """Interpolate each argv element individually without shell splitting."""

    def _repl_arg(match: re.Match[str]) -> str:
        key = match.group(2)
        if key in _DEFERRED_TOKENS or key not in params:
            return match.group(0)
        return str(params[key])

    return tuple(_INTERP_RE.sub(_repl_arg, str(arg)) for arg in argv)


def _safe_eval_predicate(expr: str, ctx: Mapping[str, Any]) -> bool:
    """Minimal stdlib AST evaluator for inline `exclude:` boolean predicates."""
    ops_cmp: dict[type[ast.cmpop], Callable[[Any, Any], bool]] = {
        ast.Eq: operator.eq,
        ast.NotEq: operator.ne,
        ast.Lt: operator.lt,
        ast.LtE: operator.le,
        ast.Gt: operator.gt,
        ast.GtE: operator.ge,
        ast.In: lambda a, b: a in b,
        ast.NotIn: lambda a, b: a not in b,
    }
    ops_bin: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
    }
    tree = ast.parse(expr.strip(), mode="eval")

    def _ev(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _ev(node.body)
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in ctx:
                return ctx[node.id]
            raise ValueError(f"Unknown variable {node.id!r} in exclude predicate {expr!r}")
        if isinstance(node, (ast.List, ast.Tuple)):
            return [_ev(e) for e in node.elts]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return not _ev(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in ops_bin:
            return ops_bin[type(node.op)](_ev(node.left), _ev(node.right))
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                return all(_ev(v) for v in node.values)
            if isinstance(node.op, ast.Or):
                return any(_ev(v) for v in node.values)
        if isinstance(node, ast.Compare):
            left = _ev(node.left)
            for op, comp in zip(node.ops, node.comparators):
                fn = ops_cmp.get(type(op))
                if fn is None:
                    raise ValueError(f"Unsupported operator in {expr!r}")
                right = _ev(comp)
                if not fn(left, right):
                    return False
                left = right
            return True
        raise ValueError(f"Disallowed syntax {type(node).__name__} in {expr!r}")

    return bool(_ev(tree))


def _expand_inline_matrix(
    matrix: Mapping[str, Any] | None,
    zips: Mapping[str, Sequence[str]] | None = None,
    exclude: Any = None,
) -> list[dict[str, Any]]:
    """Expand inline `{param: [values...]}` matrix + optional zips + exclude filters."""
    if not matrix:
        return [{}]
    zip_map = zips or {}
    zipped_keys: set[str] = set()
    dim_groups: list[list[dict[str, Any]]] = []

    for z_name, z_keys in zip_map.items():
        keys = [str(k) for k in z_keys]
        seqs = [
            list(matrix[k]) if isinstance(matrix.get(k), (list, tuple)) else [matrix.get(k)]
            for k in keys
        ]
        lens = {len(s) for s in seqs}
        if len(lens) != 1:
            raise ValueError(f"Inline zip {z_name!r} has mismatched lengths across {keys}")
        zipped_keys.update(keys)
        dim_groups.append(
            [{k: seqs[i][row] for i, k in enumerate(keys)} for row in range(lens.pop())]
        )

    for k, v in matrix.items():
        if str(k) in zipped_keys:
            continue
        seq = list(v) if isinstance(v, (list, tuple)) else [v]
        dim_groups.append([{str(k): item} for item in seq])

    rows: list[dict[str, Any]] = []
    for combo in itertools.product(*dim_groups):
        row: dict[str, Any] = {}
        for part in combo:
            row.update(part)
        if _is_excluded_inline(row, exclude):
            continue
        rows.append(row)
    return rows


def _is_excluded_inline(row: Mapping[str, Any], exclude: Any) -> bool:
    if not exclude:
        return False
    if isinstance(exclude, list):
        for entry in exclude:
            if isinstance(entry, Mapping):
                if entry and all(row.get(k) == v for k, v in entry.items()):
                    return True
            elif isinstance(entry, str) and _safe_eval_predicate(entry, row):
                return True
    elif isinstance(exclude, Mapping):
        raw_where = exclude.get("where")
        preds = [raw_where] if isinstance(raw_where, str) else list(raw_where or ())
        for pred in preds:
            if _safe_eval_predicate(str(pred), row):
                return True
    return False


def _extract_container_digest(image_ref: str) -> str | None:
    if "@sha256:" in image_ref:
        digest = image_ref.split("@sha256:", 1)[1].strip().lower()
        if len(digest) == 64 and all(c in "0123456789abcdef" for c in digest):
            return f"sha256:{digest}"
    return None


def _sha256_file(path_str: str, base_dir: Path | None) -> str | None:
    p = Path(path_str)
    if not p.is_absolute() and base_dir is not None:
        p = base_dir / p
    if p.is_file():
        return "sha256:" + hashlib.sha256(p.read_bytes()).hexdigest()
    return None


def _build_inline_environment(
    env_cfg: Mapping[str, Any] | None, *, base_dir: Path | None = None
) -> EnvironmentStackIR:
    spec = env_cfg or {}
    preset = str(spec["preset"]) if spec.get("preset") is not None else None
    target_arch = str(spec.get("target_arch", "x86_64"))
    target_os = str(spec.get("target_os", "linux"))
    pairwise_rules = tuple(str(r) for r in spec.get("pairwise_rules", ()))
    stack_id = str(spec.get("stack_id") or preset or "inline_env")
    lock_artifacts = tuple(
        a if isinstance(a, ArtifactRefIR) else ArtifactRefIR.from_dict(a)
        for a in spec.get("lock_artifacts", ())
    )

    if isinstance(spec.get("layers"), Sequence) and not isinstance(spec["layers"], str):
        layers = tuple(
            layer if isinstance(layer, LayerIR) else LayerIR.from_dict(layer)
            for layer in spec["layers"]
        )
        is_locked = (
            bool(spec["locked"])
            if "locked" in spec
            else (bool(layers) and all(layer.lock_digest is not None for layer in layers))
        )
        placeholder = EnvironmentStackIR(
            stack_id=stack_id,
            layers=layers,
            env_hash=_PLACEHOLDER_HASH,
            target_arch=target_arch,
            target_os=target_os,
            locked=is_locked,
            preset=preset,
            pairwise_rules=pairwise_rules,
            lock_artifacts=lock_artifacts,
        )
        return dataclasses.replace(placeholder, env_hash=compute_env_hash(placeholder))

    layers_list: list[LayerIR] = []
    if spec.get("container"):
        c_val = spec["container"]
        if isinstance(c_val, Mapping):
            c_spec = copy.deepcopy(dict(c_val))
            img = str(c_spec.get("image", ""))
            ld = c_spec.get("digest") or _extract_container_digest(img)
            mounts = tuple(
                m if isinstance(m, MountSpecIR) else MountSpecIR.from_dict(m)
                for m in c_spec.pop("mounts", ())
            )
        else:
            img = str(c_val)
            c_spec = {"image": img}
            ld = _extract_container_digest(img)
            mounts = ()
        layers_list.append(
            LayerIR(
                name="container",
                kind=LayerKind.CONTAINER,
                namespace="container",
                order_index=len(layers_list),
                spec=c_spec,
                mounts=mounts,
                lock_digest=ld,
            )
        )
    if spec.get("spack"):
        s_val = spec["spack"]
        s_spec: dict[str, Any] = (
            copy.deepcopy(dict(s_val)) if isinstance(s_val, Mapping) else {"specs": [str(s_val)]}
        )
        raw_lf = s_spec.get("lockfile")
        ld = _sha256_file(raw_lf, base_dir) if isinstance(raw_lf, str) else None
        layers_list.append(
            LayerIR(
                name="spack",
                kind=LayerKind.SPACK,
                namespace="spack",
                order_index=len(layers_list),
                spec=s_spec,
                lock_digest=ld,
            )
        )
    if spec.get("modules"):
        mods = (
            list(spec["modules"])
            if isinstance(spec["modules"], (list, tuple))
            else [str(spec["modules"])]
        )
        layers_list.append(
            LayerIR(
                name="modules",
                kind=LayerKind.MODULES,
                namespace="modules",
                order_index=len(layers_list),
                spec={"modules": mods},
            )
        )
    if spec.get("host_fabric"):
        hf = spec["host_fabric"]
        hf_spec = copy.deepcopy(dict(hf)) if isinstance(hf, Mapping) else {"fabric": str(hf)}
        layers_list.append(
            LayerIR(
                name="host_fabric",
                kind=LayerKind.HOST_FABRIC,
                namespace="host_fabric",
                order_index=len(layers_list),
                spec=hf_spec,
            )
        )
    if spec.get("uv_lock") or spec.get("pip_requirements") or spec.get("python"):
        if not layers_list:
            layers_list.append(
                LayerIR(
                    name="host",
                    kind=LayerKind.USER_MANAGED,
                    namespace="custom",
                    order_index=0,
                    spec={},
                )
            )
        py_val = spec.get("python")
        if spec.get("uv_lock") or (isinstance(py_val, Mapping) and py_val.get("manager") == "uv"):
            py_spec = copy.deepcopy(dict(py_val)) if isinstance(py_val, Mapping) else {}
            raw_uv_lock = spec.get("uv_lock") or py_spec.get("uv_lock")
            ld = _sha256_file(str(raw_uv_lock), base_dir) if raw_uv_lock is not None else None
            if raw_uv_lock is not None:
                # Normalize lockfile path to basename so workspace-local paths never alter env_hash
                py_spec["uv_lock"] = Path(str(raw_uv_lock)).name
            layers_list.append(
                LayerIR(
                    name="uv",
                    kind=LayerKind.PYTHON_UV,
                    namespace="python",
                    order_index=len(layers_list),
                    spec=py_spec,
                    lock_digest=ld,
                )
            )
        else:
            py_spec = copy.deepcopy(dict(py_val)) if isinstance(py_val, Mapping) else {}
            if spec.get("pip_requirements"):
                py_spec["requirements"] = [str(spec["pip_requirements"])]
            layers_list.append(
                LayerIR(
                    name="pip",
                    kind=LayerKind.PYTHON_PIP,
                    namespace="python",
                    order_index=len(layers_list),
                    spec=py_spec,
                )
            )

    if not layers_list:
        layers_list.append(
            LayerIR(
                name="user-managed",
                kind=LayerKind.USER_MANAGED,
                namespace="custom",
                order_index=0,
                spec={},
            )
        )

    rules = list(pairwise_rules)
    if (
        any(layer.kind == LayerKind.SPACK for layer in layers_list)
        and any(layer.kind in (LayerKind.PYTHON_PIP, LayerKind.PYTHON_UV) for layer in layers_list)
        and "spack_python_abi_isolation" not in rules
    ):
        rules.append("spack_python_abi_isolation")

    locked = all(layer.lock_digest is not None for layer in layers_list)
    placeholder = EnvironmentStackIR(
        stack_id=stack_id,
        layers=tuple(layers_list),
        env_hash=_PLACEHOLDER_HASH,
        target_arch=target_arch,
        target_os=target_os,
        locked=locked,
        preset=preset,
        pairwise_rules=tuple(rules),
        lock_artifacts=lock_artifacts,
    )
    return dataclasses.replace(placeholder, env_hash=compute_env_hash(placeholder))


def _build_inline_system(
    raw_sys: Any, resources: ResourceRequestIR
) -> tuple[SystemProfileIR, OuterLauncherIR]:
    if isinstance(raw_sys, SystemProfileIR):
        sys_prof = raw_sys
    elif isinstance(raw_sys, Mapping) and "workflow_manager" in raw_sys:
        d = dict(raw_sys)
        d.setdefault("dispatch_mode", DispatchMode.DIRECT_PUSH.value)
        sys_prof = SystemProfileIR.from_dict(d)
    else:
        name = str(raw_sys or "local")
        low = name.lower()
        if "kueue" in low or "gke" in low or "k8s" in low:
            wm = "k8s_kueue"
        elif "slurm" in low:
            wm = "slurm"
        elif "flux" in low:
            wm = "flux"
        elif "pbs" in low:
            wm = "pbs"
        elif "lsf" in low:
            wm = "lsf"
        elif "google_batch" in low or "google-batch" in low:
            wm = "google_batch"
        else:
            wm = "local"
        sys_prof = SystemProfileIR(
            name=name,
            workflow_manager=wm,
            dispatch_mode=DispatchMode.DIRECT_PUSH,
            hardware=HardwareTopologyIR(gpus_per_node=resources.gpus_per_node),
        )

    wm_b = sys_prof.workflow_manager
    if wm_b == "slurm":
        outer = OuterLauncherIR(backend="slurm", launcher_binary="srun")
    elif wm_b in ("k8s_kueue", "k8s_jobset"):
        outer = OuterLauncherIR(backend=wm_b, container_runtime="k8s_oci", k8s_kind="JobSet")
    elif wm_b == "flux":
        outer = OuterLauncherIR(backend="flux", launcher_binary="flux", launcher_flags=("run",))
    elif wm_b == "pbs":
        outer = OuterLauncherIR(backend="pbs", launcher_binary="mpiexec")
    else:
        outer = OuterLauncherIR(backend=wm_b)
    return sys_prof, outer


def validate_modifier_conflicts(modifiers: Sequence[ModifierIR]) -> tuple[str, ...]:
    """Validate exclusive modifier claims and explicit `conflicts_with` declarations."""
    claim_owners: dict[str, str] = {}
    mod_names = {m.name for m in modifiers}
    for m in modifiers:
        for conflict in m.conflicts_with:
            if conflict in mod_names and conflict != m.name:
                raise ValueError(
                    f"Modifier {m.name!r} conflicts with active modifier {conflict!r}"
                )
        for claim in m.claims:
            if claim in claim_owners and claim_owners[claim] != m.name:
                raise ValueError(
                    f"Exclusive capability claim {claim!r} contested by "
                    f"{claim_owners[claim]!r} and {m.name!r}"
                )
            claim_owners[claim] = m.name
    return tuple(sorted(claim_owners.keys()))


def _build_inline_modifiers(
    raw_mods: Sequence[Any],
) -> tuple[tuple[ModifierIR, ...], tuple[SidecarSpecIR, ...]]:
    mods: list[ModifierIR] = []
    sidecars: list[SidecarSpecIR] = []
    for item in raw_mods:
        if isinstance(item, ModifierIR):
            m = item
        elif isinstance(item, str):
            m = parse_mod_flag(item)
        elif isinstance(item, Mapping):
            d = copy.deepcopy(dict(item))
            name = str(d["name"])
            meta = _KNOWN_MOD_DEFAULTS.get(name, {})
            mode = str(d.setdefault("mode", "standard"))
            d.setdefault("priority", meta.get("priority", 50))
            if "claims" not in d:
                default_claims = list(meta.get("claims", ()))
                if not default_claims and name == "caliper":
                    if mode == "cuda":
                        default_claims = ["cupti_profiler"]
                    elif mode == "rocm":
                        default_claims = ["roctracer_profiler"]
                d["claims"] = default_claims
            if "requires" not in d:
                d["requires"] = list(meta.get("requires", ()))
            m = ModifierIR.from_dict(d)
        else:
            continue
        mods.append(m)
        meta = _KNOWN_MOD_DEFAULTS.get(m.name, {})
        if "sidecar" in meta:
            sc_name, sc_argv = meta["sidecar"]
            sidecars.append(SidecarSpecIR(name=sc_name, owner=m.name, argv=sc_argv))
    return tuple(mods), tuple(sidecars)


def _parse_inline_retry(raw: Any) -> RetryPolicyIR:
    if isinstance(raw, RetryPolicyIR):
        return raw
    if not isinstance(raw, Mapping) or not raw:
        return RetryPolicyIR()
    d = copy.deepcopy(dict(raw))
    d.setdefault("max_attempts", 1)
    if isinstance(d.get("retryable_faults"), list):
        d["retryable_faults"] = tuple(FaultClass(f) for f in d["retryable_faults"])
    if isinstance(d.get("non_retryable_faults"), list):
        d["non_retryable_faults"] = tuple(FaultClass(f) for f in d["non_retryable_faults"])
    if isinstance(d.get("checkpoint_contract"), Mapping):
        d["checkpoint_contract"] = CheckpointContractIR.from_dict(d["checkpoint_contract"])
    return RetryPolicyIR.from_dict(d)


def _parse_inline_assertion(raw: Any) -> AssertionIR:
    if isinstance(raw, AssertionIR):
        return raw
    d = copy.deepcopy(dict(raw))
    d.setdefault("scope", AssertionScope.RUN.value)
    d.setdefault("severity", AssertionSeverity.FAIL.value)
    d.setdefault("stat_test", StatTestKind.NONE.value)
    if d.get("baseline_source") is not None:
        d["baseline_source"] = BaselineSourceKind(d["baseline_source"]).value
    return AssertionIR.from_dict(d)


def _normalize_uri(raw_uri: str | None, base_dir: Path | None) -> str:
    uri = raw_uri or ".ramble/state"
    if "://" in uri:
        return uri
    p = Path(uri)
    root = base_dir or Path.cwd()
    resolved = p.resolve() if p.is_absolute() else (root / p).resolve()
    return resolved.as_uri()


def compile_inline_dict(
    config: Mapping[str, Any],
    *,
    campaign_id: str | None = None,
    name: str | None = None,
    base_dir: Path | None = None,
) -> CampaignIR:
    """Compile a Tier 1 inline YAML dict (`ramble.workloads:`) into a validated `CampaignIR`."""
    section = config["ramble"] if isinstance(config.get("ramble"), Mapping) else config
    cid = campaign_id or generate_uuidv7()
    camp_name = name or str(section.get("name") or "inline_campaign")
    materialize = MaterializationMode(str(section.get("materialize", "lazy")).lower())
    state_store_uri = _normalize_uri(
        str(section["state_store"]) if section.get("state_store") else None, base_dir
    )

    top_env = _build_inline_environment(
        section.get("environment") if isinstance(section.get("environment"), Mapping) else None,
        base_dir=base_dir,
    )
    top_mods, top_sidecars = _build_inline_modifiers(section.get("modifiers", ()))
    top_retry = _parse_inline_retry(section.get("retry"))
    top_sys = section.get("system", "local")

    workloads_cfg = section.get("workloads")
    if not isinstance(workloads_cfg, Mapping) or not workloads_cfg:
        raise ValueError("Inline YAML requires a non-empty 'workloads:' mapping")

    systems_map: dict[str, SystemProfileIR] = {}
    shared_envs: dict[str, EnvironmentStackIR] = {}
    env_by_hash: dict[str, EnvironmentStackIR] = {}
    shared_inputs: dict[str, ArtifactRefIR] = {}
    experiments: list[ExperimentIR] = []

    def _register_env(stack: EnvironmentStackIR) -> EnvironmentStackIR:
        if stack.env_hash in env_by_hash:
            return env_by_hash[stack.env_hash]
        key = stack.stack_id
        if key in shared_envs and shared_envs[key].env_hash != stack.env_hash:
            key = f"{stack.stack_id}_{stack.env_hash[7:15]}"
            stack = dataclasses.replace(stack, stack_id=key)
        env_by_hash[stack.env_hash] = stack
        shared_envs[stack.stack_id] = stack
        return stack

    for wl_name, wl_body in workloads_cfg.items():
        if not isinstance(wl_body, Mapping):
            continue
        res_raw = wl_body.get("resources")
        if isinstance(res_raw, ResourceRequestIR):
            resources = res_raw
        elif isinstance(res_raw, Mapping) and res_raw:
            res_copy = dict(res_raw)
            if "walltime" in res_copy and "walltime_sec" not in res_copy:
                res_copy["walltime_sec"] = parse_walltime_str(res_copy.pop("walltime"))
            resources = ResourceRequestIR.from_dict(res_copy)
        else:
            resources = ResourceRequestIR()

        sys_prof, outer_launcher = _build_inline_system(wl_body.get("system", top_sys), resources)
        systems_map[sys_prof.name] = sys_prof

        if isinstance(wl_body.get("environment"), Mapping):
            env_stack = _register_env(
                _build_inline_environment(wl_body["environment"], base_dir=base_dir)
            )
        else:
            env_stack = _register_env(top_env)

        # If workload explicitly specifies `modifiers`, merge or replace
        if "modifiers" in wl_body:
            wl_mods, wl_sidecars = _build_inline_modifiers(wl_body["modifiers"])
            # Avoid duplicate names when merging top_mods + wl_mods
            seen_mod_names = {m.name for m in wl_mods}
            mods = tuple(m for m in top_mods if m.name not in seen_mod_names) + wl_mods
            sidecars = (
                tuple(s for s in top_sidecars if s.owner not in seen_mod_names) + wl_sidecars
            )
        else:
            mods = top_mods
            sidecars = top_sidecars

        retry_pol = (
            _parse_inline_retry(wl_body.get("retry")) if wl_body.get("retry") else top_retry
        )
        assertions = tuple(_parse_inline_assertion(a) for a in wl_body.get("assertions", ()))

        inputs = tuple(
            a if isinstance(a, ArtifactRefIR) else ArtifactRefIR.from_dict(a)
            for a in wl_body.get("inputs", ())
        )
        for inp in inputs:
            shared_inputs.setdefault(inp.artifact_id, inp)

        extractors = tuple(
            m if isinstance(m, MetricExtractorIR) else MetricExtractorIR.from_dict(m)
            for m in wl_body.get("metric_extractors", wl_body.get("metrics", ()))
        )

        # Support single-run exported `params:` OR sweep `matrix:`
        if "params" in wl_body and "matrix" not in wl_body:
            param_rows = [dict(wl_body["params"])]
        else:
            param_rows = _expand_inline_matrix(
                wl_body.get("matrix"), wl_body.get("zips"), wl_body.get("exclude")
            )

        wl_vars = dict(wl_body.get("variables", {}))
        wl_env_vars = {str(k): str(v) for k, v in (wl_body.get("env_vars") or {}).items()}
        wl_tags = tuple(str(t) for t in wl_body.get("tags", ()))
        app_name = str(wl_body.get("application", "__inline__"))
        tier = int(wl_body.get("authoring_tier", 1))

        for row_idx, params in enumerate(param_rows):
            interp_ctx = {**wl_vars, **params}
            if isinstance(wl_body.get("executables"), Sequence) and not isinstance(
                wl_body["executables"], str
            ):
                exes = tuple(
                    e if isinstance(e, ExecutableIR) else ExecutableIR.from_dict(e)
                    for e in wl_body["executables"]
                )
            elif wl_body.get("argv"):
                argv_t = interpolate_argv(wl_body["argv"], interp_ctx)
                exes = (
                    ExecutableIR(
                        name=str(wl_body.get("step_name", "execute")),
                        argv=argv_t,
                        use_mpi=bool(wl_body.get("use_mpi", False)),
                        redirect=wl_body.get("redirect", "{log_file}"),
                    ),
                )
            elif wl_body.get("command"):
                cmd_str = interpolate_command(str(wl_body["command"]), interp_ctx)
                exes = (
                    ExecutableIR(
                        name=str(wl_body.get("step_name", "execute")),
                        shell_template=cmd_str,
                        use_mpi=bool(wl_body.get("use_mpi", False)),
                        redirect=wl_body.get("redirect", "{log_file}"),
                    ),
                )
            else:
                raise ValueError(
                    f"Inline workload {wl_name!r} requires 'command', 'argv', or 'executables'"
                )

            workload_ir = WorkloadIR(
                name=str(wl_name),
                application=app_name,
                authoring_tier=tier,  # type: ignore[arg-type]
                executables=exes,
                inputs=inputs,
                variables=wl_vars,
                env_vars=wl_env_vars,
                metric_extractors=extractors,
                tags=wl_tags,
            )

            param_suffix = "_".join(f"{k}_{params[k]}" for k in sorted(params)) if params else ""
            exp_name = (
                f"{wl_name}.{param_suffix}"
                if param_suffix
                else (f"{wl_name}.{row_idx}" if len(param_rows) > 1 else str(wl_name))
            )
            run_fqn = (
                exp_name
                if app_name == "__inline__" or str(exp_name).startswith(f"{app_name}.")
                else f"{app_name}.{exp_name}"
            )
            run_id = derive_static_run_id(cid, run_fqn, 0)

            plan_env = dict(wl_env_vars)
            for m in mods:
                plan_env.update(m.env_vars)
            claims = validate_modifier_conflicts(mods)
            plan = ExecutionPlanIR(
                run_id=run_id,
                attempt=1,
                outer_launcher=outer_launcher,
                node_sidecars=sidecars,
                env_vars=plan_env,
                working_dir=f"experiments/{app_name}/{wl_name}/{exp_name}",
                declared_claims=claims,
                conflicts_validated=True,
            )
            plan = dataclasses.replace(plan, plan_hash=compute_plan_hash(plan))

            exp_ir = ExperimentIR(
                campaign_id=cid,
                run_id=run_id,
                name=exp_name,
                workload=workload_ir,
                system=sys_prof,
                environment=env_stack,
                env_hash=env_stack.env_hash,
                resources=resources,
                params=params,
                modifiers=mods,
                assertions=assertions,
                retry_policy=retry_pol,
                execution_plan=plan,
                v1_compat=V1CompatMetadataIR(source_format="v2_inline_yaml"),
            )
            exp_ir = dataclasses.replace(
                exp_ir, experiment_spec_hash=compute_experiment_spec_hash(exp_ir)
            )
            experiments.append(exp_ir)

    camp_assertions = tuple(
        _parse_inline_assertion({**dict(a), "scope": AssertionScope.CAMPAIGN.value})
        for a in section.get("campaign_assertions", ())
    )
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    camp = CampaignIR(
        campaign_id=cid,
        name=camp_name,
        mode=CampaignMode.MATRIX,
        state_store_uri=state_store_uri,
        materialize=materialize,
        systems=systems_map,
        shared_environments=shared_envs,
        shared_inputs=tuple(shared_inputs.values()),
        experiments=tuple(experiments),
        campaign_assertions=camp_assertions,
        default_retry_policy=top_retry,
        global_modifiers=top_mods,
        provenance=ProvenanceBundleIR(
            campaign_id=cid, ramble_version="2.0.0", created_at_utc=now_utc
        ),
        created_at_utc=now_utc,
        v1_compat=V1CompatMetadataIR(source_format="v2_inline_yaml"),
    )
    camp = dataclasses.replace(camp, ir_hash=compute_ir_hash(camp))
    return validate_campaign(camp, mode=ValidationMode.STRICT)


def compile_inline_yaml(yaml_path: str | Path, *, campaign_id: str | None = None) -> CampaignIR:
    """Parse a Tier 1 inline YAML file and compile it to `CampaignIR`."""
    path = Path(yaml_path).resolve()
    text = path.read_text(encoding="utf-8")
    try:
        from ruamel.yaml import YAML  # Lazy import (ADR-15)

        loaded = YAML(typ="safe").load(text)
    except Exception:
        import ruamel.yaml as ryaml  # type: ignore[import-untyped]

        loaded = ryaml.safe_load(text)  # type: ignore[attr-defined]
    if not isinstance(loaded, Mapping):
        raise ValueError(f"Expected top-level YAML mapping in {path}")
    return compile_inline_dict(
        loaded, campaign_id=campaign_id, name=path.stem, base_dir=path.parent
    )


_SCRIPT_RUNNER_BASENAMES = frozenset(
    {
        "python",
        "python3",
        "bash",
        "sh",
        "zsh",
        "torchrun",
        "accelerate",
        "deepspeed",
        "mpirun",
        "mpiexec",
        "srun",
    }
)
_SCRIPT_EXTENSIONS = (".py", ".sh", ".bash", ".zsh", ".pl", ".jl", ".r")


def _infer_cli_workload_name(command: str | Sequence[str]) -> str:
    """Derive a concise, human-readable `inline.<cmd>` workload name from a CLI command."""
    if isinstance(command, str):
        try:
            tokens = shlex.split(command)
        except ValueError:
            tokens = command.split()
    else:
        tokens = [str(tok) for tok in command if str(tok).strip()]

    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if tok == "env":
            idx += 1
            continue
        if "=" in tok and not tok.startswith("-"):
            lhs, _, _ = tok.partition("=")
            if lhs.isidentifier():
                idx += 1
                continue
        break

    if idx >= len(tokens):
        return "inline.cli_run"

    first_tok = tokens[idx]
    prog_name = Path(first_tok).name
    prog_lower = prog_name.lower()
    stem = Path(first_tok).stem or prog_name

    is_runner = prog_lower in _SCRIPT_RUNNER_BASENAMES or prog_lower.startswith("python3.")
    if is_runner:
        j = idx + 1
        while j < len(tokens):
            arg = tokens[j]
            if arg == "-c":
                break
            if arg == "-m" and j + 1 < len(tokens) and not tokens[j + 1].startswith("-"):
                stem = tokens[j + 1]
                break
            if not arg.startswith("-") and arg.lower().endswith(_SCRIPT_EXTENSIONS):
                stem = Path(arg).stem or stem
                break
            j += 1

    clean = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-")
    if not clean or not clean[0].isalnum():
        clean = "cli_run"
    return f"inline.{clean}"


def build_cli_run_campaign(
    command: str | Sequence[str],
    *,
    system: str = "local",
    preset: str | None = None,
    container: str | None = None,
    uv_lock: str | Path | None = None,
    spack: Mapping[str, Any] | None = None,
    modules: Sequence[str] = (),
    host_fabric: str | Mapping[str, Any] | None = None,
    mods: Sequence[str | ModifierIR] = (),
    params: Sequence[str] | Mapping[str, Sequence[Any]] = (),
    nodes: int = 1,
    ranks_per_node: int = 1,
    gpus: int = 0,
    walltime: str | int | None = None,
    retry_attempts: int = 1,
    walltime_chain: bool = False,
    state_store: str = ".ramble/state",
    materialize: str = "lazy",
    workload_name: str | None = None,
    campaign_name: str | None = None,
    campaign_id: str | None = None,
    base_dir: Path | None = None,
    use_mpi: bool = False,
    assertions: Sequence[AssertionIR | Mapping[str, Any]] = (),
) -> CampaignIR:
    """Build a validated `CampaignIR` from `ramble on [OPTIONS] -- <COMMAND...>` CLI arguments."""
    resolved_wl_name = workload_name or _infer_cli_workload_name(command)
    matrix: dict[str, list[Any]] = {}
    if isinstance(params, Mapping):
        for k, vals in params.items():
            matrix[str(k)] = list(vals) if isinstance(vals, (list, tuple)) else [vals]
    else:
        for flag in params:
            k, vals = parse_param_flag(flag)
            matrix[k] = vals

    env_cfg: dict[str, Any] = {}
    if preset:
        env_cfg["preset"] = preset
    if container:
        env_cfg["container"] = container
    if uv_lock:
        env_cfg["uv_lock"] = str(uv_lock)
    if spack:
        env_cfg["spack"] = dict(spack)
    if modules:
        env_cfg["modules"] = list(modules)
    if host_fabric:
        env_cfg["host_fabric"] = host_fabric

    wl_body: dict[str, Any] = {
        "use_mpi": use_mpi,
        "resources": {
            "nodes": nodes,
            "ranks_per_node": ranks_per_node,
            "gpus_per_node": gpus,
            "walltime_sec": parse_walltime_str(walltime),
        },
        "assertions": list(assertions),
    }
    if isinstance(command, str):
        wl_body["command"] = command
    else:
        wl_body["argv"] = [str(tok) for tok in command]
    if matrix:
        wl_body["matrix"] = matrix

    parsed_mods = [m if isinstance(m, ModifierIR) else parse_mod_flag(m) for m in mods]
    doc: dict[str, Any] = {
        "name": campaign_name or resolved_wl_name,
        "system": system,
        "state_store": state_store,
        "materialize": materialize,
        "environment": env_cfg,
        "modifiers": parsed_mods,
        "retry": {
            "max_attempts": max(1, int(retry_attempts)),
            "walltime_chaining": bool(walltime_chain),
        },
        "workloads": {resolved_wl_name: wl_body},
    }
    return compile_inline_dict(
        doc, campaign_id=campaign_id, name=campaign_name or resolved_wl_name, base_dir=base_dir
    )
