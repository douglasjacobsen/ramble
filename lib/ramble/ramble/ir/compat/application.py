# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Pass 5 ApplicationBase (`appkit`) -> `WorkloadIR` + `V1PhaseHookBridge` Lowering."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ramble.ir.compat.expander import ExpandedExperimentRecord, TwoPhaseExpander
from ramble.ir.compat.workflow_manager import parse_walltime_sec
from ramble.ir.enums import (
    ArtifactRole,
    AssertionKind,
    AssertionScope,
    AssertionSeverity,
    BaselineSourceKind,
    StatTestKind,
    StorageMode,
)
from ramble.ir.models import (
    ArtifactRefIR,
    AssertionIR,
    ExecutableIR,
    MetricExtractorIR,
    ResourceRequestIR,
    ScopeCommandIR,
    WorkloadIR,
)


@dataclass
class ApplicationLoweringResult:
    """Pass 5 outputs from lowering a v1 `ApplicationBase` + experiment record."""

    workload: WorkloadIR
    inputs: tuple[ArtifactRefIR, ...]
    assertions: tuple[AssertionIR, ...]
    resources: ResourceRequestIR
    env_vars: dict[str, str] = field(default_factory=dict)
    env_scope_commands: tuple[ScopeCommandIR, ...] = ()
    v1_phase_hooks: tuple[str, ...] = ()
    v1_archive_patterns: tuple[str, ...] = ()
    software_specs: dict[str, Any] = field(default_factory=dict)


class V1PhaseHookBridge:
    """Introspects non-builtin `register_phase` methods on an `ApplicationBase` subclass."""

    _BUILTIN_PHASE_NAMES: frozenset[str] | None = None

    @classmethod
    def builtin_phase_names(cls) -> frozenset[str]:
        if cls._BUILTIN_PHASE_NAMES is not None:
            return cls._BUILTIN_PHASE_NAMES
        names: set[str] = set()
        try:
            import ramble.repository

            for base_name in ("application-base", "executable-application"):
                try:
                    base_cls = ramble.repository.get_base_class(base_name)
                    phase_defs = getattr(base_cls, "phase_definitions", {})
                    if isinstance(phase_defs, Mapping):
                        for phases in phase_defs.values():
                            if isinstance(phases, Mapping):
                                names.update(str(p) for p in phases)
                except Exception:
                    continue
        except Exception:
            pass
        cls._BUILTIN_PHASE_NAMES = frozenset(names)
        return cls._BUILTIN_PHASE_NAMES

    @classmethod
    def discover_custom_phase_hooks(cls, app_inst: Any) -> tuple[str, ...]:
        """Classify and return custom non-builtin `register_phase` hooks on `app_inst`."""
        if app_inst is None:
            return ()
        phase_defs = getattr(app_inst, "phase_definitions", None)
        if not isinstance(phase_defs, Mapping):
            return ()
        builtin_names = cls.builtin_phase_names()
        hooks: list[str] = []
        app_name = getattr(app_inst, "name", type(app_inst).__name__)
        for pipeline_key, phases in phase_defs.items():
            pipe_name = getattr(pipeline_key, "name", str(pipeline_key))
            if not isinstance(phases, Mapping):
                continue
            for phase_name in sorted(phases.keys()):
                pname = str(phase_name)
                if pname in builtin_names:
                    continue
                hooks.append(f"app:{app_name}:{pipe_name}:_{pname}")
        return tuple(dict.fromkeys(hooks))


_APP_INSTANCE_CACHE: dict[tuple[str, str | None], Any] = {}
_APP_DEFAULTS_CACHE: dict[
    tuple[str, str, tuple[tuple[str, str], ...]], tuple[dict[str, Any], frozenset[str]]
] = {}
_APP_STATIC_META_CACHE: dict[
    tuple[str, str | None, str],
    tuple[
        tuple[ArtifactRefIR, ...],
        tuple[MetricExtractorIR, ...],
        tuple[str, ...],
        tuple[str, ...],
        dict[str, Any],
        tuple[str, ...],
    ],
] = {}

_VOLATILE_VAR_KEYS: frozenset[str] = frozenset(
    {
        "experiment_name",
        "experiment_namespace",
        "simplified_experiment_namespace",
        "repeat_index",
        "is_repeat_child",
        "is_repeat_parent",
        "application::variant::repeat_index",
        "application::variant::is_repeat_child",
        "application::variant::is_repeat_parent",
        "experiment_index",
        "experiment_status",
        "RAMBLE_STATUS",
    }
)


def load_application_instance(app_name: str, app_version: str | None = None) -> Any | None:
    """Load an `ApplicationBase` instance from active Ramble repositories, if registered."""
    cache_key = (app_name, app_version)
    if cache_key in _APP_INSTANCE_CACHE:
        return _APP_INSTANCE_CACHE[cache_key]
    spec = f"{app_name}@{app_version}" if app_version else app_name
    inst: Any | None = None
    try:
        import ramble.repository

        inst = ramble.repository.get(spec)
    except Exception:
        try:
            import ramble.repository

            inst = ramble.repository.get(app_name)
        except Exception:
            inst = None
    _APP_INSTANCE_CACHE[cache_key] = inst
    return inst


def _when_set_matches(
    when_set: Any, variants: Mapping[str, Any] | None, workload_name: str
) -> bool:
    """Evaluate Ramble `frozenset(when_conditions)` against active variants & workload name."""
    if not when_set:
        return True
    if not isinstance(when_set, (set, frozenset, list, tuple)):
        return True
    vmap = {str(k): str(v) for k, v in (variants or {}).items() if v is not None}
    pm = vmap.get("package_manager", "user-managed")
    if "package_manager_family" not in vmap:
        vmap["package_manager_family"] = pm.split("-", 1)[0]
    vmap.setdefault("workload_name", workload_name)

    for raw_cond in when_set:
        cond = str(raw_cond).strip()
        if not cond:
            continue
        if "!=" in cond:
            key, _, val = cond.partition("!=")
            if vmap.get(key.strip()) == val.strip():
                return False
        elif "=" in cond:
            key, _, val = cond.partition("=")
            k = key.strip()
            v = val.strip()
            if k in vmap and vmap[k] != v:
                return False
            if k not in vmap and k in (
                "package_manager",
                "package_manager_family",
                "workflow_manager",
                "system",
                "platform",
                "workload_name",
            ):
                return False
    return True


def _introspect_wm_default_vars(variants: Mapping[str, Any] | None) -> dict[str, Any]:
    """Extract workflow-manager default variables (e.g., `mpi_command`) from `wmkit`."""
    wm_name = (
        str(variants["workflow_manager"])
        if variants and variants.get("workflow_manager")
        else "user-managed"
    )
    out: dict[str, Any] = {}
    try:
        import ramble.repository

        wm_inst = ramble.repository.get(
            wm_name, object_type=ramble.repository.ObjectTypes.workflow_managers
        )
        for attr in ("object_variables", "command_variables"):
            var_map = getattr(wm_inst, attr, None)
            if not isinstance(var_map, Mapping):
                continue
            for when_key, entries in var_map.items():
                if not _when_set_matches(when_key, variants, ""):
                    continue
                items = list(entries.values()) if isinstance(entries, Mapping) else list(entries)
                for vdef in items:
                    vname = getattr(vdef, "name", None)
                    vdefault = getattr(vdef, "default", None)
                    if vname and vdefault is not None:
                        out[str(vname)] = vdefault
    except Exception:
        pass
    out.setdefault("mpi_command", "mpirun -n {n_ranks}")
    return out


def _record_var_def(
    var_def: Any, defaults: dict[str, Any], no_expand: set[str], *, override: bool = True
) -> None:
    vname = getattr(var_def, "name", None)
    if not vname:
        return
    name_s = str(vname)
    if not getattr(var_def, "expandable", True):
        no_expand.add(name_s)
    default_val = getattr(var_def, "default", None)
    if default_val is not None:
        if override:
            defaults[name_s] = default_val
        else:
            defaults.setdefault(name_s, default_val)


def introspect_app_defaults(
    app_name: str, workload_name: str, variants: Mapping[str, Any] | None = None
) -> tuple[dict[str, Any], set[str]]:
    """Extract `workload_variable` defaults, input vars, and `expandable=False` names."""
    var_key = tuple(sorted((str(k), str(v)) for k, v in (variants or {}).items() if v is not None))
    cache_key = (app_name, workload_name, var_key)
    cached = _APP_DEFAULTS_CACHE.get(cache_key)
    if cached is not None:
        return dict(cached[0]), set(cached[1])

    defaults: dict[str, Any] = {"n_threads": 1}
    defaults.update(_introspect_wm_default_vars(variants))
    no_expand: set[str] = set()

    inst = load_application_instance(app_name)
    if inst is None:
        _APP_DEFAULTS_CACHE[cache_key] = (dict(defaults), frozenset(no_expand))
        return defaults, no_expand

    # 1. Object-level variables (`{when_set: [Variable, ...]}` or `{when_set: {name: Variable}}`)
    obj_vars = getattr(inst, "object_variables", None)
    if isinstance(obj_vars, Mapping):
        for when_key, entries in obj_vars.items():
            if not _when_set_matches(when_key, variants, workload_name):
                continue
            items = list(entries.values()) if isinstance(entries, Mapping) else list(entries)
            for var_def in items:
                _record_var_def(var_def, defaults, no_expand, override=False)

    # 2. Legacy/custom `workload_variables` attribute if present on subclass/mock
    wl_vars_map = getattr(inst, "workload_variables", None)
    if isinstance(wl_vars_map, Mapping):
        for when_key, wl_dict in wl_vars_map.items():
            if not _when_set_matches(when_key, variants, workload_name):
                continue
            if not isinstance(wl_dict, Mapping):
                continue
            for vname, var_def in wl_dict.items():
                target_wls = getattr(var_def, "workloads", None)
                if target_wls and workload_name not in target_wls:
                    continue
                if not getattr(var_def, "expandable", True):
                    no_expand.add(str(vname))
                default_val = getattr(var_def, "default", None)
                if default_val is not None:
                    defaults[str(vname)] = default_val

    # 3. Active `Workload.variables` (in Ramble v1: `{frozenset(when_conds): [Variable, ...]}`)
    wl_obj = _find_workload_obj(inst, workload_name)
    if wl_obj is not None and isinstance(getattr(wl_obj, "variables", None), Mapping):
        for vkey, vval in wl_obj.variables.items():
            if isinstance(vval, (list, tuple)):
                if not _when_set_matches(vkey, variants, workload_name):
                    continue
                for var_def in vval:
                    _record_var_def(var_def, defaults, no_expand, override=True)
            else:
                if not getattr(vval, "expandable", True):
                    no_expand.add(str(vkey))
                default_val = getattr(vval, "default", None)
                if default_val is not None:
                    defaults[str(vkey)] = default_val

    # 4. Input path variables matching `ApplicationBase.define_input_variables()`
    inputs_map = getattr(inst, "inputs", None)
    if isinstance(inputs_map, Mapping) and wl_obj is not None:
        wl_input_names = {str(n) for n in (getattr(wl_obj, "inputs", None) or ())}
        for when_key, inp_dict in inputs_map.items():
            if not _when_set_matches(when_key, variants, workload_name):
                continue
            if not isinstance(inp_dict, Mapping):
                continue
            for inp_name, idef in inp_dict.items():
                iname = str(inp_name)
                if wl_input_names and iname not in wl_input_names:
                    continue
                if not isinstance(idef, Mapping):
                    continue
                target_dir = str(idef.get("target_dir", "{workload_input_dir}")).rstrip("/")
                defaults.setdefault(iname, f"{target_dir}/{iname}")

    _APP_DEFAULTS_CACHE[cache_key] = (dict(defaults), frozenset(no_expand))
    return defaults, no_expand


def _find_workload_obj(app_inst: Any, workload_name: str) -> Any | None:
    if app_inst is None:
        return None
    workloads_map = getattr(app_inst, "workloads", None)
    if not isinstance(workloads_map, Mapping):
        return None
    for wl_dict in workloads_map.values():
        if isinstance(wl_dict, Mapping) and workload_name in wl_dict:
            return wl_dict[workload_name]
    return None


def _collect_app_executables(app_inst: Any) -> dict[str, Any]:
    result: dict[str, Any] = {}
    if app_inst is None:
        return result
    # Prefer live `ApplicationBase._get_filtered_and_full_executables()` when prepared
    if getattr(app_inst, "expander", None) is not None and callable(
        getattr(app_inst, "_get_filtered_and_full_executables", None)
    ):
        try:
            filtered, _ = app_inst._get_filtered_and_full_executables()
            if isinstance(filtered, Mapping) and filtered:
                return {str(k): v for k, v in filtered.items()}
        except Exception:
            pass
    execs_map = getattr(app_inst, "executables", None)
    if isinstance(execs_map, Mapping):
        for exec_dict in execs_map.values():
            if isinstance(exec_dict, Mapping):
                for ename, edef in exec_dict.items():
                    result[str(ename)] = edef
    return result


def _map_output_capture(raw: Any) -> str:
    text = str(raw).lower() if raw is not None else "redirect"
    if "tee" in text:
        return "tee"
    if text in ("none", ""):
        return "none"
    return "redirect"


def _apply_executable_injection(
    exec_order: list[str],
    injections: Sequence[Mapping[str, Any]],
) -> list[str]:
    ordered = list(exec_order)
    for inj in injections:
        if not isinstance(inj, Mapping) or not inj.get("name"):
            continue
        name = str(inj["name"])
        order = str(inj.get("order", "after")).lower()
        rel_to = str(inj["relative_to"]) if inj.get("relative_to") else None
        if rel_to and rel_to in ordered:
            idx = ordered.index(rel_to)
            insert_idx = idx if order == "before" else idx + 1
            ordered.insert(insert_idx, name)
        elif order == "before":
            ordered.insert(0, name)
        else:
            ordered.append(name)
    return ordered


def _build_executables(
    app_inst: Any,
    wl_obj: Any,
    record: ExpandedExperimentRecord,
    expander: TwoPhaseExpander,
) -> tuple[ExecutableIR, ...]:
    app_execs = _collect_app_executables(app_inst)

    # Merge internals.custom_executables
    custom_execs = record.internals.get("custom_executables")
    if isinstance(custom_execs, Mapping):
        for cname, cdef in custom_execs.items():
            if isinstance(cdef, Mapping):
                app_execs[str(cname)] = cdef

    # Determine base execution order
    if wl_obj is not None and getattr(wl_obj, "executables", None):
        exec_order = [str(e) for e in wl_obj.executables]
    elif isinstance(record.internals.get("executables"), list):
        exec_order = [str(e) for e in record.internals["executables"]]
    elif app_execs:
        exec_order = list(app_execs.keys())
    else:
        exec_order = []

    injections = record.internals.get("executable_injection")
    if isinstance(injections, list):
        exec_order = _apply_executable_injection(exec_order, injections)

    formatted_cfg = record.formatted_executables
    result: list[ExecutableIR] = []

    for ename in exec_order:
        edef = app_execs.get(ename)
        if edef is None:
            continue
        if isinstance(edef, Mapping):
            raw_tpl = edef.get("template", "")
            tpl_lines = [str(x) for x in raw_tpl] if isinstance(raw_tpl, list) else [str(raw_tpl)]
            use_mpi = bool(edef.get("use_mpi", edef.get("mpi", False)))
            redirect = str(edef["redirect"]) if edef.get("redirect") else "{log_file}"
            cap = _map_output_capture(edef.get("output_capture"))
        else:
            raw_tpl = getattr(edef, "template", [])
            tpl_lines = [str(x) for x in raw_tpl] if isinstance(raw_tpl, list) else [str(raw_tpl)]
            use_mpi = bool(getattr(edef, "mpi", False))
            raw_redir = getattr(edef, "redirect", "{log_file}")
            redirect = str(raw_redir) if raw_redir else None
            cap = _map_output_capture(getattr(edef, "output_capture", "redirect"))

        # Apply formatted_executables prefix/indentation if configured for this executable
        fmt = formatted_cfg.get(ename) if isinstance(formatted_cfg, Mapping) else None
        prefix = str(fmt.get("prefix", "")) if isinstance(fmt, Mapping) else ""
        indent = int(fmt.get("indentation", 0)) if isinstance(fmt, Mapping) else 0
        join_sep = str(fmt.get("join_separator", "\n")) if isinstance(fmt, Mapping) else "\n"

        expanded_lines: list[str] = []
        for line in tpl_lines:
            exp_line = str(expander.expand_value(line))
            if prefix:
                exp_line = f"{prefix}{exp_line}"
            if indent > 0:
                exp_line = (" " * indent) + exp_line
            if exp_line:
                expanded_lines.append(exp_line)

        shell_tpl = join_sep.join(expanded_lines) if expanded_lines else ename
        result.append(
            ExecutableIR(
                name=ename,
                shell_template=shell_tpl,
                use_mpi=use_mpi,
                redirect=redirect,
                output_capture=cap,  # type: ignore[arg-type]
            )
        )

    if not result:
        # Synthetic fallback executable when app is not registered in builtin repo
        cmd = str(expander.expand_value(str(record.variables.get("command", record.app_name))))
        result.append(
            ExecutableIR(
                name="execute",
                shell_template=cmd or record.app_name,
                use_mpi=bool(record.variables.get("n_ranks", 1) != 1),
                redirect="{log_file}",
                output_capture="redirect",
            )
        )
    return tuple(result)


def _extract_inputs(app_inst: Any, wl_obj: Any, app_name: str) -> tuple[ArtifactRefIR, ...]:
    if app_inst is None:
        return ()
    inputs_map = getattr(app_inst, "inputs", None)
    if not isinstance(inputs_map, Mapping):
        return ()

    wl_input_names: set[str] | None = None
    if wl_obj is not None and getattr(wl_obj, "inputs", None):
        wl_input_names = {str(n) for n in wl_obj.inputs}

    refs: list[ArtifactRefIR] = []
    seen: set[str] = set()
    for inp_dict in inputs_map.values():
        if not isinstance(inp_dict, Mapping):
            continue
        for inp_name, idef in inp_dict.items():
            iname = str(inp_name)
            if wl_input_names is not None and iname not in wl_input_names:
                continue
            if iname in seen or not isinstance(idef, Mapping):
                continue
            url = idef.get("url")
            if not url:
                continue
            seen.add(iname)
            sha = idef.get("sha256")
            fp = f"sha256:{sha}" if sha and not str(sha).startswith("sha256:") else sha
            meta: dict[str, Any] = {
                "expand": bool(idef.get("expand", True)),
                "target_dir": str(idef.get("target_dir", "{workload_input_dir}")),
            }
            if idef.get("extension"):
                meta["extension"] = str(idef["extension"])
            refs.append(
                ArtifactRefIR(
                    artifact_id=f"input:{app_name}:{iname}",
                    role=ArtifactRole.INPUT,
                    storage_mode=StorageMode.REFERENCE,
                    uri=str(url),
                    sha256_or_fingerprint=str(fp) if fp else None,
                    metadata=meta,
                )
            )
    return tuple(refs)


def _extract_app_foms(app_inst: Any) -> tuple[MetricExtractorIR, ...]:
    if app_inst is None:
        return ()
    foms_map = getattr(app_inst, "figures_of_merit", None)
    if not isinstance(foms_map, Mapping):
        return ()

    contexts_by_name: dict[str, dict[str, Any]] = {}
    ctx_map = getattr(app_inst, "figures_of_merit_contexts", None)
    if isinstance(ctx_map, Mapping):
        for ctx_defs in ctx_map.values():
            if isinstance(ctx_defs, Mapping):
                for cname, cdef in ctx_defs.items():
                    if isinstance(cdef, Mapping):
                        contexts_by_name[str(cname)] = dict(cdef)

    extractors: list[MetricExtractorIR] = []
    seen: set[tuple[str, str | None]] = set()
    for ctx_dict in foms_map.values():
        if not isinstance(ctx_dict, Mapping):
            continue
        for ctx_fs, fom_defs in ctx_dict.items():
            ctx_names = sorted(str(c) for c in ctx_fs) if ctx_fs else [None]
            for ctx_name in ctx_names:
                ctx_regex = (
                    str(contexts_by_name[ctx_name].get("regex", ""))
                    if ctx_name and ctx_name in contexts_by_name
                    else None
                )
                for fom_name, fdef in fom_defs.items():
                    key = (str(fom_name), ctx_name)
                    if key in seen or not isinstance(fdef, Mapping):
                        continue
                    seen.add(key)
                    fom_type_obj = fdef.get("fom_type")
                    fom_type_str = (
                        getattr(fom_type_obj, "name", str(fom_type_obj))
                        if fom_type_obj is not None
                        else "MEASURE"
                    )
                    higher_better: bool | None = None
                    if fom_type_str == "THROUGHPUT":
                        higher_better = True
                    elif fom_type_str == "TIME":
                        higher_better = False
                    extractors.append(
                        MetricExtractorIR(
                            name=str(fom_name),
                            source="regex",
                            context="fom",
                            pattern=str(fdef["regex"]) if fdef.get("regex") else None,
                            group_name=str(fdef["group_name"]) if fdef.get("group_name") else None,
                            unit=str(fdef.get("units") or ""),
                            log_file=str(fdef.get("log_file") or "{log_file}"),
                            fom_context_name=ctx_name,
                            fom_context_regex=ctx_regex,
                            fom_type=fom_type_str,
                            higher_is_better=higher_better,
                        )
                    )
    return tuple(extractors)


def _lower_single_v1_criteria(
    crit: Mapping[str, Any], *, app_name: str, expander: TwoPhaseExpander
) -> AssertionIR:
    name = str(crit.get("name", "unnamed_criteria"))
    mode = str(crit.get("mode", "string")).lower()
    if mode == "string":
        match_re = str(expander.expand_value(crit["match"])) if crit.get("match") else None
        anti_re = (
            str(expander.expand_value(crit["anti_match"])) if crit.get("anti_match") else None
        )
        fpath = str(crit.get("file") or "{log_file}")
        return AssertionIR(
            name=name,
            kind=AssertionKind.STRING,
            scope=AssertionScope.RUN,
            severity=AssertionSeverity.FAIL,
            match_regex=match_re,
            file_path=fpath,
            anti_match=anti_re,
        )
    if mode == "fom_comparison":
        return AssertionIR(
            name=name,
            kind=AssertionKind.FOM_COMPARISON,
            scope=AssertionScope.RUN,
            severity=AssertionSeverity.FAIL,
            fom_name=str(crit.get("fom_name", "")),
            fom_context=str(crit["fom_context"]) if crit.get("fom_context") else None,
            fom_expression=str(crit.get("formula", "")),
        )
    if mode == "application_function":
        return AssertionIR(
            name=name,
            kind=AssertionKind.APPLICATION_FUNCTION,
            scope=AssertionScope.RUN,
            severity=AssertionSeverity.FAIL,
            callable_ref=f"builtin:{app_name}._evaluate_success",
        )
    return AssertionIR(
        name=name,
        kind=AssertionKind.STRING,
        scope=AssertionScope.RUN,
        severity=AssertionSeverity.FAIL,
        match_regex=str(crit.get("match", ".*")),
        file_path=str(crit.get("file", "{log_file}")),
    )


def parse_v2_assertion_dict(raw: Mapping[str, Any]) -> AssertionIR:
    """Parse a v2 declarative assertion YAML block into an `AssertionIR`."""
    if isinstance(raw, AssertionIR):
        return raw
    d = copy.deepcopy(dict(raw))
    d.setdefault("scope", AssertionScope.RUN.value)
    d.setdefault("severity", AssertionSeverity.FAIL.value)
    d.setdefault("stat_test", StatTestKind.NONE.value)
    if "baseline_source" in d and d["baseline_source"] is not None:
        d["baseline_source"] = BaselineSourceKind(d["baseline_source"]).value
    return AssertionIR.from_dict(d)


def _extract_assertions(
    app_inst: Any,
    record: ExpandedExperimentRecord,
    expander: TwoPhaseExpander,
) -> tuple[AssertionIR, ...]:
    assertions: list[AssertionIR] = []
    seen_names: set[str] = set()

    # 1. App-level success_criteria directives
    if app_inst is not None:
        sc_map = getattr(app_inst, "success_criteria", None)
        if isinstance(sc_map, Mapping):
            for sc_dict in sc_map.values():
                if not isinstance(sc_dict, Mapping):
                    continue
                for cname, cdef in sc_dict.items():
                    if str(cname) in seen_names or not isinstance(cdef, Mapping):
                        continue
                    seen_names.add(str(cname))
                    merged_crit = dict(cdef)
                    merged_crit["name"] = str(cname)
                    assertions.append(
                        _lower_single_v1_criteria(
                            merged_crit, app_name=record.app_name, expander=expander
                        )
                    )

    # 2. Config-level v1 success_criteria
    for crit in record.success_criteria:
        if not isinstance(crit, Mapping):
            continue
        cname = str(crit.get("name", f"criteria_{len(assertions)}"))
        if cname in seen_names:
            continue
        seen_names.add(cname)
        assertions.append(
            _lower_single_v1_criteria(crit, app_name=record.app_name, expander=expander)
        )

    # 3. Opt-in v2 assertions
    for raw_a in record.assertions:
        if isinstance(raw_a, Mapping):
            a_ir = parse_v2_assertion_dict(raw_a)
            if a_ir.name not in seen_names:
                seen_names.add(a_ir.name)
                assertions.append(a_ir)

    return tuple(assertions)


def _extract_env_vars(
    env_cfg: Mapping[str, Any], expander: TwoPhaseExpander
) -> tuple[dict[str, str], tuple[ScopeCommandIR, ...]]:
    """Normalize v1 `env_vars:` (`set`/`append`/`prepend`/`unset`) to map + ScopeCommandIRs."""
    flat: dict[str, str] = {}
    cmds: list[ScopeCommandIR] = []
    if not isinstance(env_cfg, Mapping):
        return flat, ()

    set_map = env_cfg.get("set")
    if isinstance(set_map, Mapping):
        for k, v in set_map.items():
            flat[str(k)] = str(expander.expand_value(v))

    for op_name in ("append", "prepend"):
        entries = env_cfg.get(op_name)
        if isinstance(entries, list):
            for idx, entry in enumerate(entries):
                if not isinstance(entry, Mapping):
                    continue
                sep = str(entry.get("var-separator", ":"))
                vars_part = entry.get("vars") or entry.get("paths") or {}
                if isinstance(vars_part, Mapping):
                    for k, v in vars_part.items():
                        val_s = str(expander.expand_value(v))
                        expr = (
                            f'export {k}="${{{k}:+${k}{sep}}}{val_s}"'
                            if op_name == "append"
                            else f'export {k}="{val_s}${{{k}:+{sep}${k}}}"'
                        )
                        cmds.append(
                            ScopeCommandIR(
                                name=f"env_{op_name}_{k}_{idx}",
                                owner="v1_env_vars",
                                priority=15,
                                shell=expr,
                                run_on="all_nodes",
                            )
                        )

    unset_list = env_cfg.get("unset")
    if isinstance(unset_list, list) and unset_list:
        unset_names = " ".join(str(x) for x in unset_list)
        cmds.append(
            ScopeCommandIR(
                name="env_unset",
                owner="v1_env_vars",
                priority=15,
                shell=f"unset {unset_names}",
                run_on="all_nodes",
            )
        )

    # Also accept direct flat str->str maps (Tier 1/v2 shorthand)
    for k, v in env_cfg.items():
        if k not in ("set", "append", "prepend", "unset") and isinstance(v, (str, int, float)):
            flat[str(k)] = str(expander.expand_value(v))

    return flat, tuple(cmds)


def _extract_resources(record: ExpandedExperimentRecord) -> ResourceRequestIR:
    res_cfg = record.resources
    v = record.variables

    def _int_or(val: Any, default: int) -> int:
        if val is None or isinstance(val, bool):
            return default
        try:
            return int(val)
        except (TypeError, ValueError):
            return default

    nodes = max(1, _int_or(res_cfg.get("nodes", v.get("n_nodes")), 1))
    ppn = max(1, _int_or(res_cfg.get("ranks_per_node", v.get("processes_per_node")), 1))
    raw_ranks = res_cfg.get("total_ranks", v.get("n_ranks"))
    total_ranks = _int_or(raw_ranks, 0) or (nodes * ppn)
    cpus = max(1, _int_or(res_cfg.get("cpus_per_rank", v.get("n_threads")), 1))
    gpus = max(0, _int_or(res_cfg.get("gpus_per_node", v.get("gpus_per_node")), 0))
    walltime = parse_walltime_sec(
        res_cfg.get("walltime_sec", res_cfg.get("walltime", v.get("batch_walltime")))
    )
    partition = (
        res_cfg.get("partition_or_queue")
        or v.get("partition")
        or v.get("slurm_partition")
        or v.get("batch_partition")
    )
    account = res_cfg.get("account_or_project") or v.get("account") or v.get("slurm_account")
    mem_raw = res_cfg.get("memory_gb_per_node", v.get("memory_gb_per_node"))
    mem_gb = float(mem_raw) if mem_raw is not None else None

    return ResourceRequestIR(
        nodes=nodes,
        ranks_per_node=ppn,
        total_ranks=total_ranks,
        cpus_per_rank=cpus,
        gpus_per_node=gpus,
        gpu_type=str(res_cfg["gpu_type"]) if res_cfg.get("gpu_type") else None,
        memory_gb_per_node=mem_gb,
        walltime_sec=walltime,
        partition_or_queue=str(partition) if partition else None,
        account_or_project=str(account) if account else None,
        exclusive_nodes=bool(res_cfg.get("exclusive_nodes", True)),
        spot_or_preemptible=bool(res_cfg.get("spot_or_preemptible", False)),
    )


def _get_static_app_meta(
    app_inst: Any, wl_obj: Any, app_name: str, app_version: str | None, workload_name: str
) -> tuple[
    tuple[ArtifactRefIR, ...],
    tuple[MetricExtractorIR, ...],
    tuple[str, ...],
    tuple[str, ...],
    dict[str, Any],
    tuple[str, ...],
]:
    """Cache static per-(app, version, workload) repo metadata across thousands of runs."""
    cache_key = (app_name, app_version, workload_name)
    cached = _APP_STATIC_META_CACHE.get(cache_key)
    if cached is not None:
        return cached

    inputs = _extract_inputs(app_inst, wl_obj, app_name)
    extractors = _extract_app_foms(app_inst)

    base_tags: list[str] = []
    if app_inst is not None and hasattr(app_inst, "tags"):
        app_tags = getattr(app_inst, "tags", ())
        if isinstance(app_tags, (list, tuple, set)):
            for t in app_tags:
                if str(t) not in base_tags:
                    base_tags.append(str(t))
    if wl_obj is not None and getattr(wl_obj, "tags", None):
        for t in wl_obj.tags:
            if str(t) not in base_tags:
                base_tags.append(str(t))

    archive_patterns: list[str] = []
    if app_inst is not None and isinstance(getattr(app_inst, "archive_patterns", None), Mapping):
        for pat_dict in app_inst.archive_patterns.values():
            if isinstance(pat_dict, Mapping):
                archive_patterns.extend(str(p) for p in pat_dict)

    sw_specs: dict[str, Any] = {}
    if app_inst is not None and isinstance(getattr(app_inst, "software_specs", None), Mapping):
        for spec_dict in app_inst.software_specs.values():
            if isinstance(spec_dict, Mapping):
                for pname, sobj in spec_dict.items():
                    ps = getattr(sobj, "pkg_spec", None)
                    if ps:
                        sw_specs[str(pname)] = {"pkg_spec": str(ps)}

    hooks = V1PhaseHookBridge.discover_custom_phase_hooks(app_inst)
    meta = (
        inputs,
        extractors,
        tuple(base_tags),
        tuple(dict.fromkeys(archive_patterns)),
        sw_specs,
        hooks,
    )
    if app_inst is not None:
        _APP_STATIC_META_CACHE[cache_key] = meta
    return meta


def lower_application(record: ExpandedExperimentRecord) -> ApplicationLoweringResult:
    """Lower an expanded v1 experiment record + `ApplicationBase` object into `WorkloadIR`."""
    app_inst = record.app_inst or load_application_instance(record.app_name, record.app_version)
    wl_obj = _find_workload_obj(app_inst, record.workload_name)
    expander = TwoPhaseExpander(record.variables, no_expand_vars=frozenset(record.no_expand_vars))

    executables = _build_executables(app_inst, wl_obj, record, expander)
    inputs, extractors, base_tags, archive_patterns, sw_specs, phase_hooks = _get_static_app_meta(
        app_inst, wl_obj, record.app_name, record.app_version, record.workload_name
    )
    assertions = _extract_assertions(app_inst, record, expander)
    env_vars, env_cmds = _extract_env_vars(record.env_vars, expander)
    resources = _extract_resources(record)

    tags: list[str] = list(record.tags)
    for t in base_tags:
        if t not in tags:
            tags.append(t)

    clean_vars: dict[str, Any] = {}
    for k, val in record.variables.items():
        ks = str(k)
        if ks in _VOLATILE_VAR_KEYS:
            continue
        if isinstance(val, (str, int, float, bool)) or val is None:
            clean_vars[ks] = val
        elif isinstance(val, (list, tuple)):
            clean_vars[ks] = list(val)
        elif isinstance(val, Mapping):
            clean_vars[ks] = copy.deepcopy(dict(val))

    source_ref = f"repo:builtin/applications/{record.app_name}" if app_inst is not None else None
    workload_ir = WorkloadIR(
        name=record.workload_name,
        application=record.app_name,
        authoring_tier=2,
        executables=executables,
        inputs=inputs,
        variables=clean_vars,
        env_vars=env_vars,
        metric_extractors=extractors,
        tags=tuple(tags),
        source_ref=source_ref,
    )

    return ApplicationLoweringResult(
        workload=workload_ir,
        inputs=inputs,
        assertions=assertions,
        resources=resources,
        env_vars=env_vars,
        env_scope_commands=env_cmds,
        v1_phase_hooks=phase_hooks,
        v1_archive_patterns=archive_patterns,
        software_specs=dict(sw_specs),
    )
