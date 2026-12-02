# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Pass 5 ModifierBase (`modkit`) -> `ModifierIR` + `RankWrapperIR` Lowering & Bridges."""

from __future__ import annotations

import copy
import shlex
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ramble.ir.compat.workspace import RambleDeprecationWarning
from ramble.ir.models import (
    MetricExtractorIR,
    ModifierIR,
    RankWrapperIR,
    ScopeCommandIR,
    SidecarSpecIR,
)

#: Curated v2 priority / capability metadata for known modifiers (ADR-09).
KNOWN_MODIFIER_META: dict[str, dict[str, Any]] = {
    "darshan": {"priority": 30, "claims": ("io_interposer",), "requires": ()},
    "caliper": {
        "priority": 50,
        "claims_by_mode": {"cuda": ("cupti_profiler",), "rocm": ("roctracer_profiler",)},
        "claims": (),
        "requires": (),
        "default_env_by_mode": {
            "cuda": {"CALI_CONFIG": "runtime-report,cuda,mpi,output=profile.cali"},
            "mpi": {"CALI_CONFIG": "runtime-report,mpi,output=profile.cali"},
            "time-report": {"CALI_CONFIG": "runtime-report,output=profile.cali"},
        },
    },
    "nsys": {"priority": 50, "claims": ("cupti_profiler",), "requires": ()},
    "intel-vtune": {"priority": 50, "claims": ("pmu_counters",), "requires": ()},
    "intel-aps": {"priority": 50, "claims": ("pmu_counters",), "requires": ()},
    "perf": {"priority": 50, "claims": ("pmu_counters",), "requires": ()},
    "otel_telemetry": {
        "priority": 20,
        "claims": (),
        "requires": ("node_sidecar",),
        "sidecar": {"name": "otel-collector", "argv": ("otelcol", "--config=/etc/otel.yaml")},
    },
    "dcgm_telemetry": {
        "priority": 20,
        "claims": (),
        "requires": ("node_sidecar",),
        "sidecar": {"name": "dcgm-exporter", "argv": ("dcgm-exporter",)},
    },
    "tfevents_bridge": {"priority": 40, "claims": (), "requires": ()},
}


@dataclass
class ModifierLoweringResult:
    """Combined Pass 5 outputs from lowering a list of modifiers."""

    modifiers: tuple[ModifierIR, ...] = ()
    variable_modifications: dict[str, Any] = field(default_factory=dict)
    env_vars: dict[str, str] = field(default_factory=dict)
    rank_wrappers: tuple[RankWrapperIR, ...] = ()
    allocation_setup: tuple[ScopeCommandIR, ...] = ()
    node_sidecars: tuple[SidecarSpecIR, ...] = ()
    epilogue: tuple[ScopeCommandIR, ...] = ()
    package_specs: dict[str, Any] = field(default_factory=dict)
    archive_patterns: tuple[str, ...] = ()
    no_expand_vars: set[str] = field(default_factory=set)
    deprecation_warnings: list[str] = field(default_factory=list)


class V1ExecutableModifierBridge:
    """Tier B bridge inspecting legacy v1 `executable_modifier` callbacks in a dry sandbox."""

    @staticmethod
    def lower_executable_modifiers(
        mod_inst: Any,
        *,
        mod_name: str,
        priority: int,
        on_executables: tuple[str, ...],
        deprecation_warnings: list[str],
    ) -> tuple[list[RankWrapperIR], list[ScopeCommandIR], list[ScopeCommandIR]]:
        rank_wrappers: list[RankWrapperIR] = []
        alloc_setup: list[ScopeCommandIR] = []
        epilogue: list[ScopeCommandIR] = []

        exec_mods_map = getattr(mod_inst, "executable_modifiers", None)
        if not exec_mods_map:
            return rank_wrappers, alloc_setup, epilogue

        try:
            from ramble.util.executable import CommandExecutable
        except Exception:
            return rank_wrappers, alloc_setup, epilogue

        seen_names: set[str] = set()
        for when_set, exec_mod_dict in exec_mods_map.items():
            if hasattr(mod_inst, "expander") and mod_inst.expander is not None:
                try:
                    if not mod_inst.satisfy_when(when_set):
                        continue
                except Exception:
                    pass
            for exec_mod_name in exec_mod_dict:
                if exec_mod_name in seen_names:
                    continue
                seen_names.add(exec_mod_name)
                method = getattr(mod_inst, exec_mod_name, None)
                if not callable(method):
                    continue

                synthetic = CommandExecutable(
                    name="__ramble_ir_probe__",
                    template=["__RAMBLE_PROBE_CMD__"],
                    use_mpi=True,
                )
                before_tpl = list(synthetic.template)
                try:
                    pre_execs, post_execs = method(
                        "__ramble_ir_probe__",
                        synthetic,
                        app_inst=getattr(mod_inst, "app_inst", None),
                    )
                except Exception:
                    # Callback needs full runtime context -> preserve as legacy rewrite hook
                    hook_ref = f"mod:{mod_name}.{exec_mod_name}"
                    msg = (
                        f"Legacy v1 executable_modifier {hook_ref!r} could not be statically "
                        "lifted; preserved via V1ExecutableModifierBridge."
                    )
                    deprecation_warnings.append(msg)
                    warnings.warn(msg, RambleDeprecationWarning, stacklevel=4)
                    rank_wrappers.append(
                        RankWrapperIR(
                            name=f"{mod_name}_{exec_mod_name}",
                            owner=mod_name,
                            priority=priority,
                            on_executables=on_executables,
                            legacy_rewrite_hook=hook_ref,
                        )
                    )
                    continue

                # Lift pre_execs / post_execs into ScopeCommandIRs
                for idx, pre_cmd in enumerate(pre_execs or ()):
                    tpl_lines = getattr(pre_cmd, "template", [])
                    shell_str = "\n".join(str(line) for line in tpl_lines if line)
                    if shell_str:
                        alloc_setup.append(
                            ScopeCommandIR(
                                name=f"{mod_name}_{exec_mod_name}_pre_{idx}",
                                owner=mod_name,
                                priority=priority,
                                shell=shell_str,
                            )
                        )
                for idx, post_cmd in enumerate(post_execs or ()):
                    tpl_lines = getattr(post_cmd, "template", [])
                    shell_str = "\n".join(str(line) for line in tpl_lines if line)
                    if shell_str:
                        epilogue.append(
                            ScopeCommandIR(
                                name=f"{mod_name}_{exec_mod_name}_post_{idx}",
                                owner=mod_name,
                                priority=priority,
                                shell=shell_str,
                            )
                        )

                # Inspect if callback mutated synthetic.template in-place (prefix/suffix wrap)
                after_tpl = list(synthetic.template)
                if after_tpl != before_tpl:
                    if len(after_tpl) == 1 and "__RAMBLE_PROBE_CMD__" in after_tpl[0]:
                        prefix_s, suffix_s = after_tpl[0].split("__RAMBLE_PROBE_CMD__", 1)
                        prefix_argv = tuple(shlex.split(prefix_s)) if prefix_s.strip() else ()
                        suffix_argv = tuple(shlex.split(suffix_s)) if suffix_s.strip() else ()
                        rank_wrappers.append(
                            RankWrapperIR(
                                name=f"{mod_name}_{exec_mod_name}",
                                owner=mod_name,
                                priority=priority,
                                prefix_argv=prefix_argv,
                                suffix_argv=suffix_argv,
                                on_executables=on_executables,
                            )
                        )
                    else:
                        hook_ref = f"mod:{mod_name}.{exec_mod_name}"
                        msg = (
                            f"Legacy v1 executable_modifier {hook_ref!r} performs multi-command "
                            "template rewrites; tagged with legacy_rewrite_hook."
                        )
                        deprecation_warnings.append(msg)
                        warnings.warn(msg, RambleDeprecationWarning, stacklevel=4)
                        rank_wrappers.append(
                            RankWrapperIR(
                                name=f"{mod_name}_{exec_mod_name}",
                                owner=mod_name,
                                priority=priority,
                                on_executables=on_executables,
                                legacy_rewrite_hook=hook_ref,
                            )
                        )

        return rank_wrappers, alloc_setup, epilogue


def _load_modifier_instance(mod_name: str, mode: str | None) -> Any | None:
    try:
        import ramble.repository

        inst = ramble.repository.get(mod_name, object_type="modifiers")
        inst.set_usage_mode(mode or "")
        return inst
    except Exception:
        return None


def _extract_modifier_foms(mod_inst: Any) -> list[MetricExtractorIR]:
    extractors: list[MetricExtractorIR] = []
    foms_map = getattr(mod_inst, "figures_of_merit", None)
    if not isinstance(foms_map, Mapping):
        return extractors

    contexts_by_name: dict[str, dict[str, Any]] = {}
    ctx_map = getattr(mod_inst, "figures_of_merit_contexts", None)
    if isinstance(ctx_map, Mapping):
        for ctx_defs in ctx_map.values():
            if isinstance(ctx_defs, Mapping):
                for cname, cdef in ctx_defs.items():
                    if isinstance(cdef, Mapping):
                        contexts_by_name[str(cname)] = dict(cdef)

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
                        )
                    )
    return extractors


def _collect_modifier_var_mods(
    mod_inst: Any, current_vars: Mapping[str, Any], active_mode: str
) -> tuple[dict[str, Any], set[str]]:
    """Collect static variable_modification & modifier_variable defaults + no_expand_vars."""
    var_mods: dict[str, Any] = {}
    no_expand: set[str] = set()

    obj_vars = getattr(mod_inst, "object_variables", None)
    if isinstance(obj_vars, Mapping):
        for var_list in obj_vars.values():
            for var_def in var_list:
                vname = getattr(var_def, "name", None)
                if not vname:
                    continue
                if not getattr(var_def, "expandable", True):
                    no_expand.add(str(vname))
                default_val = getattr(var_def, "default", None)
                if default_val is not None and vname not in current_vars:
                    var_mods[str(vname)] = default_val

    vmods_map = getattr(mod_inst, "variable_modifications", None)
    if isinstance(vmods_map, Mapping):
        for when_set, vdict in vmods_map.items():
            # Simple mode filter on when_set strings like "<mod>_mode=<mode>"
            if any(
                "_mode=" in str(cond) and f"_mode={active_mode}" not in str(cond)
                for cond in when_set
            ):
                continue
            for vname, mod_list in vdict.items():
                for vm in mod_list:
                    method = getattr(vm, "method", "set")
                    modification = getattr(vm, "modification", "")
                    sep = getattr(vm, "separator", " ")
                    prev = var_mods.get(vname, current_vars.get(vname, ""))
                    if method == "append":
                        var_mods[str(vname)] = (
                            f"{prev}{sep}{modification}" if prev else str(modification)
                        )
                    elif method == "prepend":
                        var_mods[str(vname)] = (
                            f"{modification}{sep}{prev}" if prev else str(modification)
                        )
                    else:
                        var_mods[str(vname)] = modification

    return var_mods, no_expand


def compute_modifier_variable_modifications(
    modifier_specs: Sequence[Mapping[str, Any]],
    current_vars: Mapping[str, Any],
    variants: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], set[str]]:
    """Phase A helper invoked during Pass 4 before variable expansion finalizes executables."""
    combined_vars: dict[str, Any] = {}
    no_expand: set[str] = set()
    working = dict(current_vars)
    for spec in modifier_specs:
        if not isinstance(spec, Mapping) or not spec.get("name"):
            continue
        name = str(spec["name"])
        mode = str(spec["mode"]) if spec.get("mode") else None
        if mode == "disabled":
            continue
        inst = _load_modifier_instance(name, mode)
        if inst is None:
            continue
        active_mode = str(getattr(inst, "_usage_mode", None) or mode or "standard")
        mods, ne = _collect_modifier_var_mods(inst, working, active_mode)
        combined_vars.update(mods)
        working.update(mods)
        no_expand.update(ne)
    return combined_vars, no_expand


def lower_modifiers(
    modifier_specs: Sequence[Mapping[str, Any]],
    *,
    variables: Mapping[str, Any] | None = None,
    variants: Mapping[str, Any] | None = None,
) -> ModifierLoweringResult:
    """Lower a sequence of v1/v2 modifier dicts into `ModifierIR` + ExecutionPlan fragments."""
    cur_vars = dict(variables or {})
    modifiers_out: list[ModifierIR] = []
    var_mods_all: dict[str, Any] = {}
    env_vars_all: dict[str, str] = {}
    rank_wrappers: list[RankWrapperIR] = []
    alloc_setup: list[ScopeCommandIR] = []
    node_sidecars: list[SidecarSpecIR] = []
    epilogue: list[ScopeCommandIR] = []
    package_specs_all: dict[str, Any] = {}
    archive_patterns: list[str] = []
    no_expand_all: set[str] = set()
    deprecation_warnings: list[str] = []

    for raw_spec in modifier_specs:
        if isinstance(raw_spec, ModifierIR):
            modifiers_out.append(raw_spec)
            env_vars_all.update(raw_spec.env_vars)
            package_specs_all.update(raw_spec.package_specs)
            continue
        if not isinstance(raw_spec, Mapping) or not raw_spec.get("name"):
            continue

        name = str(raw_spec["name"])
        raw_mode = str(raw_spec["mode"]) if raw_spec.get("mode") else None
        if raw_mode == "disabled":
            continue

        on_exec_raw = raw_spec.get("on_executable") or raw_spec.get("on_executables")
        if isinstance(on_exec_raw, str):
            on_execs = (on_exec_raw,)
        elif isinstance(on_exec_raw, (list, tuple)) and on_exec_raw:
            on_execs = tuple(str(x) for x in on_exec_raw)
        else:
            on_execs = ("*",)

        mod_inst = _load_modifier_instance(name, raw_mode)
        known = KNOWN_MODIFIER_META.get(name, {})

        resolved_mode = (
            raw_mode
            or (str(getattr(mod_inst, "_usage_mode", "")) if mod_inst is not None else "")
            or "standard"
        )
        priority = int(raw_spec.get("priority", known.get("priority", 50)))

        claims_set: list[str] = list(raw_spec.get("claims", ()))
        if not claims_set:
            mode_claims = known.get("claims_by_mode", {}).get(resolved_mode, ())
            claims_set = list(mode_claims) or list(known.get("claims", ()))
        requires = tuple(str(x) for x in raw_spec.get("requires", known.get("requires", ())))
        conflicts_with = tuple(str(x) for x in raw_spec.get("conflicts_with", ()))

        mod_env: dict[str, str] = {}
        for k, v in known.get("default_env_by_mode", {}).get(resolved_mode, {}).items():
            mod_env[str(k)] = str(v)
        if isinstance(raw_spec.get("env_vars"), Mapping):
            for k, v in raw_spec["env_vars"].items():
                mod_env[str(k)] = str(v)

        mod_params: dict[str, Any] = (
            copy.deepcopy(dict(raw_spec["params"]))
            if isinstance(raw_spec.get("params"), Mapping)
            else {}
        )
        mod_pkgs: dict[str, Any] = (
            copy.deepcopy(dict(raw_spec["package_specs"]))
            if isinstance(raw_spec.get("package_specs"), Mapping)
            else {}
        )
        extractors: list[MetricExtractorIR] = []
        if isinstance(raw_spec.get("metric_extractors"), Sequence):
            extractors.extend(
                me if isinstance(me, MetricExtractorIR) else MetricExtractorIR.from_dict(me)
                for me in raw_spec["metric_extractors"]
            )

        source_ref = (
            str(raw_spec["source_ref"]) if raw_spec.get("source_ref") is not None else None
        )

        if mod_inst is not None:
            if source_ref is None:
                source_ref = f"repo:builtin/modifiers/{name}"
            vmods, ne = _collect_modifier_var_mods(mod_inst, cur_vars, resolved_mode)
            var_mods_all.update(vmods)
            no_expand_all.update(ne)
            for k, v in vmods.items():
                mod_params.setdefault(k, v)

            # Extract env_var_modifications
            ev_map = getattr(mod_inst, "env_var_modifications", None)
            if isinstance(ev_map, Mapping):
                for ev_dict in ev_map.values():
                    if isinstance(ev_dict, Mapping):
                        for ev_name, ev_mod in ev_dict.items():
                            val = getattr(ev_mod, "modification", None)
                            if val is not None:
                                mod_env.setdefault(str(ev_name), str(val))

            # Extract software_specs
            sw_specs = getattr(mod_inst, "software_specs", None)
            if isinstance(sw_specs, Mapping):
                for spec_dict in sw_specs.values():
                    if isinstance(spec_dict, Mapping):
                        for pkg_name, s_obj in spec_dict.items():
                            pkg_spec_str = getattr(s_obj, "pkg_spec", None)
                            if pkg_spec_str:
                                mod_pkgs.setdefault(str(pkg_name), {"pkg_spec": str(pkg_spec_str)})

            # Extract archive_patterns
            arch_map = getattr(mod_inst, "archive_patterns", None)
            if isinstance(arch_map, Mapping):
                for pat_dict in arch_map.values():
                    if isinstance(pat_dict, Mapping):
                        archive_patterns.extend(str(p) for p in pat_dict)

            # Extract FOMs if none explicitly provided
            if not extractors:
                extractors.extend(_extract_modifier_foms(mod_inst))

            # Bridge legacy executable_modifiers
            rw, setup_cmds, epi_cmds = V1ExecutableModifierBridge.lower_executable_modifiers(
                mod_inst,
                mod_name=name,
                priority=priority,
                on_executables=on_execs,
                deprecation_warnings=deprecation_warnings,
            )
            rank_wrappers.extend(rw)
            alloc_setup.extend(setup_cmds)
            epilogue.extend(epi_cmds)

        if "sidecar" in known:
            sc_def = known["sidecar"]
            node_sidecars.append(
                SidecarSpecIR(
                    name=str(sc_def["name"]),
                    owner=name,
                    argv=tuple(sc_def.get("argv", ())),
                    env_vars=mod_env,
                )
            )

        mod_ir = ModifierIR(
            name=name,
            mode=resolved_mode,
            priority=priority,
            params=mod_params,
            claims=tuple(claims_set),
            requires=requires,
            conflicts_with=conflicts_with,
            on_executables=on_execs,
            env_vars=mod_env,
            package_specs=mod_pkgs,
            metric_extractors=tuple(extractors),
            source_ref=source_ref,
        )
        modifiers_out.append(mod_ir)
        env_vars_all.update(mod_env)
        package_specs_all.update(mod_pkgs)

    return ModifierLoweringResult(
        modifiers=tuple(modifiers_out),
        variable_modifications=var_mods_all,
        env_vars=env_vars_all,
        rank_wrappers=tuple(rank_wrappers),
        allocation_setup=tuple(alloc_setup),
        node_sidecars=tuple(node_sidecars),
        epilogue=tuple(epilogue),
        package_specs=package_specs_all,
        archive_patterns=tuple(dict.fromkeys(archive_patterns)),
        no_expand_vars=no_expand_all,
        deprecation_warnings=deprecation_warnings,
    )
