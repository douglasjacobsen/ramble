# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""7-Pass v1 -> IR Compatibility Compiler Driver (`ramble.ir.compat.pipeline`)."""

from __future__ import annotations

import copy
import dataclasses
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ramble.ir.canonical import (
    compute_experiment_spec_hash,
    compute_ir_hash,
    compute_plan_hash,
)
from ramble.ir.compat.application import (
    _VOLATILE_VAR_KEYS,
    introspect_app_defaults,
    load_application_instance,
    lower_application,
    parse_v2_assertion_dict,
)
from ramble.ir.compat.expander import (
    DEFERRED_MATERIALIZATION_TOKENS,
    ChainEdgeSpec,
    ExpandedExperimentRecord,
    compute_sweep_keys_by_template,
    expand_experiments_from_snapshot,
)
from ramble.ir.compat.modifier import (
    ModifierLoweringResult,
    compute_modifier_variable_modifications,
    lower_modifiers,
)
from ramble.ir.compat.package_manager import lower_environment_stack
from ramble.ir.compat.workflow_manager import lower_system_and_launcher
from ramble.ir.compat.workspace import (
    CompatConflictError,
    WorkspaceSnapshot,
    load_workspace_snapshot,
    load_yaml_snapshot,
    merge_scope_chain,
    normalize_state_store_uri,
)
from ramble.ir.enums import (
    AssertionScope,
    CampaignMode,
    FaultClass,
    MaterializationMode,
    ValidationMode,
)
from ramble.ir.ids import derive_static_run_id, generate_uuidv7
from ramble.ir.models import (
    ArtifactRefIR,
    AssertionIR,
    CampaignIR,
    CheckpointContractIR,
    DependencyEdgeIR,
    EnvironmentStackIR,
    ExecutionPlanIR,
    ExperimentIR,
    ModifierIR,
    PolicySpecIR,
    ProvenanceBundleIR,
    ResourceRequestIR,
    RetryPolicyIR,
    SystemProfileIR,
    V1CompatMetadataIR,
    WorkloadIR,
)
from ramble.ir.validate import validate_campaign


def _parse_retry_policy(raw: Mapping[str, Any] | None) -> RetryPolicyIR:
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


def _check_modifier_conflicts(modifiers: Sequence[ModifierIR]) -> tuple[str, ...]:
    """Validate exclusive modifier claims & explicit conflicts_with rules in Pass 6."""
    claim_owners: dict[str, str] = {}
    mod_names = {m.name for m in modifiers}
    for m in modifiers:
        for conflict in m.conflicts_with:
            if conflict in mod_names and conflict != m.name:
                raise CompatConflictError(
                    f"Modifier {m.name!r} conflicts with active modifier {conflict!r}"
                )
        for claim in m.claims:
            if claim in claim_owners and claim_owners[claim] != m.name:
                raise CompatConflictError(
                    f"Exclusive capability claim {claim!r} contested by "
                    f"{claim_owners[claim]!r} and {m.name!r}"
                )
            claim_owners[claim] = m.name
    return tuple(sorted(claim_owners.keys()))


def _compile_exported_single_experiment(
    snapshot: WorkspaceSnapshot, *, campaign_id: str
) -> CampaignIR:
    """Lossless replay compiler for a standalone exported Tier 2 `ramble.yaml`."""
    ramble_cfg = snapshot.ramble_config
    apps = ramble_cfg.get("applications", {})
    raw_sys = ramble_cfg.get("system")
    raw_env = ramble_cfg.get("environment")
    raw_retry = ramble_cfg.get("retry")
    mat_str = str(ramble_cfg.get("materialize", MaterializationMode.EAGER.value))
    state_uri = normalize_state_store_uri(
        str(ramble_cfg["state_store"]) if ramble_cfg.get("state_store") else None,
        snapshot.root,
    )

    systems_map: dict[str, SystemProfileIR] = {}
    shared_envs: dict[str, EnvironmentStackIR] = {}
    experiments_out: list[ExperimentIR] = []

    for app_name, app_body in apps.items():
        if not isinstance(app_body, Mapping):
            continue
        for wl_name, wl_body in app_body.get("workloads", {}).items():
            if not isinstance(wl_body, Mapping):
                continue
            for exp_name, exp_body in wl_body.get("experiments", {}).items():
                if not isinstance(exp_body, Mapping):
                    continue
                exp_env_cfg = exp_body.get("environment") or raw_env or {}
                stack = lower_environment_stack(
                    package_manager_name="user-managed",
                    env_name=str(exp_env_cfg.get("stack_id", app_name)),
                    v2_environment_cfg=exp_env_cfg,
                    base_dir=snapshot.root,
                )
                shared_envs[stack.stack_id] = stack

                res_cfg = exp_body.get("resources") or {}
                resources = (
                    ResourceRequestIR.from_dict(res_cfg)
                    if isinstance(res_cfg, Mapping) and res_cfg
                    else ResourceRequestIR()
                )
                sys_cfg = exp_body.get("system") or raw_sys
                sys_prof, outer, _ = lower_system_and_launcher(
                    workflow_manager=None,
                    system_name=str(sys_cfg) if isinstance(sys_cfg, str) else None,
                    resources=resources,
                    explicit_system_spec=sys_cfg if isinstance(sys_cfg, Mapping) else None,
                )
                systems_map[sys_prof.name] = sys_prof

                wl_spec = exp_body.get("workload_spec")
                if isinstance(wl_spec, Mapping):
                    workload = WorkloadIR.from_dict(wl_spec)
                else:
                    raise ValueError("Missing workload_spec in exported YAML")

                raw_mods = exp_body.get("modifiers", ramble_cfg.get("modifiers", ()))
                mods = tuple(
                    m if isinstance(m, ModifierIR) else ModifierIR.from_dict(m) for m in raw_mods
                )
                raw_asserts = exp_body.get("assertions", ())
                assertions = tuple(parse_v2_assertion_dict(a) for a in raw_asserts)
                retry_pol = _parse_retry_policy(exp_body.get("retry") or raw_retry)
                params = (
                    dict(exp_body["params"]) if isinstance(exp_body.get("params"), Mapping) else {}
                )
                fqn = f"{app_name}.{wl_name}.{exp_name}"
                run_id = derive_static_run_id(campaign_id, fqn, 0)
                claims = _check_modifier_conflicts(mods)

                plan = ExecutionPlanIR(
                    run_id=run_id,
                    attempt=1,
                    outer_launcher=outer,
                    env_vars=dict(workload.env_vars),
                    declared_claims=claims,
                    conflicts_validated=True,
                )
                plan = dataclasses.replace(plan, plan_hash=compute_plan_hash(plan))

                exp_ir = ExperimentIR(
                    campaign_id=campaign_id,
                    run_id=run_id,
                    name=fqn,
                    workload=workload,
                    system=sys_prof,
                    environment=stack,
                    env_hash=stack.env_hash,
                    resources=resources,
                    params=params,
                    modifiers=mods,
                    assertions=assertions,
                    retry_policy=retry_pol,
                    execution_plan=plan,
                    v1_compat=V1CompatMetadataIR(
                        source_format="v1_ramble_yaml",
                        experiment_fqn=fqn,
                        workspace_relative_dir=f"experiments/{app_name}/{wl_name}/{exp_name}",
                    ),
                )
                exp_ir = dataclasses.replace(
                    exp_ir, experiment_spec_hash=compute_experiment_spec_hash(exp_ir)
                )
                experiments_out.append(exp_ir)

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    camp = CampaignIR(
        campaign_id=campaign_id,
        name=snapshot.name,
        mode=CampaignMode.MATRIX,
        state_store_uri=state_uri,
        materialize=MaterializationMode(mat_str),
        systems=systems_map,
        shared_environments=shared_envs,
        experiments=tuple(experiments_out),
        provenance=ProvenanceBundleIR(
            campaign_id=campaign_id,
            ramble_version="2.0.0",
            created_at_utc=now_utc,
        ),
        created_at_utc=now_utc,
        v1_compat=V1CompatMetadataIR(
            source_format="v1_ramble_yaml",
            v1_upload_config=snapshot.v1_upload_config,
        ),
    )
    camp = dataclasses.replace(camp, ir_hash=compute_ir_hash(camp))
    return validate_campaign(camp, mode=ValidationMode.STRICT)


def _is_exported_tier2_yaml(ramble_cfg: Mapping[str, Any]) -> bool:
    apps = ramble_cfg.get("applications")
    if not isinstance(apps, Mapping):
        return False
    for app_body in apps.values():
        if not isinstance(app_body, Mapping):
            continue
        for wl_body in app_body.get("workloads", {}).values():
            if not isinstance(wl_body, Mapping):
                continue
            for exp_body in wl_body.get("experiments", {}).values():
                if isinstance(exp_body, Mapping) and "workload_spec" in exp_body:
                    return True
    return False


_V2_ONLY_TOP_LEVEL_KEYS = frozenset(
    {"policy", "campaign_assertions", "materialize", "state_store", "environment", "retry"}
)

_CANONICAL_PATH_TOKENS: dict[str, str] = {
    "experiment_run_dir": "{experiment_run_dir}",
    "log_file": "{log_file}",
    "execute_experiment": "{execute_experiment}",
    "log_dir": "{experiment_run_dir}",
    "checkpoint_dir": "{checkpoint_dir}",
    "workspace_root": "{workspace_root}",
    "workspace_inputs": "{input_dir}",
    "workspace_software": "{software_dir}",
    "workspace_experiments": "{workspace_root}/experiments",
    "workspace_configs": "{workspace_root}/configs",
    "workspace_logs": "{workspace_root}/logs",
    "workspace_shared": "{workspace_root}/shared",
    "workspace_archives": "{workspace_root}/archive",
    "workspace_deployments": "{workspace_root}/deployments",
    "workspace_results": "{workspace_root}/results",
    "workspace_tables": "{workspace_root}/tables",
    "experiments_file": "{workspace_root}/all_experiments",
}


def _coerce_typed_scalar(val: Any) -> Any:
    if isinstance(val, (int, float, bool)) or val is None:
        return val
    if isinstance(val, str):
        s = val.strip()
        if s and (s.isdigit() or (s.startswith("-") and s[1:].isdigit())):
            try:
                return int(s)
            except ValueError:
                return val
    return val


def _normalize_workspace_paths(
    value: Any,
    replacements: Sequence[tuple[str, str]],
) -> Any:
    """Replace concrete workspace paths with symbolic Phase B deferred tokens."""
    if not isinstance(value, str) or not value:
        return value
    out = value
    for src, dst in replacements:
        if src and src in out:
            out = out.replace(src, dst)
    return out


def _snapshot_eligible_for_real_workspace_expansion(snapshot: WorkspaceSnapshot) -> bool:
    """Return True when a workspace can be expanded via Ramble's real `ExperimentSet`."""
    if not snapshot.is_workspace_dir:
        return False
    ramble_cfg = snapshot.ramble_config
    if any(k in ramble_cfg for k in _V2_ONLY_TOP_LEVEL_KEYS):
        return False
    apps_cfg = ramble_cfg.get("applications")
    if not isinstance(apps_cfg, Mapping) or not apps_cfg:
        return False

    # Verify every declared app & workload exists in the active Ramble repo and has no chains
    for raw_app_key, app_body in apps_cfg.items():
        if not isinstance(app_body, Mapping):
            continue
        app_name, _, app_ver = str(raw_app_key).partition("@")
        inst = load_application_instance(app_name, app_ver or None)
        if inst is None:
            return False
        workloads_cfg = app_body.get("workloads")
        if not isinstance(workloads_cfg, Mapping):
            continue
        known_wls: set[str] = set()
        for wl_dict in getattr(inst, "workloads", {}).values():
            if isinstance(wl_dict, Mapping):
                known_wls.update(str(k) for k in wl_dict)
        for wl_name, wl_body in workloads_cfg.items():
            if str(wl_name) not in known_wls:
                return False
            if isinstance(wl_body, Mapping):
                for exp_body in (wl_body.get("experiments") or {}).values():
                    if isinstance(exp_body, Mapping) and exp_body.get("chained_experiments"):
                        return False
    return True


def _merge_env_var_sets(env_sets: Sequence[Any]) -> dict[str, Any]:
    """Combine Ramble `ApplicationBase._env_variable_sets` list into a merged dict."""
    merged: dict[str, Any] = {}
    set_map: dict[str, Any] = {}
    append_list: list[Any] = []
    prepend_list: list[Any] = []
    unset_list: list[Any] = []
    for entry in env_sets:
        if not isinstance(entry, Mapping):
            continue
        if isinstance(entry.get("set"), Mapping):
            for k, v in entry["set"].items():
                set_map[str(k)] = v
        if isinstance(entry.get("append"), list):
            append_list.extend(entry["append"])
        if isinstance(entry.get("prepend"), list):
            prepend_list.extend(entry["prepend"])
        if isinstance(entry.get("unset"), list):
            unset_list.extend(entry["unset"])
    if set_map:
        merged["set"] = set_map
    if append_list:
        merged["append"] = append_list
    if prepend_list:
        merged["prepend"] = prepend_list
    if unset_list:
        merged["unset"] = unset_list
    return merged


def _build_scoped_lookup(
    snapshot: WorkspaceSnapshot,
) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Pre-merge scope chains per `(app_name, workload_name, exp_template_name)`."""
    out: dict[tuple[str, str, str], dict[str, Any]] = {}
    ramble_cfg = snapshot.ramble_config
    apps_cfg = ramble_cfg.get("applications")
    if not isinstance(apps_cfg, Mapping):
        return out
    for raw_app_key, app_body in apps_cfg.items():
        if not isinstance(app_body, Mapping):
            continue
        app_name, _, _ = str(raw_app_key).partition("@")
        for wl_name, wl_body in (app_body.get("workloads") or {}).items():
            if not isinstance(wl_body, Mapping):
                continue
            for exp_tpl, exp_body in (wl_body.get("experiments") or {}).items():
                exp_map = exp_body if isinstance(exp_body, Mapping) else {}
                out[(app_name, str(wl_name), str(exp_tpl))] = merge_scope_chain(
                    ramble_cfg, app_body, wl_body, exp_map
                )
    return out


def _expand_records_from_real_workspace(
    ws_root: Path,
    snapshot: WorkspaceSnapshot,
    *,
    workspace_obj: Any | None = None,
) -> tuple[list[ExpandedExperimentRecord], list[ChainEdgeSpec]] | None:
    """Delegate real v1 workspace expansion to `Workspace.build_experiment_set()` + `expander`."""
    if not _snapshot_eligible_for_real_workspace_expansion(snapshot):
        return None

    try:
        import ramble.workspace as rw
    except Exception:
        return None

    prev_active = rw.active_workspace()
    target_resolved = ws_root.resolve()
    ws: Any
    need_restore = False

    try:
        if workspace_obj is not None:
            ws = workspace_obj
            if prev_active is not ws:
                rw.activate(ws)
                need_restore = True
            ws._re_read()
        elif prev_active is not None and Path(prev_active.root).resolve() == target_resolved:
            ws = prev_active
            ws._re_read()
        else:
            ws = rw.Workspace(str(ws_root))
            rw.activate(ws)
            need_restore = True

        with ws.read_transaction():
            exp_set = ws.build_experiment_set(
                die_on_validate_error=False,
                check_environments=False,
            )
    except (Exception, SystemExit):
        return None
    finally:
        if need_restore:
            try:
                if prev_active is not None:
                    rw.activate(prev_active)
                else:
                    rw.deactivate()
            except Exception:
                pass

    # Build deduplicated longest-first workspace root prefixes (handles macOS /var -> /private/var)
    root_variants: list[str] = []
    for cand in (str(ws.root), str(Path(ws.root).resolve()), str(ws_root), str(target_resolved)):
        cleaned = cand.rstrip("/")
        if cleaned and cleaned not in root_variants:
            root_variants.append(cleaned)
    root_variants.sort(key=len, reverse=True)

    sweep_keys_by_tpl = compute_sweep_keys_by_template(snapshot)
    scoped_by_tpl = _build_scoped_lookup(snapshot)

    records: list[ExpandedExperimentRecord] = []
    repeat_base_cache: dict[
        tuple[str, str, str],
        tuple[
            dict[str, Any],
            dict[str, Any],
            dict[str, Any],
            dict[str, Any],
            list[dict[str, Any]],
            set[str],
            dict[str, Any],
        ],
    ] = {}

    for fqn, app_inst, _ in exp_set.all_experiments():
        if app_inst.is_template or app_inst.repeats.is_repeat_base:
            continue

        app_name = str(app_inst.name)
        raw_vars = app_inst.variables
        app_spec = str(raw_vars.get("application_spec") or app_name)
        _, _, app_ver = app_spec.partition("@")
        wl_name = str(app_inst.expander.workload_name)
        wl_tpl = str(raw_vars.get("workload_template_name") or wl_name)
        exp_name = str(app_inst.expander.experiment_name)
        raw_exp_tpl = str(raw_vars.get("experiment_template_name") or exp_name)
        rep_idx = int(app_inst.repeats.repeat_index or 0)
        exp_tpl = (
            raw_exp_tpl[: -(len(str(rep_idx)) + 1)]
            if rep_idx > 0 and raw_exp_tpl.endswith(f".{rep_idx}")
            else raw_exp_tpl
        )
        base_exp_name = (
            exp_name[: -(len(str(rep_idx)) + 1)]
            if rep_idx > 0 and exp_name.endswith(f".{rep_idx}")
            else exp_name
        )
        rep_key = (app_name, wl_name, base_exp_name)
        scoped = (
            scoped_by_tpl.get((app_name, wl_name, exp_tpl))
            or scoped_by_tpl.get((app_name, wl_tpl, exp_tpl))
            or {}
        )

        cached_base = repeat_base_cache.get(rep_key) if rep_idx > 0 else None
        if cached_base is not None:
            (
                base_norm_vars,
                base_sweep_params,
                base_variants,
                base_env_vars,
                base_mods,
                base_no_expand,
                base_scoped,
            ) = cached_base
            rep_vars = dict(base_norm_vars)
            rep_vars["experiment_name"] = exp_name
            rep_vars["experiment_namespace"] = str(fqn)
            rep_vars["repeat_index"] = rep_idx
            rep_vars["is_repeat_child"] = True
            rep_vars["is_repeat_parent"] = False
            records.append(
                ExpandedExperimentRecord(
                    app_name=app_name,
                    app_version=app_ver or None,
                    workload_name=wl_name,
                    exp_template_name=exp_tpl,
                    exp_name=exp_name,
                    fqn=str(fqn),
                    repeat_index=rep_idx,
                    is_template=False,
                    sweep_params=dict(base_sweep_params),
                    variables=rep_vars,
                    variants=base_variants,
                    env_vars=base_env_vars,
                    modifiers=base_mods,
                    success_criteria=base_scoped.get("success_criteria", []),
                    assertions=base_scoped.get("assertions", []),
                    chained_experiments=[],
                    formatted_executables=base_scoped.get("formatted_executables", {}),
                    internals=base_scoped.get("internals", {}),
                    tags=list(base_scoped.get("tags", [])),
                    resources=base_scoped.get("resources", {}),
                    retry=base_scoped.get("retry", {}),
                    environment=base_scoped.get("environment", {}),
                    no_expand_vars=set(base_no_expand),
                    app_inst=app_inst,
                )
            )
            continue

        # Build longest-first workspace/experiment path replacements back to Phase B tokens
        exp_run_dir_val = str(
            app_inst.expander.expand_var_name("experiment_run_dir") or ""
        ).rstrip("/")
        log_file_val = str(app_inst.expander.expand_var_name("log_file") or "")
        replacements: list[tuple[str, str]] = []
        if log_file_val and not log_file_val.startswith("{"):
            replacements.append((log_file_val, "{log_file}"))
        if exp_run_dir_val and not exp_run_dir_val.startswith("{"):
            replacements.append((f"{exp_run_dir_val}/execute_experiment", "{execute_experiment}"))
            replacements.append((exp_run_dir_val, "{experiment_run_dir}"))
        for rv in root_variants:
            replacements.append((f"{rv}/inputs", "{input_dir}"))
            replacements.append((f"{rv}/software", "{software_dir}"))
            replacements.append((rv, "{workspace_root}"))

        no_expand: set[str] = {str(v) for v in (getattr(app_inst, "no_expand_vars", None) or ())}
        exp_env_name = str(raw_vars.get("env_name") or app_name)

        norm_vars: dict[str, Any] = {}
        for k, raw_val in raw_vars.items():
            ks = str(k)
            if ks in _VOLATILE_VAR_KEYS:
                continue
            if ks in DEFERRED_MATERIALIZATION_TOKENS:
                norm_vars[ks] = f"{{{ks}}}"
                continue
            if ks in _CANONICAL_PATH_TOKENS:
                norm_vars[ks] = _CANONICAL_PATH_TOKENS[ks]
                continue
            if ks == "application_input_dir":
                norm_vars[ks] = f"{{input_dir}}/{app_name}"
                continue
            if ks == "workload_input_dir":
                norm_vars[ks] = f"{{input_dir}}/{app_name}/{wl_name}"
                continue
            if ks == "application_run_dir":
                norm_vars[ks] = f"{{workspace_root}}/experiments/{app_name}"
                continue
            if ks == "workload_run_dir":
                norm_vars[ks] = f"{{workspace_root}}/experiments/{app_name}/{wl_name}"
                continue
            if ks == "license_input_dir":
                norm_vars[ks] = f"{{workspace_root}}/shared/licenses/{app_name}"
                continue
            if ks == "env_path":
                norm_vars[ks] = f"{{software_dir}}/{exp_env_name}"
                continue

            if ks in no_expand:
                norm_vars[ks] = raw_val
                continue

            if isinstance(raw_val, (int, float, bool)) or raw_val is None:
                norm_vars[ks] = raw_val
            elif isinstance(raw_val, str):
                expanded = app_inst.expander.expand_var_name(ks)
                normalized = _normalize_workspace_paths(expanded, replacements)
                if ks in (
                    "n_nodes",
                    "processes_per_node",
                    "n_ranks",
                    "n_threads",
                    "gpus_per_node",
                ):
                    norm_vars[ks] = _coerce_typed_scalar(normalized)
                else:
                    norm_vars[ks] = normalized
            elif isinstance(raw_val, (list, tuple)):
                norm_vars[ks] = list(raw_val)
            else:
                norm_vars[ks] = str(raw_val)

        # Resolve active variants cleanly
        variants_map: dict[str, Any] = dict(scoped.get("variants") or {})
        try:
            ev = app_inst.experiment_variants()
            for vk in ("package_manager", "workflow_manager", "system", "platform"):
                if vk not in variants_map:
                    vval = ev.value(vk)
                    if vval is not None:
                        variants_map[vk] = str(vval)
        except Exception:
            pass

        # Resolve env_vars from ApplicationBase._env_variable_sets (or scoped fallback)
        raw_env_sets = getattr(app_inst, "_env_variable_sets", None)
        if isinstance(raw_env_sets, list) and raw_env_sets:
            env_vars_cfg = _merge_env_var_sets(raw_env_sets)
        else:
            env_vars_cfg = dict(scoped.get("env_vars") or {})

        # Resolve modifiers cleanly (plain Python dicts)
        raw_mods = getattr(app_inst, "modifiers", None) or scoped.get("modifiers") or []
        mods_list: list[dict[str, Any]] = [
            {str(mk): mv for mk, mv in m.items()} for m in raw_mods if isinstance(m, Mapping)
        ]

        # Extract concrete typed sweep params
        sweep_keys = (
            sweep_keys_by_tpl.get((app_name, wl_name, exp_tpl))
            or sweep_keys_by_tpl.get((app_name, wl_tpl, exp_tpl))
            or set()
        )
        sweep_params: dict[str, Any] = {}
        for sk in sorted(sweep_keys):
            if sk in norm_vars:
                sweep_params[sk] = _coerce_typed_scalar(norm_vars[sk])

        if rep_idx > 0:
            repeat_base_cache[rep_key] = (
                norm_vars,
                sweep_params,
                variants_map,
                env_vars_cfg,
                mods_list,
                no_expand,
                scoped,
            )

        rec_vars = dict(norm_vars)
        rec_vars["experiment_name"] = exp_name
        rec_vars["experiment_namespace"] = str(fqn)
        rec_vars["repeat_index"] = rep_idx
        rec_vars["is_repeat_child"] = rep_idx > 0
        rec_vars["is_repeat_parent"] = False

        records.append(
            ExpandedExperimentRecord(
                app_name=app_name,
                app_version=app_ver or None,
                workload_name=wl_name,
                exp_template_name=exp_tpl,
                exp_name=exp_name,
                fqn=str(fqn),
                repeat_index=rep_idx,
                is_template=False,
                sweep_params=dict(sweep_params),
                variables=rec_vars,
                variants=variants_map,
                env_vars=env_vars_cfg,
                modifiers=mods_list,
                success_criteria=list(scoped.get("success_criteria") or ()),
                assertions=list(scoped.get("assertions") or ()),
                chained_experiments=[],
                formatted_executables=dict(
                    getattr(app_inst, "formatted_executables", None)
                    or scoped.get("formatted_executables")
                    or {}
                ),
                internals=dict(
                    getattr(app_inst, "internals", None) or scoped.get("internals") or {}
                ),
                tags=list(scoped.get("tags") or ()),
                resources=dict(scoped.get("resources") or {}),
                retry=dict(scoped.get("retry") or {}),
                environment=dict(scoped.get("environment") or {}),
                no_expand_vars=set(no_expand),
                app_inst=app_inst,
            )
        )

    return records, []


def compile_snapshot(
    snapshot: WorkspaceSnapshot,
    *,
    campaign_id: str | None = None,
    strict_compat: bool = False,
    records_override: tuple[list[ExpandedExperimentRecord], list[ChainEdgeSpec]] | None = None,
) -> CampaignIR:
    """Execute Passes 3-7 over a `WorkspaceSnapshot` and return a validated `CampaignIR`."""
    cid = campaign_id or generate_uuidv7()
    ramble_cfg = snapshot.ramble_config

    # Delegate Tier 1 inline YAML (`ramble.workloads:` without `applications:`)
    if "workloads" in ramble_cfg and "applications" not in ramble_cfg:
        from ramble.ir.inline import compile_inline_dict

        return compile_inline_dict(
            ramble_cfg,
            campaign_id=cid,
            name=snapshot.name,
            base_dir=snapshot.root,
        )

    # Lossless replay path for exported Tier 2 YAML
    if _is_exported_tier2_yaml(ramble_cfg):
        return _compile_exported_single_experiment(snapshot, campaign_id=cid)

    # Pass 4: ExperimentSet Expansion
    if records_override is not None:
        records, chain_edges = records_override
    else:
        records, chain_edges = expand_experiments_from_snapshot(
            snapshot,
            app_defaults_lookup=introspect_app_defaults,
            modifier_var_mod_lookup=compute_modifier_variable_modifications,
        )

    return _lower_records_to_campaign(
        snapshot=snapshot,
        records=records,
        chain_edges=chain_edges,
        campaign_id=cid,
        strict_compat=strict_compat,
    )


def _lower_records_to_campaign(
    *,
    snapshot: WorkspaceSnapshot,
    records: Sequence[ExpandedExperimentRecord],
    chain_edges: Sequence[ChainEdgeSpec],
    campaign_id: str,
    strict_compat: bool = False,
) -> CampaignIR:
    ramble_cfg = snapshot.ramble_config
    raw_sw = ramble_cfg.get("software")
    software_cfg: Mapping[str, Any] = raw_sw if isinstance(raw_sw, Mapping) else {}
    raw_cfg = ramble_cfg.get("config")
    cfg_section: Mapping[str, Any] = raw_cfg if isinstance(raw_cfg, Mapping) else {}

    # Materialization mode: v1 defaults to EAGER unless explicitly configured
    raw_mat = (
        ramble_cfg.get("materialize")
        or cfg_section.get("materialize")
        or cfg_section.get("materialization")
        or "eager"
    )
    mat_str = str(raw_mat).lower()
    if mat_str == "auto":
        eager_thresh = int(cfg_section.get("eager_threshold_runs") or 1000)
        materialize = (
            MaterializationMode.EAGER
            if len(records) <= eager_thresh and not chain_edges
            else MaterializationMode.LAZY
        )
    else:
        materialize = MaterializationMode(mat_str)

    raw_state_uri = ramble_cfg.get("state_store") or cfg_section.get("state_store")
    state_store_uri = normalize_state_store_uri(
        str(raw_state_uri) if raw_state_uri else None, snapshot.root
    )

    default_retry = _parse_retry_policy(
        ramble_cfg.get("retry") if isinstance(ramble_cfg.get("retry"), Mapping) else None
    )

    # Global modifiers & campaign assertions
    global_mod_res = lower_modifiers(
        ramble_cfg.get("modifiers", ()) if isinstance(ramble_cfg.get("modifiers"), list) else ()
    )

    campaign_assertions: list[AssertionIR] = []
    raw_camp_asserts = ramble_cfg.get("campaign_assertions")
    if isinstance(raw_camp_asserts, list):
        for raw_a in raw_camp_asserts:
            if isinstance(raw_a, Mapping):
                a_dict = dict(raw_a)
                a_dict["scope"] = AssertionScope.CAMPAIGN.value
                campaign_assertions.append(parse_v2_assertion_dict(a_dict))

    # Map FQN -> deterministic logical run_id
    fqn_to_run_id: dict[str, str] = {}
    for rec in records:
        fqn_to_run_id[rec.fqn] = derive_static_run_id(campaign_id, rec.fqn, rec.repeat_index)

    systems_map: dict[str, SystemProfileIR] = {}
    shared_envs: dict[str, EnvironmentStackIR] = {}
    env_hash_to_stack: dict[str, EnvironmentStackIR] = {}
    env_lookup_cache: dict[tuple[Any, ...], EnvironmentStackIR] = {}
    shared_inputs_by_id: dict[str, ArtifactRefIR] = {}
    experiments_out: list[ExperimentIR] = []

    top_system = ramble_cfg.get("system")
    top_v2_env = (
        ramble_cfg.get("environment")
        if isinstance(ramble_cfg.get("environment"), Mapping)
        else None
    )
    empty_mod_res = ModifierLoweringResult()

    # Repeat-sibling lowering cache: repeats (.1 .. .N) share identical workload, env, plan_hash,
    # and experiment_spec_hash, cutting 8,960-experiment lowering cost by 20x!
    repeat_lower_cache: dict[
        tuple[str, str, str],
        tuple[
            WorkloadIR,
            SystemProfileIR,
            EnvironmentStackIR,
            ResourceRequestIR,
            tuple[ModifierIR, ...],
            tuple[AssertionIR, ...],
            RetryPolicyIR,
            ExecutionPlanIR,
            str | None,
            tuple[str, ...],
            tuple[str, ...],
            dict[str, str],
        ],
    ] = {}

    for rec in records:
        run_id = fqn_to_run_id[rec.fqn]
        rel_dir = f"experiments/{rec.app_name}/{rec.workload_name}/{rec.exp_name}"
        parent_run_id = fqn_to_run_id.get(rec.parent_fqn) if rec.parent_fqn else None

        base_exp_name = (
            rec.exp_name[: -(len(str(rec.repeat_index)) + 1)]
            if rec.repeat_index > 0 and rec.exp_name.endswith(f".{rec.repeat_index}")
            else rec.exp_name
        )
        rep_lower_key = (rec.app_name, rec.workload_name, base_exp_name)
        cached_lower = (
            repeat_lower_cache.get(rep_lower_key)
            if rec.repeat_index > 0 and parent_run_id is None
            else None
        )
        if cached_lower is not None:
            (
                wl_ir,
                sys_prof,
                stack,
                res_ir,
                mods_tuple,
                asserts_tuple,
                retry_policy,
                base_plan,
                spec_hash,
                phase_hooks,
                arch_pats,
                tags_map,
            ) = cached_lower
            plan = dataclasses.replace(base_plan, run_id=run_id, working_dir=rel_dir)
            exp_compat = V1CompatMetadataIR(
                source_format="v1_ramble_yaml",
                experiment_fqn=rec.fqn,
                workspace_relative_dir=rel_dir,
                custom_template_path=snapshot.custom_template_path,
                v1_phase_hooks=phase_hooks,
                v1_archive_patterns=arch_pats,
                v1_upload_config=snapshot.v1_upload_config,
                benchpark_metadata=snapshot.benchpark_metadata,
            )
            experiments_out.append(
                ExperimentIR(
                    campaign_id=campaign_id,
                    run_id=run_id,
                    name=rec.fqn,
                    workload=wl_ir,
                    system=sys_prof,
                    environment=stack,
                    env_hash=stack.env_hash,
                    resources=res_ir,
                    params=rec.sweep_params,
                    modifiers=mods_tuple,
                    assertions=asserts_tuple,
                    retry_policy=retry_policy,
                    execution_plan=plan,
                    parent_run_id=None,
                    repeat_index=rec.repeat_index,
                    tags=tags_map,
                    experiment_spec_hash=spec_hash,
                    v1_compat=exp_compat,
                )
            )
            continue

        # Pass 5a: Application lowering
        app_res = lower_application(rec)
        for inp in app_res.inputs:
            shared_inputs_by_id.setdefault(inp.artifact_id, inp)

        # Pass 5b: Modifier lowering
        mod_res = (
            lower_modifiers(rec.modifiers, variables=rec.variables, variants=rec.variants)
            if rec.modifiers
            else empty_mod_res
        )

        # Pass 5c: WorkflowManager / System lowering
        wm_name = (
            str(rec.variants["workflow_manager"]) if rec.variants.get("workflow_manager") else None
        )
        sys_name = (
            str(rec.variants["system"])
            if rec.variants.get("system")
            else (str(top_system) if isinstance(top_system, str) else None)
        )
        plat_name = str(rec.variants["platform"]) if rec.variants.get("platform") else None
        sys_prof, outer_launcher, extra_wm_layers = lower_system_and_launcher(
            workflow_manager=wm_name,
            system_name=sys_name,
            platform_name=plat_name,
            variables=rec.variables,
            resources=app_res.resources,
            explicit_system_spec=top_system if isinstance(top_system, Mapping) else None,
        )
        systems_map[sys_prof.name] = sys_prof

        # Pass 5d: PackageManager / EnvironmentStack lowering & deduplication (cached)
        pm_name = str(rec.variants.get("package_manager", "user-managed"))
        env_name = str(rec.variables.get("env_name", rec.app_name))
        combined_mod_pkgs = dict(app_res.software_specs)
        combined_mod_pkgs.update(mod_res.package_specs)
        v2_env_cfg = rec.environment or top_v2_env

        env_cache_key: tuple[Any, ...] | None = None
        if v2_env_cfg is None and not extra_wm_layers:
            env_cache_key = (
                pm_name,
                env_name,
                tuple(sorted((k, str(v)) for k, v in combined_mod_pkgs.items())),
            )
        if env_cache_key is not None and env_cache_key in env_lookup_cache:
            stack = env_lookup_cache[env_cache_key]
        else:
            stack = lower_environment_stack(
                package_manager_name=pm_name,
                env_name=env_name,
                software_cfg=software_cfg,
                modifier_package_specs=combined_mod_pkgs,
                auxiliary_software_files=snapshot.auxiliary_software_files,
                v2_environment_cfg=v2_env_cfg,
                extra_layers=extra_wm_layers,
                base_dir=snapshot.root,
            )
            if stack.env_hash in env_hash_to_stack:
                stack = env_hash_to_stack[stack.env_hash]
            else:
                env_hash_to_stack[stack.env_hash] = stack
                stack_key = stack.stack_id
                if stack_key in shared_envs and shared_envs[stack_key].env_hash != stack.env_hash:
                    stack_key = f"{stack.stack_id}_{stack.env_hash[7:15]}"
                    stack = dataclasses.replace(stack, stack_id=stack_key)
                    env_hash_to_stack[stack.env_hash] = stack
                shared_envs[stack.stack_id] = stack
            if env_cache_key is not None:
                env_lookup_cache[env_cache_key] = stack

        # Pass 6: ExecutionPlan assembly & conflict validation (Attempt 1)
        declared_claims = _check_modifier_conflicts(mod_res.modifiers)
        plan_env = dict(app_res.env_vars)
        plan_env.update(mod_res.env_vars)

        alloc_cmds = app_res.env_scope_commands + mod_res.allocation_setup
        plan = ExecutionPlanIR(
            run_id=run_id,
            attempt=1,
            outer_launcher=outer_launcher,
            allocation_setup=alloc_cmds,
            node_sidecars=mod_res.node_sidecars,
            rank_wrappers=mod_res.rank_wrappers,
            epilogue=mod_res.epilogue,
            env_vars=plan_env,
            working_dir=rel_dir,
            declared_claims=declared_claims,
            conflicts_validated=True,
        )
        plan = dataclasses.replace(plan, plan_hash=compute_plan_hash(plan))

        retry_policy = _parse_retry_policy(rec.retry) if rec.retry else default_retry
        arch_pats = tuple(dict.fromkeys((*app_res.v1_archive_patterns, *mod_res.archive_patterns)))

        exp_compat = V1CompatMetadataIR(
            source_format="v1_ramble_yaml",
            experiment_fqn=rec.fqn,
            workspace_relative_dir=rel_dir,
            custom_template_path=snapshot.custom_template_path,
            v1_phase_hooks=app_res.v1_phase_hooks,
            v1_archive_patterns=arch_pats,
            v1_upload_config=snapshot.v1_upload_config,
            benchpark_metadata=snapshot.benchpark_metadata,
        )

        tags_map = {f"tag_{i}": str(t) for i, t in enumerate(rec.tags)}
        exp_ir = ExperimentIR(
            campaign_id=campaign_id,
            run_id=run_id,
            name=rec.fqn,
            workload=app_res.workload,
            system=sys_prof,
            environment=stack,
            env_hash=stack.env_hash,
            resources=app_res.resources,
            params=rec.sweep_params,
            modifiers=mod_res.modifiers,
            assertions=app_res.assertions,
            retry_policy=retry_policy,
            execution_plan=plan,
            parent_run_id=parent_run_id,
            repeat_index=rec.repeat_index,
            tags=tags_map,
            v1_compat=exp_compat,
        )
        spec_hash = compute_experiment_spec_hash(exp_ir)
        exp_ir = dataclasses.replace(exp_ir, experiment_spec_hash=spec_hash)
        experiments_out.append(exp_ir)

        if rec.repeat_index > 0 and parent_run_id is None:
            repeat_lower_cache[rep_lower_key] = (
                app_res.workload,
                sys_prof,
                stack,
                app_res.resources,
                mod_res.modifiers,
                app_res.assertions,
                retry_policy,
                plan,
                spec_hash,
                app_res.v1_phase_hooks,
                arch_pats,
                tags_map,
            )

    # Assemble DAG DependencyEdgeIRs
    dep_edges: list[DependencyEdgeIR] = []
    for ce in chain_edges:
        up_id = fqn_to_run_id.get(ce.upstream_fqn)
        dn_id = fqn_to_run_id.get(ce.downstream_fqn)
        if up_id and dn_id:
            dep_edges.append(
                DependencyEdgeIR(
                    upstream_run_id=up_id,
                    downstream_run_id=dn_id,
                    condition="on_success",
                    artifact_bindings=ce.artifact_bindings,
                    variable_bindings=ce.variable_bindings,
                    v1_chain_order=ce.v1_chain_order,  # type: ignore[arg-type]
                )
            )

    # Policy / CampaignMode detection
    policy_ir: PolicySpecIR | None = None
    if isinstance(ramble_cfg.get("policy"), Mapping):
        p_dict = dict(ramble_cfg["policy"])
        p_dict.setdefault("max_concurrency", 1)
        policy_ir = PolicySpecIR.from_dict(p_dict)
        mode = CampaignMode.POLICY
    elif dep_edges:
        mode = CampaignMode.DAG
    else:
        mode = CampaignMode.MATRIX

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    camp_prov = ProvenanceBundleIR(
        campaign_id=campaign_id,
        ramble_version="2.0.0",
        created_at_utc=now_utc,
    )
    camp_compat = V1CompatMetadataIR(
        source_format="v1_ramble_yaml",
        custom_template_path=snapshot.custom_template_path,
        v1_upload_config=snapshot.v1_upload_config,
        benchpark_metadata=snapshot.benchpark_metadata,
    )

    campaign = CampaignIR(
        campaign_id=campaign_id,
        name=snapshot.name,
        mode=mode,
        state_store_uri=state_store_uri,
        materialize=materialize,
        systems=systems_map,
        shared_environments=shared_envs,
        shared_inputs=tuple(shared_inputs_by_id.values()),
        experiments=tuple(experiments_out),
        dependency_edges=tuple(dep_edges),
        policy=policy_ir,
        campaign_assertions=tuple(campaign_assertions),
        default_retry_policy=default_retry,
        global_modifiers=global_mod_res.modifiers,
        provenance=camp_prov,
        created_at_utc=now_utc,
        v1_compat=camp_compat,
    )
    campaign = dataclasses.replace(campaign, ir_hash=compute_ir_hash(campaign))
    return validate_campaign(campaign, mode=ValidationMode.STRICT)


def compile_workspace(
    workspace_path: str | Path,
    *,
    campaign_id: str | None = None,
    cli_overrides: Mapping[str, Any] | None = None,
    strict_compat: bool = False,
) -> CampaignIR:
    """Compile a Ramble v1 workspace directory (`<ws>/configs/ramble.yaml`) into `CampaignIR`."""
    ws_root = Path(workspace_path)
    snapshot = load_workspace_snapshot(ws_root, cli_overrides=cli_overrides)
    records_override = (
        _expand_records_from_real_workspace(ws_root, snapshot) if not cli_overrides else None
    )
    return compile_snapshot(
        snapshot,
        campaign_id=campaign_id,
        strict_compat=strict_compat,
        records_override=records_override,
    )


def compile_workspace_object(
    workspace: Any,
    *,
    campaign_id: str | None = None,
    cli_overrides: Mapping[str, Any] | None = None,
    strict_compat: bool = False,
) -> CampaignIR:
    """Compile a live `ramble.workspace.Workspace` instance into `CampaignIR`."""
    ws_root = Path(workspace.root)
    snapshot = load_workspace_snapshot(ws_root, cli_overrides=cli_overrides)
    records_override = (
        _expand_records_from_real_workspace(ws_root, snapshot, workspace_obj=workspace)
        if not cli_overrides
        else None
    )
    return compile_snapshot(
        snapshot,
        campaign_id=campaign_id,
        strict_compat=strict_compat,
        records_override=records_override,
    )


def compile_yaml(
    yaml_path: str | Path,
    *,
    campaign_id: str | None = None,
    cli_overrides: Mapping[str, Any] | None = None,
    strict_compat: bool = False,
) -> CampaignIR:
    """Compile v1 `ramble.yaml`, Tier 1 inline YAML, or exported YAML into `CampaignIR`."""
    snapshot = load_yaml_snapshot(Path(yaml_path), cli_overrides=cli_overrides)
    return compile_snapshot(snapshot, campaign_id=campaign_id, strict_compat=strict_compat)
