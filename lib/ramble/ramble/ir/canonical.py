# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""RFC 8785 (JCS)-compatible canonical JSON serializer and SHA256 content hashers.

Hard ADR-15 rule: stdlib-only imports. Zero third-party dependencies.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from collections.abc import Mapping
from typing import Any

from ramble.ir.models import (
    CampaignIR,
    EnvironmentStackIR,
    ExecutionPlanIR,
    ExperimentIR,
    MountSpecIR,
)

_SENSITIVE_ENV_RE = re.compile(
    r"(?:^|_)(?:TOKEN|SECRET|PASSWORD|PASSWD|API_KEY|ACCESS_KEY|"
    r"PRIVATE_KEY|CREDENTIAL|AUTH)(?:$|_)",
    re.IGNORECASE,
)
_EPHEMERAL_MOUNT_PREFIXES = (
    "/tmp",
    "$SLURM_TMPDIR",
    "${SLURM_TMPDIR}",
    "$TMPDIR",
    "${TMPDIR}",
    "/ramble_scratch",
)


def _canonicalize_obj(obj: Any) -> Any:
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            raise ValueError(f"Cannot canonicalize non-finite float: {obj!r}")
        return 0.0 if obj == 0.0 else obj
    if isinstance(obj, str):
        return unicodedata.normalize("NFC", obj)
    if isinstance(obj, (list, tuple)):
        return [_canonicalize_obj(v) for v in obj]
    if isinstance(obj, Mapping):
        return {
            unicodedata.normalize("NFC", str(k)): _canonicalize_obj(v)
            for k, v in sorted(
                obj.items(),
                key=lambda kv: unicodedata.normalize("NFC", str(kv[0])).encode("utf-16-be"),
            )
        }
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return _canonicalize_obj(obj.to_dict())
    raise TypeError(f"Unsupported type in canonical JSON: {type(obj).__name__}")


def _redact_env_vars(env_vars: Mapping[str, str]) -> dict[str, str]:
    """Replace credential/secret environment variable values with '<REDACTED>'."""
    return {k: ("<REDACTED>" if _SENSITIVE_ENV_RE.search(k) else v) for k, v in env_vars.items()}


def _is_ephemeral_mount(mount: MountSpecIR) -> bool:
    return mount.kind == "tmpfs" or mount.target.startswith(_EPHEMERAL_MOUNT_PREFIXES)


def canonical_dumps(payload: Any) -> str:
    """Emit RFC 8785 (JCS)-compatible canonical JSON text."""
    normalized = _canonicalize_obj(payload)
    return json.dumps(normalized, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def canonical_json_bytes(payload: Any) -> bytes:
    """Emit RFC 8785-compatible UTF-8 canonical JSON bytes."""
    return canonical_dumps(payload).encode("utf-8")


def _domain_sha256(domain: str, payload: Mapping[str, Any]) -> str:
    h = hashlib.sha256()
    h.update(f"ramble:{domain}:v2\n".encode("ascii"))
    h.update(canonical_json_bytes(payload))
    return f"sha256:{h.hexdigest()}"


def compute_env_hash(stack: EnvironmentStackIR) -> str:
    """Single normative composite 'sha256:<64-hex>' digest for EnvironmentStackIR.

    Delegated to by RFC 003 EnvironmentStack.fingerprint().
    """
    major = stack.schema_version.split(".", 1)[0]
    projection: dict[str, Any] = {
        "schema_major": major,
        "target_arch": stack.target_arch,
        "target_os": stack.target_os,
        "preset": stack.preset,
        "pairwise_rules": list(stack.pairwise_rules),
        "layers": [
            {
                "kind": layer.kind.value,
                "namespace": layer.namespace,
                "order_index": layer.order_index,
                "spec": layer.spec,
                "mounts": [
                    {
                        "source": m.source,
                        "target": m.target,
                        "read_only": m.read_only,
                        "kind": m.kind,
                    }
                    for m in layer.mounts
                    if not _is_ephemeral_mount(m)
                ],
                "env_vars": _redact_env_vars(layer.env_vars),
                "launcher_flags": list(layer.launcher_flags),
                "lock_digest": layer.lock_digest,
            }
            for layer in stack.layers
        ],
    }
    return _domain_sha256("env", projection)


def compute_experiment_spec_hash(exp: ExperimentIR) -> str:
    """Compute campaign-independent structural digest of an ExperimentIR.

    Excludes campaign_id, run_id, parent_run_id, repeat_index, execution_plan,
    v1_compat.workspace_relative_dir, tags, and name (so repeats share one hash).
    """
    major = exp.schema_version.split(".", 1)[0]
    projection: dict[str, Any] = {
        "schema_major": major,
        "workload": {
            "name": exp.workload.name,
            "application": exp.workload.application,
            "executables": [
                {
                    "name": exe.name,
                    "argv": list(exe.argv),
                    "shell_template": exe.shell_template,
                    "use_mpi": exe.use_mpi,
                    "redirect": exe.redirect,
                    "output_capture": exe.output_capture,
                    "working_subdir": exe.working_subdir,
                    "env_vars": _redact_env_vars(exe.env_vars),
                }
                for exe in exp.workload.executables
            ],
            "inputs": [
                {
                    "role": inp.role.value,
                    "storage_mode": inp.storage_mode.value,
                    "uri": inp.uri,
                    "sha256_or_fingerprint": inp.sha256_or_fingerprint,
                    "croissant_uri": inp.croissant_uri,
                }
                for inp in exp.workload.inputs
            ],
            "variables": exp.workload.variables,
            "env_vars": _redact_env_vars(exp.workload.env_vars),
            "metric_extractors": [m.to_dict() for m in exp.workload.metric_extractors],
        },
        "system": {
            "name": exp.system.name,
            "workflow_manager": exp.system.workflow_manager,
            "hardware": exp.system.hardware.to_dict(),
            "scheduler_config": exp.system.scheduler_config,
        },
        "env_hash": exp.env_hash,
        "resources": exp.resources.to_dict(),
        "params": exp.params,
        "modifiers": [
            {
                "name": mod.name,
                "mode": mod.mode,
                "priority": mod.priority,
                "params": mod.params,
                "env_vars": _redact_env_vars(mod.env_vars),
                "on_executables": list(mod.on_executables),
            }
            for mod in exp.modifiers
        ],
        "assertions": [a.to_dict() for a in exp.assertions],
        "retry_policy": exp.retry_policy.to_dict(),
    }
    return _domain_sha256("exp", projection)


def compute_plan_hash(plan: ExecutionPlanIR) -> str:
    """Compute attempt-scoped structural digest of an ExecutionPlanIR.

    Includes outer_launcher.excluded_nodes so retry attempt k+1 with excluded nodes
    produces a distinct plan_hash. Excludes run_id, attempt, and working_dir.
    """
    major = plan.schema_version.split(".", 1)[0]
    outer_dict = plan.outer_launcher.to_dict()
    outer_dict["excluded_nodes"] = sorted(plan.outer_launcher.excluded_nodes)
    projection: dict[str, Any] = {
        "schema_major": major,
        "outer_launcher": outer_dict,
        "allocation_setup": [
            {
                **c.to_dict(),
                "env_vars": _redact_env_vars(c.env_vars),
            }
            for c in plan.allocation_setup
        ],
        "node_sidecars": [
            {
                **s.to_dict(),
                "env_vars": _redact_env_vars(s.env_vars),
            }
            for s in sorted(plan.node_sidecars, key=lambda sc: (sc.name, sc.owner))
        ],
        "rank_wrappers": [
            {
                **w.to_dict(),
                "env_vars": _redact_env_vars(w.env_vars),
            }
            for w in plan.rank_wrappers
        ],
        "epilogue": [
            {
                **c.to_dict(),
                "env_vars": _redact_env_vars(c.env_vars),
            }
            for c in plan.epilogue
        ],
        "env_vars": _redact_env_vars(plan.env_vars),
        "signal_forwarding": plan.signal_forwarding,
        "resume_checkpoint_fingerprint": (
            plan.resume_checkpoint_ref.sha256_or_fingerprint
            if plan.resume_checkpoint_ref is not None
            else None
        ),
    }
    return _domain_sha256("plan", projection)


def compute_ir_hash(campaign: CampaignIR) -> str:
    """Compute structural digest of a CampaignIR excluding volatile IDs/timestamps."""
    major = campaign.schema_version.split(".", 1)[0]
    run_id_to_index = {exp.run_id: idx for idx, exp in enumerate(campaign.experiments)}
    projection: dict[str, Any] = {
        "schema_major": major,
        "mode": campaign.mode.value,
        "systems": {k: v.to_dict() for k, v in campaign.systems.items()},
        "shared_environments": {k: v.env_hash for k, v in campaign.shared_environments.items()},
        "shared_inputs": [
            {
                "role": inp.role.value,
                "storage_mode": inp.storage_mode.value,
                "uri": inp.uri,
                "sha256_or_fingerprint": inp.sha256_or_fingerprint,
                "croissant_uri": inp.croissant_uri,
            }
            for inp in campaign.shared_inputs
        ],
        "experiments": [
            {
                "experiment_spec_hash": (
                    exp.experiment_spec_hash or compute_experiment_spec_hash(exp)
                ),
                "repeat_index": exp.repeat_index,
            }
            for exp in campaign.experiments
        ],
        "dependency_edges": [
            {
                "upstream": run_id_to_index.get(edge.upstream_run_id, edge.upstream_run_id),
                "downstream": run_id_to_index.get(edge.downstream_run_id, edge.downstream_run_id),
                "condition": edge.condition,
                "artifact_bindings": edge.artifact_bindings,
                "variable_bindings": edge.variable_bindings,
                "v1_chain_order": edge.v1_chain_order,
            }
            for edge in campaign.dependency_edges
        ],
        "policy": campaign.policy.to_dict() if campaign.policy is not None else None,
        "campaign_assertions": [a.to_dict() for a in campaign.campaign_assertions],
        "global_modifiers": [m.to_dict() for m in campaign.global_modifiers],
    }
    return _domain_sha256("campaign", projection)
