# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Bidirectional Reproducible YAML, Canonical IR JSON, and Air-Gapped Bundle Exporter.

Strictly stdlib-only (ADR-15). Guarantees the RFC 001 Sec 5.5 replay invariant:
re-compiling exported YAML via `compile_yaml()` yields byte-for-byte identical
`env_hash` and `experiment_spec_hash`.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ramble.ir.canonical import (
    canonical_dumps,
    compute_experiment_spec_hash,
)
from ramble.ir.models import (
    CampaignIR,
    ExperimentIR,
    ProvenanceBundleIR,
)

_SAFE_UNQUOTED_STR_RE = re.compile(r"^[A-Za-z0-9_./:@+-]+$")
_YAML_KEYWORDS = frozenset({"true", "false", "null", "yes", "no", "on", "off", "y", "n", "~"})


def _format_yaml_scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    s = str(value)
    if (
        s
        and s.lower() not in _YAML_KEYWORDS
        and _SAFE_UNQUOTED_STR_RE.match(s)
        and not s[0].isdigit()
        and not s.startswith(("-", "+", ".", ":", "@"))
        and not s.endswith(":")
    ):
        return s
    return json.dumps(s, ensure_ascii=False)


def _dump_yaml_lines(obj: Any, indent: int = 0) -> list[str]:
    """Pure-stdlib deterministic YAML 1.2 block emitter."""
    prefix = " " * indent
    if isinstance(obj, Mapping):
        if not obj:
            return [f"{prefix}{{}}"]
        lines: list[str] = []
        for k, v in obj.items():
            key_s = _format_yaml_scalar(str(k))
            if isinstance(v, Mapping):
                if not v:
                    lines.append(f"{prefix}{key_s}: {{}}")
                else:
                    lines.append(f"{prefix}{key_s}:")
                    lines.extend(_dump_yaml_lines(v, indent + 2))
            elif isinstance(v, (list, tuple)):
                if not v:
                    lines.append(f"{prefix}{key_s}: []")
                else:
                    lines.append(f"{prefix}{key_s}:")
                    lines.extend(_dump_yaml_lines(v, indent + 2))
            else:
                lines.append(f"{prefix}{key_s}: {_format_yaml_scalar(v)}")
        return lines
    if isinstance(obj, (list, tuple)):
        if not obj:
            return [f"{prefix}[]"]
        lines = []
        for item in obj:
            if isinstance(item, Mapping):
                if not item:
                    lines.append(f"{prefix}- {{}}")
                else:
                    sub = _dump_yaml_lines(item, indent + 2)
                    first_content = sub[0][indent + 2 :]
                    lines.append(f"{prefix}- {first_content}")
                    lines.extend(sub[1:])
            elif isinstance(item, (list, tuple)):
                if not item:
                    lines.append(f"{prefix}- []")
                else:
                    lines.append(f"{prefix}-")
                    lines.extend(_dump_yaml_lines(item, indent + 2))
            else:
                lines.append(f"{prefix}- {_format_yaml_scalar(item)}")
        return lines
    return [f"{prefix}{_format_yaml_scalar(obj)}"]


def dump_yaml_str(data: Mapping[str, Any]) -> str:
    """Serialize a plain Python mapping into clean deterministic YAML 1.2 text."""
    return "\n".join(_dump_yaml_lines(data, 0)) + "\n"


def _build_export_yaml_dict(
    experiment: ExperimentIR,
    *,
    provenance: ProvenanceBundleIR | None = None,
    attempt: int | None = None,
) -> dict[str, Any]:
    spec_hash = experiment.experiment_spec_hash or compute_experiment_spec_hash(experiment)
    eff_attempt = attempt or (
        experiment.execution_plan.attempt if experiment.execution_plan is not None else 1
    )

    prov_block: dict[str, Any] = {
        "campaign_id": experiment.campaign_id,
        "run_id": experiment.run_id,
        "attempt": eff_attempt,
        "env_hash": experiment.env_hash,
        "experiment_spec_hash": spec_hash,
    }
    if provenance is not None:
        if provenance.git_commit_sha:
            prov_block["git_commit_sha"] = provenance.git_commit_sha
        if provenance.git_repo_url:
            prov_block["git_repo_url"] = provenance.git_repo_url
        if provenance.parent_run_ids:
            prov_block["parent_run_ids"] = list(provenance.parent_run_ids)
        if provenance.decision_driver:
            prov_block["decision_driver"] = provenance.decision_driver

    env_dict = experiment.environment.to_dict()
    sys_dict = experiment.system.to_dict()
    res_dict = experiment.resources.to_dict()
    retry_dict = experiment.retry_policy.to_dict()
    mods_list = [m.to_dict() for m in experiment.modifiers]
    asserts_list = [a.to_dict() for a in experiment.assertions]
    wl = experiment.workload

    use_inline = wl.authoring_tier == 1 or wl.application == "__inline__"
    if use_inline:
        wl_entry: dict[str, Any] = {
            "application": wl.application,
            "authoring_tier": wl.authoring_tier,
            "executables": [e.to_dict() for e in wl.executables],
            "inputs": [a.to_dict() for a in wl.inputs],
            "variables": (
                wl.variables.to_dict() if hasattr(wl.variables, "to_dict") else dict(wl.variables)
            ),
            "env_vars": (
                wl.env_vars.to_dict() if hasattr(wl.env_vars, "to_dict") else dict(wl.env_vars)
            ),
            "metric_extractors": [m.to_dict() for m in wl.metric_extractors],
            "tags": list(wl.tags),
            "resources": res_dict,
            "params": (
                experiment.params.to_dict()
                if hasattr(experiment.params, "to_dict")
                else dict(experiment.params)
            ),
            "modifiers": mods_list,
            "assertions": asserts_list,
            "retry": retry_dict,
        }
        return {
            "ramble": {
                "name": experiment.name,
                "system": sys_dict,
                "materialize": "lazy",
                "environment": env_dict,
                "provenance": prov_block,
                "workloads": {wl.name: wl_entry},
            }
        }

    # Tier 2 curated application format (re-compilable losslessly via `compile_yaml`)
    exp_short_name = experiment.name.split(".")[-1] or "exported_run"
    exp_entry: dict[str, Any] = {
        "system": sys_dict,
        "environment": env_dict,
        "resources": res_dict,
        "params": (
            experiment.params.to_dict()
            if hasattr(experiment.params, "to_dict")
            else dict(experiment.params)
        ),
        "modifiers": mods_list,
        "assertions": asserts_list,
        "retry": retry_dict,
        "workload_spec": wl.to_dict(),
    }
    return {
        "ramble": {
            "name": experiment.name,
            "system": sys_dict,
            "materialize": "eager",
            "environment": env_dict,
            "provenance": prov_block,
            "applications": {
                wl.application: {
                    "workloads": {
                        wl.name: {
                            "experiments": {
                                exp_short_name: exp_entry,
                            }
                        }
                    }
                }
            },
        }
    }


def render_experiment_yaml(
    experiment: ExperimentIR,
    *,
    provenance: ProvenanceBundleIR | None = None,
    attempt: int | None = None,
) -> str:
    """Render an `ExperimentIR` as a standalone reproducible `ramble.yaml` string."""
    spec_hash = experiment.experiment_spec_hash or compute_experiment_spec_hash(experiment)
    eff_attempt = attempt or (
        experiment.execution_plan.attempt if experiment.execution_plan is not None else 1
    )
    header = (
        f"# ramble-export-meta: schema_version={experiment.schema_version} "
        f"campaign_id={experiment.campaign_id} run_id={experiment.run_id} "
        f"attempt={eff_attempt}\n"
        f"# ramble-export-meta: env_hash={experiment.env_hash} "
        f"experiment_spec_hash={spec_hash}\n"
    )
    doc = _build_export_yaml_dict(experiment, provenance=provenance, attempt=eff_attempt)
    return header + dump_yaml_str(doc)


def export_experiment_yaml(
    experiment: ExperimentIR,
    output_path: str | Path,
    *,
    provenance: ProvenanceBundleIR | None = None,
    attempt: int | None = None,
) -> Path:
    """Write a standalone reproducible `ramble.yaml` for `experiment`."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        render_experiment_yaml(experiment, provenance=provenance, attempt=attempt),
        encoding="utf-8",
    )
    return target


def export_experiment_ir_json(experiment: ExperimentIR, output_path: str | Path) -> Path:
    """Write RFC 8785 canonical JSON of a standalone `ExperimentIR`."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(canonical_dumps(experiment.to_dict()), encoding="utf-8")
    return target


def export_campaign_ir_json(campaign: CampaignIR, output_path: str | Path) -> Path:
    """Write RFC 8785 canonical JSON of a `CampaignIR`."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(canonical_dumps(campaign.to_dict()), encoding="utf-8")
    return target


def _build_ro_crate_metadata(
    experiment: ExperimentIR,
    *,
    provenance: ProvenanceBundleIR | None = None,
    lock_files: list[str],
    attempt: int,
) -> dict[str, Any]:
    """Build a W3C PROV-O / Workflow Run RO-Crate 1.1 JSON-LD manifest."""
    spec_hash = experiment.experiment_spec_hash or compute_experiment_spec_hash(experiment)
    has_part: list[dict[str, str]] = [
        {"@id": "ramble.yaml"},
        {"@id": "experiment.ir.json"},
    ]
    has_part.extend({"@id": f"locks/{lf}"} for lf in lock_files)

    graph: list[dict[str, Any]] = [
        {
            "@id": "ro-crate-metadata.json",
            "@type": "CreativeWork",
            "conformsTo": {"@id": "https://w3id.org/ro/crate/1.1"},
            "about": {"@id": "./"},
        },
        {
            "@id": "./",
            "@type": "Dataset",
            "name": f"Ramble Repro Bundle: {experiment.name}",
            "identifier": experiment.run_id,
            "hasPart": has_part,
        },
        {
            "@id": f"#run-{experiment.run_id}-attempt-{attempt}",
            "@type": "CreateAction",
            "name": experiment.name,
            "instrument": {"@id": "ramble.yaml"},
            "object": [{"@id": inp.uri} for inp in experiment.workload.inputs],
            "additionalProperty": [
                {"@type": "PropertyValue", "name": "campaign_id", "value": experiment.campaign_id},
                {"@type": "PropertyValue", "name": "run_id", "value": experiment.run_id},
                {"@type": "PropertyValue", "name": "attempt", "value": attempt},
                {"@type": "PropertyValue", "name": "env_hash", "value": experiment.env_hash},
                {"@type": "PropertyValue", "name": "experiment_spec_hash", "value": spec_hash},
            ],
        },
        {"@id": "ramble.yaml", "@type": "File", "encodingFormat": "application/yaml"},
        {"@id": "experiment.ir.json", "@type": "File", "encodingFormat": "application/json"},
    ]
    graph.extend(
        {
            "@id": inp.uri,
            "@type": "File",
            "identifier": inp.artifact_id,
            "sha256": inp.sha256_or_fingerprint,
        }
        for inp in experiment.workload.inputs
    )
    if provenance is not None and provenance.git_commit_sha:
        graph[2]["additionalProperty"].append(
            {
                "@type": "PropertyValue",
                "name": "git_commit_sha",
                "value": provenance.git_commit_sha,
            }
        )
    return {
        "@context": "https://w3id.org/ro/crate/1.1/context",
        "@graph": graph,
    }


def export_experiment_bundle(
    experiment: ExperimentIR,
    directory: str | Path,
    *,
    provenance: ProvenanceBundleIR | None = None,
    attempt: int | None = None,
    lockfiles: Mapping[str, bytes | str] | None = None,
) -> Path:
    """Export a complete air-gapped reproducibility bundle (YAML + IR JSON + locks + RO-Crate)."""
    out_dir = Path(directory)
    out_dir.mkdir(parents=True, exist_ok=True)
    locks_dir = out_dir / "locks"
    locks_dir.mkdir(parents=True, exist_ok=True)

    eff_attempt = attempt or (
        experiment.execution_plan.attempt if experiment.execution_plan is not None else 1
    )
    export_experiment_yaml(
        experiment, out_dir / "ramble.yaml", provenance=provenance, attempt=eff_attempt
    )
    export_experiment_ir_json(experiment, out_dir / "experiment.ir.json")

    written_locks: list[str] = []
    if lockfiles:
        for fname, content in sorted(lockfiles.items()):
            safe_name = Path(fname).name
            dest = locks_dir / safe_name
            if isinstance(content, bytes):
                dest.write_bytes(content)
            else:
                dest.write_text(content, encoding="utf-8")
            written_locks.append(safe_name)
    else:
        for idx, art in enumerate(experiment.environment.lock_artifacts):
            fname = f"{idx:02d}_{art.artifact_id.replace('/', '_')}.lock.json"
            (locks_dir / fname).write_text(canonical_dumps(art.to_dict()), encoding="utf-8")
            written_locks.append(fname)

    crate = _build_ro_crate_metadata(
        experiment, provenance=provenance, lock_files=written_locks, attempt=eff_attempt
    )
    (out_dir / "ro-crate-metadata.json").write_text(
        json.dumps(crate, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return out_dir
