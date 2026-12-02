# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""W3C PROV-O & Workflow Run RO-Crate 1.1 JSON-LD builder and FAIR exporter (ADR-12).

Conforms to:
- RO-Crate 1.1 (`https://w3id.org/ro/crate/1.1`)
- Workflow Run Crate Profile 0.5 (`https://w3id.org/ro/wfrun/workflow/0.5`)
- W3C PROV-O (`http://www.w3.org/ns/prov#`)
- MLCommons Croissant 1.0 (`http://mlcommons.org/croissant/1.0`)

Hard ADR-15 rule: Python 3.10+ stdlib only.
"""

from __future__ import annotations

import json
import zipfile
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from ramble.artifacts.cas import CASStore, normalize_sha256_hex
from ramble.artifacts.protocol import ArtifactRecord, ArtifactRole
from ramble.ir.models import ProvenanceBundleIR
from ramble.ir.types import IR_SCHEMA_VERSION, unfreeze_value
from ramble.state.models import format_utc_iso, utc_now

RO_CRATE_CONTEXT: list[Any] = [
    "https://w3id.org/ro/crate/1.1/context",
    {
        "prov": "http://www.w3.org/ns/prov#",
        "cr": "http://mlcommons.org/croissant/",
        "ramble": "https://ramble.readthedocs.io/ns/v2#",
    },
]


def _cas_relative_id(record: ArtifactRecord) -> str:
    if record.storage_mode == "cas":
        digest = normalize_sha256_hex(record.sha256_or_fingerprint)
        suffix = f"_{record.name}" if record.name else ""
        return f"cas/sha256/{digest[:2]}/{digest[2:4]}/{digest}{suffix}"
    return record.uri


def _action_status_uri(run_status: str) -> str:
    if run_status == "SUCCEEDED":
        return "http://schema.org/CompletedActionStatus"
    if run_status in ("FAILED", "EARLY_STOPPED", "CANCELED"):
        return "http://schema.org/FailedActionStatus"
    return "http://schema.org/ActiveActionStatus"


def build_ro_crate_document(
    campaign_id: str,
    run_id: str,
    *,
    artifacts: Sequence[ArtifactRecord] = (),
    run_metadata: Mapping[str, Any] | None = None,
    attempts: Sequence[Mapping[str, Any]] = (),
    provenance_bundle: ProvenanceBundleIR | None = None,
    published_at: datetime | None = None,
) -> dict[str, Any]:
    """Build a standards-compliant RO-Crate 1.1 + Workflow Run 0.5 + W3C PROV-O JSON-LD doc."""
    now = published_at or utc_now()
    meta = dict(run_metadata or {})
    run_status = str(meta.get("status", "SUCCEEDED"))
    env_hash = (provenance_bundle.env_hash if provenance_bundle is not None else None) or str(
        meta.get("env_hash", "")
    )
    run_node_id = f"#run-{run_id}"
    env_node_id = "#env-stack"

    # Map artifact records by ID and categorize roles across the 6 provenance layers
    artifact_entities: list[dict[str, Any]] = []
    has_part_refs: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    instrument_refs: list[dict[str, str]] = []
    object_refs: list[dict[str, str]] = []
    used_refs: list[dict[str, str]] = []
    result_refs: list[dict[str, str]] = []
    lockfile_refs: list[dict[str, str]] = []
    input_ids_for_derivation: list[dict[str, str]] = []
    main_entity_id: str | None = None

    for rec in artifacts:
        if rec.role == ArtifactRole.RO_CRATE:
            continue
        ent_id = _cas_relative_id(rec)
        if ent_id in seen_ids:
            continue
        seen_ids.add(ent_id)
        has_part_refs.append({"@id": ent_id})

        is_ir = (
            provenance_bundle is not None
            and provenance_bundle.resolved_ir_artifact_id == rec.artifact_id
        ) or "experiment_ir" in rec.name
        is_hw_topo = "hw_topology" in rec.name
        is_dataset_role = rec.role in (
            ArtifactRole.INPUT,
            ArtifactRole.CHECKPOINT,
            ArtifactRole.MODEL,
        )

        if is_ir:
            ent_types: list[str] = ["File", "ComputationalWorkflow", "prov:Entity"]
            if main_entity_id is None:
                main_entity_id = ent_id
            instrument_refs.append({"@id": ent_id})
        elif is_dataset_role:
            ent_types = ["Dataset", "prov:Entity"]
        else:
            ent_types = ["File", "prov:Entity"]

        entity: dict[str, Any] = {
            "@id": ent_id,
            "@type": ent_types,
            "name": rec.name or rec.artifact_id,
            "ramble:artifactId": rec.artifact_id,
            "ramble:role": rec.role.value,
            "ramble:storageMode": rec.storage_mode,
            "ramble:fingerprintScheme": rec.fingerprint_scheme,
            "ramble:fingerprint": rec.sha256_or_fingerprint,
            "ramble:status": rec.status,
        }
        if rec.media_type:
            entity["encodingFormat"] = rec.media_type
        if rec.size_bytes is not None:
            entity["contentSize"] = rec.size_bytes
        if rec.storage_mode == "cas":
            entity["sha256"] = normalize_sha256_hex(rec.sha256_or_fingerprint)
        if rec.croissant_uri:
            entity["conformsTo"] = "http://mlcommons.org/croissant/1.0"
            entity["ramble:croissantUri"] = rec.croissant_uri

        if rec.role == ArtifactRole.INPUT:
            object_refs.append({"@id": ent_id})
            used_refs.append({"@id": ent_id})
            input_ids_for_derivation.append({"@id": ent_id})
        elif rec.role == ArtifactRole.LOCKFILE:
            used_refs.append({"@id": ent_id})
            if is_hw_topo:
                instrument_refs.append({"@id": ent_id})
            elif not is_ir:
                lockfile_refs.append({"@id": ent_id})
        else:
            result_refs.append({"@id": ent_id})
            gen_by = f"#attempt-{rec.attempt}" if rec.attempt is not None else run_node_id
            entity["prov:wasGeneratedBy"] = {"@id": gen_by}
            if input_ids_for_derivation:
                entity["prov:wasDerivedFrom"] = list(input_ids_for_derivation)

        artifact_entities.append(entity)

    # Backfill prov:wasDerivedFrom if inputs came after outputs in sequence order
    if input_ids_for_derivation:
        for ent in artifact_entities:
            if "prov:wasGeneratedBy" in ent and "prov:wasDerivedFrom" not in ent:
                ent["prov:wasDerivedFrom"] = list(input_ids_for_derivation)

    # Layer 2 & 3: EnvironmentStack entity
    env_entity: dict[str, Any] = {
        "@id": env_node_id,
        "@type": ["SoftwareApplication", "prov:Entity"],
        "name": str(meta.get("env_preset", "environment-stack")),
        "ramble:envHash": env_hash,
    }
    if meta.get("container_digest"):
        env_entity["identifier"] = str(meta["container_digest"])
    if lockfile_refs:
        env_entity["hasPart"] = lockfile_refs
    instrument_refs.append({"@id": env_node_id})

    # Layer 6: Physical attempts chain
    attempt_entities: list[dict[str, Any]] = []
    attempt_refs: list[dict[str, str]] = []
    sorted_attempts = sorted(attempts, key=lambda a: int(a.get("attempt", 1)))
    prev_attempt_id: str | None = None
    for att in sorted_attempts:
        att_num = int(att.get("attempt", 1))
        att_id = f"#attempt-{att_num}"
        attempt_refs.append({"@id": att_id})
        att_status = str(att.get("status", "SUCCEEDED"))
        att_ent: dict[str, Any] = {
            "@id": att_id,
            "@type": ["CreateAction", "prov:Activity"],
            "name": f"Attempt {att_num} ({att_status})",
            "ramble:attempt": att_num,
            "ramble:runStatus": att_status,
        }
        if att.get("fault_class"):
            att_ent["ramble:faultClass"] = str(att["fault_class"])
        if att.get("scheduler_job_id"):
            att_ent["ramble:schedulerJobId"] = str(att["scheduler_job_id"])
        if att.get("start_ts"):
            att_ent["startTime"] = (
                format_utc_iso(att["start_ts"])
                if isinstance(att["start_ts"], datetime)
                else str(att["start_ts"])
            )
        if att.get("end_ts"):
            att_ent["endTime"] = (
                format_utc_iso(att["end_ts"])
                if isinstance(att["end_ts"], datetime)
                else str(att["end_ts"])
            )
        if prev_attempt_id is not None:
            att_ent["prov:wasInformedBy"] = {"@id": prev_attempt_id}
        prev_attempt_id = att_id
        attempt_entities.append(att_ent)

    # Run Activity entity
    run_entity: dict[str, Any] = {
        "@id": run_node_id,
        "@type": ["CreateAction", "prov:Activity"],
        "name": str(meta.get("experiment_name") or meta.get("workload") or run_id),
        "actionStatus": _action_status_uri(run_status),
        "ramble:runStatus": run_status,
        "ramble:envHash": env_hash,
    }
    if meta.get("system"):
        run_entity["ramble:system"] = str(meta["system"])
    if meta.get("wall_sec") is not None:
        run_entity["ramble:wallSec"] = float(meta["wall_sec"])
    if meta.get("energy_kwh") is not None:
        run_entity["ramble:energyKwh"] = float(meta["energy_kwh"])
    if meta.get("cost_usd") is not None:
        run_entity["ramble:costUsd"] = float(meta["cost_usd"])
    if meta.get("start_ts"):
        run_entity["startTime"] = (
            format_utc_iso(meta["start_ts"])
            if isinstance(meta["start_ts"], datetime)
            else str(meta["start_ts"])
        )
    if meta.get("end_ts"):
        run_entity["endTime"] = (
            format_utc_iso(meta["end_ts"])
            if isinstance(meta["end_ts"], datetime)
            else str(meta["end_ts"])
        )
    if instrument_refs:
        run_entity["instrument"] = instrument_refs
    if object_refs:
        run_entity["object"] = object_refs
    if used_refs:
        run_entity["prov:used"] = used_refs
    if result_refs:
        run_entity["result"] = result_refs
    if attempt_refs:
        run_entity["hasPart"] = attempt_refs

    # Parent run & policy decision lineage (Layer 6)
    parent_run_ids: list[str] = []
    if provenance_bundle is not None and provenance_bundle.parent_run_ids:
        parent_run_ids.extend(provenance_bundle.parent_run_ids)
    elif meta.get("parent_run_id"):
        parent_run_ids.append(str(meta["parent_run_id"]))
    if len(parent_run_ids) == 1:
        run_entity["prov:wasInformedBy"] = {"@id": f"#run-{parent_run_ids[0]}"}
    elif len(parent_run_ids) > 1:
        run_entity["prov:wasInformedBy"] = [{"@id": f"#run-{pid}"} for pid in parent_run_ids]

    if provenance_bundle is not None:
        if provenance_bundle.git_commit_sha:
            run_entity["ramble:gitCommitSha"] = provenance_bundle.git_commit_sha
            run_entity["ramble:gitDirty"] = provenance_bundle.git_dirty
        if provenance_bundle.decision_driver or provenance_bundle.decision_metadata:
            run_entity["ramble:policyDecision"] = {
                "driver": provenance_bundle.decision_driver,
                "metadata": unfreeze_value(provenance_bundle.decision_metadata),
            }
        if provenance_bundle.hardware_snapshot is not None:
            run_entity["ramble:hardwareSnapshot"] = provenance_bundle.hardware_snapshot.to_dict()

    root_dataset: dict[str, Any] = {
        "@id": "./",
        "@type": ["Dataset", "prov:Bundle"],
        "name": f"Ramble 2.0 Provenance Bundle for run {run_id}",
        "datePublished": format_utc_iso(now),
        "ramble:schemaVersion": IR_SCHEMA_VERSION,
        "ramble:campaignId": campaign_id,
        "ramble:runId": run_id,
        "hasPart": has_part_refs,
        "mentions": [{"@id": run_node_id}, *attempt_refs],
    }
    if main_entity_id is not None:
        root_dataset["mainEntity"] = {"@id": main_entity_id}

    graph: list[dict[str, Any]] = [
        {
            "@id": "ro-crate-metadata.json",
            "@type": "CreativeWork",
            "conformsTo": [
                {"@id": "https://w3id.org/ro/crate/1.1"},
                {"@id": "https://w3id.org/ro/wfrun/workflow/0.5"},
            ],
            "about": {"@id": "./"},
        },
        root_dataset,
        run_entity,
        *attempt_entities,
        env_entity,
        *artifact_entities,
    ]
    return {"@context": RO_CRATE_CONTEXT, "@graph": graph}


def export_ro_crate_zip(
    ro_crate_doc: Mapping[str, Any],
    cas_store: CASStore,
    dest_zip: Path | str,
    *,
    artifacts: Sequence[ArtifactRecord] = (),
) -> Path:
    """Export portable FAIR RO-Crate archive bundling CAS blobs and external URI refs."""
    target = Path(dest_zip)
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(target, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "ro-crate-metadata.json",
            json.dumps(ro_crate_doc, indent=2, sort_keys=True),
        )
        added_paths: set[str] = set()
        for rec in artifacts:
            if rec.storage_mode != "cas" or rec.role == ArtifactRole.RO_CRATE:
                continue
            arc_name = _cas_relative_id(rec)
            if arc_name in added_paths:
                continue
            digest = normalize_sha256_hex(rec.sha256_or_fingerprint)
            if cas_store.exists(digest):
                zf.writestr(arc_name, cas_store.get(digest))
                added_paths.add(arc_name)
    return target


__all__ = [
    "RO_CRATE_CONTEXT",
    "build_ro_crate_document",
    "export_ro_crate_zip",
]
