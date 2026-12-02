# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Dual Materialization (`eager` vs `lazy` / `ephemeral`) & on-demand inspection (ADR-06).

Implements RFC 002 Section 4:
- `auto` / `eager` / `lazy` / `ephemeral` policy resolution.
- Eager workspace layout (`experiments/<app>/<workload>/<exp>/execute_experiment`).
- Lazy/ephemeral zero-directory shared-FS dispatch via CAS + single dispatch manifest.
- Node-local scratch staging (`<scratch>/ramble/<cid>/<rid>/a<attempt>/`, mode `0o700`),
  zero-copy input symlinking, bounded ephemeral failure bundle capture, and guaranteed cleanup.
- Deterministic 7-step `materialize_run_on_demand()` (`ramble inspect <run_id> --materialize`).
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shlex
import shutil
import tarfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from ramble.artifacts.cas import normalize_sha256_hex
from ramble.artifacts.fingerprint import uri_to_local_path
from ramble.artifacts.protocol import ArtifactRecord, ArtifactRole
from ramble.artifacts.registry import HybridArtifactRegistry
from ramble.ir import dumps_ir, loads_ir
from ramble.ir.canonical import canonical_dumps
from ramble.ir.enums import CampaignMode, MaterializationMode
from ramble.ir.models import CampaignIR, ExecutableIR, ExperimentIR
from ramble.lakehouse.duckdb_catalog import LakehouseCatalog
from ramble.lakehouse.inventory_store import (
    DEFAULT_INVENTORY_FILENAME,
    INVENTORY_INDEX_FILENAME,
    CatalogCASInventoryStore,
)
from ramble.state.models import format_utc_iso, utc_now

_SAFE_DIR_RE = re.compile(r"[^A-Za-z0-9._-]+")
_RAMBLE_TOKEN_RE = re.compile(r"(?<!\$)\{([A-Za-z_][A-Za-z0-9_.-]*)\}")
_SAFE_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

DEFAULT_SCRATCH_ROOT_PRIORITY: tuple[str, ...] = (
    "$RAMBLE_SCRATCH",
    "$SLURM_TMPDIR",
    "$PBS_JOBFS",
    "$LOCAL_SCRATCH",
    "$TMPDIR",
    "/tmp",
)


def _safe_dir_name(value: str) -> str:
    cleaned = _SAFE_DIR_RE.sub("_", value.strip())
    if not cleaned or cleaned in (".", ".."):
        return "_unnamed"
    return cleaned[:160]


@dataclass(frozen=True, slots=True)
class MaterializationConfig:
    """Configuration controlling Dual Materialization & scratch staging (RFC 002 Sec 4.1)."""

    materialize: Literal["auto", "eager", "lazy", "ephemeral"] = "auto"
    eager_threshold_runs: int = 1000
    scratch_root_priority: tuple[str, ...] = DEFAULT_SCRATCH_ROOT_PRIORITY
    ephemeral_retain_on_failure: bool = True
    ephemeral_failure_bundle_max_bytes: int = 52_428_800  # 50 MiB
    log_tail_bytes_on_ephemeral: int = 1_048_576  # 1 MiB
    min_scratch_bytes: int = 512 * 1024 * 1024  # 512 MiB


def resolve_materialization_mode(
    mode_setting: Literal["auto", "eager", "lazy", "ephemeral"] | MaterializationMode,
    campaign_mode: CampaignMode | str,
    run_count: int,
    *,
    eager_threshold_runs: int = 1000,
) -> MaterializationMode:
    """Resolve effective `MaterializationMode` from config, campaign topology, and run count."""
    if isinstance(mode_setting, MaterializationMode):
        return mode_setting
    if mode_setting == "eager":
        return MaterializationMode.EAGER
    if mode_setting == "lazy":
        return MaterializationMode.LAZY
    if mode_setting == "ephemeral":
        return MaterializationMode.EPHEMERAL

    # "auto": static matrix <= eager_threshold_runs -> eager; else lazy
    c_mode = CampaignMode(campaign_mode)
    if c_mode == CampaignMode.MATRIX and run_count <= eager_threshold_runs:
        return MaterializationMode.EAGER
    return MaterializationMode.LAZY


def resolve_scratch_root(
    priority_list: Sequence[str] = DEFAULT_SCRATCH_ROOT_PRIORITY,
    *,
    min_free_bytes: int = 0,
    env: Mapping[str, str] | None = None,
) -> Path:
    """Walk `scratch_root_priority` and return the first writable dir meeting free-space check."""
    env_map = env if env is not None else os.environ
    checked: list[str] = []
    for entry in priority_list:
        raw = entry.strip()
        if raw.startswith("$"):
            var_name = raw[1:]
            expanded = env_map.get(var_name, "").strip()
            if not expanded:
                continue
        else:
            expanded = os.path.expandvars(raw)
        candidate = Path(expanded).expanduser()
        checked.append(str(candidate))
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            if not os.access(str(candidate), os.W_OK | os.X_OK):
                continue
            if min_free_bytes > 0 and shutil.disk_usage(str(candidate)).free < min_free_bytes:
                continue
            return candidate.resolve()
        except OSError:
            continue
    raise RuntimeError(
        f"No writable scratch root meeting min_free_bytes={min_free_bytes} found in {checked}"
    )


def _strip_experiment_leaf(
    application: str | None,
    workload: str,
    experiment_name: str,
) -> tuple[str, str, str]:
    """Return `(app_raw, wl_raw, leaf)` stripping leading `{app}.{wl}.` or `{wl}.` prefix."""
    app_raw = (application or workload or "default").strip()
    wl_raw = (workload or app_raw or "default").strip()
    leaf = (experiment_name or "").strip()

    full_prefix = f"{app_raw}.{wl_raw}."
    if leaf.startswith(full_prefix) and len(leaf) > len(full_prefix):
        leaf = leaf[len(full_prefix) :]
    elif app_raw == wl_raw:
        short_prefix = f"{wl_raw}."
        if leaf.startswith(short_prefix) and len(leaf) > len(short_prefix):
            leaf = leaf[len(short_prefix) :]
    return app_raw, wl_raw, leaf


def _scalar_to_token_str(val: Any) -> str | None:
    if val is None or isinstance(val, (dict, list, tuple, set)):
        return None
    return str(val)


def _expand_tokens(
    text: str,
    token_map: Mapping[str, str],
    *,
    max_passes: int = 8,
) -> str:
    """Iteratively expand `{var}` Ramble tokens without disturbing bash `${VAR}` syntax."""
    if "{" not in text or not token_map:
        return text

    def _replace(match: re.Match[str]) -> str:
        key = match.group(1)
        val = token_map.get(key)
        if val is None or val == match.group(0):
            return match.group(0)
        return val

    current = text
    for _ in range(max_passes):
        nxt = _RAMBLE_TOKEN_RE.sub(_replace, current)
        if nxt == current or "{" not in nxt:
            return nxt
        current = nxt
    return current


def _build_script_token_map(
    experiment_ir: ExperimentIR,
    *,
    target_dir: Path | str | None = None,
    workspace_root: Path | str | None = None,
) -> dict[str, str]:
    """Build concrete substitution table for Phase B deferred paths & workload variables."""
    app_raw, wl_raw, exp_leaf = _strip_experiment_leaf(
        experiment_ir.workload.application,
        experiment_ir.workload.name,
        experiment_ir.name,
    )
    run_dir_path = Path(target_dir).expanduser().resolve() if target_dir is not None else None
    ws_path = Path(workspace_root).expanduser().resolve() if workspace_root is not None else None

    tokens: dict[str, str] = {
        "application_name": app_raw,
        "workload_name": wl_raw,
        "experiment_namespace": experiment_ir.name,
        "experiment_name": exp_leaf or experiment_ir.name,
        "run_id": experiment_ir.run_id,
        "campaign_id": experiment_ir.campaign_id,
        "env_hash": experiment_ir.env_hash,
    }

    for k, v in experiment_ir.workload.variables.items():
        s = _scalar_to_token_str(v)
        if s is not None:
            tokens[str(k)] = s

    for k, v in experiment_ir.params.items():
        s = _scalar_to_token_str(v)
        if s is not None:
            tokens[str(k)] = s

    # Phase B deferred path tokens (bound to concrete materialization / workspace paths)
    run_dir_str = str(run_dir_path) if run_dir_path is not None else "."
    ws_root_str = str(ws_path) if ws_path is not None else run_dir_str
    safe_app = _safe_dir_name(app_raw)
    safe_wl = _safe_dir_name(wl_raw)
    safe_leaf = _safe_dir_name(exp_leaf or experiment_ir.name)

    tokens["experiment_run_dir"] = run_dir_str
    tokens["execute_experiment"] = (
        str(run_dir_path / "execute_experiment")
        if run_dir_path is not None
        else "./execute_experiment"
    )
    tokens["checkpoint_dir"] = (
        str(run_dir_path / "checkpoints") if run_dir_path is not None else "./checkpoints"
    )
    if ws_path is not None:
        input_dir_str = str(ws_path / "inputs")
        app_input_dir_str = str(ws_path / "inputs" / safe_app)
        wl_input_dir_str = str(ws_path / "inputs" / safe_app / safe_wl)
        software_dir_str = str(ws_path / "software")
    elif run_dir_path is not None:
        input_dir_str = str(run_dir_path / "inputs")
        app_input_dir_str = input_dir_str
        wl_input_dir_str = input_dir_str
        software_dir_str = str(run_dir_path / "software")
    else:
        input_dir_str = "./inputs"
        app_input_dir_str = "./inputs"
        wl_input_dir_str = "./inputs"
        software_dir_str = "./software"

    tokens["input_dir"] = input_dir_str
    tokens["workload_input_dir"] = wl_input_dir_str
    tokens["application_input_dir"] = app_input_dir_str
    tokens["software_dir"] = software_dir_str
    tokens["workspace_root"] = ws_root_str

    raw_log = tokens.get("log_file", "").strip()
    if not raw_log or raw_log == "{log_file}" or "{experiment_run_dir}" not in raw_log:
        tokens["log_file"] = (
            str(run_dir_path / f"{safe_leaf}.out")
            if run_dir_path is not None
            else f"./{safe_leaf}.out"
        )

    # Resolve transitive references (e.g. input_path -> "{input_dir}/water_bare")
    for _ in range(8):
        changed = False
        for k, v in list(tokens.items()):
            if "{" not in v:
                continue
            expanded = _expand_tokens(v, tokens, max_passes=1)
            if expanded != v:
                tokens[k] = expanded
                changed = True
        if not changed:
            break

    return tokens


def _render_executable_command(
    exe: ExecutableIR,
    token_map: Mapping[str, str],
    prefix_tokens: Sequence[str] = (),
) -> str:
    """Render a single `ExecutableIR` with Phase B tokens, MPI prefix, env vars, and redirect."""
    if exe.shell_template:
        base_cmd = _expand_tokens(exe.shell_template, token_map).strip()
    else:
        base_cmd = " ".join(shlex.quote(_expand_tokens(a, token_map)) for a in exe.argv)

    cmd = f"{' '.join(prefix_tokens)} {base_cmd}" if prefix_tokens else base_cmd

    mpi_cmd = token_map.get("mpi_command", "").strip()
    if exe.use_mpi and mpi_cmd and not (base_cmd.startswith(mpi_cmd) or cmd.startswith(mpi_cmd)):
        cmd = f"{mpi_cmd} {cmd}"

    if exe.env_vars:
        env_assigns = [
            f"{k}={shlex.quote(_expand_tokens(v, token_map))}"
            for k, v in sorted(exe.env_vars.items())
            if _SAFE_ENV_NAME_RE.match(k)
        ]
        if env_assigns:
            cmd = f"{' '.join(env_assigns)} {cmd}"

    if exe.working_subdir:
        sub = _expand_tokens(exe.working_subdir, token_map).strip()
        if sub:
            cmd = f"(cd {shlex.quote(sub)} && {cmd})"

    if exe.redirect and exe.output_capture != "none":
        redirect_target = _expand_tokens(exe.redirect, token_map).strip()
        if redirect_target:
            quoted_target = shlex.quote(redirect_target)
            already_redirected = (
                f">> {quoted_target}" in cmd
                or f">> {redirect_target}" in cmd
                or f"tee -a {quoted_target}" in cmd
                or f"tee -a {redirect_target}" in cmd
            )
            if not already_redirected:
                if "\n" in cmd:
                    cmd = "{\n" + cmd + "\n}"
                if exe.output_capture == "tee":
                    cmd = f"{cmd} 2>&1 | tee -a {quoted_target}"
                else:
                    cmd = f"{cmd} >> {quoted_target} 2>&1"

    return cmd


def render_execute_experiment_script(
    experiment_ir: ExperimentIR,
    *,
    target_dir: Path | str | None = None,
    workspace_root: Path | str | None = None,
) -> str:
    """Deterministically render `execute_experiment` shell script from immutable `ExperimentIR`.

    Substitutes Phase B deferred path tokens (`{experiment_run_dir}`, `{log_file}`,
    `{input_dir}`, `{software_dir}`, `{checkpoint_dir}`, `{execute_experiment}`) and any
    remaining `workload.variables` tokens, emits `env_vars` exports, and respects
    `ExecutableIR.use_mpi` / `mpi_command` and `redirect` / `output_capture`.
    """
    token_map = _build_script_token_map(
        experiment_ir,
        target_dir=target_dir,
        workspace_root=workspace_root,
    )

    lines: list[str] = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        f"# Ramble 2.0 execute_experiment (schema_version={experiment_ir.schema_version})",
        f"# campaign_id={experiment_ir.campaign_id}",
        f"# run_id={experiment_ir.run_id}",
        f"# experiment_name={experiment_ir.name}",
        f"# env_hash={experiment_ir.env_hash}",
        f"export RAMBLE_CAMPAIGN_ID={shlex.quote(experiment_ir.campaign_id)}",
        f"export RAMBLE_RUN_ID={shlex.quote(experiment_ir.run_id)}",
        f"export RAMBLE_ENV_HASH={shlex.quote(experiment_ir.env_hash)}",
        f"export RAMBLE_SYSTEM={shlex.quote(experiment_ir.system.name)}",
    ]

    for key in sorted(experiment_ir.params.keys()):
        val = experiment_ir.params[key]
        val_str = _expand_tokens(val, token_map) if isinstance(val, str) else canonical_dumps(val)
        safe_var = re.sub(r"[^A-Za-z0-9_]", "_", key).upper()
        lines.append(f"export RAMBLE_PARAM_{safe_var}={shlex.quote(val_str)}")

    merged_env: dict[str, str] = {
        str(k): str(v) for k, v in experiment_ir.workload.env_vars.items()
    }
    if experiment_ir.execution_plan is not None:
        for k, v in experiment_ir.execution_plan.env_vars.items():
            merged_env[str(k)] = str(v)
    for env_key in sorted(merged_env.keys()):
        if not _SAFE_ENV_NAME_RE.match(env_key):
            continue
        env_val = _expand_tokens(merged_env[env_key], token_map)
        lines.append(f"export {env_key}={shlex.quote(env_val)}")

    # Render execution_plan scopes if compiled, else workload executables directly
    if experiment_ir.execution_plan is not None:
        plan = experiment_ir.execution_plan
        for cmd in sorted(plan.allocation_setup, key=lambda c: (c.priority, c.name)):
            lines.append(f"# [allocation_setup:{cmd.name}]")
            raw_cmd = cmd.shell if cmd.shell else " ".join(shlex.quote(a) for a in cmd.argv)
            lines.append(_expand_tokens(raw_cmd, token_map))

        sorted_wrappers = sorted(plan.rank_wrappers, key=lambda w: (w.priority, w.name))
        for exe in experiment_ir.workload.executables:
            lines.append(f"# [workload:{exe.name}]")
            prefix_tokens: list[str] = []
            for rw in sorted_wrappers:
                targets = getattr(rw, "on_executables", ("*",))
                if "*" in targets or exe.name in targets:
                    prefix_tokens.extend(
                        shlex.quote(_expand_tokens(a, token_map)) for a in rw.prefix_argv
                    )
            lines.append(_render_executable_command(exe, token_map, prefix_tokens))

        for cmd in sorted(plan.epilogue, key=lambda c: (c.priority, c.name)):
            lines.append(f"# [epilogue:{cmd.name}]")
            raw_cmd = cmd.shell if cmd.shell else " ".join(shlex.quote(a) for a in cmd.argv)
            lines.append(_expand_tokens(raw_cmd, token_map))
    else:
        for exe in experiment_ir.workload.executables:
            lines.append(f"# [workload:{exe.name}]")
            lines.append(_render_executable_command(exe, token_map))

    return "\n".join(lines) + "\n"


def resolve_experiment_run_dir(
    workspace_root: Path | str,
    application: str | None,
    workload: str,
    experiment_name: str,
) -> Path:
    """Resolve Ramble's classic `<workspace>/experiments/<app>/<workload>/<exp_leaf>/` path.

    Strips a leading `{application}.{workload}.` (or `{workload}.` when `application == workload`
    or `application` is empty) prefix from `experiment_name` so fully-qualified experiment names
    such as `"gromacs.water_bare.generated"` map cleanly to
    `<workspace>/experiments/gromacs/water_bare/generated`.
    """
    ws_root = Path(workspace_root).expanduser().resolve()
    app_raw, wl_raw, leaf = _strip_experiment_leaf(application, workload, experiment_name)
    return (
        ws_root
        / "experiments"
        / _safe_dir_name(app_raw)
        / _safe_dir_name(wl_raw)
        / _safe_dir_name(leaf)
    )


def _is_archive_snapshot_dir(candidate_ws: Path) -> bool:
    """Return True if `candidate_ws` is an archived workspace snapshot directory."""
    return candidate_ws.name == "archive.latest" or candidate_ws.parent.name == "archive"


def _resolve_live_workspace_root(
    lh_root: Path,
    workspace_root: Path | str | None,
) -> Path | None:
    """Return the live workspace root when targeting a workspace, else `None`."""
    if workspace_root is not None:
        return Path(workspace_root).expanduser().resolve()
    if lh_root.parent.name == ".ramble":
        candidate_ws = lh_root.parent.parent
        if (candidate_ws / "configs" / "ramble.yaml").is_file() and not _is_archive_snapshot_dir(
            candidate_ws
        ):
            return candidate_ws
    return None


def materialize_frontier_eager(
    workspace_root: Path | str,
    campaign_ir: CampaignIR,
    experiments: Sequence[ExperimentIR] | None = None,
) -> dict[str, Path]:
    """Render eager human-inspectable `experiments/<app>/<workload>/<exp>/` workspace layout."""
    ws_root = Path(workspace_root).expanduser().resolve()
    exps = list(experiments) if experiments is not None else list(campaign_ir.experiments)
    materialized: dict[str, Path] = {}

    for exp in exps:
        exp_dir = resolve_experiment_run_dir(
            ws_root,
            exp.workload.application or exp.workload.name,
            exp.workload.name,
            exp.name,
        )
        exp_dir.mkdir(parents=True, exist_ok=True)

        script_path = exp_dir / "execute_experiment"
        script_path.write_text(
            render_execute_experiment_script(exp, target_dir=exp_dir, workspace_root=ws_root),
            encoding="utf-8",
        )
        os.chmod(script_path, 0o755)

        ir_path = exp_dir / "experiment_ir.json"
        ir_path.write_text(dumps_ir(exp), encoding="utf-8")
        materialized[exp.run_id] = exp_dir

    return materialized


def materialize_frontier_lazy(
    workspace_root: Path | str,
    artifact_registry: HybridArtifactRegistry,
    campaign_ir: CampaignIR,
    experiments: Sequence[ExperimentIR] | None = None,
    *,
    frontier_id: str = "F0",
    mode: MaterializationMode = MaterializationMode.LAZY,
) -> dict[str, str]:
    """Materialize a frontier in `lazy` or `ephemeral` mode (zero per-experiment shared-FS dirs).

    Stores canonical `ExperimentIR` blobs in CAS (deduplicated 2-level fanout) and writes
    one compact shared dispatch manifest under `.ramble/frontiers/dispatch_<frontier_id>.json`.
    Returns `{run_id: "cas:sha256:<64hex>"}`.
    """
    ws_root = Path(workspace_root).expanduser().resolve()
    exps = list(experiments) if experiments is not None else list(campaign_ir.experiments)
    ir_refs: dict[str, str] = {}
    cas = artifact_registry.cas
    seen_digests: set[str] = set()

    for exp in exps:
        ir_bytes = dumps_ir(exp).encode("utf-8")
        digest = hashlib.sha256(ir_bytes).hexdigest()
        if digest not in seen_digests:
            if not cas.exists(digest):
                digest, _, _ = cas.put(ir_bytes)
            seen_digests.add(digest)
        ir_refs[exp.run_id] = f"cas:sha256:{digest}"

    frontiers_dir = ws_root / ".ramble" / "frontiers"
    frontiers_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = frontiers_dir / f"dispatch_{_safe_dir_name(frontier_id)}.json"
    manifest = {
        "schema_version": campaign_ir.schema_version,
        "campaign_id": campaign_ir.campaign_id,
        "frontier_id": frontier_id,
        "materialize_mode": mode.value,
        "run_count": len(ir_refs),
        "experiment_ir_refs": ir_refs,
        "created_at": format_utc_iso(utc_now()),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return ir_refs


def _discover_inventory_store(
    *,
    workspace_root: Path | str | None = None,
    lakehouse_root: Path | None = None,
    artifact_registry: HybridArtifactRegistry | None = None,
) -> CatalogCASInventoryStore | None:
    """Locate `<ws>/.ramble/inventory_index.json` across workspace, archive, or CAS paths."""
    candidates: list[Path] = []
    if workspace_root is not None:
        candidates.append(Path(workspace_root).expanduser().resolve() / ".ramble")
    if lakehouse_root is not None:
        candidates.append(lakehouse_root.parent)
        candidates.append(lakehouse_root / ".ramble")
        candidates.append(lakehouse_root)
    if artifact_registry is not None:
        candidates.append(artifact_registry.cas.root.parent)

    seen: set[Path] = set()
    for ramble_dir in candidates:
        resolved = ramble_dir.expanduser().resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if (resolved / INVENTORY_INDEX_FILENAME).is_file():
            return CatalogCASInventoryStore(
                resolved.parent,
                ramble_dir=resolved,
                artifact_registry=artifact_registry,
            )
    return None


def _resolve_inventory_fqn(
    store: CatalogCASInventoryStore,
    experiment_names: Sequence[str | None],
    *,
    application: str | None = None,
    workload: str | None = None,
) -> str | None:
    """Resolve the matching experiment key in `inventory_index.json`."""
    seen: set[str] = set()
    for raw_name in experiment_names:
        if not raw_name:
            continue
        name = str(raw_name)
        if name not in seen:
            seen.add(name)
            if store.get_entry(name) is not None:
                return name
        if application and workload:
            qualified = f"{application}.{workload}.{name}"
            if qualified not in seen:
                seen.add(qualified)
                if store.get_entry(qualified) is not None:
                    return qualified
    return None


def stage_attempt_scratch(
    scratch_root: Path | str,
    campaign_id: str,
    run_id: str,
    attempt: int,
    experiment_ir: ExperimentIR,
    *,
    artifact_registry: HybridArtifactRegistry | None = None,
    input_records: Sequence[ArtifactRecord] = (),
    workspace_root: Path | str | None = None,
) -> Path:
    """Stage a single attempt on node-local scratch (`<scratch>/ramble/<cid>/<rid>/a<n>/`)."""
    base = Path(scratch_root).expanduser().resolve()
    attempt_dir = (
        base / "ramble" / _safe_dir_name(campaign_id) / _safe_dir_name(run_id) / f"a{attempt}"
    )
    attempt_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(attempt_dir, 0o700)

    inv_store = _discover_inventory_store(
        workspace_root=workspace_root,
        artifact_registry=artifact_registry,
    )
    effective_ws_root = (
        Path(workspace_root).expanduser().resolve()
        if workspace_root is not None
        else (inv_store.workspace_root if inv_store is not None else None)
    )

    script_path = attempt_dir / "execute_experiment"
    script_path.write_text(
        render_execute_experiment_script(
            experiment_ir,
            target_dir=attempt_dir,
            workspace_root=effective_ws_root,
        ),
        encoding="utf-8",
    )
    os.chmod(script_path, 0o755)
    (attempt_dir / "experiment_ir.json").write_text(dumps_ir(experiment_ir), encoding="utf-8")

    if inv_store is not None:
        inv_fqn = _resolve_inventory_fqn(
            inv_store,
            (experiment_ir.name,),
            application=experiment_ir.workload.application,
            workload=experiment_ir.workload.name,
        )
        if inv_fqn is not None:
            inv_store.hydrate_inventory_file(
                inv_fqn,
                attempt_dir,
                filename=DEFAULT_INVENTORY_FILENAME,
            )

    if input_records:
        inputs_dir = attempt_dir / "inputs"
        inputs_dir.mkdir(exist_ok=True)
        for rec in input_records:
            name = _safe_dir_name(rec.name or rec.artifact_id)
            dest = inputs_dir / name
            if rec.storage_mode == "cas" and artifact_registry is not None:
                artifact_registry.materialize_cas(
                    rec.sha256_or_fingerprint, dest, prefer_link=True
                )
            elif rec.storage_mode == "reference":
                local_src = uri_to_local_path(rec.uri)
                if local_src is not None and local_src.exists():
                    if dest.exists() or dest.is_symlink():
                        dest.unlink()
                    os.symlink(str(local_src), str(dest))
                else:
                    (inputs_dir / f"{name}.ref.json").write_text(
                        json.dumps(rec.to_dict(), indent=2, sort_keys=True),
                        encoding="utf-8",
                    )

    return attempt_dir


def _head_tail_bytes(path: Path, max_bytes: int) -> bytes:
    size = path.stat().st_size
    if size <= max_bytes:
        return path.read_bytes()
    half = max_bytes // 2
    with open(path, "rb") as fh:
        head = fh.read(half)
        fh.seek(max(0, size - (max_bytes - half)))
        tail = fh.read(max_bytes - half)
    marker = b"\n... [TRUNCATED BY RAMBLE EPHEMERAL LOG CAP] ...\n"
    return head + marker + tail


def finalize_attempt_scratch(
    scratch_dir: Path | str,
    *,
    mode: MaterializationMode,
    exit_code: int,
    artifact_registry: HybridArtifactRegistry | None = None,
    campaign_id: str = "",
    run_id: str = "",
    attempt: int = 1,
    config: MaterializationConfig | None = None,
) -> ArtifactRecord | None:
    """Guaranteed epilogue scratch cleanup + bounded failure bundle on ephemeral failure."""
    cfg = config or MaterializationConfig()
    sdir = Path(scratch_dir).expanduser().resolve()
    bundle_record: ArtifactRecord | None = None

    try:
        if (
            mode == MaterializationMode.EPHEMERAL
            and exit_code != 0
            and cfg.ephemeral_retain_on_failure
            and artifact_registry is not None
            and sdir.exists()
        ):
            buf = io.BytesIO()
            added_bytes = 0
            with tarfile.open(fileobj=buf, mode="w:gz") as tf:
                for fpath in sorted(sdir.rglob("*")):
                    if not fpath.is_file() or fpath.is_symlink():
                        continue
                    rel = fpath.relative_to(sdir).as_posix()
                    raw = _head_tail_bytes(fpath, cfg.log_tail_bytes_on_ephemeral)
                    if added_bytes + len(raw) > cfg.ephemeral_failure_bundle_max_bytes:
                        break
                    info = tarfile.TarInfo(name=rel)
                    info.size = len(raw)
                    tf.addfile(info, io.BytesIO(raw))
                    added_bytes += len(raw)

            bundle_bytes = buf.getvalue()
            if len(bundle_bytes) <= cfg.ephemeral_failure_bundle_max_bytes:
                bundle_record = artifact_registry.put_cas(
                    bundle_bytes,
                    campaign_id=campaign_id,
                    run_id=run_id,
                    attempt=attempt,
                    role=ArtifactRole.LOG,
                    name=f"failure_bundle_{_safe_dir_name(run_id)}_a{attempt}.tar.gz",
                    media_type="application/gzip",
                    metadata={"exit_code": exit_code, "ephemeral_failure_bundle": True},
                )
    finally:
        if mode in (MaterializationMode.LAZY, MaterializationMode.EPHEMERAL) and sdir.exists():
            shutil.rmtree(sdir, ignore_errors=True)

    return bundle_record


def materialize_run_on_demand(
    lakehouse_root: Path | str,
    artifact_registry: HybridArtifactRegistry,
    run_id: str,
    *,
    dest_dir: Path | str | None = None,
    attempt: int | None = None,
    include_artifacts: Literal["cas", "all", "none"] = "cas",
    verify_hashes: bool = False,
    prefer_duckdb: bool = True,
    workspace_root: Path | str | None = None,
    catalog: LakehouseCatalog | None = None,
) -> Path:
    """Deterministic 7-step reconstruction (`ramble inspect <run_id> --materialize`, Sec 4.4)."""
    lh_root = Path(lakehouse_root).expanduser().resolve()
    active_catalog = (
        catalog if catalog is not None else LakehouseCatalog(lh_root, prefer_duckdb=prefer_duckdb)
    )

    with active_catalog.session():
        # Step 1: Catalog Lookup
        run_rows = active_catalog.query("SELECT * FROM runs WHERE run_id = ?", (run_id,))
        if not run_rows:
            raise FileNotFoundError(f"Run {run_id!r} not found in Lakehouse at {lh_root}")
        run_row = run_rows[0]
        campaign_id = str(run_row["campaign_id"])

        att_rows = active_catalog.query(
            "SELECT * FROM attempts WHERE campaign_id = ? AND run_id = ? ORDER BY attempt ASC",
            (campaign_id, run_id),
        )
        if attempt is not None:
            selected_attempt = attempt
        elif att_rows:
            selected_attempt = int(att_rows[-1]["attempt"])
        else:
            selected_attempt = max(1, int(run_row.get("attempts") or 1))

        # Step 2: IR Retrieval & Verification
        ir_sha256 = run_row.get("ir_sha256")
        exp_ir: ExperimentIR | None = None
        verified_hashes: dict[str, bool] = {}

        if ir_sha256:
            digest = normalize_sha256_hex(str(ir_sha256))
            raw_ir = artifact_registry.get_cas(digest)
            actual_sha = hashlib.sha256(raw_ir).hexdigest()
            if verify_hashes and actual_sha != digest:
                raise ValueError(
                    f"ExperimentIR SHA-256 verification failed for {run_id}: "
                    f"expected {digest}, got {actual_sha}"
                )
            verified_hashes["experiment_ir.json"] = actual_sha == digest
            loaded = loads_ir(raw_ir)
            if isinstance(loaded, ExperimentIR):
                exp_ir = loaded
        else:
            camp_rows = active_catalog.query(
                "SELECT ir_json FROM campaigns WHERE campaign_id = ?", (campaign_id,)
            )
            if camp_rows and camp_rows[0].get("ir_json"):
                camp_dict = json.loads(str(camp_rows[0]["ir_json"]))
                for raw_exp in camp_dict.get("experiments", []) or []:
                    if isinstance(raw_exp, Mapping) and raw_exp.get("run_id") == run_id:
                        exp_ir = ExperimentIR.from_dict(raw_exp)
                        break

        art_rows = (
            active_catalog.query(
                "SELECT * FROM artifacts WHERE campaign_id = ? AND (run_id = ? OR run_id IS NULL)",
                (campaign_id, run_id),
            )
            if include_artifacts != "none"
            else []
        )

    # Step 3: Directory Creation
    live_ws_root = _resolve_live_workspace_root(lh_root, workspace_root)
    if dest_dir is not None:
        target_dir = Path(dest_dir).expanduser().resolve()
    elif live_ws_root is not None:
        app_name = (
            str(run_row["application"])
            if run_row.get("application")
            else (exp_ir.workload.application if exp_ir is not None else None)
        )
        workload_name = (
            str(run_row["workload"])
            if run_row.get("workload")
            else (exp_ir.workload.name if exp_ir is not None else "default")
        )
        exp_name = (
            str(run_row["experiment_name"])
            if run_row.get("experiment_name")
            else (exp_ir.name if exp_ir is not None else run_id)
        )
        target_dir = resolve_experiment_run_dir(
            live_ws_root,
            app_name or workload_name,
            workload_name,
            exp_name,
        )
    else:
        target_dir = lh_root.parent / "inspected" / f"{_safe_dir_name(run_id)}_a{selected_attempt}"
    target_dir.mkdir(parents=True, exist_ok=True)
    prov_dir = target_dir / ".ramble_provenance"
    prov_dir.mkdir(exist_ok=True)

    inv_store = _discover_inventory_store(
        workspace_root=workspace_root,
        lakehouse_root=lh_root,
        artifact_registry=artifact_registry,
    )
    effective_ws_root: Path | None = (
        live_ws_root
        if live_ws_root is not None
        else (
            inv_store.workspace_root
            if inv_store is not None
            else (lh_root.parent.parent if lh_root.parent.name == ".ramble" else None)
        )
    )

    # Step 4: Script & Config Rendering
    if exp_ir is not None:
        script_path = target_dir / "execute_experiment"
        script_path.write_text(
            render_execute_experiment_script(
                exp_ir,
                target_dir=target_dir,
                workspace_root=effective_ws_root,
            ),
            encoding="utf-8",
        )
        os.chmod(script_path, 0o755)
        (target_dir / "experiment_ir.json").write_text(dumps_ir(exp_ir), encoding="utf-8")

    # Step 5 & 6: Provenance, Lockfile & Artifact Hydration
    records = [ArtifactRecord.from_lakehouse_row(r) for r in art_rows]
    # Include in-memory registry records not yet flushed if present
    known_ids = {r.artifact_id for r in records}
    records.extend(
        r
        for r in artifact_registry.list_records(campaign_id=campaign_id)
        if r.artifact_id not in known_ids and (r.run_id == run_id or r.run_id is None)
    )

    missing_or_pruned: list[dict[str, Any]] = []
    hydrated_files: list[str] = []

    # Hydrate `ramble_app_inventory.json` from CatalogCASInventoryStore when present
    if inv_store is not None:
        inv_fqn = _resolve_inventory_fqn(
            inv_store,
            (
                str(run_row["experiment_name"]) if run_row.get("experiment_name") else None,
                exp_ir.name if exp_ir is not None else None,
            ),
            application=(
                str(run_row["application"])
                if run_row.get("application")
                else (exp_ir.workload.application if exp_ir is not None else None)
            ),
            workload=(
                str(run_row["workload"])
                if run_row.get("workload")
                else (exp_ir.workload.name if exp_ir is not None else None)
            ),
        )
        if inv_fqn is not None:
            inv_entry = inv_store.get_entry(inv_fqn)
            inv_path = inv_store.hydrate_inventory_file(
                inv_fqn,
                target_dir,
                filename=DEFAULT_INVENTORY_FILENAME,
                verify_hash=verify_hashes,
            )
            if inv_path is not None:
                rel_inv = inv_path.relative_to(target_dir).as_posix()
                hydrated_files.append(rel_inv)
                if verify_hashes:
                    verified_hashes[rel_inv] = True
            elif inv_entry is not None:
                missing_or_pruned.append(
                    {
                        "artifact_id": f"inventory:{inv_fqn}",
                        "name": DEFAULT_INVENTORY_FILENAME,
                        "uri": f"cas://sha256/{inv_entry.get('cas_digest', '')}",
                        "status": "MISSING_CAS",
                    }
                )

    if include_artifacts != "none":
        artifacts_dir = target_dir / "artifacts"
        inputs_dir = target_dir / "inputs"
        ckpts_dir = target_dir / "checkpoints"

        for rec in records:
            if (
                rec.attempt is not None
                and rec.attempt != selected_attempt
                and rec.role
                not in (
                    ArtifactRole.LOCKFILE,
                    ArtifactRole.RO_CRATE,
                    ArtifactRole.INPUT,
                )
            ):
                continue
            if rec.status != "ACTIVE":
                missing_or_pruned.append(
                    {
                        "artifact_id": rec.artifact_id,
                        "name": rec.name,
                        "role": rec.role.value,
                        "uri": rec.uri,
                        "status": rec.status,
                    }
                )
                continue

            safe_name = _safe_dir_name(rec.name or rec.artifact_id)
            if rec.storage_mode == "cas":
                digest = normalize_sha256_hex(rec.sha256_or_fingerprint)
                if rec.role in (ArtifactRole.LOCKFILE, ArtifactRole.RO_CRATE):
                    dest = prov_dir / safe_name
                else:
                    artifacts_dir.mkdir(exist_ok=True)
                    dest = artifacts_dir / safe_name
                if artifact_registry.cas.exists(digest):
                    if verify_hashes:
                        ok = artifact_registry.cas.verify(digest)
                        verified_hashes[dest.relative_to(target_dir).as_posix()] = ok
                        if not ok:
                            raise ValueError(f"CAS SHA-256 verification failed for {rec.name}")
                    artifact_registry.materialize_cas(digest, dest, prefer_link=True)
                    hydrated_files.append(dest.relative_to(target_dir).as_posix())
                else:
                    missing_or_pruned.append(
                        {"artifact_id": rec.artifact_id, "uri": rec.uri, "status": "MISSING_CAS"}
                    )
            else:
                # Reference artifact: symlink locally accessible paths, else write .ref.json stub
                parent = (
                    inputs_dir
                    if rec.role == ArtifactRole.INPUT
                    else (ckpts_dir if rec.role == ArtifactRole.CHECKPOINT else artifacts_dir)
                )
                parent.mkdir(exist_ok=True)
                local_src = uri_to_local_path(rec.uri)
                if local_src is not None and local_src.exists():
                    link_dest = parent / safe_name
                    if link_dest.exists() or link_dest.is_symlink():
                        link_dest.unlink()
                    os.symlink(str(local_src), str(link_dest))
                    hydrated_files.append(link_dest.relative_to(target_dir).as_posix())
                    if verify_hashes:
                        verified_hashes[link_dest.relative_to(target_dir).as_posix()] = (
                            artifact_registry.verify_artifact(rec, deep=False)
                        )
                else:
                    stub = parent / f"{safe_name}.ref.json"
                    stub.write_text(
                        json.dumps(rec.to_dict(), indent=2, sort_keys=True),
                        encoding="utf-8",
                    )
                    hydrated_files.append(stub.relative_to(target_dir).as_posix())
                    if local_src is not None:
                        missing_or_pruned.append(
                            {
                                "artifact_id": rec.artifact_id,
                                "uri": rec.uri,
                                "status": "MISSING_LOCAL_REF",
                            }
                        )

    # Step 7: Manifest Emission
    manifest_doc = {
        "schema_version": str(run_row.get("schema_version", "2.0.0")),
        "campaign_id": campaign_id,
        "run_id": run_id,
        "attempt": selected_attempt,
        "env_hash": str(run_row.get("env_hash", "")),
        "ir_sha256": ir_sha256,
        "reconstructed_at": format_utc_iso(utc_now()),
        "include_artifacts": include_artifacts,
        "verify_hashes": verify_hashes,
        "verified_hashes": verified_hashes,
        "hydrated_files": sorted(hydrated_files),
        "missing_or_pruned_refs": missing_or_pruned,
    }
    (target_dir / "RECONSTRUCTED_MANIFEST.json").write_text(
        json.dumps(manifest_doc, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return target_dir


__all__ = [
    "DEFAULT_SCRATCH_ROOT_PRIORITY",
    "MaterializationConfig",
    "resolve_materialization_mode",
    "resolve_scratch_root",
    "resolve_experiment_run_dir",
    "render_execute_experiment_script",
    "materialize_frontier_eager",
    "materialize_frontier_lazy",
    "stage_attempt_scratch",
    "finalize_attempt_scratch",
    "materialize_run_on_demand",
]
