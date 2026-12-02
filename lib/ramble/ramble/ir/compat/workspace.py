# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Pass 1 & Pass 2 of v1 -> IR Compatibility Compiler: Workspace & Config Scope Merger."""

from __future__ import annotations

import copy
import hashlib
import os
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class CompatCompileError(ValueError):
    """Raised when a Ramble v1 workspace or YAML cannot be lowered to Canonical IR."""


class CompatConflictError(CompatCompileError):
    """Raised when modifiers or execution scopes declare incompatible exclusive claims."""


class RambleDeprecationWarning(DeprecationWarning):
    """Structured warning emitted for Tier B v1 compatibility bridges."""


@dataclass
class WorkspaceSnapshot:
    """Normalized Pass 1/2 snapshot of a Ramble workspace or standalone YAML file."""

    name: str
    root: Path
    config_path: Path | None
    ramble_config: dict[str, Any]
    is_workspace_dir: bool = False
    custom_template_path: str | None = None
    auxiliary_software_files: dict[str, str] = field(default_factory=dict)
    v1_upload_config: dict[str, Any] = field(default_factory=dict)
    benchpark_metadata: dict[str, Any] = field(default_factory=dict)
    deprecation_warnings: list[str] = field(default_factory=list)
    source_format: str = "v1_ramble_yaml"
    export_meta: dict[str, Any] = field(default_factory=dict)


def _strip_override_key(key: str) -> tuple[str, bool]:
    if isinstance(key, str) and key.endswith(":"):
        return key[:-1], True
    return str(key), False


def _to_plain_python(obj: Any) -> Any:
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, float, str)):
        return obj
    if isinstance(obj, Mapping):
        result: dict[str, Any] = {}
        for k, v in obj.items():
            key_str = str(k)
            if getattr(k, "override", False) and not key_str.endswith(":"):
                key_str = f"{key_str}:"
            result[key_str] = _to_plain_python(v)
        return result
    if isinstance(obj, (list, tuple)):
        return [_to_plain_python(item) for item in obj]
    return str(obj)


def load_yaml_file(path: Path) -> dict[str, Any]:
    """Load a YAML file using ruamel.yaml into plain Python dicts."""
    text = path.read_text(encoding="utf-8")
    try:
        from ruamel.yaml import YAML

        loaded = YAML(typ="safe").load(text)
    except Exception:
        try:
            import ruamel.yaml as ryaml  # type: ignore[import-untyped]

            loaded = ryaml.safe_load(text)  # type: ignore[attr-defined]
        except Exception as exc:
            raise CompatCompileError(f"Failed to parse YAML file {path}: {exc}") from exc
    if loaded is None:
        return {}
    if not isinstance(loaded, Mapping):
        raise CompatCompileError(f"Expected top-level YAML mapping in {path}")
    return _to_plain_python(loaded)


def _normalize_override_keys(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {
            _strip_override_key(str(k))[0]: _normalize_override_keys(v) for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [_normalize_override_keys(v) for v in obj]
    return obj


def merge_config_dicts(base: Mapping[str, Any], overlay: Mapping[str, Any]) -> dict[str, Any]:
    """Merge two Ramble config dicts honoring `::` override and `:` merge-list semantics."""
    result: dict[str, Any] = copy.deepcopy(dict(base))
    for raw_key, raw_val in overlay.items():
        key, is_override = _strip_override_key(str(raw_key))
        result.pop(f"{key}:", None)
        val = copy.deepcopy(raw_val)
        if is_override or key not in result:
            result[key] = _normalize_override_keys(val)
        elif isinstance(result[key], dict) and isinstance(val, Mapping):
            result[key] = merge_config_dicts(result[key], val)
        elif isinstance(result[key], list) and isinstance(val, list):
            result[key] = result[key] + val
        else:
            result[key] = _normalize_override_keys(val)
    return result


def _resolve_include_path(
    entry: str, *, current_file: Path, workspace_root: Path, config_dir: Path
) -> Path:
    sub = entry
    for tok, repl in (
        ("$workspace_configs", str(config_dir)),
        ("${workspace_configs}", str(config_dir)),
        ("$workspace_config", str(config_dir)),
        ("${workspace_config}", str(config_dir)),
        ("$workspace_root", str(workspace_root)),
        ("${workspace_root}", str(workspace_root)),
        ("$workspace", str(workspace_root)),
        ("${workspace}", str(workspace_root)),
    ):
        sub = sub.replace(tok, repl)
    candidate = Path(os.path.expandvars(os.path.expanduser(sub)))
    if not candidate.is_absolute():
        candidate = (current_file.parent / candidate).resolve()
    return candidate


def _resolve_includes_recursive(
    raw_doc: dict[str, Any],
    *,
    current_file: Path,
    workspace_root: Path,
    config_dir: Path,
    visited: set[Path],
) -> dict[str, Any]:
    resolved_current = current_file.resolve()
    if resolved_current in visited:
        raise CompatCompileError(f"Cycle detected in YAML include graph at {resolved_current}")
    next_visited = visited | {resolved_current}

    ramble_section = raw_doc.get("ramble")
    if isinstance(ramble_section, Mapping):
        section: dict[str, Any] = copy.deepcopy(dict(ramble_section))
        top_level_spack = raw_doc.get("spack")
        top_level_includes = raw_doc.get("include")
    else:
        section = copy.deepcopy(raw_doc)
        top_level_spack = None
        top_level_includes = None

    includes: list[str] = []
    for src_inc in (top_level_includes, section.pop("include", None)):
        if isinstance(src_inc, str):
            includes.append(src_inc)
        elif isinstance(src_inc, list):
            includes.extend(str(item) for item in src_inc if item)

    merged_includes: dict[str, Any] = {}
    for inc_entry in includes:
        inc_path = _resolve_include_path(
            inc_entry,
            current_file=resolved_current,
            workspace_root=workspace_root,
            config_dir=config_dir,
        )
        if inc_path.is_dir():
            for yf in sorted(list(inc_path.glob("*.yaml")) + list(inc_path.glob("*.yml"))):
                inc_resolved = _resolve_includes_recursive(
                    load_yaml_file(yf),
                    current_file=yf,
                    workspace_root=workspace_root,
                    config_dir=config_dir,
                    visited=next_visited,
                )
                merged_includes = merge_config_dicts(merged_includes, inc_resolved)
        elif inc_path.is_file():
            inc_resolved = _resolve_includes_recursive(
                load_yaml_file(inc_path),
                current_file=inc_path,
                workspace_root=workspace_root,
                config_dir=config_dir,
                visited=next_visited,
            )
            merged_includes = merge_config_dicts(merged_includes, inc_resolved)
        else:
            raise CompatCompileError(
                f"Included YAML file not found: {inc_path} (from {current_file})"
            )

    merged = merge_config_dicts(merged_includes, section)
    if top_level_spack is not None and "spack" not in merged:
        merged["spack"] = copy.deepcopy(top_level_spack)
    return merged


def _hoist_legacy_spack(ramble_cfg: dict[str, Any], deprecation_warnings: list[str]) -> None:
    legacy_spack = ramble_cfg.pop("spack", None)
    if not isinstance(legacy_spack, Mapping):
        return
    msg = (
        "Legacy top-level 'spack:' block is deprecated in Ramble 2.0; "
        "hoisted into 'ramble.software' (package_manager: spack)."
    )
    deprecation_warnings.append(msg)
    warnings.warn(msg, RambleDeprecationWarning, stacklevel=3)

    software = ramble_cfg.setdefault("software", {})
    if not isinstance(software, dict):
        software = {}
        ramble_cfg["software"] = software
    packages = software.setdefault("packages", {})
    environments = software.setdefault("environments", {})
    if isinstance(legacy_spack.get("packages"), Mapping):
        for pkg_name, pkg_def in legacy_spack["packages"].items():
            packages.setdefault(pkg_name, copy.deepcopy(pkg_def))
    if isinstance(legacy_spack.get("environments"), Mapping):
        for env_name, env_def in legacy_spack["environments"].items():
            environments.setdefault(env_name, copy.deepcopy(env_def))
    variants = ramble_cfg.setdefault("variants", {})
    if isinstance(variants, dict) and "package_manager" not in variants:
        variants["package_manager"] = "spack"


def _detect_custom_template(config_dir: Path) -> str | None:
    tpl_path = config_dir / "execute_experiment.tpl"
    if not tpl_path.is_file():
        return None
    content = tpl_path.read_text(encoding="utf-8")
    try:
        from ramble.workspace.workspace import Workspace

        default_tpl = Workspace._template_execute_script()
        if (
            hashlib.sha256(content.encode("utf-8")).hexdigest()
            == hashlib.sha256(default_tpl.encode("utf-8")).hexdigest()
            or content.strip() == default_tpl.strip()
        ):
            return None
    except Exception:
        pass
    return str(tpl_path.resolve())


def _hash_auxiliary_software_files(config_dir: Path) -> dict[str, str]:
    aux_dir = config_dir / "auxiliary_software_files"
    if not aux_dir.is_dir():
        return {}
    return {
        fp.relative_to(aux_dir).as_posix(): f"sha256:{hashlib.sha256(fp.read_bytes()).hexdigest()}"
        for fp in sorted(aux_dir.rglob("*"))
        if fp.is_file()
    }


def _extract_upload_config(ramble_cfg: Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(ramble_cfg.get("upload"), Mapping):
        return copy.deepcopy(dict(ramble_cfg["upload"]))
    cfg = ramble_cfg.get("config")
    if isinstance(cfg, Mapping) and isinstance(cfg.get("upload"), Mapping):
        return copy.deepcopy(dict(cfg["upload"]))
    return {}


def _apply_cli_overrides(
    ramble_cfg: dict[str, Any], cli_overrides: Mapping[str, Any] | None
) -> None:
    if not cli_overrides:
        return
    for key, val in cli_overrides.items():
        if key in ("variables", "variants", "config", "software", "environment", "retry"):
            existing = ramble_cfg.get(key)
            if isinstance(existing, dict) and isinstance(val, Mapping):
                ramble_cfg[key] = merge_config_dicts(existing, val)
            else:
                ramble_cfg[key] = copy.deepcopy(val)
        else:
            ramble_cfg[key] = copy.deepcopy(val)


def normalize_state_store_uri(raw_uri: str | None, workspace_root: Path) -> str:
    """Normalize relative state_store_uri to RFC 8089 `file://<abs_path>` URI."""
    uri = raw_uri or ".ramble/state"
    if "://" in uri:
        return uri
    path = Path(uri)
    resolved = path.resolve() if path.is_absolute() else (workspace_root / path).resolve()
    return resolved.as_uri()


def load_workspace_snapshot(
    workspace_path: Path, *, cli_overrides: Mapping[str, Any] | None = None
) -> WorkspaceSnapshot:
    """Load and merge a Ramble v1 workspace directory (`<ws>/configs/ramble.yaml`)."""
    root = Path(workspace_path).resolve()
    config_dir = root / "configs"
    config_file = config_dir / "ramble.yaml"
    if not config_file.is_file():
        raise CompatCompileError(
            f"Workspace config not found at {config_file} "
            "(expected <workspace>/configs/ramble.yaml)"
        )
    deprecation_warnings: list[str] = []
    ramble_cfg = _resolve_includes_recursive(
        load_yaml_file(config_file),
        current_file=config_file,
        workspace_root=root,
        config_dir=config_dir,
        visited=set(),
    )
    _hoist_legacy_spack(ramble_cfg, deprecation_warnings)
    _apply_cli_overrides(ramble_cfg, cli_overrides)

    aux_files = _hash_auxiliary_software_files(config_dir)
    benchpark_meta: dict[str, Any] = {}
    if aux_files:
        benchpark_meta["auxiliary_software_files"] = dict(aux_files)
    if isinstance(ramble_cfg.get("benchpark"), Mapping):
        benchpark_meta.update(copy.deepcopy(dict(ramble_cfg["benchpark"])))

    return WorkspaceSnapshot(
        name=root.name,
        root=root,
        config_path=config_file,
        ramble_config=ramble_cfg,
        is_workspace_dir=True,
        custom_template_path=_detect_custom_template(config_dir),
        auxiliary_software_files=aux_files,
        v1_upload_config=_extract_upload_config(ramble_cfg),
        benchpark_metadata=benchpark_meta,
        deprecation_warnings=deprecation_warnings,
        source_format="v1_ramble_yaml",
    )


def load_yaml_snapshot(
    yaml_path: Path, *, cli_overrides: Mapping[str, Any] | None = None
) -> WorkspaceSnapshot:
    """Load a standalone `ramble.yaml` file (or a workspace's `configs/ramble.yaml`)."""
    path = Path(yaml_path).resolve()
    if not path.is_file():
        raise CompatCompileError(f"YAML file not found: {path}")
    if path.name == "ramble.yaml" and path.parent.name == "configs":
        return load_workspace_snapshot(path.parent.parent, cli_overrides=cli_overrides)

    root = path.parent
    deprecation_warnings: list[str] = []
    ramble_cfg = _resolve_includes_recursive(
        load_yaml_file(path),
        current_file=path,
        workspace_root=root,
        config_dir=root,
        visited=set(),
    )
    _hoist_legacy_spack(ramble_cfg, deprecation_warnings)
    _apply_cli_overrides(ramble_cfg, cli_overrides)

    export_meta = (
        copy.deepcopy(dict(ramble_cfg["provenance"]))
        if isinstance(ramble_cfg.get("provenance"), Mapping)
        else {}
    )
    src_fmt = (
        "v2_inline_yaml"
        if ("workloads" in ramble_cfg and "applications" not in ramble_cfg)
        else "v1_ramble_yaml"
    )
    return WorkspaceSnapshot(
        name=path.stem,
        root=root,
        config_path=path,
        ramble_config=ramble_cfg,
        is_workspace_dir=False,
        v1_upload_config=_extract_upload_config(ramble_cfg),
        deprecation_warnings=deprecation_warnings,
        source_format=src_fmt,
        export_meta=export_meta,
    )


def merge_scope_chain(*scopes: Mapping[str, Any] | None) -> dict[str, Any]:
    """Merge hierarchical config scopes in ascending precedence order."""
    merged: dict[str, Any] = {
        "variables": {},
        "variants": {},
        "env_vars": {},
        "zips": {},
        "matrices": [],
        "exclude": {},
        "modifiers": [],
        "success_criteria": [],
        "assertions": [],
        "chained_experiments": [],
        "formatted_executables": {},
        "internals": {},
        "tags": [],
        "n_repeats": 0,
        "template": False,
        "resources": {},
        "retry": {},
        "environment": {},
    }
    dict_keys = (
        "variables",
        "variants",
        "env_vars",
        "zips",
        "exclude",
        "formatted_executables",
        "internals",
        "resources",
        "retry",
        "environment",
    )
    list_keys = ("modifiers", "success_criteria", "assertions", "chained_experiments")
    for scope in scopes:
        if not isinstance(scope, Mapping):
            continue
        for k in dict_keys:
            if isinstance(scope.get(k), Mapping):
                merged[k] = merge_config_dicts(merged[k], scope[k])
        for k in list_keys:
            if isinstance(scope.get(k), list):
                merged[k] = merged[k] + copy.deepcopy(scope[k])
        if "matrices" in scope and isinstance(scope["matrices"], list):
            merged["matrices"] = copy.deepcopy(scope["matrices"])
        elif "matrix" in scope and isinstance(scope["matrix"], list):
            merged["matrices"] = [copy.deepcopy(scope["matrix"])]
        if isinstance(scope.get("tags"), list):
            for tag in scope["tags"]:
                if tag not in merged["tags"]:
                    merged["tags"].append(tag)
        if "n_repeats" in scope and scope["n_repeats"] is not None:
            merged["n_repeats"] = int(scope["n_repeats"])
        if "template" in scope:
            merged["template"] = bool(scope["template"])
    return merged
