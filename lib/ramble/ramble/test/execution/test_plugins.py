# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Tests for `ramble.plugins` (10 entry-point groups, precedence, lazy loading, doctor)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from ramble.plugins import (
    ALL_PLUGIN_GROUPS,
    CORE_PLUGIN_GROUPS,
    EXTENSION_PLUGIN_GROUPS,
    OptionalDependencyError,
    PluginConflictError,
    PluginNotFoundError,
    PluginRegistry,
    discover_v1_uploaders,
    format_doctor_report,
    plugins_list,
)


@dataclass
class _FakeDist:
    name: str


class _FakeEntryPoint:
    def __init__(
        self,
        *,
        group: str,
        name: str,
        value: str,
        dist_name: str,
        load_fn: Any = None,
    ) -> None:
        self.group = group
        self.name = name
        self.value = value
        self.dist = _FakeDist(name=dist_name)
        self._load_fn = load_fn
        self.loaded = False

    def load(self) -> Any:
        self.loaded = True
        if self._load_fn is not None:
            return self._load_fn()
        return {"loaded": f"{self.dist.name}:{self.name}"}


def test_all_ten_canonical_plugin_groups_and_builtin_entries():
    assert len(CORE_PLUGIN_GROUPS) == 7
    assert len(EXTENSION_PLUGIN_GROUPS) == 3
    assert len(ALL_PLUGIN_GROUPS) == 10

    reg = PluginRegistry(entry_points_provider=lambda _g: ())
    all_listed = reg.list_plugins()
    assert set(all_listed.keys()) == set(ALL_PLUGIN_GROUPS)

    # Verify RFC 003 zero-v1-schema-change sinks & V1ResultsReader analyzers exist
    sink_names = {d.name for d in all_listed["ramble.sinks"]}
    assert {
        "mlflow",
        "aim",
        "wandb",
        "prometheus",
        "v1_uploader",
        "bigquery_lakehouse",
    } <= sink_names

    analyzer_names = {d.name for d in all_listed["ramble.analyzers"]}
    assert {"json_v1", "sql_v1", "bigquery_v1", "scaling", "mfu", "pareto"} <= analyzer_names

    # Verify EVERY built-in entry point owned by RFC 003 loads cleanly (including cloud_batch)
    for owned_group in (
        "ramble.env_layers",
        "ramble.env_compat_rules",
        "ramble.execution_compilers",
        "ramble.fault_classifiers",
    ):
        for desc in all_listed[owned_group]:
            loaded_obj = reg.load(owned_group, desc.name)
            assert loaded_obj is not None, f"Failed to load {owned_group}:{desc.name}"

    from ramble.execution.compilers.cloud_batch import CloudBatchCompiler

    assert reg.load("ramble.execution_compilers", "cloud_batch") is CloudBatchCompiler


def test_dual_discovery_precedence_and_collision_pinning(tmp_path: Path):
    ws_repo = tmp_path / "ws_repo"
    git_repo = tmp_path / "site_repo"
    ws_repo.mkdir()
    git_repo.mkdir()

    (ws_repo / "plugins.json").write_text(
        json.dumps({"ramble.env_layers": {"spack": "ws.custom:WsSpackLayer"}}),
        encoding="utf-8",
    )
    (git_repo / "plugins.json").write_text(
        json.dumps(
            {
                "ramble.env_layers": {
                    "spack": "site.custom:SiteSpackLayer",
                    "container": "site.custom:SiteContainerLayer",
                }
            }
        ),
        encoding="utf-8",
    )

    tp_container = _FakeEntryPoint(
        group="ramble.env_layers",
        name="container",
        value="tp.pkg:TpContainer",
        dist_name="ramble-ext-a",
    )
    tp_custom_a = _FakeEntryPoint(
        group="ramble.env_layers",
        name="custom_hpc",
        value="tp_a:LayerA",
        dist_name="ramble-ext-a",
    )
    tp_custom_b = _FakeEntryPoint(
        group="ramble.env_layers",
        name="custom_hpc",
        value="tp_b:LayerB",
        dist_name="ramble-ext-b",
    )
    tp_unique = _FakeEntryPoint(
        group="ramble.env_layers",
        name="nix",
        value="tp_nix:NixLayer",
        dist_name="ramble-nix",
    )

    def _provider(group: str):
        if group == "ramble.env_layers":
            return (tp_container, tp_custom_a, tp_custom_b, tp_unique)
        return ()

    # Unpinned collision between two third-party distributions raises PluginConflictError
    reg_unpinned = PluginRegistry(
        workspace_repos=(ws_repo,),
        git_repos=(git_repo,),
        entry_points_provider=_provider,
    )
    with pytest.raises(PluginConflictError) as conflict_err:
        reg_unpinned.discover_group("ramble.env_layers")
    assert "ramble-ext-a" in str(conflict_err.value)
    assert "ramble-ext-b" in str(conflict_err.value)

    # Doctor reports unresolved conflict cleanly without raising
    unhealthy_report = reg_unpinned.doctor()
    assert unhealthy_report.healthy is False
    assert any(
        c.name == "custom_hpc" and c.resolved_by_pin is None for c in unhealthy_report.conflicts
    )

    # Strict lazy loading: neither discover nor doctor called ep.load()!
    assert tp_container.loaded is False
    assert tp_custom_a.loaded is False
    assert tp_custom_b.loaded is False
    assert tp_unique.loaded is False

    # Pin resolves collision deterministically and verifies full 4-tier precedence
    reg_pinned = PluginRegistry(
        workspace_repos=(ws_repo,),
        git_repos=(git_repo,),
        pins={"ramble.env_layers": {"custom_hpc": "ramble-ext-b"}},
        entry_points_provider=_provider,
    )
    discovered = reg_pinned.discover_group("ramble.env_layers")
    # 1. Workspace repo overrides git repo & built-in
    assert discovered["spack"].source_kind == "workspace_repo"
    assert discovered["spack"].value == "ws.custom:WsSpackLayer"
    # 2. Git repo overrides third-party & built-in
    assert discovered["container"].source_kind == "git_repo"
    assert discovered["container"].value == "site.custom:SiteContainerLayer"
    # 3. Third-party overrides built-in / pinned resolves collision
    assert discovered["custom_hpc"].source_kind == "third_party_ep"
    assert discovered["custom_hpc"].distribution == "ramble-ext-b"
    assert discovered["nix"].distribution == "ramble-nix"
    # 4. Built-in fallback for non-overridden plugin
    assert discovered["user_managed"].source_kind == "builtin_ep"

    # Loading invokes ONLY the selected entry point
    loaded = reg_pinned.load("ramble.env_layers", "custom_hpc")
    assert loaded == {"loaded": "ramble-ext-b:custom_hpc"}
    assert tp_custom_b.loaded is True
    assert tp_custom_a.loaded is False

    healthy_report = reg_pinned.doctor()
    assert healthy_report.healthy is True


def test_optional_dependency_error_and_missing_plugin_error():
    def _fail_import() -> Any:
        err = ModuleNotFoundError("No module named 'optuna'")
        err.name = "optuna"
        raise err

    ep = _FakeEntryPoint(
        group="ramble.searchers",
        name="optuna",
        value="ramble.campaign.searchers.optuna:OptunaSearcher",
        dist_name="ramble",
        load_fn=_fail_import,
    )
    reg = PluginRegistry(entry_points_provider=lambda g: (ep,) if g == "ramble.searchers" else ())

    with pytest.raises(OptionalDependencyError) as opt_err:
        reg.load("ramble.searchers", "optuna")
    msg = str(opt_err.value)
    assert "extra 'hpo'" in msg
    assert "pip install 'ramble[hpo]'" in msg

    with pytest.raises(PluginNotFoundError):
        reg.load("ramble.searchers", "does_not_exist")


def test_v1_uploader_coexistence_and_doctor_cli_output():
    v1_uploaders = discover_v1_uploaders()
    names = {u.name for u in v1_uploaders}
    assert {"BigQuery", "PrintOnly", "SQLite"} <= names

    reg = PluginRegistry(entry_points_provider=lambda _g: ())
    report = reg.doctor()
    assert report.healthy is True

    text = format_doctor_report(report)
    assert "Ramble 2.0 Plugin Registry & Doctor Report" in text
    assert "Preserved v1 Uploaders" in text
    assert "BigQuery" in text
    assert "[ramble.execution_compilers]" in text
    assert "Status: HEALTHY" in text

    list_output = plugins_list(doctor=False, group="ramble.env_layers", registry=reg)
    assert "[ramble.env_layers]" in list_output
    assert "spack:" in list_output

    doc_output = plugins_list(doctor=True, group="ramble.sinks", registry=reg)
    assert "[ramble.sinks]" in doc_output
    assert "v1_uploader" in doc_output
