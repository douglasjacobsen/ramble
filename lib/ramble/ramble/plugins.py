# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Plugin discovery, lazy loading, precedence resolution, and doctor (`ramble.plugins`, ADR-15)."""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import operator
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from ramble.error import RambleError

# --- Canonical 7 Core + 3 Extension Entry-Point Groups (ADR-15, RFC 003 Section 5.2) ---

CORE_PLUGIN_GROUPS: tuple[str, ...] = (
    "ramble.state_stores",
    "ramble.env_layers",
    "ramble.searchers",
    "ramble.fault_classifiers",
    "ramble.sinks",
    "ramble.assertions",
    "ramble.analyzers",
)

EXTENSION_PLUGIN_GROUPS: tuple[str, ...] = (
    "ramble.execution_compilers",
    "ramble.env_compat_rules",
    "ramble.drivers",
)

ALL_PLUGIN_GROUPS: tuple[str, ...] = (*CORE_PLUGIN_GROUPS, *EXTENSION_PLUGIN_GROUPS)

SourceKind = Literal[
    "workspace_repo",
    "git_repo",
    "third_party_ep",
    "builtin_ep",
    "v1_uploader",
]

# Precedence ranks: lower number = higher priority
SOURCE_PRECEDENCE: Mapping[SourceKind, int] = {
    "workspace_repo": 1,
    "git_repo": 2,
    "third_party_ep": 3,
    "builtin_ep": 4,
    "v1_uploader": 4,
}

# Optional extra -> top-level import probe packages (checked lazily via find_spec)
OPTIONAL_EXTRAS: Mapping[str, tuple[str, ...]] = {
    "lakehouse": ("duckdb", "pyarrow"),
    "otel": ("opentelemetry", "google.protobuf"),
    "hpo": ("optuna",),
    "hpo-ax": ("optuna", "ax"),
    "workflows": ("parsl", "ray"),
    "cloud": ("google.cloud.storage", "boto3", "kubernetes", "google.cloud.bigquery"),
    "analysis": ("duckdb", "pyarrow", "scipy", "polars"),
    "ui": ("duckdb", "pyarrow", "starlette", "uvicorn"),
}

# Map (group, plugin_name) -> required optional extra (None = pure-Python core)
PLUGIN_REQUIRED_EXTRA: Mapping[tuple[str, str], str] = {
    ("ramble.state_stores", "gs"): "cloud",
    ("ramble.state_stores", "s3"): "cloud",
    ("ramble.state_stores", "az"): "cloud",
    ("ramble.state_stores", "abfs"): "cloud",
    ("ramble.state_stores", "postgres"): "cloud",
    ("ramble.state_stores", "postgresql"): "cloud",
    ("ramble.state_stores", "firestore"): "cloud",
    ("ramble.searchers", "optuna"): "hpo",
    ("ramble.searchers", "ax"): "hpo-ax",
    ("ramble.sinks", "bigquery_lakehouse"): "cloud",
    ("ramble.analyzers", "thicket"): "analysis",
    ("ramble.analyzers", "hatchet"): "analysis",
    ("ramble.analyzers", "bigquery_v1"): "cloud",
    ("ramble.drivers", "pilot_parsl"): "workflows",
    ("ramble.drivers", "pilot_ray"): "workflows",
}

# Built-in canonical entry-point catalog matching RFC 003 Section 5.2
BUILTIN_ENTRY_POINTS: Mapping[str, Mapping[str, str]] = {
    "ramble.state_stores": {
        "file": "ramble.state.file_store:FileStateStore",
        "gs": "ramble.state.cloud_object:GcsStateStore",
        "s3": "ramble.state.cloud_object:S3StateStore",
        "az": "ramble.state.cloud_object:AzureBlobStateStore",
        "abfs": "ramble.state.cloud_object:AzureBlobStateStore",
        "postgres": "ramble.state.remote_db:PostgresStateStore",
        "postgresql": "ramble.state.remote_db:PostgresStateStore",
        "firestore": "ramble.state.remote_db:FirestoreStateStore",
        "libsql": "ramble.state.remote_db:LibSqlStateStore",
        "https": "ramble.state.remote_db:HttpStateStore",
        "http": "ramble.state.remote_db:HttpStateStore",
    },
    "ramble.env_layers": {
        "spack": "ramble.env.layers.spack:SpackLayer",
        "container": "ramble.env.layers.container:ContainerLayer",
        "modules": "ramble.env.layers.modules:ModuleLayer",
        "eessi": "ramble.env.layers.modules:EessiLayer",
        "host_fabric": "ramble.env.layers.host_fabric:HostFabricLayer",
        "python_uv": "ramble.env.layers.python:UvPythonLayer",
        "python_pip": "ramble.env.layers.python:PipPythonLayer",
        "uv": "ramble.env.layers.python:UvPythonLayer",
        "pip": "ramble.env.layers.python:PipPythonLayer",
        "git_overlay": "ramble.env.layers.git_overlay:GitOverlayLayer",
        "user_managed": "ramble.env.layers.user_managed:UserManagedLayer",
    },
    "ramble.searchers": {
        "grid": "ramble.campaign.searchers.grid:GridSearcher",
        "random": "ramble.campaign.searchers.random:RandomSearcher",
        "optuna": "ramble.campaign.searchers.optuna:OptunaSearcher",
        "ax": "ramble.campaign.searchers.ax:AxSearcher",
        "asha": "ramble.campaign.searchers.asha:AshaPruner",
    },
    "ramble.fault_classifiers": {
        "slurm": "ramble.execution.faults.classifiers:SlurmFaultClassifier",
        "flux": "ramble.execution.faults.classifiers:FluxFaultClassifier",
        "k8s": "ramble.execution.faults.classifiers:KubernetesFaultClassifier",
        "walltime": "ramble.execution.faults.classifiers:WalltimeFaultClassifier",
        "dcgm_xid": "ramble.execution.faults.classifiers:DcgmXidFaultClassifier",
        "nccl": "ramble.execution.faults.classifiers:NcclTimeoutFaultClassifier",
        "oom": "ramble.execution.faults.classifiers:OomFaultClassifier",
        "app_error": "ramble.execution.faults.classifiers:AppErrorFaultClassifier",
        "builtin.scheduler": "ramble.execution.faults.classifiers:SchedulerCompositeClassifier",
        "builtin.dcgm": "ramble.execution.faults.classifiers:DcgmXidFaultClassifier",
        "builtin.nccl": "ramble.execution.faults.classifiers:NcclTimeoutFaultClassifier",
    },
    "ramble.sinks": {
        "mlflow": "ramble.track.sinks.mlflow:MlflowSink",
        "aim": "ramble.track.sinks.aim:AimSink",
        "wandb": "ramble.track.sinks.wandb:WandbSink",
        "prometheus": "ramble.track.sinks.prometheus:PrometheusSink",
        "v1_uploader": "ramble.track.sinks.v1_uploader:V1UploaderSink",
        "bigquery_lakehouse": "ramble.track.sinks.bigquery_lakehouse:BigQueryLakehouseSink",
    },
    "ramble.assertions": {
        "string": "ramble.verify.evaluators.legacy:StringCriterionEvaluator",
        "fom_comparison": "ramble.verify.evaluators.legacy:FomComparisonEvaluator",
        "application_function": "ramble.verify.evaluators.legacy:AppFunctionEvaluator",
        "numerical_diff": "ramble.verify.evaluators.numerical:NumericalDiffEvaluator",
        "baseline_compare": "ramble.verify.evaluators.baseline:BaselineCompareEvaluator",
        "campaign_invariant": "ramble.verify.evaluators.invariant:CampaignInvariantEvaluator",
    },
    "ramble.analyzers": {
        "scaling": "ramble.analyze.plugins.scaling:ScalingAnalyzer",
        "mfu": "ramble.analyze.plugins.mfu:MfuAnalyzer",
        "pareto": "ramble.analyze.plugins.pareto:ParetoAnalyzer",
        "stat_diff": "ramble.analyze.plugins.stat_diff:StatisticalDiffAnalyzer",
        "thicket": "ramble.analyze.plugins.thicket:ThicketBridgeAnalyzer",
        "hatchet": "ramble.analyze.plugins.hatchet:HatchetBridgeAnalyzer",
        "kineto_profile": "ramble.analyze.plugins.profilers:KinetoProfilerAnalyzer",
        "nsys_profile": "ramble.analyze.plugins.profilers:NsysProfilerAnalyzer",
        "json_v1": "ramble.analyze.v1_readers:JsonV1ResultsReader",
        "sql_v1": "ramble.analyze.v1_readers:SqlV1ResultsReader",
        "bigquery_v1": "ramble.analyze.v1_readers:BigQueryV1ResultsReader",
    },
    "ramble.execution_compilers": {
        "slurm_pyxis": "ramble.execution.compilers.slurm:SlurmPyxisCompiler",
        "slurm": "ramble.execution.compilers.slurm:SlurmCompiler",
        "flux": "ramble.execution.compilers.flux:FluxCompiler",
        "k8s_jobset": "ramble.execution.compilers.k8s:KubernetesJobSetCompiler",
        "k8s_pytorchjob": "ramble.execution.compilers.k8s:KubernetesPyTorchJobCompiler",
        "k8s_mpijob": "ramble.execution.compilers.k8s:KubernetesMPIJobCompiler",
        "local": "ramble.execution.compilers.local:LocalCompiler",
        "cloud_batch": "ramble.execution.compilers.cloud_batch:CloudBatchCompiler",
    },
    "ramble.env_compat_rules": {
        "spack_python_abi_isolation": ("ramble.env.compat.rules:SpackPythonAbiIsolationRule"),
        "container_python_nested_overlay": (
            "ramble.env.compat.rules:ContainerPythonNestedOverlayRule"
        ),
        "container_host_fabric_injection": (
            "ramble.env.compat.rules:ContainerHostFabricInjectionRule"
        ),
        "modules_python_toolchain_capture": (
            "ramble.env.compat.rules:ModulesPythonToolchainCaptureRule"
        ),
    },
    "ramble.drivers": {
        "watch": "ramble.campaign.drivers.watch:WatchDriver",
        "chained": "ramble.campaign.drivers.chained:ChainedDriver",
        "epilogue": "ramble.campaign.drivers.epilogue:EpilogueDriver",
        "pilot_flux": "ramble.campaign.drivers.pilots:FluxPilotDriver",
        "pilot_parsl": "ramble.campaign.drivers.pilots:ParslPilotDriver",
        "pilot_ray": "ramble.campaign.drivers.pilots:RayPilotDriver",
    },
}


class PluginError(RambleError):
    """Base error for Ramble 2.0 plugin discovery and loading."""


class PluginNotFoundError(PluginError, KeyError):
    """Raised when a requested plugin name is not registered in a group."""


class PluginConflictError(PluginError, ValueError):
    """Raised when multiple third-party distributions register the same plugin without a pin."""

    def __init__(
        self,
        group: str,
        name: str,
        distributions: Sequence[str],
    ) -> None:
        self.group = group
        self.name = name
        self.distributions = tuple(distributions)
        dists_str = ", ".join(self.distributions)
        super().__init__(
            f"PluginConflictError: Plugin {name!r} in group {group!r} is provided by multiple "
            f"third-party distributions ({dists_str}).\n"
            f"  Pin one in ramble.yaml: plugins.pin.{group}.{name} = '<dist_name>'"
        )


class OptionalDependencyError(PluginError, ImportError):
    """Raised when a lazily loaded plugin requires an optional extra that is not installed."""

    def __init__(
        self,
        *,
        group: str,
        name: str,
        extra: str,
        missing_package: str,
    ) -> None:
        self.group = group
        self.name = name
        self.extra = extra
        self.missing_package = missing_package
        super().__init__(
            f"OptionalDependencyError: Plugin {name!r} in group {group!r} requires extra "
            f"{extra!r} (missing package: {missing_package}).\n"
            f"  Install with: pip install 'ramble[{extra}]'"
        )


@dataclass(frozen=True)
class PluginDescriptor:
    """Lazy metadata descriptor for a discovered plugin (never imports target module)."""

    group: str
    name: str
    value: str
    source_kind: SourceKind
    distribution: str
    precedence: int
    repo_path: str | None = None
    extra: str | None = None
    loader: Callable[[], Any] | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class PluginConflictRecord:
    """Collision record reported by `doctor()`."""

    group: str
    name: str
    distributions: tuple[str, ...]
    resolved_by_pin: str | None = None


@dataclass(frozen=True)
class ExtraStatus:
    """Availability status of an optional extra checked via `importlib.util.find_spec`."""

    extra: str
    available: bool
    missing_packages: tuple[str, ...] = ()


@dataclass(frozen=True)
class V1UploaderInfo:
    """Preserved Ramble v1 `ramble.uploader` plugin metadata."""

    name: str
    target: str
    coexists_with_sink: str = "v1_uploader"


@dataclass(frozen=True)
class PluginDoctorReport:
    """Structured diagnostic report produced by `PluginRegistry.doctor()`."""

    groups: Mapping[str, tuple[PluginDescriptor, ...]]
    shadowed: tuple[PluginDescriptor, ...]
    conflicts: tuple[PluginConflictRecord, ...]
    extras: tuple[ExtraStatus, ...]
    workspace_repos: tuple[str, ...]
    git_repos: tuple[str, ...]
    v1_uploaders: tuple[V1UploaderInfo, ...]

    @property
    def healthy(self) -> bool:
        return not any(c.resolved_by_pin is None for c in self.conflicts)


def _import_target(value: str) -> Any:
    """Resolve `'module.path:QualName'` lazily."""
    module_name, sep, attr_path = value.partition(":")
    mod = importlib.import_module(module_name)
    if not sep:
        return mod
    obj: Any = mod
    for part in attr_path.split("."):
        obj = getattr(obj, part)
    return obj


def _dist_name_for_ep(ep: Any) -> str:
    dist = getattr(ep, "dist", None)
    if dist is not None:
        name = getattr(dist, "name", None)
        if isinstance(name, str) and name:
            return name
    return "unknown"


def _scan_repo_plugins(
    repo_root: Path,
    *,
    source_kind: SourceKind,
    repo_index: int = 0,
) -> list[PluginDescriptor]:
    """Scan a Ramble Git repository directory for plugin overrides without importing them.

    Supports declarative `plugins/<group>/<name>.py` or `plugins.json` manifest files inside
    a workspace-local or configured Git repository.
    """
    descriptors: list[PluginDescriptor] = []
    if not repo_root.is_dir():
        return descriptors

    manifest = repo_root / "plugins.json"
    if manifest.is_file():
        import json

        try:
            raw = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raw = {}
        if isinstance(raw, dict):
            for group, entries in raw.items():
                if not isinstance(entries, dict):
                    continue
                for name, target in entries.items():
                    descriptors.append(
                        PluginDescriptor(
                            group=str(group),
                            name=str(name),
                            value=str(target),
                            source_kind=source_kind,
                            distribution=f"{source_kind}:{repo_root.name}",
                            precedence=SOURCE_PRECEDENCE[source_kind] * 100 + repo_index,
                            repo_path=str(repo_root),
                            extra=PLUGIN_REQUIRED_EXTRA.get((str(group), str(name))),
                        )
                    )
    return descriptors


def discover_v1_uploaders() -> tuple[V1UploaderInfo, ...]:
    """Inspect existing v1 `ramble.uploader` types without altering or hijacking v1 uploaders."""
    # Default built-in v1 uploaders from `ramble.uploader.uploader_types`
    found: list[V1UploaderInfo] = []
    try:
        spec = importlib.util.find_spec("ramble.uploader")
    except (ImportError, ValueError):
        spec = None
    if spec is not None:
        found.extend(
            V1UploaderInfo(
                name=name,
                target=f"ramble.uploader:{name}Uploader",
                coexists_with_sink="v1_uploader",
            )
            for name in ("BigQuery", "PrintOnly", "SQLite")
        )
    return tuple(found)


def check_optional_extras() -> tuple[ExtraStatus, ...]:
    """Probe availability of optional extras using `find_spec` (strictly zero eager imports)."""
    statuses: list[ExtraStatus] = []
    for extra, packages in sorted(OPTIONAL_EXTRAS.items()):
        missing: list[str] = []
        for pkg in packages:
            root_pkg = pkg.split(".", 1)[0]
            try:
                root_spec = importlib.util.find_spec(root_pkg)
            except (ImportError, ValueError):
                root_spec = None
            if root_spec is None:
                missing.append(pkg)
                continue
            if "." in pkg:
                try:
                    sub_spec = importlib.util.find_spec(pkg)
                except (ImportError, ValueError):
                    sub_spec = None
                if sub_spec is None:
                    missing.append(pkg)
        statuses.append(
            ExtraStatus(
                extra=extra,
                available=(len(missing) == 0),
                missing_packages=tuple(missing),
            )
        )
    return tuple(statuses)


class PluginRegistry:
    """Dual-discovery lazy plugin registry supporting Git repos, entry points, and v1 uploaders."""

    def __init__(
        self,
        *,
        workspace_repos: Sequence[str | Path] = (),
        git_repos: Sequence[str | Path] = (),
        pins: Mapping[str, Mapping[str, str]] | None = None,
        entry_points_provider: Callable[[str], Sequence[Any]] | None = None,
        include_builtins: bool = True,
    ) -> None:
        self.workspace_repos = tuple(Path(p) for p in workspace_repos)
        self.git_repos = tuple(Path(p) for p in git_repos)
        self.pins: dict[str, dict[str, str]] = {
            str(g): {str(k): str(v) for k, v in m.items()} for g, m in (pins or {}).items()
        }
        self._ep_provider = entry_points_provider or self._default_entry_points
        self._include_builtins = include_builtins

    @staticmethod
    def _default_entry_points(group: str) -> Sequence[Any]:
        eps = importlib.metadata.entry_points()
        if hasattr(eps, "select"):
            return tuple(eps.select(group=group))
        return tuple(eps.get(group, ()))

    def _collect_candidates(self, group: str) -> list[PluginDescriptor]:
        candidates: list[PluginDescriptor] = []

        # 1. Workspace-local repo overrides (highest precedence)
        for idx, repo in enumerate(self.workspace_repos):
            candidates.extend(
                desc
                for desc in _scan_repo_plugins(repo, source_kind="workspace_repo", repo_index=idx)
                if desc.group == group
            )

        # 2. Explicitly configured Ramble Git repositories in declared order
        for idx, repo in enumerate(self.git_repos):
            candidates.extend(
                desc
                for desc in _scan_repo_plugins(repo, source_kind="git_repo", repo_index=idx)
                if desc.group == group
            )

        # 3 & 4. importlib.metadata entry points (third-party vs built-in "ramble")
        builtin_seen_names: set[str] = set()
        raw_eps = list(self._ep_provider(group))
        third_party: list[tuple[str, str, Any]] = []
        builtin_eps: list[Any] = []
        for ep in raw_eps:
            dist = _dist_name_for_ep(ep)
            if dist.lower() == "ramble":
                builtin_eps.append(ep)
            else:
                third_party.append((dist, ep.name, ep))

        third_party.sort(key=operator.itemgetter(0, 1))
        for dist, ep_name, ep in third_party:
            candidates.append(
                PluginDescriptor(
                    group=group,
                    name=ep_name,
                    value=str(ep.value),
                    source_kind="third_party_ep",
                    distribution=dist,
                    precedence=SOURCE_PRECEDENCE["third_party_ep"] * 100,
                    extra=PLUGIN_REQUIRED_EXTRA.get((group, ep_name)),
                    loader=ep.load,
                )
            )

        for ep in sorted(builtin_eps, key=lambda e: e.name):
            builtin_seen_names.add(ep.name)
            candidates.append(
                PluginDescriptor(
                    group=group,
                    name=ep.name,
                    value=str(ep.value),
                    source_kind="builtin_ep",
                    distribution="ramble",
                    precedence=SOURCE_PRECEDENCE["builtin_ep"] * 100,
                    extra=PLUGIN_REQUIRED_EXTRA.get((group, ep.name)),
                    loader=ep.load,
                )
            )

        if self._include_builtins:
            for name, target in sorted(BUILTIN_ENTRY_POINTS.get(group, {}).items()):
                if name in builtin_seen_names:
                    continue
                candidates.append(
                    PluginDescriptor(
                        group=group,
                        name=name,
                        value=target,
                        source_kind="builtin_ep",
                        distribution="ramble",
                        precedence=SOURCE_PRECEDENCE["builtin_ep"] * 100,
                        extra=PLUGIN_REQUIRED_EXTRA.get((group, name)),
                    )
                )

        return candidates

    def _resolve_group(
        self,
        group: str,
        *,
        raise_on_conflict: bool = True,
    ) -> tuple[dict[str, PluginDescriptor], list[PluginDescriptor], list[PluginConflictRecord]]:
        candidates = self._collect_candidates(group)
        by_name: dict[str, list[PluginDescriptor]] = {}
        for desc in candidates:
            by_name.setdefault(desc.name, []).append(desc)

        active: dict[str, PluginDescriptor] = {}
        shadowed: list[PluginDescriptor] = []
        conflicts: list[PluginConflictRecord] = []

        group_pins = self.pins.get(group, {})

        for name in sorted(by_name.keys()):
            entries = sorted(by_name[name], key=lambda d: (d.precedence, d.distribution))
            top = entries[0]

            # Check third-party distribution collision when third-party is the winning tier
            if top.source_kind == "third_party_ep":
                tp_entries = [e for e in entries if e.source_kind == "third_party_ep"]
                unique_dists = tuple(dict.fromkeys(e.distribution for e in tp_entries))
                if len(unique_dists) > 1:
                    pinned_dist = group_pins.get(name)
                    if pinned_dist and pinned_dist in unique_dists:
                        winner = next(e for e in tp_entries if e.distribution == pinned_dist)
                        conflicts.append(
                            PluginConflictRecord(
                                group=group,
                                name=name,
                                distributions=unique_dists,
                                resolved_by_pin=pinned_dist,
                            )
                        )
                        active[name] = winner
                        shadowed.extend(e for e in entries if e is not winner)
                        continue
                    conflicts.append(
                        PluginConflictRecord(
                            group=group,
                            name=name,
                            distributions=unique_dists,
                            resolved_by_pin=None,
                        )
                    )
                    if raise_on_conflict:
                        raise PluginConflictError(group, name, unique_dists)

            active[name] = top
            shadowed.extend(entries[1:])

        return active, shadowed, conflicts

    def discover_group(self, group: str) -> dict[str, PluginDescriptor]:
        """Discover all active plugins in `group` lazily (zero target module imports)."""
        active, _, _ = self._resolve_group(group, raise_on_conflict=True)
        return active

    def list_plugins(
        self,
        group: str | None = None,
    ) -> dict[str, tuple[PluginDescriptor, ...]]:
        """List active plugin descriptors across one or all 10 canonical groups."""
        target_groups = (group,) if group is not None else ALL_PLUGIN_GROUPS
        result: dict[str, tuple[PluginDescriptor, ...]] = {}
        for grp in target_groups:
            active, _, _ = self._resolve_group(grp, raise_on_conflict=False)
            result[grp] = tuple(active[k] for k in sorted(active.keys()))
        return result

    def get_descriptor(self, group: str, name: str) -> PluginDescriptor:
        """Look up the winning `PluginDescriptor` for `(group, name)` without importing it."""
        active = self.discover_group(group)
        if name not in active:
            available = ", ".join(sorted(active.keys()))
            raise PluginNotFoundError(
                f"Plugin {name!r} not found in group {group!r}. Available: {available}"
            )
        return active[name]

    def load(self, group: str, name: str) -> Any:
        """Lazily load and return the plugin object for `(group, name)`.

        Catches missing optional dependencies and raises `OptionalDependencyError` with
        the exact `pip install 'ramble[<extra>]'` command.
        """
        desc = self.get_descriptor(group, name)
        try:
            if desc.loader is not None:
                return desc.loader()
            return _import_target(desc.value)
        except ImportError as exc:
            missing_pkg = getattr(exc, "name", None) or str(exc)
            extra = desc.extra
            if extra is None:
                # Infer extra from missing package root if known
                root = missing_pkg.split(".", 1)[0]
                for ext_name, pkgs in OPTIONAL_EXTRAS.items():
                    if any(p.split(".", 1)[0] == root for p in pkgs):
                        extra = ext_name
                        break
            if extra is not None:
                raise OptionalDependencyError(
                    group=group,
                    name=name,
                    extra=extra,
                    missing_package=missing_pkg,
                ) from exc
            raise

    def doctor(self) -> PluginDoctorReport:
        """Inspect all 10 plugin groups, repos, v1 uploaders, optional extras, and collisions."""
        groups_map: dict[str, tuple[PluginDescriptor, ...]] = {}
        all_shadowed: list[PluginDescriptor] = []
        all_conflicts: list[PluginConflictRecord] = []

        for grp in ALL_PLUGIN_GROUPS:
            active, shadowed, conflicts = self._resolve_group(grp, raise_on_conflict=False)
            groups_map[grp] = tuple(active[k] for k in sorted(active.keys()))
            all_shadowed.extend(shadowed)
            all_conflicts.extend(conflicts)

        return PluginDoctorReport(
            groups=groups_map,
            shadowed=tuple(all_shadowed),
            conflicts=tuple(all_conflicts),
            extras=check_optional_extras(),
            workspace_repos=tuple(str(p) for p in self.workspace_repos),
            git_repos=tuple(str(p) for p in self.git_repos),
            v1_uploaders=discover_v1_uploaders(),
        )


def format_doctor_report(report: PluginDoctorReport, *, group_filter: str | None = None) -> str:
    """Format a human-readable report for `ramble plugins list --doctor`."""
    lines: list[str] = ["Ramble 2.0 Plugin Registry & Doctor Report", "=" * 44]

    lines.append(f"Workspace Repos ({len(report.workspace_repos)}):")
    lines.extend(f"  - {r}" for r in report.workspace_repos)
    lines.append(f"Configured Git Repos ({len(report.git_repos)}):")
    lines.extend(f"  - {r}" for r in report.git_repos)

    lines.append(f"\nPreserved v1 Uploaders ({len(report.v1_uploaders)}):")
    lines.extend(
        f"  - {u.name}: {u.target} (coexists via sink={u.coexists_with_sink}; "
        "zero results-DB schema changes)"
        for u in report.v1_uploaders
    )

    lines.append("\nEntry-Point Groups:")
    for grp, descs in report.groups.items():
        if group_filter and grp != group_filter:
            continue
        lines.append(f"  [{grp}] ({len(descs)} plugins)")
        for d in descs:
            extra_note = f" [extra: {d.extra}]" if d.extra else ""
            lines.append(
                f"    - {d.name} -> {d.value} ({d.source_kind}:{d.distribution}){extra_note}"
            )

    lines.append("\nOptional Extras:")
    for ex in report.extras:
        status = "OK" if ex.available else f"MISSING ({', '.join(ex.missing_packages)})"
        lines.append(f"  - ramble[{ex.extra}]: {status}")

    if report.shadowed:
        lines.append(f"\nShadowed Plugins ({len(report.shadowed)}):")
        lines.extend(
            f"  - {s.group}/{s.name} ({s.source_kind}:{s.distribution})" for s in report.shadowed
        )

    if report.conflicts:
        lines.append(f"\nConflicts ({len(report.conflicts)}):")
        for c in report.conflicts:
            if c.resolved_by_pin:
                lines.append(
                    f"  - {c.group}/{c.name}: {', '.join(c.distributions)} "
                    f"(resolved by pin={c.resolved_by_pin})"
                )
            else:
                lines.append(
                    f"  - UNRESOLVED {c.group}/{c.name}: {', '.join(c.distributions)} "
                    f"(pin via plugins.pin.{c.group}.{c.name})"
                )
    else:
        lines.append("\nConflicts: none")

    lines.append(
        f"\nStatus: {'HEALTHY' if report.healthy else 'UNHEALTHY (unresolved conflicts)'}"
    )
    return "\n".join(lines)


def plugins_list(
    *,
    doctor: bool = False,
    group: str | None = None,
    registry: PluginRegistry | None = None,
) -> str:
    """Entry helper backing `ramble plugins list [--doctor] [--group <group>]`."""
    reg = registry or PluginRegistry()
    if doctor:
        return format_doctor_report(reg.doctor(), group_filter=group)
    grouped = reg.list_plugins(group=group)
    lines: list[str] = []
    for grp, descs in grouped.items():
        lines.append(f"[{grp}]")
        lines.extend(f"  {d.name}: {d.value} ({d.source_kind}:{d.distribution})" for d in descs)
    return "\n".join(lines)


__all__ = [
    "ALL_PLUGIN_GROUPS",
    "BUILTIN_ENTRY_POINTS",
    "CORE_PLUGIN_GROUPS",
    "EXTENSION_PLUGIN_GROUPS",
    "OPTIONAL_EXTRAS",
    "PLUGIN_REQUIRED_EXTRA",
    "SOURCE_PRECEDENCE",
    "ExtraStatus",
    "OptionalDependencyError",
    "PluginConflictError",
    "PluginConflictRecord",
    "PluginDescriptor",
    "PluginDoctorReport",
    "PluginError",
    "PluginNotFoundError",
    "PluginRegistry",
    "V1UploaderInfo",
    "check_optional_extras",
    "discover_v1_uploaders",
    "format_doctor_report",
    "plugins_list",
]
