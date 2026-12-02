# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Pass 5 WorkflowManagerBase (`wmkit`) + System/Platform (`syskit`/`platkit`) Lowering."""

from __future__ import annotations

import shlex
from collections.abc import Mapping
from typing import Any

from ramble.ir.enums import DispatchMode, LayerKind
from ramble.ir.models import (
    HardwareTopologyIR,
    LayerIR,
    MountSpecIR,
    OuterLauncherIR,
    ResourceRequestIR,
    SystemProfileIR,
)


def parse_walltime_sec(value: Any) -> int | None:
    """Parse walltime strings like '2h', '30m', '01:30:00', '1-02:00:00', or seconds int."""
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 1 else None
    if isinstance(value, float):
        return int(value) if value >= 1 else None
    text = str(value).strip().lower()
    if not text:
        return None
    if text.isdigit():
        secs = int(text)
        return secs if secs >= 1 else None
    # Suffix forms: 2h, 30m, 45s, 1d
    if text.endswith("d") and text[:-1].isdigit():
        return int(text[:-1]) * 86400
    if text.endswith("h") and text[:-1].isdigit():
        return int(text[:-1]) * 3600
    if text.endswith("m") and text[:-1].isdigit():
        return int(text[:-1]) * 60
    if text.endswith("s") and text[:-1].isdigit():
        return int(text[:-1])
    # Slurm/PBS formats: D-HH:MM:SS, HH:MM:SS, MM:SS
    days = 0
    if "-" in text:
        d_part, text = text.split("-", 1)
        if d_part.isdigit():
            days = int(d_part)
    parts = text.split(":")
    if all(p.isdigit() for p in parts):
        nums = [int(p) for p in parts]
        if len(nums) == 3:
            total = days * 86400 + nums[0] * 3600 + nums[1] * 60 + nums[2]
            return total if total >= 1 else None
        if len(nums) == 2:
            total = days * 86400 + nums[0] * 60 + nums[1]
            return total if total >= 1 else None
    return None


def _parse_mpi_binary(mpi_command: str | None) -> tuple[str | None, tuple[str, ...]]:
    if not mpi_command:
        return None, ()
    try:
        tokens = shlex.split(mpi_command)
    except ValueError:
        tokens = mpi_command.split()
    if not tokens:
        return None, ()
    return tokens[0], tuple(tokens[1:])


def _introspect_system_repo(name: str) -> dict[str, Any]:
    """Best-effort introspection of Ramble v1 `syskit`/`platkit` repository objects."""
    if not name:
        return {}
    try:
        import ramble.repository

        for obj_type in ("systems", "platforms"):
            try:
                inst = ramble.repository.get(name, object_type=obj_type)
                meta: dict[str, Any] = {
                    "source_ref": f"repo:{obj_type}/{name}",
                }
                if hasattr(inst, "object_variables"):
                    vars_map: dict[str, Any] = {}
                    for var_list in inst.object_variables.values():
                        for v in var_list:
                            if getattr(v, "default", None) is not None:
                                vars_map[v.name] = v.default
                    meta["variables"] = vars_map
                return meta
            except Exception:
                continue
    except Exception:
        pass
    return {}


def lower_system_and_launcher(
    *,
    workflow_manager: str | None,
    system_name: str | None = None,
    platform_name: str | None = None,
    variables: Mapping[str, Any] | None = None,
    resources: ResourceRequestIR | None = None,
    explicit_system_spec: Mapping[str, Any] | None = None,
) -> tuple[SystemProfileIR, OuterLauncherIR, tuple[LayerIR, ...]]:
    """Lower v1 `workflow_manager`, `syskit`/`platkit`, and variables to SystemProfileIR + Plan."""
    vars_map = dict(variables or {})
    res = resources or ResourceRequestIR()

    # If an explicit full SystemProfileIR dict was provided (e.g. from exported YAML), restore it!
    if isinstance(explicit_system_spec, Mapping) and "workflow_manager" in explicit_system_spec:
        spec_copy = dict(explicit_system_spec)
        spec_copy.setdefault("dispatch_mode", DispatchMode.DIRECT_PUSH.value)
        sys_prof = SystemProfileIR.from_dict(spec_copy)
        wm_raw = sys_prof.workflow_manager
        extra_layers: list[LayerIR] = []
        outer = _build_outer_launcher(wm_raw, vars_map, res, extra_layers)
        return sys_prof, outer, tuple(extra_layers)

    wm = (
        (workflow_manager or str(vars_map.get("workflow_manager", "")) or "user-managed")
        .strip()
        .lower()
    )
    sys_id = system_name or platform_name or f"default_{wm.replace('-', '_')}"
    repo_meta = _introspect_system_repo(system_name or platform_name or "")

    # Map v1 workflow_manager names to canonical backend IDs per RFC 001 Sec 4.7
    if wm in ("slurm", "slurm-intel-mpi", "pyxis", "slurm-pyxis"):
        canonical_wm = "slurm"
    elif wm in ("gke", "gke-mpi", "k8s", "k8s_kueue", "k8s_jobset"):
        canonical_wm = "k8s_kueue" if wm != "k8s_jobset" else "k8s_jobset"
    elif wm in ("google-batch", "google_batch"):
        canonical_wm = "google_batch"
    elif wm in ("pbs", "lsf", "flux"):
        canonical_wm = wm
    elif wm in ("user-managed", "local", "none", ""):
        canonical_wm = "local"
    else:
        canonical_wm = wm

    gpus = int(res.gpus_per_node)
    if gpus == 0 and vars_map.get("gpus_per_node") is not None:
        try:
            gpus = max(0, int(vars_map["gpus_per_node"]))
        except (TypeError, ValueError):
            gpus = 0

    cores: int | None = None
    if vars_map.get("cores_per_node") is not None:
        try:
            c_val = int(vars_map["cores_per_node"])
            if c_val >= 1:
                cores = c_val
        except (TypeError, ValueError):
            pass

    hardware = HardwareTopologyIR(
        arch=str(vars_map.get("arch", "x86_64")),
        os_family=str(vars_map.get("os_family", "linux")),
        cores_per_node=cores,
        gpu_model=str(vars_map["gpu_type"]) if vars_map.get("gpu_type") else res.gpu_type,
        gpus_per_node=gpus,
        interconnect=str(vars_map["interconnect"]) if vars_map.get("interconnect") else None,
    )

    sched_cfg: dict[str, Any] = {}
    partition = (
        res.partition_or_queue
        or vars_map.get("partition")
        or vars_map.get("slurm_partition")
        or vars_map.get("batch_partition")
    )
    if partition:
        sched_cfg["partition"] = str(partition)
    account = res.account_or_project or vars_map.get("account") or vars_map.get("slurm_account")
    if account:
        sched_cfg["account"] = str(account)
    if vars_map.get("batch_submit"):
        sched_cfg["batch_submit"] = str(vars_map["batch_submit"])
    if vars_map.get("machine_type"):
        sched_cfg["machine_type"] = str(vars_map["machine_type"])
    if vars_map.get("provisioning_model"):
        sched_cfg["provisioning_model"] = str(vars_map["provisioning_model"])

    sys_vars: dict[str, Any] = dict(repo_meta.get("variables", {}))
    if partition:
        sys_vars["partition"] = str(partition)
    if account:
        sys_vars["account"] = str(account)

    dispatch_mode = DispatchMode.DIRECT_PUSH
    if str(vars_map.get("dispatch_mode", "")).lower() == "pull_relay":
        dispatch_mode = DispatchMode.PULL_RELAY

    extra_layers_list: list[LayerIR] = []
    outer = _build_outer_launcher(wm, vars_map, res, extra_layers_list)

    system_profile = SystemProfileIR(
        name=sys_id,
        workflow_manager=canonical_wm,
        dispatch_mode=dispatch_mode,
        platform=platform_name,
        hardware=hardware,
        scheduler_config=sched_cfg,
        scratch_root=str(vars_map["scratch_root"]) if vars_map.get("scratch_root") else None,
        air_gapped=bool(vars_map.get("air_gapped", False)),
        variables=sys_vars,
        source_ref=repo_meta.get("source_ref"),
    )
    return system_profile, outer, tuple(extra_layers_list)


def _build_outer_launcher(
    wm: str,
    vars_map: Mapping[str, Any],
    res: ResourceRequestIR,
    extra_layers: list[LayerIR],
) -> OuterLauncherIR:
    directives: dict[str, Any] = {"nodes": res.nodes, "ntasks-per-node": res.ranks_per_node}
    if res.partition_or_queue or vars_map.get("partition") or vars_map.get("slurm_partition"):
        directives["partition"] = str(
            res.partition_or_queue or vars_map.get("partition") or vars_map.get("slurm_partition")
        )
    if res.walltime_sec is not None:
        directives["time"] = res.walltime_sec
    if res.account_or_project:
        directives["account"] = res.account_or_project

    container_image = (
        str(vars_map["container_image"])
        if vars_map.get("container_image")
        else (str(vars_map["container_uri"]) if vars_map.get("container_uri") else None)
    )
    mounts_list: list[MountSpecIR] = []
    raw_mounts = vars_map.get("container_mounts")
    if isinstance(raw_mounts, str) and raw_mounts.strip():
        for entry in raw_mounts.split(","):
            parts = entry.strip().split(":")
            if len(parts) >= 2 and parts[0] and parts[1]:
                mounts_list.append(
                    MountSpecIR(
                        source=parts[0],
                        target=parts[1],
                        read_only=(len(parts) >= 3 and "ro" in parts[2]),
                    )
                )

    mpi_bin, mpi_flags = _parse_mpi_binary(
        str(vars_map["mpi_command"]) if vars_map.get("mpi_command") else None
    )

    if wm in ("pyxis", "slurm-pyxis"):
        if container_image:
            extra_layers.append(
                LayerIR(
                    name="pyxis_container",
                    kind=LayerKind.CONTAINER,
                    namespace="container",
                    order_index=0,
                    spec={"image": container_image, "runtime": "pyxis"},
                    mounts=tuple(mounts_list),
                )
            )
        extra_layers.append(
            LayerIR(
                name="host_fabric",
                kind=LayerKind.HOST_FABRIC,
                namespace="host_fabric",
                order_index=1,
                spec={"runtime": "pyxis"},
            )
        )
        return OuterLauncherIR(
            backend="slurm",
            scheduler_directives=directives,
            launcher_binary=mpi_bin or "srun",
            launcher_flags=mpi_flags,
            container_image=container_image,
            container_runtime="pyxis",
            mounts=tuple(mounts_list),
        )

    if wm in ("slurm", "slurm-intel-mpi"):
        return OuterLauncherIR(
            backend="slurm",
            scheduler_directives=directives,
            launcher_binary=mpi_bin or "srun",
            launcher_flags=mpi_flags,
        )

    if wm == "pbs":
        return OuterLauncherIR(
            backend="pbs",
            scheduler_directives=directives,
            launcher_binary=mpi_bin or "mpiexec",
            launcher_flags=mpi_flags,
        )

    if wm == "lsf":
        return OuterLauncherIR(
            backend="lsf",
            scheduler_directives=directives,
            launcher_binary=mpi_bin or "jsrun",
            launcher_flags=mpi_flags,
        )

    if wm == "flux":
        return OuterLauncherIR(
            backend="flux",
            scheduler_directives=directives,
            launcher_binary=mpi_bin or "flux",
            launcher_flags=mpi_flags or ("run",),
        )

    if wm in ("gke", "gke-mpi", "k8s", "k8s_kueue", "k8s_jobset"):
        k8s_kind = "MPIJob" if wm == "gke-mpi" else "JobSet"
        return OuterLauncherIR(
            backend="k8s_kueue" if wm != "k8s_jobset" else "k8s_jobset",
            scheduler_directives=directives,
            launcher_binary=None,
            container_image=container_image,
            container_runtime="k8s_oci",
            mounts=tuple(mounts_list),
            k8s_kind=k8s_kind,
            k8s_local_queue=(
                str(vars_map["k8s_local_queue"]) if vars_map.get("k8s_local_queue") else None
            ),
        )

    if wm in ("google-batch", "google_batch"):
        gb_directives = dict(directives)
        if vars_map.get("machine_type"):
            gb_directives["machine_type"] = str(vars_map["machine_type"])
        if vars_map.get("provisioning_model"):
            gb_directives["provisioning_model"] = str(vars_map["provisioning_model"])
        return OuterLauncherIR(
            backend="google_batch",
            scheduler_directives=gb_directives,
            launcher_binary=mpi_bin,
            launcher_flags=mpi_flags,
            container_image=container_image,
        )

    # Local / user-managed
    local_directives: dict[str, Any] = {}
    if vars_map.get("batch_submit"):
        local_directives["batch_submit"] = str(vars_map["batch_submit"])
    return OuterLauncherIR(
        backend="local",
        scheduler_directives=local_directives,
        launcher_binary=mpi_bin,
        launcher_flags=mpi_flags,
    )
