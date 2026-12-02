# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""`KubernetesCompiler` (`JobSet`, `PyTorchJob`, `MPIJob` + Kueue + native sidecars) (ADR-09)."""

from __future__ import annotations

import shlex
from collections.abc import Sequence
from typing import Any, Literal

from ramble.env.types import EnvVarOp
from ramble.execution.compilers.base import (
    CompiledArtifact,
    coerce_plan,
    quote_command,
    render_rank_wrapper_chain_bash,
    render_yaml,
    sanitize_k8s_name,
)
from ramble.execution.plan import ExecutionPlan, NodeSidecarSpec
from ramble.ir import ExecutionPlanIR

K8sTargetKind = Literal["JobSet", "PyTorchJob", "MPIJob"]


def build_advisory_node_patch(
    nodes: Sequence[str],
    *,
    fault_class: str,
    xid_code: int | None = None,
    ttl_sec: int = 3600,
    apply_taint: bool = False,
) -> list[dict[str, Any]]:
    """Build opt-in K8s advisory node annotation/taint patches (never applied by default)."""
    fault_val = f"{fault_class}:{xid_code}" if xid_code is not None else fault_class
    patches: list[dict[str, Any]] = []
    for node in sorted(set(nodes)):
        patch: dict[str, Any] = {
            "apiVersion": "v1",
            "kind": "Node",
            "metadata": {
                "name": node,
                "annotations": {
                    "ramble.hpsf.io/suspect-fault": fault_val,
                    "ramble.hpsf.io/suspect-ttl-sec": str(ttl_sec),
                },
            },
        }
        if apply_taint:
            patch["spec"] = {
                "taints": [
                    {
                        "key": "ramble.hpsf.io/hw-fault",
                        "value": fault_val,
                        "effect": "NoSchedule",
                    }
                ]
            }
        patches.append(patch)
    return patches


def _env_op_to_k8s(op: EnvVarOp, *, secret_name: str) -> dict[str, Any] | None:
    if op.op == "unset":
        return None
    if op.sensitive:
        return {
            "name": op.name,
            "valueFrom": {
                "secretKeyRef": {
                    "name": secret_name,
                    "key": op.name,
                }
            },
        }
    return {"name": op.name, "value": op.value}


def _build_readiness_probe_k8s(sidecar: NodeSidecarSpec) -> dict[str, Any] | None:
    probe = sidecar.readiness_probe
    if probe.kind == "tcp":
        port: int = sidecar.ports[0] if sidecar.ports else int(probe.target.rsplit(":", 1)[-1])
        return {
            "tcpSocket": {"port": port},
            "initialDelaySeconds": probe.initial_delay_sec,
            "periodSeconds": probe.period_sec,
        }
    if probe.kind == "http":
        # Parse http://host:port/path
        rest = probe.target.split("://", 1)[-1]
        host_port, _, path = rest.partition("/")
        port_num = int(host_port.rsplit(":", 1)[-1]) if ":" in host_port else 80
        return {
            "httpGet": {"path": f"/{path}", "port": port_num},
            "initialDelaySeconds": probe.initial_delay_sec,
            "periodSeconds": probe.period_sec,
        }
    if probe.kind == "file_exists":
        return {
            "exec": {"command": ["/bin/sh", "-c", f"test -e {shlex.quote(probe.target)}"]},
            "initialDelaySeconds": probe.initial_delay_sec,
            "periodSeconds": probe.period_sec,
        }
    if probe.kind == "command" and probe.target:
        return {
            "exec": {"command": ["/bin/sh", "-c", probe.target]},
            "initialDelaySeconds": probe.initial_delay_sec,
            "periodSeconds": probe.period_sec,
        }
    return None


class KubernetesCompiler:
    """Compiles `ExecutionPlan` / `ExecutionPlanIR` to `JobSet`, `PyTorchJob`, or `MPIJob`."""

    backend_name: str = "k8s"
    supported_families: frozenset[str] = frozenset({"k8s_jobset", "k8s_pytorchjob", "k8s_mpijob"})

    def __init__(self, *, default_kind: K8sTargetKind | None = None) -> None:
        self._default_kind = default_kind

    def _resolve_target_kind(
        self, plan: ExecutionPlan, explicit_kind: str | None = None
    ) -> K8sTargetKind:
        if explicit_kind in ("JobSet", "PyTorchJob", "MPIJob"):
            return explicit_kind  # type: ignore[return-value]
        if self._default_kind is not None:
            return self._default_kind
        mapping: dict[str, K8sTargetKind] = {
            "k8s_jobset": "JobSet",
            "k8s_pytorchjob": "PyTorchJob",
            "k8s_mpijob": "MPIJob",
        }
        return mapping.get(plan.outer_launcher.backend_family, "JobSet")

    def _build_common_env(
        self,
        plan: ExecutionPlan,
        *,
        job_name: str,
        target_kind: K8sTargetKind,
        secret_name: str,
    ) -> list[dict[str, Any]]:
        if target_kind == "JobSet":
            master_addr = f"{job_name}-workers-0-0.{job_name}"
        elif target_kind == "PyTorchJob":
            master_addr = f"{job_name}-master-0"
        else:
            master_addr = f"{job_name}-launcher"

        env_list: list[dict[str, Any]] = [
            {"name": "RAMBLE_SCHEMA_VERSION", "value": plan.schema_version},
            {"name": "RAMBLE_CAMPAIGN_ID", "value": plan.campaign_id},
            {"name": "RAMBLE_RUN_ID", "value": plan.run_id},
            {"name": "RAMBLE_ATTEMPT", "value": str(plan.attempt)},
            {"name": "RAMBLE_ENV_HASH", "value": plan.env_hash},
            {"name": "RAMBLE_STATE_STORE_URI", "value": plan.state_store_uri},
            {"name": "RAMBLE_CHECKPOINT_DIR", "value": f"/checkpoints/{plan.run_id}"},
            {"name": "RAMBLE_SIGNAL_FILE", "value": "/ramble_scratch/ramble.signal"},
            {
                "name": "RAMBLE_SIGNAL_LEAD_TIME_SEC",
                "value": str(plan.outer_launcher.signal_config.lead_time_sec),
            },
            {"name": "RAMBLE_MASTER_ADDR", "value": master_addr},
            {"name": "POD_NAME", "valueFrom": {"fieldRef": {"fieldPath": "metadata.name"}}},
            {"name": "NODE_NAME", "valueFrom": {"fieldRef": {"fieldPath": "spec.nodeName"}}},
        ]
        seen = {item["name"] for item in env_list}
        for op in plan.outer_launcher.env:
            rendered = _env_op_to_k8s(op, secret_name=secret_name)
            if rendered is not None and rendered["name"] not in seen:
                seen.add(rendered["name"])
                env_list.append(rendered)
        return env_list

    def _build_volumes_and_mounts(
        self,
        plan: ExecutionPlan,
        *,
        checkpoints_pvc: str,
        runtime_configmap: str,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        volumes: list[dict[str, Any]] = [
            {"name": "ramble-scratch", "emptyDir": {}},
            {"name": "checkpoints", "persistentVolumeClaim": {"claimName": checkpoints_pvc}},
            {"name": "ramble-runtime", "configMap": {"name": runtime_configmap}},
        ]
        volume_mounts: list[dict[str, Any]] = [
            {"name": "ramble-scratch", "mountPath": "/ramble_scratch"},
            {"name": "checkpoints", "mountPath": "/checkpoints"},
            {"name": "ramble-runtime", "mountPath": "/opt/ramble/runtime", "readOnly": True},
        ]

        if plan.resources.tmpfs_shm_mb:
            volumes.append(
                {
                    "name": "dshm",
                    "emptyDir": {
                        "medium": "Memory",
                        "sizeLimit": f"{plan.resources.tmpfs_shm_mb}Mi",
                    },
                }
            )
            volume_mounts.append({"name": "dshm", "mountPath": "/dev/shm"})

        seen_targets = {m["mountPath"] for m in volume_mounts}
        if plan.outer_launcher.container is not None:
            for idx, m in enumerate(plan.outer_launcher.container.mounts):
                if m.stage not in ("runtime", "both") or m.target in seen_targets:
                    continue
                seen_targets.add(m.target)
                vol_name = sanitize_k8s_name(f"mnt-{idx}-{m.owner_layer or 'vol'}")
                if m.kind == "tmpfs":
                    ed: dict[str, Any] = {"medium": "Memory"}
                    if m.size_limit_mb:
                        ed["sizeLimit"] = f"{m.size_limit_mb}Mi"
                    volumes.append({"name": vol_name, "emptyDir": ed})
                elif m.kind == "pvc":
                    volumes.append(
                        {
                            "name": vol_name,
                            "persistentVolumeClaim": {
                                "claimName": m.source,
                                "readOnly": m.mode == "ro",
                            },
                        }
                    )
                else:
                    volumes.append(
                        {
                            "name": vol_name,
                            "hostPath": {"path": m.source},
                        }
                    )
                vm: dict[str, Any] = {"name": vol_name, "mountPath": m.target}
                if m.mode == "ro":
                    vm["readOnly"] = True
                volume_mounts.append(vm)

        return volumes, volume_mounts

    def _build_init_and_sidecar_containers(
        self,
        plan: ExecutionPlan,
        *,
        common_env: list[dict[str, Any]],
        volume_mounts: list[dict[str, Any]],
        runtime_image: str,
        target_kind: K8sTargetKind,
    ) -> list[dict[str, Any]]:
        init_containers: list[dict[str, Any]] = []

        # Scope 1: POSIX allocation_setup initContainer(s)
        rank_idx_var = "JOB_COMPLETION_INDEX" if target_kind == "JobSet" else "RANK"
        setup_script_lines: list[str] = [
            "mkdir -p /ramble_scratch/work /ramble_scratch/ring",
        ]
        for step in plan.allocation_setup:
            setup_script_lines.append(f"# Setup [{step.priority}]: {step.step_id}")
            if step.run_on == "head_node":
                setup_script_lines.append(f'if [ "${{{rank_idx_var}:-0}}" = "0" ]; then')
                setup_script_lines.append(f"  {quote_command(step.command)}")
                setup_script_lines.append("fi")
            else:
                setup_script_lines.append(quote_command(step.command))

        runtime_pyz = "/opt/ramble/runtime/ramble-runtime.pyz"
        setup_script_lines.extend(
            [
                (
                    f'CKPT="$(python3 {runtime_pyz} resolve-checkpoint '
                    '--checkpoint-dir "$RAMBLE_CHECKPOINT_DIR")"'
                ),
                'printf "%s" "$CKPT" > /ramble_scratch/latest_checkpoint.txt',
                f'if [ "${{{rank_idx_var}:-0}}" = "0" ]; then',
                f"  python3 {runtime_pyz} emit-event \\",
                '    --state-uri "$RAMBLE_STATE_STORE_URI" \\',
                "    --event RUN_STARTED \\",
                '    --scheduler-job-id "${POD_NAME}" \\',
                '    --nodes "${NODE_NAME}"',
                "fi",
            ]
        )

        setup_image = (
            plan.allocation_setup[0].k8s_image
            if plan.allocation_setup and plan.allocation_setup[0].k8s_image
            else runtime_image
        )
        init_containers.append(
            {
                "name": "allocation-setup",
                "image": setup_image,
                "command": ["/bin/sh", "-eu", "-c"],
                "args": ["\n".join(setup_script_lines) + "\n"],
                "env": common_env,
                "volumeMounts": volume_mounts,
            }
        )

        # Scope 2: Native K8s Sidecar Containers (initContainers with restartPolicy: Always)
        for sc in plan.node_sidecars:
            sc_entry: dict[str, Any] = {
                "name": sanitize_k8s_name(f"sidecar-{sc.sidecar_id}"),
                "image": sc.image or runtime_image,
                "restartPolicy": "Always",
                "command": list(sc.command.argv),
                "resources": {
                    "requests": {
                        "cpu": f"{sc.cpu_millicores}m",
                        "memory": f"{sc.memory_mb}Mi",
                    },
                    "limits": {
                        "cpu": str(max(1, (sc.cpu_millicores * 2 + 999) // 1000)),
                        "memory": f"{sc.memory_mb * 2}Mi",
                    },
                },
                "volumeMounts": [
                    {"name": "ramble-scratch", "mountPath": "/ramble_scratch"},
                ],
            }
            if sc.ports:
                sc_entry["ports"] = [{"containerPort": p, "name": f"p{p}"} for p in sc.ports]
            probe_dict = _build_readiness_probe_k8s(sc)
            if probe_dict is not None:
                sc_entry["readinessProbe"] = probe_dict
            if sc.privileged or sc.capabilities:
                sec_ctx: dict[str, Any] = {}
                if sc.privileged:
                    sec_ctx["privileged"] = True
                if sc.capabilities:
                    sec_ctx["capabilities"] = {"add": list(sc.capabilities)}
                sc_entry["securityContext"] = sec_ctx
            init_containers.append(sc_entry)

        return init_containers

    def _build_workload_container(
        self,
        plan: ExecutionPlan,
        *,
        common_env: list[dict[str, Any]],
        volume_mounts: list[dict[str, Any]],
        target_kind: K8sTargetKind,
        spool_uri: str,
    ) -> dict[str, Any]:
        res = plan.resources
        ol = plan.outer_launcher
        sig = ol.signal_config

        workload_image = (
            ol.container.image
            if ol.container is not None
            else "ghcr.io/ramble-project/ramble-runtime:2.0.0-py311"
        )
        workdir = ol.container.workdir if ol.container is not None else "/workspace"

        prestop_wait = max(10, sig.lead_time_sec - sig.epilogue_reserve_sec - 15)
        prestop_deadline_offset = max(5, sig.lead_time_sec - sig.epilogue_reserve_sec)
        prestop_script = "\n".join(
            [
                f'DEADLINE="$(( $(date +%s) + {prestop_deadline_offset} ))"',
                "printf 'TERM:%s\\n' \"$DEADLINE\" > /ramble_scratch/ramble.signal",
                "if [ -f /ramble_scratch/workload.pid ]; then",
                (
                    f"  kill -{sig.app_forward_signal} "
                    '"$(cat /ramble_scratch/workload.pid)" 2>/dev/null || true'
                ),
                "  i=0",
                (
                    "  while [ ! -f /ramble_scratch/epilogue.done ] && "
                    f'[ "$i" -lt {prestop_wait} ]; do'
                ),
                "    sleep 1; i=$((i+1))",
                "  done",
                "fi",
            ]
        )

        rank_expr = "${JOB_COMPLETION_INDEX:-0}" if target_kind == "JobSet" else "${RANK:-0}"
        runtime_pyz = "/opt/ramble/runtime/ramble-runtime.pyz"
        epilogue_lines: list[str] = [
            f'export RAMBLE_NODE_RANK="{rank_expr}"',
            f'export RAMBLE_RANK="{rank_expr}"',
            (
                "export RAMBLE_LATEST_CHECKPOINT="
                '"$(cat /ramble_scratch/latest_checkpoint.txt 2>/dev/null || true)"'
            ),
            (
                "export RAMBLE_IS_RESUME="
                '"$([[ -n "$RAMBLE_LATEST_CHECKPOINT" ]] && echo 1 || echo 0)"'
            ),
            "",
            "# Scope 5b: Guaranteed Epilogue on normal exit, crash, or preemption signal",
            "__EPILOGUE_RAN=0",
            "ramble_epilogue() {",
            '  local rc="${1:-$?}"',
            '  [[ "$__EPILOGUE_RAN" -eq 1 ]] && return 0',
            "  __EPILOGUE_RAN=1",
            "  set +e",
        ]

        has_flush = any(s.step_id == "flush_telemetry" for s in plan.epilogue)
        has_register = any(s.step_id == "register_artifacts" for s in plan.epilogue)
        has_finished = any(s.step_id == "emit_attempt_finished" for s in plan.epilogue)

        if not has_flush:
            epilogue_lines.extend(
                [
                    f"  python3 {runtime_pyz} flush-telemetry \\",
                    "    --ring-dir /ramble_scratch/ring \\",
                    f'    --dest "{spool_uri}/${{RAMBLE_CAMPAIGN_ID}}" || true',
                ]
            )

        for step in plan.epilogue:
            epilogue_lines.append(
                f"  # Epilogue [{step.priority}] ({step.run_on}): {step.step_id}"
            )
            if step.step_id == "emit_attempt_finished":
                epilogue_lines.extend(
                    [
                        '  if [[ "${RAMBLE_NODE_RANK}" -eq 0 ]]; then',
                        '    local sig=""',
                        (
                            '    [[ -f "${RAMBLE_SIGNAL_FILE}" ]] && '
                            'sig="$(cut -d: -f1 "${RAMBLE_SIGNAL_FILE}")"'
                        ),
                        f"    python3 {runtime_pyz} emit-event \\",
                        '      --state-uri "${RAMBLE_STATE_STORE_URI}" \\',
                        "      --event ATTEMPT_FINISHED \\",
                        '      --exit-code "$rc" --signal "$sig" \\',
                        '      --scheduler-job-id "${POD_NAME}" --nodes "${NODE_NAME}" || true',
                        "  fi",
                    ]
                )
            elif step.run_on == "head_node":
                epilogue_lines.extend(
                    [
                        '  if [[ "${RAMBLE_NODE_RANK}" -eq 0 ]]; then',
                        f"    {quote_command(step.command)} || true",
                        "  fi",
                    ]
                )
            else:
                epilogue_lines.append(f"  {quote_command(step.command)} || true")

        if not has_register:
            epilogue_lines.extend(
                [
                    '  if [[ "${RAMBLE_NODE_RANK}" -eq 0 ]]; then',
                    f"    python3 {runtime_pyz} register-artifacts \\",
                    '      --checkpoint-dir "${RAMBLE_CHECKPOINT_DIR}" \\',
                    '      --state-uri "${RAMBLE_STATE_STORE_URI}" || true',
                    "  fi",
                ]
            )
        if not has_finished:
            epilogue_lines.extend(
                [
                    '  if [[ "${RAMBLE_NODE_RANK}" -eq 0 ]]; then',
                    '    local sig=""',
                    (
                        '    [[ -f "${RAMBLE_SIGNAL_FILE}" ]] && '
                        'sig="$(cut -d: -f1 "${RAMBLE_SIGNAL_FILE}")"'
                    ),
                    f"    python3 {runtime_pyz} emit-event \\",
                    '      --state-uri "${RAMBLE_STATE_STORE_URI}" \\',
                    "      --event ATTEMPT_FINISHED \\",
                    '      --exit-code "$rc" --signal "$sig" \\',
                    '      --scheduler-job-id "${POD_NAME}" --nodes "${NODE_NAME}" || true',
                    "  fi",
                ]
            )

        epilogue_lines.extend(
            [
                "  touch /ramble_scratch/epilogue.done",
                "}",
                "trap 'ramble_epilogue \"$?\"' EXIT",
                "",
            ]
        )

        rank_chain = render_rank_wrapper_chain_bash(
            plan.rank_wrappers,
            plan.workload_cmd,
            rank_var_expr=rank_expr,
            node_rank_var_expr=rank_expr,
            local_rank_var_expr="0",
            exec_mode="background_wait",
            pid_file="/ramble_scratch/workload.pid",
        )
        epilogue_lines.extend(rank_chain)
        epilogue_lines.extend(
            [
                'ramble_epilogue "${RC:-0}"',
                'exit "${RC:-0}"',
            ]
        )

        # Resource limits
        sidecar_cpus = sum(sc.cpu_millicores for sc in plan.node_sidecars) // 1000
        workload_cpu = max(1, res.cpus_per_task - sidecar_cpus)
        limits: dict[str, str] = {"cpu": str(workload_cpu)}
        if res.memory_mb:
            sidecar_mem = sum(sc.memory_mb for sc in plan.node_sidecars)
            avail_mb = max(512, res.memory_mb - sidecar_mem)
            limits["memory"] = f"{avail_mb}Mi"
        if res.gpus_per_node > 0:
            limits["nvidia.com/gpu"] = str(res.gpus_per_node)
        for rk, rv in sorted(ol.k8s_extended_resources.items()):
            limits[rk] = str(rv)

        return {
            "name": "workload",
            "image": workload_image,
            "workingDir": workdir,
            "resources": {"limits": limits},
            "env": common_env,
            "lifecycle": {
                "preStop": {
                    "exec": {
                        "command": ["/bin/sh", "-c", prestop_script + "\n"],
                    }
                }
            },
            "command": ["/bin/bash", "-euo", "pipefail", "-c"],
            "args": ["\n".join(epilogue_lines) + "\n"],
            "volumeMounts": volume_mounts,
        }

    def _build_pod_spec(
        self,
        plan: ExecutionPlan,
        *,
        job_name: str,
        target_kind: K8sTargetKind,
        runtime_image: str,
        checkpoints_pvc: str,
        runtime_configmap: str,
        secret_name: str,
        spool_uri: str,
        include_sidecars: bool = True,
    ) -> dict[str, Any]:
        common_env = self._build_common_env(
            plan,
            job_name=job_name,
            target_kind=target_kind,
            secret_name=secret_name,
        )
        volumes, volume_mounts = self._build_volumes_and_mounts(
            plan,
            checkpoints_pvc=checkpoints_pvc,
            runtime_configmap=runtime_configmap,
        )
        init_containers = self._build_init_and_sidecar_containers(
            plan,
            common_env=common_env,
            volume_mounts=volume_mounts,
            runtime_image=runtime_image,
            target_kind=target_kind,
        )
        if not include_sidecars:
            init_containers = [c for c in init_containers if c.get("restartPolicy") != "Always"]

        workload_container = self._build_workload_container(
            plan,
            common_env=common_env,
            volume_mounts=volume_mounts,
            target_kind=target_kind,
            spool_uri=spool_uri,
        )

        pod_spec: dict[str, Any] = {
            "restartPolicy": "Never",
            "terminationGracePeriodSeconds": plan.outer_launcher.signal_config.lead_time_sec,
            "initContainers": init_containers,
            "containers": [workload_container],
            "volumes": volumes,
        }
        if plan.outer_launcher.gang_scheduling.priority_class:
            pod_spec["priorityClassName"] = plan.outer_launcher.gang_scheduling.priority_class

        if plan.resources.excluded_nodes:
            pod_spec["affinity"] = {
                "nodeAffinity": {
                    "requiredDuringSchedulingIgnoredDuringExecution": {
                        "nodeSelectorTerms": [
                            {
                                "matchExpressions": [
                                    {
                                        "key": "kubernetes.io/hostname",
                                        "operator": "NotIn",
                                        "values": sorted(set(plan.resources.excluded_nodes)),
                                    }
                                ]
                            }
                        ]
                    }
                }
            }

        return pod_spec

    def compile(
        self,
        plan: ExecutionPlan | ExecutionPlanIR,
        **options: Any,
    ) -> CompiledArtifact:
        p = coerce_plan(plan)
        target_kind = self._resolve_target_kind(p, options.get("target_kind"))
        namespace = str(options.get("namespace", "ml-experiments"))
        runtime_image = str(
            options.get("runtime_image", "ghcr.io/ramble-project/ramble-runtime:2.0.0-py311")
        )
        checkpoints_pvc = str(options.get("checkpoints_pvc", "ramble-checkpoints-pvc"))
        runtime_configmap = str(options.get("runtime_configmap", "ramble-runtime-pyz-2-0-0"))
        secret_name = str(options.get("secret_name", "ramble-secrets"))
        spool_uri = str(options.get("spool_uri", "gs://ramble/lakehouse/spool/jsonl"))
        advisory_taint = bool(options.get("k8s_advisory_node_taint", False))
        fault_class = str(options.get("advisory_fault_class", "HW_FAULT"))

        job_name = sanitize_k8s_name(f"ramble-{p.run_id}-a{p.attempt}")
        gang = p.outer_launcher.gang_scheduling
        labels: dict[str, str] = {
            "ramble.hpsf.io/schema-version": p.schema_version,
            "ramble.hpsf.io/campaign-id": p.campaign_id,
            "ramble.hpsf.io/run-id": p.run_id,
            "ramble.hpsf.io/attempt": str(p.attempt),
        }
        if gang.kueue_local_queue:
            labels["kueue.x-k8s.io/queue-name"] = gang.kueue_local_queue

        annotations: dict[str, str] = {
            "ramble.hpsf.io/env-hash": p.env_hash,
            **dict(p.provenance_annotations),
        }
        pod_labels = {
            "ramble.hpsf.io/run-id": p.run_id,
            "ramble.hpsf.io/attempt": str(p.attempt),
        }

        pod_spec = self._build_pod_spec(
            p,
            job_name=job_name,
            target_kind=target_kind,
            runtime_image=runtime_image,
            checkpoints_pvc=checkpoints_pvc,
            runtime_configmap=runtime_configmap,
            secret_name=secret_name,
            spool_uri=spool_uri,
        )

        if target_kind == "JobSet":
            manifest: dict[str, Any] = {
                "apiVersion": "jobset.x-k8s.io/v1alpha2",
                "kind": "JobSet",
                "metadata": {
                    "name": job_name,
                    "namespace": namespace,
                    "labels": labels,
                    "annotations": annotations,
                },
                "spec": {
                    "suspend": bool(gang.kueue_local_queue and gang.suspend_until_admitted),
                    "failurePolicy": {"maxRestarts": 0},
                    "network": {"enableDNSHostnames": True},
                    "replicatedJobs": [
                        {
                            "name": "workers",
                            "replicas": 1,
                            "template": {
                                "spec": {
                                    "parallelism": p.resources.nodes,
                                    "completions": p.resources.nodes,
                                    "completionMode": "Indexed",
                                    "backoffLimit": 0,
                                    "activeDeadlineSeconds": p.resources.walltime_sec,
                                    "template": {
                                        "metadata": {"labels": pod_labels},
                                        "spec": pod_spec,
                                    },
                                }
                            },
                        }
                    ],
                },
            }
            backend_id = "k8s_jobset"
        elif target_kind == "PyTorchJob":
            worker_replicas = max(0, p.resources.nodes - 1)
            replica_specs: dict[str, Any] = {
                "Master": {
                    "replicas": 1,
                    "restartPolicy": "Never",
                    "template": {
                        "metadata": {"labels": pod_labels},
                        "spec": pod_spec,
                    },
                }
            }
            if worker_replicas > 0:
                replica_specs["Worker"] = {
                    "replicas": worker_replicas,
                    "restartPolicy": "Never",
                    "template": {
                        "metadata": {"labels": pod_labels},
                        "spec": pod_spec,
                    },
                }
            manifest = {
                "apiVersion": "kubeflow.org/v1",
                "kind": "PyTorchJob",
                "metadata": {
                    "name": job_name,
                    "namespace": namespace,
                    "labels": labels,
                    "annotations": annotations,
                },
                "spec": {
                    "runPolicy": {
                        "suspend": bool(gang.kueue_local_queue and gang.suspend_until_admitted),
                        "activeDeadlineSeconds": p.resources.walltime_sec,
                        "backoffLimit": 0,
                    },
                    "pytorchReplicaSpecs": replica_specs,
                },
            }
            backend_id = "k8s_pytorchjob"
        else:
            launcher_pod_spec = self._build_pod_spec(
                p,
                job_name=job_name,
                target_kind=target_kind,
                runtime_image=runtime_image,
                checkpoints_pvc=checkpoints_pvc,
                runtime_configmap=runtime_configmap,
                secret_name=secret_name,
                spool_uri=spool_uri,
                include_sidecars=False,
            )
            manifest = {
                "apiVersion": "kubeflow.org/v2beta1",
                "kind": "MPIJob",
                "metadata": {
                    "name": job_name,
                    "namespace": namespace,
                    "labels": labels,
                    "annotations": annotations,
                },
                "spec": {
                    "slotsPerWorker": p.resources.tasks_per_node,
                    "runPolicy": {
                        "suspend": bool(gang.kueue_local_queue and gang.suspend_until_admitted),
                        "activeDeadlineSeconds": p.resources.walltime_sec,
                        "backoffLimit": 0,
                    },
                    "mpiReplicaSpecs": {
                        "Launcher": {
                            "replicas": 1,
                            "template": {
                                "metadata": {"labels": pod_labels},
                                "spec": launcher_pod_spec,
                            },
                        },
                        "Worker": {
                            "replicas": p.resources.nodes,
                            "template": {
                                "metadata": {"labels": pod_labels},
                                "spec": pod_spec,
                            },
                        },
                    },
                },
            }
            backend_id = "k8s_mpijob"

        extra_files: dict[str, str] = {}
        if advisory_taint and p.resources.excluded_nodes:
            patches = build_advisory_node_patch(
                p.resources.excluded_nodes,
                fault_class=fault_class,
                apply_taint=True,
            )
            extra_files["advisory_node_patches.yaml"] = "\n---\n".join(
                render_yaml(patch) for patch in patches
            )

        yaml_text = render_yaml(manifest) + "\n"
        return CompiledArtifact(
            backend=backend_id,
            format="yaml",
            content=yaml_text,
            filename=f"{job_name}.{target_kind.lower()}.yaml",
            structured=manifest,
            extra_files=extra_files,
        )


class KubernetesJobSetCompiler(KubernetesCompiler):
    """Kubernetes `JobSet` + Kueue compiler."""

    backend_name: str = "k8s_jobset"
    supported_families: frozenset[str] = frozenset({"k8s_jobset"})

    def __init__(self) -> None:
        super().__init__(default_kind="JobSet")


class KubernetesPyTorchJobCompiler(KubernetesCompiler):
    """Kubeflow `PyTorchJob` + Kueue compiler."""

    backend_name: str = "k8s_pytorchjob"
    supported_families: frozenset[str] = frozenset({"k8s_pytorchjob"})

    def __init__(self) -> None:
        super().__init__(default_kind="PyTorchJob")


class KubernetesMPIJobCompiler(KubernetesCompiler):
    """Kubeflow `MPIJob` + Kueue compiler."""

    backend_name: str = "k8s_mpijob"
    supported_families: frozenset[str] = frozenset({"k8s_mpijob"})

    def __init__(self) -> None:
        super().__init__(default_kind="MPIJob")
