# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""`CloudBatchCompiler` — structured JSON job specification for Cloud Batch (ADR-09)."""

from __future__ import annotations

import json
import shlex
from typing import Any

from ramble.execution.compilers.base import (
    CompiledArtifact,
    coerce_plan,
    quote_command,
    render_env_op_posix,
    render_rank_wrapper_chain_bash,
    sanitize_k8s_name,
)
from ramble.execution.plan import ExecutionPlan
from ramble.ir import ExecutionPlanIR


class CloudBatchCompiler:
    """Compiles an `ExecutionPlan` / `ExecutionPlanIR` to a Cloud Batch JSON job spec."""

    backend_name: str = "cloud_batch"
    supported_families: frozenset[str] = frozenset({"cloud_batch"})

    def compile(
        self,
        plan: ExecutionPlan | ExecutionPlanIR,
        **options: Any,
    ) -> CompiledArtifact:
        p = coerce_plan(plan)
        res = p.resources
        ol = p.outer_launcher
        sig = ol.signal_config

        job_id = sanitize_k8s_name(f"ramble-{p.run_id}-a{p.attempt}")
        runtime_pyz = str(options.get("runtime_pyz", "/opt/ramble/runtime/ramble-runtime.pyz"))

        # Build POSIX entrypoint wrapping allocation_setup, rank_wrappers, and guaranteed epilogue
        script_lines: list[str] = [
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            f"export RAMBLE_SCHEMA_VERSION={shlex.quote(p.schema_version)}",
            f"export RAMBLE_CAMPAIGN_ID={shlex.quote(p.campaign_id)}",
            f"export RAMBLE_RUN_ID={shlex.quote(p.run_id)}",
            f"export RAMBLE_ATTEMPT={shlex.quote(str(p.attempt))}",
            f"export RAMBLE_ENV_HASH={shlex.quote(p.env_hash)}",
            f"export RAMBLE_STATE_STORE_URI={shlex.quote(p.state_store_uri)}",
            f"export RAMBLE_RUNTIME_PYZ={shlex.quote(runtime_pyz)}",
            'RAMBLE_SIGNAL_CAUGHT=""',
            "__RAMBLE_EPILOGUE_RAN=0",
            "ramble_epilogue() {",
            '  local rc="${1:-$?}"',
            '  [[ "${__RAMBLE_EPILOGUE_RAN}" -eq 1 ]] && return 0',
            "  __RAMBLE_EPILOGUE_RAN=1",
            "  set +e",
        ]
        has_explicit_finished = any(s.step_id == "emit_attempt_finished" for s in p.epilogue)
        for step in p.epilogue:
            if step.step_id == "emit_attempt_finished":
                script_lines.append(
                    '  python3 "${RAMBLE_RUNTIME_PYZ}" emit-event '
                    '--state-uri "${RAMBLE_STATE_STORE_URI}" --event ATTEMPT_FINISHED '
                    '--exit-code "${rc}" --signal "${RAMBLE_SIGNAL_CAUGHT}" || true'
                )
            else:
                script_lines.append(f"  {quote_command(step.command)} || true")
        if not has_explicit_finished:
            script_lines.append(
                '  python3 "${RAMBLE_RUNTIME_PYZ}" emit-event '
                '--state-uri "${RAMBLE_STATE_STORE_URI}" --event ATTEMPT_FINISHED '
                '--exit-code "${rc}" --signal "${RAMBLE_SIGNAL_CAUGHT}" || true'
            )
        script_lines.extend(
            [
                "}",
                "trap 'RAMBLE_SIGNAL_CAUGHT=TERM; ramble_epilogue 143; exit 143' TERM INT",
                "trap 'ramble_epilogue \"$?\"' EXIT",
            ]
        )
        script_lines.extend(quote_command(step.command) for step in p.allocation_setup)
        script_lines.extend(render_env_op_posix(op) for op in ol.env if not op.sensitive)
        script_lines.extend(
            render_rank_wrapper_chain_bash(
                p.rank_wrappers,
                p.workload_cmd,
                rank_var_expr="${BATCH_TASK_INDEX:-0}",
                node_rank_var_expr="${BATCH_TASK_INDEX:-0}",
                local_rank_var_expr="0",
                exec_mode="exec",
            )
        )

        env_vars = {
            op.name: ("<REDACTED>" if op.sensitive else op.value)
            for op in ol.env
            if op.op != "unset"
        }
        runnable: dict[str, Any] = {
            "script": {"text": "\n".join(script_lines) + "\n"},
            "environment": {"variables": env_vars},
        }
        if ol.container is not None:
            runnable = {
                "container": {
                    "imageUri": ol.container.image,
                    "entrypoint": "/bin/bash",
                    "commands": ["-euo", "pipefail", "-c", "\n".join(script_lines) + "\n"],
                },
                "environment": {"variables": env_vars},
            }

        job_spec: dict[str, Any] = {
            "name": job_id,
            "labels": {
                "ramble_schema_version": p.schema_version.replace(".", "-"),
                "ramble_campaign_id": sanitize_k8s_name(p.campaign_id),
                "ramble_run_id": sanitize_k8s_name(p.run_id),
                "ramble_attempt": str(p.attempt),
            },
            "taskGroups": [
                {
                    "taskCount": res.nodes * res.tasks_per_node,
                    "parallelism": res.nodes,
                    "taskSpec": {
                        "runnables": [runnable],
                        "maxRunDuration": f"{res.walltime_sec}s",
                        "maxRetryCount": 0,
                        "computeResource": {
                            "cpuMilli": res.cpus_per_task * 1000,
                            "memoryMib": res.memory_mb or 4096,
                        },
                    },
                }
            ],
            "allocationPolicy": {
                "instances": [
                    {
                        "policy": {
                            "provisioningModel": "STANDARD",
                            "accelerators": (
                                [
                                    {
                                        "type": res.gpu_type or "nvidia-h100-80gb",
                                        "count": res.gpus_per_node,
                                    }
                                ]
                                if res.gpus_per_node > 0
                                else []
                            ),
                        }
                    }
                ],
                "excludedHosts": list(res.excluded_nodes),
            },
            "signalConfig": {
                "preWalltimeSignal": sig.pre_walltime_signal,
                "leadTimeSec": sig.lead_time_sec,
            },
        }

        content = json.dumps(job_spec, indent=2, sort_keys=True) + "\n"
        return CompiledArtifact(
            backend=self.backend_name,
            format="json",
            content=content,
            filename=f"{job_id}.cloudbatch.json",
            structured=job_spec,
        )
