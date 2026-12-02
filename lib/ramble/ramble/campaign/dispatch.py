# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Direct Push dispatchers for Local, Slurm, Kubernetes/Kueue, and Cloud Batch (ADR-05)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import signal as py_signal
import subprocess
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from ramble.campaign.graph import Frontier
from ramble.ir import ExecutionPlanIR, FaultClass


@runtime_checkable
class PushDispatcher(Protocol):
    """Direct Push frontier dispatcher protocol (RFC 004 Section 3.3)."""

    dispatcher_name: str

    def dispatch(
        self,
        frontier: Frontier,
        plans: Mapping[str, ExecutionPlanIR],
    ) -> dict[str, str]:
        """Submit frontier; return `{run_id: scheduler_job_id}`. Idempotent via idempotency_key."""
        ...

    def cancel(
        self,
        scheduler_job_ids: Sequence[str],
        *,
        graceful: bool = True,
        signal: str = "USR1",
    ) -> None:
        """Cancel or signal running scheduler job IDs."""

    def poll_statuses(self, scheduler_job_ids: Sequence[str]) -> dict[str, str]:
        """Fallback reconciliation when a node dies silently before writing epilogue events."""


def format_ramble_job_comment(campaign_id: str, run_id: str, attempt: int) -> str:
    """Canonical job adoption tag shared by Slurm/PBS/Flux dispatchers and RelayWorker."""
    return f"ramble:{campaign_id}:{run_id}:{attempt}"


def parse_ramble_job_comment(comment: str) -> tuple[str, str, int] | None:
    """Parse `ramble:<campaign_id>:<run_id>:<attempt>` tag back into its components."""
    if not comment or not comment.startswith("ramble:"):
        return None
    rest = comment[len("ramble:") :]
    cid, sep1, tail = rest.partition(":")
    rid, sep2, att = tail.rpartition(":")
    if not sep1 or not sep2 or not cid or not rid or not att.isdigit():
        return None
    return (cid, rid, int(att))


def sanitize_k8s_name(campaign_id: str, run_id: str, attempt: int) -> str:
    """Deterministic DNS-1123 Kubernetes resource name with 6-char SHA-256 suffix."""
    raw = f"ramble-{campaign_id[:12]}-{run_id[:16]}-a{attempt}".lower()
    cleaned = re.sub(r"[^a-z0-9-]+", "-", raw).strip("-")
    suffix = hashlib.sha256(f"{campaign_id}:{run_id}:{attempt}".encode("utf-8")).hexdigest()[:6]
    max_prefix = 63 - 1 - len(suffix)
    prefix = cleaned[:max_prefix].rstrip("-")
    return f"{prefix}-{suffix}"


# ---------------------------------------------------------------------------
# 1. Local Push Dispatcher
# ---------------------------------------------------------------------------


@dataclass
class _LocalJobRecord:
    job_id: str
    run_id: str
    status: str = "QUEUED"
    process: subprocess.Popen[str] | None = None
    cancel_signals: list[str] | None = None


class LocalPushDispatcher:
    """Local POSIX dispatcher with idempotency tracking and optional execution callback."""

    dispatcher_name = "local"

    def __init__(
        self,
        *,
        runner: Callable[[Frontier, str, ExecutionPlanIR | None], str] | None = None,
        execute_subprocesses: bool = False,
    ) -> None:
        self._runner = runner
        self._execute_subprocesses = execute_subprocesses
        self._dispatched_by_key: dict[str, dict[str, str]] = {}
        self._jobs: dict[str, _LocalJobRecord] = {}
        self._seq = 0
        self.canceled_calls: list[tuple[tuple[str, ...], bool, str]] = []

    def dispatch(
        self,
        frontier: Frontier,
        plans: Mapping[str, ExecutionPlanIR],
    ) -> dict[str, str]:
        if frontier.idempotency_key in self._dispatched_by_key:
            return dict(self._dispatched_by_key[frontier.idempotency_key])

        job_ids: dict[str, str] = {}
        for rid in frontier.run_ids:
            plan = plans.get(rid)
            if self._runner is not None:
                jid = self._runner(frontier, rid, plan)
                self._jobs[jid] = _LocalJobRecord(
                    job_id=jid, run_id=rid, status="QUEUED", cancel_signals=[]
                )
            elif self._execute_subprocesses and plan is not None and plan.rank_wrappers:
                self._seq += 1
                jid = f"local-{frontier.frontier_seq}-{self._seq}"
                cmd = list(plan.rank_wrappers[-1].prefix_argv)
                env = dict(os.environ)
                env.update(plan.env_vars)
                proc = subprocess.Popen(
                    cmd,
                    cwd=plan.working_dir,
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                self._jobs[jid] = _LocalJobRecord(
                    job_id=jid, run_id=rid, status="RUNNING", process=proc, cancel_signals=[]
                )
            else:
                self._seq += 1
                jid = f"local-{frontier.frontier_seq}-{self._seq}"
                self._jobs[jid] = _LocalJobRecord(
                    job_id=jid, run_id=rid, status="QUEUED", cancel_signals=[]
                )
            job_ids[rid] = jid

        self._dispatched_by_key[frontier.idempotency_key] = dict(job_ids)
        return job_ids

    def cancel(
        self,
        scheduler_job_ids: Sequence[str],
        *,
        graceful: bool = True,
        signal: str = "USR1",
    ) -> None:
        self.canceled_calls.append((tuple(scheduler_job_ids), graceful, signal))
        sig_num = getattr(py_signal, f"SIG{signal.upper()}", py_signal.SIGTERM)
        for jid in scheduler_job_ids:
            rec = self._jobs.get(jid)
            if rec is None:
                continue
            if rec.cancel_signals is not None:
                rec.cancel_signals.append(signal if graceful else "KILL")
            if rec.process is not None and rec.process.poll() is None:
                try:
                    rec.process.send_signal(sig_num if graceful else py_signal.SIGKILL)
                except ProcessLookupError:
                    pass
            rec.status = "CANCELED"

    def poll_statuses(self, scheduler_job_ids: Sequence[str]) -> dict[str, str]:
        out: dict[str, str] = {}
        for jid in scheduler_job_ids:
            rec = self._jobs.get(jid)
            if rec is None:
                out[jid] = "UNKNOWN"
                continue
            if rec.process is not None:
                rc = rec.process.poll()
                if rc is None:
                    rec.status = "RUNNING"
                elif rc == 0:
                    rec.status = "COMPLETED"
                else:
                    rec.status = "FAILED"
            out[jid] = rec.status
        return out


# ---------------------------------------------------------------------------
# 2. Slurm Push Dispatcher (CLI `sbatch` / `slurmrestd` OpenAPI)
# ---------------------------------------------------------------------------


class SlurmPushDispatcher:
    """Slurm Direct Push dispatcher supporting `sbatch` CLI and `slurmrestd` HTTPS JWT."""

    dispatcher_name = "slurm"

    def __init__(
        self,
        *,
        rest_url: str | None = None,
        user_name: str | None = None,
        jwt_token: str | None = None,
        api_version: str = "v0.0.41",
        cmd_runner: Callable[[Sequence[str]], str] | None = None,
        http_sender: (
            Callable[[str, str, dict[str, str], dict[str, Any] | None], dict[str, Any]] | None
        ) = None,
    ) -> None:
        self.rest_url = rest_url.rstrip("/") if rest_url else None
        self.user_name = user_name
        self.jwt_token = jwt_token
        self.api_version = api_version
        self._cmd_runner = cmd_runner
        self._http_sender = http_sender
        self._dispatched_by_key: dict[str, dict[str, str]] = {}

    def _run_cmd(self, argv: Sequence[str]) -> str:
        if self._cmd_runner is not None:
            return self._cmd_runner(argv)
        res = subprocess.run(argv, check=True, capture_output=True, text=True)
        return res.stdout.strip()

    def _send_http(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        assert self.rest_url is not None
        url = f"{self.rest_url}{path}"
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.user_name:
            headers["X-SLURM-USER-NAME"] = self.user_name
        if self.jwt_token:
            headers["X-SLURM-USER-TOKEN"] = self.jwt_token
        if self._http_sender is not None:
            return self._http_sender(method, url, headers, body)
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw else {}

    def build_sbatch_command(
        self,
        frontier: Frontier,
        run_id: str,
        attempt: int,
        plan: ExecutionPlanIR | None,
        script_path: str,
    ) -> list[str]:
        comment = format_ramble_job_comment(frontier.campaign_id, run_id, attempt)
        cmd = ["sbatch", "--parsable", f"--comment={comment}"]
        if plan is not None and plan.outer_launcher.excluded_nodes:
            excluded = ",".join(sorted(set(plan.outer_launcher.excluded_nodes)))
            cmd.append(f"--exclude={excluded}")
        cmd.append(script_path)
        return cmd

    def dispatch(
        self,
        frontier: Frontier,
        plans: Mapping[str, ExecutionPlanIR],
    ) -> dict[str, str]:
        if frontier.idempotency_key in self._dispatched_by_key:
            return dict(self._dispatched_by_key[frontier.idempotency_key])

        job_ids: dict[str, str] = {}
        if self.rest_url is not None:
            for exp in frontier.experiments:
                rid = exp.run_id
                att = frontier.attempts.get(rid, 1)
                plan = plans.get(rid)
                comment = format_ramble_job_comment(frontier.campaign_id, rid, att)
                payload: dict[str, Any] = {
                    "script": f"#!/bin/bash\n# Ramble run {rid} attempt {att}\n",
                    "job": {
                        "name": f"ramble-{rid[:24]}-a{att}",
                        "comment": comment,
                        "nodes": str(exp.resources.nodes),
                        "tasks_per_node": exp.resources.ranks_per_node,
                        "current_working_directory": plan.working_dir if plan else ".",
                        "environment": [
                            f"RAMBLE_CAMPAIGN_ID={frontier.campaign_id}",
                            f"RAMBLE_RUN_ID={rid}",
                            f"RAMBLE_ATTEMPT={att}",
                        ],
                    },
                }
                if plan is not None and plan.outer_launcher.excluded_nodes:
                    payload["job"]["excluded_nodes"] = list(plan.outer_launcher.excluded_nodes)
                resp = self._send_http("POST", f"/slurm/{self.api_version}/job/submit", payload)
                jid = str(resp.get("job_id", f"slurm-rest-{rid}"))
                job_ids[rid] = jid
        else:
            for exp in frontier.experiments:
                rid = exp.run_id
                att = frontier.attempts.get(rid, 1)
                plan = plans.get(rid)
                script_path = (
                    os.path.join(plan.working_dir, "execute_experiment")
                    if plan is not None
                    else "execute_experiment"
                )
                cmd = self.build_sbatch_command(frontier, rid, att, plan, script_path)
                out = self._run_cmd(cmd)
                job_ids[rid] = out.split(";", 1)[0].strip()

        self._dispatched_by_key[frontier.idempotency_key] = dict(job_ids)
        return job_ids

    def cancel(
        self,
        scheduler_job_ids: Sequence[str],
        *,
        graceful: bool = True,
        signal: str = "USR1",
    ) -> None:
        if self.rest_url is not None:
            for jid in scheduler_job_ids:
                qs = f"?signal={signal}" if graceful else ""
                self._send_http("DELETE", f"/slurm/{self.api_version}/job/{jid}{qs}")
            return
        for jid in scheduler_job_ids:
            cmd = ["scancel"]
            if graceful:
                cmd.append(f"--signal={signal}")
            cmd.append(jid)
            self._run_cmd(cmd)

    def poll_statuses(self, scheduler_job_ids: Sequence[str]) -> dict[str, str]:
        if not scheduler_job_ids:
            return {}
        if self.rest_url is not None:
            out: dict[str, str] = {}
            for jid in scheduler_job_ids:
                resp = self._send_http("GET", f"/slurm/{self.api_version}/job/{jid}")
                jobs = resp.get("jobs", [])
                if jobs and isinstance(jobs, list):
                    state = jobs[0].get("job_state", "UNKNOWN")
                    out[jid] = state[0] if isinstance(state, list) and state else str(state)
                else:
                    out[jid] = "UNKNOWN"
            return out
        raw = self._run_cmd(["squeue", "-j", ",".join(scheduler_job_ids), "-h", "-o", "%i %T"])
        statuses: dict[str, str] = {}
        for line in raw.splitlines():
            parts = line.strip().split(None, 1)
            if len(parts) == 2:
                statuses[parts[0]] = parts[1]
        return statuses

    def discover_active_jobs(self, user: str | None = None) -> dict[tuple[str, str, int], str]:
        """Query Slurm `squeue` comments to adopt in-flight jobs after relay/controller restart."""
        cmd = ["squeue", "-h", "-o", "%i %k"]
        if user:
            cmd.extend(["-u", user])
        raw = self._run_cmd(cmd)
        discovered: dict[tuple[str, str, int], str] = {}
        for line in raw.splitlines():
            parts = line.strip().split(None, 1)
            if len(parts) != 2:
                continue
            parsed = parse_ramble_job_comment(parts[1].strip())
            if parsed is not None:
                discovered[parsed] = parts[0].strip()
        return discovered


# ---------------------------------------------------------------------------
# 3. Kubernetes / Kueue Direct Push Dispatcher
# ---------------------------------------------------------------------------


class KubernetesPushDispatcher:
    """Kubernetes/Kueue Direct Push dispatcher using Server-Side Apply manifests."""

    dispatcher_name = "k8s_kueue"

    def __init__(
        self,
        *,
        namespace: str = "default",
        field_manager: str = "ramble-controller",
        apply_fn: Callable[[dict[str, Any], str], str] | None = None,
        delete_fn: Callable[[str, str, bool], None] | None = None,
        status_fn: Callable[[Sequence[str], str], dict[str, str]] | None = None,
    ) -> None:
        self.namespace = namespace
        self.field_manager = field_manager
        self._apply_fn = apply_fn
        self._delete_fn = delete_fn
        self._status_fn = status_fn
        self._dispatched_by_key: dict[str, dict[str, str]] = {}
        self.applied_manifests: dict[str, dict[str, Any]] = {}

    def build_manifest(
        self,
        frontier: Frontier,
        run_id: str,
        attempt: int,
        plan: ExecutionPlanIR | None,
    ) -> dict[str, Any]:
        exp = next(e for e in frontier.experiments if e.run_id == run_id)
        name = sanitize_k8s_name(frontier.campaign_id, run_id, attempt)
        kind = (
            plan.outer_launcher.k8s_kind if plan and plan.outer_launcher.k8s_kind else None
        ) or "JobSet"
        local_queue = (
            plan.outer_launcher.k8s_local_queue
            if plan and plan.outer_launcher.k8s_local_queue
            else exp.resources.partition_or_queue
        )
        labels: dict[str, str] = {
            "ramble.hpsf.io/campaign-id": frontier.campaign_id,
            "ramble.hpsf.io/run-id": run_id,
            "ramble.hpsf.io/attempt": str(attempt),
            "ramble.hpsf.io/frontier-seq": str(frontier.frontier_seq),
        }
        if local_queue:
            labels["kueue.x-k8s.io/queue-name"] = str(local_queue)

        api_version = (
            "jobset.x-k8s.io/v1alpha2"
            if kind == "JobSet"
            else "kubeflow.org/v1" if kind == "PyTorchJob" else "kubeflow.org/v2beta1"
        )
        excluded = list(plan.outer_launcher.excluded_nodes) if plan else []
        manifest: dict[str, Any] = {
            "apiVersion": api_version,
            "kind": kind,
            "metadata": {
                "name": name,
                "namespace": self.namespace,
                "labels": labels,
                "annotations": {
                    "ramble.hpsf.io/idempotency-key": frontier.idempotency_key,
                    "ramble.hpsf.io/env-hash": exp.env_hash,
                },
            },
            "spec": {
                "suspend": bool(local_queue),
                "nodes": exp.resources.nodes,
                "gpus_per_node": exp.resources.gpus_per_node,
                "excluded_nodes": excluded,
            },
        }
        return manifest

    def dispatch(
        self,
        frontier: Frontier,
        plans: Mapping[str, ExecutionPlanIR],
    ) -> dict[str, str]:
        if frontier.idempotency_key in self._dispatched_by_key:
            return dict(self._dispatched_by_key[frontier.idempotency_key])

        job_ids: dict[str, str] = {}
        for rid in frontier.run_ids:
            att = frontier.attempts.get(rid, 1)
            manifest = self.build_manifest(frontier, rid, att, plans.get(rid))
            res_name = str(manifest["metadata"]["name"])
            if self._apply_fn is not None:
                job_id = self._apply_fn(manifest, self.field_manager)
            else:
                job_id = f"{self.namespace}/{res_name}"
            self.applied_manifests[job_id] = manifest
            job_ids[rid] = job_id

        self._dispatched_by_key[frontier.idempotency_key] = dict(job_ids)
        return job_ids

    def cancel(
        self,
        scheduler_job_ids: Sequence[str],
        *,
        graceful: bool = True,
        signal: str = "USR1",
    ) -> None:
        for jid in scheduler_job_ids:
            if self._delete_fn is not None:
                self._delete_fn(jid, self.namespace, graceful)

    def poll_statuses(self, scheduler_job_ids: Sequence[str]) -> dict[str, str]:
        if self._status_fn is not None:
            return self._status_fn(scheduler_job_ids, self.namespace)
        return {
            jid: "RUNNING" if jid in self.applied_manifests else "UNKNOWN"
            for jid in scheduler_job_ids
        }

    @staticmethod
    def translate_pod_condition_to_fault(reason: str) -> FaultClass | None:
        """Translate K8s/Kueue Pod condition reasons into canonical RFC 003 FaultClass."""
        mapping = {
            "Evicted": FaultClass.PREEMPTED,
            "Preempted": FaultClass.PREEMPTED,
            "EvictedDueToPreemption": FaultClass.PREEMPTED,
            "OOMKilled": FaultClass.OOM,
            "NodeLost": FaultClass.NODE_UNREACHABLE,
            "NodeNotReady": FaultClass.NODE_UNREACHABLE,
            "DeadlineExceeded": FaultClass.WALLTIME_LIMIT,
        }
        return mapping.get(reason)


# ---------------------------------------------------------------------------
# 4. Cloud Batch Direct Push Dispatcher (GCP Batch / AWS Batch)
# ---------------------------------------------------------------------------


class CloudBatchPushDispatcher:
    """Google Cloud Batch / AWS Batch Direct Push dispatcher."""

    dispatcher_name = "cloud_batch"

    def __init__(
        self,
        *,
        provider: str = "gcp_batch",
        project_or_queue: str = "default",
        region: str = "us-central1",
        submit_fn: Callable[[dict[str, Any]], str] | None = None,
        cancel_fn: Callable[[str, bool], None] | None = None,
        status_fn: Callable[[Sequence[str]], dict[str, str]] | None = None,
    ) -> None:
        self.provider = provider
        self.project_or_queue = project_or_queue
        self.region = region
        self._submit_fn = submit_fn
        self._cancel_fn = cancel_fn
        self._status_fn = status_fn
        self._dispatched_by_key: dict[str, dict[str, str]] = {}
        self.submitted_specs: dict[str, dict[str, Any]] = {}

    def build_job_spec(
        self,
        frontier: Frontier,
        plans: Mapping[str, ExecutionPlanIR],
    ) -> dict[str, Any]:
        tasks = []
        for exp in frontier.experiments:
            att = frontier.attempts.get(exp.run_id, 1)
            tasks.append(
                {
                    "run_id": exp.run_id,
                    "attempt": att,
                    "nodes": exp.resources.nodes,
                    "gpus_per_node": exp.resources.gpus_per_node,
                    "spot": exp.resources.spot_or_preemptible,
                    "env": {
                        "RAMBLE_CAMPAIGN_ID": frontier.campaign_id,
                        "RAMBLE_RUN_ID": exp.run_id,
                        "RAMBLE_ATTEMPT": str(att),
                    },
                }
            )
        return {
            "provider": self.provider,
            "project_or_queue": self.project_or_queue,
            "region": self.region,
            "frontier_id": frontier.frontier_id,
            "idempotency_key": frontier.idempotency_key,
            "taskGroups": [{"taskCount": len(tasks), "tasks": tasks}],
        }

    def dispatch(
        self,
        frontier: Frontier,
        plans: Mapping[str, ExecutionPlanIR],
    ) -> dict[str, str]:
        if frontier.idempotency_key in self._dispatched_by_key:
            return dict(self._dispatched_by_key[frontier.idempotency_key])

        spec = self.build_job_spec(frontier, plans)
        batch_job_id = (
            self._submit_fn(spec)
            if self._submit_fn is not None
            else f"{self.provider}:{self.region}:{frontier.frontier_id}"
        )
        self.submitted_specs[batch_job_id] = spec
        job_ids = {rid: f"{batch_job_id}:{idx}" for idx, rid in enumerate(frontier.run_ids)}
        self._dispatched_by_key[frontier.idempotency_key] = dict(job_ids)
        return job_ids

    def cancel(
        self,
        scheduler_job_ids: Sequence[str],
        *,
        graceful: bool = True,
        signal: str = "USR1",
    ) -> None:
        if self._cancel_fn is not None:
            for jid in scheduler_job_ids:
                self._cancel_fn(jid, graceful)

    def poll_statuses(self, scheduler_job_ids: Sequence[str]) -> dict[str, str]:
        if self._status_fn is not None:
            return self._status_fn(scheduler_job_ids)
        return dict.fromkeys(scheduler_job_ids, "RUNNING")


__all__ = [
    "PushDispatcher",
    "format_ramble_job_comment",
    "parse_ramble_job_comment",
    "sanitize_k8s_name",
    "LocalPushDispatcher",
    "SlurmPushDispatcher",
    "KubernetesPushDispatcher",
    "CloudBatchPushDispatcher",
]
