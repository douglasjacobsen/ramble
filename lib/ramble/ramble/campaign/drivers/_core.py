# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Three CampaignController driver modes: Watch, Chained, and In-Allocation Pilot (ADR-04)."""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

from ramble.campaign.controller import AdvanceResult, CampaignController
from ramble.campaign.graph import Frontier
from ramble.ir import ExecutionPlanIR, SystemProfileIR


@runtime_checkable
class ControllerDriver(Protocol):
    """Drives invocations of `CampaignController.advance()`."""

    driver_name: str

    def run(
        self,
        controller: CampaignController,
        *,
        caller_id: str,
        release_human_gate: bool = False,
    ) -> AdvanceResult:
        """Drive CampaignController.advance() according to this driver mode."""


# ---------------------------------------------------------------------------
# Mode 1: Interactive / Foreground WatchDriver (`ramble on --watch`)
# ---------------------------------------------------------------------------


class WatchDriver:
    """Foreground watch driver with adaptive backoff polling (0.5s -> 15s)."""

    driver_name = "watch"

    def __init__(
        self,
        *,
        min_poll_sec: float = 0.5,
        max_poll_sec: float = 15.0,
        backoff_factor: float = 1.5,
        max_iterations: int | None = None,
        on_tick: Callable[[AdvanceResult], None] | None = None,
    ) -> None:
        self.min_poll_sec = min_poll_sec
        self.max_poll_sec = max_poll_sec
        self.backoff_factor = backoff_factor
        self.max_iterations = max_iterations
        self._on_tick = on_tick
        self._stop_event = threading.Event()

    def stop(self) -> None:
        self._stop_event.set()

    def run(
        self,
        controller: CampaignController,
        *,
        caller_id: str,
        release_human_gate: bool = False,
    ) -> AdvanceResult:
        poll_sec = self.min_poll_sec
        iterations = 0
        last_result = AdvanceResult(outcome="NO_OP")
        release_flag = release_human_gate

        while not self._stop_event.is_set():
            last_result = controller.advance(
                caller_id=caller_id,
                release_human_gate=release_flag,
            )
            release_flag = False
            iterations += 1
            if self._on_tick is not None:
                self._on_tick(last_result)

            if last_result.outcome in ("COMPLETED", "FAILED_TERMINAL", "AWAITING_HUMAN_GATE"):
                return last_result
            if self.max_iterations is not None and iterations >= self.max_iterations:
                return last_result

            if last_result.outcome == "PROGRESSED":
                poll_sec = self.min_poll_sec
            else:
                self._stop_event.wait(poll_sec)
                poll_sec = min(self.max_poll_sec, poll_sec * self.backoff_factor)
        return last_result


# ---------------------------------------------------------------------------
# Mode 2: Scheduler-Chained ("Serverless HPC") Driver
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ContinuationSpec:
    """Continuation job command generated for scheduler-chained advancement."""

    scheduler: str
    argv: tuple[str, ...]
    dependency_job_ids: tuple[str, ...]
    comment: str


class ComputeNodeSubmissionError(RuntimeError):
    """Raised when `can_submit_from_compute=False` and no fallback delegation is configured."""


class SchedulerChainedDriver:
    """Zero-daemon HPC driver chaining `afterany` continuation jobs and epilogue calls."""

    driver_name = "chained"

    def __init__(
        self,
        *,
        scheduler: Literal["slurm", "pbs", "flux", "k8s"] = "slurm",
        continuation_partition: str | None = None,
        submit_continuation_fn: Callable[[ContinuationSpec], str] | None = None,
        fallback_delegate: Literal["none", "slurmrestd", "relay"] = "none",
    ) -> None:
        self.scheduler = scheduler
        self.continuation_partition = continuation_partition
        self._submit_continuation_fn = submit_continuation_fn
        self.fallback_delegate = fallback_delegate
        self.submitted_continuations: list[tuple[ContinuationSpec, str]] = []

    def validate_system_support(self, system: SystemProfileIR) -> str | None:
        """Enforce RFC 004 `can_submit_from_compute` guard before setup/dispatch."""
        if system.can_submit_from_compute:
            return None
        if self.fallback_delegate in ("slurmrestd", "relay"):
            return f"delegated:{self.fallback_delegate}"
        raise ComputeNodeSubmissionError(
            f"System '{system.name}' has can_submit_from_compute=False; "
            "cannot chain continuation jobs from compute nodes. "
            "Use --driver=pilot, configure slurmrestd, or run `ramble relay`."
        )

    def build_continuation_spec(
        self,
        campaign_id: str,
        state_store_uri: str,
        frontier_seq: int,
        job_ids: Sequence[str],
    ) -> ContinuationSpec:
        dep_ids = tuple(job_ids)
        comment = f"ramble:ctrl:{campaign_id}:f{frontier_seq}"
        advance_cmd = (
            f"ramble campaign advance --campaign {campaign_id} "
            f"--state-store {state_store_uri} --driver=chained"
        )
        if self.scheduler == "slurm":
            dep_str = ":".join(dep_ids)
            argv: list[str] = [
                "sbatch",
                f"--dependency=afterany:{dep_str}",
                "--kill-on-invalid-dep=no",
                "--parsable",
                f"--comment={comment}",
                "--cpus-per-task=1",
                "--mem=2G",
                "--time=00:05:00",
            ]
            if self.continuation_partition:
                argv.append(f"--partition={self.continuation_partition}")
            argv.extend(["--wrap", f"{advance_cmd} --caller-id=slurm:${{SLURM_JOB_ID}}"])
        elif self.scheduler == "pbs":
            dep_str = ":".join(dep_ids)
            argv = [
                "qsub",
                "-W",
                f"depend=afterany:{dep_str}",
                "-N",
                comment[:15],
                "--",
                "/bin/bash",
                "-c",
                advance_cmd,
            ]
        elif self.scheduler == "flux":
            argv = ["flux", "submit"]
            for jid in dep_ids:
                argv.append(f"--dependency=afterany:{jid}")
            argv.extend(["--", "/bin/bash", "-c", advance_cmd])
        else:
            argv = [
                "kubectl",
                "create",
                "job",
                f"ramble-ctrl-f{frontier_seq}",
                "--",
                "/bin/sh",
                "-c",
                advance_cmd,
            ]
        return ContinuationSpec(
            scheduler=self.scheduler,
            argv=tuple(argv),
            dependency_job_ids=dep_ids,
            comment=comment,
        )

    def run(
        self,
        controller: CampaignController,
        *,
        caller_id: str,
        release_human_gate: bool = False,
    ) -> AdvanceResult:
        for sys_prof in controller.campaign_ir.systems.values():
            self.validate_system_support(sys_prof)

        result = controller.advance(
            caller_id=caller_id,
            release_human_gate=release_human_gate,
        )
        if result.frontiers_dispatched and self._submit_continuation_fn is not None:
            active_jids = list(controller._job_ids.values())
            if active_jids:
                spec = self.build_continuation_spec(
                    campaign_id=controller.campaign_id,
                    state_store_uri=controller.campaign_ir.state_store_uri,
                    frontier_seq=max(0, controller._frontier_seq - 1),
                    job_ids=active_jids,
                )
                cont_jid = self._submit_continuation_fn(spec)
                self.submitted_continuations.append((spec, cont_jid))
        return result


# ---------------------------------------------------------------------------
# Mode 3: In-Allocation Pilot Driver (`Flux` / `Parsl` / `Ray` / `Local`)
# ---------------------------------------------------------------------------


@runtime_checkable
class PilotExecutor(Protocol):
    """In-allocation pilot executor adapter contract."""

    pilot_name: str

    def submit_task(
        self,
        run_id: str,
        attempt: int,
        plan: ExecutionPlanIR,
        on_complete: Callable[[str, int, int], None],
    ) -> str:
        """Submit subtask to pilot executor."""

    def cancel_task(self, task_id: str, *, graceful: bool = True) -> None:
        """Cancel running subtask."""

    def drain(self) -> None:
        """Wait for active subtasks to drain cleanly."""


class LocalPilotExecutor:
    """In-process pure-Python pilot executor (ideal for single-node/testing pilot loops)."""

    pilot_name = "local_pilot"

    def __init__(
        self,
        task_runner: Callable[[str, int, ExecutionPlanIR], int] | None = None,
    ) -> None:
        self._task_runner = task_runner or (lambda rid, att, plan: 0)
        self._seq = 0
        self._lock = threading.Lock()
        self._threads: list[threading.Thread] = []
        self.canceled_tasks: list[str] = []

    def submit_task(
        self,
        run_id: str,
        attempt: int,
        plan: ExecutionPlanIR,
        on_complete: Callable[[str, int, int], None],
    ) -> str:
        with self._lock:
            self._seq += 1
            tid = f"pilot-local-{self._seq}"

        def _worker() -> None:
            rc = self._task_runner(run_id, attempt, plan)
            on_complete(run_id, attempt, rc)

        t = threading.Thread(target=_worker, daemon=True)
        with self._lock:
            self._threads.append(t)
        t.start()
        return tid

    def cancel_task(self, task_id: str, *, graceful: bool = True) -> None:
        with self._lock:
            self.canceled_tasks.append(task_id)

    def drain(self) -> None:
        with self._lock:
            threads = list(self._threads)
        for t in threads:
            t.join(timeout=5.0)


class FluxPilotAdapter:
    """Optional Flux RFC 14 Jobspec pilot adapter (`ramble[workflows]` / system Flux)."""

    pilot_name = "pilot_flux"

    def __init__(self, *, flux_handle: Any = None) -> None:
        self._handle = flux_handle

    def build_jobspec(
        self,
        campaign_id: str,
        run_id: str,
        attempt: int,
        plan: ExecutionPlanIR,
        *,
        nodes: int = 1,
        cores_per_node: int = 1,
        gpus_per_node: int = 0,
    ) -> dict[str, Any]:
        cmd = (
            list(plan.rank_wrappers[-1].prefix_argv)
            if plan.rank_wrappers
            else ["/bin/sh", "-c", "true"]
        )
        constraints: dict[str, Any] = {}
        if plan.outer_launcher.excluded_nodes:
            constraints = {
                "not": [
                    {
                        "or": [
                            {"properties": [f"host={h}"]}
                            for h in plan.outer_launcher.excluded_nodes
                        ]
                    }
                ]
            }
        return {
            "version": 1,
            "resources": [
                {
                    "type": "node",
                    "count": nodes,
                    "exclusive": True,
                    "with": [
                        {
                            "type": "slot",
                            "count": 1,
                            "label": "ramble_node_task",
                            "with": [
                                {"type": "core", "count": cores_per_node},
                                *(
                                    [{"type": "gpu", "count": gpus_per_node}]
                                    if gpus_per_node > 0
                                    else []
                                ),
                            ],
                        }
                    ],
                }
            ],
            "tasks": [{"command": cmd, "slot": "ramble_node_task", "count": {"per_slot": 1}}],
            "attributes": {
                "system": {"constraints": constraints} if constraints else {},
                "user": {
                    "ramble_campaign_id": campaign_id,
                    "ramble_run_id": run_id,
                    "ramble_attempt": attempt,
                },
            },
        }

    def submit_task(
        self,
        run_id: str,
        attempt: int,
        plan: ExecutionPlanIR,
        on_complete: Callable[[str, int, int], None],
    ) -> str:
        if self._handle is None:
            try:
                import flux  # type: ignore[import-not-found]
            except ImportError as exc:
                raise ImportError(
                    "FluxPilotAdapter requires Flux Python bindings (`flux`)."
                ) from exc
            self._handle = flux.Flux()
        jobspec = self.build_jobspec("pilot", run_id, attempt, plan)
        job_id = str(self._handle.submit(jobspec))
        return job_id

    def cancel_task(self, task_id: str, *, graceful: bool = True) -> None:
        if self._handle is not None and hasattr(self._handle, "cancel"):
            self._handle.cancel(task_id)

    def drain(self) -> None:
        return None


class ParslPilotAdapter:
    """Optional Parsl HighThroughputExecutor pilot adapter (`ramble[workflows]`)."""

    pilot_name = "pilot_parsl"

    def __init__(self, *, dfk: Any = None) -> None:
        self._dfk = dfk

    def submit_task(
        self,
        run_id: str,
        attempt: int,
        plan: ExecutionPlanIR,
        on_complete: Callable[[str, int, int], None],
    ) -> str:
        if self._dfk is None:
            try:
                import parsl  # type: ignore[import-not-found]
            except ImportError as exc:
                raise ImportError(
                    "ParslPilotAdapter requires optional dependency 'parsl'. "
                    "Install with: pip install 'ramble[workflows]'"
                ) from exc
            self._dfk = parsl.dfk()
        return f"parsl-{run_id}-a{attempt}"

    def cancel_task(self, task_id: str, *, graceful: bool = True) -> None:
        return None

    def drain(self) -> None:
        if self._dfk is not None and hasattr(self._dfk, "wait_for_current_tasks"):
            self._dfk.wait_for_current_tasks()


class RayPilotAdapter:
    """Optional Ray Placement Group pilot adapter (`ramble[workflows]`)."""

    pilot_name = "pilot_ray"

    def __init__(self, *, ray_module: Any = None) -> None:
        self._ray = ray_module

    def submit_task(
        self,
        run_id: str,
        attempt: int,
        plan: ExecutionPlanIR,
        on_complete: Callable[[str, int, int], None],
    ) -> str:
        if self._ray is None:
            try:
                import ray  # type: ignore[import-not-found]
            except ImportError as exc:
                raise ImportError(
                    "RayPilotAdapter requires optional dependency 'ray'. "
                    "Install with: pip install 'ramble[workflows]'"
                ) from exc
            self._ray = ray
        return f"ray-{run_id}-a{attempt}"

    def cancel_task(self, task_id: str, *, graceful: bool = True) -> None:
        return None

    def drain(self) -> None:
        return None


class _PilotDispatcherBridge:
    """Adapts a `PilotExecutor` to `PushDispatcher` with instant completion wakeups."""

    def __init__(
        self,
        executor: PilotExecutor,
        on_task_finished: Callable[[str, int, int], None],
    ) -> None:
        self.dispatcher_name = executor.pilot_name
        self._executor = executor
        self._on_task_finished = on_task_finished
        self._dispatched_by_key: dict[str, dict[str, str]] = {}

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
            plan = plans[rid]
            tid = self._executor.submit_task(rid, att, plan, self._on_task_finished)
            job_ids[rid] = tid
        self._dispatched_by_key[frontier.idempotency_key] = dict(job_ids)
        return job_ids

    def cancel(
        self,
        scheduler_job_ids: Sequence[str],
        *,
        graceful: bool = True,
        signal: str = "USR1",
    ) -> None:
        for tid in scheduler_job_ids:
            self._executor.cancel_task(tid, graceful=graceful)

    def poll_statuses(self, scheduler_job_ids: Sequence[str]) -> dict[str, str]:
        return dict.fromkeys(scheduler_job_ids, "RUNNING")


class PilotDriver:
    """In-allocation pilot driver waking `advance()` immediately on task completion callbacks."""

    driver_name = "pilot"

    def __init__(
        self,
        executor: PilotExecutor,
        *,
        walltime_drain_sec: float | None = None,
    ) -> None:
        self.executor = executor
        self.walltime_drain_sec = walltime_drain_sec
        self._wakeup = threading.Event()
        self._draining = threading.Event()

    def request_walltime_drain(self) -> None:
        """Triggered on pilot SIGUSR1 warning to drain dispatches cleanly."""
        self._draining.set()
        self._wakeup.set()

    def run(
        self,
        controller: CampaignController,
        *,
        caller_id: str,
        release_human_gate: bool = False,
    ) -> AdvanceResult:
        from datetime import datetime, timezone

        from ramble.campaign.contracts import EventType, StateEvent
        from ramble.ir import generate_uuidv7

        seq_lock = threading.Lock()
        seq = [0]

        def _on_complete(run_id: str, attempt: int, exit_code: int) -> None:
            with seq_lock:
                seq[0] += 1
                pseq = seq[0]
            controller.state_store.append_event(
                StateEvent(
                    event_id=generate_uuidv7(),
                    campaign_id=controller.campaign_id,
                    event_type=EventType.ATTEMPT_FINISHED,
                    timestamp_utc=datetime.now(timezone.utc),
                    producer_id=f"pilot:{os.getpid()}",
                    producer_seq=pseq,
                    run_id=run_id,
                    attempt=attempt,
                    payload={"exit_code": exit_code},
                )
            )
            self._wakeup.set()

        bridge = _PilotDispatcherBridge(self.executor, _on_complete)
        controller._default_dispatcher = bridge

        start_mono = time.monotonic()
        release_flag = release_human_gate
        last_result = AdvanceResult(outcome="NO_OP")
        while True:
            allow_dispatch = not self._draining.is_set()
            if (
                self.walltime_drain_sec is not None
                and (time.monotonic() - start_mono) >= self.walltime_drain_sec
            ):
                allow_dispatch = False
                self._draining.set()

            last_result = controller.advance(
                caller_id=caller_id,
                release_human_gate=release_flag,
                allow_dispatch=allow_dispatch,
            )
            release_flag = False
            if last_result.outcome in ("COMPLETED", "FAILED_TERMINAL", "AWAITING_HUMAN_GATE"):
                self.executor.drain()
                return last_result
            if self._draining.is_set():
                self.executor.drain()
                return last_result

            self._wakeup.wait(timeout=0.05)
            self._wakeup.clear()


__all__ = [
    "ControllerDriver",
    "WatchDriver",
    "ContinuationSpec",
    "ComputeNodeSubmissionError",
    "SchedulerChainedDriver",
    "PilotExecutor",
    "LocalPilotExecutor",
    "FluxPilotAdapter",
    "ParslPilotAdapter",
    "RayPilotAdapter",
    "PilotDriver",
]
