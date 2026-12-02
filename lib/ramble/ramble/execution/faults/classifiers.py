# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Pluggable `FaultClassifier` protocol and built-in 8-class fault taxonomy (ADR-10)."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal, Protocol, runtime_checkable

from ramble.ir import FaultClass, FrozenMap

RecommendedAction = Literal[
    "walltime_chain",
    "retry_same",
    "retry_exclude_nodes",
    "fail_fast",
]

HARDWARE_XID_CODES: frozenset[int] = frozenset({48, 63, 64, 74, 79, 94, 95})
APP_INDUCED_XID_CODES: frozenset[int] = frozenset({13, 31})

_XID_RE = re.compile(r"NVRM:\s*Xid\s*\(PCI:[^)]+\):\s*(\d+)", re.IGNORECASE)
_XID_GENERIC_RE = re.compile(r"\bXid\s*(?:error\s*)?[:=#]?\s*(\d+)\b", re.IGNORECASE)
_HOST_IN_XID_RE = re.compile(r"(?:^|\s)([A-Za-z0-9][A-Za-z0-9._-]+):\s*NVRM:\s*Xid", re.MULTILINE)
_NCCL_TIMEOUT_RE = re.compile(
    r"(Watchdog caught collective operation timeout|ProcessGroupNCCL|"
    r"NCCL\s+WARN\s+.*(?:ibv_poll_cq|ofi_|Socket|NET/IB)|MPI_ERR_INTERN)",
    re.IGNORECASE,
)
_NCCL_HOST_RE = re.compile(
    r"(?:Rank\s+\d+\s+on\s+host\s+([A-Za-z0-9][A-Za-z0-9._-]+)|"
    r"([A-Za-z0-9][A-Za-z0-9._-]+):\d+:\d+\s+\[\d+\]\s+NCCL\s+(?:WARN|ERROR))",
    re.IGNORECASE,
)
_OOM_RE = re.compile(
    r"(torch\.cuda\.OutOfMemoryError|CUDA out of memory|"
    r"RESOURCE_EXHAUSTED:\s*Out of memory|oom_kill|Out of memory:\s*Killed process|"
    r"MemoryError|cannot allocate memory)",
    re.IGNORECASE,
)
_APP_ERROR_RE = re.compile(
    r"(Traceback \(most recent call last\)|AssertionError|ValueError|TypeError|"
    r"KeyError|RuntimeError|SyntaxError|ImportError|ModuleNotFoundError|"
    r"Segmentation fault|SIGSEGV|SIGABRT|NaN loss|Inf loss|unrecognized arguments)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class FaultEvidence:
    """Normalized post-attempt telemetry handed to every `FaultClassifier` plugin."""

    campaign_id: str
    run_id: str
    attempt: int
    backend: str
    scheduler_job_id: str
    scheduler_state: str
    scheduler_reason: str = ""
    exit_code: int | None = None
    signal_caught: str = ""
    nodes: tuple[str, ...] = ()
    stdout_tail: str = ""
    stderr_tail: str = ""
    sidecar_health_events: tuple[Mapping[str, Any], ...] = ()
    dmesg_snippets: Mapping[str, str] = field(default_factory=FrozenMap)
    heartbeat_age_sec: float | None = None
    heartbeat_timeout_sec: float = 300.0
    checkpoint_saved_in_attempt: bool = False
    prior_attempt_diagnoses: tuple[FaultDiagnosis, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "nodes", tuple(self.nodes))
        object.__setattr__(self, "sidecar_health_events", tuple(self.sidecar_health_events))
        if not isinstance(self.dmesg_snippets, FrozenMap):
            object.__setattr__(self, "dmesg_snippets", FrozenMap(self.dmesg_snippets))
        object.__setattr__(self, "prior_attempt_diagnoses", tuple(self.prior_attempt_diagnoses))


@dataclass(frozen=True)
class FaultDiagnosis:
    """Structured fault classification produced by a `FaultClassifier`."""

    fault_class: FaultClass
    confidence: float
    retryable_hint: bool
    suspect_nodes: tuple[str, ...] = ()
    summary: str = ""
    classifier_name: str = ""
    xid_code: int | None = None
    recommended_action: RecommendedAction = "fail_fast"
    evidence_refs: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "fault_class", FaultClass(self.fault_class))
        object.__setattr__(self, "suspect_nodes", tuple(sorted(set(self.suspect_nodes))))
        object.__setattr__(self, "evidence_refs", tuple(self.evidence_refs))


@runtime_checkable
class FaultClassifier(Protocol):
    """Pluggable fault classifier discovered via `ramble.fault_classifiers` entry points."""

    name: str
    priority: int

    def classify(self, evidence: FaultEvidence) -> FaultDiagnosis | None:
        """Return a `FaultDiagnosis` if `evidence` matches this classifier, else `None`."""
        ...


class WalltimeFaultClassifier:
    """Priority 10: Detects walltime expiration across Slurm, Flux, K8s, and USR1 markers."""

    name: str = "walltime"
    priority: int = 10

    def classify(self, evidence: FaultEvidence) -> FaultDiagnosis | None:
        state_u = evidence.scheduler_state.upper()
        reason_u = evidence.scheduler_reason.upper()
        sig_u = evidence.signal_caught.upper().removeprefix("SIG")

        if (
            state_u in ("TIMEOUT", "DEADLINEEXCEEDED", "DEADLINE_EXCEEDED")
            or "DEADLINEEXCEEDED" in reason_u
            or "TIME LIMIT" in reason_u
            or sig_u == "USR1"
            or (evidence.exit_code in (124, 138) and sig_u in ("USR1", ""))
        ):
            return FaultDiagnosis(
                fault_class=FaultClass.WALLTIME_LIMIT,
                confidence=0.98,
                retryable_hint=True,
                suspect_nodes=(),
                summary=(
                    f"Walltime limit reached (state={evidence.scheduler_state!r}, "
                    f"signal={evidence.signal_caught!r}, exit={evidence.exit_code})."
                ),
                classifier_name=self.name,
                recommended_action="walltime_chain",
                evidence_refs=(f"scheduler_state:{evidence.scheduler_state}",),
            )
        return None


class SlurmFaultClassifier:
    """Priority 11: Classifies authoritative Slurm job states."""

    name: str = "slurm"
    priority: int = 11

    def classify(self, evidence: FaultEvidence) -> FaultDiagnosis | None:
        if evidence.backend not in ("slurm", "slurm_pyxis", ""):
            return None
        state_u = evidence.scheduler_state.upper()
        if state_u == "TIMEOUT":
            return FaultDiagnosis(
                fault_class=FaultClass.WALLTIME_LIMIT,
                confidence=0.99,
                retryable_hint=True,
                summary="Slurm reported job state TIMEOUT.",
                classifier_name=self.name,
                recommended_action="walltime_chain",
            )
        if state_u == "PREEMPTED":
            return FaultDiagnosis(
                fault_class=FaultClass.PREEMPTED,
                confidence=0.99,
                retryable_hint=True,
                summary="Slurm reported job state PREEMPTED.",
                classifier_name=self.name,
                recommended_action="retry_same",
            )
        if state_u == "NODE_FAIL":
            return FaultDiagnosis(
                fault_class=FaultClass.NODE_UNREACHABLE,
                confidence=0.95,
                retryable_hint=True,
                suspect_nodes=evidence.nodes,
                summary="Slurm reported NODE_FAIL.",
                classifier_name=self.name,
                recommended_action="retry_exclude_nodes" if evidence.nodes else "retry_same",
            )
        if state_u == "OUT_OF_MEMORY":
            return FaultDiagnosis(
                fault_class=FaultClass.OOM,
                confidence=0.98,
                retryable_hint=False,
                summary="Slurm reported OUT_OF_MEMORY.",
                classifier_name=self.name,
                recommended_action="fail_fast",
            )
        return None


class FluxFaultClassifier:
    """Priority 12: Classifies Flux scheduler termination states."""

    name: str = "flux"
    priority: int = 12

    def classify(self, evidence: FaultEvidence) -> FaultDiagnosis | None:
        if evidence.backend != "flux":
            return None
        state_u = evidence.scheduler_state.upper()
        reason_u = evidence.scheduler_reason.upper()
        if "TIMEOUT" in state_u or "TIMEOUT" in reason_u:
            return FaultDiagnosis(
                fault_class=FaultClass.WALLTIME_LIMIT,
                confidence=0.97,
                retryable_hint=True,
                summary="Flux job reached allocation duration timeout.",
                classifier_name=self.name,
                recommended_action="walltime_chain",
            )
        if "PREEMPT" in state_u or "PREEMPT" in reason_u:
            return FaultDiagnosis(
                fault_class=FaultClass.PREEMPTED,
                confidence=0.95,
                retryable_hint=True,
                summary="Flux job was preempted.",
                classifier_name=self.name,
                recommended_action="retry_same",
            )
        if "LOST_BROKER" in state_u or "LOST BROKER" in reason_u or "NODE_FAIL" in state_u:
            return FaultDiagnosis(
                fault_class=FaultClass.NODE_UNREACHABLE,
                confidence=0.95,
                retryable_hint=True,
                suspect_nodes=evidence.nodes,
                summary="Flux lost broker/node during execution.",
                classifier_name=self.name,
                recommended_action="retry_exclude_nodes" if evidence.nodes else "retry_same",
            )
        return None


class KubernetesFaultClassifier:
    """Priority 13: Classifies Kubernetes / Kueue Pod & JobSet termination states."""

    name: str = "k8s"
    priority: int = 13

    def classify(self, evidence: FaultEvidence) -> FaultDiagnosis | None:
        if not evidence.backend.startswith("k8s") and evidence.backend != "":
            return None
        state_u = evidence.scheduler_state.upper()
        reason_u = evidence.scheduler_reason.upper()

        if "DEADLINEEXCEEDED" in state_u or "DEADLINEEXCEEDED" in reason_u:
            return FaultDiagnosis(
                fault_class=FaultClass.WALLTIME_LIMIT,
                confidence=0.98,
                retryable_hint=True,
                summary="Kubernetes Job reached activeDeadlineSeconds (DeadlineExceeded).",
                classifier_name=self.name,
                recommended_action="walltime_chain",
            )
        if (
            "EVICTED" in state_u
            or "PREEMPT" in state_u
            or "PREEMPT" in reason_u
            or "EVICTEDDUETOPREEMPTION" in reason_u
            or "TERMINATIONBYKUBELET" in reason_u
        ):
            return FaultDiagnosis(
                fault_class=FaultClass.PREEMPTED,
                confidence=0.96,
                retryable_hint=True,
                summary=(
                    "Kubernetes Pod preempted/evicted "
                    f"({evidence.scheduler_reason or evidence.scheduler_state})."
                ),
                classifier_name=self.name,
                recommended_action="retry_same",
            )
        if "NODENOTREADY" in state_u or "NODELOST" in state_u or "NODENOTREADY" in reason_u:
            return FaultDiagnosis(
                fault_class=FaultClass.NODE_UNREACHABLE,
                confidence=0.95,
                retryable_hint=True,
                suspect_nodes=evidence.nodes,
                summary="Kubernetes node transitioned to NodeNotReady/NodeLost.",
                classifier_name=self.name,
                recommended_action="retry_exclude_nodes" if evidence.nodes else "retry_same",
            )
        if "OOMKILLED" in state_u or "OOMKILLED" in reason_u:
            return FaultDiagnosis(
                fault_class=FaultClass.OOM,
                confidence=0.99,
                retryable_hint=False,
                summary="Kubernetes container terminated with OOMKilled.",
                classifier_name=self.name,
                recommended_action="fail_fast",
            )
        return None


class PreemptionSignalClassifier:
    """Priority 14: Generic preemption detection (`PREEMPTED` / spot notice / `SIGTERM` 143)."""

    name: str = "preemption_signal"
    priority: int = 14

    def classify(self, evidence: FaultEvidence) -> FaultDiagnosis | None:
        state_u = evidence.scheduler_state.upper()
        reason_u = evidence.scheduler_reason.upper()
        sig_u = evidence.signal_caught.upper().removeprefix("SIG")

        if (
            "PREEMPT" in state_u
            or "PREEMPT" in reason_u
            or "SPOT" in reason_u
            or sig_u == "TERM"
            or evidence.exit_code == 143
        ):
            return FaultDiagnosis(
                fault_class=FaultClass.PREEMPTED,
                confidence=0.90,
                retryable_hint=True,
                summary=(
                    f"Attempt preempted or terminated via SIGTERM "
                    f"(state={evidence.scheduler_state!r}, exit={evidence.exit_code})."
                ),
                classifier_name=self.name,
                recommended_action="retry_same",
            )
        return None


class DcgmXidFaultClassifier:
    """Priority 20: GPU XID / ECC / NVLink detector with hardware vs app-induced disambiguation."""

    name: str = "dcgm_xid"
    priority: int = 20

    def _extract_xid_and_nodes(
        self, evidence: FaultEvidence
    ) -> tuple[int | None, set[str], list[str]]:
        xid_code: int | None = None
        suspects: set[str] = set()
        refs: list[str] = []

        # 1. Authoritative DCGM sidecar health events
        for ev in evidence.sidecar_health_events:
            code_str = str(ev.get("code") or ev.get("event") or "").upper()
            node = str(ev.get("node") or "")
            raw_xid = ev.get("xid") or ev.get("xid_code")
            if (
                "DCGM_FR_XID_ERROR" in code_str
                or "DBE" in code_str
                or "ECC" in code_str
                or "NVLINK" in code_str
                or raw_xid is not None
            ):
                if raw_xid is not None:
                    xid_code = int(raw_xid)
                elif "DBE" in code_str or "ECC" in code_str:
                    xid_code = 48
                elif "NVLINK" in code_str:
                    xid_code = 74
                if node:
                    suspects.add(node)
                refs.append(f"dcgm:{code_str or f'xid:{xid_code}'}")

        # 2. Per-node dmesg snippets
        for node, snippet in evidence.dmesg_snippets.items():
            m = _XID_RE.search(snippet) or _XID_GENERIC_RE.search(snippet)
            if m:
                if xid_code is None:
                    xid_code = int(m.group(1))
                suspects.add(node)
                refs.append(f"dmesg:{node}:xid={m.group(1)}")

        # 3. stderr / stdout tail
        combined = f"{evidence.stderr_tail}\n{evidence.stdout_tail}"
        m_log = _XID_RE.search(combined)
        if m_log:
            if xid_code is None:
                xid_code = int(m_log.group(1))
            refs.append(f"log:xid={m_log.group(1)}")
            for host_match in _HOST_IN_XID_RE.finditer(combined):
                suspects.add(host_match.group(1))

        if xid_code is not None and not suspects and len(evidence.nodes) == 1:
            suspects.add(evidence.nodes[0])

        return xid_code, suspects, refs

    def classify(self, evidence: FaultEvidence) -> FaultDiagnosis | None:
        xid_code, suspects, refs = self._extract_xid_and_nodes(evidence)
        if xid_code is None:
            return None

        # Hardware / fabric XIDs: immediately retry and exclude suspect node(s)
        if xid_code in HARDWARE_XID_CODES:
            return FaultDiagnosis(
                fault_class=FaultClass.GPU_XID,
                confidence=0.98,
                retryable_hint=True,
                suspect_nodes=tuple(sorted(suspects)),
                summary=f"Hardware GPU XID {xid_code} detected on nodes {sorted(suspects)}.",
                classifier_name=self.name,
                xid_code=xid_code,
                recommended_action="retry_exclude_nodes" if suspects else "retry_same",
                evidence_refs=tuple(refs),
            )

        # App-induced XIDs (13, 31): retry once; demote to APP_ERROR if recurring elsewhere
        if xid_code in APP_INDUCED_XID_CODES:
            current_nodes = suspects or set(evidence.nodes)
            prior_same_xid = [
                d for d in evidence.prior_attempt_diagnoses if d.xid_code == xid_code
            ]
            if prior_same_xid:
                prior_nodes: set[str] = set()
                for pd in prior_same_xid:
                    prior_nodes.update(pd.suspect_nodes)
                    for ref in pd.evidence_refs:
                        if ref.startswith("node:"):
                            prior_nodes.add(ref.split(":", 1)[1])
                # Demote if it recurred on a different node (or after already retrying once)
                different_node = bool(
                    current_nodes and prior_nodes and current_nodes != prior_nodes
                )
                return FaultDiagnosis(
                    fault_class=FaultClass.APP_ERROR,
                    confidence=0.95,
                    retryable_hint=False,
                    suspect_nodes=(),
                    summary=(
                        f"App-induced GPU XID {xid_code} recurred across attempts "
                        f"({'different node' if different_node else 'repeat occurrence'}); "
                        "demoted to APP_ERROR to avoid excluding healthy nodes."
                    ),
                    classifier_name=self.name,
                    xid_code=xid_code,
                    recommended_action="fail_fast",
                    evidence_refs=tuple(refs),
                )

            node_refs = tuple(f"node:{n}" for n in sorted(current_nodes))
            return FaultDiagnosis(
                fault_class=FaultClass.GPU_XID,
                confidence=0.85,
                retryable_hint=True,
                suspect_nodes=(),
                summary=(
                    f"Potentially app-induced GPU XID {xid_code} on first occurrence; "
                    "allowing one retry without excluding healthy nodes."
                ),
                classifier_name=self.name,
                xid_code=xid_code,
                recommended_action="retry_same",
                evidence_refs=(*refs, *node_refs),
            )

        # Other XID codes: treat as GPU hardware fault conservatively
        return FaultDiagnosis(
            fault_class=FaultClass.GPU_XID,
            confidence=0.90,
            retryable_hint=True,
            suspect_nodes=tuple(sorted(suspects)),
            summary=f"GPU XID {xid_code} detected.",
            classifier_name=self.name,
            xid_code=xid_code,
            recommended_action="retry_exclude_nodes" if suspects else "retry_same",
            evidence_refs=tuple(refs),
        )


class NodeUnreachableFaultClassifier:
    """Priority 25: Detects dead nodes via scheduler states or missed heartbeat timeout."""

    name: str = "node_unreachable"
    priority: int = 25

    def classify(self, evidence: FaultEvidence) -> FaultDiagnosis | None:
        state_u = evidence.scheduler_state.upper()
        reason_u = evidence.scheduler_reason.upper()

        if (
            state_u in ("NODE_FAIL", "NODE_UNREACHABLE", "NODENOTREADY", "NODELOST")
            or "NODE_FAIL" in reason_u
            or "UNREACHABLE" in reason_u
            or "LOST BROKER" in reason_u
            or (
                evidence.heartbeat_age_sec is not None
                and evidence.heartbeat_age_sec > evidence.heartbeat_timeout_sec
            )
        ):
            return FaultDiagnosis(
                fault_class=FaultClass.NODE_UNREACHABLE,
                confidence=0.93,
                retryable_hint=True,
                suspect_nodes=evidence.nodes,
                summary=(
                    f"Node unreachable (state={evidence.scheduler_state!r}, "
                    f"heartbeat_age_sec={evidence.heartbeat_age_sec})."
                ),
                classifier_name=self.name,
                recommended_action="retry_exclude_nodes" if evidence.nodes else "retry_same",
            )
        return None


class NcclTimeoutFaultClassifier:
    """Priority 30: Detects NCCL collective timeouts and MPI fabric hangs."""

    name: str = "nccl"
    priority: int = 30

    def classify(self, evidence: FaultEvidence) -> FaultDiagnosis | None:
        combined = f"{evidence.stderr_tail}\n{evidence.stdout_tail}"
        m = _NCCL_TIMEOUT_RE.search(combined)
        if not m:
            return None

        suspects: set[str] = set()
        for hm in _NCCL_HOST_RE.finditer(combined):
            host = hm.group(1) or hm.group(2)
            if host:
                suspects.add(host)

        # Only exclude specifically identified failing hosts, never blindly exclude all nodes
        return FaultDiagnosis(
            fault_class=FaultClass.NCCL_TIMEOUT,
            confidence=0.94,
            retryable_hint=True,
            suspect_nodes=tuple(sorted(suspects)),
            summary=f"NCCL/fabric collective timeout matched: {m.group(1)!r}.",
            classifier_name=self.name,
            recommended_action="retry_exclude_nodes" if suspects else "retry_same",
            evidence_refs=(f"nccl:{m.group(1)}",),
        )


class OomFaultClassifier:
    """Priority 40: Detects host cgroup OOM and GPU CUDA/JAX OOM failures."""

    name: str = "oom"
    priority: int = 40

    def classify(self, evidence: FaultEvidence) -> FaultDiagnosis | None:
        state_u = evidence.scheduler_state.upper()
        combined = f"{evidence.stderr_tail}\n{evidence.stdout_tail}\n{evidence.scheduler_reason}"
        if (
            state_u in ("OUT_OF_MEMORY", "OOMKILLED")
            or _OOM_RE.search(combined)
            or (evidence.exit_code == 137 and "oom" in combined.lower())
        ):
            return FaultDiagnosis(
                fault_class=FaultClass.OOM,
                confidence=0.96,
                retryable_hint=False,
                suspect_nodes=(),
                summary="Out-of-memory failure detected (host cgroup or GPU memory exhaustion).",
                classifier_name=self.name,
                recommended_action="fail_fast",
            )
        return None


class AppErrorFaultClassifier:
    """Priority 80: Detects deterministic application crashes and user code errors."""

    name: str = "app_error"
    priority: int = 80

    def classify(self, evidence: FaultEvidence) -> FaultDiagnosis | None:
        combined = f"{evidence.stderr_tail}\n{evidence.stdout_tail}"
        has_crash_signal = evidence.exit_code in (134, 139) or evidence.signal_caught.upper() in (
            "SEGV",
            "SIGSEGV",
            "ABRT",
            "SIGABRT",
        )
        has_traceback = bool(_APP_ERROR_RE.search(combined))

        if (evidence.exit_code not in (None, 0)) and (has_crash_signal or has_traceback):
            return FaultDiagnosis(
                fault_class=FaultClass.APP_ERROR,
                confidence=0.88,
                retryable_hint=False,
                suspect_nodes=(),
                summary=(
                    f"Application error detected (exit_code={evidence.exit_code}, "
                    f"crash_signal={has_crash_signal})."
                ),
                classifier_name=self.name,
                recommended_action="fail_fast",
            )
        return None


class SchedulerCompositeClassifier:
    """RFC 001 `builtin.scheduler` alias combining walltime, Slurm, Flux, K8s, preemption, node."""

    name: str = "builtin.scheduler"
    priority: int = 10

    def __init__(self) -> None:
        self._sub: tuple[FaultClassifier, ...] = (
            WalltimeFaultClassifier(),
            SlurmFaultClassifier(),
            FluxFaultClassifier(),
            KubernetesFaultClassifier(),
            PreemptionSignalClassifier(),
            NodeUnreachableFaultClassifier(),
        )

    def classify(self, evidence: FaultEvidence) -> FaultDiagnosis | None:
        for clf in self._sub:
            diag = clf.classify(evidence)
            if diag is not None:
                return diag
        return None


class CompositeFaultClassifierChain:
    """Runs registered `FaultClassifier` plugins in deterministic `(priority, name)` order."""

    def __init__(
        self,
        classifiers: Sequence[FaultClassifier] | None = None,
        *,
        confidence_threshold: float = 0.7,
    ) -> None:
        if classifiers is None:
            classifiers = default_fault_classifiers()
        self.classifiers = tuple(sorted(classifiers, key=lambda c: (c.priority, c.name)))
        self.confidence_threshold = confidence_threshold

    def classify(self, evidence: FaultEvidence) -> FaultDiagnosis:
        """Return authoritative diagnosis, corroborating nodes or falling back to UNKNOWN."""
        matches: list[FaultDiagnosis] = []
        for clf in self.classifiers:
            diag = clf.classify(evidence)
            if diag is not None:
                matches.append(diag)

        if not matches:
            return FaultDiagnosis(
                fault_class=FaultClass.UNKNOWN,
                confidence=0.5,
                retryable_hint=False,
                suspect_nodes=(),
                summary=(
                    f"Unclassified failure (state={evidence.scheduler_state!r}, "
                    f"exit_code={evidence.exit_code})."
                ),
                classifier_name="fallback.unknown",
                recommended_action="fail_fast",
            )

        # Prefer highest-priority match meeting confidence threshold
        primary: FaultDiagnosis | None = None
        for diag in matches:
            if diag.confidence >= self.confidence_threshold:
                primary = diag
                break
        if primary is None:
            primary = max(matches, key=lambda d: d.confidence)

        # Merge corroborated suspect_nodes from hardware/sidecar classifiers for hardware faults
        if primary.fault_class in (
            FaultClass.GPU_XID,
            FaultClass.NCCL_TIMEOUT,
            FaultClass.NODE_UNREACHABLE,
        ):
            corroborated_nodes: set[str] = set(primary.suspect_nodes)
            extra_refs: list[str] = list(primary.evidence_refs)
            for other in matches:
                if other is primary:
                    continue
                if other.fault_class in (FaultClass.GPU_XID, FaultClass.NODE_UNREACHABLE):
                    corroborated_nodes.update(other.suspect_nodes)
                    extra_refs.extend(other.evidence_refs)
            if corroborated_nodes != set(primary.suspect_nodes):
                action: RecommendedAction = (
                    "retry_exclude_nodes"
                    if corroborated_nodes and primary.recommended_action != "fail_fast"
                    else primary.recommended_action
                )
                primary = replace(
                    primary,
                    suspect_nodes=tuple(sorted(corroborated_nodes)),
                    recommended_action=action,
                    evidence_refs=tuple(dict.fromkeys(extra_refs)),
                )

        return primary


def default_fault_classifiers() -> tuple[FaultClassifier, ...]:
    """Return canonical built-in classifier chain covering all 8 `FaultClass` values."""
    return (
        WalltimeFaultClassifier(),
        SlurmFaultClassifier(),
        FluxFaultClassifier(),
        KubernetesFaultClassifier(),
        PreemptionSignalClassifier(),
        DcgmXidFaultClassifier(),
        NodeUnreachableFaultClassifier(),
        NcclTimeoutFaultClassifier(),
        OomFaultClassifier(),
        AppErrorFaultClassifier(),
    )
