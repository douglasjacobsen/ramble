# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""CampaignPolicy implementations, SearcherPlugin adapters, and ASHA early-stopping (ADR-03)."""

from __future__ import annotations

import itertools
import math
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal, Protocol, runtime_checkable

from ramble.campaign.contracts import StateEvent, is_terminal_status
from ramble.campaign.graph import (
    ArtifactBinding,
    CampaignGraph,
    EarlyStopDecision,
    MetricsDelta,
    PolicyDecision,
    RunNode,
)
from ramble.ir import (
    ArtifactRefIR,
    CampaignIR,
    ExperimentIR,
    RunStatus,
    canonical_dumps,
    derive_static_run_id,
    generate_dynamic_run_id,
)


@runtime_checkable
class CampaignPolicy(Protocol):
    """Drives frontier generation, dynamic branching, and early stopping."""

    policy_name: str

    def initialize(self, campaign_ir: CampaignIR, graph: CampaignGraph) -> PolicyDecision:
        """Populate initial RunNodes."""
        ...

    def step(
        self,
        campaign_ir: CampaignIR,
        graph: CampaignGraph,
        new_events: Sequence[StateEvent],
        metrics_delta: MetricsDelta,
    ) -> PolicyDecision:
        """React to newly completed/failed/pruned runs; emit new RunNodes or mark done."""
        ...

    def on_mid_run_metric(
        self,
        run_id: str,
        attempt: int,
        step: int,
        metrics: dict[str, float],
        graph: CampaignGraph,
    ) -> EarlyStopDecision | None:
        """Evaluate live METRIC_STEP events for ASHA / Median / Hyperband pruning."""
        ...

    def dump_state(self) -> dict[str, Any]:
        """Serialize deterministic policy checkpoint for crash-safe resumption."""
        ...

    def load_state(self, state: dict[str, Any]) -> None:
        """Restore serialized policy state prior to step()."""
        ...


@runtime_checkable
class SearcherPlugin(Protocol):
    """Entry-point contract for `ramble.searchers` (Optuna, Ax, Grid, Random, Custom)."""

    def configure(
        self,
        search_space: dict[str, Any],
        objectives: list[dict[str, Any]],
        seed: int | None,
    ) -> None:
        """Configure search space, objectives, and RNG seed."""

    def ask(self, n: int = 1) -> list[tuple[str, dict[str, Any]]]:
        """Propose up to n `(trial_id, params)` tuples."""

    def tell(self, trial_id: str, status: RunStatus, metrics: dict[str, float]) -> None:
        """Report terminal outcome for trial_id."""

    def report_intermediate(self, trial_id: str, step: int, value: float) -> bool:
        """Report intermediate metric value; return True to prune."""

    def dump_state(self) -> dict[str, Any]:
        """Serialize searcher state."""

    def load_state(self, state: dict[str, Any]) -> None:
        """Restore searcher state."""


# ---------------------------------------------------------------------------
# Built-In Pure-Python Searchers & Optional Optuna Adapter
# ---------------------------------------------------------------------------


def _serialize_rng_state(state: tuple[Any, ...]) -> list[Any]:
    version, internal, gauss_next = state
    return [int(version), list(internal), gauss_next]


def _deserialize_rng_state(raw: Sequence[Any]) -> tuple[Any, ...]:
    return (int(raw[0]), tuple(int(x) for x in raw[1]), raw[2])


class RandomSearcher:
    """Pure-Python stdlib random hyperparameter searcher with exact state checkpointing.

    Supports parameter specs:
      - ``{"type": "float", "low": a, "high": b, "log": bool}``
      - ``{"type": "int", "low": a, "high": b, "step": 1, "log": bool}``
      - ``{"type": "categorical", "choices": [...]}`` (or bare list ``[...]``)
    """

    def __init__(self, seed: int | None = None) -> None:
        self._search_space: dict[str, Any] = {}
        self._objectives: list[dict[str, Any]] = []
        self._seed: int | None = seed
        self._rng = random.Random(seed)
        self._next_trial_idx = 0
        self._history: dict[str, dict[str, Any]] = {}

    def configure(
        self,
        search_space: dict[str, Any],
        objectives: list[dict[str, Any]],
        seed: int | None,
    ) -> None:
        self._search_space = dict(search_space)
        self._objectives = list(objectives)
        if seed is not None:
            self._seed = seed
        self._rng = random.Random(self._seed)

    def _sample_param(self, spec: Any) -> Any:
        if isinstance(spec, (list, tuple)):
            return self._rng.choice(list(spec))
        if not isinstance(spec, Mapping):
            return spec
        ptype = str(spec.get("type", "categorical")).lower()
        if ptype in ("categorical", "choice"):
            choices = list(spec.get("choices", spec.get("values", [])))
            if not choices:
                raise ValueError(f"Empty choices in search space spec: {spec}")
            return self._rng.choice(choices)
        if ptype == "float":
            low = float(spec["low"])
            high = float(spec["high"])
            if bool(spec.get("log", False)):
                if low <= 0.0 or high <= 0.0:
                    raise ValueError("Log-uniform float bounds must be > 0")
                return math.exp(self._rng.uniform(math.log(low), math.log(high)))
            return self._rng.uniform(low, high)
        if ptype == "int":
            low_i = int(spec["low"])
            high_i = int(spec["high"])
            step = int(spec.get("step", 1))
            if bool(spec.get("log", False)):
                if low_i <= 0 or high_i <= 0:
                    raise ValueError("Log-uniform int bounds must be > 0")
                sampled = math.exp(self._rng.uniform(math.log(low_i), math.log(high_i)))
                return max(low_i, min(high_i, int(round(sampled))))
            choices_i = list(range(low_i, high_i + 1, max(1, step)))
            return self._rng.choice(choices_i)
        raise ValueError(f"Unsupported search space parameter type: {ptype!r}")

    def ask(self, n: int = 1) -> list[tuple[str, dict[str, Any]]]:
        trials: list[tuple[str, dict[str, Any]]] = []
        for _ in range(max(0, n)):
            trial_id = f"trial_{self._next_trial_idx:05d}"
            self._next_trial_idx += 1
            params = {
                key: self._sample_param(self._search_space[key])
                for key in sorted(self._search_space.keys())
            }
            self._history[trial_id] = {"params": params, "status": None, "metrics": {}}
            trials.append((trial_id, params))
        return trials

    def tell(self, trial_id: str, status: RunStatus, metrics: dict[str, float]) -> None:
        entry = self._history.setdefault(trial_id, {"params": {}, "status": None, "metrics": {}})
        entry["status"] = RunStatus(status).value
        entry["metrics"] = dict(metrics)

    def report_intermediate(self, trial_id: str, step: int, value: float) -> bool:
        return False

    def dump_state(self) -> dict[str, Any]:
        return {
            "kind": "random",
            "seed": self._seed,
            "next_trial_idx": self._next_trial_idx,
            "rng_state": _serialize_rng_state(self._rng.getstate()),
            "history": self._history,
        }

    def load_state(self, state: dict[str, Any]) -> None:
        if not state:
            return
        self._seed = state.get("seed", self._seed)
        self._next_trial_idx = int(state.get("next_trial_idx", 0))
        if "rng_state" in state:
            self._rng.setstate(_deserialize_rng_state(state["rng_state"]))
        self._history = dict(state.get("history", {}))


class GridSearcher:
    """Deterministic pure-Python Cartesian grid searcher."""

    def __init__(self) -> None:
        self._grid: list[dict[str, Any]] = []
        self._cursor = 0
        self._history: dict[str, dict[str, Any]] = {}

    def configure(
        self,
        search_space: dict[str, Any],
        objectives: list[dict[str, Any]],
        seed: int | None,
    ) -> None:
        keys = sorted(search_space.keys())
        value_lists: list[list[Any]] = []
        for key in keys:
            spec = search_space[key]
            if isinstance(spec, (list, tuple)):
                value_lists.append(list(spec))
            elif isinstance(spec, Mapping):
                if "choices" in spec or "values" in spec:
                    value_lists.append(list(spec.get("choices", spec.get("values", []))))
                elif spec.get("type") == "int":
                    step = int(spec.get("step", 1))
                    value_lists.append(
                        list(range(int(spec["low"]), int(spec["high"]) + 1, max(1, step)))
                    )
                elif spec.get("type") == "float":
                    num = int(spec.get("num", 5))
                    low = float(spec["low"])
                    high = float(spec["high"])
                    if num <= 1:
                        value_lists.append([low])
                    elif bool(spec.get("log", False)):
                        lo_l, hi_l = math.log(low), math.log(high)
                        value_lists.append(
                            [math.exp(lo_l + (hi_l - lo_l) * i / (num - 1)) for i in range(num)]
                        )
                    else:
                        value_lists.append(
                            [low + (high - low) * i / (num - 1) for i in range(num)]
                        )
                else:
                    value_lists.append([spec])
            else:
                value_lists.append([spec])
        self._grid = [dict(zip(keys, combo)) for combo in itertools.product(*value_lists)]
        self._cursor = 0

    def ask(self, n: int = 1) -> list[tuple[str, dict[str, Any]]]:
        trials: list[tuple[str, dict[str, Any]]] = []
        for _ in range(max(0, n)):
            if self._cursor >= len(self._grid):
                break
            trial_id = f"grid_{self._cursor:05d}"
            params = dict(self._grid[self._cursor])
            self._cursor += 1
            self._history[trial_id] = {"params": params, "status": None, "metrics": {}}
            trials.append((trial_id, params))
        return trials

    def tell(self, trial_id: str, status: RunStatus, metrics: dict[str, float]) -> None:
        entry = self._history.setdefault(trial_id, {"params": {}, "status": None, "metrics": {}})
        entry["status"] = RunStatus(status).value
        entry["metrics"] = dict(metrics)

    def report_intermediate(self, trial_id: str, step: int, value: float) -> bool:
        return False

    def dump_state(self) -> dict[str, Any]:
        return {"kind": "grid", "cursor": self._cursor, "history": self._history}

    def load_state(self, state: dict[str, Any]) -> None:
        if not state:
            return
        self._cursor = int(state.get("cursor", 0))
        self._history = dict(state.get("history", {}))


class OptunaSearcher:
    """Optional Optuna adapter (`ramble[hpo]`) conforming to SearcherPlugin."""

    def __init__(
        self,
        *,
        sampler: str = "TPESampler",
        storage: str | None = None,
        study_name: str | None = None,
    ) -> None:
        self._sampler_name = sampler
        self._storage = storage
        self._study_name = study_name
        self._search_space: dict[str, Any] = {}
        self._objectives: list[dict[str, Any]] = []
        self._seed: int | None = None
        self._study: Any = None
        self._active_trials: dict[str, Any] = {}
        self._ledger: list[dict[str, Any]] = []

    def _import_optuna(self) -> Any:
        try:
            import optuna  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "OptunaSearcher requires optional dependency 'optuna'. "
                "Install with: pip install 'ramble[hpo]'"
            ) from exc
        return optuna

    def configure(
        self,
        search_space: dict[str, Any],
        objectives: list[dict[str, Any]],
        seed: int | None,
    ) -> None:
        optuna = self._import_optuna()
        self._search_space = dict(search_space)
        self._objectives = list(objectives)
        self._seed = seed
        sampler_cls = getattr(optuna.samplers, self._sampler_name, optuna.samplers.TPESampler)
        sampler = sampler_cls(seed=seed)
        directions = [
            "minimize" if str(o.get("direction", "minimize")).startswith("min") else "maximize"
            for o in (objectives or [{"direction": "minimize"}])
        ]
        if len(directions) == 1:
            self._study = optuna.create_study(
                study_name=self._study_name,
                storage=self._storage,
                direction=directions[0],
                sampler=sampler,
                load_if_exists=True,
            )
        else:
            self._study = optuna.create_study(
                study_name=self._study_name,
                storage=self._storage,
                directions=directions,
                sampler=sampler,
                load_if_exists=True,
            )

    def ask(self, n: int = 1) -> list[tuple[str, dict[str, Any]]]:
        if self._study is None:
            raise RuntimeError("OptunaSearcher.configure() must be called before ask()")
        out: list[tuple[str, dict[str, Any]]] = []
        for _ in range(max(0, n)):
            trial = self._study.ask()
            params: dict[str, Any] = {}
            for key in sorted(self._search_space.keys()):
                spec = self._search_space[key]
                if isinstance(spec, (list, tuple)):
                    params[key] = trial.suggest_categorical(key, list(spec))
                elif isinstance(spec, Mapping):
                    ptype = str(spec.get("type", "categorical")).lower()
                    if ptype == "float":
                        params[key] = trial.suggest_float(
                            key,
                            float(spec["low"]),
                            float(spec["high"]),
                            log=bool(spec.get("log", False)),
                        )
                    elif ptype == "int":
                        params[key] = trial.suggest_int(
                            key,
                            int(spec["low"]),
                            int(spec["high"]),
                            step=int(spec.get("step", 1)),
                            log=bool(spec.get("log", False)),
                        )
                    else:
                        params[key] = trial.suggest_categorical(
                            key, list(spec.get("choices", spec.get("values", [])))
                        )
                else:
                    params[key] = spec
            trial_id = f"optuna_{trial.number:05d}"
            self._active_trials[trial_id] = trial
            out.append((trial_id, params))
        return out

    def tell(self, trial_id: str, status: RunStatus, metrics: dict[str, float]) -> None:
        optuna = self._import_optuna()
        trial = self._active_trials.pop(trial_id, None)
        if trial is None or self._study is None:
            return
        st = RunStatus(status)
        if st == RunStatus.EARLY_STOPPED:
            self._study.tell(trial, state=optuna.trial.TrialState.PRUNED)
        elif st in (RunStatus.FAILED, RunStatus.CANCELED):
            self._study.tell(trial, state=optuna.trial.TrialState.FAIL)
        else:
            vals = [
                float(metrics[o["metric"]]) for o in self._objectives if o["metric"] in metrics
            ]
            if not vals:
                self._study.tell(trial, state=optuna.trial.TrialState.FAIL)
            elif len(vals) == 1:
                self._study.tell(trial, vals[0])
            else:
                self._study.tell(trial, vals)
        self._ledger.append({"trial_id": trial_id, "status": st.value, "metrics": dict(metrics)})

    def report_intermediate(self, trial_id: str, step: int, value: float) -> bool:
        trial = self._active_trials.get(trial_id)
        if trial is None:
            return False
        trial.report(float(value), int(step))
        return bool(trial.should_prune())

    def dump_state(self) -> dict[str, Any]:
        return {
            "kind": "optuna",
            "storage": self._storage,
            "study_name": self._study_name,
            "seed": self._seed,
            "ledger": list(self._ledger),
        }

    def load_state(self, state: dict[str, Any]) -> None:
        if not state:
            return
        self._ledger = list(state.get("ledger", []))


# ---------------------------------------------------------------------------
# Pure-Python ASHA Early-Stopping Rung Evaluator
# ---------------------------------------------------------------------------


class AshaPruner:
    """Asynchronous Successive Halving Algorithm (ASHA) rung evaluator.

    Computes geometric rungs ``min_resource * reduction_factor**k <= max_resource`` and
    prunes a trial at rung ``r`` when enough trials have reported at rung ``r`` and the
    trial falls outside the top ``1 / reduction_factor`` fraction.
    """

    def __init__(
        self,
        *,
        metric: str,
        mode: Literal["min", "max"] = "min",
        min_resource: int = 1,
        max_resource: int = 100,
        reduction_factor: int = 2,
        min_trials_at_rung: int | None = None,
        grace_period_sec: int = 60,
    ) -> None:
        if min_resource < 1:
            raise ValueError("min_resource must be >= 1")
        if max_resource < min_resource:
            raise ValueError("max_resource must be >= min_resource")
        if reduction_factor < 2:
            raise ValueError("reduction_factor must be >= 2")
        self.metric = metric
        self.mode: Literal["min", "max"] = mode
        self.min_resource = min_resource
        self.max_resource = max_resource
        self.reduction_factor = reduction_factor
        self.min_trials_at_rung = (
            min_trials_at_rung if min_trials_at_rung is not None else reduction_factor
        )
        self.grace_period_sec = grace_period_sec
        self.rungs: tuple[int, ...] = self._compute_rungs()
        self._rung_records: dict[int, dict[str, float]] = {r: {} for r in self.rungs}
        self._pruned: set[str] = set()

    def _compute_rungs(self) -> tuple[int, ...]:
        rungs: list[int] = []
        r = self.min_resource
        while r <= self.max_resource:
            rungs.append(r)
            r *= self.reduction_factor
        return tuple(rungs)

    def evaluate(
        self,
        run_id: str,
        attempt: int,
        step: int,
        metrics: Mapping[str, float],
    ) -> EarlyStopDecision | None:
        """Record intermediate metric and return EarlyStopDecision if pruned at a rung."""
        if run_id in self._pruned or self.metric not in metrics:
            return None
        val = float(metrics[self.metric])
        if math.isnan(val):
            self._pruned.add(run_id)
            return EarlyStopDecision(
                run_id=run_id,
                attempt=attempt,
                reason=f"asha_nan_metric_{self.metric}_step_{step}",
                graceful=True,
                grace_period_sec=self.grace_period_sec,
            )

        # Match exact rung or highest crossed rung not yet recorded for this trial
        crossed = [r for r in self.rungs if r < self.max_resource and step >= r]
        if not crossed:
            return None

        target_rung: int | None = None
        for rung in crossed:
            if run_id not in self._rung_records[rung]:
                target_rung = rung
                break
        if target_rung is None:
            return None

        records = self._rung_records[target_rung]
        records[run_id] = val
        if len(records) < self.min_trials_at_rung:
            return None

        # Determine top 1/reduction_factor threshold
        values = sorted(records.values(), reverse=(self.mode == "max"))
        n_keep = max(1, len(values) // self.reduction_factor)
        cutoff = values[n_keep - 1]
        should_prune = (val > cutoff) if self.mode == "min" else (val < cutoff)
        if should_prune:
            self._pruned.add(run_id)
            return EarlyStopDecision(
                run_id=run_id,
                attempt=attempt,
                reason=f"asha_rung_{target_rung}_pruned",
                graceful=True,
                grace_period_sec=self.grace_period_sec,
            )
        return None

    def dump_state(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "mode": self.mode,
            "min_resource": self.min_resource,
            "max_resource": self.max_resource,
            "reduction_factor": self.reduction_factor,
            "min_trials_at_rung": self.min_trials_at_rung,
            "grace_period_sec": self.grace_period_sec,
            "rung_records": {str(r): dict(rec) for r, rec in self._rung_records.items()},
            "pruned": sorted(self._pruned),
        }

    def load_state(self, state: dict[str, Any]) -> None:
        if not state:
            return
        raw_rungs = state.get("rung_records", {})
        for r in self.rungs:
            self._rung_records[r] = {
                str(k): float(v) for k, v in raw_rungs.get(str(r), {}).items()
            }
        self._pruned = {str(x) for x in state.get("pruned", ())}


# ---------------------------------------------------------------------------
# Built-In CampaignPolicy Implementations
# ---------------------------------------------------------------------------


class StaticMatrixPolicy:
    """v1 parity policy: emits 100% of experiments into F_0 with optional human review gate."""

    policy_name = "static_matrix"

    def __init__(self, *, pause_for_review: bool = False) -> None:
        self.pause_for_review = pause_for_review

    def initialize(self, campaign_ir: CampaignIR, graph: CampaignGraph) -> PolicyDecision:
        nodes = tuple(
            RunNode(
                run_id=exp.run_id,
                experiment=exp,
                stage_id=exp.stage_name,
                parent_run_id=exp.parent_run_id,
                tags=dict(exp.tags),
            )
            for exp in campaign_ir.experiments
        )
        return PolicyDecision(
            new_nodes=nodes,
            pause_for_review=self.pause_for_review,
            done=len(nodes) == 0,
        )

    def step(
        self,
        campaign_ir: CampaignIR,
        graph: CampaignGraph,
        new_events: Sequence[StateEvent],
        metrics_delta: MetricsDelta,
    ) -> PolicyDecision:
        return PolicyDecision(done=graph.all_terminal())

    def on_mid_run_metric(
        self,
        run_id: str,
        attempt: int,
        step: int,
        metrics: dict[str, float],
        graph: CampaignGraph,
    ) -> EarlyStopDecision | None:
        return None

    def dump_state(self) -> dict[str, Any]:
        return {"pause_for_review": self.pause_for_review}

    def load_state(self, state: dict[str, Any]) -> None:
        if "pause_for_review" in state:
            self.pause_for_review = bool(state["pause_for_review"])


class StaticDagPolicy:
    """Multi-stage static DAG policy supporting ArtifactBindings and wave batching."""

    policy_name = "static_dag"

    def __init__(
        self,
        *,
        wave_batching: Literal["opportunistic", "stage_barrier"] = "opportunistic",
        pause_for_review: bool = False,
        extra_bindings: Mapping[str, Sequence[ArtifactBinding]] | None = None,
    ) -> None:
        self.wave_batching = wave_batching
        self.pause_for_review = pause_for_review
        self._extra_bindings: dict[str, tuple[ArtifactBinding, ...]] = {
            rid: tuple(bs) for rid, bs in (extra_bindings or {}).items()
        }

    def initialize(self, campaign_ir: CampaignIR, graph: CampaignGraph) -> PolicyDecision:
        deps_by_downstream: dict[str, list[str]] = {}
        bindings_by_downstream: dict[str, list[ArtifactBinding]] = {}

        for edge in campaign_ir.dependency_edges:
            deps_by_downstream.setdefault(edge.downstream_run_id, []).append(edge.upstream_run_id)
            for input_key, spec in edge.artifact_bindings.items():
                # Spec format: "role" | "role:selector" | "role:selector:optional"
                parts = spec.split(":")
                role = parts[0]
                selector = parts[1] if len(parts) >= 2 and parts[1] else "latest"
                required = not (len(parts) >= 3 and parts[2] == "optional")
                bindings_by_downstream.setdefault(edge.downstream_run_id, []).append(
                    ArtifactBinding(
                        input_key=input_key,
                        source_run_ids=(edge.upstream_run_id,),
                        role=role,
                        selector=selector,
                        required=required,
                    )
                )

        # Merge multiple edges sharing the same (input_key, role, selector, required) into fan-in
        merged_bindings: dict[str, tuple[ArtifactBinding, ...]] = {}
        for rid, b_list in bindings_by_downstream.items():
            grouped: dict[tuple[str, str, str, bool], list[str]] = {}
            for b in b_list:
                gkey = (b.input_key, b.role, b.selector, b.required)
                grouped.setdefault(gkey, []).extend(b.source_run_ids)
            merged_bindings[rid] = tuple(
                ArtifactBinding(
                    input_key=gkey[0],
                    source_run_ids=tuple(dict.fromkeys(srcs)),
                    role=gkey[1],
                    selector=gkey[2],
                    required=gkey[3],
                )
                for gkey, srcs in grouped.items()
            )

        # Topologically order experiments so add_node sees dependencies first
        exp_by_id = {e.run_id: e for e in campaign_ir.experiments}
        in_deg = {rid: len(deps_by_downstream.get(rid, ())) for rid in exp_by_id}
        children: dict[str, list[str]] = {rid: [] for rid in exp_by_id}
        for dst, srcs in deps_by_downstream.items():
            for src in srcs:
                if src in children:
                    children[src].append(dst)

        queue = sorted(rid for rid, deg in in_deg.items() if deg == 0)
        ordered_ids: list[str] = []
        while queue:
            cur = queue.pop(0)
            ordered_ids.append(cur)
            for nxt in sorted(children.get(cur, ())):
                in_deg[nxt] -= 1
                if in_deg[nxt] == 0:
                    queue.append(nxt)
                    queue.sort()

        if len(ordered_ids) != len(exp_by_id):
            raise ValueError("Cycle detected in CampaignIR.dependency_edges")

        nodes: list[RunNode] = []
        for rid in ordered_ids:
            exp = exp_by_id[rid]
            deps = tuple(dict.fromkeys(deps_by_downstream.get(rid, ())))
            bindings = merged_bindings.get(rid, ()) + self._extra_bindings.get(rid, ())
            nodes.append(
                RunNode(
                    run_id=rid,
                    experiment=exp,
                    stage_id=exp.stage_name,
                    depends_on=deps,
                    input_bindings=bindings,
                    parent_run_id=exp.parent_run_id or (deps[0] if len(deps) == 1 else None),
                    tags=dict(exp.tags),
                )
            )
        return PolicyDecision(
            new_nodes=tuple(nodes),
            pause_for_review=self.pause_for_review,
            done=len(nodes) == 0,
        )

    def step(
        self,
        campaign_ir: CampaignIR,
        graph: CampaignGraph,
        new_events: Sequence[StateEvent],
        metrics_delta: MetricsDelta,
    ) -> PolicyDecision:
        return PolicyDecision(done=graph.all_terminal())

    def on_mid_run_metric(
        self,
        run_id: str,
        attempt: int,
        step: int,
        metrics: dict[str, float],
        graph: CampaignGraph,
    ) -> EarlyStopDecision | None:
        return None

    def dump_state(self) -> dict[str, Any]:
        return {
            "wave_batching": self.wave_batching,
            "pause_for_review": self.pause_for_review,
        }

    def load_state(self, state: dict[str, Any]) -> None:
        if not state:
            return
        if "wave_batching" in state:
            self.wave_batching = state["wave_batching"]
        if "pause_for_review" in state:
            self.pause_for_review = bool(state["pause_for_review"])


class AsyncHpoPolicy:
    """Asynchronous HPO policy wrapping a SearcherPlugin and optional AshaPruner."""

    policy_name = "async_hpo"

    def __init__(
        self,
        *,
        template_experiment: ExperimentIR,
        searcher: SearcherPlugin,
        search_space: Mapping[str, Any],
        objectives: Sequence[Mapping[str, Any]],
        max_trials: int,
        max_concurrency: int = 4,
        seed: int | None = None,
        pruner: AshaPruner | None = None,
        stage_id: str = "hpo",
    ) -> None:
        self.template_experiment = template_experiment
        self.searcher = searcher
        self.search_space = dict(search_space)
        self.objectives = [dict(o) for o in objectives]
        self.max_trials = max_trials
        self.max_concurrency = max_concurrency
        self.seed = seed
        self.pruner = pruner
        self.stage_id = stage_id
        self._trials_spawned = 0
        self._told_runs: set[str] = set()
        self._run_to_trial: dict[str, str] = {}
        self._configured = False

    def _ensure_configured(self) -> None:
        if not self._configured:
            self.searcher.configure(self.search_space, self.objectives, self.seed)
            self._configured = True

    def _spawn_trials(self, campaign_ir: CampaignIR, count: int) -> list[RunNode]:
        remaining = max(0, self.max_trials - self._trials_spawned)
        to_ask = min(count, remaining)
        if to_ask <= 0:
            return []
        proposals = self.searcher.ask(to_ask)
        nodes: list[RunNode] = []
        base_name = (
            self.template_experiment.name
            or self.template_experiment.workload.name
            or self.stage_id
        )
        for trial_id, trial_params in proposals:
            self._trials_spawned += 1
            run_id = generate_dynamic_run_id(name=base_name, trial_index=self._trials_spawned)
            merged_params = dict(self.template_experiment.params)
            merged_params.update(trial_params)
            exp = replace(
                self.template_experiment,
                campaign_id=campaign_ir.campaign_id,
                run_id=run_id,
                name=f"{base_name}_t{self._trials_spawned:04d}",
                params=merged_params,
                stage_name=self.stage_id,
            )
            self._run_to_trial[run_id] = trial_id
            nodes.append(
                RunNode(
                    run_id=run_id,
                    experiment=exp,
                    stage_id=self.stage_id,
                    tags={"hpo_trial_id": trial_id},
                )
            )
        return nodes

    def initialize(self, campaign_ir: CampaignIR, graph: CampaignGraph) -> PolicyDecision:
        self._ensure_configured()
        initial_k = min(self.max_concurrency, self.max_trials)
        new_nodes = self._spawn_trials(campaign_ir, initial_k)
        return PolicyDecision(new_nodes=tuple(new_nodes), done=len(new_nodes) == 0)

    def step(
        self,
        campaign_ir: CampaignIR,
        graph: CampaignGraph,
        new_events: Sequence[StateEvent],
        metrics_delta: MetricsDelta,
    ) -> PolicyDecision:
        self._ensure_configured()

        # Report all newly terminal trials to searcher (including EARLY_STOPPED / FAILED)
        for node in graph.nodes():
            if node.run_id in self._told_runs:
                continue
            if is_terminal_status(node.status):
                trial_id = self._run_to_trial.get(node.run_id, node.run_id)
                metrics = dict(metrics_delta.completed_summaries.get(node.run_id, {}))
                if not metrics and node.run_id in metrics_delta.latest_steps:
                    steps = metrics_delta.latest_steps[node.run_id]
                    if steps:
                        metrics = dict(steps[-1][1])
                self.searcher.tell(trial_id, node.status, metrics)
                self._told_runs.add(node.run_id)

        # Immediately refill free concurrency slots without blocking on stragglers
        in_flight = sum(1 for n in graph.nodes() if not is_terminal_status(n.status))
        slots_available = max(0, self.max_concurrency - in_flight)
        new_nodes = self._spawn_trials(campaign_ir, slots_available)

        all_spawned_or_exhausted = self._trials_spawned >= self.max_trials or (
            slots_available > 0 and not new_nodes
        )
        done = all_spawned_or_exhausted and not new_nodes and graph.all_terminal()
        return PolicyDecision(new_nodes=tuple(new_nodes), done=done)

    def on_mid_run_metric(
        self,
        run_id: str,
        attempt: int,
        step: int,
        metrics: dict[str, float],
        graph: CampaignGraph,
    ) -> EarlyStopDecision | None:
        if self.pruner is not None:
            decision = self.pruner.evaluate(run_id, attempt, step, metrics)
            if decision is not None:
                return decision
        trial_id = self._run_to_trial.get(run_id, run_id)
        if self.objectives:
            primary_metric = self.objectives[0].get("metric")
            if primary_metric and primary_metric in metrics:
                if self.searcher.report_intermediate(
                    trial_id, step, float(metrics[primary_metric])
                ):
                    return EarlyStopDecision(
                        run_id=run_id,
                        attempt=attempt,
                        reason=f"searcher_pruned_step_{step}",
                        graceful=True,
                    )
        return None

    def dump_state(self) -> dict[str, Any]:
        return {
            "trials_spawned": self._trials_spawned,
            "told_runs": sorted(self._told_runs),
            "run_to_trial": dict(self._run_to_trial),
            "searcher_state": self.searcher.dump_state(),
            "pruner_state": self.pruner.dump_state() if self.pruner is not None else None,
        }

    def load_state(self, state: dict[str, Any]) -> None:
        self._ensure_configured()
        if not state:
            return
        self._trials_spawned = int(state.get("trials_spawned", 0))
        self._told_runs = {str(x) for x in state.get("told_runs", ())}
        self._run_to_trial = {str(k): str(v) for k, v in state.get("run_to_trial", {}).items()}
        if state.get("searcher_state"):
            self.searcher.load_state(state["searcher_state"])
        if self.pruner is not None and state.get("pruner_state"):
            self.pruner.load_state(state["pruner_state"])


# ---------------------------------------------------------------------------
# Event-Sourced Deterministic Replay Coroutine Policy (Tier 3 @camp.workflow)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WorkflowRunResult:
    """Cached outcome of a settled run returned immediately on coroutine replay."""

    run_id: str
    status: RunStatus
    metrics: dict[str, float] = field(default_factory=dict)
    artifacts: tuple[ArtifactRefIR, ...] = ()
    params: dict[str, Any] = field(default_factory=dict)


class AwaitFrontierInterrupt(Exception):
    """Control-flow interrupt suspending a workflow function until a frontier settles."""

    def __init__(self, new_nodes: Sequence[RunNode]) -> None:
        super().__init__(f"Awaiting {len(new_nodes)} workflow run(s)")
        self.new_nodes: tuple[RunNode, ...] = tuple(new_nodes)


class WorkflowContext:
    """Deterministic event-sourced replay handle passed to Tier 3 `@camp.workflow` functions."""

    def __init__(
        self,
        campaign_ir: CampaignIR,
        graph: CampaignGraph,
        metrics_by_run: Mapping[str, Mapping[str, float]],
        artifacts_by_run: Mapping[str, Sequence[ArtifactRefIR]],
    ) -> None:
        self.campaign_ir = campaign_ir
        self._graph = graph
        self._metrics_by_run = metrics_by_run
        self._artifacts_by_run = artifacts_by_run
        self._call_site_seq = 0

    def _derive_run_id(
        self,
        stage_name: str,
        canonical_args: Any,
        *,
        template: ExperimentIR | None = None,
        map_index: int | None = None,
    ) -> tuple[str, str]:
        """Derive a deterministic, human-readable `<slug>-t<04d>-<8hex>` run_id for replay."""
        self._call_site_seq += 1
        base_label = stage_name
        if (not base_label or base_label in ("step", "map")) and template is not None:
            base_label = template.name or template.workload.name or stage_name or "step"
        if map_index is not None:
            exp_name = f"{base_label}.{map_index}"
            slug_label = f"{base_label}.{map_index}-t{self._call_site_seq:04d}"
        else:
            exp_name = f"{base_label}_t{self._call_site_seq:04d}"
            slug_label = f"{base_label}-t{self._call_site_seq:04d}"
        args_json = canonical_dumps(canonical_args)
        scope_key = f"{self.campaign_ir.campaign_id}:{self._call_site_seq}:{args_json}"
        return derive_static_run_id(scope_key, slug_label), exp_name

    def submit(
        self,
        template: ExperimentIR,
        params: Mapping[str, Any] | None = None,
        *,
        stage_name: str = "step",
        depends_on: Sequence[str] = (),
        input_bindings: Sequence[ArtifactBinding] = (),
        priority: int = 0,
    ) -> WorkflowRunResult:
        """Submit a single experiment or return its cached result if already terminal."""
        merged_params = dict(template.params)
        if params:
            merged_params.update(params)
        run_id, exp_name = self._derive_run_id(stage_name, merged_params, template=template)

        if run_id in self._graph:
            node = self._graph.get_node(run_id)
            if is_terminal_status(node.status):
                return WorkflowRunResult(
                    run_id=run_id,
                    status=node.status,
                    metrics=dict(self._metrics_by_run.get(run_id, {})),
                    artifacts=tuple(self._artifacts_by_run.get(run_id, ())),
                    params=dict(node.experiment.params),
                )
            raise AwaitFrontierInterrupt(())

        exp = replace(
            template,
            campaign_id=self.campaign_ir.campaign_id,
            run_id=run_id,
            name=exp_name,
            params=merged_params,
            stage_name=stage_name,
        )
        node = RunNode(
            run_id=run_id,
            experiment=exp,
            stage_id=stage_name,
            depends_on=tuple(depends_on),
            input_bindings=tuple(input_bindings),
            priority=priority,
        )
        raise AwaitFrontierInterrupt((node,))

    def map(
        self,
        template: ExperimentIR,
        param_items: Sequence[Mapping[str, Any]],
        *,
        stage_name: str = "map",
        depends_on: Sequence[str] = (),
        priority: int = 0,
    ) -> list[WorkflowRunResult]:
        """Submit a batch of parallel experiments as one frontier or return all settled results."""
        pending_nodes: list[RunNode] = []
        results: list[WorkflowRunResult] = []
        waiting_existing = False

        for idx, item_params in enumerate(param_items):
            merged_params = dict(template.params)
            merged_params.update(item_params)
            run_id, exp_name = self._derive_run_id(
                stage_name, merged_params, template=template, map_index=idx
            )
            if run_id in self._graph:
                node = self._graph.get_node(run_id)
                if is_terminal_status(node.status):
                    results.append(
                        WorkflowRunResult(
                            run_id=run_id,
                            status=node.status,
                            metrics=dict(self._metrics_by_run.get(run_id, {})),
                            artifacts=tuple(self._artifacts_by_run.get(run_id, ())),
                            params=dict(node.experiment.params),
                        )
                    )
                else:
                    waiting_existing = True
            else:
                exp = replace(
                    template,
                    campaign_id=self.campaign_ir.campaign_id,
                    run_id=run_id,
                    name=exp_name,
                    params=merged_params,
                    stage_name=stage_name,
                )
                pending_nodes.append(
                    RunNode(
                        run_id=run_id,
                        experiment=exp,
                        stage_id=stage_name,
                        depends_on=tuple(depends_on),
                        priority=priority,
                    )
                )

        if pending_nodes or waiting_existing:
            raise AwaitFrontierInterrupt(pending_nodes)
        return results


class WorkflowCoroutinePolicy:
    """Executes a user Python workflow function via deterministic event-sourced replay."""

    policy_name = "workflow_coroutine"

    def __init__(
        self,
        workflow_fn: Callable[[WorkflowContext], Any],
        *,
        artifacts_provider: Callable[[], Mapping[str, Sequence[ArtifactRefIR]]] | None = None,
    ) -> None:
        self._workflow_fn = workflow_fn
        self._artifacts_provider = artifacts_provider
        self._metrics_cache: dict[str, dict[str, float]] = {}
        self.return_value: Any = None
        self._finished = False

    def _replay(self, campaign_ir: CampaignIR, graph: CampaignGraph) -> PolicyDecision:
        if self._finished:
            return PolicyDecision(done=graph.all_terminal())
        artifacts = self._artifacts_provider() if self._artifacts_provider else {}
        ctx = WorkflowContext(campaign_ir, graph, self._metrics_cache, artifacts)
        try:
            self.return_value = self._workflow_fn(ctx)
        except AwaitFrontierInterrupt as intr:
            return PolicyDecision(new_nodes=intr.new_nodes, done=False)
        self._finished = True
        return PolicyDecision(done=graph.all_terminal())

    def initialize(self, campaign_ir: CampaignIR, graph: CampaignGraph) -> PolicyDecision:
        return self._replay(campaign_ir, graph)

    def step(
        self,
        campaign_ir: CampaignIR,
        graph: CampaignGraph,
        new_events: Sequence[StateEvent],
        metrics_delta: MetricsDelta,
    ) -> PolicyDecision:
        for rid, mdict in metrics_delta.completed_summaries.items():
            self._metrics_cache.setdefault(rid, {}).update(mdict)
        for rid, steps in metrics_delta.latest_steps.items():
            if steps:
                self._metrics_cache.setdefault(rid, {}).update(steps[-1][1])
        return self._replay(campaign_ir, graph)

    def on_mid_run_metric(
        self,
        run_id: str,
        attempt: int,
        step: int,
        metrics: dict[str, float],
        graph: CampaignGraph,
    ) -> EarlyStopDecision | None:
        return None

    def dump_state(self) -> dict[str, Any]:
        return {
            "finished": self._finished,
            "metrics_cache": self._metrics_cache,
        }

    def load_state(self, state: dict[str, Any]) -> None:
        if not state:
            return
        self._finished = bool(state.get("finished", False))
        self._metrics_cache = {
            str(k): {str(mk): float(mv) for mk, mv in v.items()}
            for k, v in state.get("metrics_cache", {}).items()
        }


__all__ = [
    "CampaignPolicy",
    "SearcherPlugin",
    "RandomSearcher",
    "GridSearcher",
    "OptunaSearcher",
    "AshaPruner",
    "StaticMatrixPolicy",
    "StaticDagPolicy",
    "AsyncHpoPolicy",
    "WorkflowRunResult",
    "AwaitFrontierInterrupt",
    "WorkflowContext",
    "WorkflowCoroutinePolicy",
]
