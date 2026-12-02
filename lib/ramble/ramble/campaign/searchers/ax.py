# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Optional Ax / BoTorch Bayesian searcher adapter (`ramble[hpo-ax]`)."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from typing import Any

from ramble.ir import RunStatus


class AxSearcher:
    """Optional Meta Ax adapter (`ramble[hpo-ax]`) conforming to `SearcherPlugin`."""

    def __init__(self, *, experiment_name: str = "ramble_hpo") -> None:
        self._experiment_name = experiment_name
        self._client: Any = None
        self._search_space: dict[str, Any] = {}
        self._objectives: list[dict[str, Any]] = []
        self._seed: int | None = None
        self._trial_map: dict[str, int] = {}

    def _require_ax(self) -> Any:
        try:
            return importlib.import_module("ax.service.ax_client")
        except ImportError as exc:
            raise ImportError(
                "AxSearcher requires optional dependency 'ax'. "
                "Install with: pip install 'ramble[hpo-ax]'"
            ) from exc

    def _to_ax_parameters(self, search_space: Mapping[str, Any]) -> list[dict[str, Any]]:
        params: list[dict[str, Any]] = []
        for name in sorted(search_space.keys()):
            spec = search_space[name]
            if isinstance(spec, (list, tuple)):
                params.append({"name": name, "type": "choice", "values": list(spec)})
            elif isinstance(spec, Mapping):
                if "choices" in spec or "values" in spec:
                    vals = list(spec.get("choices", spec.get("values", [])))
                    params.append({"name": name, "type": "choice", "values": vals})
                elif spec.get("type") == "int":
                    params.append(
                        {
                            "name": name,
                            "type": "range",
                            "bounds": [int(spec["low"]), int(spec["high"])],
                            "value_type": "int",
                            "log_scale": bool(spec.get("log", False)),
                        }
                    )
                elif spec.get("type") == "float":
                    params.append(
                        {
                            "name": name,
                            "type": "range",
                            "bounds": [float(spec["low"]), float(spec["high"])],
                            "value_type": "float",
                            "log_scale": bool(spec.get("log", False)),
                        }
                    )
                else:
                    params.append({"name": name, "type": "fixed", "value": spec})
            else:
                params.append({"name": name, "type": "fixed", "value": spec})
        return params

    def configure(
        self,
        search_space: dict[str, Any],
        objectives: list[dict[str, Any]],
        seed: int | None,
    ) -> None:
        self._search_space = dict(search_space)
        self._objectives = list(objectives)
        self._seed = seed
        ax_mod = self._require_ax()
        ax_client_cls = ax_mod.AxClient
        obj_prop_cls = getattr(ax_mod, "ObjectiveProperties", None)
        client = ax_client_cls(random_seed=seed)
        ax_objectives: dict[str, Any] = {}
        for obj in self._objectives or [{"metric": "loss", "direction": "minimize"}]:
            mname = str(obj["metric"])
            minimize = str(obj.get("direction", "minimize")).lower() != "maximize"
            ax_objectives[mname] = (
                obj_prop_cls(minimize=minimize)
                if obj_prop_cls is not None
                else {"minimize": minimize}
            )
        client.create_experiment(
            name=self._experiment_name,
            parameters=self._to_ax_parameters(self._search_space),
            objectives=ax_objectives,
        )
        self._client = client

    def ask(self, n: int = 1) -> list[tuple[str, dict[str, Any]]]:
        if self._client is None:
            self.configure(self._search_space, self._objectives, self._seed)
        trials: list[tuple[str, dict[str, Any]]] = []
        for _ in range(max(0, n)):
            params, ax_idx = self._client.get_next_trial()
            trial_id = f"ax_{int(ax_idx):05d}"
            self._trial_map[trial_id] = int(ax_idx)
            trials.append((trial_id, dict(params)))
        return trials

    def tell(self, trial_id: str, status: RunStatus, metrics: dict[str, float]) -> None:
        if self._client is None or trial_id not in self._trial_map:
            return
        ax_idx = self._trial_map[trial_id]
        st = RunStatus(status)
        if st == RunStatus.SUCCEEDED:
            raw_data = {str(k): (float(v), 0.0) for k, v in metrics.items()}
            self._client.complete_trial(trial_index=ax_idx, raw_data=raw_data)
        elif st in (RunStatus.EARLY_STOPPED, RunStatus.CANCELED):
            self._client.abandon_trial(trial_index=ax_idx, reason=st.value)
        else:
            self._client.log_trial_failure(trial_index=ax_idx)

    def report_intermediate(self, trial_id: str, step: int, value: float) -> bool:
        return False

    def dump_state(self) -> dict[str, Any]:
        snapshot = self._client.to_json_snapshot() if self._client is not None else None
        return {
            "kind": "ax",
            "experiment_name": self._experiment_name,
            "seed": self._seed,
            "search_space": self._search_space,
            "objectives": self._objectives,
            "trial_map": dict(self._trial_map),
            "client_snapshot": snapshot,
        }

    def load_state(self, state: dict[str, Any]) -> None:
        if not state:
            return
        self._experiment_name = str(state.get("experiment_name", self._experiment_name))
        self._seed = state.get("seed", self._seed)
        self._search_space = dict(state.get("search_space", self._search_space))
        self._objectives = list(state.get("objectives", self._objectives))
        self._trial_map = {str(k): int(v) for k, v in state.get("trial_map", {}).items()}
        snap = state.get("client_snapshot")
        if snap is not None:
            ax_mod = self._require_ax()
            self._client = ax_mod.AxClient.from_json_snapshot(snap)


__all__ = ["AxSearcher"]
