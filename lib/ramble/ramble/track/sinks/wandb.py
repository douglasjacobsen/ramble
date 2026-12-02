# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Weights & Biases external TelemetrySink adapter (`ramble.sinks` -> `wandb`, RFC 002 Sec 5.5)."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from ramble.track.sinks.protocol import TelemetrySinkBase


class WandbSink(TelemetrySinkBase):
    """Out-of-band W&B exporter (`group=campaign_id`, `id=run_id`, `resume='allow'`)."""

    def __init__(self) -> None:
        self._project: str = "ramble"
        self._entity: str | None = None
        self._mode: str = "online"
        self._wandb_mod: Any | None = None
        self._campaign_id: str = ""
        self._active_runs: dict[str, Any] = {}

    @property
    def name(self) -> str:
        return "wandb"

    @property
    def supports_live_stream(self) -> bool:
        return True

    def initialize(self, config: dict[str, Any]) -> None:
        self._project = str(config.get("project", "ramble"))
        self._entity = config.get("entity")
        self._mode = str(config.get("mode", "online"))
        self._wandb_mod = config.get("wandb_module")
        self._campaign_id = str(config.get("campaign_id", ""))
        self._active_runs = {}

    def _get_wandb(self) -> Any:
        if self._wandb_mod is not None:
            return self._wandb_mod
        try:
            import wandb  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("WandbSink requires `wandb` installed") from exc
        self._wandb_mod = wandb
        return self._wandb_mod

    def _ensure_run(
        self,
        run_id: str,
        *,
        config: Mapping[str, Any] | None = None,
        run_name: str | None = None,
    ) -> Any:
        if run_id in self._active_runs:
            return self._active_runs[run_id]
        wb = self._get_wandb()
        run = wb.init(
            project=self._project,
            entity=self._entity,
            group=self._campaign_id or None,
            id=run_id,
            name=run_name or run_id,
            resume="allow",
            mode=self._mode,
            config=dict(config or {}),
        )
        if hasattr(run, "define_metric"):
            run.define_metric("*", step_metric="step")
        self._active_runs[run_id] = run
        return run

    def sync_campaign(self, campaign_row: dict[str, Any]) -> None:
        self._campaign_id = str(campaign_row.get("campaign_id") or self._campaign_id)

    def sync_runs(self, run_rows: list[dict[str, Any]]) -> None:
        for row in run_rows:
            raw_params = row.get("params")
            params = json.loads(raw_params) if isinstance(raw_params, str) else (raw_params or {})
            cfg = dict(params) if isinstance(params, Mapping) else {}
            cfg["ramble.system"] = row.get("system")
            cfg["ramble.workload"] = row.get("workload")
            cfg["ramble.env_hash"] = row.get("env_hash")
            self._ensure_run(
                str(row["run_id"]),
                config=cfg,
                run_name=row.get("experiment_name") or str(row["run_id"]),
            )

    def sync_metrics_summary(self, rows: list[dict[str, Any]]) -> None:
        for row in rows:
            run = self._ensure_run(str(row["run_id"]))
            val = row.get("value") if row.get("value") is not None else row.get("value_str")
            run.summary[str(row["metric_name"])] = val

    def sync_metrics_timeseries(self, rows: list[dict[str, Any]]) -> None:
        for row in rows:
            if row.get("value") is None:
                continue
            run = self._ensure_run(str(row["run_id"]))
            payload: dict[str, Any] = {str(row["metric_name"]): float(row["value"])}
            if row.get("step") is not None:
                payload["step"] = int(row["step"])
            run.log(payload)

    def sync_artifacts(self, rows: list[dict[str, Any]]) -> None:
        wb = self._get_wandb()
        for row in rows:
            if not row.get("run_id"):
                continue
            run = self._ensure_run(str(row["run_id"]))
            art = wb.Artifact(
                name=str(row.get("name") or row.get("artifact_id")),
                type=str(row.get("role") or "artifact"),
            )
            art.add_reference(str(row["uri"]))
            run.log_artifact(art)

    def close(self) -> None:
        for run in self._active_runs.values():
            if hasattr(run, "finish"):
                run.finish()
        self._active_runs.clear()


__all__ = ["WandbSink"]
