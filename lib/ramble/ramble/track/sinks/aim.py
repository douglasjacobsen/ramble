# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Aim external TelemetrySink adapter (`ramble.sinks` -> `aim`, RFC 002 Sec 5.5)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

from ramble.track.sinks.protocol import TelemetrySinkBase


def deterministic_aim_run_hash(run_id: str) -> str:
    """Compute stable 24-hex Aim run hash from logical Ramble `run_id`."""
    return hashlib.sha256(run_id.encode("utf-8")).hexdigest()[:24]


class AimSink(TelemetrySinkBase):
    """Out-of-band Aim exporter supporting local repos and remote `aim://` servers."""

    def __init__(self) -> None:
        self._repo: str | None = None
        self._run_factory: Any | None = None
        self._experiment_name: str = "ramble"
        self._runs: dict[str, Any] = {}

    @property
    def name(self) -> str:
        return "aim"

    @property
    def supports_live_stream(self) -> bool:
        return True

    def initialize(self, config: dict[str, Any]) -> None:
        self._repo = config.get("repo")
        self._run_factory = config.get("run_factory")
        self._experiment_name = str(config.get("experiment", "ramble"))
        self._runs = {}

    def _get_or_create_run(self, ramble_run_id: str) -> Any:
        if ramble_run_id in self._runs:
            return self._runs[ramble_run_id]
        run_hash = deterministic_aim_run_hash(ramble_run_id)
        if self._run_factory is not None:
            run = self._run_factory(
                run_hash=run_hash,
                repo=self._repo,
                experiment=self._experiment_name,
            )
        else:
            try:
                import aim  # type: ignore[import-not-found]
            except ImportError as exc:
                raise RuntimeError("AimSink requires `aim` installed") from exc
            run = aim.Run(
                run_hash=run_hash,
                repo=self._repo,
                experiment=self._experiment_name,
            )
        self._runs[ramble_run_id] = run
        return run

    def sync_campaign(self, campaign_row: dict[str, Any]) -> None:
        self._experiment_name = str(
            campaign_row.get("name") or campaign_row.get("campaign_id") or self._experiment_name
        )

    def sync_runs(self, run_rows: list[dict[str, Any]]) -> None:
        for row in run_rows:
            run = self._get_or_create_run(str(row["run_id"]))
            raw_params = row.get("params")
            params = json.loads(raw_params) if isinstance(raw_params, str) else (raw_params or {})
            if isinstance(params, Mapping):
                run["hparams"] = dict(params)
            run["ramble"] = {
                "campaign_id": row.get("campaign_id"),
                "run_id": row.get("run_id"),
                "workload": row.get("workload"),
                "system": row.get("system"),
                "env_hash": row.get("env_hash"),
                "status": row.get("status"),
            }

    def sync_metrics_summary(self, rows: list[dict[str, Any]]) -> None:
        for row in rows:
            if row.get("value") is None:
                continue
            run = self._get_or_create_run(str(row["run_id"]))
            run.track(
                float(row["value"]),
                name=str(row["metric_name"]),
                step=0,
                context={
                    "kind": "summary",
                    "context": str(row.get("context", "eval")),
                    "fom_context": str(row.get("fom_context") or ""),
                },
            )

    def sync_metrics_timeseries(self, rows: list[dict[str, Any]]) -> None:
        for row in rows:
            if row.get("value") is None:
                continue
            run = self._get_or_create_run(str(row["run_id"]))
            ctx: dict[str, Any] = {
                "attempt": int(row.get("attempt", 1)),
                "scope": str(row.get("scope", "global")),
                "context": str(row.get("context", "train")),
            }
            if row.get("entity_id") is not None:
                ctx["entity"] = str(row["entity_id"])
            run.track(
                float(row["value"]),
                name=str(row["metric_name"]),
                step=int(row["step"]) if row.get("step") is not None else None,
                context=ctx,
            )

    def close(self) -> None:
        for run in self._runs.values():
            if hasattr(run, "close"):
                run.close()
        self._runs.clear()


__all__ = ["deterministic_aim_run_hash", "AimSink"]
