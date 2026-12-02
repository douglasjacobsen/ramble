# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""MLflow external TelemetrySink adapter (`ramble.sinks` -> `mlflow`, RFC 002 Sec 5.5)."""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import datetime
from typing import Any

from ramble.track.sinks.protocol import TelemetrySinkBase

MLFLOW_MAX_BATCH_METRICS = 1000


def _to_epoch_ms(ts: Any) -> int:
    if isinstance(ts, datetime):
        return int(ts.timestamp() * 1000)
    if isinstance(ts, (int, float)):
        return int(float(ts) * 1000)
    return 0


class MlflowSink(TelemetrySinkBase):
    """Out-of-band MLflow exporter (1,000-metric batch chunks & zero-copy artifact URIs)."""

    def __init__(self) -> None:
        self._tracking_uri: str | None = None
        self._client: Any | None = None
        self._experiment_id: str | None = None
        self._run_id_map: dict[str, str] = {}  # ramble run_id -> mlflow run_id
        self._pending_metrics: dict[str, list[dict[str, Any]]] = {}
        self._pending_params: dict[str, list[dict[str, str]]] = {}
        self._pending_tags: dict[str, list[dict[str, str]]] = {}
        self._artifact_links: dict[str, list[dict[str, Any]]] = {}

    @property
    def name(self) -> str:
        return "mlflow"

    @property
    def supports_live_stream(self) -> bool:
        return True

    @property
    def experiment_id(self) -> str | None:
        return self._experiment_id

    @property
    def run_id_map(self) -> dict[str, str]:
        return dict(self._run_id_map)

    def initialize(self, config: dict[str, Any]) -> None:
        self._tracking_uri = config.get("tracking_uri")
        self._client = config.get("client")
        self._experiment_id = None
        self._run_id_map = {}
        self._pending_metrics = {}
        self._pending_params = {}
        self._pending_tags = {}
        self._artifact_links = {}

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            from mlflow.tracking import MlflowClient  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("MlflowSink requires `mlflow` installed") from exc
        self._client = MlflowClient(tracking_uri=self._tracking_uri)
        return self._client

    def sync_campaign(self, campaign_row: dict[str, Any]) -> None:
        client = self._get_client()
        exp_name = str(campaign_row.get("name") or campaign_row.get("campaign_id") or "ramble")
        existing = client.get_experiment_by_name(exp_name)
        if existing is not None:
            self._experiment_id = str(existing.experiment_id)
        else:
            tags = {"ramble.campaign_id": str(campaign_row.get("campaign_id", ""))}
            if campaign_row.get("git_sha"):
                tags["ramble.git_sha"] = str(campaign_row["git_sha"])
            self._experiment_id = str(client.create_experiment(exp_name, tags=tags))

    def _ensure_mlflow_run(self, ramble_run_id: str, run_name: str | None = None) -> str:
        if ramble_run_id in self._run_id_map:
            return self._run_id_map[ramble_run_id]
        client = self._get_client()
        exp_id = self._experiment_id or "0"
        run = client.create_run(
            experiment_id=exp_id,
            tags={"ramble.run_id": ramble_run_id},
            run_name=run_name or ramble_run_id,
        )
        ml_id = str(run.info.run_id)
        self._run_id_map[ramble_run_id] = ml_id
        return ml_id

    def sync_runs(self, run_rows: list[dict[str, Any]]) -> None:
        for row in run_rows:
            rid = str(row["run_id"])
            ml_id = self._ensure_mlflow_run(rid, run_name=row.get("experiment_name") or rid)
            params_raw = row.get("params")
            params = json.loads(params_raw) if isinstance(params_raw, str) else (params_raw or {})
            if isinstance(params, Mapping):
                p_list = self._pending_params.setdefault(ml_id, [])
                for k, v in sorted(params.items()):
                    p_list.append({"key": str(k), "value": str(v)})
            t_list = self._pending_tags.setdefault(ml_id, [])
            for tag_k in ("workload", "system", "env_hash", "status"):
                if row.get(tag_k) is not None:
                    t_list.append({"key": f"ramble.{tag_k}", "value": str(row[tag_k])})

    def sync_metrics_summary(self, rows: list[dict[str, Any]]) -> None:
        for row in rows:
            if row.get("value") is None:
                continue
            ml_id = self._ensure_mlflow_run(str(row["run_id"]))
            self._pending_metrics.setdefault(ml_id, []).append(
                {
                    "key": str(row["metric_name"]),
                    "value": float(row["value"]),
                    "timestamp": _to_epoch_ms(row.get("recorded_at")),
                    "step": 0,
                }
            )

    def sync_metrics_timeseries(self, rows: list[dict[str, Any]]) -> None:
        for row in rows:
            if row.get("value") is None:
                continue
            ml_id = self._ensure_mlflow_run(str(row["run_id"]))
            self._pending_metrics.setdefault(ml_id, []).append(
                {
                    "key": str(row["metric_name"]),
                    "value": float(row["value"]),
                    "timestamp": _to_epoch_ms(row.get("timestamp")),
                    "step": int(row["step"]) if row.get("step") is not None else 0,
                }
            )

    def sync_artifacts(self, rows: list[dict[str, Any]]) -> None:
        # Log zero-copy URI links as tags/metadata without re-uploading multi-TB refs
        for row in rows:
            if not row.get("run_id"):
                continue
            ml_id = self._ensure_mlflow_run(str(row["run_id"]))
            self._artifact_links.setdefault(ml_id, []).append(
                {
                    "artifact_id": str(row.get("artifact_id", "")),
                    "role": str(row.get("role", "")),
                    "uri": str(row.get("uri", "")),
                    "fingerprint": str(row.get("sha256_or_fingerprint", "")),
                }
            )
            role_name = row.get("role", "art")
            art_id = row.get("artifact_id", "")
            self._pending_tags.setdefault(ml_id, []).append(
                {
                    "key": f"ramble.artifact.{role_name}.{art_id}",
                    "value": str(row.get("uri", "")),
                }
            )

    def flush(self) -> None:
        if not (self._pending_metrics or self._pending_params or self._pending_tags):
            return
        client = self._get_client()
        all_run_ids = sorted(
            set(self._pending_metrics) | set(self._pending_params) | set(self._pending_tags)
        )
        for ml_id in all_run_ids:
            metrics = self._pending_metrics.pop(ml_id, [])
            params = self._pending_params.pop(ml_id, [])
            tags = self._pending_tags.pop(ml_id, [])
            if not metrics:
                if params or tags:
                    client.log_batch(run_id=ml_id, metrics=[], params=params, tags=tags)
                continue
            for idx in range(0, len(metrics), MLFLOW_MAX_BATCH_METRICS):
                chunk = metrics[idx : idx + MLFLOW_MAX_BATCH_METRICS]
                client.log_batch(
                    run_id=ml_id,
                    metrics=chunk,
                    params=params if idx == 0 else [],
                    tags=tags if idx == 0 else [],
                )


__all__ = ["MLFLOW_MAX_BATCH_METRICS", "MlflowSink"]
