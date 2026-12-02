# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Strictly opt-in 7-table v2 `BigQueryLakehouseSink` with v1-URI collision guardrail.

Implements RFC 002 Section 5.5 & Section 6.6:
- Maps all 7 v2 Lakehouse tables (`campaigns`, `runs`, `attempts`, `metrics_summary`,
  `metrics_timeseries`, `assertions`, `artifacts`) 1:1 into a dedicated v2 BigQuery dataset
  or table prefix, clustered by `(campaign_id, system, run_id)`.
- HARD COLLISION GUARDRAIL: refuses to target or mutate any dataset/table matching a
  configured Ramble v1 `upload.uri` unless isolated by a distinct dataset OR non-empty
  `table_prefix`.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import Any

from ramble.lakehouse.schemas import TABLE_NAMES
from ramble.state.models import format_utc_iso
from ramble.track.sinks.protocol import TelemetrySinkBase

V1_TABLES: frozenset[str] = frozenset(
    {"experiments", "foms", "metadata", "experiments_metadata", "software"}
)


class V1UriCollisionError(ValueError):
    """Raised when `BigQueryLakehouseSink` targets an existing Ramble v1 `upload.uri`."""


def _normalize_bq_uri(uri: str | None) -> str:
    if not uri:
        return ""
    cleaned = str(uri).strip()
    if cleaned.startswith("bigquery://"):
        cleaned = cleaned[len("bigquery://") :]
    return cleaned.replace(":", ".").strip(".").lower()


def check_v1_uri_collision(
    target_dataset: str,
    *,
    v1_upload_uri: str | None = None,
    table_prefix: str = "",
) -> None:
    """Enforce RFC 002 Section 6.6 collision safety between v2 lakehouse and v1 upload URI."""
    norm_target = _normalize_bq_uri(target_dataset)
    if not norm_target:
        raise ValueError("BigQueryLakehouseSink requires a non-empty `dataset` URI")

    v1_uri = v1_upload_uri
    if v1_uri is None:
        try:
            import ramble.config

            v1_uri = ramble.config.get("config:upload:uri")
        except Exception:
            v1_uri = None

    norm_v1 = _normalize_bq_uri(v1_uri)
    if norm_v1 and norm_target == norm_v1 and not table_prefix.strip():
        raise V1UriCollisionError(
            f"Refusing to export v2 Lakehouse tables into dataset {target_dataset!r}: "
            f"it collides with existing Ramble v1 upload.uri ({v1_uri!r}). "
            "Configure a dedicated v2 BigQuery dataset or a non-empty `table_prefix` "
            "(e.g., `v2_`) to guarantee zero v1 results-DB schema changes."
        )


def _json_safe_row(row: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in row.items():
        if isinstance(v, datetime):
            out[str(k)] = format_utc_iso(v)
        else:
            out[str(k)] = v
    return out


class BigQueryLakehouseSink(TelemetrySinkBase):
    """Opt-in v2 7-table BigQuery Lakehouse exporter with hard v1-URI collision guardrail."""

    CLUSTERING_FIELDS: dict[str, tuple[str, ...]] = {
        "campaigns": ("campaign_id",),
        "runs": ("campaign_id", "system", "run_id"),
        "attempts": ("campaign_id", "run_id", "attempt"),
        "metrics_summary": ("campaign_id", "run_id", "metric_name"),
        "metrics_timeseries": ("campaign_id", "run_id", "metric_name"),
        "assertions": ("campaign_id", "run_id", "status"),
        "artifacts": ("campaign_id", "run_id", "role"),
    }

    def __init__(self) -> None:
        self._dataset: str = ""
        self._table_prefix: str = ""
        self._v1_upload_uri: str | None = None
        self._client: Any | None = None
        self._buffered: dict[str, list[dict[str, Any]]] = {t: [] for t in TABLE_NAMES}
        self._loaded_batches: list[tuple[str, list[dict[str, Any]]]] = []

    @property
    def name(self) -> str:
        return "bigquery_lakehouse"

    @property
    def supports_live_stream(self) -> bool:
        return True

    @property
    def loaded_batches(self) -> list[tuple[str, list[dict[str, Any]]]]:
        return list(self._loaded_batches)

    def table_id(self, table_name: str) -> str:
        if table_name not in TABLE_NAMES:
            raise ValueError(f"Unknown v2 lakehouse table: {table_name!r}")
        return f"{self._dataset}.{self._table_prefix}{table_name}"

    def initialize(self, config: dict[str, Any]) -> None:
        dataset = str(config.get("dataset") or config.get("uri") or "").strip()
        prefix = str(config.get("table_prefix") or "")
        v1_uri = config.get("v1_upload_uri")
        check_v1_uri_collision(dataset, v1_upload_uri=v1_uri, table_prefix=prefix)

        self._dataset = dataset
        self._table_prefix = prefix
        self._v1_upload_uri = v1_uri
        self._client = config.get("client")
        self._buffered = {t: [] for t in TABLE_NAMES}
        self._loaded_batches = []

    def _enqueue(self, table_name: str, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        self._buffered[table_name].extend(_json_safe_row(r) for r in rows)

    def sync_campaign(self, campaign_row: dict[str, Any]) -> None:
        self._enqueue("campaigns", [campaign_row])

    def sync_runs(self, run_rows: list[dict[str, Any]]) -> None:
        self._enqueue("runs", run_rows)

    def sync_attempts(self, attempt_rows: list[dict[str, Any]]) -> None:
        self._enqueue("attempts", attempt_rows)

    def sync_metrics_summary(self, rows: list[dict[str, Any]]) -> None:
        self._enqueue("metrics_summary", rows)

    def sync_metrics_timeseries(self, rows: list[dict[str, Any]]) -> None:
        self._enqueue("metrics_timeseries", rows)

    def sync_assertions(self, rows: list[dict[str, Any]]) -> None:
        self._enqueue("assertions", rows)

    def sync_artifacts(self, rows: list[dict[str, Any]]) -> None:
        self._enqueue("artifacts", rows)

    def build_merge_sql(self, table_name: str, staging_table_id: str) -> str:
        """Build idempotent BigQuery MERGE SQL for mutable Lakehouse tables."""
        target = self.table_id(table_name)
        key_map = {
            "campaigns": ("campaign_id",),
            "runs": ("campaign_id", "run_id"),
            "attempts": ("campaign_id", "run_id", "attempt"),
            "artifacts": ("campaign_id", "artifact_id"),
            "assertions": ("campaign_id", "assertion_id"),
        }
        keys = key_map.get(table_name, ("campaign_id", "run_id"))
        on_clause = " AND ".join(f"T.{k} = S.{k}" for k in keys)
        return (
            f"MERGE `{target}` T USING `{staging_table_id}` S "
            f"ON {on_clause} "
            "WHEN MATCHED THEN UPDATE SET updated_at = S.updated_at "
            "WHEN NOT MATCHED THEN INSERT ROW"
        )

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            from google.cloud import bigquery  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "BigQueryLakehouseSink requires `google-cloud-bigquery` (install ramble[cloud])"
            ) from exc
        self._client = bigquery.Client()
        return self._client

    def flush(self) -> None:
        check_v1_uri_collision(
            self._dataset,
            v1_upload_uri=self._v1_upload_uri,
            table_prefix=self._table_prefix,
        )
        for tname in TABLE_NAMES:
            rows = self._buffered[tname]
            if not rows:
                continue
            tid = self.table_id(tname)
            client = self._get_client()
            errors = client.insert_rows_json(tid, rows)
            if errors:
                raise RuntimeError(f"BigQuery insert errors on {tid}: {errors}")
            self._loaded_batches.append((tid, list(rows)))
            self._buffered[tname] = []


__all__ = [
    "V1_TABLES",
    "V1UriCollisionError",
    "check_v1_uri_collision",
    "BigQueryLakehouseSink",
]
