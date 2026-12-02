# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Tier A Zero-Schema-Change `V1UploaderSink` bridging Lakehouse -> existing `ramble.uploader`.

Implements RFC 002 Section 5.5 & Section 6.6:
- Projects Lakehouse tables deterministically via `ramble.lakehouse.v1_export.project_v1_results`
  (identical across DuckDB `v_v1_results_export` and stdlib SQLite fallback).
- Converts into Ramble v1 `ExperimentList` via `ramble.uploader.format_data()`.
- Invokes the configured unchanged Ramble v1 uploader (`SQLiteUploader`, `BigQueryUploader`,
  `PrintOnlyUploader`, or a custom `ramble.uploader.Uploader` subclass) with zero DDL changes.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from ramble.lakehouse.v1_export import V1ResultsPayload, project_v1_results
from ramble.track.sinks.protocol import TelemetrySinkBase


class V1UploaderSink(TelemetrySinkBase):
    """Zero-schema-change bridge to Ramble v1 `ramble.uploader` plugins (Tier A)."""

    def __init__(self) -> None:
        self._lakehouse_root: Path | None = None
        self._campaign_id: str | None = None
        self._prefer_duckdb: bool = True
        self._uri: str | None = None
        self._uploader_type: str | None = None
        self._uploader_instance: Any | None = None
        self._create_tables: bool = False
        self._last_payload: V1ResultsPayload | None = None
        self._last_uploaded_digest: str | None = None
        self._dirty: bool = False
        self._uploaded_count: int = 0

    @property
    def name(self) -> str:
        return "v1_uploader"

    @property
    def last_payload(self) -> V1ResultsPayload | None:
        return self._last_payload

    @property
    def uploaded_count(self) -> int:
        return self._uploaded_count

    def initialize(self, config: dict[str, Any]) -> None:
        lh = config.get("lakehouse_root")
        self._lakehouse_root = Path(lh) if lh is not None else None
        self._campaign_id = config.get("campaign_id")
        self._prefer_duckdb = bool(config.get("prefer_duckdb", True))
        self._uri = config.get("uri")
        self._uploader_type = config.get("uploader_type") or config.get("type")
        self._uploader_instance = config.get("uploader")
        self._create_tables = bool(config.get("create_tables", False))
        self._last_uploaded_digest = None
        self._dirty = False

    def sync_campaign(self, campaign_row: dict[str, Any]) -> None:
        if self._campaign_id is None and campaign_row.get("campaign_id"):
            self._campaign_id = str(campaign_row["campaign_id"])
        self._dirty = True

    def sync_runs(self, run_rows: list[dict[str, Any]]) -> None:
        if run_rows:
            self._dirty = True

    def sync_metrics_summary(self, rows: list[dict[str, Any]]) -> None:
        if rows:
            self._dirty = True

    def sync_assertions(self, rows: list[dict[str, Any]]) -> None:
        if rows:
            self._dirty = True

    def _resolve_uploader_and_uri(self) -> tuple[Any, str]:
        import ramble.uploader

        if self._uploader_instance is not None:
            if not self._uri:
                raise ValueError("V1UploaderSink requires `uri` when custom `uploader` is set")
            return self._uploader_instance, self._uri

        if self._uploader_type is not None and self._uri is not None:
            utype = str(self._uploader_type)
            if utype == "SQLite":
                return ramble.uploader.SQLiteUploader(), self._uri
            if utype == "BigQuery":
                return ramble.uploader.BigQueryUploader(), self._uri
            if utype == "PrintOnly":
                return ramble.uploader.PrintOnlyUploader(), self._uri
            raise ValueError(f"Unknown Ramble v1 uploader_type: {utype!r}")

        return ramble.uploader.get_uploader_and_uri()

    def export_and_upload(
        self,
        lakehouse_root: Path | str | None = None,
        *,
        campaign_id: str | None = None,
        skip_if_unchanged: bool = False,
    ) -> V1ResultsPayload:
        """Project Lakehouse state into v1 format and upload via real `ramble.uploader`."""
        import ramble.uploader

        root = Path(lakehouse_root) if lakehouse_root is not None else self._lakehouse_root
        if root is None:
            raise ValueError("V1UploaderSink requires `lakehouse_root`")

        cid = campaign_id or self._campaign_id
        payload = project_v1_results(
            root,
            campaign_id=cid,
            prefer_duckdb=self._prefer_duckdb,
        )
        self._last_payload = payload

        v1_dict = payload.to_v1_dict()
        digest = hashlib.sha256(
            json.dumps(v1_dict, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        if skip_if_unchanged and digest == self._last_uploaded_digest:
            self._dirty = False
            return payload

        formatted = ramble.uploader.format_data(v1_dict)
        if not formatted:
            self._dirty = False
            return payload

        uploader, uri = self._resolve_uploader_and_uri()
        if self._create_tables and hasattr(uploader, "create_tables"):
            uploader.create_tables(uri)
        uploader.perform_upload(uri, formatted)
        self._uploaded_count += len(formatted)
        self._last_uploaded_digest = digest
        self._dirty = False
        return payload

    def flush(self) -> None:
        if self._lakehouse_root is not None and (
            self._dirty or self._last_uploaded_digest is None
        ):
            self.export_and_upload(
                self._lakehouse_root,
                campaign_id=self._campaign_id,
                skip_if_unchanged=True,
            )


__all__ = ["V1UploaderSink"]
