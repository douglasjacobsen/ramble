# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Checkpointed out-of-band sink runner and entry-point loader (`ramble.sinks`).

Implements RFC 002 Section 5.5:
- Resolves built-in & plugin sinks via `importlib.metadata.entry_points(group="ramble.sinks")`.
- Persists `SinkCheckpoint` atomically in
  `<lakehouse_root>/_sinks/<sink_name>/<campaign_id>.checkpoint.json`.
- Streams Lakehouse tables (DuckDB or stdlib SQLite fallback) idempotently and supports
  resuming interrupted exports without duplicating series.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import re
from pathlib import Path
from typing import Any

from ramble.ir.ids import generate_ulid
from ramble.lakehouse.duckdb_catalog import LakehouseCatalog
from ramble.track.sinks.aim import AimSink
from ramble.track.sinks.bigquery_lakehouse import BigQueryLakehouseSink
from ramble.track.sinks.mlflow import MlflowSink
from ramble.track.sinks.prometheus import PrometheusSink
from ramble.track.sinks.protocol import SinkCheckpoint, TelemetrySink
from ramble.track.sinks.v1_uploader import V1UploaderSink
from ramble.track.sinks.wandb import WandbSink

SINK_ENTRY_POINT_GROUP = "ramble.sinks"

BUILTIN_SINKS: dict[str, type[Any]] = {
    "mlflow": MlflowSink,
    "aim": AimSink,
    "wandb": WandbSink,
    "prometheus": PrometheusSink,
    "v1_uploader": V1UploaderSink,
    "bigquery_lakehouse": BigQueryLakehouseSink,
}

_SAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _safe(val: str) -> str:
    return _SAFE_RE.sub("_", val.strip())[:120] or "default"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".tmp.{path.name}.{os.getpid()}.{generate_ulid()}"
    raw = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        os.write(fd, raw)
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(str(tmp), str(path))


def load_sink(name: str, config: dict[str, Any] | None = None) -> TelemetrySink:
    """Resolve and initialize a `TelemetrySink` by name via entry points or built-ins."""
    sink_cls: type[Any] | None = None
    try:
        for ep in importlib.metadata.entry_points(group=SINK_ENTRY_POINT_GROUP):
            if ep.name == name:
                sink_cls = ep.load()
                break
    except Exception:
        sink_cls = None

    if sink_cls is None:
        sink_cls = BUILTIN_SINKS.get(name)
    if sink_cls is None:
        raise ValueError(
            f"Unknown telemetry sink {name!r}. Known built-in sinks: {sorted(BUILTIN_SINKS)}"
        )
    sink: TelemetrySink = sink_cls()
    sink.initialize(dict(config or {}))
    return sink


def _rows_digest(rows: list[dict[str, Any]]) -> str:
    h = hashlib.sha256()
    for row in rows:
        h.update(
            json.dumps(row, default=str, sort_keys=True, separators=(",", ":")).encode("utf-8")
        )
        h.update(b"\n")
    return h.hexdigest()


class SinkSyncRunner:
    """Checkpointed asynchronous/batch exporter reading Lakehouse -> `TelemetrySink`."""

    def __init__(
        self,
        lakehouse_root: Path | str,
        *,
        prefer_duckdb: bool = True,
    ) -> None:
        self._root = Path(lakehouse_root).expanduser().resolve()
        self._prefer_duckdb = prefer_duckdb
        self._catalog = LakehouseCatalog(self._root, prefer_duckdb=prefer_duckdb)

    def checkpoint_path(self, sink_name: str, campaign_id: str) -> Path:
        return self._root / "_sinks" / _safe(sink_name) / f"{_safe(campaign_id)}.checkpoint.json"

    def load_checkpoint(self, sink_name: str, campaign_id: str) -> SinkCheckpoint:
        path = self.checkpoint_path(sink_name, campaign_id)
        if not path.is_file():
            return SinkCheckpoint(sink_name=sink_name, campaign_id=campaign_id)
        return SinkCheckpoint.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def save_checkpoint(self, ckpt: SinkCheckpoint) -> Path:
        path = self.checkpoint_path(ckpt.sink_name, ckpt.campaign_id)
        _atomic_write_json(path, ckpt.to_dict())
        return path

    def sync_once(
        self,
        sink: TelemetrySink,
        campaign_id: str,
        *,
        use_stitched_timeseries: bool = True,
        force_flush: bool = False,
    ) -> SinkCheckpoint:
        """Synchronize all changed Lakehouse tables for `campaign_id` to `sink` idempotently."""
        ckpt = self.load_checkpoint(sink.name, campaign_id)
        dirty = False

        camp_rows = self._catalog.query(
            "SELECT * FROM campaigns WHERE campaign_id = ?", (campaign_id,)
        )
        if camp_rows:
            c_digest = _rows_digest(camp_rows)
            if ckpt.last_table_snapshots.get("campaigns") != c_digest:
                sink.sync_campaign(camp_rows[0])
                ckpt.last_table_snapshots["campaigns"] = c_digest
                dirty = True

        run_rows = self._catalog.query(
            "SELECT * FROM runs WHERE campaign_id = ? ORDER BY run_id ASC",
            (campaign_id,),
        )
        if run_rows:
            r_digest = _rows_digest(run_rows)
            if ckpt.last_table_snapshots.get("runs") != r_digest:
                sink.sync_runs(run_rows)
                ckpt.last_table_snapshots["runs"] = r_digest
                ckpt.synced_run_rows = len(run_rows)
                dirty = True

        if hasattr(sink, "sync_attempts"):
            att_rows = self._catalog.query(
                "SELECT * FROM attempts WHERE campaign_id = ? ORDER BY run_id ASC, attempt ASC",
                (campaign_id,),
            )
            if att_rows:
                a_digest = _rows_digest(att_rows)
                if ckpt.last_table_snapshots.get("attempts") != a_digest:
                    sink.sync_attempts(att_rows)
                    ckpt.last_table_snapshots["attempts"] = a_digest
                    dirty = True

        ms_rows = self._catalog.query(
            "SELECT * FROM metrics_summary WHERE campaign_id = ? "
            "ORDER BY run_id ASC, metric_name ASC",
            (campaign_id,),
        )
        if ms_rows:
            ms_digest = _rows_digest(ms_rows)
            if ckpt.last_table_snapshots.get("metrics_summary") != ms_digest:
                sink.sync_metrics_summary(ms_rows)
                ckpt.last_table_snapshots["metrics_summary"] = ms_digest
                dirty = True

        ts_view = "v_timeseries_stitched" if use_stitched_timeseries else "metrics_timeseries"
        ts_rows = self._catalog.query(
            f"SELECT * FROM {ts_view} WHERE campaign_id = ?",
            (campaign_id,),
        )
        if len(ts_rows) > ckpt.synced_ts_rows:
            delta = ts_rows[ckpt.synced_ts_rows :]
            sink.sync_metrics_timeseries(delta)
            ckpt.synced_ts_rows = len(ts_rows)
            ckpt.last_table_snapshots["metrics_timeseries"] = _rows_digest(ts_rows)
            dirty = True

        asrt_rows = self._catalog.query(
            "SELECT * FROM assertions WHERE campaign_id = ? ORDER BY assertion_id ASC",
            (campaign_id,),
        )
        if asrt_rows:
            as_digest = _rows_digest(asrt_rows)
            if ckpt.last_table_snapshots.get("assertions") != as_digest:
                sink.sync_assertions(asrt_rows)
                ckpt.last_table_snapshots["assertions"] = as_digest
                dirty = True

        art_rows = self._catalog.query(
            "SELECT * FROM artifacts WHERE campaign_id = ? ORDER BY artifact_id ASC",
            (campaign_id,),
        )
        if art_rows:
            ar_digest = _rows_digest(art_rows)
            if ckpt.last_table_snapshots.get("artifacts") != ar_digest:
                sink.sync_artifacts(art_rows)
                ckpt.last_table_snapshots["artifacts"] = ar_digest
                dirty = True

        if dirty or force_flush:
            sink.flush()
            self.save_checkpoint(ckpt)
        return ckpt


__all__ = [
    "SINK_ENTRY_POINT_GROUP",
    "BUILTIN_SINKS",
    "load_sink",
    "SinkSyncRunner",
]
