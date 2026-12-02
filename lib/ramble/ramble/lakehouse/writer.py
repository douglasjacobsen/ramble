# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Parquet Lakehouse writer, Lustre-safe hybrid partitioner & single-writer compactor.

Implements RFC 002 Section 6.1, 6.2 & 6.4:
- Appends immutable ZSTD-compressed Parquet part files (`part-<ulid>.parquet`) via
  temp + fsync + atomic `os.replace`.
- Standard partition mode (`campaign_id=<cid>/run_id=<rid>/`) for <= 1,000 runs and
  high-scale bucketed mode (`campaign_id=<cid>/run_bucket=<hex2>/`, sorted by
  `(run_id, metric_name, step, attempt)`) for > 1,000 runs or lazy/ephemeral campaigns.
- Atomic `_manifest.json` per table tracking active Parquet parts.
- Single-writer compactor guarded by StateStore `"compactor"` lease ingesting
  `spool/jsonl/*.jsonl.gz`, `spool/parquet/*.parquet`, and SQLite fallback rows.
- Automatic fallback to `SqliteFallbackCatalog` when `pyarrow` is absent (ADR-15).
"""

from __future__ import annotations

import gzip
import json
import os
import re
import shutil
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

from ramble.artifacts.cas import normalize_sha256_hex
from ramble.ir.ids import generate_ulid
from ramble.lakehouse.duckdb_catalog import LakehouseCatalog
from ramble.lakehouse.inventory_store import INVENTORY_INDEX_FILENAME
from ramble.lakehouse.schemas import (
    ALL_TABLE_SCHEMAS,
    LOW_CARDINALITY_STRING_COLUMNS,
    SCHEMA_VERSION,
    TABLE_COLUMNS,
    TABLE_NAMES,
    has_pyarrow,
    normalize_table_row,
    run_bucket,
)
from ramble.lakehouse.sqlite_fallback import SqliteFallbackCatalog
from ramble.state.models import (
    EventType,
    Lease,
    RunStatus,
    StateEvent,
    format_utc_iso,
    parse_utc_iso,
    utc_now,
)
from ramble.state.protocol import LeaseConflictError, StateStore

_SAFE_PART_RE = re.compile(r"[^A-Za-z0-9._-]+")
DEFAULT_HIGH_SCALE_RUN_THRESHOLD = 1000
DEFAULT_COMPACTION_GC_GRACE_SEC = 300.0


def _safe_part_val(value: str) -> str:
    cleaned = _SAFE_PART_RE.sub("_", str(value).strip())
    return cleaned[:160] if cleaned else "unknown"


def _atomic_write_json(target: Path, payload: Mapping[str, Any]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".tmp.{target.name}.{os.getpid()}.{generate_ulid()}"
    raw = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        os.write(fd, raw)
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(str(tmp), str(target))


def _atomic_write_parquet(
    target: Path,
    table: Any,
    *,
    compression_level: int = 3,
    row_group_size: int | None = None,
) -> Path:
    import pyarrow.parquet as pq

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".tmp.{target.name}.{os.getpid()}.{generate_ulid()}"
    dict_cols = [name for name in table.schema.names if name in LOW_CARDINALITY_STRING_COLUMNS]
    kwargs: dict[str, Any] = {
        "compression": "zstd",
        "compression_level": compression_level,
        "use_dictionary": dict_cols if dict_cols else True,
        "write_statistics": True,
    }
    if row_group_size is not None:
        kwargs["row_group_size"] = row_group_size
    try:
        pq.write_table(table, str(tmp), **kwargs)
        fd = os.open(str(tmp), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(str(tmp), str(target))
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return target


def _rows_to_arrow_table(
    table_name: str,
    rows: Sequence[Mapping[str, Any]],
    *,
    already_normalized: bool = False,
) -> Any:
    import pyarrow as pa

    schema = ALL_TABLE_SCHEMAS[table_name]
    normalized = rows if already_normalized else [normalize_table_row(table_name, r) for r in rows]
    columns: dict[str, list[Any]] = {col: [] for col in TABLE_COLUMNS[table_name]}
    for row in normalized:
        for col, col_vals in columns.items():
            val = row.get(col)
            if col == "tags" and isinstance(val, dict):
                val = sorted(val.items())
            col_vals.append(val)
    arrays = [pa.array(columns[f.name], type=f.type) for f in schema]
    return pa.Table.from_arrays(arrays, schema=schema)


class LakehouseWriter:
    """Append-only Parquet + SQLite fallback writer and single-writer compactor."""

    def __init__(
        self,
        lakehouse_root: Path | str,
        *,
        high_scale_bucketed: bool = False,
        mirror_sqlite_fallback: bool = False,
        force_sqlite_only: bool = False,
    ) -> None:
        self._root = Path(lakehouse_root).expanduser().resolve()
        self._tables_root = self._root / "tables" / "v2"
        self._spool_root = self._root / "spool"
        self._high_scale_bucketed = high_scale_bucketed
        self._mirror_sqlite_fallback = mirror_sqlite_fallback
        self._force_sqlite_only = force_sqlite_only
        self._sqlite = SqliteFallbackCatalog(self._root)

    @property
    def root(self) -> Path:
        return self._root

    @property
    def tables_root(self) -> Path:
        return self._tables_root

    @property
    def sqlite_fallback(self) -> SqliteFallbackCatalog:
        return self._sqlite

    def _use_parquet(self) -> bool:
        return (not self._force_sqlite_only) and has_pyarrow()

    def _partition_dir(
        self,
        table_name: str,
        row: Mapping[str, Any],
        *,
        bucketed: bool | None = None,
    ) -> Path:
        cid = _safe_part_val(str(row["campaign_id"]))
        base = self._tables_root / table_name / f"campaign_id={cid}"
        if table_name == "runs":
            sys_name = _safe_part_val(str(row.get("system", "local")))
            return base / f"system={sys_name}"
        if table_name == "metrics_timeseries":
            use_bucket = self._high_scale_bucketed if bucketed is None else bucketed
            rid = str(row["run_id"])
            if use_bucket:
                return base / f"run_bucket={run_bucket(rid)}"
            return base / f"run_id={_safe_part_val(rid)}"
        return base

    def read_manifest(self, table_name: str) -> dict[str, Any]:
        manifest_path = self._tables_root / table_name / "_manifest.json"
        if not manifest_path.is_file():
            return {
                "schema_version": SCHEMA_VERSION,
                "table": table_name,
                "snapshot_id": None,
                "files": [],
                "superseded_files": [],
                "row_count": 0,
                "updated_at": None,
            }
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    def _update_manifest(
        self,
        table_name: str,
        added_files: Sequence[Path],
        added_rows: int,
        *,
        removed_files: Sequence[str] = (),
        replace_row_count: int | None = None,
    ) -> dict[str, Any]:
        manifest = self.read_manifest(table_name)
        table_dir = self._tables_root / table_name
        existing_files = [f for f in manifest.get("files", []) if f not in set(removed_files)]
        for fpath in added_files:
            rel = fpath.relative_to(table_dir).as_posix()
            if rel not in existing_files:
                existing_files.append(rel)

        superseded = list(manifest.get("superseded_files", []))
        now_ts = utc_now().timestamp()
        superseded.extend({"path": rel, "superseded_at": now_ts} for rel in removed_files)

        updated = {
            "schema_version": SCHEMA_VERSION,
            "table": table_name,
            "snapshot_id": generate_ulid(),
            "files": sorted(existing_files),
            "superseded_files": superseded,
            "row_count": (
                replace_row_count
                if replace_row_count is not None
                else int(manifest.get("row_count", 0)) + added_rows
            ),
            "updated_at": format_utc_iso(utc_now()),
        }
        _atomic_write_json(table_dir / "_manifest.json", updated)
        return updated

    def append_rows(
        self,
        table_name: str,
        rows: Sequence[Mapping[str, Any]],
        *,
        bucketed: bool | None = None,
    ) -> list[Path]:
        """Append rows to a canonical table (Parquet + optional/fallback SQLite)."""
        if table_name not in TABLE_COLUMNS:
            raise ValueError(f"Unknown lakehouse table: {table_name!r}")
        if not rows:
            return []

        if self._force_sqlite_only or not self._use_parquet():
            self._sqlite.append_rows(table_name, rows)
            return [self._sqlite.db_path]

        if self._mirror_sqlite_fallback:
            self._sqlite.append_rows(table_name, rows)

        # Group rows by Hive partition directory
        grouped: dict[Path, list[dict[str, Any]]] = {}
        for row in rows:
            norm = normalize_table_row(table_name, row)
            pdir = self._partition_dir(table_name, norm, bucketed=bucketed)
            grouped.setdefault(pdir, []).append(norm)

        written_paths: list[Path] = []
        total_rows = 0
        for pdir, part_rows in sorted(grouped.items()):
            if table_name == "metrics_timeseries":
                part_rows.sort(
                    key=lambda r: (
                        str(r["run_id"]),
                        str(r["metric_name"]),
                        r["step"] if r["step"] is not None else -1,
                        int(r["attempt"]),
                        r["timestamp"].timestamp(),
                    )
                )
            arrow_tbl = _rows_to_arrow_table(table_name, part_rows, already_normalized=True)
            rg_size = 250_000 if table_name == "metrics_timeseries" else None
            part_path = pdir / f"part-{generate_ulid()}.parquet"
            _atomic_write_parquet(part_path, arrow_tbl, row_group_size=rg_size)
            written_paths.append(part_path)
            total_rows += len(part_rows)

        self._update_manifest(table_name, written_paths, total_rows)
        return written_paths

    # ------------------------------------------------------------------
    # StateEvent -> Lakehouse Table Ingestion
    # ------------------------------------------------------------------

    def ingest_state_events(
        self,
        campaign_id: str,
        events: Sequence[StateEvent],
        *,
        campaign_ir_json: str | None = None,
        state_store_uri: str = "",
        git_sha: str | None = None,
        git_dirty: bool | None = None,
    ) -> dict[str, int]:
        """Project a stream of `StateEvent`s into the 7 canonical Lakehouse tables."""
        buckets: dict[str, list[dict[str, Any]]] = {t: [] for t in TABLE_NAMES}
        run_meta: dict[str, dict[str, Any]] = {}

        for ev in events:
            if ev.campaign_id != campaign_id:
                continue
            et = ev.event_type
            p = ev.payload
            ts = ev.timestamp_utc

            if et == EventType.CAMPAIGN_CREATED:
                buckets["campaigns"].append(
                    {
                        "campaign_id": campaign_id,
                        "name": str(p.get("name", campaign_id)),
                        "mode": str(p.get("mode", "matrix")),
                        "ir_json": campaign_ir_json or p.get("ir_json") or "{}",
                        "state_store_uri": str(p.get("state_store_uri", state_store_uri)),
                        "git_sha": p.get("git_sha", git_sha),
                        "git_dirty": p.get("git_dirty", git_dirty),
                        "created_at": ts,
                        "updated_at": ts,
                        "status": str(p.get("status", RunStatus.PENDING.value)),
                        "tags": p.get("tags"),
                        "metadata_json": p.get("metadata"),
                    }
                )
            elif et in (EventType.CAMPAIGN_STATUS_CHANGED, EventType.CAMPAIGN_COMPLETED):
                if buckets["campaigns"]:
                    base = dict(buckets["campaigns"][-1])
                    base["status"] = str(
                        p.get(
                            "status",
                            (
                                RunStatus.SUCCEEDED.value
                                if et == EventType.CAMPAIGN_COMPLETED
                                else base["status"]
                            ),
                        )
                    )
                    base["updated_at"] = ts
                    buckets["campaigns"].append(base)
            elif et == EventType.RUN_REGISTERED and ev.run_id:
                r = {
                    "run_id": ev.run_id,
                    "parent_run_id": p.get("parent_run_id"),
                    "campaign_id": campaign_id,
                    "frontier_id": p.get("frontier_id"),
                    "application": p.get("application"),
                    "workload": str(p.get("workload", "unknown")),
                    "experiment_name": p.get("experiment_name") or ev.run_id,
                    "system": str(p.get("system", "local")),
                    "env_hash": str(p.get("env_hash", "")),
                    "params": p.get("params") or {},
                    "status": RunStatus.PENDING.value,
                    "attempts": 0,
                    "materialize_mode": p.get("materialize_mode"),
                    "ir_sha256": p.get("ir_sha256"),
                    "tags": p.get("tags"),
                    "updated_at": ts,
                }
                run_meta[ev.run_id] = r
                buckets["runs"].append(dict(r))
            elif et == EventType.RUN_STARTED and ev.run_id:
                att = ev.attempt or 1
                if ev.run_id in run_meta:
                    rm = run_meta[ev.run_id]
                    rm["status"] = RunStatus.RUNNING.value
                    rm["attempts"] = max(int(rm["attempts"]), att)
                    rm.setdefault("start_ts", ts)
                    rm["updated_at"] = ts
                    buckets["runs"].append(dict(rm))
                buckets["attempts"].append(
                    {
                        "campaign_id": campaign_id,
                        "run_id": ev.run_id,
                        "attempt": att,
                        "status": RunStatus.RUNNING.value,
                        "nodes": p.get("nodes"),
                        "host_topology_hash": p.get("host_topology_hash"),
                        "start_ts": ts,
                        "updated_at": ts,
                    }
                )
            elif et == EventType.ATTEMPT_FINISHED and ev.run_id:
                att = ev.attempt or 1
                buckets["attempts"].append(
                    {
                        "campaign_id": campaign_id,
                        "run_id": ev.run_id,
                        "attempt": att,
                        "status": str(p.get("status", RunStatus.SUCCEEDED.value)),
                        "exit_code": p.get("exit_code"),
                        "wall_sec": p.get("wall_sec"),
                        "end_ts": ts,
                        "updated_at": ts,
                    }
                )
            elif (
                et
                in (
                    EventType.RUN_COMPLETED,
                    EventType.RUN_FAILED,
                    EventType.RUN_EARLY_STOPPED,
                    EventType.RUN_CANCELED,
                )
                and ev.run_id
            ):
                status_map = {
                    EventType.RUN_COMPLETED: RunStatus.SUCCEEDED.value,
                    EventType.RUN_FAILED: RunStatus.FAILED.value,
                    EventType.RUN_EARLY_STOPPED: RunStatus.EARLY_STOPPED.value,
                    EventType.RUN_CANCELED: RunStatus.CANCELED.value,
                }
                if ev.run_id in run_meta:
                    rm = run_meta[ev.run_id]
                    rm["status"] = status_map[et]
                    rm["end_ts"] = ts
                    if p.get("wall_sec") is not None:
                        rm["wall_sec"] = float(p["wall_sec"])
                    if p.get("prov_artifact_id") is not None:
                        rm["prov_artifact_id"] = str(p["prov_artifact_id"])
                    rm["updated_at"] = ts
                    buckets["runs"].append(dict(rm))
            elif et == EventType.METRIC_SUMMARY and ev.run_id:
                buckets["metrics_summary"].append(
                    {
                        "campaign_id": campaign_id,
                        "run_id": ev.run_id,
                        "attempt": ev.attempt,
                        "metric_name": str(p["metric_name"]),
                        "value": p.get("value"),
                        "value_str": p.get("value_str"),
                        "unit": p.get("unit"),
                        "context": str(p.get("context", "eval")),
                        "source": str(p.get("source", "sdk")),
                        "fom_context": p.get("fom_context"),
                        "fom_type": p.get("fom_type"),
                        "higher_is_better": p.get("higher_is_better"),
                        "recorded_at": ts,
                    }
                )
            elif et == EventType.METRIC_STEP and ev.run_id:
                metrics = p.get("metrics") or {}
                step = p.get("step")
                for m_name, m_val in metrics.items():
                    if isinstance(m_val, (int, float)) and not isinstance(m_val, bool):
                        buckets["metrics_timeseries"].append(
                            {
                                "campaign_id": campaign_id,
                                "run_id": ev.run_id,
                                "attempt": ev.attempt or 1,
                                "step": int(step) if step is not None else None,
                                "timestamp": ts,
                                "wall_rel_sec": p.get("wall_rel_sec"),
                                "metric_name": str(m_name),
                                "value": float(m_val),
                                "unit": p.get("unit"),
                                "context": str(p.get("context", "train")),
                                "source": str(p.get("source", "sdk")),
                                "scope": str(p.get("scope", "global")),
                                "entity_id": p.get("entity_id"),
                            }
                        )
            elif et == EventType.ASSERTION_RECORDED:
                buckets["assertions"].append(
                    {
                        "assertion_id": str(p.get("assertion_id", ev.event_id)),
                        "run_id": ev.run_id,
                        "campaign_id": campaign_id,
                        "assertion_name": str(p["assertion_name"]),
                        "assertion_type": str(p.get("assertion_type", "fom_comparison")),
                        "scope": str(p.get("scope", "run" if ev.run_id else "campaign")),
                        "status": str(p.get("status", "PASS")),
                        "metric_name": p.get("metric_name"),
                        "observed": p.get("observed"),
                        "expected": p.get("expected"),
                        "observed_str": p.get("observed_str"),
                        "expected_str": p.get("expected_str"),
                        "test_method": p.get("test_method"),
                        "p_value": p.get("p_value"),
                        "ci_low": p.get("ci_low"),
                        "ci_high": p.get("ci_high"),
                        "effect_size": p.get("effect_size"),
                        "effect_size_pct": p.get("effect_size_pct"),
                        "sample_n": p.get("sample_n"),
                        "n_baseline": p.get("n_baseline"),
                        "n_candidate": p.get("n_candidate"),
                        "baseline_ref": p.get("baseline_ref"),
                        "message": p.get("message"),
                        "evaluated_at": ts,
                    }
                )
            elif et in (EventType.ARTIFACT_REGISTERED, EventType.ARTIFACT_PRUNED):
                buckets["artifacts"].append(
                    {
                        "artifact_id": str(p.get("artifact_id", ev.event_id)),
                        "campaign_id": campaign_id,
                        "run_id": p.get("run_id", ev.run_id),
                        "attempt": p.get("attempt", ev.attempt),
                        "name": p.get("name"),
                        "role": str(p.get("role", "log")),
                        "storage_mode": str(p.get("storage_mode", "reference")),
                        "fingerprint_scheme": str(p.get("fingerprint_scheme", "sha256")),
                        "sha256_or_fingerprint": str(p.get("sha256_or_fingerprint", "")),
                        "uri": str(p.get("uri", "")),
                        "media_type": p.get("media_type"),
                        "size_bytes": p.get("size_bytes"),
                        "croissant_uri": p.get("croissant_uri"),
                        "retention_policy": p.get("retention_policy"),
                        "metadata": p.get("metadata"),
                        "status": (
                            "PRUNED"
                            if et == EventType.ARTIFACT_PRUNED
                            else str(p.get("status", "ACTIVE"))
                        ),
                        "created_at": p.get("created_at") or ts,
                        "pruned_at": (
                            ts if et == EventType.ARTIFACT_PRUNED else p.get("pruned_at")
                        ),
                        "updated_at": ts,
                    }
                )

        counts: dict[str, int] = {}
        for tname, trows in buckets.items():
            if trows:
                self.append_rows(tname, trows)
            counts[tname] = len(trows)
        return counts

    # ------------------------------------------------------------------
    # Single-Writer Spool Ingestion & Parquet Compaction
    # ------------------------------------------------------------------

    def ingest_spool(self, campaign_id: str) -> dict[str, int]:
        """Ingest spooled `.jsonl.gz` files from compute-node ring buffers into Lakehouse."""
        jsonl_dir = self._spool_root / "jsonl" / _safe_part_val(campaign_id)
        counts: dict[str, int] = {"metrics_timeseries": 0, "metrics_summary": 0}
        if not jsonl_dir.exists():
            return counts

        done_dir = jsonl_dir / ".ingested"
        done_dir.mkdir(parents=True, exist_ok=True)
        ts_rows: list[dict[str, Any]] = []
        sum_rows: list[dict[str, Any]] = []
        processed: list[Path] = []

        for gz_file in sorted(jsonl_dir.glob("*.jsonl.gz")):
            raw_text = gzip.decompress(gz_file.read_bytes()).decode("utf-8")
            for line in raw_text.splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                kind = rec.get("record_type") or rec.get("kind", "timeseries")
                if kind == "summary":
                    sum_rows.append(rec)
                elif kind == "timeseries":
                    ts_rows.append(rec)
            processed.append(gz_file)

        if ts_rows:
            self.append_rows("metrics_timeseries", ts_rows)
            counts["metrics_timeseries"] = len(ts_rows)
        if sum_rows:
            self.append_rows("metrics_summary", sum_rows)
            counts["metrics_summary"] = len(sum_rows)

        for gz_file in processed:
            os.replace(str(gz_file), str(done_dir / gz_file.name))

        return counts

    def flush_sqlite_to_parquet(self, campaign_id: str | None = None) -> dict[str, int]:
        """Losslessly flush rows from `_catalog/catalog_fallback.sqlite` into Parquet tables."""
        if not self._use_parquet() or not self._sqlite.exists():
            return {}
        counts: dict[str, int] = {}
        for tname in TABLE_NAMES:
            rows = self._sqlite.fetch_table_rows(tname, campaign_id=campaign_id)
            if rows:
                self.append_rows(tname, rows)
            counts[tname] = len(rows)
        return counts

    def compact(
        self,
        campaign_id: str,
        *,
        state_store: StateStore | None = None,
        lease: Lease | None = None,
        owner_id: str = "compactor:local",
        gc_grace_sec: float = DEFAULT_COMPACTION_GC_GRACE_SEC,
        now: datetime | None = None,
    ) -> dict[str, int]:
        """Single-writer lease-fenced compaction across spool files and Parquet partitions."""
        acquired_here = False
        active_lease = lease
        if state_store is not None and active_lease is None:
            active_lease = state_store.try_acquire_lease(
                campaign_id, "compactor", owner_id, ttl_sec=120.0
            )
            if active_lease is None:
                raise LeaseConflictError(
                    f"Could not acquire 'compactor' lease for campaign {campaign_id}"
                )
            acquired_here = True

        try:
            self.ingest_spool(campaign_id)
            compacted_counts: dict[str, int] = {}
            if not self._use_parquet():
                return compacted_counts

            import pyarrow as pa
            import pyarrow.parquet as pq

            ref_ts = (now or utc_now()).timestamp()
            cid_part = f"campaign_id={_safe_part_val(campaign_id)}"

            for tname in TABLE_NAMES:
                tdir = self._tables_root / tname
                cdir = tdir / cid_part
                if not cdir.exists():
                    continue
                # Find leaf partition directories containing >= 2 parquet files
                leaf_dirs: dict[Path, list[Path]] = {}
                for pfile in sorted(cdir.rglob("*.parquet")):
                    leaf_dirs.setdefault(pfile.parent, []).append(pfile)

                added: list[Path] = []
                removed_rels: list[str] = []
                total_rows = 0

                for leaf, part_files in sorted(leaf_dirs.items()):
                    if len(part_files) < 2:
                        continue
                    tables = [pq.read_table(str(p)) for p in part_files]
                    merged = pa.concat_tables(tables, promote_options="permissive")
                    new_part = leaf / f"part-{generate_ulid()}.parquet"
                    _atomic_write_parquet(new_part, merged)
                    added.append(new_part)
                    total_rows += merged.num_rows
                    removed_rels.extend(old.relative_to(tdir).as_posix() for old in part_files)

                if added:
                    self._update_manifest(
                        tname,
                        added,
                        0,
                        removed_files=removed_rels,
                    )
                    compacted_counts[tname] = total_rows

                # Garbage-collect superseded parts strictly older than gc_grace_sec
                manifest = self.read_manifest(tname)
                kept_superseded: list[dict[str, Any]] = []
                changed_gc = False
                for entry in manifest.get("superseded_files", []):
                    age = ref_ts - float(entry.get("superseded_at", ref_ts))
                    if age >= gc_grace_sec:
                        (tdir / entry["path"]).unlink(missing_ok=True)
                        changed_gc = True
                    else:
                        kept_superseded.append(entry)
                if changed_gc:
                    manifest["superseded_files"] = kept_superseded
                    manifest["updated_at"] = format_utc_iso(utc_now())
                    _atomic_write_json(tdir / "_manifest.json", manifest)

            return compacted_counts
        finally:
            if acquired_here and state_store is not None and active_lease is not None:
                state_store.release_lease(active_lease)


_PROTECTED_RUN_STATUSES: frozenset[str] = frozenset(
    {
        "QUEUED",
        "RUNNING",
        "RESUMING",
        "VERIFYING",
        "PREEMPTED",
        "WALLTIME_LIMIT",
        "HW_FAULT",
        "SUCCEEDED",
        "FAILED",
        "EARLY_STOPPED",
    }
)


def _has_any_parquet(lh_root: Path) -> bool:
    tables_root = lh_root / "tables" / "v2"
    if not tables_root.exists():
        return False
    return any(
        (tables_root / t).exists() and any((tables_root / t).rglob("*.parquet"))
        for t in TABLE_NAMES
    )


def _as_utc_dt(val: Any) -> datetime | None:
    if val is None:
        return None
    if isinstance(val, datetime):
        return (
            val.replace(tzinfo=timezone.utc)
            if val.tzinfo is None
            else val.astimezone(timezone.utc)
        )
    try:
        return parse_utc_iso(str(val))
    except Exception:
        return None


def _try_normalize_digest(raw: Any) -> str | None:
    if not raw:
        return None
    try:
        return normalize_sha256_hex(str(raw))
    except ValueError:
        return None


_RECONSTRUCTED_MANIFEST_FILENAME = "RECONSTRUCTED_MANIFEST.json"
_EXPERIMENT_LEAF_MARKERS = frozenset(
    {
        _RECONSTRUCTED_MANIFEST_FILENAME,
        "execute_experiment",
        "experiment_ir.json",
        "ramble_app_inventory.json",
    }
)


def _discover_active_campaign_id(
    lh_root: Path,
    *,
    workspace_root: Path | None = None,
) -> str | None:
    candidates: list[Path] = []
    if workspace_root is not None:
        candidates.append(workspace_root / ".ramble" / "ir" / "campaign.ir.json")
    if lh_root.parent.name == ".ramble":
        candidates.append(lh_root.parent / "ir" / "campaign.ir.json")
    for ir_path in candidates:
        if not ir_path.is_file():
            continue
        try:
            doc = json.loads(ir_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        cid = doc.get("campaign_id") if isinstance(doc, Mapping) else None
        if cid:
            return str(cid)
    return None


def _is_safe_path_within(path: Path, boundary: Path) -> bool:
    """Return True if `path` is NOT a symlink and resolves within `boundary`."""
    if path.is_symlink():
        return False
    try:
        resolved = path.resolve()
        return resolved == boundary or resolved.is_relative_to(boundary)
    except OSError:
        return False


def _discover_kept_campaign_ids(
    lh_root: Path,
    *,
    active_campaign_id: str | None = None,
    workspace_root: Path | None = None,
    prefer_duckdb: bool = True,
) -> set[str]:
    """Return campaign IDs that must NEVER be cleaned as stale (active or executed)."""
    kept: set[str] = set()
    resolved_active = (
        active_campaign_id
        if active_campaign_id is not None
        else _discover_active_campaign_id(lh_root, workspace_root=workspace_root)
    )
    if resolved_active:
        kept.add(resolved_active)

    has_parquet = _has_any_parquet(lh_root)
    has_sqlite = SqliteFallbackCatalog(lh_root).exists()
    if not has_parquet and not has_sqlite:
        return kept

    catalog = LakehouseCatalog(lh_root, prefer_duckdb=prefer_duckdb)
    # Never load giant `ir_json` blobs: project only campaign_id + status!
    for camp in catalog.query("SELECT campaign_id, status FROM campaigns"):
        cid = str(camp.get("campaign_id") or "")
        if not cid:
            continue
        if str(camp.get("status") or "").upper() not in ("STAGING", "CANCELED"):
            kept.add(cid)

    for att in catalog.query("SELECT DISTINCT campaign_id FROM attempts"):
        cid = str(att.get("campaign_id") or "")
        if cid:
            kept.add(cid)

    protected_sql = ", ".join(f"'{s}'" for s in sorted(_PROTECTED_RUN_STATUSES))
    for run in catalog.query(
        "SELECT DISTINCT campaign_id FROM runs "
        f"WHERE COALESCE(attempts, 0) > 0 OR UPPER(COALESCE(status, '')) IN ({protected_sql})"
    ):
        cid = str(run.get("campaign_id") or "")
        if cid:
            kept.add(cid)

    return kept


def _find_manifest_dirs(search_root: Path, ws_root: Path) -> list[Path]:
    """Find non-symlink dirs containing `RECONSTRUCTED_MANIFEST.json` under `search_root`."""
    if not search_root.exists() or search_root.is_symlink() or not search_root.is_dir():
        return []
    if not _is_safe_path_within(search_root, ws_root):
        return []

    found: list[Path] = []
    for root, dirs, files in os.walk(search_root, topdown=True, followlinks=False):
        root_path = Path(root)
        if not _is_safe_path_within(root_path, ws_root):
            dirs[:] = []
            continue
        if _RECONSTRUCTED_MANIFEST_FILENAME in files:
            manifest_file = root_path / _RECONSTRUCTED_MANIFEST_FILENAME
            if not manifest_file.is_symlink():
                found.append(root_path)
            dirs[:] = []
            continue
        # Never descend into symlinked subdirectories
        dirs[:] = sorted(d for d in dirs if not (root_path / d).is_symlink())
    return sorted(found)


def _find_experiment_entries_for_cleanup(experiments_root: Path, ws_root: Path) -> list[Path]:
    """Identify leaf experiment directories/symlinks under `experiments_root` safely."""
    if (
        not experiments_root.exists()
        or experiments_root.is_symlink()
        or not experiments_root.is_dir()
    ):
        return []
    if not _is_safe_path_within(experiments_root, ws_root):
        return []

    targets: list[Path] = []

    def _walk(cur: Path) -> None:
        try:
            entries = sorted(cur.iterdir(), key=lambda p: p.name)
        except OSError:
            return
        real_subdirs: list[Path] = []
        file_names: set[str] = set()
        for entry in entries:
            if entry.is_symlink():
                targets.append(entry)
            elif entry.is_dir():
                real_subdirs.append(entry)
            else:
                file_names.add(entry.name)
        if cur != experiments_root and (file_names & _EXPERIMENT_LEAF_MARKERS):
            # Undo any symlink targets recorded directly inside this leaf; removing `cur` drops all
            targets[:] = [t for t in targets if t.parent != cur]
            targets.append(cur)
            return
        if not real_subdirs:
            if cur != experiments_root and file_names:
                targets[:] = [t for t in targets if t.parent != cur]
                targets.append(cur)
            elif cur != experiments_root and not entries:
                targets.append(cur)
            return
        for sub in real_subdirs:
            if _is_safe_path_within(sub, ws_root):
                _walk(sub)

    _walk(experiments_root)
    return sorted(dict.fromkeys(targets))


def _prune_empty_parents(
    removed_paths: Sequence[Path],
    stop_roots: Sequence[Path],
    ws_root: Path,
    *,
    dry_run: bool,
) -> int:
    """Prune now-empty parent directories upward up to and including each `stop_root`."""
    stop_set = {r for r in stop_roots if r.exists() and not r.is_symlink()}
    if not dry_run:
        pruned = 0
        candidates: set[Path] = set()
        for p in removed_paths:
            cur = p.parent
            while cur != cur.parent and _is_safe_path_within(cur, ws_root):
                if any(cur == sr or cur.is_relative_to(sr) for sr in stop_set):
                    candidates.add(cur)
                if cur in stop_set:
                    break
                cur = cur.parent
        # Also include stop roots themselves in case they became empty
        candidates.update(stop_set)
        # Process deepest directories first
        for cand in sorted(candidates, key=lambda d: len(d.parts), reverse=True):
            if not cand.exists() or cand.is_symlink() or not cand.is_dir():
                continue
            if not _is_safe_path_within(cand, ws_root):
                continue
            try:
                if not any(cand.iterdir()):
                    cand.rmdir()
                    pruned += 1
            except OSError:
                continue
        return pruned

    # Dry-run simulation: count directories that would become empty if `removed_paths` were gone
    gone: set[Path] = set(removed_paths)
    candidates = set()
    for p in removed_paths:
        cur = p.parent
        while cur != cur.parent and _is_safe_path_within(cur, ws_root):
            if any(cur == sr or cur.is_relative_to(sr) for sr in stop_set):
                candidates.add(cur)
            if cur in stop_set:
                break
            cur = cur.parent
    pruned = 0
    for cand in sorted(candidates, key=lambda d: len(d.parts), reverse=True):
        if cand in gone or not cand.exists() or cand.is_symlink() or not cand.is_dir():
            continue
        try:
            remaining = [child for child in cand.iterdir() if child not in gone]
        except OSError:
            continue
        if not remaining:
            gone.add(cand)
            pruned += 1
    return pruned


def clean_materialized_dirs(
    workspace_root: Path | str,
    *,
    lakehouse_root: Path | str | None = None,
    active_campaign_id: str | None = None,
    mode: Literal["stale", "materialized", "experiments"] = "stale",
    dry_run: bool = False,
    prefer_duckdb: bool = True,
) -> dict[str, Any]:
    """Safely remove reconstructed or experiment directories under a Ramble workspace.

    Modes:
    - `"stale"`: removes directories containing `RECONSTRUCTED_MANIFEST.json` under
      `<ws>/experiments/` and `<ws>/.ramble/inspected/` whose `campaign_id` is NOT the
      active campaign and NOT a kept/executed campaign in the Lakehouse (including orphaned
      dirs whose `campaign_id` was already pruned in a prior `workspace clean`).
    - `"materialized"`: removes ALL directories containing `RECONSTRUCTED_MANIFEST.json`
      under `<ws>/experiments/` and `<ws>/.ramble/inspected/` (preserving hand-created /
      eager v1 experiment directories that lack `RECONSTRUCTED_MANIFEST.json`).
    - `"experiments"`: removes ALL experiment directories under `<ws>/experiments/`.

    Never follows or deletes symlink targets outside `workspace_root`. After removing
    matched directories, prunes empty parent directories up to and including
    `<ws>/experiments` and `<ws>/.ramble/inspected`.
    """
    if mode not in ("stale", "materialized", "experiments"):
        raise ValueError(f"Unsupported clean_materialized_dirs mode: {mode!r}")

    ws_root = Path(workspace_root).expanduser().resolve()
    experiments_root = ws_root / "experiments"
    inspected_root = ws_root / ".ramble" / "inspected"
    lh_root = (
        Path(lakehouse_root).expanduser().resolve()
        if lakehouse_root is not None
        else (ws_root / ".ramble" / "lakehouse")
    )

    matched_targets: list[Path] = []
    stop_roots: list[Path] = []

    if mode in ("stale", "materialized"):
        stop_roots = [experiments_root, inspected_root]
        candidates = _find_manifest_dirs(experiments_root, ws_root) + _find_manifest_dirs(
            inspected_root, ws_root
        )
        if mode == "materialized":
            matched_targets = candidates
        else:
            kept_cids = _discover_kept_campaign_ids(
                lh_root,
                active_campaign_id=active_campaign_id,
                workspace_root=ws_root,
                prefer_duckdb=prefer_duckdb,
            )
            for mdir in candidates:
                manifest_path = mdir / _RECONSTRUCTED_MANIFEST_FILENAME
                try:
                    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
                except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                    continue
                if not isinstance(doc, Mapping):
                    continue
                m_cid = doc.get("campaign_id")
                if not isinstance(m_cid, str) or not m_cid:
                    continue
                if m_cid not in kept_cids:
                    matched_targets.append(mdir)
    else:
        stop_roots = [experiments_root]
        matched_targets = _find_experiment_entries_for_cleanup(experiments_root, ws_root)

    matched_targets = sorted(dict.fromkeys(matched_targets))
    removed_paths: list[Path] = []

    if not dry_run:
        for target in matched_targets:
            if target.is_symlink():
                # Unlink ONLY the symlink itself; NEVER traverse or remove external target!
                if _is_safe_path_within(target.parent, ws_root):
                    target.unlink(missing_ok=True)
                    removed_paths.append(target)
            elif target.is_dir() and _is_safe_path_within(target, ws_root):
                # shutil.rmtree unlinks internal symlinks without deleting symlink targets
                shutil.rmtree(target)
                removed_paths.append(target)
            elif target.is_file() and _is_safe_path_within(target.parent, ws_root):
                target.unlink(missing_ok=True)
                removed_paths.append(target)

        if (
            mode == "experiments"
            and experiments_root.exists()
            and not experiments_root.is_symlink()
            and _is_safe_path_within(experiments_root, ws_root)
        ):
            # Safely remove any residual non-directory stray files/symlinks under `experiments/`
            for root, dirs, files in os.walk(experiments_root, topdown=False, followlinks=False):
                rpath = Path(root)
                if not _is_safe_path_within(rpath, ws_root):
                    continue
                for fname in files:
                    fpath = rpath / fname
                    fpath.unlink(missing_ok=True)
                for dname in dirs:
                    dpath = rpath / dname
                    if dpath.is_symlink():
                        dpath.unlink(missing_ok=True)
        pruned_empty_parents = _prune_empty_parents(
            removed_paths, stop_roots, ws_root, dry_run=False
        )
    else:
        removed_paths = list(matched_targets)
        pruned_empty_parents = _prune_empty_parents(
            removed_paths, stop_roots, ws_root, dry_run=True
        )
        if (
            mode == "experiments"
            and not removed_paths
            and experiments_root.is_dir()
            and not experiments_root.is_symlink()
        ):
            try:
                if not any(experiments_root.iterdir()):
                    pruned_empty_parents = 1
            except OSError:
                pass

    removed_strs = [str(p) for p in removed_paths]
    return {
        "mode": mode,
        "removed_dirs": removed_strs,
        "removed_count": len(removed_strs),
        "pruned_empty_parents": pruned_empty_parents,
        "dry_run": bool(dry_run),
    }


def retire_superseded_staging_campaigns(
    lakehouse_root: Path | str,
    new_campaign_id: str,
    *,
    prefer_duckdb: bool = True,
) -> list[str]:
    """Retire superseded un-executed `STAGING` campaigns by appending `CANCELED` rows.

    Inspects deduplicated `campaigns`, `attempts`, and `runs` in `lakehouse_root`
    WITHOUT loading large `ir_json` blobs into RAM or duplicating them in tombstone rows
    (appended `CANCELED` campaign tombstones store lightweight `ir_json="{}"`).
    Any campaign with `campaign_id != new_campaign_id`, latest status `"STAGING"`,
    zero executed rows in `attempts`, and zero executed/in-flight runs is marked
    `"CANCELED"` (both campaign row and its `STAGING` run rows) using strictly newer
    `updated_at` timestamps so append-only Parquet and SQLite views stay consistent.
    NEVER retires executed (`RUNNING`, `SUCCEEDED`, `FAILED`, `EARLY_STOPPED`) campaigns.
    """
    lh_root = Path(lakehouse_root).expanduser().resolve()
    has_parquet = _has_any_parquet(lh_root)
    has_sqlite = SqliteFallbackCatalog(lh_root).exists()
    if not has_parquet and not has_sqlite:
        return []

    catalog = LakehouseCatalog(lh_root, prefer_duckdb=prefer_duckdb)
    # Exclude `ir_json` from SELECT so retiring never loads giant 100+ MB campaign IR blobs!
    camp_rows = catalog.query(
        "SELECT schema_version, campaign_id, name, mode, state_store_uri, "
        "git_sha, git_dirty, created_at, updated_at, status, tags, metadata_json "
        "FROM campaigns"
    )
    if not camp_rows:
        return []

    att_rows = catalog.query("SELECT DISTINCT campaign_id FROM attempts")
    executed_cids = {str(r["campaign_id"]) for r in att_rows if r.get("campaign_id")}

    candidate_camps: list[dict[str, Any]] = []
    for camp in camp_rows:
        cid = str(camp.get("campaign_id") or "")
        if not cid or cid == new_campaign_id:
            continue
        if str(camp.get("status") or "").upper() != "STAGING":
            continue
        if cid in executed_cids:
            continue
        candidate_camps.append(camp)

    if not candidate_camps:
        return []

    canceled_campaigns: list[dict[str, Any]] = []
    canceled_runs: list[dict[str, Any]] = []
    retired_ids: list[str] = []

    for camp in candidate_camps:
        cid = str(camp["campaign_id"])
        run_rows = catalog.query("SELECT * FROM runs WHERE campaign_id = ?", (cid,))
        has_protected_run = any(
            str(r.get("status") or "").upper() in _PROTECTED_RUN_STATUSES
            or int(r.get("attempts") or 0) > 0
            for r in run_rows
        )
        if has_protected_run:
            continue

        existing_ts: list[datetime] = []
        c_ts = _as_utc_dt(camp.get("updated_at"))
        if c_ts is not None:
            existing_ts.append(c_ts)
        for r in run_rows:
            r_ts = _as_utc_dt(r.get("updated_at"))
            if r_ts is not None:
                existing_ts.append(r_ts)

        now = utc_now()
        retire_ts = max(now, max(existing_ts) + timedelta(seconds=1)) if existing_ts else now

        camp_canceled = dict(camp)
        # Store lightweight valid JSON `{}` on tombstone row instead of duplicating huge ir_json
        camp_canceled["ir_json"] = "{}"
        camp_canceled["status"] = "CANCELED"
        camp_canceled["updated_at"] = retire_ts
        canceled_campaigns.append(camp_canceled)

        for r in run_rows:
            if str(r.get("status") or "").upper() != "CANCELED":
                run_canceled = dict(r)
                run_canceled["status"] = "CANCELED"
                run_canceled["updated_at"] = retire_ts
                canceled_runs.append(run_canceled)

        retired_ids.append(cid)

    if not retired_ids:
        return []

    force_sqlite_only = has_sqlite and not has_parquet
    writer = LakehouseWriter(
        lh_root,
        mirror_sqlite_fallback=(has_parquet and has_sqlite),
        force_sqlite_only=force_sqlite_only,
    )
    if canceled_campaigns:
        writer.append_rows("campaigns", canceled_campaigns)
    if canceled_runs:
        writer.append_rows("runs", canceled_runs)

    return sorted(retired_ids)


def prune_superseded_staging(
    lakehouse_root: Path | str,
    *,
    cas_root: Path | str | None = None,
    frontiers_dir: Path | str | None = None,
    active_campaign_id: str | None = None,
    workspace_root: Path | str | None = None,
    clean_stale_dirs: bool = True,
    dry_run: bool = False,
    prefer_duckdb: bool = True,
) -> dict[str, Any]:
    """Physically prune superseded staging-only campaigns from Parquet, SQLite, frontiers, and CAS.

    Only campaigns whose latest status is in `("STAGING", "CANCELED")`, whose
    `campaign_id != active_campaign_id`, and which have `0` rows in `attempts` and
    `0` runs in active/executed statuses are eligible. Preserves the active campaign,
    all executed campaigns, and any CAS blobs still referenced by remaining campaigns,
    frontier manifests, or `.ramble/inventory_index.json`.

    When `clean_stale_dirs=True` (default), also removes stale or orphaned reconstructed
    experiment directories (`RECONSTRUCTED_MANIFEST.json`) under `<ws>/experiments/` and
    `<ws>/.ramble/inspected/` belonging to superseded or previously-pruned campaigns.
    """
    lh_root = Path(lakehouse_root).expanduser().resolve()
    resolved_ws_root: Path | None = (
        Path(workspace_root).expanduser().resolve()
        if workspace_root is not None
        else (lh_root.parent.parent if lh_root.parent.name == ".ramble" else None)
    )
    resolved_active_cid = (
        active_campaign_id
        if active_campaign_id is not None
        else _discover_active_campaign_id(lh_root, workspace_root=resolved_ws_root)
    )
    has_parquet = _has_any_parquet(lh_root)
    sqlite_cat = SqliteFallbackCatalog(lh_root)
    has_sqlite = sqlite_cat.exists()

    pruned_cids: list[str] = []
    pruned_partitions = 0
    pruned_manifests = 0
    pruned_sqlite_rows = 0
    pruned_cas_blobs = 0

    if has_parquet or has_sqlite:
        catalog = LakehouseCatalog(lh_root, prefer_duckdb=prefer_duckdb)
        # Lightweight projection: NEVER pull 100+ MB `ir_json` blobs into RAM!
        camp_rows = catalog.query("SELECT campaign_id, status FROM campaigns")
        if camp_rows:
            att_rows = catalog.query("SELECT DISTINCT campaign_id FROM attempts")
            executed_cids = {str(r["campaign_id"]) for r in att_rows if r.get("campaign_id")}
            all_runs = catalog.query(
                "SELECT campaign_id, run_id, status, attempts, ir_sha256 FROM runs"
            )
            runs_by_cid: dict[str, list[dict[str, Any]]] = {}
            for r in all_runs:
                cid = str(r.get("campaign_id") or "")
                if cid:
                    runs_by_cid.setdefault(cid, []).append(r)

            for camp in camp_rows:
                cid = str(camp.get("campaign_id") or "")
                if not cid:
                    continue
                if resolved_active_cid is not None and cid == resolved_active_cid:
                    continue
                if str(camp.get("status") or "").upper() not in ("STAGING", "CANCELED"):
                    continue
                if cid in executed_cids:
                    continue
                c_runs = runs_by_cid.get(cid, [])
                if any(
                    str(r.get("status") or "").upper() in _PROTECTED_RUN_STATUSES
                    or int(r.get("attempts") or 0) > 0
                    for r in c_runs
                ):
                    continue
                pruned_cids.append(cid)

            pruned_cids = sorted(set(pruned_cids))

        if pruned_cids:
            pruned_set = set(pruned_cids)

            resolved_frontiers: Path | None = (
                Path(frontiers_dir).expanduser().resolve()
                if frontiers_dir is not None
                else (lh_root.parent / "frontiers" if lh_root.parent.name == ".ramble" else None)
            )
            resolved_cas: Path | None = (
                Path(cas_root).expanduser().resolve()
                if cas_root is not None
                else (lh_root.parent / "cas" if lh_root.parent.name == ".ramble" else None)
            )

            # Collect CAS digests exclusively owned by pruned campaigns before deleting partitions
            pruned_cas_digests: set[str] = set()
            kept_cas_digests: set[str] = set()
            if resolved_cas is not None and resolved_cas.is_dir():
                for cid, c_runs in runs_by_cid.items():
                    target_set = pruned_cas_digests if cid in pruned_set else kept_cas_digests
                    for r in c_runs:
                        d = _try_normalize_digest(r.get("ir_sha256"))
                        if d is not None:
                            target_set.add(d)

                art_rows = catalog.query(
                    "SELECT campaign_id, storage_mode, sha256_or_fingerprint FROM artifacts"
                )
                for a in art_rows:
                    if str(a.get("storage_mode") or "") != "cas":
                        continue
                    d = _try_normalize_digest(a.get("sha256_or_fingerprint"))
                    if d is None:
                        continue
                    cid = str(a.get("campaign_id") or "")
                    if cid in pruned_set:
                        pruned_cas_digests.add(d)
                    else:
                        kept_cas_digests.add(d)

                # Protect CAS digests referenced by .ramble/inventory_index.json
                inv_index_path = (
                    lh_root.parent / INVENTORY_INDEX_FILENAME
                    if lh_root.parent.name == ".ramble"
                    else resolved_cas.parent / INVENTORY_INDEX_FILENAME
                )
                if inv_index_path.is_file():
                    try:
                        inv_doc = json.loads(inv_index_path.read_text(encoding="utf-8"))
                        exps_map = (
                            inv_doc.get("experiments", {}) if isinstance(inv_doc, Mapping) else {}
                        )
                        if isinstance(exps_map, Mapping):
                            for entry in exps_map.values():
                                if isinstance(entry, Mapping):
                                    d = _try_normalize_digest(entry.get("cas_digest"))
                                    if d is not None:
                                        kept_cas_digests.add(d)
                    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                        pass

            # 1. Remove Parquet campaign_id=<cid> partitions & update _manifest.json
            tables_root = lh_root / "tables" / "v2"
            cid_part_names = {f"campaign_id={_safe_part_val(cid)}" for cid in pruned_cids}
            cid_part_prefixes = tuple(f"{name}/" for name in sorted(cid_part_names))

            for tname in TABLE_NAMES:
                for base_dir in (tables_root / tname, lh_root / tname):
                    if not base_dir.is_dir():
                        continue
                    removed_here = False
                    for part_name in sorted(cid_part_names):
                        cdir = base_dir / part_name
                        if cdir.exists():
                            pruned_partitions += 1
                            if not dry_run:
                                shutil.rmtree(cdir)
                                removed_here = True

                    manifest_path = base_dir / "_manifest.json"
                    if not dry_run and manifest_path.is_file():
                        try:
                            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                            manifest = None
                        if isinstance(manifest, dict):
                            orig_files = list(manifest.get("files", []))
                            new_files = [
                                f for f in orig_files if not str(f).startswith(cid_part_prefixes)
                            ]
                            orig_sup = list(manifest.get("superseded_files", []))
                            new_sup = [
                                entry
                                for entry in orig_sup
                                if not (
                                    isinstance(entry, Mapping)
                                    and str(entry.get("path", "")).startswith(cid_part_prefixes)
                                )
                            ]
                            if (
                                removed_here
                                or len(new_files) != len(orig_files)
                                or len(new_sup) != len(orig_sup)
                            ):
                                new_row_count = 0
                                if new_files and has_pyarrow():
                                    import pyarrow.parquet as pq

                                    for rel in new_files:
                                        pfile = base_dir / rel
                                        if pfile.is_file():
                                            new_row_count += int(
                                                pq.read_metadata(str(pfile)).num_rows
                                            )
                                manifest["snapshot_id"] = generate_ulid()
                                manifest["files"] = sorted(new_files)
                                manifest["superseded_files"] = new_sup
                                manifest["row_count"] = new_row_count
                                manifest["updated_at"] = format_utc_iso(utc_now())
                                _atomic_write_json(manifest_path, manifest)

            # 2. Remove rows from SQLite fallback catalog if present (and VACUUM to reclaim disk)
            if has_sqlite:
                if dry_run:
                    placeholders = ", ".join("?" for _ in pruned_cids)
                    conn = sqlite_cat.open_readonly()
                    try:
                        for tname in TABLE_NAMES:
                            row = conn.execute(
                                f"SELECT COUNT(*) FROM raw_{tname} "
                                f"WHERE campaign_id IN ({placeholders})",
                                tuple(pruned_cids),
                            ).fetchone()
                            if row is not None:
                                pruned_sqlite_rows += int(row[0])
                    finally:
                        conn.close()
                else:
                    pruned_sqlite_rows = sqlite_cat.delete_campaigns(pruned_cids)

            # 3. Remove frontier dispatch manifests belonging strictly to pruned campaigns
            if resolved_frontiers is not None and resolved_frontiers.is_dir():
                for mpath in sorted(resolved_frontiers.glob("*.json")):
                    if not mpath.is_file():
                        continue
                    try:
                        doc = json.loads(mpath.read_text(encoding="utf-8"))
                    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                        continue
                    if not isinstance(doc, Mapping):
                        continue
                    m_cid = str(doc.get("campaign_id") or "")
                    if m_cid in pruned_set:
                        pruned_manifests += 1
                        if not dry_run:
                            mpath.unlink(missing_ok=True)
                    else:
                        ir_refs = doc.get("experiment_ir_refs")
                        if isinstance(ir_refs, Mapping):
                            for ref_val in ir_refs.values():
                                d = _try_normalize_digest(ref_val)
                                if d is not None:
                                    kept_cas_digests.add(d)

            # 4. Prune CAS blobs exclusively owned by pruned staging campaigns
            if resolved_cas is not None and resolved_cas.is_dir():
                removable = sorted(pruned_cas_digests - kept_cas_digests)
                for digest in removable:
                    blob_path = resolved_cas / "sha256" / digest[:2] / digest[2:4] / digest
                    if blob_path.is_file():
                        pruned_cas_blobs += 1
                        if not dry_run:
                            try:
                                os.chmod(blob_path, 0o644)
                                blob_path.unlink(missing_ok=True)
                            except OSError:
                                pass

    # 5. Clean stale / orphaned reconstructed directories even when `pruned_cids` is empty
    removed_dirs: list[str] = []
    pruned_empty_parents = 0
    if clean_stale_dirs and resolved_ws_root is not None:
        dir_res = clean_materialized_dirs(
            resolved_ws_root,
            lakehouse_root=lh_root,
            active_campaign_id=resolved_active_cid,
            mode="stale",
            dry_run=dry_run,
            prefer_duckdb=prefer_duckdb,
        )
        removed_dirs = list(dir_res["removed_dirs"])
        pruned_empty_parents = int(dir_res["pruned_empty_parents"])

    return {
        "pruned_campaigns": pruned_cids,
        "pruned_campaign_count": len(pruned_cids),
        "pruned_partitions": pruned_partitions,
        "pruned_manifests": pruned_manifests,
        "pruned_sqlite_rows": pruned_sqlite_rows,
        "pruned_cas_blobs": pruned_cas_blobs,
        "removed_dirs": removed_dirs,
        "removed_dir_count": len(removed_dirs),
        "pruned_empty_parents": pruned_empty_parents,
        "dry_run": bool(dry_run),
    }


__all__ = [
    "DEFAULT_HIGH_SCALE_RUN_THRESHOLD",
    "DEFAULT_COMPACTION_GC_GRACE_SEC",
    "LakehouseWriter",
    "retire_superseded_staging_campaigns",
    "prune_superseded_staging",
    "clean_materialized_dirs",
]
