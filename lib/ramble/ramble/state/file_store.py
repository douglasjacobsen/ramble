# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Tier 1 Local & Parallel Filesystem StateStore (`file://`) — Air-Gapped HPC Safe.

Implements RFC 002 Section 3.1:
- Lock-free single-writer-per-file append-only JSONL journals (NEVER multi-node SQLite writes).
- Inline framing <= 3584 bytes (below POSIX 4096-byte PIPE_BUF) + spill blobs > 3584 bytes.
- Torn-tail recovery on active journals.
- Lock-free Lustre/GPFS-safe leases via `tmp + fsync + os.link` (zero `flock`) + `init_grace_sec`.
- Fenced frontier publication & claiming with stale-frontier rejection.
- Single-writer compaction via atomic `os.replace`.

Hard ADR-15 rule: Python 3.10+ stdlib only.
"""

from __future__ import annotations

import errno
import json
import logging
import operator
import os
import re
import sqlite3
from collections.abc import Callable, Collection, Mapping
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from ramble.ir.ids import generate_ulid
from ramble.state.fold import fold_campaign_snapshot, sort_events_causally
from ramble.state.models import (
    CRITICAL_FSYNC_EVENT_TYPES,
    CampaignSnapshot,
    EventCursor,
    EventType,
    FrontierAssignment,
    FrontierStatus,
    Lease,
    StateEvent,
    format_utc_iso,
    parse_utc_iso,
    utc_now,
)
from ramble.state.protocol import (
    LeaseConflictError,
    StaleFencingTokenError,
    StateStoreBase,
    StateStoreCapabilities,
    StateStoreError,
)

logger = logging.getLogger(__name__)

INLINE_EVENT_MAX_BYTES = 3584
_EPOCH_RE = re.compile(r"^epoch_(\d{10})\.json$")
_CLAIM_RE = re.compile(r"^(.+)\.claim_(\d{10})\.json$")
_FRONTIER_RE = re.compile(r"^seq_(\d{8})_(.+)\.json$")
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_component(value: str) -> str:
    cleaned = _SAFE_NAME_RE.sub("_", value.strip())
    if not cleaned or cleaned in (".", ".."):
        return "_unnamed"
    return cleaned[:160]


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _atomic_write_json(target: Path, payload: Mapping[str, Any]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.parent / f".tmp.{target.name}.{os.getpid()}.{generate_ulid()}"
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        os.write(fd, raw)
        os.fsync(fd)
    except Exception:
        os.close(fd)
        try:
            os.unlink(str(tmp_path))
        except OSError:
            pass
        raise
    else:
        os.close(fd)
    os.replace(str(tmp_path), str(target))
    _fsync_dir(target.parent)


def _atomic_publish_link(target: Path, payload: Mapping[str, Any]) -> bool:
    """Crash-safe atomic exclusive create via `tmp + fsync + os.link`.

    Falls back to `O_CREAT | O_EXCL` only when the filesystem does not support hard links
    (`EPERM` / `ENOTSUP` / `EXDEV`). Returns True on success, False on `FileExistsError`.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.parent / f".tmp.{target.name}.{os.getpid()}.{generate_ulid()}"
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        os.write(fd, raw)
        os.fsync(fd)
    finally:
        os.close(fd)

    try:
        try:
            os.link(str(tmp_path), str(target))
            _fsync_dir(target.parent)
            return True
        except FileExistsError:
            return False
        except OSError as exc:
            if exc.errno not in (errno.EPERM, errno.ENOTSUP, errno.EXDEV, errno.EOPNOTSUPP):
                raise
            # Fallback for filesystems without hard-link support (protected by init_grace_sec)
            try:
                ex_fd = os.open(str(target), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            except FileExistsError:
                return False
            try:
                os.write(ex_fd, raw)
                os.fsync(ex_fd)
            finally:
                os.close(ex_fd)
            _fsync_dir(target.parent)
            return True
    finally:
        try:
            os.unlink(str(tmp_path))
        except OSError:
            pass


def _parse_file_uri(uri: str | Path) -> tuple[Path, str]:
    if isinstance(uri, Path):
        resolved = uri.expanduser().resolve()
        return resolved, f"file://{resolved}"
    text = str(uri)
    if text.startswith("file://"):
        parsed = urlparse(text)
        raw_path = unquote(parsed.path)
        if parsed.netloc and parsed.netloc not in ("", "localhost"):
            raw_path = f"/{parsed.netloc}{raw_path}"
        resolved = Path(raw_path).expanduser().resolve()
        return resolved, f"file://{resolved}"
    resolved = Path(text).expanduser().resolve()
    return resolved, f"file://{resolved}"


class FileStateStore(StateStoreBase):
    """Tier 1 lock-free POSIX/Lustre/GPFS StateStore (`file://`)."""

    def __init__(
        self,
        uri: str | Path,
        *,
        clock_skew_margin_sec: float = 5.0,
        init_grace_sec: float = 10.0,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._root, self._uri = _parse_file_uri(uri)
        self._root.mkdir(parents=True, exist_ok=True)
        self._clock_skew_margin_sec = float(clock_skew_margin_sec)
        self._init_grace_sec = float(init_grace_sec)
        self._clock: Callable[[], datetime] = clock or utc_now

    @property
    def uri(self) -> str:
        return self._uri

    @property
    def root_path(self) -> Path:
        return self._root

    def capabilities(self) -> StateStoreCapabilities:
        return StateStoreCapabilities(
            tier=1,
            scheme="file",
            supports_push_subscribe=False,
            supports_global_sequence=False,
            supports_multi_node_writers=True,
            max_inline_payload_bytes=INLINE_EVENT_MAX_BYTES,
        )

    # ------------------------------------------------------------------
    # Directory helpers
    # ------------------------------------------------------------------

    def campaign_dir(self, campaign_id: str) -> Path:
        return self._root / "campaigns" / _safe_component(campaign_id)

    def _events_dir(self, campaign_id: str) -> Path:
        return self.campaign_dir(campaign_id) / "events"

    def _leases_dir(self, campaign_id: str, lease_name: str) -> Path:
        return self.campaign_dir(campaign_id) / "leases" / _safe_component(lease_name)

    def _frontiers_dir(self, campaign_id: str) -> Path:
        return self.campaign_dir(campaign_id) / "frontiers"

    def _signals_dir(self, campaign_id: str) -> Path:
        return self.campaign_dir(campaign_id) / "signals"

    def _snapshots_dir(self, campaign_id: str) -> Path:
        return self.campaign_dir(campaign_id) / "snapshots"

    def _compacted_dir(self, campaign_id: str) -> Path:
        return self.campaign_dir(campaign_id) / "compacted"

    def early_stop_signal_path(self, campaign_id: str, run_id: str) -> Path:
        """Return canonical sentinel file path polled by `ramble.track.should_stop()`."""
        return self._signals_dir(campaign_id) / f"early_stop_{_safe_component(run_id)}.json"

    def _journal_path_for_event(self, event: StateEvent) -> Path:
        events_dir = self._events_dir(event.campaign_id)
        prod = event.producer_id
        if event.run_id is not None and event.attempt is not None:
            is_control_prod = prod.startswith(("ctrl:", "relay:", "compactor:"))
            if not is_control_prod:
                run_dir = events_dir / _safe_component(event.run_id)
                if "sidecar" in prod:
                    host = _safe_component(prod.split("sidecar", 1)[1].lstrip(":.-_") or prod)
                    return run_dir / f"{event.attempt}.sidecar.{host}.jsonl"
                return run_dir / f"{event.attempt}.jsonl"
        return events_dir / "_control" / f"{_safe_component(prod)}.jsonl"

    # ------------------------------------------------------------------
    # Lease inspection helpers
    # ------------------------------------------------------------------

    def _highest_lease_epoch(self, campaign_id: str, lease_name: str) -> int:
        ldir = self._leases_dir(campaign_id, lease_name)
        if not ldir.exists():
            return 0
        max_epoch = 0
        for entry in ldir.iterdir():
            m = _EPOCH_RE.match(entry.name)
            if m:
                epoch = int(m.group(1))
                if epoch > max_epoch:
                    max_epoch = epoch
        return max_epoch

    def _read_lease_doc(self, ldir: Path, epoch: int) -> tuple[dict[str, Any] | None, float]:
        epoch_path = ldir / f"epoch_{epoch:010d}.json"
        hb_path = ldir / f"epoch_{epoch:010d}.hb"
        target = hb_path if hb_path.exists() else epoch_path
        st = target.stat()
        raw = target.read_bytes()
        if not raw:
            return None, st.st_mtime
        try:
            doc = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            # If .hb was somehow unreadable, try base epoch_path
            if target == hb_path and epoch_path.exists():
                raw2 = epoch_path.read_bytes()
                try:
                    return json.loads(raw2.decode("utf-8")), epoch_path.stat().st_mtime
                except (UnicodeDecodeError, json.JSONDecodeError):
                    return None, st.st_mtime
            return None, st.st_mtime
        if target == hb_path and epoch_path.exists():
            # Merge metadata/owner from base epoch file if absent in heartbeat
            try:
                base_doc = json.loads(epoch_path.read_text(encoding="utf-8"))
                merged = dict(base_doc)
                merged.update(doc)
                return merged, st.st_mtime
            except (OSError, json.JSONDecodeError):
                pass
        return doc, st.st_mtime

    def _list_active_leases(self, campaign_id: str) -> dict[str, Lease]:
        leases_root = self.campaign_dir(campaign_id) / "leases"
        if not leases_root.exists():
            return {}
        now = self._clock()
        active: dict[str, Lease] = {}
        for ldir in sorted(leases_root.iterdir()):
            if not ldir.is_dir():
                continue
            lease_name = ldir.name
            max_epoch = self._highest_lease_epoch(campaign_id, lease_name)
            if max_epoch == 0:
                continue
            if (ldir / f"epoch_{max_epoch:010d}.released").exists():
                continue
            try:
                doc, _ = self._read_lease_doc(ldir, max_epoch)
            except OSError:
                continue
            if not doc:
                continue
            expires_at = parse_utc_iso(doc["expires_at"])
            if now.timestamp() < expires_at.timestamp() + self._clock_skew_margin_sec:
                active[lease_name] = Lease(
                    campaign_id=campaign_id,
                    lease_name=str(doc.get("lease_name", lease_name)),
                    owner_id=str(doc["owner_id"]),
                    fencing_token=int(doc["fencing_token"]),
                    acquired_at=parse_utc_iso(doc["acquired_at"]),
                    expires_at=expires_at,
                    ttl_sec=float(doc["ttl_sec"]),
                    backend_etag_or_gen=f"epoch_{max_epoch:010d}",
                    metadata={str(k): str(v) for k, v in (doc.get("metadata") or {}).items()},
                )
        return active

    # ------------------------------------------------------------------
    # Events: Append & Read
    # ------------------------------------------------------------------

    def _event_exists(self, campaign_id: str, event_id: str) -> StateEvent | None:
        events, _ = self._read_all_events(campaign_id)
        for ev in events:
            if ev.event_id == event_id:
                return ev
        return None

    def append_event(self, event: StateEvent) -> StateEvent:
        event.validate()
        # Check controller fencing token invariant (INV-3)
        if event.fencing_token is not None:
            max_ctrl_epoch = self._highest_lease_epoch(event.campaign_id, "controller")
            if max_ctrl_epoch > 0 and event.fencing_token < max_ctrl_epoch:
                raise StaleFencingTokenError(
                    f"Stale fencing_token {event.fencing_token} < active controller "
                    f"epoch {max_ctrl_epoch} for campaign {event.campaign_id}"
                )

        # Idempotent check on event_id (INV-1)
        existing = self._event_exists(event.campaign_id, event.event_id)
        if existing is not None:
            return existing

        # Create campaign manifest on CAMPAIGN_CREATED
        if event.event_type == EventType.CAMPAIGN_CREATED:
            manifest_path = self.campaign_dir(event.campaign_id) / "manifest.json"
            if not manifest_path.exists():
                _atomic_write_json(
                    manifest_path,
                    {
                        "schema_version": event.schema_version,
                        "campaign_id": event.campaign_id,
                        "name": event.payload.get("name", ""),
                        "mode": event.payload.get("mode", "matrix"),
                        "created_at": format_utc_iso(event.timestamp_utc),
                    },
                )

        journal_path = self._journal_path_for_event(event)
        journal_path.parent.mkdir(parents=True, exist_ok=True)

        ev_dict = event.to_dict()
        encoded_line = (json.dumps(ev_dict, separators=(",", ":"), sort_keys=True) + "\n").encode(
            "utf-8"
        )

        if len(encoded_line) > INLINE_EVENT_MAX_BYTES:
            # Spill framing (> 3584 bytes): write payload to events/_blobs/<event_id>.json
            blob_name = f"{_safe_component(event.event_id)}.json"
            blob_path = self._events_dir(event.campaign_id) / "_blobs" / blob_name
            _atomic_write_json(blob_path, event.payload)
            pointer_dict = dict(ev_dict)
            pointer_dict["payload"] = {}
            pointer_dict["$blob"] = blob_name
            encoded_line = (
                json.dumps(pointer_dict, separators=(",", ":"), sort_keys=True) + "\n"
            ).encode("utf-8")

        fd = os.open(str(journal_path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            written = os.write(fd, encoded_line)
            if written != len(encoded_line):
                # Write remainder if partial write ever occurs on large spill pointer
                os.write(fd, encoded_line[written:])
            if event.event_type in CRITICAL_FSYNC_EVENT_TYPES:
                os.fsync(fd)
        finally:
            os.close(fd)

        # Write atomic early-stop sentinel for O(1) polling by ramble.track.should_stop()
        if event.event_type == EventType.EARLY_STOP_REQUESTED and event.run_id is not None:
            sig_path = self.early_stop_signal_path(event.campaign_id, event.run_id)
            _atomic_write_json(
                sig_path,
                {
                    "schema_version": event.schema_version,
                    "campaign_id": event.campaign_id,
                    "run_id": event.run_id,
                    "event_id": event.event_id,
                    "fencing_token": event.fencing_token,
                    "timestamp_utc": format_utc_iso(event.timestamp_utc),
                    "reason": event.payload.get("reason", ""),
                },
            )

        return event

    def _discover_journal_files(self, campaign_id: str) -> list[tuple[str, Path]]:
        events_dir = self._events_dir(campaign_id)
        if not events_dir.exists():
            return []
        found: list[tuple[str, Path]] = []
        for root, dirs, files in os.walk(events_dir):
            dirs[:] = sorted(d for d in dirs if d != "_blobs")
            root_path = Path(root)
            for fname in sorted(files):
                if not fname.endswith(".jsonl"):
                    continue
                full = root_path / fname
                rel = full.relative_to(events_dir).as_posix()
                found.append((rel, full))
        found.sort(key=operator.itemgetter(0))
        return found

    def _read_journal_entries(
        self,
        campaign_id: str,
        rel_path: str,
        full_path: Path,
        start_offset: int,
    ) -> tuple[list[tuple[StateEvent, str, int]], int]:
        """Read complete newline-delimited JSON events from `full_path` starting at `start_offset`.

        Torn-tail recovery: any trailing fragment without a terminating `b"\\n"` is NOT
        consumed and `last_good_offset` stops immediately after the last valid newline.
        """
        try:
            size = full_path.stat().st_size
        except OSError:
            return [], start_offset
        if start_offset >= size:
            return [], start_offset

        records: list[tuple[StateEvent, str, int]] = []
        offset = start_offset
        blobs_dir = self._events_dir(campaign_id) / "_blobs"

        with open(full_path, "rb") as fh:
            fh.seek(start_offset)
            data = fh.read()

        pos = 0
        total = len(data)
        while pos < total:
            nl = data.find(b"\n", pos)
            if nl == -1:
                # Incomplete torn tail: leave offset before this fragment for next poll
                break
            line = data[pos:nl]
            end_offset = start_offset + nl + 1
            pos = nl + 1
            if not line.strip():
                offset = end_offset
                continue
            try:
                raw_obj = json.loads(line.decode("utf-8"))
                if "$blob" in raw_obj:
                    blob_file = blobs_dir / str(raw_obj["$blob"])
                    raw_obj = dict(raw_obj)
                    raw_obj.pop("$blob", None)
                    raw_obj["payload"] = json.loads(blob_file.read_text(encoding="utf-8"))
                ev = StateEvent.from_dict(raw_obj)
                records.append((ev, rel_path, end_offset))
                offset = end_offset
            except (UnicodeDecodeError, json.JSONDecodeError, KeyError, ValueError, OSError) as e:
                logger.warning(
                    "Skipping corrupted journal line in %s at offset %d: %s",
                    rel_path,
                    start_offset + pos,
                    e,
                )
                offset = end_offset

        return records, offset

    @staticmethod
    def _logical_shard_key(rel_path: str) -> str:
        """Normalize watermark shard key so archiving sealed journals preserves cursor offsets."""
        if rel_path.startswith(".archived/"):
            return rel_path[len(".archived/") :]
        return rel_path

    def _read_all_events(self, campaign_id: str) -> tuple[list[StateEvent], EventCursor]:
        watermarks: dict[str, str] = {}
        all_events: list[StateEvent] = []
        for rel_path, full_path in self._discover_journal_files(campaign_id):
            shard_key = self._logical_shard_key(rel_path)
            recs, end_off = self._read_journal_entries(campaign_id, rel_path, full_path, 0)
            prev_off = int(watermarks.get(shard_key, "0"))
            watermarks[shard_key] = str(max(prev_off, end_off))
            all_events.extend(ev for ev, _, _ in recs)
        ordered = sort_events_causally(all_events)
        return ordered, EventCursor.from_parts(shard_watermarks=watermarks)

    def read_events_since(
        self,
        campaign_id: str,
        cursor: EventCursor | None = None,
        *,
        limit: int = 1000,
        event_types: Collection[EventType] | None = None,
        run_id: str | None = None,
    ) -> tuple[list[StateEvent], EventCursor]:
        prev_wm: dict[str, str] = {}
        if cursor is not None:
            for k, v in cursor.shard_watermarks.items():
                sk = self._logical_shard_key(k)
                prev_wm[sk] = str(max(int(prev_wm.get(sk, "0")), int(v)))
        next_wm: dict[str, str] = dict(prev_wm)

        # Collect all newly readable records along with their exact per-shard end offset
        raw_records: list[tuple[StateEvent, str, int]] = []
        shard_scanned_end: dict[str, int] = {}
        for rel_path, full_path in self._discover_journal_files(campaign_id):
            shard_key = self._logical_shard_key(rel_path)
            start_off = int(prev_wm.get(shard_key, "0"))
            recs, end_off = self._read_journal_entries(campaign_id, rel_path, full_path, start_off)
            shard_scanned_end[shard_key] = max(shard_scanned_end.get(shard_key, 0), end_off)
            raw_records.extend((ev, shard_key, off) for ev, _, off in recs)

        if not raw_records:
            for shard_key, end_off in shard_scanned_end.items():
                next_wm[shard_key] = str(max(int(next_wm.get(shard_key, "0")), end_off))
            return [], EventCursor.from_parts(shard_watermarks=next_wm)

        # Deduplicate while tracking source logical shard offset
        by_id: dict[str, tuple[StateEvent, str, int]] = {}
        for ev, shard_key, end_off in raw_records:
            if ev.event_id not in by_id:
                by_id[ev.event_id] = (ev, shard_key, end_off)

        ordered_all = sort_events_causally(item[0] for item in by_id.values())

        type_filter = {EventType(t) for t in event_types} if event_types is not None else None
        filtered: list[StateEvent] = []
        for ev in ordered_all:
            if type_filter is not None and ev.event_type not in type_filter:
                continue
            if run_id is not None and ev.run_id != run_id:
                continue
            filtered.append(ev)

        if len(filtered) <= limit:
            # All scanned records were consumed (or skipped due to filter)
            for shard_key, end_off in shard_scanned_end.items():
                next_wm[shard_key] = str(max(int(next_wm.get(shard_key, "0")), end_off))
            return filtered, EventCursor.from_parts(shard_watermarks=next_wm)

        # Partial page: only advance shard watermarks up to the last returned event per shard
        # so unreturned events are never skipped on the next page.
        page = filtered[:limit]
        returned_ids = {ev.event_id for ev in page}
        for ev in ordered_all:
            if ev.event_id in returned_ids:
                _, shard_key, end_off = by_id[ev.event_id]
                cur_off = int(next_wm.get(shard_key, "0"))
                if end_off > cur_off:
                    next_wm[shard_key] = str(end_off)

        return page, EventCursor.from_parts(shard_watermarks=next_wm)

    def get_campaign_snapshot(
        self,
        campaign_id: str,
        *,
        include_terminal_attempts: bool = True,
    ) -> CampaignSnapshot | None:
        events, cursor = self._read_all_events(campaign_id)
        active_leases = self._list_active_leases(campaign_id)
        frontiers = self._load_frontiers_map(campaign_id)
        return fold_campaign_snapshot(
            campaign_id,
            events,
            cursor,
            active_leases=active_leases,
            frontiers=frontiers,
            include_terminal_attempts=include_terminal_attempts,
        )

    # ------------------------------------------------------------------
    # Lock-Free POSIX / Lustre Leases
    # ------------------------------------------------------------------

    def try_acquire_lease(
        self,
        campaign_id: str,
        lease_name: str,
        owner_id: str,
        ttl_sec: float = 60.0,
        *,
        metadata: Mapping[str, str] | None = None,
    ) -> Lease | None:
        ldir = self._leases_dir(campaign_id, lease_name)
        ldir.mkdir(parents=True, exist_ok=True)
        now = self._clock()
        max_epoch = self._highest_lease_epoch(campaign_id, lease_name)

        if max_epoch > 0:
            released_path = ldir / f"epoch_{max_epoch:010d}.released"
            if not released_path.exists():
                try:
                    doc, mtime = self._read_lease_doc(ldir, max_epoch)
                except FileNotFoundError:
                    doc, mtime = None, 0.0
                if doc is None:
                    # Zero-byte / truncated crash recovery with init_grace_sec
                    if (now.timestamp() - mtime) < self._init_grace_sec:
                        return None
                else:
                    expires_at = parse_utc_iso(doc["expires_at"])
                    if now.timestamp() < (expires_at.timestamp() + self._clock_skew_margin_sec):
                        return None

        next_epoch = max_epoch + 1
        expires_at = now + timedelta(seconds=float(ttl_sec))
        meta = {str(k): str(v) for k, v in (metadata or {}).items()}
        lease_doc = {
            "campaign_id": campaign_id,
            "lease_name": lease_name,
            "owner_id": owner_id,
            "fencing_token": next_epoch,
            "acquired_at": format_utc_iso(now),
            "expires_at": format_utc_iso(expires_at),
            "ttl_sec": float(ttl_sec),
            "metadata": meta,
        }
        target = ldir / f"epoch_{next_epoch:010d}.json"
        if not _atomic_publish_link(target, lease_doc):
            return None

        return Lease(
            campaign_id=campaign_id,
            lease_name=lease_name,
            owner_id=owner_id,
            fencing_token=next_epoch,
            acquired_at=now,
            expires_at=expires_at,
            ttl_sec=float(ttl_sec),
            backend_etag_or_gen=f"epoch_{next_epoch:010d}",
            metadata=meta,
        )

    def renew_lease(self, lease: Lease, ttl_sec: float | None = None) -> Lease:
        ldir = self._leases_dir(lease.campaign_id, lease.lease_name)
        epoch = lease.fencing_token
        max_epoch = self._highest_lease_epoch(lease.campaign_id, lease.lease_name)
        if max_epoch > epoch:
            raise StaleFencingTokenError(
                f"Lease {lease.lease_name!r} superseded: epoch {max_epoch} > {epoch}"
            )
        if max_epoch < epoch or not (ldir / f"epoch_{epoch:010d}.json").exists():
            raise LeaseConflictError(f"Lease {lease.lease_name!r} epoch {epoch} does not exist")
        if (ldir / f"epoch_{epoch:010d}.released").exists():
            raise LeaseConflictError(f"Lease {lease.lease_name!r} epoch {epoch} already released")

        doc, _ = self._read_lease_doc(ldir, epoch)
        if doc is None or doc.get("owner_id") != lease.owner_id:
            raise LeaseConflictError(f"Lease {lease.lease_name!r} owner mismatch")

        new_ttl = float(ttl_sec) if ttl_sec is not None else float(lease.ttl_sec)
        now = self._clock()
        new_expires = now + timedelta(seconds=new_ttl)
        hb_doc = {
            "campaign_id": lease.campaign_id,
            "lease_name": lease.lease_name,
            "owner_id": lease.owner_id,
            "fencing_token": epoch,
            "acquired_at": format_utc_iso(lease.acquired_at),
            "expires_at": format_utc_iso(new_expires),
            "ttl_sec": new_ttl,
            "metadata": dict(lease.metadata),
        }
        _atomic_write_json(ldir / f"epoch_{epoch:010d}.hb", hb_doc)

        # Re-check that no higher epoch appeared during the rename window
        post_max = self._highest_lease_epoch(lease.campaign_id, lease.lease_name)
        if post_max > epoch:
            raise StaleFencingTokenError(
                f"Lease {lease.lease_name!r} superseded during renew: {post_max} > {epoch}"
            )

        return Lease(
            campaign_id=lease.campaign_id,
            lease_name=lease.lease_name,
            owner_id=lease.owner_id,
            fencing_token=epoch,
            acquired_at=lease.acquired_at,
            expires_at=new_expires,
            ttl_sec=new_ttl,
            backend_etag_or_gen=f"epoch_{epoch:010d}",
            metadata=dict(lease.metadata),
        )

    def release_lease(self, lease: Lease) -> bool:
        ldir = self._leases_dir(lease.campaign_id, lease.lease_name)
        epoch = lease.fencing_token
        max_epoch = self._highest_lease_epoch(lease.campaign_id, lease.lease_name)
        if max_epoch != epoch:
            return False
        epoch_path = ldir / f"epoch_{epoch:010d}.json"
        if not epoch_path.exists():
            return False
        doc, _ = self._read_lease_doc(ldir, epoch)
        if doc is None or doc.get("owner_id") != lease.owner_id:
            return False
        released_path = ldir / f"epoch_{epoch:010d}.released"
        return _atomic_publish_link(
            released_path,
            {
                "owner_id": lease.owner_id,
                "fencing_token": epoch,
                "released_at": format_utc_iso(self._clock()),
            },
        )

    # ------------------------------------------------------------------
    # Frontiers: Fenced Publish & Atomic Claim
    # ------------------------------------------------------------------

    def _find_frontier_by_seq(
        self, campaign_id: str, frontier_seq: int
    ) -> tuple[Path, FrontierAssignment] | None:
        fdir = self._frontiers_dir(campaign_id)
        if not fdir.exists():
            return None
        prefix = f"seq_{frontier_seq:08d}_"
        for entry in sorted(fdir.iterdir()):
            if entry.is_file() and entry.name.startswith(prefix) and entry.name.endswith(".json"):
                doc = json.loads(entry.read_text(encoding="utf-8"))
                return entry, FrontierAssignment.from_dict(doc)
        return None

    def _get_latest_claim(
        self, campaign_id: str, frontier_id: str
    ) -> tuple[int, dict[str, Any] | None]:
        cdir = self._frontiers_dir(campaign_id) / "claims"
        if not cdir.exists():
            return 0, None
        safe_fid = _safe_component(frontier_id)
        max_epoch = 0
        latest_path: Path | None = None
        for entry in cdir.iterdir():
            m = _CLAIM_RE.match(entry.name)
            if m and m.group(1) == safe_fid:
                ep = int(m.group(2))
                if ep > max_epoch:
                    max_epoch = ep
                    latest_path = entry
        if latest_path is None:
            return 0, None
        try:
            return max_epoch, json.loads(latest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return max_epoch, None

    def _load_frontiers_map(self, campaign_id: str) -> dict[str, FrontierAssignment]:
        fdir = self._frontiers_dir(campaign_id)
        if not fdir.exists():
            return {}
        out: dict[str, FrontierAssignment] = {}
        for entry in sorted(fdir.iterdir()):
            if not entry.is_file() or not _FRONTIER_RE.match(entry.name):
                continue
            try:
                f = FrontierAssignment.from_dict(json.loads(entry.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError, KeyError, ValueError):
                continue
            _, claim_doc = self._get_latest_claim(campaign_id, f.frontier_id)
            if claim_doc is not None and f.status == FrontierStatus.PENDING:
                f = FrontierAssignment(
                    frontier_id=f.frontier_id,
                    campaign_id=f.campaign_id,
                    frontier_seq=f.frontier_seq,
                    target_system=f.target_system,
                    dispatch_mode=f.dispatch_mode,
                    fencing_token=f.fencing_token,
                    run_ids=f.run_ids,
                    experiment_ir_refs=dict(f.experiment_ir_refs),
                    status=FrontierStatus.CLAIMED,
                    claimed_by=str(claim_doc.get("claimed_by", "")),
                    claimed_at=parse_utc_iso(claim_doc["claimed_at"]),
                    claim_expires_at=parse_utc_iso(claim_doc["claim_expires_at"]),
                    created_at=f.created_at,
                    metadata=dict(f.metadata),
                )
            out[f.frontier_id] = f
        return out

    def publish_frontier(
        self,
        frontier: FrontierAssignment,
        *,
        lease: Lease,
    ) -> FrontierAssignment:
        if frontier.campaign_id != lease.campaign_id:
            raise StateStoreError("Frontier campaign_id does not match lease campaign_id")
        if frontier.fencing_token != lease.fencing_token:
            raise StaleFencingTokenError(
                f"Frontier fencing_token ({frontier.fencing_token}) != "
                f"lease fencing_token ({lease.fencing_token})"
            )
        max_epoch = self._highest_lease_epoch(lease.campaign_id, lease.lease_name)
        if max_epoch > lease.fencing_token:
            raise StaleFencingTokenError(
                f"Lease {lease.lease_name!r} superseded ({lease.fencing_token} < {max_epoch})"
            )
        ldir = self._leases_dir(lease.campaign_id, lease.lease_name)
        if (ldir / f"epoch_{lease.fencing_token:010d}.released").exists():
            raise LeaseConflictError("Cannot publish frontier under a released lease")
        if lease.is_locally_expired(now=self._clock()):
            raise StaleFencingTokenError("Cannot publish frontier under an expired lease")

        fdir = self._frontiers_dir(frontier.campaign_id)
        fdir.mkdir(parents=True, exist_ok=True)
        seq_lock = fdir / f".seq_{frontier.frontier_seq:08d}.lock"
        target_path = (
            fdir / f"seq_{frontier.frontier_seq:08d}_{_safe_component(frontier.frontier_id)}.json"
        )

        locked = _atomic_publish_link(
            seq_lock,
            {
                "frontier_id": frontier.frontier_id,
                "fencing_token": frontier.fencing_token,
            },
        )
        if not locked:
            found = self._find_frontier_by_seq(frontier.campaign_id, frontier.frontier_seq)
            if found is not None:
                old_path, existing = found
                if (
                    existing.frontier_id == frontier.frontier_id
                    and existing.run_ids == frontier.run_ids
                    and existing.target_system == frontier.target_system
                ):
                    return existing
                if existing.fencing_token > lease.fencing_token:
                    raise StaleFencingTokenError(
                        f"Frontier seq {frontier.frontier_seq} already published with higher "
                        f"fencing_token {existing.fencing_token} > {lease.fencing_token}"
                    )
                if existing.fencing_token < lease.fencing_token:
                    # Stale-squatter recovery: supersede if unclaimed PENDING, else adopt
                    _, claim_doc = self._get_latest_claim(
                        frontier.campaign_id, existing.frontier_id
                    )
                    if existing.status == FrontierStatus.PENDING and claim_doc is None:
                        _atomic_write_json(target_path, frontier.to_dict())
                        if old_path != target_path:
                            try:
                                old_path.unlink()
                            except OSError:
                                pass
                        _atomic_write_json(
                            seq_lock,
                            {
                                "frontier_id": frontier.frontier_id,
                                "fencing_token": frontier.fencing_token,
                            },
                        )
                    else:
                        return existing
                else:
                    raise StateStoreError(
                        f"Conflicting frontier at seq={frontier.frontier_seq}: "
                        f"existing={existing.frontier_id}, new={frontier.frontier_id}"
                    )
            else:
                _atomic_write_json(target_path, frontier.to_dict())
        else:
            _atomic_write_json(target_path, frontier.to_dict())

        # Emit FRONTIER_PUBLISHED StateEvent
        self.append_event(
            StateEvent(
                event_id=generate_ulid(),
                campaign_id=frontier.campaign_id,
                event_type=EventType.FRONTIER_PUBLISHED,
                timestamp_utc=self._clock(),
                producer_id=f"ctrl:{lease.owner_id}",
                producer_seq=max(1, frontier.frontier_seq + 1),
                fencing_token=lease.fencing_token,
                payload=frontier.to_dict(),
            )
        )
        return frontier

    def claim_frontier(
        self,
        campaign_id: str,
        target_system: str,
        claimant_id: str,
        *,
        lease_ttl_sec: float = 120.0,
    ) -> FrontierAssignment | None:
        fdir = self._frontiers_dir(campaign_id)
        if not fdir.exists():
            return None

        now = self._clock()
        max_ctrl_epoch = self._highest_lease_epoch(campaign_id, "controller")
        candidates: list[FrontierAssignment] = []

        for entry in sorted(fdir.iterdir()):
            if not entry.is_file() or not _FRONTIER_RE.match(entry.name):
                continue
            try:
                f = FrontierAssignment.from_dict(json.loads(entry.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError, KeyError, ValueError):
                continue
            if f.target_system != target_system:
                continue
            if f.status not in (FrontierStatus.PENDING, FrontierStatus.CLAIMED):
                continue
            # Fencing validation: reject stale split-brain frontiers
            if max_ctrl_epoch > 0 and f.fencing_token < max_ctrl_epoch:
                continue
            candidates.append(f)

        candidates.sort(key=lambda item: item.frontier_seq)

        cdir = fdir / "claims"
        cdir.mkdir(parents=True, exist_ok=True)
        for f in candidates:
            max_claim_epoch, claim_doc = self._get_latest_claim(campaign_id, f.frontier_id)
            if max_claim_epoch > 0 and claim_doc is not None:
                if claim_doc.get("status") in (
                    FrontierStatus.DISPATCHED.value,
                    FrontierStatus.COMPLETED.value,
                    FrontierStatus.CANCELED.value,
                ):
                    continue
                claim_exp = parse_utc_iso(claim_doc["claim_expires_at"])
                if now.timestamp() < (claim_exp.timestamp() + self._clock_skew_margin_sec):
                    continue

            next_claim_epoch = max_claim_epoch + 1
            claim_expires_at = now + timedelta(seconds=float(lease_ttl_sec))
            safe_fid = _safe_component(f.frontier_id)
            claim_path = cdir / f"{safe_fid}.claim_{next_claim_epoch:010d}.json"
            claim_payload = {
                "frontier_id": f.frontier_id,
                "campaign_id": campaign_id,
                "claim_epoch": next_claim_epoch,
                "claimed_by": claimant_id,
                "claimed_at": format_utc_iso(now),
                "claim_expires_at": format_utc_iso(claim_expires_at),
                "status": FrontierStatus.CLAIMED.value,
            }
            if not _atomic_publish_link(claim_path, claim_payload):
                continue

            claimed = FrontierAssignment(
                frontier_id=f.frontier_id,
                campaign_id=f.campaign_id,
                frontier_seq=f.frontier_seq,
                target_system=f.target_system,
                dispatch_mode=f.dispatch_mode,
                fencing_token=f.fencing_token,
                run_ids=f.run_ids,
                experiment_ir_refs=dict(f.experiment_ir_refs),
                status=FrontierStatus.CLAIMED,
                claimed_by=claimant_id,
                claimed_at=now,
                claim_expires_at=claim_expires_at,
                created_at=f.created_at,
                metadata=dict(f.metadata),
            )
            self.append_event(
                StateEvent(
                    event_id=generate_ulid(),
                    campaign_id=campaign_id,
                    event_type=EventType.FRONTIER_CLAIMED,
                    timestamp_utc=now,
                    producer_id=f"relay:{claimant_id}",
                    producer_seq=max(1, next_claim_epoch),
                    payload={
                        "frontier_id": claimed.frontier_id,
                        "claimed_by": claimant_id,
                        "claim_expires_at": format_utc_iso(claim_expires_at),
                    },
                )
            )
            return claimed

        return None

    # ------------------------------------------------------------------
    # Single-Writer Compaction (Tier 1)
    # ------------------------------------------------------------------

    def compact(
        self,
        campaign_id: str,
        *,
        lease: Lease,
        archive_sealed: bool = False,
    ) -> CampaignSnapshot | None:
        """Single-writer compaction guarded by `"compactor"` or `"controller"` lease.

        - Writes immutable snapshot `snapshots/snap_<ulid>.json` and atomically swaps
          `snapshots/latest.json`.
        - Rebuilds `compacted/index.sqlite` in a staging file and atomically swaps via
          `os.replace()` (NEVER concurrent multi-node SQLite writes).
        """
        if lease.lease_name not in ("compactor", "controller"):
            raise LeaseConflictError(
                f"Compaction requires 'compactor' or 'controller' lease, got {lease.lease_name!r}"
            )
        if lease.campaign_id != campaign_id:
            raise LeaseConflictError("Lease campaign_id mismatch for compaction")
        max_epoch = self._highest_lease_epoch(campaign_id, lease.lease_name)
        if max_epoch > lease.fencing_token:
            raise StaleFencingTokenError(
                f"Compaction lease superseded: {lease.fencing_token} < {max_epoch}"
            )

        events, cursor = self._read_all_events(campaign_id)
        active_leases = self._list_active_leases(campaign_id)
        frontiers = self._load_frontiers_map(campaign_id)
        snap = fold_campaign_snapshot(
            campaign_id,
            events,
            cursor,
            active_leases=active_leases,
            frontiers=frontiers,
        )
        if snap is None:
            return None

        snap_dir = self._snapshots_dir(campaign_id)
        snap_dir.mkdir(parents=True, exist_ok=True)
        snap_doc = snap.to_dict()
        snap_file = snap_dir / f"snap_{generate_ulid()}.json"
        _atomic_write_json(snap_file, snap_doc)
        _atomic_write_json(snap_dir / "latest.json", snap_doc)

        # Rebuild compacted/index.sqlite strictly via staging + atomic os.replace
        comp_dir = self._compacted_dir(campaign_id)
        comp_dir.mkdir(parents=True, exist_ok=True)
        staging_db = comp_dir / f"index.sqlite.staging.{os.getpid()}.{generate_ulid()}"
        final_db = comp_dir / "index.sqlite"
        conn = sqlite3.connect(str(staging_db))
        try:
            conn.execute("""
                CREATE TABLE events (
                    event_id TEXT PRIMARY KEY,
                    campaign_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    timestamp_utc TEXT NOT NULL,
                    producer_id TEXT NOT NULL,
                    producer_seq INTEGER NOT NULL,
                    run_id TEXT,
                    attempt INTEGER,
                    fencing_token INTEGER,
                    payload_json TEXT NOT NULL
                )
                """)
            conn.execute("""
                CREATE TABLE runs (
                    run_id TEXT PRIMARY KEY,
                    campaign_id TEXT NOT NULL,
                    workload TEXT NOT NULL,
                    system TEXT NOT NULL,
                    env_hash TEXT NOT NULL,
                    status TEXT NOT NULL,
                    current_attempt INTEGER NOT NULL,
                    snapshot_json TEXT NOT NULL
                )
                """)
            conn.executemany(
                """
                INSERT OR IGNORE INTO events VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        ev.event_id,
                        ev.campaign_id,
                        ev.event_type.value,
                        format_utc_iso(ev.timestamp_utc),
                        ev.producer_id,
                        ev.producer_seq,
                        ev.run_id,
                        ev.attempt,
                        ev.fencing_token,
                        json.dumps(ev.payload, separators=(",", ":"), sort_keys=True),
                    )
                    for ev in events
                ],
            )
            conn.executemany(
                "INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        r.run_id,
                        r.campaign_id,
                        r.workload,
                        r.system,
                        r.env_hash,
                        r.status.value,
                        r.current_attempt,
                        json.dumps(r.to_dict(), separators=(",", ":"), sort_keys=True),
                    )
                    for r in snap.runs.values()
                ],
            )
            conn.commit()
        finally:
            conn.close()

        os.replace(str(staging_db), str(final_db))
        _fsync_dir(comp_dir)

        if archive_sealed:
            archive_root = self._events_dir(campaign_id) / ".archived"
            for rid, rsnap in snap.runs.items():
                if rsnap.status.value in ("SUCCEEDED", "FAILED", "EARLY_STOPPED", "CANCELED"):
                    run_dir = self._events_dir(campaign_id) / _safe_component(rid)
                    if run_dir.exists() and run_dir.is_dir():
                        dest_dir = archive_root / _safe_component(rid)
                        dest_dir.mkdir(parents=True, exist_ok=True)
                        for f in run_dir.iterdir():
                            if f.is_file() and f.name.endswith(".jsonl"):
                                os.replace(str(f), str(dest_dir / f.name))

        return snap


__all__ = ["INLINE_EVENT_MAX_BYTES", "FileStateStore"]
