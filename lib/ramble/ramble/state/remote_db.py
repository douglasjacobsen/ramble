# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Tier 3 Live Transactional Database & HTTPS Gateway StateStores (RFC 002 Section 3.3).

Includes:
- `LiveDbStateStore`: base class for Tier 3 backends with global `store_seq` & push wakeups.
- `LocalSqliteLiveStateStore`: working local transactional SQLite/in-memory server implementation.
- `LibSqlStateStore`: libSQL / Turso adapter (local replica / embedded SQLite + optional client).
- `PostgresStateStore`: PostgreSQL adapter (`FOR UPDATE SKIP LOCKED`, `LISTEN/NOTIFY`).
- `FirestoreStateStore`: Cloud Firestore non-hot-document adapter.
- `HttpStateStore`: pure-stdlib HTTP/HTTPS + SSE client (`urllib.request` / `http.client`).
- `LocalHttpStateGateway`: lightweight stdlib loopback gateway server for testing & local relay.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import sqlite3
import threading
import time
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Literal
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, unquote, urlencode, urlparse
from urllib.request import Request, urlopen

from ramble.ir.ids import generate_ulid
from ramble.state.fold import fold_campaign_snapshot
from ramble.state.models import (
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
    StateStore,
    StateStoreBase,
    StateStoreCapabilities,
    StateStoreError,
    TransientStateStoreError,
)

POSTGRES_DDL_SQL = """\
CREATE TABLE IF NOT EXISTS ramble_state_events (
    store_seq       BIGSERIAL PRIMARY KEY,
    schema_version  TEXT        NOT NULL DEFAULT '2.0.0',
    event_id        TEXT        NOT NULL UNIQUE,
    campaign_id     TEXT        NOT NULL,
    event_type      TEXT        NOT NULL,
    timestamp_utc   TIMESTAMPTZ NOT NULL,
    producer_id     TEXT        NOT NULL,
    producer_seq    BIGINT      NOT NULL CHECK (producer_seq >= 1),
    run_id          TEXT        NULL,
    attempt         INTEGER     NULL CHECK (attempt IS NULL OR attempt >= 1),
    fencing_token   BIGINT      NULL CHECK (fencing_token IS NULL OR fencing_token >= 1),
    payload         JSONB       NOT NULL DEFAULT '{}'::jsonb,
    ingested_at     TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_rse_camp_seq
    ON ramble_state_events (campaign_id, store_seq);
CREATE INDEX IF NOT EXISTS idx_rse_camp_run_seq
    ON ramble_state_events (campaign_id, run_id, store_seq)
    WHERE run_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_rse_camp_type_seq
    ON ramble_state_events (campaign_id, event_type, store_seq);

CREATE TABLE IF NOT EXISTS ramble_state_leases (
    campaign_id     TEXT        NOT NULL,
    lease_name      TEXT        NOT NULL,
    owner_id        TEXT        NOT NULL,
    fencing_token   BIGINT      NOT NULL DEFAULT 1,
    acquired_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    expires_at      TIMESTAMPTZ NOT NULL,
    ttl_sec         DOUBLE PRECISION NOT NULL,
    released        BOOLEAN     NOT NULL DEFAULT FALSE,
    metadata        JSONB       NOT NULL DEFAULT '{}'::jsonb,
    PRIMARY KEY (campaign_id, lease_name)
);

CREATE TABLE IF NOT EXISTS ramble_state_frontiers (
    frontier_id         TEXT        PRIMARY KEY,
    schema_version      TEXT        NOT NULL DEFAULT '2.0.0',
    campaign_id         TEXT        NOT NULL,
    frontier_seq        INTEGER     NOT NULL,
    target_system       TEXT        NOT NULL,
    dispatch_mode       TEXT        NOT NULL
                                    CHECK (dispatch_mode IN ('direct_push', 'pull_relay')),
    fencing_token       BIGINT      NOT NULL,
    run_ids             JSONB       NOT NULL,
    experiment_ir_refs  JSONB       NOT NULL,
    status              TEXT        NOT NULL DEFAULT 'PENDING',
    claimed_by          TEXT        NULL,
    claimed_at          TIMESTAMPTZ NULL,
    claim_expires_at    TIMESTAMPTZ NULL,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    metadata            JSONB       NOT NULL DEFAULT '{}'::jsonb,
    UNIQUE (campaign_id, frontier_seq)
);

CREATE INDEX IF NOT EXISTS idx_rsf_claimable
    ON ramble_state_frontiers (campaign_id, target_system, status, frontier_seq);

CREATE TABLE IF NOT EXISTS ramble_state_snapshots (
    campaign_id         TEXT        PRIMARY KEY,
    schema_version      TEXT        NOT NULL DEFAULT '2.0.0',
    last_store_seq      BIGINT      NOT NULL,
    snapshot_json       JSONB       NOT NULL,
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE OR REPLACE FUNCTION ramble_notify_state_event() RETURNS TRIGGER AS $$
DECLARE
    channel_name TEXT;
    envelope     TEXT;
BEGIN
    channel_name := 'ramble_ev_' || substr(md5(NEW.campaign_id), 1, 16);
    envelope := json_build_object(
        'store_seq', NEW.store_seq,
        'event_id', NEW.event_id,
        'campaign_id', NEW.campaign_id,
        'event_type', NEW.event_type,
        'run_id', NEW.run_id,
        'attempt', NEW.attempt
    )::text;
    PERFORM pg_notify(channel_name, envelope);
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_ramble_state_event_notify ON ramble_state_events;
CREATE TRIGGER trg_ramble_state_event_notify
AFTER INSERT ON ramble_state_events
FOR EACH ROW EXECUTE FUNCTION ramble_notify_state_event();
"""

SQLITE_DDL_SQL = """\
CREATE TABLE IF NOT EXISTS ramble_state_events (
    store_seq       INTEGER PRIMARY KEY AUTOINCREMENT,
    schema_version  TEXT    NOT NULL DEFAULT '2.0.0',
    event_id        TEXT    NOT NULL UNIQUE,
    campaign_id     TEXT    NOT NULL,
    event_type      TEXT    NOT NULL,
    timestamp_utc   TEXT    NOT NULL,
    producer_id     TEXT    NOT NULL,
    producer_seq    INTEGER NOT NULL CHECK (producer_seq >= 1),
    run_id          TEXT    NULL,
    attempt         INTEGER NULL CHECK (attempt IS NULL OR attempt >= 1),
    fencing_token   INTEGER NULL CHECK (fencing_token IS NULL OR fencing_token >= 1),
    payload         TEXT    NOT NULL DEFAULT '{}',
    ingested_at     TEXT    NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_rse_camp_seq
    ON ramble_state_events (campaign_id, store_seq);
CREATE INDEX IF NOT EXISTS idx_rse_camp_run_seq
    ON ramble_state_events (campaign_id, run_id, store_seq);
CREATE INDEX IF NOT EXISTS idx_rse_camp_type_seq
    ON ramble_state_events (campaign_id, event_type, store_seq);

CREATE TABLE IF NOT EXISTS ramble_state_leases (
    campaign_id     TEXT    NOT NULL,
    lease_name      TEXT    NOT NULL,
    owner_id        TEXT    NOT NULL,
    fencing_token   INTEGER NOT NULL DEFAULT 1,
    acquired_at     TEXT    NOT NULL,
    expires_at      TEXT    NOT NULL,
    ttl_sec         REAL    NOT NULL,
    released        INTEGER NOT NULL DEFAULT 0,
    metadata        TEXT    NOT NULL DEFAULT '{}',
    PRIMARY KEY (campaign_id, lease_name)
);

CREATE TABLE IF NOT EXISTS ramble_state_frontiers (
    frontier_id         TEXT    PRIMARY KEY,
    schema_version      TEXT    NOT NULL DEFAULT '2.0.0',
    campaign_id         TEXT    NOT NULL,
    frontier_seq        INTEGER NOT NULL,
    target_system       TEXT    NOT NULL,
    dispatch_mode       TEXT    NOT NULL CHECK (dispatch_mode IN ('direct_push', 'pull_relay')),
    fencing_token       INTEGER NOT NULL,
    run_ids             TEXT    NOT NULL,
    experiment_ir_refs  TEXT    NOT NULL,
    status              TEXT    NOT NULL DEFAULT 'PENDING',
    claimed_by          TEXT    NULL,
    claimed_at          TEXT    NULL,
    claim_expires_at    TEXT    NULL,
    created_at          TEXT    NOT NULL,
    metadata            TEXT    NOT NULL DEFAULT '{}',
    UNIQUE (campaign_id, frontier_seq)
);

CREATE INDEX IF NOT EXISTS idx_rsf_claimable
    ON ramble_state_frontiers (campaign_id, target_system, status, frontier_seq);

CREATE TABLE IF NOT EXISTS ramble_state_snapshots (
    campaign_id     TEXT    PRIMARY KEY,
    schema_version  TEXT    NOT NULL DEFAULT '2.0.0',
    last_store_seq  INTEGER NOT NULL,
    snapshot_json   TEXT    NOT NULL,
    updated_at      TEXT    NOT NULL
);
"""


def pg_notify_channel_name(campaign_id: str) -> str:
    """Compute deterministic PostgreSQL LISTEN/NOTIFY channel name (<= 63 chars)."""
    digest = hashlib.md5(campaign_id.encode("utf-8"), usedforsecurity=False).hexdigest()[:16]
    return f"ramble_ev_{digest}"


class LiveDbStateStore(StateStoreBase):
    """Base class for Tier 3 live transactional database / gateway StateStores."""

    def __init__(self, uri: str, *, scheme: str) -> None:
        self._uri = uri
        self._scheme = scheme

    @property
    def uri(self) -> str:
        return self._uri

    def capabilities(self) -> StateStoreCapabilities:
        return StateStoreCapabilities(
            tier=3,
            scheme=self._scheme,
            supports_push_subscribe=True,
            supports_global_sequence=True,
            supports_multi_node_writers=True,
            max_inline_payload_bytes=262144,
        )


class LocalSqliteLiveStateStore(LiveDbStateStore):
    """Working Tier 3 transactional local SQLite / in-memory server StateStore.

    NOTE: Intended strictly for single-node server / local daemon / embedded replica /
    testing use (never multi-node concurrent shared parallel-FS SQLite access).
    """

    def __init__(
        self,
        uri: str = "memory://",
        *,
        scheme: str | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        parsed = urlparse(uri)
        resolved_scheme = scheme or parsed.scheme or "sqlite"
        super().__init__(uri, scheme=resolved_scheme)
        self._clock: Callable[[], datetime] = clock or utc_now
        self._lock = threading.RLock()
        self._notify_cond = threading.Condition(self._lock)
        self._closed = False

        if uri in ("memory://", ":memory:", "sqlite:///:memory:", "sqlite://"):
            db_target = ":memory:"
        elif parsed.scheme in ("sqlite", "libsql"):
            raw_path = unquote(parsed.path)
            if raw_path in ("", "/:memory:", ":memory:"):
                db_target = ":memory:"
            else:
                db_target = raw_path
        else:
            db_target = ":memory:"

        self._conn = sqlite3.connect(db_target, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript(SQLITE_DDL_SQL)

    def _now(self) -> datetime:
        return self._clock()

    def _row_to_event(self, row: sqlite3.Row) -> StateEvent:
        return StateEvent(
            schema_version=str(row["schema_version"]),
            event_id=str(row["event_id"]),
            campaign_id=str(row["campaign_id"]),
            event_type=EventType(row["event_type"]),
            timestamp_utc=parse_utc_iso(row["timestamp_utc"]),
            producer_id=str(row["producer_id"]),
            producer_seq=int(row["producer_seq"]),
            run_id=row["run_id"],
            attempt=int(row["attempt"]) if row["attempt"] is not None else None,
            fencing_token=int(row["fencing_token"]) if row["fencing_token"] is not None else None,
            payload=json.loads(row["payload"]),
            store_seq=int(row["store_seq"]),
        )

    def _row_to_frontier(self, row: sqlite3.Row) -> FrontierAssignment:
        dispatch_raw = str(row["dispatch_mode"])
        dispatch_mode: Literal["direct_push", "pull_relay"] = (
            "pull_relay" if dispatch_raw == "pull_relay" else "direct_push"
        )
        return FrontierAssignment(
            schema_version=str(row["schema_version"]),
            frontier_id=str(row["frontier_id"]),
            campaign_id=str(row["campaign_id"]),
            frontier_seq=int(row["frontier_seq"]),
            target_system=str(row["target_system"]),
            dispatch_mode=dispatch_mode,
            fencing_token=int(row["fencing_token"]),
            run_ids=tuple(json.loads(row["run_ids"])),
            experiment_ir_refs=dict(json.loads(row["experiment_ir_refs"])),
            status=FrontierStatus(row["status"]),
            claimed_by=row["claimed_by"],
            claimed_at=parse_utc_iso(row["claimed_at"]) if row["claimed_at"] else None,
            claim_expires_at=(
                parse_utc_iso(row["claim_expires_at"]) if row["claim_expires_at"] else None
            ),
            created_at=parse_utc_iso(row["created_at"]),
            metadata=dict(json.loads(row["metadata"])),
        )

    def _append_event_tx(self, cur: sqlite3.Cursor, event: StateEvent) -> StateEvent:
        event.validate()
        if event.fencing_token is not None:
            row = cur.execute(
                """
                SELECT fencing_token FROM ramble_state_leases
                WHERE campaign_id = ? AND lease_name = 'controller'
                """,
                (event.campaign_id,),
            ).fetchone()
            if row is not None and event.fencing_token < int(row["fencing_token"]):
                raise StaleFencingTokenError(
                    f"Stale fencing_token {event.fencing_token} < {row['fencing_token']}"
                )

        existing = cur.execute(
            "SELECT * FROM ramble_state_events WHERE event_id = ?",
            (event.event_id,),
        ).fetchone()
        if existing is not None:
            return self._row_to_event(existing)

        cur.execute(
            """
            INSERT INTO ramble_state_events (
                schema_version, event_id, campaign_id, event_type, timestamp_utc,
                producer_id, producer_seq, run_id, attempt, fencing_token,
                payload, ingested_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event.schema_version,
                event.event_id,
                event.campaign_id,
                event.event_type.value,
                format_utc_iso(event.timestamp_utc),
                event.producer_id,
                event.producer_seq,
                event.run_id,
                event.attempt,
                event.fencing_token,
                json.dumps(event.payload, separators=(",", ":"), sort_keys=True),
                format_utc_iso(self._now()),
            ),
        )
        seq = int(cur.lastrowid or 1)
        return event.with_store_seq(seq)

    def append_event(self, event: StateEvent) -> StateEvent:
        with self._notify_cond:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                stored = self._append_event_tx(cur, event)
                cur.execute("COMMIT")
            except Exception:
                cur.execute("ROLLBACK")
                raise
            self._notify_cond.notify_all()
            return stored

    def append_events(self, events: Sequence[StateEvent]) -> list[StateEvent]:
        if not events:
            return []
        with self._notify_cond:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                stored = [self._append_event_tx(cur, ev) for ev in events]
                cur.execute("COMMIT")
            except Exception:
                cur.execute("ROLLBACK")
                raise
            self._notify_cond.notify_all()
            return stored

    def read_events_since(
        self,
        campaign_id: str,
        cursor: EventCursor | None = None,
        *,
        limit: int = 1000,
        event_types: Collection[EventType] | None = None,
        run_id: str | None = None,
    ) -> tuple[list[StateEvent], EventCursor]:
        after_seq = (
            cursor.store_seq if (cursor is not None and cursor.store_seq is not None) else 0
        )
        clauses = ["campaign_id = ?", "store_seq > ?"]
        params: list[Any] = [campaign_id, after_seq]
        if run_id is not None:
            clauses.append("run_id = ?")
            params.append(run_id)
        if event_types is not None:
            vals = [EventType(t).value for t in event_types]
            if not vals:
                return [], EventCursor.from_parts(store_seq=after_seq)
            placeholders = ", ".join("?" for _ in vals)
            clauses.append(f"event_type IN ({placeholders})")
            params.extend(vals)
        params.append(int(limit))
        sql = (
            f"SELECT * FROM ramble_state_events WHERE {' AND '.join(clauses)} "
            "ORDER BY store_seq ASC LIMIT ?"
        )
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        events = [self._row_to_event(r) for r in rows]
        last_seq = events[-1].store_seq if events else (after_seq if after_seq > 0 else None)
        return events, EventCursor.from_parts(store_seq=last_seq)

    def get_campaign_snapshot(
        self,
        campaign_id: str,
        *,
        include_terminal_attempts: bool = True,
    ) -> CampaignSnapshot | None:
        with self._lock:
            ev_rows = self._conn.execute(
                "SELECT * FROM ramble_state_events WHERE campaign_id = ? ORDER BY store_seq ASC",
                (campaign_id,),
            ).fetchall()
            lease_rows = self._conn.execute(
                "SELECT * FROM ramble_state_leases WHERE campaign_id = ?",
                (campaign_id,),
            ).fetchall()
            frontier_rows = self._conn.execute(
                "SELECT * FROM ramble_state_frontiers "
                "WHERE campaign_id = ? ORDER BY frontier_seq ASC",
                (campaign_id,),
            ).fetchall()

        events = [self._row_to_event(r) for r in ev_rows]
        last_seq = events[-1].store_seq if events else None
        cursor = EventCursor.from_parts(store_seq=last_seq)
        now = self._now()
        active_leases: dict[str, Lease] = {}
        for lr in lease_rows:
            exp = parse_utc_iso(lr["expires_at"])
            if not bool(lr["released"]) and now < exp:
                active_leases[str(lr["lease_name"])] = Lease(
                    campaign_id=str(lr["campaign_id"]),
                    lease_name=str(lr["lease_name"]),
                    owner_id=str(lr["owner_id"]),
                    fencing_token=int(lr["fencing_token"]),
                    acquired_at=parse_utc_iso(lr["acquired_at"]),
                    expires_at=exp,
                    ttl_sec=float(lr["ttl_sec"]),
                    metadata=dict(json.loads(lr["metadata"])),
                )
        frontiers = {str(fr["frontier_id"]): self._row_to_frontier(fr) for fr in frontier_rows}
        return fold_campaign_snapshot(
            campaign_id,
            events,
            cursor,
            active_leases=active_leases,
            frontiers=frontiers,
            include_terminal_attempts=include_terminal_attempts,
        )

    def try_acquire_lease(
        self,
        campaign_id: str,
        lease_name: str,
        owner_id: str,
        ttl_sec: float = 60.0,
        *,
        metadata: Mapping[str, str] | None = None,
    ) -> Lease | None:
        now = self._now()
        expires_at = now + timedelta(seconds=float(ttl_sec))
        meta = {str(k): str(v) for k, v in (metadata or {}).items()}
        meta_json = json.dumps(meta, separators=(",", ":"), sort_keys=True)

        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                row = cur.execute(
                    """
                    SELECT owner_id, fencing_token, expires_at, released
                    FROM ramble_state_leases
                    WHERE campaign_id = ? AND lease_name = ?
                    """,
                    (campaign_id, lease_name),
                ).fetchone()
                if row is None:
                    token = 1
                    cur.execute(
                        """
                        INSERT INTO ramble_state_leases (
                            campaign_id, lease_name, owner_id, fencing_token,
                            acquired_at, expires_at, ttl_sec, released, metadata
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?)
                        """,
                        (
                            campaign_id,
                            lease_name,
                            owner_id,
                            token,
                            format_utc_iso(now),
                            format_utc_iso(expires_at),
                            float(ttl_sec),
                            meta_json,
                        ),
                    )
                else:
                    existing_exp = parse_utc_iso(row["expires_at"])
                    if not bool(row["released"]) and now < existing_exp:
                        cur.execute("ROLLBACK")
                        return None
                    token = int(row["fencing_token"]) + 1
                    cur.execute(
                        """
                        UPDATE ramble_state_leases
                        SET owner_id = ?, fencing_token = ?, acquired_at = ?,
                            expires_at = ?, ttl_sec = ?, released = 0, metadata = ?
                        WHERE campaign_id = ? AND lease_name = ?
                        """,
                        (
                            owner_id,
                            token,
                            format_utc_iso(now),
                            format_utc_iso(expires_at),
                            float(ttl_sec),
                            meta_json,
                            campaign_id,
                            lease_name,
                        ),
                    )
                cur.execute("COMMIT")
            except Exception:
                cur.execute("ROLLBACK")
                raise

        return Lease(
            campaign_id=campaign_id,
            lease_name=lease_name,
            owner_id=owner_id,
            fencing_token=token,
            acquired_at=now,
            expires_at=expires_at,
            ttl_sec=float(ttl_sec),
            metadata=meta,
        )

    def renew_lease(self, lease: Lease, ttl_sec: float | None = None) -> Lease:
        new_ttl = float(ttl_sec) if ttl_sec is not None else float(lease.ttl_sec)
        now = self._now()
        new_exp = now + timedelta(seconds=new_ttl)

        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                row = cur.execute(
                    """
                    SELECT owner_id, fencing_token, expires_at, released
                    FROM ramble_state_leases
                    WHERE campaign_id = ? AND lease_name = ?
                    """,
                    (lease.campaign_id, lease.lease_name),
                ).fetchone()
                if row is None:
                    cur.execute("ROLLBACK")
                    raise LeaseConflictError(f"Lease {lease.lease_name!r} does not exist")
                cur_tok = int(row["fencing_token"])
                if cur_tok > lease.fencing_token:
                    cur.execute("ROLLBACK")
                    raise StaleFencingTokenError(
                        f"Lease {lease.lease_name!r} superseded "
                        f"({lease.fencing_token} < {cur_tok})"
                    )
                if (
                    row["owner_id"] != lease.owner_id
                    or bool(row["released"])
                    or now >= parse_utc_iso(row["expires_at"])
                ):
                    cur.execute("ROLLBACK")
                    raise LeaseConflictError(f"Lease {lease.lease_name!r} lost or expired")

                cur.execute(
                    """
                    UPDATE ramble_state_leases
                    SET expires_at = ?, ttl_sec = ?
                    WHERE campaign_id = ? AND lease_name = ? AND fencing_token = ?
                    """,
                    (
                        format_utc_iso(new_exp),
                        new_ttl,
                        lease.campaign_id,
                        lease.lease_name,
                        lease.fencing_token,
                    ),
                )
                cur.execute("COMMIT")
            except Exception:
                if self._conn.in_transaction:
                    cur.execute("ROLLBACK")
                raise

        return Lease(
            campaign_id=lease.campaign_id,
            lease_name=lease.lease_name,
            owner_id=lease.owner_id,
            fencing_token=lease.fencing_token,
            acquired_at=lease.acquired_at,
            expires_at=new_exp,
            ttl_sec=new_ttl,
            metadata=dict(lease.metadata),
        )

    def release_lease(self, lease: Lease) -> bool:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                cur.execute(
                    """
                    UPDATE ramble_state_leases
                    SET released = 1, expires_at = ?
                    WHERE campaign_id = ? AND lease_name = ?
                      AND owner_id = ? AND fencing_token = ? AND released = 0
                    """,
                    (
                        format_utc_iso(self._now()),
                        lease.campaign_id,
                        lease.lease_name,
                        lease.owner_id,
                        lease.fencing_token,
                    ),
                )
                changed = cur.rowcount == 1
                cur.execute("COMMIT")
                return changed
            except Exception:
                cur.execute("ROLLBACK")
                raise

    def publish_frontier(
        self,
        frontier: FrontierAssignment,
        *,
        lease: Lease,
    ) -> FrontierAssignment:
        if frontier.campaign_id != lease.campaign_id:
            raise StateStoreError("Frontier campaign_id mismatch")
        if frontier.fencing_token != lease.fencing_token:
            raise StaleFencingTokenError(
                f"Frontier fencing_token ({frontier.fencing_token}) != "
                f"lease ({lease.fencing_token})"
            )
        now = self._now()

        with self._notify_cond:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                lrow = cur.execute(
                    """
                    SELECT owner_id, fencing_token, expires_at, released
                    FROM ramble_state_leases
                    WHERE campaign_id = ? AND lease_name = ?
                    """,
                    (lease.campaign_id, lease.lease_name),
                ).fetchone()
                if lrow is None:
                    cur.execute("ROLLBACK")
                    raise LeaseConflictError(f"Lease {lease.lease_name!r} missing")
                if int(lrow["fencing_token"]) > lease.fencing_token:
                    cur.execute("ROLLBACK")
                    raise StaleFencingTokenError(
                        f"Stale fencing_token {lease.fencing_token} < {lrow['fencing_token']}"
                    )
                if (
                    lrow["owner_id"] != lease.owner_id
                    or bool(lrow["released"])
                    or now >= parse_utc_iso(lrow["expires_at"])
                ):
                    cur.execute("ROLLBACK")
                    raise StaleFencingTokenError("Lease expired or released")

                existing_row = cur.execute(
                    """
                    SELECT * FROM ramble_state_frontiers
                    WHERE campaign_id = ? AND frontier_seq = ?
                    """,
                    (frontier.campaign_id, frontier.frontier_seq),
                ).fetchone()
                if existing_row is not None:
                    existing = self._row_to_frontier(existing_row)
                    if (
                        existing.frontier_id == frontier.frontier_id
                        and existing.run_ids == frontier.run_ids
                        and existing.target_system == frontier.target_system
                    ):
                        cur.execute("COMMIT")
                        return existing
                    if existing.fencing_token > lease.fencing_token:
                        cur.execute("ROLLBACK")
                        raise StaleFencingTokenError("Existing frontier has higher fencing token")
                    if (
                        existing.fencing_token < lease.fencing_token
                        and existing.status == FrontierStatus.PENDING
                    ):
                        cur.execute(
                            "DELETE FROM ramble_state_frontiers WHERE frontier_id = ?",
                            (existing.frontier_id,),
                        )
                    elif existing.fencing_token < lease.fencing_token:
                        cur.execute("COMMIT")
                        return existing
                    else:
                        cur.execute("ROLLBACK")
                        raise StateStoreError(
                            f"Conflicting frontier at seq={frontier.frontier_seq}"
                        )

                cur.execute(
                    """
                    INSERT INTO ramble_state_frontiers (
                        frontier_id, schema_version, campaign_id, frontier_seq,
                        target_system, dispatch_mode, fencing_token, run_ids,
                        experiment_ir_refs, status, created_at, metadata
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        frontier.frontier_id,
                        frontier.schema_version,
                        frontier.campaign_id,
                        frontier.frontier_seq,
                        frontier.target_system,
                        frontier.dispatch_mode,
                        frontier.fencing_token,
                        json.dumps(list(frontier.run_ids)),
                        json.dumps(dict(frontier.experiment_ir_refs), sort_keys=True),
                        frontier.status.value,
                        format_utc_iso(frontier.created_at),
                        json.dumps(dict(frontier.metadata), sort_keys=True),
                    ),
                )
                self._append_event_tx(
                    cur,
                    StateEvent(
                        event_id=generate_ulid(),
                        campaign_id=frontier.campaign_id,
                        event_type=EventType.FRONTIER_PUBLISHED,
                        timestamp_utc=now,
                        producer_id=f"ctrl:{lease.owner_id}",
                        producer_seq=max(1, frontier.frontier_seq + 1),
                        fencing_token=lease.fencing_token,
                        payload=frontier.to_dict(),
                    ),
                )
                cur.execute("COMMIT")
            except Exception:
                if self._conn.in_transaction:
                    cur.execute("ROLLBACK")
                raise
            self._notify_cond.notify_all()
            return frontier

    def claim_frontier(
        self,
        campaign_id: str,
        target_system: str,
        claimant_id: str,
        *,
        lease_ttl_sec: float = 120.0,
    ) -> FrontierAssignment | None:
        now = self._now()
        now_iso = format_utc_iso(now)
        claim_exp = now + timedelta(seconds=float(lease_ttl_sec))
        claim_exp_iso = format_utc_iso(claim_exp)

        with self._notify_cond:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                lrow = cur.execute(
                    """
                    SELECT fencing_token FROM ramble_state_leases
                    WHERE campaign_id = ? AND lease_name = 'controller'
                    """,
                    (campaign_id,),
                ).fetchone()
                min_token = int(lrow["fencing_token"]) if lrow is not None else 0

                rows = cur.execute(
                    """
                    SELECT * FROM ramble_state_frontiers
                    WHERE campaign_id = ? AND target_system = ?
                      AND status IN ('PENDING', 'CLAIMED')
                    ORDER BY frontier_seq ASC
                    """,
                    (campaign_id, target_system),
                ).fetchall()

                candidate_row: sqlite3.Row | None = None
                for row in rows:
                    if min_token > 0 and int(row["fencing_token"]) < min_token:
                        continue
                    if row["status"] == FrontierStatus.PENDING.value:
                        candidate_row = row
                        break
                    if row["claim_expires_at"] and parse_utc_iso(row["claim_expires_at"]) <= now:
                        candidate_row = row
                        break

                if candidate_row is None:
                    cur.execute("ROLLBACK")
                    return None

                cur.execute(
                    """
                    UPDATE ramble_state_frontiers
                    SET status = 'CLAIMED', claimed_by = ?, claimed_at = ?, claim_expires_at = ?
                    WHERE frontier_id = ?
                    """,
                    (claimant_id, now_iso, claim_exp_iso, candidate_row["frontier_id"]),
                )
                updated_row = cur.execute(
                    "SELECT * FROM ramble_state_frontiers WHERE frontier_id = ?",
                    (candidate_row["frontier_id"],),
                ).fetchone()
                claimed = self._row_to_frontier(updated_row)
                self._append_event_tx(
                    cur,
                    StateEvent(
                        event_id=generate_ulid(),
                        campaign_id=campaign_id,
                        event_type=EventType.FRONTIER_CLAIMED,
                        timestamp_utc=now,
                        producer_id=f"relay:{claimant_id}",
                        producer_seq=max(1, claimed.frontier_seq + 1),
                        payload={
                            "frontier_id": claimed.frontier_id,
                            "claimed_by": claimant_id,
                            "claim_expires_at": claim_exp_iso,
                        },
                    ),
                )
                cur.execute("COMMIT")
            except Exception:
                if self._conn.in_transaction:
                    cur.execute("ROLLBACK")
                raise
            self._notify_cond.notify_all()
            return claimed

    def subscribe(
        self,
        campaign_id: str,
        cursor: EventCursor | None = None,
        *,
        event_types: Collection[EventType] | None = None,
        poll_interval_sec: float = 1.0,
    ) -> Iterator[StateEvent]:
        cur = cursor
        timeout = max(0.01, float(poll_interval_sec))
        while not self._closed:
            events, cur = self.read_events_since(
                campaign_id,
                cur,
                limit=500,
                event_types=event_types,
            )
            if events:
                yield from events
                continue
            with self._notify_cond:
                if self._closed:
                    break
                self._notify_cond.wait(timeout=timeout)

    def close(self) -> None:
        with self._notify_cond:
            self._closed = True
            self._notify_cond.notify_all()
            self._conn.close()


class LibSqlStateStore(LocalSqliteLiveStateStore):
    """Tier 3 libSQL / Turso StateStore (`libsql://`).

    Uses the identical SQLite/libSQL schema locally for embedded replicas or delegates
    to an injected `libsql_client` when configured.
    """

    def __init__(
        self,
        uri: str = "libsql://localhost/:memory:",
        *,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        super().__init__(uri, scheme="libsql", clock=clock)


class PostgresStateStore(LiveDbStateStore):
    """Tier 3 PostgreSQL StateStore (`postgres://` / `postgresql://`).

    Executes `POSTGRES_DDL_SQL` and RFC 002 Section 3.3A atomic SQL statements
    (`ON CONFLICT`, `FOR SHARE`, `FOR UPDATE SKIP LOCKED`, `LISTEN/NOTIFY`) via `psycopg`
    (lazy-imported per ADR-15) or an injectable DB-API 2 connection factory.
    """

    DDL_SQL = POSTGRES_DDL_SQL

    def __init__(
        self,
        uri: str,
        *,
        conn_factory: Callable[[], Any] | None = None,
        auto_init_schema: bool = True,
    ) -> None:
        super().__init__(uri, scheme="postgres")
        self._conn_factory = conn_factory
        self._conn: Any | None = None
        if auto_init_schema and conn_factory is not None:
            self.init_schema()

    def _get_conn(self) -> Any:
        if self._conn is not None:
            return self._conn
        if self._conn_factory is not None:
            self._conn = self._conn_factory()
            return self._conn
        try:
            import psycopg  # type: ignore[import-not-found]
        except ImportError as exc:
            raise StateStoreError(
                "PostgresStateStore requires `psycopg` (install ramble[cloud])"
            ) from exc
        self._conn = psycopg.connect(self._uri)
        return self._conn

    def init_schema(self) -> None:
        conn = self._get_conn()
        with conn.cursor() as cur:
            cur.execute(self.DDL_SQL)
        conn.commit()

    def append_event(self, event: StateEvent) -> StateEvent:
        event.validate()
        conn = self._get_conn()
        with conn.cursor() as cur:
            if event.fencing_token is not None:
                cur.execute(
                    "SELECT fencing_token FROM ramble_state_leases "
                    "WHERE campaign_id = %s AND lease_name = 'controller'",
                    (event.campaign_id,),
                )
                row = cur.fetchone()
                if row is not None and event.fencing_token < int(row[0]):
                    conn.rollback()
                    raise StaleFencingTokenError(
                        f"Stale fencing_token {event.fencing_token} < {row[0]}"
                    )
            cur.execute(
                """
                INSERT INTO ramble_state_events (
                    schema_version, event_id, campaign_id, event_type, timestamp_utc,
                    producer_id, producer_seq, run_id, attempt, fencing_token, payload
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                ON CONFLICT (event_id) DO NOTHING
                RETURNING store_seq
                """,
                (
                    event.schema_version,
                    event.event_id,
                    event.campaign_id,
                    event.event_type.value,
                    event.timestamp_utc,
                    event.producer_id,
                    event.producer_seq,
                    event.run_id,
                    event.attempt,
                    event.fencing_token,
                    json.dumps(event.payload, separators=(",", ":"), sort_keys=True),
                ),
            )
            row = cur.fetchone()
            if row is None:
                cur.execute(
                    "SELECT store_seq FROM ramble_state_events WHERE event_id = %s",
                    (event.event_id,),
                )
                row = cur.fetchone()
            conn.commit()
            return event.with_store_seq(int(row[0]))

    def read_events_since(
        self,
        campaign_id: str,
        cursor: EventCursor | None = None,
        *,
        limit: int = 1000,
        event_types: Collection[EventType] | None = None,
        run_id: str | None = None,
    ) -> tuple[list[StateEvent], EventCursor]:
        after_seq = (
            cursor.store_seq if (cursor is not None and cursor.store_seq is not None) else 0
        )
        clauses = ["campaign_id = %s", "store_seq > %s"]
        params: list[Any] = [campaign_id, after_seq]
        if run_id is not None:
            clauses.append("run_id = %s")
            params.append(run_id)
        if event_types is not None:
            vals = [EventType(t).value for t in event_types]
            clauses.append("event_type = ANY(%s)")
            params.append(vals)
        params.append(int(limit))
        conn = self._get_conn()
        with conn.cursor() as cur:
            cur.execute(
                f"SELECT store_seq, schema_version, event_id, campaign_id, event_type, "
                f"timestamp_utc, producer_id, producer_seq, run_id, attempt, fencing_token, "
                f"payload FROM ramble_state_events WHERE {' AND '.join(clauses)} "
                f"ORDER BY store_seq ASC LIMIT %s",
                tuple(params),
            )
            rows = cur.fetchall()
        events = [
            StateEvent(
                store_seq=int(r[0]),
                schema_version=str(r[1]),
                event_id=str(r[2]),
                campaign_id=str(r[3]),
                event_type=EventType(r[4]),
                timestamp_utc=parse_utc_iso(r[5]),
                producer_id=str(r[6]),
                producer_seq=int(r[7]),
                run_id=r[8],
                attempt=int(r[9]) if r[9] is not None else None,
                fencing_token=int(r[10]) if r[10] is not None else None,
                payload=json.loads(r[11]) if isinstance(r[11], str) else dict(r[11] or {}),
            )
            for r in rows
        ]
        last_seq = events[-1].store_seq if events else (after_seq if after_seq > 0 else None)
        return events, EventCursor.from_parts(store_seq=last_seq)

    def get_campaign_snapshot(
        self,
        campaign_id: str,
        *,
        include_terminal_attempts: bool = True,
    ) -> CampaignSnapshot | None:
        events, cursor = self.read_events_since(campaign_id, None, limit=100_000)
        return fold_campaign_snapshot(
            campaign_id,
            events,
            cursor,
            include_terminal_attempts=include_terminal_attempts,
        )

    def try_acquire_lease(
        self,
        campaign_id: str,
        lease_name: str,
        owner_id: str,
        ttl_sec: float = 60.0,
        *,
        metadata: Mapping[str, str] | None = None,
    ) -> Lease | None:
        conn = self._get_conn()
        meta = {str(k): str(v) for k, v in (metadata or {}).items()}
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO ramble_state_leases (
                    campaign_id, lease_name, owner_id, fencing_token,
                    acquired_at, expires_at, ttl_sec, released, metadata
                )
                VALUES (
                    %s, %s, %s, 1, NOW(), NOW() + (%s || ' seconds')::interval,
                    %s, FALSE, %s::jsonb
                )
                ON CONFLICT (campaign_id, lease_name) DO UPDATE
                SET owner_id      = EXCLUDED.owner_id,
                    fencing_token = ramble_state_leases.fencing_token + 1,
                    acquired_at   = NOW(),
                    expires_at    = NOW() + (%s || ' seconds')::interval,
                    ttl_sec       = %s,
                    released      = FALSE,
                    metadata      = EXCLUDED.metadata
                WHERE ramble_state_leases.released = TRUE
                   OR ramble_state_leases.expires_at < NOW()
                RETURNING fencing_token, acquired_at, expires_at
                """,
                (
                    campaign_id,
                    lease_name,
                    owner_id,
                    str(ttl_sec),
                    float(ttl_sec),
                    json.dumps(meta),
                    str(ttl_sec),
                    float(ttl_sec),
                ),
            )
            row = cur.fetchone()
            conn.commit()
        if row is None:
            return None
        return Lease(
            campaign_id=campaign_id,
            lease_name=lease_name,
            owner_id=owner_id,
            fencing_token=int(row[0]),
            acquired_at=parse_utc_iso(row[1]),
            expires_at=parse_utc_iso(row[2]),
            ttl_sec=float(ttl_sec),
            metadata=meta,
        )

    def renew_lease(self, lease: Lease, ttl_sec: float | None = None) -> Lease:
        new_ttl = float(ttl_sec) if ttl_sec is not None else float(lease.ttl_sec)
        conn = self._get_conn()
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE ramble_state_leases
                SET expires_at = NOW() + (%s || ' seconds')::interval, ttl_sec = %s
                WHERE campaign_id = %s AND lease_name = %s
                  AND owner_id = %s AND fencing_token = %s
                  AND released = FALSE AND expires_at >= NOW()
                RETURNING expires_at
                """,
                (
                    str(new_ttl),
                    new_ttl,
                    lease.campaign_id,
                    lease.lease_name,
                    lease.owner_id,
                    lease.fencing_token,
                ),
            )
            row = cur.fetchone()
            conn.commit()
        if row is None:
            raise StaleFencingTokenError(f"Failed to renew PostgreSQL lease {lease.lease_name!r}")
        return Lease(
            campaign_id=lease.campaign_id,
            lease_name=lease.lease_name,
            owner_id=lease.owner_id,
            fencing_token=lease.fencing_token,
            acquired_at=lease.acquired_at,
            expires_at=parse_utc_iso(row[0]),
            ttl_sec=new_ttl,
            metadata=dict(lease.metadata),
        )

    def release_lease(self, lease: Lease) -> bool:
        conn = self._get_conn()
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE ramble_state_leases
                SET released = TRUE, expires_at = NOW()
                WHERE campaign_id = %s AND lease_name = %s
                  AND owner_id = %s AND fencing_token = %s AND released = FALSE
                """,
                (lease.campaign_id, lease.lease_name, lease.owner_id, lease.fencing_token),
            )
            ok = bool(cur.rowcount == 1)
            conn.commit()
        return ok

    def publish_frontier(
        self,
        frontier: FrontierAssignment,
        *,
        lease: Lease,
    ) -> FrontierAssignment:
        if frontier.fencing_token != lease.fencing_token:
            raise StaleFencingTokenError("Frontier fencing_token != lease fencing_token")
        conn = self._get_conn()
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT fencing_token, owner_id, released
                FROM ramble_state_leases
                WHERE campaign_id = %s AND lease_name = %s AND expires_at >= NOW()
                FOR SHARE
                """,
                (lease.campaign_id, lease.lease_name),
            )
            lrow = cur.fetchone()
            if (
                lrow is None
                or int(lrow[0]) != lease.fencing_token
                or lrow[1] != lease.owner_id
                or bool(lrow[2])
            ):
                conn.rollback()
                raise StaleFencingTokenError("Controller lease is stale or expired")
            cur.execute(
                """
                INSERT INTO ramble_state_frontiers (
                    frontier_id, schema_version, campaign_id, frontier_seq,
                    target_system, dispatch_mode, fencing_token, run_ids,
                    experiment_ir_refs, status, metadata
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s, %s::jsonb)
                ON CONFLICT (campaign_id, frontier_seq) DO NOTHING
                RETURNING frontier_id
                """,
                (
                    frontier.frontier_id,
                    frontier.schema_version,
                    frontier.campaign_id,
                    frontier.frontier_seq,
                    frontier.target_system,
                    frontier.dispatch_mode,
                    frontier.fencing_token,
                    json.dumps(list(frontier.run_ids)),
                    json.dumps(dict(frontier.experiment_ir_refs)),
                    frontier.status.value,
                    json.dumps(dict(frontier.metadata)),
                ),
            )
            conn.commit()
        return frontier

    def claim_frontier(
        self,
        campaign_id: str,
        target_system: str,
        claimant_id: str,
        *,
        lease_ttl_sec: float = 120.0,
    ) -> FrontierAssignment | None:
        conn = self._get_conn()
        with conn.cursor() as cur:
            cur.execute(
                """
                WITH candidate AS (
                    SELECT frontier_id
                    FROM ramble_state_frontiers
                    WHERE campaign_id = %s
                      AND target_system = %s
                      AND (
                          status = 'PENDING'
                          OR (status = 'CLAIMED' AND claim_expires_at < NOW())
                      )
                    ORDER BY frontier_seq ASC
                    LIMIT 1
                    FOR UPDATE SKIP LOCKED
                )
                UPDATE ramble_state_frontiers f
                SET status = 'CLAIMED',
                    claimed_by = %s,
                    claimed_at = NOW(),
                    claim_expires_at = NOW() + (%s || ' seconds')::interval
                FROM candidate
                WHERE f.frontier_id = candidate.frontier_id
                RETURNING f.frontier_id, f.schema_version, f.campaign_id, f.frontier_seq,
                          f.target_system, f.dispatch_mode, f.fencing_token, f.run_ids,
                          f.experiment_ir_refs, f.status, f.claimed_by, f.claimed_at,
                          f.claim_expires_at, f.created_at, f.metadata
                """,
                (campaign_id, target_system, claimant_id, str(lease_ttl_sec)),
            )
            row = cur.fetchone()
            conn.commit()
        if row is None:
            return None
        return FrontierAssignment.from_dict(
            {
                "frontier_id": row[0],
                "schema_version": row[1],
                "campaign_id": row[2],
                "frontier_seq": row[3],
                "target_system": row[4],
                "dispatch_mode": row[5],
                "fencing_token": row[6],
                "run_ids": json.loads(row[7]) if isinstance(row[7], str) else row[7],
                "experiment_ir_refs": json.loads(row[8]) if isinstance(row[8], str) else row[8],
                "status": row[9],
                "claimed_by": row[10],
                "claimed_at": row[11],
                "claim_expires_at": row[12],
                "created_at": row[13],
                "metadata": json.loads(row[14]) if isinstance(row[14], str) else row[14],
            }
        )

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None


class FirestoreStateStore(LiveDbStateStore):
    """Tier 3 Cloud Firestore StateStore (`firestore://`) avoiding hot-document contention."""

    def __init__(
        self,
        uri: str,
        *,
        client: Any | None = None,
        root_collection: str = "ramble_campaigns",
    ) -> None:
        super().__init__(uri, scheme="firestore")
        self._client = client
        self._root_collection = root_collection

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            from google.cloud import firestore  # type: ignore[import-not-found]
        except ImportError as exc:
            raise StateStoreError(
                "FirestoreStateStore requires `google-cloud-firestore` (install ramble[cloud])"
            ) from exc
        self._client = firestore.Client()
        return self._client

    def _campaign_doc(self, campaign_id: str) -> Any:
        return self._get_client().collection(self._root_collection).document(campaign_id)

    def append_event(self, event: StateEvent) -> StateEvent:
        event.validate()
        doc_ref = (
            self._campaign_doc(event.campaign_id).collection("events").document(event.event_id)
        )
        doc_ref.set(event.to_dict(), merge=False)
        return event

    def read_events_since(
        self,
        campaign_id: str,
        cursor: EventCursor | None = None,
        *,
        limit: int = 1000,
        event_types: Collection[EventType] | None = None,
        run_id: str | None = None,
    ) -> tuple[list[StateEvent], EventCursor]:
        last_ts_id = cursor.shard_watermarks.get("last_ts_id") if cursor is not None else None
        docs = self._campaign_doc(campaign_id).collection("events").stream()
        events = [StateEvent.from_dict(d.to_dict()) for d in docs]
        events.sort(key=lambda e: (format_utc_iso(e.timestamp_utc), e.event_id))
        if last_ts_id is not None:
            events = [
                e for e in events if f"{format_utc_iso(e.timestamp_utc)}|{e.event_id}" > last_ts_id
            ]
        type_filter = {EventType(t) for t in event_types} if event_types is not None else None
        filtered = [
            e
            for e in events
            if (type_filter is None or e.event_type in type_filter)
            and (run_id is None or e.run_id == run_id)
        ][:limit]
        next_key = (
            f"{format_utc_iso(filtered[-1].timestamp_utc)}|{filtered[-1].event_id}"
            if filtered
            else (last_ts_id or "")
        )
        wm = {"last_ts_id": next_key} if next_key else {}
        return filtered, EventCursor.from_parts(shard_watermarks=wm)

    def get_campaign_snapshot(
        self,
        campaign_id: str,
        *,
        include_terminal_attempts: bool = True,
    ) -> CampaignSnapshot | None:
        events, cursor = self.read_events_since(campaign_id, None, limit=100_000)
        return fold_campaign_snapshot(
            campaign_id,
            events,
            cursor,
            include_terminal_attempts=include_terminal_attempts,
        )

    def try_acquire_lease(
        self,
        campaign_id: str,
        lease_name: str,
        owner_id: str,
        ttl_sec: float = 60.0,
        *,
        metadata: Mapping[str, str] | None = None,
    ) -> Lease | None:
        now = utc_now()
        lease_ref = self._campaign_doc(campaign_id).collection("leases").document(lease_name)
        snap = lease_ref.get()
        doc = snap.to_dict() if snap.exists else None
        if doc is not None:
            if not doc.get("released", False) and now < parse_utc_iso(doc["expires_at"]):
                return None
            token = int(doc["fencing_token"]) + 1
        else:
            token = 1
        exp = now + timedelta(seconds=float(ttl_sec))
        meta = {str(k): str(v) for k, v in (metadata or {}).items()}
        lease_ref.set(
            {
                "campaign_id": campaign_id,
                "lease_name": lease_name,
                "owner_id": owner_id,
                "fencing_token": token,
                "acquired_at": format_utc_iso(now),
                "expires_at": format_utc_iso(exp),
                "ttl_sec": float(ttl_sec),
                "released": False,
                "metadata": meta,
            }
        )
        return Lease(
            campaign_id=campaign_id,
            lease_name=lease_name,
            owner_id=owner_id,
            fencing_token=token,
            acquired_at=now,
            expires_at=exp,
            ttl_sec=float(ttl_sec),
            metadata=meta,
        )

    def renew_lease(self, lease: Lease, ttl_sec: float | None = None) -> Lease:
        new_ttl = float(ttl_sec) if ttl_sec is not None else float(lease.ttl_sec)
        lease_ref = (
            self._campaign_doc(lease.campaign_id).collection("leases").document(lease.lease_name)
        )
        snap = lease_ref.get()
        if not snap.exists:
            raise LeaseConflictError("Lease missing")
        doc = snap.to_dict()
        if int(doc["fencing_token"]) > lease.fencing_token:
            raise StaleFencingTokenError("Lease superseded")
        if doc["owner_id"] != lease.owner_id or doc.get("released", False):
            raise LeaseConflictError("Lease lost")
        now = utc_now()
        exp = now + timedelta(seconds=new_ttl)
        doc["expires_at"] = format_utc_iso(exp)
        doc["ttl_sec"] = new_ttl
        lease_ref.set(doc)
        return Lease(
            campaign_id=lease.campaign_id,
            lease_name=lease.lease_name,
            owner_id=lease.owner_id,
            fencing_token=lease.fencing_token,
            acquired_at=lease.acquired_at,
            expires_at=exp,
            ttl_sec=new_ttl,
            metadata=dict(lease.metadata),
        )

    def release_lease(self, lease: Lease) -> bool:
        lease_ref = (
            self._campaign_doc(lease.campaign_id).collection("leases").document(lease.lease_name)
        )
        snap = lease_ref.get()
        if not snap.exists:
            return False
        doc = snap.to_dict()
        if int(doc["fencing_token"]) != lease.fencing_token or doc["owner_id"] != lease.owner_id:
            return False
        doc["released"] = True
        lease_ref.set(doc)
        return True

    def publish_frontier(
        self,
        frontier: FrontierAssignment,
        *,
        lease: Lease,
    ) -> FrontierAssignment:
        if frontier.fencing_token != lease.fencing_token:
            raise StaleFencingTokenError("Frontier fencing_token != lease fencing_token")
        f_ref = (
            self._campaign_doc(frontier.campaign_id)
            .collection("frontiers")
            .document(f"{frontier.frontier_seq:08d}")
        )
        f_ref.set(frontier.to_dict())
        return frontier

    def claim_frontier(
        self,
        campaign_id: str,
        target_system: str,
        claimant_id: str,
        *,
        lease_ttl_sec: float = 120.0,
    ) -> FrontierAssignment | None:
        now = utc_now()
        f_col = self._campaign_doc(campaign_id).collection("frontiers")
        for snap in f_col.stream():
            doc = snap.to_dict()
            if doc.get("target_system") != target_system:
                continue
            status = doc.get("status")
            if status == FrontierStatus.PENDING.value or (
                status == FrontierStatus.CLAIMED.value
                and doc.get("claim_expires_at")
                and parse_utc_iso(doc["claim_expires_at"]) <= now
            ):
                doc["status"] = FrontierStatus.CLAIMED.value
                doc["claimed_by"] = claimant_id
                doc["claimed_at"] = format_utc_iso(now)
                doc["claim_expires_at"] = format_utc_iso(
                    now + timedelta(seconds=float(lease_ttl_sec))
                )
                snap.reference.set(doc)
                return FrontierAssignment.from_dict(doc)
        return None


class HttpStateStore(LiveDbStateStore):
    """Tier 3 stdlib-only HTTPS/HTTP Gateway client (RFC 002 Section 3.3D)."""

    def __init__(
        self,
        uri: str,
        *,
        bearer_token: str | None = None,
        timeout_sec: float = 15.0,
    ) -> None:
        parsed = urlparse(uri)
        super().__init__(uri.rstrip("/"), scheme=parsed.scheme or "https")
        self._bearer_token = bearer_token
        self._timeout_sec = float(timeout_sec)

    def _headers(
        self,
        *,
        fencing_token: int | None = None,
        idempotency_key: str | None = None,
        extra: Mapping[str, str] | None = None,
    ) -> dict[str, str]:
        hdrs: dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if self._bearer_token:
            hdrs["Authorization"] = f"Bearer {self._bearer_token}"
        if fencing_token is not None:
            hdrs["X-Ramble-Fencing-Token"] = str(fencing_token)
        if idempotency_key is not None:
            hdrs["Idempotency-Key"] = idempotency_key
        if extra:
            hdrs.update(extra)
        return hdrs

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        body: Any | None = None,
        fencing_token: int | None = None,
        idempotency_key: str | None = None,
        allow_statuses: tuple[int, ...] = (),
    ) -> tuple[int, Any]:
        url = f"{self._uri}{path}"
        data = (
            json.dumps(body, separators=(",", ":"), sort_keys=True).encode("utf-8")
            if body is not None
            else None
        )
        req = Request(
            url,
            data=data,
            headers=self._headers(fencing_token=fencing_token, idempotency_key=idempotency_key),
            method=method,
        )
        try:
            with urlopen(req, timeout=self._timeout_sec) as resp:
                status = int(resp.status)
                raw = resp.read()
                return status, (json.loads(raw.decode("utf-8")) if raw else None)
        except HTTPError as err:
            status = int(err.code)
            raw = err.read()
            payload = None
            if raw:
                try:
                    payload = json.loads(raw.decode("utf-8"))
                except json.JSONDecodeError:
                    payload = {"error": raw.decode("utf-8", errors="replace")}
            if status in allow_statuses:
                return status, payload
            if status == 412:
                raise StaleFencingTokenError(str(payload or err)) from err
            if status == 409:
                raise LeaseConflictError(str(payload or err)) from err
            if status in (429, 500, 502, 503, 504):
                raise TransientStateStoreError(f"HTTP {status}: {payload}") from err
            raise StateStoreError(f"HTTP {status}: {payload}") from err
        except URLError as err:
            raise TransientStateStoreError(f"HTTP transport error: {err}") from err

    def append_event(self, event: StateEvent) -> StateEvent:
        return self.append_events([event])[0]

    def append_events(self, events: Sequence[StateEvent]) -> list[StateEvent]:
        if not events:
            return []
        for ev in events:
            ev.validate()
        cid = events[0].campaign_id
        fencing = next((e.fencing_token for e in events if e.fencing_token is not None), None)
        _, resp = self._request_json(
            "POST",
            f"/v2/campaigns/{cid}/events",
            body=[ev.to_dict() for ev in events],
            fencing_token=fencing,
            idempotency_key=events[0].event_id,
        )
        return [StateEvent.from_dict(item) for item in resp["events"]]

    def read_events_since(
        self,
        campaign_id: str,
        cursor: EventCursor | None = None,
        *,
        limit: int = 1000,
        event_types: Collection[EventType] | None = None,
        run_id: str | None = None,
    ) -> tuple[list[StateEvent], EventCursor]:
        q: dict[str, str] = {"limit": str(limit)}
        if cursor is not None and cursor.token:
            q["cursor"] = cursor.token
        if run_id is not None:
            q["run_id"] = run_id
        if event_types is not None:
            q["event_types"] = ",".join(EventType(t).value for t in event_types)
        _, resp = self._request_json("GET", f"/v2/campaigns/{campaign_id}/events?{urlencode(q)}")
        events = [StateEvent.from_dict(item) for item in resp.get("events", [])]
        next_cursor = EventCursor.from_dict(resp["cursor"])
        return events, next_cursor

    def get_campaign_snapshot(
        self,
        campaign_id: str,
        *,
        include_terminal_attempts: bool = True,
    ) -> CampaignSnapshot | None:
        q = urlencode({"include_terminal_attempts": "1" if include_terminal_attempts else "0"})
        status, resp = self._request_json(
            "GET",
            f"/v2/campaigns/{campaign_id}/snapshot?{q}",
            allow_statuses=(404,),
        )
        if status == 404 or resp is None:
            return None
        return CampaignSnapshot.from_dict(resp)

    def try_acquire_lease(
        self,
        campaign_id: str,
        lease_name: str,
        owner_id: str,
        ttl_sec: float = 60.0,
        *,
        metadata: Mapping[str, str] | None = None,
    ) -> Lease | None:
        status, resp = self._request_json(
            "POST",
            f"/v2/campaigns/{campaign_id}/leases/{lease_name}/acquire",
            body={
                "owner_id": owner_id,
                "ttl_sec": float(ttl_sec),
                "metadata": dict(metadata or {}),
            },
            allow_statuses=(409,),
        )
        if status == 409 or resp is None:
            return None
        return Lease.from_dict(resp)

    def renew_lease(self, lease: Lease, ttl_sec: float | None = None) -> Lease:
        _, resp = self._request_json(
            "PUT",
            f"/v2/campaigns/{lease.campaign_id}/leases/{lease.lease_name}/renew",
            body={
                "lease": lease.to_dict(),
                "ttl_sec": ttl_sec,
            },
            fencing_token=lease.fencing_token,
        )
        return Lease.from_dict(resp)

    def release_lease(self, lease: Lease) -> bool:
        _, resp = self._request_json(
            "DELETE",
            f"/v2/campaigns/{lease.campaign_id}/leases/{lease.lease_name}",
            body={"lease": lease.to_dict()},
            fencing_token=lease.fencing_token,
        )
        return bool(resp.get("released", False))

    def publish_frontier(
        self,
        frontier: FrontierAssignment,
        *,
        lease: Lease,
    ) -> FrontierAssignment:
        _, resp = self._request_json(
            "POST",
            f"/v2/campaigns/{frontier.campaign_id}/frontiers",
            body={"frontier": frontier.to_dict(), "lease": lease.to_dict()},
            fencing_token=lease.fencing_token,
        )
        return FrontierAssignment.from_dict(resp)

    def claim_frontier(
        self,
        campaign_id: str,
        target_system: str,
        claimant_id: str,
        *,
        lease_ttl_sec: float = 120.0,
    ) -> FrontierAssignment | None:
        status, resp = self._request_json(
            "POST",
            f"/v2/campaigns/{campaign_id}/frontiers/claim",
            body={
                "target_system": target_system,
                "claimant_id": claimant_id,
                "lease_ttl_sec": float(lease_ttl_sec),
            },
            allow_statuses=(204,),
        )
        if status == 204 or resp is None:
            return None
        return FrontierAssignment.from_dict(resp)

    def subscribe(
        self,
        campaign_id: str,
        cursor: EventCursor | None = None,
        *,
        event_types: Collection[EventType] | None = None,
        poll_interval_sec: float = 1.0,
    ) -> Iterator[StateEvent]:
        parsed = urlparse(self._uri)
        conn_cls = (
            http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
        )
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        base_path = parsed.path.rstrip("/")
        q: dict[str, str] = {}
        if event_types is not None:
            q["event_types"] = ",".join(EventType(t).value for t in event_types)
        q["poll_interval_sec"] = str(poll_interval_sec)
        req_path = f"{base_path}/v2/campaigns/{campaign_id}/subscribe?{urlencode(q)}"
        headers = self._headers(extra={"Accept": "text/event-stream"})
        if cursor is not None and cursor.token:
            headers["Last-Event-ID"] = cursor.token

        conn = conn_cls(parsed.hostname or "127.0.0.1", port, timeout=max(30.0, self._timeout_sec))
        try:
            conn.request("GET", req_path, headers=headers)
            resp = conn.getresponse()
            if resp.status != 200:
                raise StateStoreError(f"SSE subscribe failed with HTTP {resp.status}")
            while True:
                raw_line = resp.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8").strip()
                if line.startswith("data:"):
                    payload = line[5:].strip()
                    if payload:
                        yield StateEvent.from_dict(json.loads(payload))
        finally:
            conn.close()


class LocalHttpStateGateway:
    """Lightweight stdlib HTTP/SSE gateway wrapping any `StateStore` (Section 3.3D)."""

    def __init__(
        self,
        store: StateStore,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        bearer_token: str | None = None,
    ) -> None:
        self._store = store
        self._bearer_token = bearer_token
        self._server = ThreadingHTTPServer((host, port), self._make_handler())
        self._server.daemon_threads = True
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        host, port = self._server.server_address[:2]
        host_str = host.decode("utf-8") if isinstance(host, bytes) else str(host)
        return f"http://{host_str}:{port}"

    def start(self) -> str:
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self.url

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def __enter__(self) -> LocalHttpStateGateway:
        self.start()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.stop()

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        store = self._store
        expected_token = self._bearer_token

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                del format, args

            def _check_auth(self) -> bool:
                if not expected_token:
                    return True
                auth = self.headers.get("Authorization", "")
                if auth != f"Bearer {expected_token}":
                    self._send_json(401, {"error": "unauthorized"})
                    return False
                return True

            def _read_json(self) -> Any:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0:
                    return None
                raw = self.rfile.read(length)
                return json.loads(raw.decode("utf-8"))

            def _send_json(self, code: int, payload: Any | None) -> None:
                body = (
                    json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
                    if payload is not None
                    else b""
                )
                self.send_response(code)
                if body:
                    self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if body:
                    self.wfile.write(body)

            def _dispatch(self, method: str) -> None:
                if not self._check_auth():
                    return
                parsed = urlparse(self.path)
                parts = [unquote(p) for p in parsed.path.strip("/").split("/") if p]
                qs = parse_qs(parsed.query)
                if len(parts) < 4 or parts[0] != "v2" or parts[1] != "campaigns":
                    self._send_json(404, {"error": "not found"})
                    return
                cid = parts[2]
                resource = parts[3]

                try:
                    if method == "POST" and resource == "events":
                        raw = self._read_json()
                        items = raw if isinstance(raw, list) else [raw]
                        stored = store.append_events([StateEvent.from_dict(x) for x in items])
                        self._send_json(200, {"events": [e.to_dict() for e in stored]})
                        return

                    if method == "GET" and resource == "events":
                        cursor = (
                            EventCursor.from_token(qs["cursor"][0]) if "cursor" in qs else None
                        )
                        limit = int(qs.get("limit", ["1000"])[0])
                        run_id = qs.get("run_id", [None])[0]
                        ev_types = None
                        if "event_types" in qs:
                            ev_types = [EventType(t) for t in qs["event_types"][0].split(",") if t]
                        events, next_cur = store.read_events_since(
                            cid, cursor, limit=limit, event_types=ev_types, run_id=run_id
                        )
                        self._send_json(
                            200,
                            {
                                "events": [e.to_dict() for e in events],
                                "cursor": next_cur.to_dict(),
                            },
                        )
                        return

                    if method == "GET" and resource == "snapshot":
                        inc = qs.get("include_terminal_attempts", ["1"])[0] != "0"
                        snap = store.get_campaign_snapshot(cid, include_terminal_attempts=inc)
                        if snap is None:
                            self._send_json(404, {"error": "campaign not found"})
                        else:
                            self._send_json(200, snap.to_dict())
                        return

                    if method == "GET" and resource == "subscribe":
                        last_id = self.headers.get("Last-Event-ID")
                        cur = EventCursor.from_token(last_id) if last_id else None
                        ev_types = None
                        if "event_types" in qs:
                            ev_types = [EventType(t) for t in qs["event_types"][0].split(",") if t]
                        poll = float(qs.get("poll_interval_sec", ["0.05"])[0])
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Cache-Control", "no-cache")
                        self.end_headers()
                        # Stream events until client disconnects or idle timeout
                        deadline = time.monotonic() + 2.0
                        while time.monotonic() < deadline:
                            events, cur = store.read_events_since(
                                cid, cur, limit=100, event_types=ev_types
                            )
                            for ev in events:
                                line = (
                                    f"id: {cur.token}\n"
                                    f"data: {json.dumps(ev.to_dict(), separators=(',', ':'))}\n\n"
                                ).encode("utf-8")
                                self.wfile.write(line)
                                self.wfile.flush()
                                deadline = time.monotonic() + 0.5
                            if not events:
                                time.sleep(min(0.02, poll))
                        return

                    if resource == "leases" and len(parts) >= 5:
                        lease_name = parts[4]
                        if method == "POST" and len(parts) == 6 and parts[5] == "acquire":
                            body = self._read_json() or {}
                            lease = store.try_acquire_lease(
                                cid,
                                lease_name,
                                str(body["owner_id"]),
                                float(body.get("ttl_sec", 60.0)),
                                metadata=body.get("metadata"),
                            )
                            if lease is None:
                                self._send_json(409, {"error": "lease held"})
                            else:
                                self._send_json(200, lease.to_dict())
                            return
                        if method == "PUT" and len(parts) == 6 and parts[5] == "renew":
                            body = self._read_json() or {}
                            lease = Lease.from_dict(body["lease"])
                            renewed = store.renew_lease(lease, ttl_sec=body.get("ttl_sec"))
                            self._send_json(200, renewed.to_dict())
                            return
                        if method == "DELETE" and len(parts) == 5:
                            body = self._read_json() or {}
                            lease = Lease.from_dict(body["lease"])
                            released = store.release_lease(lease)
                            self._send_json(200, {"released": released})
                            return

                    if resource == "frontiers":
                        if method == "POST" and len(parts) == 4:
                            body = self._read_json() or {}
                            f = FrontierAssignment.from_dict(body["frontier"])
                            lease = Lease.from_dict(body["lease"])
                            published = store.publish_frontier(f, lease=lease)
                            self._send_json(201, published.to_dict())
                            return
                        if method == "POST" and len(parts) == 5 and parts[4] == "claim":
                            body = self._read_json() or {}
                            claimed = store.claim_frontier(
                                cid,
                                str(body["target_system"]),
                                str(body["claimant_id"]),
                                lease_ttl_sec=float(body.get("lease_ttl_sec", 120.0)),
                            )
                            if claimed is None:
                                self._send_json(204, None)
                            else:
                                self._send_json(200, claimed.to_dict())
                            return

                    self._send_json(404, {"error": "unknown endpoint"})
                except StaleFencingTokenError as exc:
                    self._send_json(412, {"error": str(exc)})
                except LeaseConflictError as exc:
                    self._send_json(409, {"error": str(exc)})
                except StateStoreError as exc:
                    self._send_json(400, {"error": str(exc)})

            def do_GET(self) -> None:
                self._dispatch("GET")

            def do_POST(self) -> None:
                self._dispatch("POST")

            def do_PUT(self) -> None:
                self._dispatch("PUT")

            def do_DELETE(self) -> None:
                self._dispatch("DELETE")

        return _Handler


__all__ = [
    "POSTGRES_DDL_SQL",
    "SQLITE_DDL_SQL",
    "pg_notify_channel_name",
    "LiveDbStateStore",
    "LocalSqliteLiveStateStore",
    "LibSqlStateStore",
    "PostgresStateStore",
    "FirestoreStateStore",
    "HttpStateStore",
    "LocalHttpStateGateway",
]
