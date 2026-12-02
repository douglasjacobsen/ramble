# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Ramble 2.0 URI-pluggable StateStore (`ramble.state` / `statekit`, RFC 002).

Hard ADR-15 rule: importing `ramble.state` requires Python 3.10+ stdlib only.
Optional cloud/DB SDKs are imported lazily only when their real network transports are used.
"""

from __future__ import annotations

from ramble.state.cloud_object import (
    AzureBlobObjectTransport,
    AzureBlobStateStore,
    CreateOnly,
    GcsObjectTransport,
    GcsStateStore,
    InMemoryObjectTransport,
    MatchVersion,
    ObjectStateStore,
    ObjectStorageTransport,
    PreconditionFailedError,
    S3ObjectTransport,
    S3StateStore,
    Unconditional,
    WriteCondition,
)
from ramble.state.factory import (
    BUILTIN_STATE_STORE_SCHEMES,
    STATE_STORE_ENTRY_POINT_GROUP,
    open_state_store,
)
from ramble.state.file_store import INLINE_EVENT_MAX_BYTES, FileStateStore
from ramble.state.fold import fold_campaign_snapshot, sort_events_causally
from ramble.state.models import (
    CRITICAL_FSYNC_EVENT_TYPES,
    RECOVERABLE_ATTEMPT_STATUSES,
    SCHEMA_VERSION,
    TERMINAL_RUN_STATUSES,
    AttemptSnapshot,
    CampaignMode,
    CampaignSnapshot,
    DispatchMode,
    EventCursor,
    EventType,
    FaultClass,
    FrontierAssignment,
    FrontierStatus,
    Lease,
    MaterializationMode,
    RunSnapshot,
    RunStatus,
    StateEvent,
    decode_cursor_token,
    encode_cursor_token,
    format_utc_iso,
    generate_ulid,
    generate_uuidv7,
    parse_utc_iso,
    utc_now,
)
from ramble.state.protocol import (
    CursorExpiredError,
    FrontierAlreadyClaimedError,
    LeaseConflictError,
    StaleFencingTokenError,
    StateStore,
    StateStoreBase,
    StateStoreCapabilities,
    StateStoreError,
    TransientStateStoreError,
)
from ramble.state.remote_db import (
    POSTGRES_DDL_SQL,
    SQLITE_DDL_SQL,
    FirestoreStateStore,
    HttpStateStore,
    LibSqlStateStore,
    LiveDbStateStore,
    LocalHttpStateGateway,
    LocalSqliteLiveStateStore,
    PostgresStateStore,
    pg_notify_channel_name,
)

__all__ = [
    # Models & enums
    "SCHEMA_VERSION",
    "RunStatus",
    "FaultClass",
    "CampaignMode",
    "DispatchMode",
    "MaterializationMode",
    "TERMINAL_RUN_STATUSES",
    "RECOVERABLE_ATTEMPT_STATUSES",
    "CRITICAL_FSYNC_EVENT_TYPES",
    "EventType",
    "FrontierStatus",
    "StateEvent",
    "EventCursor",
    "Lease",
    "FrontierAssignment",
    "AttemptSnapshot",
    "RunSnapshot",
    "CampaignSnapshot",
    "utc_now",
    "format_utc_iso",
    "parse_utc_iso",
    "encode_cursor_token",
    "decode_cursor_token",
    "generate_ulid",
    "generate_uuidv7",
    # Protocol & exceptions
    "StateStoreError",
    "TransientStateStoreError",
    "LeaseConflictError",
    "StaleFencingTokenError",
    "FrontierAlreadyClaimedError",
    "CursorExpiredError",
    "StateStoreCapabilities",
    "StateStore",
    "StateStoreBase",
    # Folding
    "sort_events_causally",
    "fold_campaign_snapshot",
    # Tier 1
    "INLINE_EVENT_MAX_BYTES",
    "FileStateStore",
    # Tier 2
    "PreconditionFailedError",
    "CreateOnly",
    "MatchVersion",
    "Unconditional",
    "WriteCondition",
    "ObjectStorageTransport",
    "InMemoryObjectTransport",
    "GcsObjectTransport",
    "S3ObjectTransport",
    "AzureBlobObjectTransport",
    "ObjectStateStore",
    "GcsStateStore",
    "S3StateStore",
    "AzureBlobStateStore",
    # Tier 3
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
    # Factory
    "STATE_STORE_ENTRY_POINT_GROUP",
    "BUILTIN_STATE_STORE_SCHEMES",
    "open_state_store",
]
