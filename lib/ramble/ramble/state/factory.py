# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""URI resolution and factory (`open_state_store`) for `ramble.state` (`statekit`).

Resolves schemes via `importlib.metadata.entry_points(group="ramble.state_stores")`
with built-in fallback across Tiers 1, 2, and 3 (RFC 002 Section 2.2).
"""

from __future__ import annotations

import importlib.metadata
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from ramble.state.cloud_object import AzureBlobStateStore, GcsStateStore, S3StateStore
from ramble.state.file_store import FileStateStore
from ramble.state.protocol import StateStore, StateStoreError
from ramble.state.remote_db import (
    FirestoreStateStore,
    HttpStateStore,
    LibSqlStateStore,
    LocalSqliteLiveStateStore,
    PostgresStateStore,
)

STATE_STORE_ENTRY_POINT_GROUP = "ramble.state_stores"

BUILTIN_STATE_STORE_SCHEMES: dict[str, type[Any]] = {
    "": FileStateStore,
    "file": FileStateStore,
    "gs": GcsStateStore,
    "s3": S3StateStore,
    "az": AzureBlobStateStore,
    "abfs": AzureBlobStateStore,
    "postgres": PostgresStateStore,
    "postgresql": PostgresStateStore,
    "firestore": FirestoreStateStore,
    "libsql": LibSqlStateStore,
    "sqlite": LocalSqliteLiveStateStore,
    "memory": LocalSqliteLiveStateStore,
    "http": HttpStateStore,
    "https": HttpStateStore,
}


def _discover_entry_point_store(scheme: str) -> type[Any] | None:
    try:
        eps = importlib.metadata.entry_points(group=STATE_STORE_ENTRY_POINT_GROUP)
    except Exception:
        return None
    for ep in eps:
        if ep.name == scheme:
            return ep.load()
    return None


def open_state_store(uri: str | Path, **options: Any) -> StateStore:
    """Open a `StateStore` backend by URI scheme (`file://`, `gs://`, `s3://`, etc.)."""
    if isinstance(uri, Path):
        return FileStateStore(uri, **options)

    uri_str = str(uri).strip()
    if not uri_str:
        raise StateStoreError("StateStore URI must be non-empty")

    parsed = urlparse(uri_str)
    scheme = parsed.scheme.lower()
    # Treat single-letter drive prefix or bare relative/absolute paths as file://
    if len(scheme) == 1 and uri_str[1:2] == ":":
        scheme = "file"

    ep_cls = _discover_entry_point_store(scheme or "file")
    if ep_cls is not None:
        return ep_cls(uri_str, **options)

    store_cls = BUILTIN_STATE_STORE_SCHEMES.get(scheme)
    if store_cls is None:
        raise StateStoreError(
            f"Unsupported StateStore URI scheme {scheme!r} in {uri_str!r}. "
            f"Known schemes: {sorted(k for k in BUILTIN_STATE_STORE_SCHEMES if k)}"
        )
    return store_cls(uri_str, **options)


__all__ = [
    "STATE_STORE_ENTRY_POINT_GROUP",
    "BUILTIN_STATE_STORE_SCHEMES",
    "open_state_store",
]
