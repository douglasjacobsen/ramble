# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Catalog/CAS experiment inventory store for lazy & ephemeral workspaces (ADR-06 / ADR-12).

Replaces per-experiment `experiments/<app>/<workload>/<exp>/ramble_app_inventory.json`
files and lockfiles in lazy/ephemeral workspaces with:
- Deduplicated content-addressed inventory JSON blobs in `<ws>/.ramble/cas/`
  (via `HybridArtifactRegistry`), and
- A single atomically-updated index at `<ws>/.ramble/inventory_index.json`.

Serialization matches Ramble v1's `ramble.util.json_util` formatting
(`indent=2, separators=(",", ": "), sort_keys=True`) so `experiment_hash`
remains 100% byte-identical between eager and lazy modes.

Hard ADR-15 rule: Python 3.10+ stdlib + Ramble pure-stdlib modules only.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from ramble.artifacts.cas import normalize_sha256_hex
from ramble.artifacts.registry import HybridArtifactRegistry
from ramble.ir.ids import generate_ulid
from ramble.state.models import format_utc_iso, utc_now

INVENTORY_INDEX_SCHEMA_VERSION = "2.0.0"
INVENTORY_INDEX_FILENAME = "inventory_index.json"
DEFAULT_INVENTORY_FILENAME = "ramble_app_inventory.json"

_LAZY_MODES = frozenset({"lazy", "ephemeral"})


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Atomically persist `payload` to `path` via temp file + `fsync` + `os.replace`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".tmp.{path.name}.{os.getpid()}.{generate_ulid()}"
    raw = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        view = memoryview(raw)
        written = 0
        while written < len(raw):
            n = os.write(fd, view[written:])
            if n <= 0:
                raise OSError(f"Short write persisting {path}")
            written += n
        os.fsync(fd)
    except Exception:
        os.close(fd)
        tmp.unlink(missing_ok=True)
        raise
    else:
        os.close(fd)

    try:
        os.replace(str(tmp), str(path))
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _serialize_inventory_bytes(inventory: Mapping[str, Any]) -> bytes:
    """Serialize inventory JSON identically to `json_util.dumps(..., sort_keys=True)`."""
    return json.dumps(inventory, indent=2, separators=(",", ": "), sort_keys=True).encode("utf-8")


def _cas_blob_path(cas_root: Path, sha256_hex: str) -> Path:
    digest = normalize_sha256_hex(sha256_hex)
    return cas_root / "sha256" / digest[:2] / digest[2:4] / digest


def is_lazy_inventory_workspace(
    workspace_root: Path | str,
    *,
    explicit_mode: str | None = None,
) -> bool:
    """Return True when `workspace_root` should store inventories in Catalog/CAS.

    Returns True if:
    1. `explicit_mode` is `"lazy"` or `"ephemeral"`, OR
    2. `<ws>/.ramble/inventory_index.json` exists, OR
    3. `<ws>/.ramble/ir/campaign.ir.json` declares `materialize` in `("lazy", "ephemeral")`.
    """
    if explicit_mode is not None:
        mode_val = explicit_mode.value if hasattr(explicit_mode, "value") else str(explicit_mode)
        if mode_val.strip().lower() in _LAZY_MODES:
            return True

    ws_root = Path(workspace_root).expanduser().resolve()
    ramble_dir = ws_root / ".ramble"
    if (ramble_dir / INVENTORY_INDEX_FILENAME).is_file():
        return True

    ir_path = ramble_dir / "ir" / "campaign.ir.json"
    if ir_path.is_file():
        try:
            doc = json.loads(ir_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return False
        if isinstance(doc, Mapping):
            mat = doc.get("materialize")
            if isinstance(mat, str) and mat.strip().lower() in _LAZY_MODES:
                return True

    return False


class CatalogCASInventoryStore:
    """Content-addressed experiment inventory store backed by `.ramble/cas/` and
    `.ramble/inventory_index.json` (zero per-experiment directories or lockfiles)."""

    def __init__(
        self,
        workspace_root: Path | str,
        *,
        cas_root: Path | str | None = None,
        artifact_registry: HybridArtifactRegistry | None = None,
        ramble_dir: Path | str | None = None,
    ) -> None:
        self._workspace_root = Path(workspace_root).expanduser().resolve()
        self._ramble_dir = (
            Path(ramble_dir).expanduser().resolve()
            if ramble_dir is not None
            else (self._workspace_root / ".ramble")
        )
        self._index_path = self._ramble_dir / INVENTORY_INDEX_FILENAME
        if artifact_registry is not None:
            self._cas_root = artifact_registry.cas.root
        elif cas_root is not None:
            self._cas_root = Path(cas_root).expanduser().resolve()
        else:
            self._cas_root = self._ramble_dir / "cas"
        self._registry: HybridArtifactRegistry | None = artifact_registry
        self._lock = threading.Lock()
        self._batch_depth: int = 0
        self._batch_index: dict[str, Any] | None = None
        self._batch_dirty: bool = False
        self._known_cas_digests: set[str] = set()

    @property
    def workspace_root(self) -> Path:
        return self._workspace_root

    @property
    def ramble_dir(self) -> Path:
        return self._ramble_dir

    @property
    def index_path(self) -> Path:
        return self._index_path

    @property
    def cas_root(self) -> Path:
        return self._cas_root

    @property
    def registry(self) -> HybridArtifactRegistry:
        """Lazily initialize `HybridArtifactRegistry` so read-only checks never mutate disk."""
        if self._registry is None:
            self._registry = HybridArtifactRegistry(self._cas_root)
        return self._registry

    def _load_index(self) -> dict[str, Any]:
        if self._batch_index is not None:
            return self._batch_index
        if not self._index_path.is_file():
            return {
                "schema_version": INVENTORY_INDEX_SCHEMA_VERSION,
                "experiments": {},
            }
        raw = json.loads(self._index_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return {
                "schema_version": INVENTORY_INDEX_SCHEMA_VERSION,
                "experiments": {},
            }
        exps = raw.get("experiments")
        if not isinstance(exps, dict):
            raw["experiments"] = {}
        return raw

    def _put_cas_dedup(self, raw_bytes: bytes) -> str:
        """Store `raw_bytes` in CAS while skipping redundant writes for existing blobs."""
        cas_digest = hashlib.sha256(raw_bytes).hexdigest()
        if cas_digest not in self._known_cas_digests:
            if not _cas_blob_path(self._cas_root, cas_digest).is_file():
                cas_digest, _, _ = self.registry.cas.put(raw_bytes)
            self._known_cas_digests.add(cas_digest)
        return cas_digest

    @contextmanager
    def batch(self) -> Iterator[CatalogCASInventoryStore]:
        """Buffer index updates in memory and atomically flush once on outermost exit.

        Reduces O(N^2) index rewrites to O(N) for large lazy workspaces (e.g. 8,960+
        experiments during `workspace bootstrap` / `workspace setup`). Supports nesting.
        """
        with self._lock:
            is_outer = self._batch_depth == 0
            if is_outer:
                self._batch_index = self._load_index()
                self._batch_dirty = False
            self._batch_depth += 1

        try:
            yield self
        except BaseException:
            with self._lock:
                self._batch_depth -= 1
                if self._batch_depth == 0:
                    self._batch_index = None
                    self._batch_dirty = False
            raise
        else:
            with self._lock:
                self._batch_depth -= 1
                if self._batch_depth == 0:
                    index_to_flush = self._batch_index
                    should_flush = self._batch_dirty
                    self._batch_index = None
                    self._batch_dirty = False
                    if should_flush and index_to_flush is not None:
                        _atomic_write_json(self._index_path, index_to_flush)

    def put_inventory(
        self,
        experiment_fqn: str,
        inventory: Mapping[str, Any],
        experiment_hash: str,
    ) -> str:
        """Store `inventory` in CAS and atomically update `.ramble/inventory_index.json`.

        When called inside `with store.batch():`, buffers the index update in memory
        and flushes once when the outermost batch context exits.
        Returns the 64-character lowercase SHA-256 `cas_digest`.
        """
        raw_bytes = _serialize_inventory_bytes(inventory)
        cas_digest = self._put_cas_dedup(raw_bytes)
        now_iso = format_utc_iso(utc_now())

        with self._lock:
            index = self._load_index()
            index["schema_version"] = INVENTORY_INDEX_SCHEMA_VERSION
            index["updated_at"] = now_iso
            experiments = index.setdefault("experiments", {})
            experiments[str(experiment_fqn)] = {
                "experiment_hash": str(experiment_hash),
                "cas_digest": cas_digest,
                "updated_at": now_iso,
            }
            if self._batch_depth > 0:
                self._batch_dirty = True
            else:
                _atomic_write_json(self._index_path, index)

        return cas_digest

    def put_many(
        self,
        entries: Sequence[tuple[str, Mapping[str, Any], str]],
    ) -> dict[str, str]:
        """Store multiple `(experiment_fqn, inventory, experiment_hash)` entries in one batch."""
        results: dict[str, str] = {}
        with self.batch():
            for experiment_fqn, inventory, experiment_hash in entries:
                results[str(experiment_fqn)] = self.put_inventory(
                    experiment_fqn, inventory, experiment_hash
                )
        return results

    def _locate_cas_blob(self, cas_digest: str) -> Path | None:
        digest = normalize_sha256_hex(cas_digest)
        candidates: list[Path] = [_cas_blob_path(self._cas_root, digest)]
        default_cas = self._ramble_dir / "cas"
        if default_cas != self._cas_root:
            candidates.append(_cas_blob_path(default_cas, digest))
        for path in candidates:
            if path.is_file():
                return path
        return None

    def get_entry(self, experiment_fqn: str) -> dict[str, str] | None:
        """Return index metadata `{experiment_hash, cas_digest, updated_at}` or `None`."""
        index = self._load_index()
        entry = index["experiments"].get(experiment_fqn)
        if not isinstance(entry, Mapping):
            return None
        return {str(k): str(v) for k, v in entry.items()}

    def list_entries(self) -> dict[str, dict[str, str]]:
        """Return a copy of all `{experiment_fqn: {experiment_hash, cas_digest, updated_at}}`."""
        index = self._load_index()
        out: dict[str, dict[str, str]] = {}
        for fqn, entry in sorted(index["experiments"].items()):
            if isinstance(entry, Mapping):
                out[str(fqn)] = {str(k): str(v) for k, v in entry.items()}
        return out

    def get_inventory(self, experiment_fqn: str) -> tuple[dict[str, Any] | None, str | None]:
        """Load `(inventory_dict, cas_digest)` from CAS for `experiment_fqn`, or `(None, None)`."""
        entry = self.get_entry(experiment_fqn)
        if entry is None or "cas_digest" not in entry:
            return None, None
        digest = normalize_sha256_hex(entry["cas_digest"])
        blob_path = self._locate_cas_blob(digest)
        if blob_path is None:
            return None, None
        raw = blob_path.read_bytes()
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            return None, None
        return data, digest

    def hydrate_inventory_file(
        self,
        experiment_fqn: str,
        dest_dir: Path | str,
        filename: str = DEFAULT_INVENTORY_FILENAME,
        *,
        verify_hash: bool = False,
    ) -> Path | None:
        """Materialize `ramble_app_inventory.json` for `experiment_fqn` into `dest_dir`.

        Returns the hydrated file `Path`, or `None` if no inventory entry exists
        (or if the CAS blob is missing and `verify_hash=False`).
        Raises `FileNotFoundError` / `ValueError` when `verify_hash=True` and the
        CAS blob is missing or fails SHA-256 verification.
        """
        entry = self.get_entry(experiment_fqn)
        if entry is None or "cas_digest" not in entry:
            return None

        digest = normalize_sha256_hex(entry["cas_digest"])
        blob_path = self._locate_cas_blob(digest)
        if blob_path is None:
            if verify_hash:
                raise FileNotFoundError(
                    f"Inventory CAS blob missing for {experiment_fqn!r}: {digest}"
                )
            return None

        raw_bytes = blob_path.read_bytes()
        if verify_hash:
            actual_sha = hashlib.sha256(raw_bytes).hexdigest()
            if actual_sha != digest:
                raise ValueError(
                    f"Inventory CAS SHA-256 verification failed for {experiment_fqn!r}: "
                    f"expected {digest}, got {actual_sha}"
                )

        target_dir = Path(dest_dir).expanduser().resolve()
        target_dir.mkdir(parents=True, exist_ok=True)
        dest_path = target_dir / filename
        dest_path.write_bytes(raw_bytes)
        return dest_path


__all__ = [
    "INVENTORY_INDEX_SCHEMA_VERSION",
    "INVENTORY_INDEX_FILENAME",
    "DEFAULT_INVENTORY_FILENAME",
    "is_lazy_inventory_workspace",
    "CatalogCASInventoryStore",
]
