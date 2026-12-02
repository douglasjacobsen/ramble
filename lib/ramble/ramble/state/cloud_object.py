# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Tier 2 Shared Cloud Object Store StateStore (`gs://`, `s3://`, `az://`, `abfs://`).

Implements RFC 002 Section 3.2:
- Pluggable `ObjectStorageTransport` with atomic conditional writes (`CreateOnly`, `MatchVersion`)
  and authoritative server timestamps.
- Faithful thread-safe `InMemoryObjectTransport` for offline/unit testing (including optional
  legacy S3 create-only mode without `If-Match`).
- Conditional-write leases with strictly monotonic fencing tokens.
- Split-brain prevention AND stale-squatter recovery on `publish_frontier()`.
- Gzipped micro-batched JSONL event objects with immediate flush on lifecycle transitions.
- Optional real GCS / S3 / Azure transport adapters (lazy-imported per ADR-15).
"""

from __future__ import annotations

import gzip
import json
import re
import threading
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Protocol, runtime_checkable
from urllib.parse import urlparse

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
    TransientStateStoreError,
)

_LEGACY_EPOCH_RE = re.compile(r"epoch_(\d{10})\.json$")
_FRONTIER_KEY_RE = re.compile(r"seq_(\d{8})\.json$")
_SAFE_KEY_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_key_part(value: str) -> str:
    cleaned = _SAFE_KEY_RE.sub("_", value.strip())
    return cleaned[:160] if cleaned else "unnamed"


class PreconditionFailedError(StateStoreError):
    """Raised by ObjectStorageTransport on HTTP 412 Precondition Failed / 409 conflict."""


@dataclass(frozen=True, slots=True)
class CreateOnly:
    """Conditional write requiring object absence (`ifGenerationMatch=0` / `If-None-Match: *`)."""


@dataclass(frozen=True, slots=True)
class MatchVersion:
    """Conditional write requiring current object version/ETag matches `version`."""

    version: str


@dataclass(frozen=True, slots=True)
class Unconditional:
    """Unconditional overwrite (only used for immutable/idempotent objects)."""


WriteCondition = CreateOnly | MatchVersion | Unconditional


@runtime_checkable
class ObjectStorageTransport(Protocol):
    """Minimal conditional-write object storage transport abstraction."""

    @property
    def supports_match_version(self) -> bool:
        """Return True if transport supports conditional MatchVersion (ETag/generation)."""
        ...

    def server_time(self) -> datetime:
        """Return authoritative UTC timestamp from object storage server."""
        ...

    def get_with_meta(self, key: str) -> tuple[bytes, str, datetime] | None:
        """Return `(content_bytes, etag_or_generation, server_now)` or None if 404."""
        ...

    def put_conditional(
        self,
        key: str,
        data: bytes,
        *,
        condition: WriteCondition,
        content_type: str = "application/octet-stream",
    ) -> str:
        """Atomically write `data` to `key` if `condition` holds; return new version token.

        Raises `PreconditionFailedError` on condition failure.
        """
        ...

    def list_keys(self, prefix: str, *, start_after: str | None = None) -> list[str]:
        """Return lexicographically sorted keys under `prefix` strictly after `start_after`."""
        ...

    def delete(self, key: str) -> bool:
        """Delete object at `key`; return True if deleted."""
        ...


@dataclass
class _StoredObject:
    data: bytes
    version: str
    updated_at: datetime


class InMemoryObjectTransport:
    """Faithful thread-safe conditional-write fake transport for GCS/S3/Azure tests."""

    def __init__(
        self,
        *,
        clock: Callable[[], datetime] | None = None,
        supports_match_version: bool = True,
    ) -> None:
        self._lock = threading.RLock()
        self._objects: dict[str, _StoredObject] = {}
        self._gen_counter = 0
        self._clock: Callable[[], datetime] = clock or utc_now
        self._supports_match_version = supports_match_version

    @property
    def supports_match_version(self) -> bool:
        return self._supports_match_version

    def server_time(self) -> datetime:
        return self._clock()

    def get_with_meta(self, key: str) -> tuple[bytes, str, datetime] | None:
        with self._lock:
            now = self._clock()
            obj = self._objects.get(key)
            if obj is None:
                return None
            return obj.data, obj.version, now

    def put_conditional(
        self,
        key: str,
        data: bytes,
        *,
        condition: WriteCondition,
        content_type: str = "application/octet-stream",
    ) -> str:
        del content_type
        with self._lock:
            existing = self._objects.get(key)
            if isinstance(condition, CreateOnly):
                if existing is not None:
                    raise PreconditionFailedError(f"Object already exists: {key}")
            elif isinstance(condition, MatchVersion):
                if not self._supports_match_version:
                    raise PreconditionFailedError(
                        "Transport does not support MatchVersion (legacy S3 mode)"
                    )
                if existing is None or existing.version != condition.version:
                    raise PreconditionFailedError(
                        f"Version mismatch for {key}: expected {condition.version!r}, "
                        f"got {existing.version if existing else None!r}"
                    )
            self._gen_counter += 1
            ver = f"gen-{self._gen_counter}"
            self._objects[key] = _StoredObject(
                data=bytes(data), version=ver, updated_at=self._clock()
            )
            return ver

    def list_keys(self, prefix: str, *, start_after: str | None = None) -> list[str]:
        with self._lock:
            keys = sorted(k for k in self._objects if k.startswith(prefix))
            if start_after is not None:
                keys = [k for k in keys if k > start_after]
            return keys

    def delete(self, key: str) -> bool:
        with self._lock:
            return self._objects.pop(key, None) is not None


class GcsObjectTransport:
    """Real Google Cloud Storage transport using `if_generation_match` (lazy SDK import)."""

    def __init__(self, bucket_name: str, client: Any | None = None) -> None:
        self._bucket_name = bucket_name
        if client is None:
            try:
                from google.cloud import storage  # type: ignore[import-not-found]
            except ImportError as exc:
                raise StateStoreError(
                    "GcsStateStore requires `google-cloud-storage` (install ramble[cloud])"
                ) from exc
            client = storage.Client()
        self._client = client
        self._bucket = client.bucket(bucket_name)

    @property
    def supports_match_version(self) -> bool:
        return True

    def server_time(self) -> datetime:
        return utc_now()

    def get_with_meta(self, key: str) -> tuple[bytes, str, datetime] | None:
        blob = self._bucket.blob(key)
        try:
            data = blob.download_as_bytes()
        except Exception as exc:
            if type(exc).__name__ == "NotFound" or getattr(exc, "code", None) == 404:
                return None
            raise TransientStateStoreError(f"GCS GET failed for {key}: {exc}") from exc
        gen = str(blob.generation) if blob.generation is not None else "0"
        return data, gen, utc_now()

    def put_conditional(
        self,
        key: str,
        data: bytes,
        *,
        condition: WriteCondition,
        content_type: str = "application/octet-stream",
    ) -> str:
        blob = self._bucket.blob(key)
        kwargs: dict[str, Any] = {"content_type": content_type}
        if isinstance(condition, CreateOnly):
            kwargs["if_generation_match"] = 0
        elif isinstance(condition, MatchVersion):
            kwargs["if_generation_match"] = int(condition.version)
        try:
            blob.upload_from_string(data, **kwargs)
        except Exception as exc:
            code = getattr(exc, "code", None)
            if code in (409, 412) or type(exc).__name__ == "PreconditionFailed":
                raise PreconditionFailedError(f"GCS precondition failed on {key}") from exc
            raise TransientStateStoreError(f"GCS PUT failed for {key}: {exc}") from exc
        return str(blob.generation) if blob.generation is not None else "1"

    def list_keys(self, prefix: str, *, start_after: str | None = None) -> list[str]:
        kwargs: dict[str, Any] = {"prefix": prefix}
        if start_after is not None:
            kwargs["start_offset"] = start_after
        keys = sorted(b.name for b in self._client.list_blobs(self._bucket_name, **kwargs))
        if start_after is not None:
            keys = [k for k in keys if k > start_after]
        return keys

    def delete(self, key: str) -> bool:
        blob = self._bucket.blob(key)
        try:
            blob.delete()
            return True
        except Exception as exc:
            if type(exc).__name__ == "NotFound" or getattr(exc, "code", None) == 404:
                return False
            raise TransientStateStoreError(f"GCS DELETE failed for {key}: {exc}") from exc


class S3ObjectTransport:
    """Real Amazon S3 transport using `IfNoneMatch` / `IfMatch` (lazy `boto3` import)."""

    def __init__(
        self,
        bucket_name: str,
        client: Any | None = None,
        *,
        supports_match_version: bool = True,
    ) -> None:
        self._bucket_name = bucket_name
        self._supports_match_version = supports_match_version
        if client is None:
            try:
                import boto3  # type: ignore[import-not-found]
            except ImportError as exc:
                raise StateStoreError(
                    "S3StateStore requires `boto3` (install ramble[cloud])"
                ) from exc
            client = boto3.client("s3")
        self._client = client

    @property
    def supports_match_version(self) -> bool:
        return self._supports_match_version

    def server_time(self) -> datetime:
        return utc_now()

    def get_with_meta(self, key: str) -> tuple[bytes, str, datetime] | None:
        try:
            resp = self._client.get_object(Bucket=self._bucket_name, Key=key)
        except Exception as exc:
            err = getattr(exc, "response", {}).get("Error", {}).get("Code", "")
            if err in ("NoSuchKey", "404", "NotFound"):
                return None
            raise TransientStateStoreError(f"S3 GET failed for {key}: {exc}") from exc
        data = resp["Body"].read()
        etag = str(resp.get("ETag", "")).strip('"')
        return data, etag, utc_now()

    def put_conditional(
        self,
        key: str,
        data: bytes,
        *,
        condition: WriteCondition,
        content_type: str = "application/octet-stream",
    ) -> str:
        kwargs: dict[str, Any] = {
            "Bucket": self._bucket_name,
            "Key": key,
            "Body": data,
            "ContentType": content_type,
        }
        if isinstance(condition, CreateOnly):
            kwargs["IfNoneMatch"] = "*"
        elif isinstance(condition, MatchVersion):
            kwargs["IfMatch"] = condition.version
        try:
            resp = self._client.put_object(**kwargs)
        except Exception as exc:
            status = getattr(exc, "response", {}).get("ResponseMetadata", {}).get("HTTPStatusCode")
            err = getattr(exc, "response", {}).get("Error", {}).get("Code", "")
            if status in (409, 412) or err in ("PreconditionFailed", "ConditionalRequestConflict"):
                raise PreconditionFailedError(f"S3 precondition failed on {key}") from exc
            raise TransientStateStoreError(f"S3 PUT failed for {key}: {exc}") from exc
        return str(resp.get("ETag", "")).strip('"')

    def list_keys(self, prefix: str, *, start_after: str | None = None) -> list[str]:
        kwargs: dict[str, Any] = {"Bucket": self._bucket_name, "Prefix": prefix}
        if start_after is not None:
            kwargs["StartAfter"] = start_after
        keys: list[str] = []
        while True:
            resp = self._client.list_objects_v2(**kwargs)
            keys.extend(str(item["Key"]) for item in resp.get("Contents", []))
            if not resp.get("IsTruncated"):
                break
            kwargs["ContinuationToken"] = resp["NextContinuationToken"]
        return sorted(keys)

    def delete(self, key: str) -> bool:
        self._client.delete_object(Bucket=self._bucket_name, Key=key)
        return True


class AzureBlobObjectTransport:
    """Real Azure Blob Storage transport using `If-None-Match` / `If-Match` (lazy SDK import)."""

    def __init__(self, container_name: str, container_client: Any | None = None) -> None:
        self._container_name = container_name
        if container_client is None:
            raise StateStoreError(
                "AzureBlobStateStore requires `container_client` or "
                "`azure-storage-blob` connection configuration (install ramble[cloud])"
            )
        self._container = container_client

    @property
    def supports_match_version(self) -> bool:
        return True

    def server_time(self) -> datetime:
        return utc_now()

    def get_with_meta(self, key: str) -> tuple[bytes, str, datetime] | None:
        blob = self._container.get_blob_client(key)
        try:
            downloader = blob.download_blob()
            data = downloader.readall()
            props = downloader.properties
            etag = str(getattr(props, "etag", "")).strip('"')
            return data, etag, utc_now()
        except Exception as exc:
            if (
                getattr(exc, "status_code", None) == 404
                or type(exc).__name__ == "ResourceNotFoundError"
            ):
                return None
            raise TransientStateStoreError(f"Azure GET failed for {key}: {exc}") from exc

    def put_conditional(
        self,
        key: str,
        data: bytes,
        *,
        condition: WriteCondition,
        content_type: str = "application/octet-stream",
    ) -> str:
        del content_type
        blob = self._container.get_blob_client(key)
        kwargs: dict[str, Any] = {"overwrite": True}
        if isinstance(condition, CreateOnly):
            kwargs["overwrite"] = False
        elif isinstance(condition, MatchVersion):
            kwargs["etag"] = condition.version
        try:
            resp = blob.upload_blob(data, **kwargs)
        except Exception as exc:
            if getattr(exc, "status_code", None) in (409, 412):
                raise PreconditionFailedError(f"Azure precondition failed on {key}") from exc
            raise TransientStateStoreError(f"Azure PUT failed for {key}: {exc}") from exc
        return str(resp.get("etag", "")).strip('"') if isinstance(resp, dict) else "1"

    def list_keys(self, prefix: str, *, start_after: str | None = None) -> list[str]:
        keys = sorted(b.name for b in self._container.list_blobs(name_starts_with=prefix))
        if start_after is not None:
            keys = [k for k in keys if k > start_after]
        return keys

    def delete(self, key: str) -> bool:
        blob = self._container.get_blob_client(key)
        try:
            blob.delete_blob()
            return True
        except Exception as exc:
            if getattr(exc, "status_code", None) == 404:
                return False
            raise TransientStateStoreError(f"Azure DELETE failed for {key}: {exc}") from exc


class ObjectStateStore(StateStoreBase):
    """Tier 2 conditional-write Cloud Object Store StateStore (`gs://`, `s3://`, `az://`)."""

    def __init__(
        self,
        uri: str,
        *,
        transport: ObjectStorageTransport,
        scheme: str | None = None,
        clock_skew_margin_sec: float = 5.0,
        batch_max_events: int = 256,
        auto_flush: bool = True,
    ) -> None:
        parsed = urlparse(uri)
        self._uri = uri
        self._scheme = scheme or parsed.scheme or "gs"
        self._prefix = parsed.path.strip("/")
        self._transport = transport
        self._clock_skew_margin_sec = float(clock_skew_margin_sec)
        self._batch_max_events = max(1, int(batch_max_events))
        self._auto_flush = auto_flush
        self._pending_batches: dict[tuple[str, str], list[StateEvent]] = {}
        self._lock = threading.RLock()

    @property
    def uri(self) -> str:
        return self._uri

    @property
    def transport(self) -> ObjectStorageTransport:
        return self._transport

    def capabilities(self) -> StateStoreCapabilities:
        return StateStoreCapabilities(
            tier=2,
            scheme=self._scheme,
            supports_push_subscribe=False,
            supports_global_sequence=False,
            supports_multi_node_writers=True,
            max_inline_payload_bytes=65536,
        )

    # ------------------------------------------------------------------
    # Key layout helpers (RFC 002 Section 3.2)
    # ------------------------------------------------------------------

    def _key(self, *parts: str) -> str:
        clean = [p.strip("/") for p in parts if p and p.strip("/")]
        if self._prefix:
            return "/".join([self._prefix, *clean])
        return "/".join(clean)

    def _campaign_prefix(self, campaign_id: str) -> str:
        return self._key("campaigns", _safe_key_part(campaign_id))

    def _lease_key(self, campaign_id: str, lease_name: str) -> str:
        return f"{self._campaign_prefix(campaign_id)}/leases/{_safe_key_part(lease_name)}.json"

    def _legacy_lease_prefix(self, campaign_id: str, lease_name: str) -> str:
        return f"{self._campaign_prefix(campaign_id)}/leases/{_safe_key_part(lease_name)}/"

    def _events_prefix(self, campaign_id: str, role: str | None = None) -> str:
        base = f"{self._campaign_prefix(campaign_id)}/events/"
        return f"{base}{role}/" if role else base

    def _frontier_key(self, campaign_id: str, frontier_seq: int) -> str:
        return f"{self._campaign_prefix(campaign_id)}/frontiers/seq_{frontier_seq:08d}.json"

    def _frontier_claim_key(self, campaign_id: str, frontier_id: str) -> str:
        return (
            f"{self._campaign_prefix(campaign_id)}/frontiers/claims/"
            f"{_safe_key_part(frontier_id)}.json"
        )

    # ------------------------------------------------------------------
    # Lease inspection & conditional-write lease algorithm
    # ------------------------------------------------------------------

    def _current_lease_doc(
        self, campaign_id: str, lease_name: str
    ) -> tuple[dict[str, Any] | None, str | None, datetime]:
        if self._transport.supports_match_version:
            res = self._transport.get_with_meta(self._lease_key(campaign_id, lease_name))
            if res is None:
                return None, None, self._transport.server_time()
            raw, ver, server_now = res
            return json.loads(raw.decode("utf-8")), ver, server_now

        # Legacy S3 fallback (no If-Match): scan epoch_<N>.json files
        prefix = self._legacy_lease_prefix(campaign_id, lease_name)
        keys = self._transport.list_keys(prefix)
        max_epoch = 0
        max_key: str | None = None
        for k in keys:
            m = _LEGACY_EPOCH_RE.search(k)
            if m:
                ep = int(m.group(1))
                if ep > max_epoch:
                    max_epoch = ep
                    max_key = k
        if max_key is None:
            return None, None, self._transport.server_time()
        res = self._transport.get_with_meta(max_key)
        if res is None:
            return None, None, self._transport.server_time()
        raw, ver, server_now = res
        return json.loads(raw.decode("utf-8")), max_key, server_now

    def _highest_controller_token(self, campaign_id: str) -> int:
        doc, _, _ = self._current_lease_doc(campaign_id, "controller")
        return int(doc["fencing_token"]) if doc is not None else 0

    def try_acquire_lease(
        self,
        campaign_id: str,
        lease_name: str,
        owner_id: str,
        ttl_sec: float = 60.0,
        *,
        metadata: Mapping[str, str] | None = None,
    ) -> Lease | None:
        doc, ver, server_now = self._current_lease_doc(campaign_id, lease_name)
        meta = {str(k): str(v) for k, v in (metadata or {}).items()}

        if doc is None:
            next_token = 1
            condition: WriteCondition = CreateOnly()
        else:
            expires_at = parse_utc_iso(doc["expires_at"])
            is_released = bool(doc.get("released", False))
            if not is_released and server_now < expires_at + timedelta(
                seconds=self._clock_skew_margin_sec
            ):
                return None
            next_token = int(doc["fencing_token"]) + 1
            condition = (
                MatchVersion(ver)
                if (self._transport.supports_match_version and ver is not None)
                else CreateOnly()
            )

        expires_at = server_now + timedelta(seconds=float(ttl_sec))
        new_doc = {
            "campaign_id": campaign_id,
            "lease_name": lease_name,
            "owner_id": owner_id,
            "fencing_token": next_token,
            "acquired_at": format_utc_iso(server_now),
            "expires_at": format_utc_iso(expires_at),
            "ttl_sec": float(ttl_sec),
            "released": False,
            "metadata": meta,
        }
        legacy_prefix = self._legacy_lease_prefix(campaign_id, lease_name)
        target_key = (
            self._lease_key(campaign_id, lease_name)
            if self._transport.supports_match_version
            else f"{legacy_prefix}epoch_{next_token:010d}.json"
        )
        try:
            new_ver = self._transport.put_conditional(
                target_key,
                json.dumps(new_doc, separators=(",", ":"), sort_keys=True).encode("utf-8"),
                condition=condition,
                content_type="application/json",
            )
        except PreconditionFailedError:
            return None

        return Lease(
            campaign_id=campaign_id,
            lease_name=lease_name,
            owner_id=owner_id,
            fencing_token=next_token,
            acquired_at=server_now,
            expires_at=expires_at,
            ttl_sec=float(ttl_sec),
            backend_etag_or_gen=new_ver if self._transport.supports_match_version else target_key,
            metadata=meta,
        )

    def renew_lease(self, lease: Lease, ttl_sec: float | None = None) -> Lease:
        doc, ver, server_now = self._current_lease_doc(lease.campaign_id, lease.lease_name)
        if doc is None:
            raise LeaseConflictError(f"Lease {lease.lease_name!r} does not exist")
        cur_token = int(doc["fencing_token"])
        if cur_token > lease.fencing_token:
            raise StaleFencingTokenError(
                f"Lease {lease.lease_name!r} superseded: {lease.fencing_token} < {cur_token}"
            )
        if doc.get("owner_id") != lease.owner_id or bool(doc.get("released", False)):
            raise LeaseConflictError(f"Lease {lease.lease_name!r} lost or released")

        new_ttl = float(ttl_sec) if ttl_sec is not None else float(lease.ttl_sec)
        new_expires = server_now + timedelta(seconds=new_ttl)
        if not self._transport.supports_match_version:
            # Legacy create-only mode: renew advances epoch via CreateOnly for monotonicity
            next_token = cur_token + 1
            new_doc = dict(doc)
            new_doc["fencing_token"] = next_token
            new_doc["expires_at"] = format_utc_iso(new_expires)
            new_doc["ttl_sec"] = new_ttl
            target_key = (
                f"{self._legacy_lease_prefix(lease.campaign_id, lease.lease_name)}"
                f"epoch_{next_token:010d}.json"
            )
            try:
                self._transport.put_conditional(
                    target_key,
                    json.dumps(new_doc, separators=(",", ":"), sort_keys=True).encode("utf-8"),
                    condition=CreateOnly(),
                    content_type="application/json",
                )
            except PreconditionFailedError as exc:
                raise StaleFencingTokenError("Lease superseded during legacy renew") from exc
            return Lease(
                campaign_id=lease.campaign_id,
                lease_name=lease.lease_name,
                owner_id=lease.owner_id,
                fencing_token=next_token,
                acquired_at=lease.acquired_at,
                expires_at=new_expires,
                ttl_sec=new_ttl,
                backend_etag_or_gen=target_key,
                metadata=dict(lease.metadata),
            )

        if lease.backend_etag_or_gen is not None and ver != lease.backend_etag_or_gen:
            raise LeaseConflictError(
                f"Lease ETag/generation mismatch: "
                f"expected {lease.backend_etag_or_gen!r}, got {ver!r}"
            )
        new_doc = dict(doc)
        new_doc["expires_at"] = format_utc_iso(new_expires)
        new_doc["ttl_sec"] = new_ttl
        try:
            new_ver = self._transport.put_conditional(
                self._lease_key(lease.campaign_id, lease.lease_name),
                json.dumps(new_doc, separators=(",", ":"), sort_keys=True).encode("utf-8"),
                condition=MatchVersion(ver or ""),
                content_type="application/json",
            )
        except PreconditionFailedError as exc:
            raise LeaseConflictError("Concurrent lease modification during renew") from exc

        return Lease(
            campaign_id=lease.campaign_id,
            lease_name=lease.lease_name,
            owner_id=lease.owner_id,
            fencing_token=lease.fencing_token,
            acquired_at=lease.acquired_at,
            expires_at=new_expires,
            ttl_sec=new_ttl,
            backend_etag_or_gen=new_ver,
            metadata=dict(lease.metadata),
        )

    def release_lease(self, lease: Lease) -> bool:
        doc, ver, server_now = self._current_lease_doc(lease.campaign_id, lease.lease_name)
        if doc is None:
            return False
        if (
            int(doc["fencing_token"]) != lease.fencing_token
            or doc.get("owner_id") != lease.owner_id
            or bool(doc.get("released", False))
        ):
            return False

        if not self._transport.supports_match_version:
            next_token = lease.fencing_token + 1
            rel_doc = dict(doc)
            rel_doc["fencing_token"] = next_token
            rel_doc["released"] = True
            rel_doc["expires_at"] = format_utc_iso(server_now)
            target_key = (
                f"{self._legacy_lease_prefix(lease.campaign_id, lease.lease_name)}"
                f"epoch_{next_token:010d}.json"
            )
            try:
                self._transport.put_conditional(
                    target_key,
                    json.dumps(rel_doc, separators=(",", ":"), sort_keys=True).encode("utf-8"),
                    condition=CreateOnly(),
                    content_type="application/json",
                )
                return True
            except PreconditionFailedError:
                return False

        rel_doc = dict(doc)
        rel_doc["released"] = True
        rel_doc["expires_at"] = format_utc_iso(server_now)
        try:
            self._transport.put_conditional(
                self._lease_key(lease.campaign_id, lease.lease_name),
                json.dumps(rel_doc, separators=(",", ":"), sort_keys=True).encode("utf-8"),
                condition=MatchVersion(ver or ""),
                content_type="application/json",
            )
            return True
        except PreconditionFailedError:
            return False

    # ------------------------------------------------------------------
    # Events: Micro-batched gzipped JSONL & Read
    # ------------------------------------------------------------------

    def _producer_role(self, event: StateEvent) -> str:
        if event.producer_id.startswith("ctrl:"):
            return "controller"
        if event.producer_id.startswith("relay:"):
            return "relay"
        if "sidecar" in event.producer_id:
            return "sidecar"
        return "worker"

    def _flush_batch(self, campaign_id: str, role: str, events: Sequence[StateEvent]) -> None:
        if not events:
            return
        prod = _safe_key_part(events[0].producer_id)
        key = f"{self._events_prefix(campaign_id, role)}{generate_ulid()}_{prod}.jsonl.gz"
        lines = "".join(
            json.dumps(ev.to_dict(), separators=(",", ":"), sort_keys=True) + "\n" for ev in events
        ).encode("utf-8")
        gz_bytes = gzip.compress(lines)
        self._transport.put_conditional(
            key,
            gz_bytes,
            condition=CreateOnly(),
            content_type="application/gzip",
        )

    def flush(self, campaign_id: str | None = None) -> None:
        """Flush any buffered micro-batched events to object storage."""
        with self._lock:
            keys_to_flush = [
                k for k in self._pending_batches if campaign_id is None or k[0] == campaign_id
            ]
            for k in keys_to_flush:
                batch = self._pending_batches.pop(k, [])
                if batch:
                    self._flush_batch(k[0], k[1], batch)

    def append_event(self, event: StateEvent) -> StateEvent:
        event.validate()
        if event.fencing_token is not None:
            max_token = self._highest_controller_token(event.campaign_id)
            if max_token > 0 and event.fencing_token < max_token:
                raise StaleFencingTokenError(
                    f"Stale fencing_token {event.fencing_token} < {max_token}"
                )

        if event.event_type == EventType.CAMPAIGN_CREATED:
            manifest_key = f"{self._campaign_prefix(event.campaign_id)}/manifest.json"
            try:
                self._transport.put_conditional(
                    manifest_key,
                    json.dumps(
                        {
                            "schema_version": event.schema_version,
                            "campaign_id": event.campaign_id,
                            "name": event.payload.get("name", ""),
                            "mode": event.payload.get("mode", "matrix"),
                            "created_at": format_utc_iso(event.timestamp_utc),
                        },
                        separators=(",", ":"),
                        sort_keys=True,
                    ).encode("utf-8"),
                    condition=CreateOnly(),
                    content_type="application/json",
                )
            except PreconditionFailedError:
                pass

        if event.event_type == EventType.EARLY_STOP_REQUESTED and event.run_id is not None:
            sig_key = (
                f"{self._campaign_prefix(event.campaign_id)}/signals/early_stop/"
                f"{_safe_key_part(event.run_id)}.json"
            )
            try:
                self._transport.put_conditional(
                    sig_key,
                    json.dumps(event.to_dict(), separators=(",", ":"), sort_keys=True).encode(
                        "utf-8"
                    ),
                    condition=CreateOnly(),
                    content_type="application/json",
                )
            except PreconditionFailedError:
                pass

        role = self._producer_role(event)
        with self._lock:
            batch_key = (event.campaign_id, role)
            buf = self._pending_batches.setdefault(batch_key, [])
            buf.append(event)
            should_flush = (
                self._auto_flush
                or event.event_type in CRITICAL_FSYNC_EVENT_TYPES
                or len(buf) >= self._batch_max_events
            )
            if should_flush:
                to_send = self._pending_batches.pop(batch_key, [])
                self._flush_batch(event.campaign_id, role, to_send)
        return event

    def append_events(self, events: Sequence[StateEvent]) -> list[StateEvent]:
        if not events:
            return []
        for ev in events:
            ev.validate()
            if ev.fencing_token is not None:
                max_token = self._highest_controller_token(ev.campaign_id)
                if max_token > 0 and ev.fencing_token < max_token:
                    raise StaleFencingTokenError(
                        f"Stale fencing_token {ev.fencing_token} < {max_token}"
                    )
        # Group by (campaign_id, role) into gzipped batches
        grouped: dict[tuple[str, str], list[StateEvent]] = {}
        for ev in events:
            if ev.event_type == EventType.CAMPAIGN_CREATED:
                self.append_event(ev)
                continue
            grouped.setdefault((ev.campaign_id, self._producer_role(ev)), []).append(ev)
        for (cid, role), group in grouped.items():
            self._flush_batch(cid, role, group)
        return list(events)

    def _read_objects_after(
        self, campaign_id: str, prev_watermarks: Mapping[str, str]
    ) -> tuple[list[StateEvent], dict[str, str]]:
        self.flush(campaign_id)
        events_base = self._events_prefix(campaign_id)
        next_wm = dict(prev_watermarks)
        loaded: list[StateEvent] = []
        # Discover all shard prefixes (controller, relay, worker, sidecar, or per-run runtime keys)
        all_keys = self._transport.list_keys(events_base)
        by_shard: dict[str, list[str]] = {}
        for key in all_keys:
            rel = key[len(events_base) :] if key.startswith(events_base) else key
            shard = rel.split("/", 1)[0] if "/" in rel else "_root"
            by_shard.setdefault(shard, []).append(key)

        for shard, keys in sorted(by_shard.items()):
            start_after = prev_watermarks.get(shard)
            for key in keys:
                if start_after is not None and key <= start_after:
                    continue
                res = self._transport.get_with_meta(key)
                if res is None:
                    continue
                raw, _, _ = res
                text = (
                    gzip.decompress(raw).decode("utf-8")
                    if key.endswith(".gz")
                    else raw.decode("utf-8")
                )
                for line in text.splitlines():
                    if not line.strip():
                        continue
                    loaded.append(StateEvent.from_dict(json.loads(line)))
                next_wm[shard] = key
        return sort_events_causally(loaded), next_wm

    def read_events_since(
        self,
        campaign_id: str,
        cursor: EventCursor | None = None,
        *,
        limit: int = 1000,
        event_types: Collection[EventType] | None = None,
        run_id: str | None = None,
    ) -> tuple[list[StateEvent], EventCursor]:
        prev_wm = dict(cursor.shard_watermarks) if cursor is not None else {}
        events, next_wm = self._read_objects_after(campaign_id, prev_wm)
        type_filter = {EventType(t) for t in event_types} if event_types is not None else None
        filtered = [
            ev
            for ev in events
            if (type_filter is None or ev.event_type in type_filter)
            and (run_id is None or ev.run_id == run_id)
        ]
        return filtered[:limit], EventCursor.from_parts(shard_watermarks=next_wm)

    def get_campaign_snapshot(
        self,
        campaign_id: str,
        *,
        include_terminal_attempts: bool = True,
    ) -> CampaignSnapshot | None:
        events, next_wm = self._read_objects_after(campaign_id, {})
        cursor = EventCursor.from_parts(shard_watermarks=next_wm)

        active_leases: dict[str, Lease] = {}
        doc, ver, server_now = self._current_lease_doc(campaign_id, "controller")
        if doc is not None and not bool(doc.get("released", False)):
            exp = parse_utc_iso(doc["expires_at"])
            if server_now < exp + timedelta(seconds=self._clock_skew_margin_sec):
                active_leases["controller"] = Lease(
                    campaign_id=campaign_id,
                    lease_name="controller",
                    owner_id=str(doc["owner_id"]),
                    fencing_token=int(doc["fencing_token"]),
                    acquired_at=parse_utc_iso(doc["acquired_at"]),
                    expires_at=exp,
                    ttl_sec=float(doc["ttl_sec"]),
                    backend_etag_or_gen=ver,
                    metadata={str(k): str(v) for k, v in (doc.get("metadata") or {}).items()},
                )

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
    # Frontiers: Split-Brain Rejection + Stale-Squatter Recovery
    # ------------------------------------------------------------------

    def _load_frontiers_map(self, campaign_id: str) -> dict[str, FrontierAssignment]:
        prefix = f"{self._campaign_prefix(campaign_id)}/frontiers/seq_"
        out: dict[str, FrontierAssignment] = {}
        for key in self._transport.list_keys(prefix):
            if not _FRONTIER_KEY_RE.search(key):
                continue
            res = self._transport.get_with_meta(key)
            if res is None:
                continue
            f = FrontierAssignment.from_dict(json.loads(res[0].decode("utf-8")))
            claim_res = self._transport.get_with_meta(
                self._frontier_claim_key(campaign_id, f.frontier_id)
            )
            if claim_res is not None and f.status == FrontierStatus.PENDING:
                cdoc = json.loads(claim_res[0].decode("utf-8"))
                f = FrontierAssignment(
                    frontier_id=f.frontier_id,
                    campaign_id=f.campaign_id,
                    frontier_seq=f.frontier_seq,
                    target_system=f.target_system,
                    dispatch_mode=f.dispatch_mode,
                    fencing_token=f.fencing_token,
                    run_ids=f.run_ids,
                    experiment_ir_refs=dict(f.experiment_ir_refs),
                    status=FrontierStatus(cdoc.get("status", FrontierStatus.CLAIMED.value)),
                    claimed_by=cdoc.get("claimed_by"),
                    claimed_at=(
                        parse_utc_iso(cdoc["claimed_at"]) if cdoc.get("claimed_at") else None
                    ),
                    claim_expires_at=(
                        parse_utc_iso(cdoc["claim_expires_at"])
                        if cdoc.get("claim_expires_at")
                        else None
                    ),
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
                f"lease ({lease.fencing_token})"
            )

        # Verify controller lease is active and not superseded
        ctrl_doc, _, server_now = self._current_lease_doc(lease.campaign_id, lease.lease_name)
        if ctrl_doc is None:
            raise LeaseConflictError(f"Lease {lease.lease_name!r} does not exist")
        if int(ctrl_doc["fencing_token"]) > lease.fencing_token:
            raise StaleFencingTokenError(
                f"Stale fencing_token {lease.fencing_token} < active {ctrl_doc['fencing_token']}"
            )
        if bool(ctrl_doc.get("released", False)) or server_now >= parse_utc_iso(
            ctrl_doc["expires_at"]
        ):
            raise StaleFencingTokenError("Lease expired or released prior to publish_frontier")

        fkey = self._frontier_key(frontier.campaign_id, frontier.frontier_seq)
        payload_bytes = json.dumps(
            frontier.to_dict(), separators=(",", ":"), sort_keys=True
        ).encode("utf-8")

        try:
            self._transport.put_conditional(
                fkey,
                payload_bytes,
                condition=CreateOnly(),
                content_type="application/json",
            )
        except PreconditionFailedError as exc:
            # Inspect existing frontier at seq_k (RFC 002 Section 3.2 Stale Squatting Recovery)
            res = self._transport.get_with_meta(fkey)
            if res is None:
                raise
            raw, etag_or_gen, _ = res
            existing = FrontierAssignment.from_dict(json.loads(raw.decode("utf-8")))
            if existing.fencing_token > lease.fencing_token:
                raise StaleFencingTokenError(
                    f"Existing frontier seq={frontier.frontier_seq} has higher token "
                    f"{existing.fencing_token} > {lease.fencing_token}"
                ) from exc
            if (
                existing.frontier_id == frontier.frontier_id
                and existing.run_ids == frontier.run_ids
                and existing.target_system == frontier.target_system
            ):
                return existing
            if existing.fencing_token < lease.fencing_token:
                claim_exists = (
                    self._transport.get_with_meta(
                        self._frontier_claim_key(frontier.campaign_id, existing.frontier_id)
                    )
                    is not None
                )
                if existing.status == FrontierStatus.PENDING and not claim_exists:
                    # Atomically supersede stale squatter
                    sup_cond: WriteCondition = (
                        MatchVersion(etag_or_gen)
                        if self._transport.supports_match_version
                        else Unconditional()
                    )
                    self._transport.put_conditional(
                        fkey,
                        payload_bytes,
                        condition=sup_cond,
                        content_type="application/json",
                    )
                else:
                    # Already CLAIMED or DISPATCHED -> idempotently adopt
                    return existing
            else:
                raise StateStoreError(
                    f"Conflicting frontier at seq={frontier.frontier_seq} with same fencing_token"
                ) from exc

        self.append_event(
            StateEvent(
                event_id=generate_ulid(),
                campaign_id=frontier.campaign_id,
                event_type=EventType.FRONTIER_PUBLISHED,
                timestamp_utc=self._transport.server_time(),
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
        max_ctrl_token = self._highest_controller_token(campaign_id)
        prefix = f"{self._campaign_prefix(campaign_id)}/frontiers/seq_"
        keys = self._transport.list_keys(prefix)

        for key in keys:
            if not _FRONTIER_KEY_RE.search(key):
                continue
            res = self._transport.get_with_meta(key)
            if res is None:
                continue
            raw, _, server_now = res
            f = FrontierAssignment.from_dict(json.loads(raw.decode("utf-8")))
            if f.target_system != target_system:
                continue
            if f.status not in (FrontierStatus.PENDING, FrontierStatus.CLAIMED):
                continue
            # Reject stale split-brain frontiers
            if max_ctrl_token > 0 and f.fencing_token < max_ctrl_token:
                continue

            claim_key = self._frontier_claim_key(campaign_id, f.frontier_id)
            claim_res = self._transport.get_with_meta(claim_key)
            if claim_res is None:
                condition: WriteCondition = CreateOnly()
                claim_epoch = 1
            else:
                craw, cver, server_now = claim_res
                cdoc = json.loads(craw.decode("utf-8"))
                if cdoc.get("status") in (
                    FrontierStatus.DISPATCHED.value,
                    FrontierStatus.COMPLETED.value,
                    FrontierStatus.CANCELED.value,
                ):
                    continue
                cexp = parse_utc_iso(cdoc["claim_expires_at"])
                if server_now < cexp + timedelta(seconds=self._clock_skew_margin_sec):
                    continue
                claim_epoch = int(cdoc.get("claim_epoch", 1)) + 1
                condition = (
                    MatchVersion(cver)
                    if self._transport.supports_match_version
                    else Unconditional()
                )

            claim_expires_at = server_now + timedelta(seconds=float(lease_ttl_sec))
            claim_doc = {
                "frontier_id": f.frontier_id,
                "campaign_id": campaign_id,
                "claim_epoch": claim_epoch,
                "claimed_by": claimant_id,
                "claimed_at": format_utc_iso(server_now),
                "claim_expires_at": format_utc_iso(claim_expires_at),
                "status": FrontierStatus.CLAIMED.value,
            }
            try:
                self._transport.put_conditional(
                    claim_key,
                    json.dumps(claim_doc, separators=(",", ":"), sort_keys=True).encode("utf-8"),
                    condition=condition,
                    content_type="application/json",
                )
            except PreconditionFailedError:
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
                claimed_at=server_now,
                claim_expires_at=claim_expires_at,
                created_at=f.created_at,
                metadata=dict(f.metadata),
            )
            self.append_event(
                StateEvent(
                    event_id=generate_ulid(),
                    campaign_id=campaign_id,
                    event_type=EventType.FRONTIER_CLAIMED,
                    timestamp_utc=server_now,
                    producer_id=f"relay:{claimant_id}",
                    producer_seq=max(1, claim_epoch),
                    payload={
                        "frontier_id": claimed.frontier_id,
                        "claimed_by": claimant_id,
                        "claim_expires_at": format_utc_iso(claim_expires_at),
                    },
                )
            )
            return claimed

        return None

    def close(self) -> None:
        self.flush()


class GcsStateStore(ObjectStateStore):
    """Google Cloud Storage (`gs://`) Tier 2 StateStore."""

    def __init__(
        self,
        uri: str,
        *,
        transport: ObjectStorageTransport | None = None,
        client: Any | None = None,
        **kwargs: Any,
    ) -> None:
        parsed = urlparse(uri)
        if transport is None:
            transport = GcsObjectTransport(parsed.netloc, client=client)
        super().__init__(uri, transport=transport, scheme="gs", **kwargs)


class S3StateStore(ObjectStateStore):
    """Amazon S3 (`s3://`) Tier 2 StateStore (supports native If-Match & legacy fallback)."""

    def __init__(
        self,
        uri: str,
        *,
        transport: ObjectStorageTransport | None = None,
        client: Any | None = None,
        supports_match_version: bool = True,
        **kwargs: Any,
    ) -> None:
        parsed = urlparse(uri)
        if transport is None:
            transport = S3ObjectTransport(
                parsed.netloc, client=client, supports_match_version=supports_match_version
            )
        super().__init__(uri, transport=transport, scheme="s3", **kwargs)


class AzureBlobStateStore(ObjectStateStore):
    """Azure Blob Storage (`az://` / `abfs://`) Tier 2 StateStore."""

    def __init__(
        self,
        uri: str,
        *,
        transport: ObjectStorageTransport | None = None,
        container_client: Any | None = None,
        **kwargs: Any,
    ) -> None:
        parsed = urlparse(uri)
        if transport is None:
            transport = AzureBlobObjectTransport(parsed.netloc, container_client=container_client)
        super().__init__(uri, transport=transport, scheme="az", **kwargs)


__all__ = [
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
]
