# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""StateStore Python Protocol, ABC, capabilities, and exception hierarchy (statekit).

Hard ADR-15 rule: Python 3.10+ stdlib only.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from ramble.state.models import (
    CampaignSnapshot,
    EventCursor,
    EventType,
    FrontierAssignment,
    Lease,
    StateEvent,
)


class StateStoreError(Exception):
    """Base exception for all StateStore failures."""


class TransientStateStoreError(StateStoreError):
    """Retryable transport/throttling/network error (HTTP 429/5xx, ESTALE)."""


class LeaseConflictError(StateStoreError):
    """Lease already held by another active owner or ETag/generation mismatch."""


class StaleFencingTokenError(StateStoreError):
    """Mutation rejected because fencing_token < store's highest observed token."""


class FrontierAlreadyClaimedError(StateStoreError):
    """Target frontier was already claimed by another relay/controller."""


class CursorExpiredError(StateStoreError):
    """Requested cursor refers to compacted/pruned history; caller must re-snapshot."""


@dataclass(frozen=True, slots=True)
class StateStoreCapabilities:
    """Backend feature capabilities reported by a StateStore implementation."""

    tier: int
    scheme: str
    supports_push_subscribe: bool
    supports_global_sequence: bool
    supports_multi_node_writers: bool
    max_inline_payload_bytes: int


@runtime_checkable
class StateStore(Protocol):
    """Canonical URI-pluggable StateStore contract (`statekit`, RFC 002 Section 2.2)."""

    @property
    def uri(self) -> str:
        """Canonical StateStore URI."""
        ...

    def capabilities(self) -> StateStoreCapabilities:
        """Return backend capability descriptors."""
        ...

    def append_event(self, event: StateEvent) -> StateEvent:
        """Idempotently persist a single StateEvent."""
        ...

    def append_events(self, events: Sequence[StateEvent]) -> list[StateEvent]:
        """Batch variant of append_event preserving input order."""
        ...

    def read_events_since(
        self,
        campaign_id: str,
        cursor: EventCursor | None = None,
        *,
        limit: int = 1000,
        event_types: Collection[EventType] | None = None,
        run_id: str | None = None,
    ) -> tuple[list[StateEvent], EventCursor]:
        """Read events causally after `cursor`, returning `(events, next_cursor)`."""
        ...

    def get_campaign_snapshot(
        self,
        campaign_id: str,
        *,
        include_terminal_attempts: bool = True,
    ) -> CampaignSnapshot | None:
        """Return a deterministically folded CampaignSnapshot plus its exact EventCursor."""
        ...

    def try_acquire_lease(
        self,
        campaign_id: str,
        lease_name: str,
        owner_id: str,
        ttl_sec: float = 60.0,
        *,
        metadata: Mapping[str, str] | None = None,
    ) -> Lease | None:
        """Atomically acquire `lease_name` if unheld or expired."""
        ...

    def renew_lease(
        self,
        lease: Lease,
        ttl_sec: float | None = None,
    ) -> Lease:
        """Atomically extend `lease` iff caller is still the active holder."""
        ...

    def release_lease(self, lease: Lease) -> bool:
        """Voluntarily release `lease` iff caller still holds matching owner/token."""
        ...

    def publish_frontier(
        self,
        frontier: FrontierAssignment,
        *,
        lease: Lease,
    ) -> FrontierAssignment:
        """Atomically publish FrontierAssignment F_k under an active controller lease."""
        ...

    def claim_frontier(
        self,
        campaign_id: str,
        target_system: str,
        claimant_id: str,
        *,
        lease_ttl_sec: float = 120.0,
    ) -> FrontierAssignment | None:
        """Atomically claim oldest PENDING (or claim-expired) frontier for `target_system`."""
        ...

    def subscribe(
        self,
        campaign_id: str,
        cursor: EventCursor | None = None,
        *,
        event_types: Collection[EventType] | None = None,
        poll_interval_sec: float = 1.0,
    ) -> Iterator[StateEvent]:
        """Yield live events after `cursor` via backend push or adaptive polling."""
        ...

    def close(self) -> None:
        """Release underlying connections/handles."""
        ...

    def __enter__(self) -> StateStore:
        """Enter context manager."""
        ...

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        """Exit context manager."""
        ...


class StateStoreBase(ABC):
    """Convenience ABC implementing default batching, context manager, and polling subscribe."""

    @property
    @abstractmethod
    def uri(self) -> str:
        """Canonical StateStore URI."""
        ...

    @abstractmethod
    def capabilities(self) -> StateStoreCapabilities:
        """Return backend capability descriptors."""
        ...

    @abstractmethod
    def append_event(self, event: StateEvent) -> StateEvent:
        """Persist a single StateEvent."""
        ...

    def append_events(self, events: Sequence[StateEvent]) -> list[StateEvent]:
        return [self.append_event(ev) for ev in events]

    @abstractmethod
    def read_events_since(
        self,
        campaign_id: str,
        cursor: EventCursor | None = None,
        *,
        limit: int = 1000,
        event_types: Collection[EventType] | None = None,
        run_id: str | None = None,
    ) -> tuple[list[StateEvent], EventCursor]:
        """Read events causally after `cursor`."""
        ...

    @abstractmethod
    def get_campaign_snapshot(
        self,
        campaign_id: str,
        *,
        include_terminal_attempts: bool = True,
    ) -> CampaignSnapshot | None:
        """Fold and return a CampaignSnapshot plus its EventCursor."""
        ...

    @abstractmethod
    def try_acquire_lease(
        self,
        campaign_id: str,
        lease_name: str,
        owner_id: str,
        ttl_sec: float = 60.0,
        *,
        metadata: Mapping[str, str] | None = None,
    ) -> Lease | None:
        """Atomically acquire `lease_name` if unheld or expired."""
        ...

    @abstractmethod
    def renew_lease(self, lease: Lease, ttl_sec: float | None = None) -> Lease:
        """Atomically renew an active lease."""
        ...

    @abstractmethod
    def release_lease(self, lease: Lease) -> bool:
        """Voluntarily release an active lease."""
        ...

    @abstractmethod
    def publish_frontier(
        self,
        frontier: FrontierAssignment,
        *,
        lease: Lease,
    ) -> FrontierAssignment:
        """Atomically publish a frontier under an active controller lease."""
        ...

    @abstractmethod
    def claim_frontier(
        self,
        campaign_id: str,
        target_system: str,
        claimant_id: str,
        *,
        lease_ttl_sec: float = 120.0,
    ) -> FrontierAssignment | None:
        """Atomically claim the oldest pending/expired frontier for `target_system`."""
        ...

    def subscribe(
        self,
        campaign_id: str,
        cursor: EventCursor | None = None,
        *,
        event_types: Collection[EventType] | None = None,
        poll_interval_sec: float = 1.0,
    ) -> Iterator[StateEvent]:
        """Default adaptive polling subscription fallback."""
        cur = cursor
        interval = max(0.01, float(poll_interval_sec))
        max_interval = max(interval * 5.0, 5.0)
        current_sleep = interval
        while True:
            events, next_cur = self.read_events_since(
                campaign_id,
                cur,
                limit=500,
                event_types=event_types,
            )
            cur = next_cur
            if events:
                current_sleep = interval
                yield from events
            else:
                time.sleep(current_sleep)
                current_sleep = min(max_interval, current_sleep * 1.5)

    def close(self) -> None:
        return None

    def __enter__(self) -> StateStoreBase:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()


__all__ = [
    "StateStoreError",
    "TransientStateStoreError",
    "LeaseConflictError",
    "StaleFencingTokenError",
    "FrontierAlreadyClaimedError",
    "CursorExpiredError",
    "StateStoreCapabilities",
    "StateStore",
    "StateStoreBase",
]
