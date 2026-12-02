# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""TelemetrySink plugin protocol and checkpoint model (`ramble.sinks`, RFC 002 Sec 5.5)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass
class SinkCheckpoint:
    """Persistent checkpoint stored in `<lakehouse_root>/_sinks/<sink>/<cid>.checkpoint.json`."""

    sink_name: str
    campaign_id: str
    last_event_cursor: str | None = None
    last_table_snapshots: dict[str, str] = field(default_factory=dict)
    synced_run_rows: int = 0
    synced_ts_rows: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "sink_name": self.sink_name,
            "campaign_id": self.campaign_id,
            "last_event_cursor": self.last_event_cursor,
            "last_table_snapshots": dict(self.last_table_snapshots),
            "synced_run_rows": self.synced_run_rows,
            "synced_ts_rows": self.synced_ts_rows,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SinkCheckpoint:
        return cls(
            sink_name=str(data["sink_name"]),
            campaign_id=str(data["campaign_id"]),
            last_event_cursor=data.get("last_event_cursor"),
            last_table_snapshots={
                str(k): str(v) for k, v in (data.get("last_table_snapshots") or {}).items()
            },
            synced_run_rows=int(data.get("synced_run_rows", 0)),
            synced_ts_rows=int(data.get("synced_ts_rows", 0)),
        )


@runtime_checkable
class TelemetrySink(Protocol):
    """Entry-point plugin contract registered under group `'ramble.sinks'`."""

    @property
    def name(self) -> str:
        """Unique sink plugin name."""
        ...

    @property
    def supports_live_stream(self) -> bool:
        """Whether the sink supports live streaming sync."""
        ...

    def initialize(self, config: dict[str, Any]) -> None:
        """Configure sink instance."""
        ...

    def sync_campaign(self, campaign_row: dict[str, Any]) -> None:
        """Sync campaign metadata row."""
        ...

    def sync_runs(self, run_rows: list[dict[str, Any]]) -> None:
        """Sync run rows."""
        ...

    def sync_metrics_summary(self, rows: list[dict[str, Any]]) -> None:
        """Sync summary metric rows."""
        ...

    def sync_metrics_timeseries(self, rows: list[dict[str, Any]]) -> None:
        """Sync time-series metric rows."""
        ...

    def sync_assertions(self, rows: list[dict[str, Any]]) -> None:
        """Sync assertion rows."""
        ...

    def sync_artifacts(self, rows: list[dict[str, Any]]) -> None:
        """Sync artifact metadata rows."""
        ...

    def flush(self) -> None:
        """Flush buffered sink payloads."""
        ...

    def close(self) -> None:
        """Close underlying sink clients."""
        ...


class TelemetrySinkBase(ABC):
    """Convenience ABC with safe no-op defaults for optional sink table hooks."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique sink plugin name."""
        ...

    @property
    def supports_live_stream(self) -> bool:
        return False

    def initialize(self, config: dict[str, Any]) -> None:
        del config

    def sync_campaign(self, campaign_row: dict[str, Any]) -> None:
        del campaign_row

    def sync_runs(self, run_rows: list[dict[str, Any]]) -> None:
        del run_rows

    def sync_metrics_summary(self, rows: list[dict[str, Any]]) -> None:
        del rows

    def sync_metrics_timeseries(self, rows: list[dict[str, Any]]) -> None:
        del rows

    def sync_assertions(self, rows: list[dict[str, Any]]) -> None:
        del rows

    def sync_artifacts(self, rows: list[dict[str, Any]]) -> None:
        del rows

    def flush(self) -> None:
        return None

    def close(self) -> None:
        return None


__all__ = ["SinkCheckpoint", "TelemetrySink", "TelemetrySinkBase"]
