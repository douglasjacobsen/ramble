# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Prometheus Pushgateway / text-exposition sink with strict cardinality guardrail.

Implements RFC 002 Section 5.5:
- Exports aggregated operational gauges/counters:
  `ramble_campaign_runs_total{campaign,system,workload,status}`,
  `ramble_run_wall_seconds{campaign,system,workload}`,
  `ramble_gpu_power_watts{system,node}`.
- STRICT CARDINALITY GUARDRAIL: NEVER attaches `run_id` or `step` labels unless
  explicitly whitelisted in `allowed_high_cardinality_labels`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any
from urllib.request import Request, urlopen

from ramble.track.sinks.protocol import TelemetrySinkBase

FORBIDDEN_HIGH_CARDINALITY_LABELS: frozenset[str] = frozenset({"run_id", "step", "attempt"})


def _escape_prom_label(val: str) -> str:
    return val.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


class PrometheusSink(TelemetrySinkBase):
    """Prometheus operational metrics sink with high-cardinality label protection."""

    def __init__(self) -> None:
        self._pushgateway_url: str | None = None
        self._job_name: str = "ramble"
        self._campaign_name: str = "unknown"
        self._allowed_high_card: frozenset[str] = frozenset()
        self._run_counts: dict[tuple[str, str, str, str], int] = {}
        self._wall_sec_sum: dict[tuple[str, str, str], float] = {}
        self._gpu_power_w: dict[tuple[str, str], float] = {}
        self._last_exposition: str = ""

    @property
    def name(self) -> str:
        return "prometheus"

    @property
    def supports_live_stream(self) -> bool:
        return True

    @property
    def last_exposition(self) -> str:
        return self._last_exposition

    def initialize(self, config: dict[str, Any]) -> None:
        self._pushgateway_url = config.get("pushgateway_url")
        self._job_name = str(config.get("job_name", "ramble"))
        self._allowed_high_card = frozenset(
            str(x) for x in config.get("allowed_high_cardinality_labels", ())
        )
        self._run_counts = {}
        self._wall_sec_sum = {}
        self._gpu_power_w = {}
        self._last_exposition = ""

    def validate_labels(self, labels: Mapping[str, str]) -> dict[str, str]:
        """Strip or reject forbidden high-cardinality labels unless explicitly whitelisted."""
        cleaned: dict[str, str] = {}
        for k, v in labels.items():
            if k in FORBIDDEN_HIGH_CARDINALITY_LABELS and k not in self._allowed_high_card:
                continue
            cleaned[str(k)] = str(v)
        return cleaned

    def sync_campaign(self, campaign_row: dict[str, Any]) -> None:
        self._campaign_name = str(
            campaign_row.get("name") or campaign_row.get("campaign_id") or "unknown"
        )

    def sync_runs(self, run_rows: list[dict[str, Any]]) -> None:
        for row in run_rows:
            system = str(row.get("system") or "unknown")
            workload = str(row.get("workload") or "unknown")
            status = str(row.get("status") or "UNKNOWN")
            key = (self._campaign_name, system, workload, status)
            self._run_counts[key] = self._run_counts.get(key, 0) + 1
            if row.get("wall_sec") is not None:
                wkey = (self._campaign_name, system, workload)
                self._wall_sec_sum[wkey] = self._wall_sec_sum.get(wkey, 0.0) + float(
                    row["wall_sec"]
                )

    def sync_metrics_timeseries(self, rows: list[dict[str, Any]]) -> None:
        for row in rows:
            if row.get("metric_name") == "hw.gpu.power_w" and row.get("value") is not None:
                entity = str(row.get("entity_id") or "node0")
                node = entity.split(":", 1)[0]
                system = str(row.get("system") or self._campaign_name)
                self._gpu_power_w[(system, node)] = float(row["value"])

    def render_exposition(self) -> str:
        """Render Prometheus text exposition format (guaranteed free of run_id/step labels)."""
        lines: list[str] = []
        if self._run_counts:
            lines.append("# HELP ramble_campaign_runs_total Number of runs by status.")
            lines.append("# TYPE ramble_campaign_runs_total gauge")
            for (camp, sys_name, wl, status), count in sorted(self._run_counts.items()):
                lbls = self.validate_labels(
                    {"campaign": camp, "system": sys_name, "workload": wl, "status": status}
                )
                lstr = ",".join(f'{k}="{_escape_prom_label(v)}"' for k, v in sorted(lbls.items()))
                lines.append(f"ramble_campaign_runs_total{{{lstr}}} {count}")

        if self._wall_sec_sum:
            lines.append("# HELP ramble_run_wall_seconds Cumulative wall seconds by workload.")
            lines.append("# TYPE ramble_run_wall_seconds gauge")
            for (camp, sys_name, wl), sec in sorted(self._wall_sec_sum.items()):
                lbls = self.validate_labels({"campaign": camp, "system": sys_name, "workload": wl})
                lstr = ",".join(f'{k}="{_escape_prom_label(v)}"' for k, v in sorted(lbls.items()))
                lines.append(f"ramble_run_wall_seconds{{{lstr}}} {sec:.6f}")

        if self._gpu_power_w:
            lines.append("# HELP ramble_gpu_power_watts Latest observed GPU power draw per node.")
            lines.append("# TYPE ramble_gpu_power_watts gauge")
            for (sys_name, node), watts in sorted(self._gpu_power_w.items()):
                lbls = self.validate_labels({"system": sys_name, "node": node})
                lstr = ",".join(f'{k}="{_escape_prom_label(v)}"' for k, v in sorted(lbls.items()))
                lines.append(f"ramble_gpu_power_watts{{{lstr}}} {watts:.3f}")

        return "\n".join(lines) + ("\n" if lines else "")

    def flush(self) -> None:
        self._last_exposition = self.render_exposition()
        if self._pushgateway_url and self._last_exposition:
            url = f"{self._pushgateway_url.rstrip('/')}/metrics/job/{self._job_name}"
            req = Request(
                url,
                data=self._last_exposition.encode("utf-8"),
                headers={"Content-Type": "text/plain; version=0.0.4"},
                method="POST",
            )
            with urlopen(req, timeout=10.0):
                pass


__all__ = ["FORBIDDEN_HIGH_CARDINALITY_LABELS", "PrometheusSink"]
