# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""SSH-safe CLI/TUI rendering utilities (`ramble watch`, `ramble query`) (ADR-14)."""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Mapping, Sequence
from typing import Any, Literal

_SPARK_CHARS = "▁▂▃▄▅▆▇█"


def render_sparkline(values: Sequence[float], *, width: int = 12) -> str:
    """Render an inline 8-level Unicode sparkline (`▁▂▃▄▅▆▇█`) safe for SSH terminals."""
    clean = [float(v) for v in values]
    if not clean:
        return "—"
    if len(clean) > width and width > 0:
        # Downsample evenly across window
        step = len(clean) / width
        clean = [clean[min(len(clean) - 1, int(i * step))] for i in range(width)]
    lo = min(clean)
    hi = max(clean)
    if hi == lo:
        return _SPARK_CHARS[3] * len(clean)
    span = hi - lo
    chars = []
    for v in clean:
        idx = int(round(((v - lo) / span) * (len(_SPARK_CHARS) - 1)))
        chars.append(_SPARK_CHARS[max(0, min(len(_SPARK_CHARS) - 1, idx))])
    return "".join(chars)


def render_watch_dashboard(
    snapshot: Any,
    *,
    metric_name: str | None = None,
    metrics_history: Mapping[str, Sequence[float]] | None = None,
    plain: bool = False,
    width: int = 92,
) -> str:
    """Render a pure-Python SSH-safe live status dashboard for a CampaignSnapshot."""
    runs = getattr(snapshot, "runs", {})
    counts: dict[str, int] = {}
    for r in runs.values():
        st = str(getattr(r, "status", "UNKNOWN"))
        if hasattr(getattr(r, "status", None), "value"):
            st = r.status.value
        counts[st] = counts.get(st, 0) + 1

    header = (
        f"Ramble Watch | camp:{snapshot.campaign_id[:12]} ({snapshot.name}) | "
        f"mode:{snapshot.mode} | runs:{len(runs)}"
    )
    summary = (
        f"OK:{counts.get('SUCCEEDED', 0)}  PRUNED:{counts.get('EARLY_STOPPED', 0)}  "
        f"RUN:{counts.get('RUNNING', 0)}  QUEUE:{counts.get('QUEUED', 0)}  "
        f"FAIL:{counts.get('FAILED', 0)}"
    )

    sep = "-" * width
    lines = [header, summary, sep]
    m_col = metric_name or "metric"
    lines.append(f"{'RUN_ID':<18} {'ATT':<4} {'SYSTEM':<16} {'STATUS':<14} {m_col:<22}")
    hist_map = metrics_history or {}
    for rid in sorted(runs.keys()):
        rsnap = runs[rid]
        st = rsnap.status.value if hasattr(rsnap.status, "value") else str(rsnap.status)
        series = hist_map.get(rid, ())
        latest_val = (
            rsnap.latest_metrics.get(metric_name)
            if metric_name and hasattr(rsnap, "latest_metrics")
            else (series[-1] if series else None)
        )
        spark = render_sparkline(series, width=10) if series else ""
        m_txt = f"{latest_val:.4g} {spark}".strip() if latest_val is not None else "—"
        lines.append(
            f"{rid[:18]:<18} {getattr(rsnap, 'current_attempt', 0):<4} "
            f"{str(getattr(rsnap, 'system', ''))[:16]:<16} {st:<14} {m_txt:<22}"
        )
    if not plain:
        lines.append(sep)
    return "\n".join(lines)


def format_query_results(
    columns: Sequence[str],
    rows: Sequence[Mapping[str, Any]],
    *,
    fmt: Literal["table", "csv", "json"] = "table",
) -> str:
    """Format `ramble query` output as table, CSV, or JSON."""
    if fmt == "json":
        return json.dumps(list(rows), indent=2, default=str)
    if fmt == "csv":
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(columns))
        writer.writeheader()
        for r in rows:
            writer.writerow({c: r.get(c, "") for c in columns})
        return buf.getvalue()
    # ASCII table
    widths = {c: len(c) for c in columns}
    for r in rows:
        for c in columns:
            widths[c] = max(widths[c], len(str(r.get(c, ""))))
    header = " | ".join(c.ljust(widths[c]) for c in columns)
    divider = "-+-".join("-" * widths[c] for c in columns)
    body = [" | ".join(str(r.get(c, "")).ljust(widths[c]) for c in columns) for r in rows]
    return "\n".join([header, divider, *body])


__all__ = [
    "render_sparkline",
    "render_watch_dashboard",
    "format_query_results",
]
