# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Profiler trace adapters (PyTorch Kineto, Nsight Systems, XProf) for Thicket & diff (ADR-14)."""

from __future__ import annotations

import json
import operator
from pathlib import Path
from typing import Any


def parse_kineto_trace(path: Path | str) -> list[dict[str, Any]]:
    """Extract aggregated operator/kernel rows from a Chrome Trace / PyTorch Kineto JSON file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    events = data.get("traceEvents", data) if isinstance(data, dict) else data
    if not isinstance(events, list):
        return []

    agg: dict[tuple[str, str], dict[str, Any]] = {}
    for ev in events:
        if not isinstance(ev, dict):
            continue
        if ev.get("ph") not in (None, "X"):
            continue
        name = str(ev.get("name", "unknown"))
        cat = str(ev.get("cat", "op"))
        dur_us = float(ev.get("dur", 0.0))
        dur_sec = dur_us / 1e6
        key = (name, cat)
        row = agg.setdefault(
            key,
            {
                "name": name,
                "category": cat,
                "time (inc)": 0.0,
                "time": 0.0,
                "cuda_time": 0.0,
                "comm_time": 0.0,
                "count": 0,
            },
        )
        row["time (inc)"] += dur_sec
        row["time"] += dur_sec
        row["count"] += 1
        cat_l = cat.lower()
        name_l = name.lower()
        if "cuda" in cat_l or "kernel" in cat_l or "gpu" in cat_l:
            row["cuda_time"] += dur_sec
        if "nccl" in name_l or "mpi_" in name_l or "allreduce" in name_l or "comm" in cat_l:
            row["comm_time"] += dur_sec

    out = list(agg.values())
    out.sort(key=operator.itemgetter("time (inc)"), reverse=True)
    return out


def parse_nsys_or_xprof_json(path: Path | str) -> list[dict[str, Any]]:
    """Parse Nsight Systems / XProf JSON summary into canonical profiler node records."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict) and "traceEvents" in data:
        return parse_kineto_trace(path)
    entries = data.get("kernels", data.get("ops", [])) if isinstance(data, dict) else data
    if not isinstance(entries, list):
        return []
    out: list[dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name", "unknown"))
        t_inc = float(entry.get("time_sec", entry.get("time (inc)", 0.0)) or 0.0)
        out.append(
            {
                "name": name,
                "category": str(entry.get("category", "kernel")),
                "time (inc)": t_inc,
                "time": float(entry.get("self_time_sec", t_inc) or 0.0),
                "cuda_time": float(entry.get("cuda_time", t_inc) or 0.0),
                "comm_time": float(
                    entry.get(
                        "comm_time",
                        t_inc if ("nccl" in name.lower() or "mpi_" in name.lower()) else 0.0,
                    )
                    or 0.0
                ),
                "count": int(entry.get("count", 1)),
            }
        )
    out.sort(key=operator.itemgetter("time (inc)"), reverse=True)
    return out


__all__ = [
    "parse_kineto_trace",
    "parse_nsys_or_xprof_json",
]
