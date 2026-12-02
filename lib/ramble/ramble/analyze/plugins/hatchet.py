# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Built-in `hatchet` analyzer bridge entry point (`ramble.analyzers:hatchet`)."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

from ramble.analyze.profilers import parse_kineto_trace, parse_nsys_or_xprof_json


class HatchetBridgeAnalyzer:
    """Plugin wrapper bridging profiler artifacts to LLNL Hatchet `GraphFrame`."""

    analyzer_name = "hatchet"

    def load_graphframe(self, path: Path | str, *, profile_format: str = "auto") -> Any:
        try:
            hatchet = importlib.import_module("hatchet")
        except ImportError as exc:
            raise ImportError(
                "HatchetBridgeAnalyzer requires optional dependency 'hatchet'. "
                "Install with: pip install 'ramble[analysis]'"
            ) from exc

        p = Path(path)
        fmt = profile_format.lower()
        if fmt == "caliper" or (fmt == "auto" and p.suffix == ".cali"):
            return hatchet.GraphFrame.from_caliper(str(p))
        if fmt == "hpctoolkit":
            return hatchet.GraphFrame.from_hpctoolkit(str(p))
        rows = (
            parse_kineto_trace(p) if fmt in ("kineto", "chrome") else parse_nsys_or_xprof_json(p)
        )
        roots = [
            {
                "frame": {"name": r["name"], "type": r["category"]},
                "metrics": {
                    "time": r["time"],
                    "time (inc)": r["time (inc)"],
                    "cuda_time": r["cuda_time"],
                    "comm_time": r["comm_time"],
                },
                "children": [],
            }
            for r in rows
        ]
        return hatchet.GraphFrame.from_literal(roots)


__all__ = ["HatchetBridgeAnalyzer"]
