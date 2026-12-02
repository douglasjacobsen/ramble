# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Ramble 2.0 Analysis SDK, SSH TUI & Read-Only Local Web Explorer (`ramble.analyze`, ADR-14)."""

from __future__ import annotations

from ramble.analyze.backend import (
    CANONICAL_TABLES,
    CANONICAL_VIEWS,
    AnalyticalDataset,
    QueryEngine,
    SchemaOrigin,
    load_dataset_from_path,
)
from ramble.analyze.core import (
    CampaignAnalysis,
    DiffReport,
    ParetoResult,
    StructuralRunDiff,
    diff_runs,
    load,
    load_many,
    load_v1_results,
)
from ramble.analyze.profilers import (
    parse_kineto_trace,
    parse_nsys_or_xprof_json,
)
from ramble.analyze.tui import (
    format_query_results,
    render_sparkline,
    render_watch_dashboard,
)
from ramble.analyze.ui import (
    RambleUIServer,
    lttb_downsample,
)

__all__ = [
    "CANONICAL_TABLES",
    "CANONICAL_VIEWS",
    "SchemaOrigin",
    "AnalyticalDataset",
    "load_dataset_from_path",
    "QueryEngine",
    "ParetoResult",
    "DiffReport",
    "StructuralRunDiff",
    "CampaignAnalysis",
    "load",
    "load_many",
    "load_v1_results",
    "diff_runs",
    "parse_kineto_trace",
    "parse_nsys_or_xprof_json",
    "render_sparkline",
    "render_watch_dashboard",
    "format_query_results",
    "lttb_downsample",
    "RambleUIServer",
]
