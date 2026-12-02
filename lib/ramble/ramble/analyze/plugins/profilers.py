# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Built-in profiler trace analyzers (`ramble.analyzers:{kineto_profile,nsys_profile}`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ramble.analyze.profilers import parse_kineto_trace, parse_nsys_or_xprof_json


class KinetoProfilerAnalyzer:
    """Plugin wrapper parsing PyTorch Kineto / Chrome Trace JSON files."""

    analyzer_name = "kineto_profile"

    def parse(self, path: Path | str) -> list[dict[str, Any]]:
        return parse_kineto_trace(path)


class NsysProfilerAnalyzer:
    """Plugin wrapper parsing NVIDIA Nsight Systems / XProf JSON summaries."""

    analyzer_name = "nsys_profile"

    def parse(self, path: Path | str) -> list[dict[str, Any]]:
        return parse_nsys_or_xprof_json(path)


__all__ = [
    "KinetoProfilerAnalyzer",
    "NsysProfilerAnalyzer",
]
