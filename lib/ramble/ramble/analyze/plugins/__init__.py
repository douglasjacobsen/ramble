# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Built-in `ramble.analyzers` entry-point package (ADR-14, ADR-15)."""

from __future__ import annotations

from ramble.analyze.plugins.hatchet import HatchetBridgeAnalyzer
from ramble.analyze.plugins.mfu import MfuAnalyzer
from ramble.analyze.plugins.pareto import ParetoAnalyzer
from ramble.analyze.plugins.profilers import (
    KinetoProfilerAnalyzer,
    NsysProfilerAnalyzer,
)
from ramble.analyze.plugins.scaling import ScalingAnalyzer
from ramble.analyze.plugins.stat_diff import StatisticalDiffAnalyzer
from ramble.analyze.plugins.thicket import ThicketBridgeAnalyzer

__all__ = [
    "ScalingAnalyzer",
    "MfuAnalyzer",
    "ParetoAnalyzer",
    "StatisticalDiffAnalyzer",
    "ThicketBridgeAnalyzer",
    "HatchetBridgeAnalyzer",
    "KinetoProfilerAnalyzer",
    "NsysProfilerAnalyzer",
]
