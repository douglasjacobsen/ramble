# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Built-in `stat_diff` analyzer entry point (`ramble.analyzers:stat_diff`)."""

from __future__ import annotations

from typing import Any

from ramble.analyze.core import CampaignAnalysis


class StatisticalDiffAnalyzer:
    """Plugin wrapper exposing paired statistical regression & BH FDR analysis."""

    analyzer_name = "stat_diff"

    def run(
        self,
        analysis: CampaignAnalysis,
        baseline: CampaignAnalysis,
        metric: str,
        **kwargs: Any,
    ) -> Any:
        return analysis.statistical_diff(baseline, metric, **kwargs)


__all__ = ["StatisticalDiffAnalyzer"]
