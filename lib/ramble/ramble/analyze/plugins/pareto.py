# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Built-in `pareto` analyzer entry point (`ramble.analyzers:pareto`)."""

from __future__ import annotations

from typing import Any

from ramble.analyze.core import CampaignAnalysis


class ParetoAnalyzer:
    """Plugin wrapper exposing multi-objective Pareto frontier, hypervolume, and knee analysis."""

    analyzer_name = "pareto"

    def run(self, analysis: CampaignAnalysis, x: str, y: str, **kwargs: Any) -> Any:
        return analysis.pareto_frontier(x, y, **kwargs)


__all__ = ["ParetoAnalyzer"]
