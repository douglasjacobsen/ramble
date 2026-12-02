# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Built-in `scaling` analyzer entry point (`ramble.analyzers:scaling`)."""

from __future__ import annotations

from typing import Any

from ramble.analyze.core import CampaignAnalysis


class ScalingAnalyzer:
    """Plugin wrapper exposing strong/weak scaling & Karp-Flatt analysis."""

    analyzer_name = "scaling"

    def run(self, analysis: CampaignAnalysis, metric: str, **kwargs: Any) -> Any:
        return analysis.scaling_efficiency(metric, **kwargs)


__all__ = ["ScalingAnalyzer"]
