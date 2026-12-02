# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Built-in `thicket` analyzer bridge entry point (`ramble.analyzers:thicket`)."""

from __future__ import annotations

from typing import Any

from ramble.analyze.core import CampaignAnalysis


class ThicketBridgeAnalyzer:
    """Plugin wrapper bridging Ramble 2.0 profiler artifacts to LLNL Thicket."""

    analyzer_name = "thicket"

    def run(self, analysis: CampaignAnalysis, **kwargs: Any) -> Any:
        return analysis.to_thicket(**kwargs)


__all__ = ["ThicketBridgeAnalyzer"]
