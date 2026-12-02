# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Built-in `mfu` analyzer entry point (`ramble.analyzers:mfu`)."""

from __future__ import annotations

from typing import Any

from ramble.analyze.core import CampaignAnalysis


class MfuAnalyzer:
    """Plugin wrapper exposing Model FLOPs Utilization (MFU) analysis."""

    analyzer_name = "mfu"

    def run(self, analysis: CampaignAnalysis, **kwargs: Any) -> Any:
        return analysis.mfu_summary(**kwargs)


__all__ = ["MfuAnalyzer"]
