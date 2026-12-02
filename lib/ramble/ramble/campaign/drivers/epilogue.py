# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Built-in `epilogue` single-shot campaign driver (`ramble.drivers:epilogue`)."""

from __future__ import annotations

from ramble.campaign.controller import AdvanceResult, CampaignController


class EpilogueDriver:
    """Single-shot driver invoked from job epilogues (`ramble advance --campaign <id>`).

    Performs exactly one non-blocking fenced `controller.advance()` call so concurrent
    epilogues coalesce cleanly via the controller lease without polling.
    """

    driver_name = "epilogue"

    def __init__(self, *, lease_ttl_sec: float = 90.0) -> None:
        self.lease_ttl_sec = lease_ttl_sec

    def run(
        self,
        controller: CampaignController,
        *,
        caller_id: str,
        release_human_gate: bool = False,
    ) -> AdvanceResult:
        return controller.advance(
            caller_id=caller_id,
            lease_ttl_sec=self.lease_ttl_sec,
            release_human_gate=release_human_gate,
        )


__all__ = ["EpilogueDriver"]
