# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""CampaignController driver package: Watch, Chained, Epilogue, and Pilot drivers (ADR-04)."""

from __future__ import annotations

from ramble.campaign.drivers._core import (
    ComputeNodeSubmissionError,
    ContinuationSpec,
    ControllerDriver,
    FluxPilotAdapter,
    LocalPilotExecutor,
    ParslPilotAdapter,
    PilotDriver,
    PilotExecutor,
    RayPilotAdapter,
    SchedulerChainedDriver,
    WatchDriver,
)
from ramble.campaign.drivers.chained import ChainedDriver
from ramble.campaign.drivers.epilogue import EpilogueDriver
from ramble.campaign.drivers.pilots import (
    FluxPilotDriver,
    ParslPilotDriver,
    RayPilotDriver,
)

__all__ = [
    "ControllerDriver",
    "WatchDriver",
    "ContinuationSpec",
    "ComputeNodeSubmissionError",
    "SchedulerChainedDriver",
    "ChainedDriver",
    "EpilogueDriver",
    "PilotExecutor",
    "LocalPilotExecutor",
    "FluxPilotAdapter",
    "ParslPilotAdapter",
    "RayPilotAdapter",
    "PilotDriver",
    "FluxPilotDriver",
    "ParslPilotDriver",
    "RayPilotDriver",
]
