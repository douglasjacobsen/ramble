# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Built-in in-allocation pilot drivers (`ramble.drivers:pilot_{flux,parsl,ray}`)."""

from __future__ import annotations

from ramble.campaign.drivers._core import (
    FluxPilotAdapter,
    LocalPilotExecutor,
    ParslPilotAdapter,
    PilotDriver,
    PilotExecutor,
    RayPilotAdapter,
)


class FluxPilotDriver(PilotDriver):
    """In-allocation pilot driver backed by Flux (`ramble.drivers:pilot_flux`)."""

    driver_name = "pilot_flux"

    def __init__(
        self,
        *,
        executor: PilotExecutor | None = None,
        walltime_drain_sec: float | None = None,
    ) -> None:
        super().__init__(
            executor=executor or FluxPilotAdapter(),
            walltime_drain_sec=walltime_drain_sec,
        )


class ParslPilotDriver(PilotDriver):
    """In-allocation pilot driver backed by Parsl (`ramble.drivers:pilot_parsl`)."""

    driver_name = "pilot_parsl"

    def __init__(
        self,
        *,
        executor: PilotExecutor | None = None,
        walltime_drain_sec: float | None = None,
    ) -> None:
        super().__init__(
            executor=executor or ParslPilotAdapter(),
            walltime_drain_sec=walltime_drain_sec,
        )


class RayPilotDriver(PilotDriver):
    """In-allocation pilot driver backed by Ray (`ramble.drivers:pilot_ray`)."""

    driver_name = "pilot_ray"

    def __init__(
        self,
        *,
        executor: PilotExecutor | None = None,
        walltime_drain_sec: float | None = None,
    ) -> None:
        super().__init__(
            executor=executor or RayPilotAdapter(),
            walltime_drain_sec=walltime_drain_sec,
        )


__all__ = [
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
