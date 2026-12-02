# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Read-only v1 results readers exported under `ramble.analyze.v1_readers` (ADR-14/15)."""

from __future__ import annotations

from ramble.verify.v1_readers import (
    BigQueryV1ResultsReader,
    JsonV1ResultsReader,
    SqlV1ResultsReader,
    V1ResultsReader,
    get_v1_results_reader,
)

__all__ = [
    "V1ResultsReader",
    "JsonV1ResultsReader",
    "SqlV1ResultsReader",
    "BigQueryV1ResultsReader",
    "get_v1_results_reader",
]
