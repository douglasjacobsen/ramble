# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Pluggable out-of-band async TelemetrySinks (`ramble.track.sinks`)."""

from __future__ import annotations

from ramble.track.sinks.aim import AimSink, deterministic_aim_run_hash
from ramble.track.sinks.bigquery_lakehouse import (
    V1_TABLES,
    BigQueryLakehouseSink,
    V1UriCollisionError,
    check_v1_uri_collision,
)
from ramble.track.sinks.mlflow import MLFLOW_MAX_BATCH_METRICS, MlflowSink
from ramble.track.sinks.prometheus import (
    FORBIDDEN_HIGH_CARDINALITY_LABELS,
    PrometheusSink,
)
from ramble.track.sinks.protocol import (
    SinkCheckpoint,
    TelemetrySink,
    TelemetrySinkBase,
)
from ramble.track.sinks.runner import (
    BUILTIN_SINKS,
    SINK_ENTRY_POINT_GROUP,
    SinkSyncRunner,
    load_sink,
)
from ramble.track.sinks.v1_uploader import V1UploaderSink
from ramble.track.sinks.wandb import WandbSink

__all__ = [
    "SinkCheckpoint",
    "TelemetrySink",
    "TelemetrySinkBase",
    "SINK_ENTRY_POINT_GROUP",
    "BUILTIN_SINKS",
    "load_sink",
    "SinkSyncRunner",
    "V1UploaderSink",
    "V1_TABLES",
    "V1UriCollisionError",
    "check_v1_uri_collision",
    "BigQueryLakehouseSink",
    "MLFLOW_MAX_BATCH_METRICS",
    "MlflowSink",
    "deterministic_aim_run_hash",
    "AimSink",
    "WandbSink",
    "FORBIDDEN_HIGH_CARDINALITY_LABELS",
    "PrometheusSink",
]
