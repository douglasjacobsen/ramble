# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Concrete multi-backend `ExecutionPlan` compilers (`slurm`, `flux`, `local`, `k8s`)."""

from __future__ import annotations

from ramble.execution.compilers.base import CompiledArtifact, ExecutionPlanCompiler
from ramble.execution.compilers.cloud_batch import CloudBatchCompiler
from ramble.execution.compilers.flux import FluxCompiler
from ramble.execution.compilers.k8s import (
    KubernetesCompiler,
    KubernetesJobSetCompiler,
    KubernetesMPIJobCompiler,
    KubernetesPyTorchJobCompiler,
    build_advisory_node_patch,
)
from ramble.execution.compilers.local import LocalCompiler
from ramble.execution.compilers.slurm import SlurmCompiler, SlurmPyxisCompiler

BUILTIN_COMPILERS: dict[str, type[ExecutionPlanCompiler]] = {
    "slurm": SlurmCompiler,
    "slurm_pyxis": SlurmPyxisCompiler,
    "flux": FluxCompiler,
    "local": LocalCompiler,
    "k8s_jobset": KubernetesJobSetCompiler,
    "k8s_pytorchjob": KubernetesPyTorchJobCompiler,
    "k8s_mpijob": KubernetesMPIJobCompiler,
    "cloud_batch": CloudBatchCompiler,
}

__all__ = [
    "BUILTIN_COMPILERS",
    "CloudBatchCompiler",
    "CompiledArtifact",
    "ExecutionPlanCompiler",
    "FluxCompiler",
    "KubernetesCompiler",
    "KubernetesJobSetCompiler",
    "KubernetesMPIJobCompiler",
    "KubernetesPyTorchJobCompiler",
    "LocalCompiler",
    "SlurmCompiler",
    "SlurmPyxisCompiler",
    "build_advisory_node_patch",
]
