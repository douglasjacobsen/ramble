# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Built-in concrete `EnvironmentLayer` implementations (ADR-08)."""

from __future__ import annotations

from ramble.env.layers.base import BaseEnvironmentLayer, EnvironmentLayer
from ramble.env.layers.container import ContainerLayer
from ramble.env.layers.git_overlay import GitOverlayLayer
from ramble.env.layers.host_fabric import HostFabricLayer
from ramble.env.layers.modules import EessiLayer, ModuleLayer, ModulesLayer
from ramble.env.layers.python import (
    PipPythonLayer,
    PythonPipLayer,
    PythonUvLayer,
    UvPythonLayer,
)
from ramble.env.layers.spack import SpackLayer
from ramble.env.layers.user_managed import UserManagedLayer
from ramble.ir import LayerKind

BUILTIN_LAYERS_BY_KIND: dict[LayerKind, type[BaseEnvironmentLayer]] = {
    LayerKind.USER_MANAGED: UserManagedLayer,
    LayerKind.SPACK: SpackLayer,
    LayerKind.CONTAINER: ContainerLayer,
    LayerKind.MODULES: ModulesLayer,
    LayerKind.EESSI: EessiLayer,
    LayerKind.HOST_FABRIC: HostFabricLayer,
    LayerKind.PYTHON_PIP: PythonPipLayer,
    LayerKind.PYTHON_UV: PythonUvLayer,
    LayerKind.GIT_OVERLAY: GitOverlayLayer,
}

__all__ = [
    "BUILTIN_LAYERS_BY_KIND",
    "BaseEnvironmentLayer",
    "ContainerLayer",
    "EessiLayer",
    "EnvironmentLayer",
    "GitOverlayLayer",
    "HostFabricLayer",
    "ModuleLayer",
    "ModulesLayer",
    "PipPythonLayer",
    "PythonPipLayer",
    "PythonUvLayer",
    "SpackLayer",
    "UserManagedLayer",
    "UvPythonLayer",
]
