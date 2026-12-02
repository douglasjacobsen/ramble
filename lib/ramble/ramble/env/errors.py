# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Exception hierarchy for the Ramble 2.0 nested environment stack (`ramble.env`)."""

from __future__ import annotations

from ramble.error import RambleError


class RambleEnvironmentError(RambleError):
    """Base error for Ramble 2.0 environment stack operations."""


class EnvironmentConflictError(RambleEnvironmentError, ValueError):
    """Raised on conflicting mounts, nested containers, or incompatible layer specs."""


class EnvironmentValidationError(RambleEnvironmentError, ValueError):
    """Raised when an EnvironmentStack or LayerIR fails spec or role validation."""


class EnvironmentResolutionError(RambleEnvironmentError):
    """Raised when resolving or locking an EnvironmentLayer fails."""


class EnvironmentMaterializationError(RambleEnvironmentError):
    """Raised when materializing a locked EnvironmentStack fails."""
