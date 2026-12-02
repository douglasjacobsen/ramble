# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Built-in `optuna` searcher entry point (`ramble.searchers:optuna`)."""

from __future__ import annotations

from ramble.campaign.policies import OptunaSearcher

__all__ = ["OptunaSearcher"]
