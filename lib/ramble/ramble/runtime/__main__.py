# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Module entrypoint for `python3 -m ramble.runtime`."""

from __future__ import annotations

from .attempt_runner import main

if __name__ == "__main__":
    raise SystemExit(main())
