# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Stdlib-only zipapp packager for `ramble-runtime.pyz` (ADR-15)."""

from __future__ import annotations

import shutil
import tempfile
import zipapp
from pathlib import Path


def build_runtime_pyz(
    output_path: str | Path,
    *,
    interpreter: str = "/usr/bin/env python3",
    compressed: bool = True,
) -> Path:
    """Package `ramble.runtime` into a self-contained zero-dependency `ramble-runtime.pyz`.

    The resulting zipapp runs cleanly under `python3 -I -S ramble-runtime.pyz <subcommand>`
    with zero site-packages and zero external Ramble installation on compute nodes.
    """
    runtime_dir = Path(__file__).resolve().parent
    attempt_runner_src = runtime_dir / "attempt_runner.py"
    if not attempt_runner_src.is_file():
        raise FileNotFoundError(f"Missing runtime source module: {attempt_runner_src}")

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="ramble_runtime_zipapp_") as tmp_dir:
        stage_root = Path(tmp_dir)
        pkg_dir = stage_root / "ramble_runtime"
        pkg_dir.mkdir(parents=True, exist_ok=True)

        shutil.copy2(attempt_runner_src, pkg_dir / "attempt_runner.py")
        (pkg_dir / "__init__.py").write_text(
            '"""Self-contained compute-node runtime package (ADR-15 stdlib-only)."""\n'
            "from .attempt_runner import (\n"
            "    ALLOWED_COMPUTE_EVENTS,\n"
            "    FORBIDDEN_TERMINAL_EVENTS,\n"
            "    SCHEMA_VERSION,\n"
            "    AttemptEventEmitter,\n"
            "    AttemptRunResult,\n"
            "    AttemptRunner,\n"
            "    commit_checkpoint_marker,\n"
            "    flush_telemetry,\n"
            "    generate_uuidv7,\n"
            "    main,\n"
            "    register_artifacts,\n"
            "    resolve_latest_checkpoint,\n"
            "    wait_ready,\n"
            ")\n",
            encoding="utf-8",
        )
        (stage_root / "__main__.py").write_text(
            "from ramble_runtime.attempt_runner import main\n\n"
            'if __name__ == "__main__":\n'
            "    raise SystemExit(main())\n",
            encoding="utf-8",
        )

        zipapp.create_archive(
            source=stage_root,
            target=target,
            interpreter=interpreter,
            compressed=compressed,
        )

    return target
