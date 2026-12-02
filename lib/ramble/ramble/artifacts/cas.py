# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Content-Addressed Store (CAS) with 2-level SHA-256 fanout & atomic writes (ADR-12).

Layout: `<cas_root>/sha256/<hex[0:2]>/<hex[2:4]>/<full_64_hex>`
Hard ADR-15 rule: Python 3.10+ stdlib only.
"""

from __future__ import annotations

import errno
import hashlib
import os
import shutil
from datetime import datetime
from pathlib import Path

from ramble.ir.ids import generate_ulid
from ramble.state.models import utc_now

_CHUNK_BYTES = 1024 * 1024  # 1 MiB streaming buffer


def normalize_sha256_hex(digest: str) -> str:
    """Strip optional `sha256:` or `cas://sha256/` prefix and validate 64-hex string."""
    val = digest.strip()
    if val.startswith("cas://sha256/"):
        val = val[len("cas://sha256/") :]
    elif val.startswith("cas:sha256:"):
        val = val[len("cas:sha256:") :]
    elif val.startswith("sha256:"):
        val = val[len("sha256:") :]
    val = val.lower()
    if len(val) != 64 or any(c not in "0123456789abcdef" for c in val):
        raise ValueError(f"Invalid SHA-256 hex digest: {digest!r}")
    return val


class CASStore:
    """Local/shared-FS Content-Addressed Store (256x256 sharded SHA-256)."""

    def __init__(self, root: Path | str) -> None:
        self._root = Path(root).expanduser().resolve()
        (self._root / "sha256").mkdir(parents=True, exist_ok=True)
        (self._root / "tmp").mkdir(parents=True, exist_ok=True)

    @property
    def root(self) -> Path:
        return self._root

    def path_for(self, sha256_hex: str) -> Path:
        digest = normalize_sha256_hex(sha256_hex)
        return self._root / "sha256" / digest[:2] / digest[2:4] / digest

    def uri_for(self, sha256_hex: str) -> str:
        return f"cas://sha256/{normalize_sha256_hex(sha256_hex)}"

    def exists(self, sha256_hex: str) -> bool:
        return self.path_for(sha256_hex).is_file()

    def put(self, source: Path | bytes) -> tuple[str, int, Path]:
        """Atomically stream-hash and deduplicate `source` into CAS.

        Returns `(sha256_hex, size_bytes, blob_path)`.
        """
        tmp_dir = self._root / "tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = tmp_dir / f".put.{generate_ulid()}.{os.getpid()}"
        hasher = hashlib.sha256()
        total_bytes = 0

        try:
            with open(tmp_path, "wb") as out_fh:
                if isinstance(source, (bytes, bytearray, memoryview)):
                    raw = bytes(source)
                    hasher.update(raw)
                    out_fh.write(raw)
                    total_bytes = len(raw)
                else:
                    src_path = Path(source)
                    with open(src_path, "rb") as in_fh:
                        while True:
                            chunk = in_fh.read(_CHUNK_BYTES)
                            if not chunk:
                                break
                            hasher.update(chunk)
                            out_fh.write(chunk)
                            total_bytes += len(chunk)
                out_fh.flush()
                os.fsync(out_fh.fileno())

            digest = hasher.hexdigest()
            target = self.path_for(digest)
            if target.exists():
                # Identical content already exists -> unlink temp file immediately
                tmp_path.unlink(missing_ok=True)
                return digest, total_bytes, target

            target.parent.mkdir(parents=True, exist_ok=True)
            os.chmod(tmp_path, 0o444)
            os.replace(str(tmp_path), str(target))
            return digest, total_bytes, target
        except Exception:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise

    def get(self, sha256_hex: str) -> bytes:
        path = self.path_for(sha256_hex)
        if not path.is_file():
            raise FileNotFoundError(f"CAS blob not found: {sha256_hex}")
        return path.read_bytes()

    def verify(self, sha256_hex: str) -> bool:
        digest = normalize_sha256_hex(sha256_hex)
        path = self.path_for(digest)
        if not path.is_file():
            return False
        hasher = hashlib.sha256()
        with open(path, "rb") as fh:
            while True:
                chunk = fh.read(_CHUNK_BYTES)
                if not chunk:
                    break
                hasher.update(chunk)
        return hasher.hexdigest() == digest

    def materialize(
        self,
        sha256_hex: str,
        dest: Path | str,
        *,
        prefer_link: bool = True,
    ) -> Path:
        """Materialize a CAS blob to `dest`, preferring zero-copy hardlink on same mount."""
        src = self.path_for(sha256_hex)
        if not src.is_file():
            raise FileNotFoundError(f"CAS blob not found: {sha256_hex}")
        dst = Path(dest)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() or dst.is_symlink():
            dst.unlink()

        if prefer_link:
            try:
                os.link(str(src), str(dst))
                return dst
            except OSError as exc:
                if exc.errno not in (errno.EXDEV, errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP):
                    raise
        shutil.copy2(str(src), str(dst))
        return dst

    def gc(
        self,
        referenced_digests: set[str],
        *,
        grace_period_sec: float = 7 * 86400.0,
        now: datetime | None = None,
        dry_run: bool = False,
    ) -> list[str]:
        """Mark-and-sweep unreferenced CAS blobs older than `grace_period_sec`."""
        normalized_refs = {normalize_sha256_hex(d) for d in referenced_digests}
        ref_now = (now or utc_now()).timestamp()
        sha_root = self._root / "sha256"
        removed: list[str] = []
        if not sha_root.exists():
            return removed
        for root_dir, _, files in os.walk(sha_root):
            for fname in sorted(files):
                if len(fname) != 64:
                    continue
                if fname in normalized_refs:
                    continue
                fpath = Path(root_dir) / fname
                try:
                    age = ref_now - fpath.stat().st_mtime
                except OSError:
                    continue
                if age < grace_period_sec:
                    continue
                removed.append(fname)
                if not dry_run:
                    try:
                        os.chmod(fpath, 0o644)
                        fpath.unlink()
                    except OSError:
                        pass
        return removed


__all__ = ["normalize_sha256_hex", "CASStore"]
