# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Zero-copy fast fingerprinting for Reference artifacts (RFC 002 Section 7.3).

Supports all 7 canonical schemes:
- `sha256`: `sha256:<64-hex>`
- `stat_manifest`: `stat_v1:sha256:<64-hex>` (bounded tree walk, `max_stat_entries=10_000`)
- `gcs_generation`: `gcs_gen:<generation>:crc32c:<b64>` (or `gcs_prefix_v1:sha256:<hex>`)
- `s3_etag`: `s3_etag:<etag>:ver:<version_id_or_none>`
- `az_etag`: `az_etag:<etag>:ver:<version_id_or_none>`
- `hf_sha`: `hf_sha:<repo_id>@<40-hex-commit-sha>:<subpath>`
- `croissant`: `croissant:sha256:<64-hex>` (with `sc:distribution` validation + optional CAS cache)

Hard ADR-15 rule: Python 3.10+ stdlib only (optional cloud SDKs lazy-imported).
"""

from __future__ import annotations

import hashlib
import json
import operator
import os
import re
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from ramble.artifacts.protocol import FingerprintScheme
from ramble.ir.canonical import canonical_json_bytes

_CHUNK_BYTES = 1024 * 1024
_DEFAULT_SAMPLE_BYTES = 65536
_DEFAULT_SAMPLE_FILES = 16
_HF_URI_RE = re.compile(r"^hf://([^/@]+/[^/@]+)(?:@([^/]+))?(?:/(.*))?$")


def uri_to_local_path(uri: str | Path) -> Path | None:
    """Convert a `file://` URI or bare local path to a resolved `Path`, or None if remote."""
    if isinstance(uri, Path):
        return uri.expanduser().resolve()
    text = str(uri).strip()
    parsed = urlparse(text)
    if parsed.scheme in ("", "file"):
        raw = unquote(parsed.path) if parsed.scheme == "file" else text
        return Path(raw).expanduser().resolve()
    return None


def compute_sha256_file(path: Path | str) -> tuple[str, int]:
    """Compute streaming SHA-256 digest (`sha256:<64-hex>`) and size in bytes for a file."""
    target = Path(path)
    hasher = hashlib.sha256()
    total = 0
    with open(target, "rb") as fh:
        while True:
            chunk = fh.read(_CHUNK_BYTES)
            if not chunk:
                break
            hasher.update(chunk)
            total += len(chunk)
    return f"sha256:{hasher.hexdigest()}", total


def _sample_file_head_tail(path: Path, size_bytes: int, sample_bytes: int) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as fh:
        if size_bytes <= sample_bytes * 2:
            hasher.update(fh.read())
        else:
            hasher.update(fh.read(sample_bytes))
            fh.seek(max(0, size_bytes - sample_bytes))
            hasher.update(fh.read(sample_bytes))
    return hasher.hexdigest()


def compute_stat_manifest(
    path: Path | str,
    *,
    max_stat_entries: int = 10_000,
    sample_files: int = _DEFAULT_SAMPLE_FILES,
    sample_bytes: int = _DEFAULT_SAMPLE_BYTES,
) -> tuple[str, int]:
    """Compute bounded Lustre-safe `stat_v1:sha256:<64-hex>` fingerprint and total bytes.

    - Single file: hashes `(name, size, mtime_ns, mode)` + head/tail 64 KiB sample.
    - Directory: deterministic sorted tree walk capped at `max_stat_entries` (switching to
      top-level directory stat + entry count summary above cap to avoid Lustre MDS storms),
      plus head/tail 64 KiB sample digests for up to `sample_files` largest files.
    """
    target = Path(path).expanduser().resolve()
    if not target.exists():
        raise FileNotFoundError(f"Artifact path does not exist: {target}")

    if target.is_file():
        st = target.stat()
        sample_hex = _sample_file_head_tail(target, st.st_size, sample_bytes)
        manifest: dict[str, Any] = {
            "scheme": "stat_v1",
            "kind": "file",
            "name": target.name,
            "size_bytes": st.st_size,
            "mtime_ns": st.st_mtime_ns,
            "mode": st.st_mode,
            "sample_sha256": sample_hex,
        }
        digest = hashlib.sha256(canonical_json_bytes(manifest)).hexdigest()
        return f"stat_v1:sha256:{digest}", st.st_size

    entries: list[tuple[str, int, int, int, Path]] = []
    capped = False
    total_bytes = 0
    for root_dir, dirs, files in os.walk(target):
        dirs.sort()
        files.sort()
        root_path = Path(root_dir)
        for fname in files:
            fpath = root_path / fname
            try:
                st = fpath.stat()
            except OSError:
                continue
            rel = fpath.relative_to(target).as_posix()
            entries.append((rel, st.st_size, st.st_mtime_ns, st.st_mode, fpath))
            total_bytes += st.st_size
            if len(entries) >= max_stat_entries:
                capped = True
                break
        if capped:
            break

    if capped:
        top_st = target.stat()
        top_entries = sorted(p.name for p in target.iterdir())
        summary_doc: dict[str, Any] = {
            "scheme": "stat_v1",
            "kind": "dir_capped",
            "max_stat_entries": max_stat_entries,
            "top_mtime_ns": top_st.st_mtime_ns,
            "top_mode": top_st.st_mode,
            "top_entry_count": len(top_entries),
            "top_entries_sample": top_entries[:256],
            "sampled_file_count": len(entries),
            "sampled_total_bytes": total_bytes,
        }
        digest = hashlib.sha256(canonical_json_bytes(summary_doc)).hexdigest()
        return f"stat_v1:sha256:{digest}", total_bytes

    entries.sort(key=operator.itemgetter(0))
    # Sample head+tail 64 KiB of up to `sample_files` largest files (tie-broken by relpath)
    largest = sorted(entries, key=lambda e: (-e[1], e[0]))[:sample_files]
    samples = {
        rel: _sample_file_head_tail(fpath, sz, sample_bytes) for rel, sz, _, _, fpath in largest
    }
    dir_manifest: dict[str, Any] = {
        "scheme": "stat_v1",
        "kind": "dir",
        "entries": [[rel, sz, mtime_ns, mode] for rel, sz, mtime_ns, mode, _ in entries],
        "samples": samples,
    }
    digest = hashlib.sha256(canonical_json_bytes(dir_manifest)).hexdigest()
    return f"stat_v1:sha256:{digest}", total_bytes


def validate_croissant_document(doc: Mapping[str, Any]) -> tuple[list[dict[str, Any]], int | None]:
    """Validate minimal MLCommons Croissant JSON-LD (`distribution` / `sc:distribution`)."""
    if not isinstance(doc, Mapping):
        raise ValueError("Croissant document must be a JSON object")
    dist = doc.get("distribution") or doc.get("sc:distribution")
    if dist is None:
        raise ValueError("Croissant manifest missing required 'distribution' / 'sc:distribution'")
    items = [dist] if isinstance(dist, Mapping) else list(dist)
    total_size = 0
    has_size = False
    validated: list[dict[str, Any]] = []
    for entry in items:
        if not isinstance(entry, Mapping):
            raise ValueError("Croissant distribution entries must be JSON objects")
        etype = entry.get("@type", "")
        if etype and etype not in (
            "cr:FileObject",
            "cr:FileSet",
            "sc:FileObject",
            "sc:FileSet",
            "FileObject",
            "FileSet",
        ):
            # Allow list types as well
            if not (
                isinstance(etype, list)
                and any("FileObject" in str(t) or "FileSet" in str(t) for t in etype)
            ):
                raise ValueError(f"Unsupported Croissant distribution @type: {etype!r}")
        if "contentSize" in entry:
            raw_sz = str(entry["contentSize"]).strip().split()[0]
            try:
                total_size += int(raw_sz)
                has_size = True
            except ValueError:
                pass
        validated.append(dict(entry))
    return validated, (total_size if has_size else None)


def compute_croissant_fingerprint(
    croissant_uri: str,
    *,
    croissant_fetcher: Callable[[str], bytes] | None = None,
    cas_put_fn: Callable[[bytes], str] | None = None,
) -> tuple[str, int | None, dict[str, Any]]:
    """Compute `croissant:sha256:<64-hex>` over canonical Croissant JSON-LD and validate it."""
    if croissant_fetcher is not None:
        raw = croissant_fetcher(croissant_uri)
    else:
        local = uri_to_local_path(croissant_uri)
        if local is None:
            raise ValueError(
                f"Remote croissant_uri {croissant_uri!r} requires a croissant_fetcher"
            )
        raw = local.read_bytes()

    doc = json.loads(raw.decode("utf-8"))
    _, total_size = validate_croissant_document(doc)
    canonical_bytes = canonical_json_bytes(doc)
    digest = hashlib.sha256(canonical_bytes).hexdigest()
    if cas_put_fn is not None:
        cas_put_fn(canonical_bytes)
    return f"croissant:sha256:{digest}", total_size, doc


def format_gcs_fingerprint(meta: Mapping[str, Any]) -> tuple[str, int | None]:
    """Format GCS object or prefix metadata into canonical `gcs_generation` fingerprint."""
    if "prefix_entries" in meta:
        entries = sorted(
            (str(e["name"]), str(e["generation"]), int(e.get("size", 0)))
            for e in meta["prefix_entries"]
        )
        digest = hashlib.sha256(canonical_json_bytes(entries)).hexdigest()
        total = sum(e[2] for e in entries)
        return f"gcs_prefix_v1:sha256:{digest}", total
    generation = str(meta["generation"])
    crc32c = str(meta.get("crc32c", ""))
    size = int(meta["size"]) if meta.get("size") is not None else None
    return f"gcs_gen:{generation}:crc32c:{crc32c}", size


def format_s3_fingerprint(meta: Mapping[str, Any]) -> tuple[str, int | None]:
    """Format S3 HeadObject metadata into canonical `s3_etag` fingerprint (preserves multipart)."""
    etag = str(meta["etag"]).strip('"')
    ver = str(meta["version_id"]) if meta.get("version_id") else "none"
    size = int(meta["size"]) if meta.get("size") is not None else None
    return f"s3_etag:{etag}:ver:{ver}", size


def format_azure_fingerprint(meta: Mapping[str, Any]) -> tuple[str, int | None]:
    """Format Azure GetBlobProperties metadata into canonical `az_etag` fingerprint."""
    etag = str(meta["etag"]).strip('"')
    ver = str(meta["version_id"]) if meta.get("version_id") else "none"
    size = int(meta["size"]) if meta.get("size") is not None else None
    return f"az_etag:{etag}:ver:{ver}", size


def format_hf_fingerprint(uri: str, meta: Mapping[str, Any]) -> tuple[str, int | None]:
    """Format HuggingFace Hub metadata into canonical `hf_sha` fingerprint."""
    m = _HF_URI_RE.match(uri)
    repo_id = str(meta.get("repo_id") or (m.group(1) if m else ""))
    commit_sha = str(meta["commit_sha"]).lower()
    subpath = str(meta.get("subpath") if "subpath" in meta else (m.group(3) or "" if m else ""))
    size = int(meta["size"]) if meta.get("size") is not None else None
    return f"hf_sha:{repo_id}@{commit_sha}:{subpath}", size


RemoteMetadataResolver = Callable[[str], Mapping[str, Any]]


def _resolve_hf_local_cache(uri: str) -> Mapping[str, Any] | None:
    m = _HF_URI_RE.match(uri)
    if not m:
        return None
    repo_id, rev, subpath = m.group(1), m.group(2) or "main", m.group(3) or ""
    if re.fullmatch(r"[0-9a-f]{40}", rev.lower()):
        return {"repo_id": repo_id, "commit_sha": rev.lower(), "subpath": subpath, "size": None}
    hub_cache = Path(
        os.environ.get("HF_HUB_CACHE", Path.home() / ".cache" / "huggingface" / "hub")
    )
    ref_file = hub_cache / f"models--{repo_id.replace('/', '--')}" / "refs" / rev
    if not ref_file.is_file():
        ref_file = hub_cache / f"datasets--{repo_id.replace('/', '--')}" / "refs" / rev
    if ref_file.is_file():
        sha = ref_file.read_text(encoding="utf-8").strip()
        if sha:
            return {"repo_id": repo_id, "commit_sha": sha, "subpath": subpath, "size": None}
    return None


def compute_fast_fingerprint(
    uri: str,
    *,
    croissant_uri: str | None = None,
    max_stat_entries: int = 10_000,
    remote_metadata_resolver: RemoteMetadataResolver | None = None,
    croissant_fetcher: Callable[[str], bytes] | None = None,
    cas_put_fn: Callable[[bytes], str] | None = None,
    force_full_sha256: bool = False,
) -> tuple[FingerprintScheme, str, int | None]:
    """Compute zero-copy fast fingerprint `(scheme, fingerprint, size_bytes)` for `uri`."""
    if croissant_uri is not None:
        fp, size_bytes, _ = compute_croissant_fingerprint(
            croissant_uri,
            croissant_fetcher=croissant_fetcher,
            cas_put_fn=cas_put_fn,
        )
        return "croissant", fp, size_bytes

    parsed = urlparse(uri)
    scheme = parsed.scheme.lower()

    if scheme in ("", "file"):
        local_path = uri_to_local_path(uri)
        if local_path is None:
            raise ValueError(f"Invalid local URI: {uri!r}")
        if force_full_sha256 and local_path.is_file():
            fp, size_bytes = compute_sha256_file(local_path)
            return "sha256", fp, size_bytes
        fp, size_bytes = compute_stat_manifest(local_path, max_stat_entries=max_stat_entries)
        return "stat_manifest", fp, size_bytes

    if scheme == "gs":
        if remote_metadata_resolver is not None:
            meta = remote_metadata_resolver(uri)
        else:
            meta = _head_gcs_object(parsed.netloc, parsed.path.lstrip("/"))
        fp, size_bytes = format_gcs_fingerprint(meta)
        return "gcs_generation", fp, size_bytes

    if scheme == "s3":
        if remote_metadata_resolver is not None:
            meta = remote_metadata_resolver(uri)
        else:
            meta = _head_s3_object(parsed.netloc, parsed.path.lstrip("/"))
        fp, size_bytes = format_s3_fingerprint(meta)
        return "s3_etag", fp, size_bytes

    if scheme in ("az", "abfs"):
        if remote_metadata_resolver is None:
            raise ValueError(
                f"Azure fingerprinting for {uri!r} requires remote_metadata_resolver or "
                "azure-storage-blob client configuration"
            )
        meta = remote_metadata_resolver(uri)
        fp, size_bytes = format_azure_fingerprint(meta)
        return "az_etag", fp, size_bytes

    if scheme == "hf":
        meta_opt = (
            remote_metadata_resolver(uri)
            if remote_metadata_resolver is not None
            else _resolve_hf_local_cache(uri)
        )
        if meta_opt is None:
            raise ValueError(
                f"Cannot resolve HuggingFace commit SHA for {uri!r} without local cache "
                "or remote_metadata_resolver"
            )
        fp, size_bytes = format_hf_fingerprint(uri, meta_opt)
        return "hf_sha", fp, size_bytes

    raise ValueError(f"Unsupported artifact URI scheme {scheme!r} in {uri!r}")


def _head_gcs_object(bucket_name: str, blob_name: str) -> Mapping[str, Any]:
    try:
        from google.cloud import storage  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "GCS fast fingerprinting requires `google-cloud-storage` (install ramble[cloud])"
        ) from exc
    client = storage.Client()
    bucket = client.bucket(bucket_name)
    blob = bucket.get_blob(blob_name)
    if blob is None:
        raise FileNotFoundError(f"GCS object not found: gs://{bucket_name}/{blob_name}")
    return {
        "generation": str(blob.generation),
        "crc32c": str(blob.crc32c or ""),
        "size": blob.size,
    }


def _head_s3_object(bucket_name: str, key: str) -> Mapping[str, Any]:
    try:
        import boto3  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "S3 fast fingerprinting requires `boto3` (install ramble[cloud])"
        ) from exc
    client = boto3.client("s3")
    resp = client.head_object(Bucket=bucket_name, Key=key)
    return {
        "etag": str(resp.get("ETag", "")).strip('"'),
        "version_id": resp.get("VersionId"),
        "size": resp.get("ContentLength"),
    }


__all__ = [
    "RemoteMetadataResolver",
    "uri_to_local_path",
    "compute_sha256_file",
    "compute_stat_manifest",
    "validate_croissant_document",
    "compute_croissant_fingerprint",
    "format_gcs_fingerprint",
    "format_s3_fingerprint",
    "format_azure_fingerprint",
    "format_hf_fingerprint",
    "compute_fast_fingerprint",
]
