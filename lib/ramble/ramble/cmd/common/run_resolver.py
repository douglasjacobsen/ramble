# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Shared run-target and lakehouse path resolution helpers for Ramble 2.0 CLI commands."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import ramble.workspace
from ramble.util.logger import logger


def resolve_lakehouse_root(explicit: Optional[str]) -> Path:
    """Resolve a Result Lakehouse directory from CLI flag, active workspace, or CWD."""
    if explicit:
        path = Path(explicit).expanduser().resolve()
        ws_lh = path / ".ramble" / "lakehouse"
        if (
            ws_lh.is_dir()
            and not (path / "tables").is_dir()
            and not (path / "_catalog").is_dir()
            and not (path / "runs").is_dir()
        ):
            return ws_lh
        return path

    ws = ramble.workspace.active_workspace()
    if ws is not None:
        return Path(ws.root).expanduser().resolve() / ".ramble" / "lakehouse"

    cwd_lh = Path(".").resolve() / ".ramble" / "lakehouse"
    if cwd_lh.is_dir():
        return cwd_lh

    return Path(".").resolve()


def discover_default_lakehouse_root() -> Optional[Path]:
    """Return an existing default lakehouse directory (active workspace or CWD), or None."""
    ws = ramble.workspace.active_workspace()
    if ws is not None:
        ws_lh = Path(ws.root).expanduser().resolve() / ".ramble" / "lakehouse"
        return ws_lh if ws_lh.is_dir() else None

    cwd_lh = Path(".").resolve() / ".ramble" / "lakehouse"
    if cwd_lh.is_dir():
        return cwd_lh

    return None


def resolve_cas_root(lakehouse_root: Path, explicit: Optional[str] = None) -> Path:
    """Resolve an artifact CAS root directory relative to a Result Lakehouse."""
    if explicit:
        return Path(explicit).expanduser().resolve()
    for cand in (
        lakehouse_root / "artifacts_cas",
        lakehouse_root / "cas",
        lakehouse_root.parent / "artifacts_cas",
        lakehouse_root.parent / "cas",
    ):
        if cand.is_dir():
            return cand
    return lakehouse_root / "artifacts_cas"


def resolve_active_campaign_id(lakehouse_root: Path) -> Optional[str]:
    """Return active campaign_id from `<ws>/.ramble/ir/campaign.ir.json` when available."""
    ramble_dir = lakehouse_root.parent
    if ramble_dir.name != ".ramble":
        return None
    ir_path = ramble_dir / "ir" / "campaign.ir.json"
    if not ir_path.is_file():
        return None
    try:
        raw = json.loads(ir_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if isinstance(raw, dict):
        cid = raw.get("campaign_id")
        if isinstance(cid, str) and cid.strip():
            return cid.strip()
    return None


def _format_candidate_lines(rows: Sequence[Dict[str, Any]], max_show: int = 20) -> str:
    lines: List[str] = []
    for row in rows[:max_show]:
        rid = str(row.get("run_id") or "")
        exp_name = str(row.get("experiment_name") or row.get("workload") or "")
        cid = str(row.get("campaign_id") or "")
        status = str(row.get("status") or "")
        meta_parts: List[str] = []
        if exp_name:
            meta_parts.append(f"experiment={exp_name}")
        if cid:
            meta_parts.append(f"campaign={cid}")
        if status:
            meta_parts.append(f"status={status}")
        suffix = f" ({', '.join(meta_parts)})" if meta_parts else ""
        lines.append(f"  - {rid}{suffix}")
    if len(rows) > max_show:
        lines.append(f"  ... and {len(rows) - max_show} more")
    return "\n".join(lines)


def _deduplicate_latest_runs(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Keep the latest row per `(campaign_id, run_id)` sorted deterministically."""
    latest: Dict[Tuple[str, str], Tuple[str, int, Dict[str, Any]]] = {}
    for idx, row in enumerate(rows):
        rid = str(row.get("run_id") or "")
        if not rid:
            continue
        cid = str(row.get("campaign_id") or "")
        ts = str(row.get("updated_at") or "")
        key = (cid, rid)
        prev = latest.get(key)
        if prev is None or (ts, idx) >= (prev[0], prev[1]):
            latest[key] = (ts, idx, dict(row))
    return sorted(
        (entry[2] for entry in latest.values()),
        key=lambda r: (str(r.get("run_id") or ""), str(r.get("campaign_id") or "")),
    )


def _match_in_rows(
    target: str,
    rows: Sequence[Dict[str, Any]],
) -> Tuple[Optional[str], Optional[str]]:
    """Try matching `target` inside `rows` (exact run_id -> experiment_name -> prefix).

    Returns `(resolved_run_id, ambiguity_error_message)`.
    If neither matches, returns `(None, None)`.
    """
    # 1. Exact run_id match
    exact_id = [r for r in rows if str(r.get("run_id") or "") == target]
    if len(exact_id) == 1:
        return str(exact_id[0]["run_id"]), None
    if len(exact_id) > 1:
        distinct_rids = {str(r["run_id"]) for r in exact_id}
        if len(distinct_rids) == 1:
            return target, None
        return (
            None,
            f"Ambiguous run_id {target!r} matched {len(exact_id)} runs:\n"
            f"{_format_candidate_lines(exact_id)}",
        )

    # 2. Exact experiment_name match
    exact_name = [r for r in rows if str(r.get("experiment_name") or "") == target]
    if len(exact_name) == 1:
        return str(exact_name[0]["run_id"]), None
    if len(exact_name) > 1:
        return (
            None,
            f"Ambiguous experiment name {target!r} matched {len(exact_name)} runs:\n"
            f"{_format_candidate_lines(exact_name)}\n"
            "Specify a full run_id or a longer unique prefix.",
        )

    # 3. Unique run_id prefix match
    if target:
        prefix_matches = [r for r in rows if str(r.get("run_id") or "").startswith(target)]
        if len(prefix_matches) == 1:
            return str(prefix_matches[0]["run_id"]), None
        if len(prefix_matches) > 1:
            return (
                None,
                f"Ambiguous run_id prefix {target!r} matched {len(prefix_matches)} runs:\n"
                f"{_format_candidate_lines(prefix_matches)}\n"
                "Specify a full run_id or a longer unique prefix.",
            )

    return None, None


def _query_runs_for_resolution(catalog: Any, *, all_campaigns: bool) -> List[Dict[str, Any]]:
    if not all_campaigns:
        try:
            rows = catalog.query(
                "SELECT run_id, campaign_id, experiment_name, workload, status, updated_at "
                "FROM v_active_runs"
            )
            return _deduplicate_latest_runs(rows)
        except Exception:
            rows = catalog.query(
                "SELECT run_id, campaign_id, experiment_name, workload, status, updated_at "
                "FROM runs"
            )
            deduped = _deduplicate_latest_runs(rows)
            return [r for r in deduped if str(r.get("status") or "").upper() != "CANCELED"]

    rows = catalog.query(
        "SELECT run_id, campaign_id, experiment_name, workload, status, updated_at FROM runs"
    )
    return _deduplicate_latest_runs(rows)


def resolve_run_target(
    target: str,
    lakehouse_root: Path,
    *,
    campaign_id: Optional[str] = None,
    all_campaigns: bool = False,
    prefer_duckdb: bool = True,
    catalog: Any = None,
) -> str:
    """Resolve a user-supplied run target to a canonical `run_id` in the Lakehouse.

    Resolution order:
      1. Exact `run_id` match
      2. Exact `experiment_name` match (error listing candidates if ambiguous)
      3. Unique `run_id` prefix match (error listing candidates if ambiguous)

    When `all_campaigns=False` (default), queries active non-`CANCELED` runs (`v_active_runs`)
    and scopes matching to explicit `campaign_id` (or the workspace's active `campaign_id` from
    `.ramble/ir/campaign.ir.json`) first, only falling back to other non-`CANCELED` campaigns for
    an exact `run_id` match.
    """
    from ramble.lakehouse import LakehouseCatalog

    cat = (
        catalog
        if catalog is not None
        else LakehouseCatalog(lakehouse_root, prefer_duckdb=prefer_duckdb)
    )
    unique_rows = _query_runs_for_resolution(cat, all_campaigns=all_campaigns)
    if not unique_rows:
        logger.die(f"Run {target!r} not found in lakehouse at {lakehouse_root}")

    if campaign_id is not None:
        scoped_rows = [r for r in unique_rows if str(r.get("campaign_id") or "") == campaign_id]
        if not scoped_rows:
            logger.die(
                f"Run {target!r} not found in campaign {campaign_id!r} "
                f"at lakehouse {lakehouse_root}"
            )
        resolved, amb_err = _match_in_rows(target, scoped_rows)
        if amb_err is not None:
            logger.die(amb_err)
        if resolved is not None:
            return resolved
        logger.die(
            f"Run {target!r} not found in campaign {campaign_id!r} at lakehouse {lakehouse_root}"
        )

    if not all_campaigns:
        active_cid = resolve_active_campaign_id(lakehouse_root)
        if active_cid is not None:
            active_rows = [r for r in unique_rows if str(r.get("campaign_id") or "") == active_cid]
            if active_rows:
                resolved, amb_err = _match_in_rows(target, active_rows)
                if amb_err is not None:
                    logger.die(amb_err)
                if resolved is not None:
                    return resolved
                # Only fall back to other non-CANCELED campaigns for an exact run_id match
                exact_other = [r for r in unique_rows if str(r.get("run_id") or "") == target]
                if len(exact_other) == 1:
                    return str(exact_other[0]["run_id"])
                if len(exact_other) > 1:
                    distinct_rids = {str(r["run_id"]) for r in exact_other}
                    if len(distinct_rids) == 1:
                        return target
                    logger.die(
                        f"Ambiguous run_id {target!r} matched {len(exact_other)} runs:\n"
                        f"{_format_candidate_lines(exact_other)}"
                    )
                logger.die(
                    f"Run {target!r} not found in active campaign {active_cid!r} "
                    f"at lakehouse {lakehouse_root} (pass --all-campaigns to search all campaigns)"
                )

    resolved, amb_err = _match_in_rows(target, unique_rows)
    if amb_err is not None:
        logger.die(amb_err)
    if resolved is not None:
        return resolved

    logger.die(f"Run {target!r} not found in lakehouse at {lakehouse_root}")
    return target  # pragma: no cover - logger.die raises


_SCOPED_RUN_COLUMNS = (
    "run_id, campaign_id, application, workload, experiment_name, system, "
    "env_hash, params, status, attempts, materialize_mode, ir_sha256, tags, updated_at"
)


def load_scoped_runs(
    lakehouse_root: Path,
    *,
    campaign_id: Optional[str] = None,
    all_campaigns: bool = False,
    prefer_duckdb: bool = True,
    catalog: Any = None,
) -> List[Dict[str, Any]]:
    """Load deduplicated `runs` rows scoped by campaign and active/retired status.

    Returns the latest row per `(campaign_id, run_id)` ordered deterministically.
    When `campaign_id` is omitted and `all_campaigns=False`, prefers the workspace's
    active campaign from `.ramble/ir/campaign.ir.json` (using a SQL `WHERE campaign_id = ?`
    predicate for partition pruning on large catalogs) and excludes retired `CANCELED` runs.
    """
    from ramble.lakehouse import LakehouseCatalog

    cat = (
        catalog
        if catalog is not None
        else LakehouseCatalog(lakehouse_root, prefer_duckdb=prefer_duckdb)
    )

    def _query_runs(target_cid: Optional[str]) -> List[Dict[str, Any]]:
        if target_cid is not None:
            raw = cat.query(
                f"SELECT {_SCOPED_RUN_COLUMNS} FROM runs WHERE campaign_id = ?",
                (target_cid,),
            )
        else:
            raw = cat.query(f"SELECT {_SCOPED_RUN_COLUMNS} FROM runs")
        deduped = _deduplicate_latest_runs(raw)
        if not all_campaigns:
            deduped = [r for r in deduped if str(r.get("status") or "").upper() != "CANCELED"]
        return deduped

    if campaign_id is not None:
        return _query_runs(campaign_id)

    if not all_campaigns:
        active_cid = resolve_active_campaign_id(lakehouse_root)
        if active_cid is not None:
            active_rows = _query_runs(active_cid)
            if active_rows:
                return active_rows

    return _query_runs(None)


def resolve_campaign_ir_experiment(
    target: str,
    experiments: Sequence[Any],
    source_label: str,
) -> Any:
    """Resolve a target (`run_id`, `experiment_name`, or `run_id` prefix) in a CampaignIR."""
    exact_id = [e for e in experiments if str(e.run_id) == target]
    if len(exact_id) == 1:
        return exact_id[0]

    exact_name = [e for e in experiments if str(e.name) == target]
    if len(exact_name) == 1:
        return exact_name[0]
    if len(exact_name) > 1:
        cands = "\n".join(f"  - {e.run_id} (experiment={e.name})" for e in exact_name[:20])
        logger.die(
            f"Ambiguous experiment name {target!r} matched {len(exact_name)} experiments "
            f"in {source_label}:\n{cands}\nSpecify a full run_id or a longer unique prefix."
        )

    if target:
        prefix_matches = [e for e in experiments if str(e.run_id).startswith(target)]
        if len(prefix_matches) == 1:
            return prefix_matches[0]
        if len(prefix_matches) > 1:
            cands = "\n".join(f"  - {e.run_id} (experiment={e.name})" for e in prefix_matches[:20])
            logger.die(
                f"Ambiguous run_id prefix {target!r} matched {len(prefix_matches)} experiments "
                f"in {source_label}:\n{cands}\nSpecify a full run_id or a longer unique prefix."
            )

    logger.die(f"run_id {target!r} not found in CampaignIR {source_label}")
    return None  # pragma: no cover - logger.die raises
