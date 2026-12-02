# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Fast Ramble 2.0 Lakehouse implementation helper for `ramble workspace info`."""

import json
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from llnl.util.tty.colify import colified

import ramble.config
import ramble.util.colors as color
from ramble.cmd.common.filter_eval import (
    LazyCASIRCache,
    enrich_ctx_from_ir,
    extract_tags_from_value,
    filter_lakehouse_runs_with_ctx,
    has_any_filter_args,
)
from ramble.cmd.common.run_resolver import (
    load_scoped_runs,
    resolve_active_campaign_id,
    resolve_cas_root,
)

_DEFAULT_DISPLAY_CAP = 50
_STATUS_ORDER = ("STAGING", "QUEUED", "RUNNING", "SUCCEEDED", "FAILED", "CANCELED")


def detect_lazy_workspace_mode(ws_root: Path) -> Optional[str]:
    """Return `'lazy'` or `'ephemeral'` if `ws_root` uses Ramble 2.0 lazy/ephemeral mode."""
    cfg_materialize = ramble.config.get("config:materialize", default="eager")
    if cfg_materialize in ("lazy", "ephemeral"):
        return str(cfg_materialize)
    staged_ir = ws_root / ".ramble" / "ir" / "campaign.ir.json"
    if staged_ir.is_file():
        try:
            raw = json.loads(staged_ir.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if isinstance(raw, dict) and raw.get("materialize") in ("lazy", "ephemeral"):
            return str(raw["materialize"])
    return None


def _has_deep_v1_info_flags(args: Any) -> bool:
    return bool(
        getattr(args, "software", False)
        or getattr(args, "all_software", False)
        or getattr(args, "phases", False)
        or getattr(args, "variants", False)
        or getattr(args, "executables", False)
        or getattr(args, "expansions", False)
        or getattr(args, "utilities", False)
    )


def _format_status_summary(
    rows: List[Dict[str, Any]],
    *,
    matched_count: Optional[int] = None,
) -> str:
    counts: Dict[str, int] = {}
    for row in rows:
        st = str(row.get("status") or "UNKNOWN").upper()
        counts[st] = counts.get(st, 0) + 1
    parts = [f"total={len(rows)}"]
    if matched_count is not None:
        parts.append(f"matched={matched_count}")
    seen: Set[str] = set()
    for st in _STATUS_ORDER:
        if st in counts:
            parts.append(f"{st}={counts[st]}")
            seen.add(st)
    parts.extend(f"{st}={counts[st]}" for st in sorted(counts.keys()) if st not in seen)
    return ", ".join(parts)


def _load_campaign_label(ws_root: Path, lh_root: Path, active_cid: Optional[str]) -> str:
    staged_ir = ws_root / ".ramble" / "ir" / "campaign.ir.json"
    if staged_ir.is_file():
        try:
            raw = json.loads(staged_ir.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                cid = str(raw.get("campaign_id") or active_cid or "")
                cname = str(raw.get("name") or "")
                if cid and cname:
                    return f"{cid} ({cname})"
                if cid:
                    return cid
        except (OSError, ValueError):
            pass
    return active_cid or "(unstaged)"


def print_lazy_info_header(ws: Any, ws_root: Path, mode: str) -> None:
    """Print the Ramble 2.0 header block before falling through to deep v1 detail printing."""
    lh_root = ws_root / ".ramble" / "lakehouse"
    color.cprint(f'{color.section_title("Materialization: ")}{mode} (Ramble 2.0)')
    if lh_root.is_dir():
        from ramble.lakehouse import LakehouseCatalog

        active_cid = resolve_active_campaign_id(lh_root)
        catalog = LakehouseCatalog(lh_root)
        with catalog.session():
            rows = load_scoped_runs(lh_root, catalog=catalog)
        if active_cid or rows:
            cid_label = _load_campaign_label(
                ws_root,
                lh_root,
                active_cid or (str(rows[0].get("campaign_id") or "") if rows else None),
            )
            color.cprint(f'{color.section_title("Campaign: ")}{cid_label}')
            color.cprint(f'{color.section_title("Lakehouse: ")}{lh_root}')
            color.cprint(f'{color.section_title("Run Status: ")}{_format_status_summary(rows)}')
    else:
        color.cprint(
            f'{color.section_title("Campaign: ")}(not yet staged — run `ramble workspace setup`)'
        )


def try_run_lazy_workspace_info(ws: Any, args: Any) -> bool:
    """Render fast Lakehouse `workspace info` for lazy/ephemeral workspaces.

    Returns `True` if handled completely on the fast Lakehouse path, or `False` if
    caller should fall through to classic v1 `workspace_info` (after printing any
    Ramble 2.0 header when applicable).
    """
    ws_root = Path(ws.root).expanduser().resolve()
    mode = detect_lazy_workspace_mode(ws_root)
    if mode is None:
        return False

    lh_root = ws_root / ".ramble" / "lakehouse"
    if not lh_root.is_dir() or _has_deep_v1_info_flags(args):
        return False

    from ramble.lakehouse import LakehouseCatalog

    catalog = LakehouseCatalog(lh_root)
    cas_root = resolve_cas_root(lh_root)
    active_cid = resolve_active_campaign_id(lh_root)
    has_filters = has_any_filter_args(args, include_env_filter_group=True)
    verbose = int(getattr(args, "verbose", 0) or 0)
    show_templates = bool(getattr(args, "templates", False)) or verbose >= 1
    show_tags = bool(getattr(args, "tags", False)) or verbose >= 1

    with catalog.session():
        all_rows = load_scoped_runs(lh_root, catalog=catalog)
        if not all_rows:
            return False

        matched_pairs = filter_lakehouse_runs_with_ctx(
            all_rows,
            args,
            ws=ws,
            catalog=catalog,
            cas_root=cas_root,
        )

        # Collect tags lazily only when `--tags` (or `-v`) is requested
        all_tags: Set[str] = set()
        if show_tags:
            ir_cache = LazyCASIRCache(catalog, cas_root)
            for row, ctx in matched_pairs:
                row_tags = extract_tags_from_value(row.get("tags"))
                if not row_tags and ctx.get("tags"):
                    row_tags = {str(t) for t in ctx["tags"]}
                if not row_tags:
                    ir_doc = ir_cache.get_raw_ir(row)
                    if ir_doc is not None:
                        enrich_ctx_from_ir(ctx, row_tags, ir_doc)
                all_tags.update(row_tags)

    matched_pairs.sort(
        key=lambda item: (
            str(item[1].get("application_name") or ""),
            str(item[1].get("workload_name") or ""),
            str(item[1].get("experiment_name") or ""),
            str(item[0].get("run_id") or ""),
        )
    )

    cid_label = _load_campaign_label(
        ws_root,
        lh_root,
        active_cid or str(all_rows[0].get("campaign_id") or ""),
    )

    color.cprint(f'{color.section_title("Workspace: ")}{ws.name}')
    color.cprint("")
    color.cprint(f'{color.section_title("Location: ")}{ws.path}')
    color.cprint(f'{color.section_title("Materialization: ")}{mode} (Ramble 2.0)')
    color.cprint(f'{color.section_title("Campaign: ")}{cid_label}')
    color.cprint(f'{color.section_title("Lakehouse: ")}{lh_root}')
    status_str = _format_status_summary(
        all_rows,
        matched_count=len(matched_pairs) if has_filters else None,
    )
    color.cprint(f'{color.section_title("Run Status: ")}{status_str}')

    if show_templates:
        color.cprint("")
        color.cprint(color.section_title("Workspace Templates:"))
        for template, _ in ws.all_templates():
            color.cprint(f"    {template}")

    if show_tags:
        color.cprint("")
        color.cprint(color.section_title("All experiment tags:"))
        if all_tags:
            color.cprint(colified(sorted(all_tags), indent=4))

    color.cprint("")
    color.cprint(color.section_title("Experiments:"))

    if not matched_pairs:
        color.cprint("    (no matching experiments)")
        return True

    display_cap = (
        len(matched_pairs) if verbose >= 1 else min(len(matched_pairs), _DEFAULT_DISPLAY_CAP)
    )
    shown_pairs = matched_pairs[:display_cap]

    grouped: Dict[str, Dict[str, List[Tuple[Dict[str, Any], Dict[str, Any]]]]] = OrderedDict()
    for row, ctx in shown_pairs:
        app_name = str(ctx.get("application_name") or "")
        wl_name = str(ctx.get("workload_name") or "")
        if app_name not in grouped:
            grouped[app_name] = OrderedDict()
        if wl_name not in grouped[app_name]:
            grouped[app_name][wl_name] = []
        grouped[app_name][wl_name].append((row, ctx))

    for app_name, workloads in grouped.items():
        color.cprint(f'{color.nested_1("Application: ")}{app_name}')
        for wl_name, entries in workloads.items():
            color.cprint(f'    {color.nested_2("Workload: ")}{wl_name}')
            for row, ctx in entries:
                leaf = str(ctx.get("experiment_name") or row.get("run_id") or "")
                rid = str(row.get("run_id") or "")
                st = str(row.get("status") or "UNKNOWN")
                color.cprint(f"        {leaf}  [run_id={rid}, status={st}]")

    if len(matched_pairs) > display_cap:
        remaining = len(matched_pairs) - display_cap
        color.cprint(f"    ... and {remaining} more (use --where or -v to inspect)")

    return True
