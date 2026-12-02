# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Implementation helper for `ramble workspace watch`."""

import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

from ramble.cmd.common.run_resolver import (
    discover_default_lakehouse_root,
    resolve_active_campaign_id,
    resolve_lakehouse_root,
)
from ramble.util.logger import logger


def setup_watch_parser(subparser):
    subparser.add_argument(
        "campaign_id",
        nargs="?",
        default=None,
        help="campaign_id to watch (auto-discovers from state-store or lakehouse if omitted)",
    )
    subparser.add_argument(
        "--state-store",
        dest="state_store",
        default=None,
        help="StateStore URI or directory path",
    )
    subparser.add_argument(
        "-l",
        "--lakehouse",
        default=None,
        help=(
            "optional Result Lakehouse or workspace directory "
            "(default: active workspace .ramble/lakehouse; also provides metric histories)"
        ),
    )
    subparser.add_argument(
        "--metric",
        default=None,
        help="metric name to highlight with inline Unicode sparkline",
    )
    subparser.add_argument(
        "--once",
        action="store_true",
        default=False,
        help="print a single dashboard snapshot and exit (CI/non-interactive mode)",
    )
    subparser.add_argument(
        "--interval",
        type=float,
        default=2.0,
        help="refresh interval in seconds when watching continuously (default: 2.0)",
    )
    subparser.add_argument(
        "--max-iterations",
        dest="max_iterations",
        type=int,
        default=None,
        help="optional maximum number of refresh cycles",
    )
    subparser.add_argument(
        "--plain",
        action="store_true",
        default=False,
        help="omit decorative borders for plain-text logs",
    )
    subparser.add_argument(
        "--width",
        type=int,
        default=92,
        help="dashboard width in columns (default: 92)",
    )
    subparser.add_argument(
        "--campaign-id",
        dest="campaign_id_opt",
        default=None,
        help="explicit campaign_id to watch (overrides positional campaign_id)",
    )
    subparser.add_argument(
        "--all-campaigns",
        dest="all_campaigns",
        action="store_true",
        default=False,
        help="include all campaigns (including retired/canceled historical staging runs)",
    )
    subparser.add_argument(
        "--no-duckdb",
        dest="no_duckdb",
        action="store_true",
        default=False,
        help="force SQLite fallback engine when reading from --lakehouse",
    )


def _discover_store_campaign_id(store: Any) -> Optional[str]:
    root = getattr(store, "root_path", None) or getattr(store, "root", None)
    if root is None:
        return None
    camp_dir = Path(root) / "campaigns"
    if not camp_dir.is_dir():
        return None
    dirs = sorted(p.name for p in camp_dir.iterdir() if p.is_dir())
    return dirs[-1] if dirs else None


def _snapshot_from_lakehouse(
    lakehouse_path: str,
    campaign_id: Optional[str],
    metric_name: Optional[str],
    prefer_duckdb: bool,
    *,
    all_campaigns: bool = False,
) -> Tuple[Any, Dict[str, List[float]]]:
    from ramble.analyze import load

    lh_root = resolve_lakehouse_root(lakehouse_path)
    if campaign_id is None and not all_campaigns:
        campaign_id = resolve_active_campaign_id(lh_root)

    analysis = load(lh_root, campaign_id=campaign_id, prefer_duckdb=prefer_duckdb)
    try:
        camps = analysis.to_records("campaigns")
        if all_campaigns:
            runs = analysis.to_records("runs")
        else:
            try:
                runs = analysis.to_records("v_active_runs")
            except Exception:
                runs = [
                    r
                    for r in analysis.to_records("runs")
                    if str(r.get("status") or "").upper() != "CANCELED"
                ]
        mets = analysis.to_records("metrics_summary")
        ts_rows = analysis.to_records("v_timeseries_stitched")

        if campaign_id is None and not all_campaigns:
            active_camps = [c for c in camps if str(c.get("status") or "").upper() != "CANCELED"]
            if active_camps:
                campaign_id = str(active_camps[-1].get("campaign_id", "unknown"))
            elif runs:
                campaign_id = str(runs[-1].get("campaign_id", "unknown"))
            elif camps:
                campaign_id = str(camps[-1].get("campaign_id", "unknown"))
            else:
                logger.die(f"No campaigns or runs found in lakehouse at {lh_root}")

        if campaign_id is None and all_campaigns:
            if not camps and not runs:
                logger.die(f"No campaigns or runs found in lakehouse at {lh_root}")
            camp_meta: Dict[str, Any] = {"name": "all-campaigns", "mode": "multi"}
            selected_cid: Optional[str] = None
        else:
            selected_cid = campaign_id
            camp_meta = next((c for c in camps if c.get("campaign_id") == selected_cid), {})

        latest_by_run: Dict[str, Dict[str, float]] = {}
        for m in mets:
            if selected_cid is not None and m.get("campaign_id") != selected_cid:
                continue
            val = m.get("value")
            if val is not None:
                latest_by_run.setdefault(str(m.get("run_id")), {})[str(m.get("metric_name"))] = (
                    float(val)
                )

        history: Dict[str, List[float]] = {}
        if metric_name:
            for row in ts_rows:
                if selected_cid is not None and row.get("campaign_id") != selected_cid:
                    continue
                if row.get("metric_name") != metric_name:
                    continue
                val = row.get("value")
                if val is not None:
                    history.setdefault(str(row.get("run_id")), []).append(float(val))

        run_snaps: Dict[str, Any] = {}
        for r in runs:
            if selected_cid is not None and r.get("campaign_id") != selected_cid:
                continue
            rid = str(r.get("run_id"))
            run_snaps[rid] = SimpleNamespace(
                run_id=rid,
                status=str(r.get("status", "UNKNOWN")),
                current_attempt=int(r.get("attempts") or 1),
                system=str(r.get("system") or ""),
                latest_metrics=latest_by_run.get(rid, {}),
            )

        snapshot = SimpleNamespace(
            campaign_id=selected_cid or "all-campaigns",
            name=str(camp_meta.get("name") or selected_cid or "all-campaigns"),
            mode=str(camp_meta.get("mode") or "matrix"),
            runs=run_snaps,
        )
        return snapshot, history
    finally:
        analysis.close()


def _is_snapshot_terminal(snapshot: Any) -> bool:
    from ramble.campaign.contracts import TERMINAL_RUN_STATUSES

    terminal = {s.value for s in TERMINAL_RUN_STATUSES}
    runs = getattr(snapshot, "runs", {})
    if not runs:
        return True
    for r in runs.values():
        st = r.status.value if hasattr(r.status, "value") else str(r.status)
        if st.upper() not in terminal:
            return False
    return True


def run_watch(args) -> int:
    from ramble.analyze import render_watch_dashboard
    from ramble.state import open_state_store

    lakehouse_arg = args.lakehouse
    if not args.state_store and not lakehouse_arg:
        default_lh = discover_default_lakehouse_root()
        if default_lh is not None:
            lakehouse_arg = str(default_lh)
    if not args.state_store and not lakehouse_arg:
        logger.die("ramble workspace watch requires --state-store <uri> or --lakehouse <dir>")

    store = open_state_store(args.state_store) if args.state_store else None
    prefer_duckdb = not args.no_duckdb
    all_campaigns = bool(getattr(args, "all_campaigns", False))
    requested_cid = getattr(args, "campaign_id_opt", None) or args.campaign_id
    iterations = 0

    try:
        while True:
            snapshot: Any = None
            history: Dict[str, List[float]] = {}
            cid = requested_cid

            if store is not None:
                if cid is None:
                    cid = _discover_store_campaign_id(store)
                if cid is not None:
                    snapshot = store.get_campaign_snapshot(cid)

            if lakehouse_arg is not None:
                lh_snap, history = _snapshot_from_lakehouse(
                    lakehouse_arg,
                    cid,
                    args.metric,
                    prefer_duckdb,
                    all_campaigns=all_campaigns,
                )
                if snapshot is None:
                    snapshot = lh_snap

            if snapshot is None:
                logger.die(f"No campaign snapshot found for campaign_id={cid!r}")

            print(
                render_watch_dashboard(
                    snapshot,
                    metric_name=args.metric,
                    metrics_history=history,
                    plain=args.plain,
                    width=args.width,
                )
            )
            iterations += 1
            if args.once:
                break
            if args.max_iterations is not None and iterations >= args.max_iterations:
                break
            if _is_snapshot_terminal(snapshot):
                break
            time.sleep(max(0.1, float(args.interval)))
    except KeyboardInterrupt:
        pass
    return 0
