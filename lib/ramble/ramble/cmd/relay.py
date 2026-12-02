# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

import json
import time
from pathlib import Path
from typing import Any, Dict, List

description = "run the Ramble 2.0 Pull Relay worker for firewalled clusters"
section = "campaigns"
level = "long"


def setup_parser(subparser):
    subparser.add_argument(
        "--system",
        required=True,
        help="target system name served by this relay (e.g. slurm_h100)",
    )
    subparser.add_argument(
        "--state-store",
        dest="state_store",
        required=True,
        help="shared Tier 2/3 StateStore URI (e.g. file:///..., gs://..., postgres://...)",
    )
    subparser.add_argument(
        "--local-store",
        dest="local_store",
        default=None,
        help="cluster-local Tier 1 FileStateStore path (default: <work-root>/local_state)",
    )
    subparser.add_argument(
        "--work-root",
        dest="work_root",
        default=".ramble/relay",
        help="working directory for relay_ledger.db and local staging (default: .ramble/relay)",
    )
    subparser.add_argument(
        "--campaign-id",
        dest="campaign_ids",
        action="append",
        default=[],
        help="campaign ID to poll and sync (repeatable; auto-discovers if omitted)",
    )
    subparser.add_argument(
        "--once",
        action="store_true",
        default=False,
        help="execute a single relay tick and exit",
    )
    subparser.add_argument(
        "--poll-interval",
        dest="poll_interval",
        type=float,
        default=5.0,
        help="seconds between polling ticks when running continuously (default: 5.0)",
    )
    subparser.add_argument(
        "--max-ticks",
        dest="max_ticks",
        type=int,
        default=None,
        help="optional maximum number of ticks before exiting",
    )
    subparser.add_argument(
        "--max-queued-jobs",
        dest="max_queued_jobs",
        type=int,
        default=200,
        help="maximum concurrent queued jobs for this relay (default: 200)",
    )
    subparser.add_argument(
        "--capability",
        dest="capabilities",
        action="append",
        default=[],
        help="advertised relay capability (repeatable, e.g. --capability spack)",
    )
    subparser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        default=False,
        help="emit tick summaries as JSON",
    )


def _discover_campaign_ids(shared_store: Any) -> List[str]:
    root = getattr(shared_store, "root_path", None) or getattr(shared_store, "root", None)
    if root is None:
        return []
    camp_dir = Path(root) / "campaigns"
    if not camp_dir.is_dir():
        return []
    return sorted(p.name for p in camp_dir.iterdir() if p.is_dir())


def _summary_to_dict(summary: Any) -> Dict[str, Any]:
    return {
        "heartbeat_emitted": summary.heartbeat_emitted,
        "claimed_frontier_ids": list(summary.claimed_frontier_ids),
        "adopted_runs": list(summary.adopted_runs),
        "submitted_runs": list(summary.submitted_runs),
        "outbox_events_forwarded": summary.outbox_events_forwarded,
        "artifacts_exported": summary.artifacts_exported,
        "inbox_signals_handled": summary.inbox_signals_handled,
    }


def relay(parser, args):
    from ramble.campaign import LocalPushDispatcher, RelayWorker
    from ramble.state import open_state_store

    work_root = Path(args.work_root).expanduser().resolve()
    work_root.mkdir(parents=True, exist_ok=True)
    shared_store = open_state_store(args.state_store)
    local_uri = args.local_store or str(work_root / "local_state")
    local_store = open_state_store(local_uri)

    caps = tuple(args.capabilities) if args.capabilities else ("local",)
    worker = RelayWorker(
        system=args.system,
        shared_store=shared_store,
        local_store=local_store,
        work_root=work_root,
        local_dispatcher=LocalPushDispatcher(),
        capabilities=caps,
        max_queued_jobs=args.max_queued_jobs,
    )

    ticks = 0
    try:
        while True:
            campaign_ids = list(args.campaign_ids) or _discover_campaign_ids(shared_store)
            summary = worker.run_once(campaign_ids)
            ticks += 1
            if args.as_json:
                print(json.dumps(_summary_to_dict(summary), indent=2, sort_keys=True))
            else:
                print(
                    f"[relay:{worker.relay_id}] tick={ticks} system={args.system} "
                    f"claimed={len(summary.claimed_frontier_ids)} "
                    f"submitted={len(summary.submitted_runs)} "
                    f"forwarded={summary.outbox_events_forwarded} "
                    f"signals={summary.inbox_signals_handled}"
                )
            if args.once:
                break
            if args.max_ticks is not None and ticks >= args.max_ticks:
                break
            time.sleep(max(0.05, float(args.poll_interval)))
    except KeyboardInterrupt:
        pass
    finally:
        worker.close()
    return 0
