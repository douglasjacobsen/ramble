# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

import json

from ramble.cmd.common.run_resolver import resolve_lakehouse_root, resolve_run_target
from ramble.util.logger import logger

description = "compute a 5-axis structural diff between two experiment runs"
section = "results"
level = "short"


def setup_parser(subparser):
    subparser.add_argument(
        "run_a",
        help="first (baseline) run_id, experiment_name, or unique run_id prefix",
    )
    subparser.add_argument(
        "run_b",
        help="second (candidate) run_id, experiment_name, or unique run_id prefix",
    )
    subparser.add_argument(
        "-l",
        "--lakehouse",
        default=None,
        help=(
            "path to lakehouse or workspace directory containing run_a "
            "(default: active workspace .ramble/lakehouse or .)"
        ),
    )
    subparser.add_argument(
        "--other-lakehouse",
        dest="other_lakehouse",
        default=None,
        help="optional second lakehouse or workspace directory containing run_b",
    )
    subparser.add_argument(
        "--only",
        action="append",
        choices=["ir", "env", "hw", "metrics", "assertions"],
        default=None,
        help="restrict diff to specific axis (repeatable: ir, env, hw, metrics, assertions)",
    )
    subparser.add_argument(
        "--format",
        dest="output_format",
        choices=["text", "markdown", "json"],
        default="text",
        help="output format (default: text)",
    )
    subparser.add_argument(
        "--campaign-id",
        dest="campaign_id",
        default=None,
        help="restrict run target resolution to a specific campaign_id",
    )
    subparser.add_argument(
        "--all-campaigns",
        dest="all_campaigns",
        action="store_true",
        default=False,
        help="search across all campaigns (including retired/canceled historical staging runs)",
    )
    subparser.add_argument(
        "--no-duckdb",
        dest="no_duckdb",
        action="store_true",
        default=False,
        help="force SQLite fallback query engine instead of DuckDB",
    )


def diff(parser, args):
    from ramble.analyze import diff_runs, load

    prefer_duckdb = not args.no_duckdb
    lh_a = resolve_lakehouse_root(args.lakehouse)
    lh_b = resolve_lakehouse_root(args.other_lakehouse) if args.other_lakehouse else None

    cid_filter = getattr(args, "campaign_id", None)
    all_campaigns = bool(getattr(args, "all_campaigns", False))

    resolved_a = (
        resolve_run_target(
            args.run_a,
            lh_a,
            campaign_id=cid_filter,
            all_campaigns=all_campaigns,
            prefer_duckdb=prefer_duckdb,
        )
        if lh_a.is_dir()
        else args.run_a
    )
    target_lh_b = lh_b if lh_b is not None else lh_a
    resolved_b = (
        resolve_run_target(
            args.run_b,
            target_lh_b,
            campaign_id=cid_filter,
            all_campaigns=all_campaigns,
            prefer_duckdb=prefer_duckdb,
        )
        if target_lh_b.is_dir()
        else args.run_b
    )

    analysis_a = load(lh_a, prefer_duckdb=prefer_duckdb)
    analysis_b = load(lh_b, prefer_duckdb=prefer_duckdb) if lh_b is not None else None
    try:
        try:
            report = diff_runs(
                analysis_a,
                resolved_a,
                resolved_b,
                only=args.only,
                other=analysis_b,
            )
        except KeyError as exc:
            logger.die(str(exc))

        if args.output_format == "json":
            print(json.dumps(report.to_dict(), indent=2, sort_keys=True, default=str))
        elif args.output_format == "markdown":
            print(report.format_markdown())
        else:
            print(report.format_text())
        return 0
    finally:
        analysis_a.close()
        if analysis_b is not None:
            analysis_b.close()
