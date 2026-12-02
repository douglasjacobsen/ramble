# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Implementation helper for `ramble workspace query`."""

from pathlib import Path

from ramble.cmd.common.run_resolver import resolve_lakehouse_root
from ramble.util.logger import logger

_DEFAULT_SQL = "SELECT * FROM v_runs_wide LIMIT 50"


def setup_query_parser(subparser):
    subparser.add_argument(
        "sql",
        nargs="?",
        default=None,
        help="read-only SELECT/WITH SQL query (default: SELECT * FROM v_runs_wide LIMIT 50)",
    )
    subparser.add_argument(
        "-f",
        "--sql-file",
        dest="sql_file",
        default=None,
        help="path to a file containing a read-only SQL query",
    )
    subparser.add_argument(
        "-l",
        "--lakehouse",
        default=None,
        help=(
            "path to lakehouse or workspace directory "
            "(default: active workspace .ramble/lakehouse or .)"
        ),
    )
    subparser.add_argument(
        "--format",
        dest="output_format",
        choices=["table", "json", "csv"],
        default="table",
        help="output format (default: table)",
    )
    subparser.add_argument(
        "--campaign-id",
        dest="campaign_id",
        default=None,
        help="optional campaign_id filter",
    )
    subparser.add_argument(
        "--no-duckdb",
        dest="no_duckdb",
        action="store_true",
        default=False,
        help="force SQLite fallback query engine instead of DuckDB",
    )
    subparser.add_argument(
        "-o",
        "--output",
        default=None,
        help="optional file path to write query results",
    )


def run_query(args) -> int:
    from ramble.analyze import format_query_results, load
    from ramble.verify import UnsafeQueryError

    sql_text = args.sql
    if args.sql_file:
        sql_path = Path(args.sql_file)
        if not sql_path.is_file():
            logger.die(f"SQL file not found: {sql_path}")
        sql_text = sql_path.read_text(encoding="utf-8")
    if not sql_text:
        sql_text = _DEFAULT_SQL

    lh_root = resolve_lakehouse_root(args.lakehouse)
    analysis = load(
        lh_root,
        campaign_id=args.campaign_id,
        prefer_duckdb=not args.no_duckdb,
    )
    try:
        try:
            columns, rows = analysis.query_with_columns(sql_text)
        except UnsafeQueryError as exc:
            logger.die(f"Read-only SQL check failed: {exc}")
        rendered = format_query_results(columns, rows, fmt=args.output_format)
        if args.output:
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(rendered + "\n", encoding="utf-8")
        else:
            print(rendered)
        return 0
    finally:
        analysis.close()
