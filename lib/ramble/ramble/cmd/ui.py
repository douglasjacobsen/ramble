# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

import threading

from ramble.cmd.common.run_resolver import resolve_lakehouse_root
from ramble.util.logger import logger

description = "launch a zero-daemon read-only local web explorer over a lakehouse"
section = "results"
level = "long"


def setup_parser(subparser):
    subparser.add_argument(
        "source",
        nargs="?",
        default=None,
        help=(
            "path to lakehouse or workspace directory "
            "(default: active workspace .ramble/lakehouse or .)"
        ),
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
        "--host",
        default="127.0.0.1",
        help="bind host address (default: 127.0.0.1; non-loopback refused unless allowed)",
    )
    subparser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="TCP port to bind (default: 8765; use 0 for an ephemeral port)",
    )
    subparser.add_argument(
        "--unix-socket",
        dest="unix_socket",
        default=None,
        help="bind a chmod 0600 Unix domain socket instead of TCP",
    )
    subparser.add_argument(
        "--allow-remote-bind",
        dest="allow_remote_bind",
        action="store_true",
        default=False,
        help="explicitly allow binding to a non-loopback address",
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
        "--token",
        default=None,
        help="optional explicit bearer session token (default: random 256-bit token)",
    )
    subparser.add_argument(
        "--smoke-check",
        dest="smoke_check",
        action="store_true",
        default=False,
        help="start server, print URL, and immediately shut down cleanly (for CI/smoke tests)",
    )


def ui(parser, args):
    from ramble.analyze import RambleUIServer, load

    lh_root = resolve_lakehouse_root(args.lakehouse or args.source)
    analysis = load(
        lh_root,
        campaign_id=args.campaign_id,
        prefer_duckdb=not args.no_duckdb,
    )
    try:
        try:
            server = RambleUIServer(
                analysis,
                host=args.host,
                port=args.port,
                unix_socket=args.unix_socket,
                allow_remote_bind=args.allow_remote_bind,
                token=args.token,
            )
        except ValueError as exc:
            logger.die(str(exc))

        server.start()
        try:
            print(f"Ramble UI (read-only) listening at: {server.url}")
            if args.smoke_check:
                return 0
            stop_event = threading.Event()
            try:
                stop_event.wait()
            except KeyboardInterrupt:
                pass
            return 0
        finally:
            server.stop()
    finally:
        analysis.close()
