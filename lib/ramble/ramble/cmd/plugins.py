# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

import json
from typing import Any, Callable, Dict

import ramble.cmd.common

description = "inspect Ramble 2.0 plugins, entry-point groups, and optional extras"
section = "developer"
level = "long"

subcommands = [
    "list",
]


def plugins_list_setup_parser(subparser):
    """list discovered Ramble 2.0 plugins or run plugin doctor diagnostics"""
    subparser.add_argument(
        "--doctor",
        action="store_true",
        default=False,
        help="run full plugin doctor diagnostics (repos, v1 uploaders, extras, conflicts)",
    )
    subparser.add_argument(
        "--group",
        default=None,
        help="filter output to a specific entry-point group (e.g. ramble.state_stores)",
    )
    subparser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        default=False,
        help="emit machine-readable JSON output",
    )


def _report_to_dict(report: Any, group_filter: Any = None) -> Dict[str, Any]:
    groups_out: Dict[str, Any] = {}
    for grp, descs in report.groups.items():
        if group_filter and grp != group_filter:
            continue
        groups_out[grp] = [
            {
                "name": d.name,
                "value": d.value,
                "source_kind": d.source_kind,
                "distribution": d.distribution,
                "extra": d.extra,
            }
            for d in descs
        ]
    return {
        "healthy": report.healthy,
        "workspace_repos": list(report.workspace_repos),
        "git_repos": list(report.git_repos),
        "v1_uploaders": [
            {
                "name": u.name,
                "target": u.target,
                "coexists_with_sink": u.coexists_with_sink,
            }
            for u in report.v1_uploaders
        ],
        "groups": groups_out,
        "extras": [
            {
                "extra": ex.extra,
                "available": ex.available,
                "missing_packages": list(ex.missing_packages),
            }
            for ex in report.extras
        ],
        "conflicts": [
            {
                "group": c.group,
                "name": c.name,
                "distributions": list(c.distributions),
                "resolved_by_pin": c.resolved_by_pin,
            }
            for c in report.conflicts
        ],
    }


def plugins_list(args):
    """list discovered Ramble 2.0 plugins or run plugin doctor diagnostics"""
    from ramble.plugins import PluginRegistry, format_doctor_report
    from ramble.plugins import plugins_list as render_plugins_list

    registry = PluginRegistry()
    if args.doctor:
        report = registry.doctor()
        if args.as_json:
            print(json.dumps(_report_to_dict(report, group_filter=args.group), indent=2))
        else:
            print(format_doctor_report(report, group_filter=args.group))
        return 0 if report.healthy else 1

    if args.as_json:
        grouped = registry.list_plugins(group=args.group)
        payload = {
            grp: [
                {
                    "name": d.name,
                    "value": d.value,
                    "source_kind": d.source_kind,
                    "distribution": d.distribution,
                    "extra": d.extra,
                }
                for d in descs
            ]
            for grp, descs in grouped.items()
        }
        print(json.dumps(payload, indent=2))
        return 0

    print(render_plugins_list(doctor=False, group=args.group, registry=registry))
    return 0


subcommand_functions: Dict[str, Callable] = {}


def setup_parser(subparser):
    ramble.cmd.common.setup_subcommands_from_prefix(
        subparser=subparser,
        dest="plugins_command",
        subcommands=subcommands,
        prefix="plugins",
        globals_dict=globals(),
        subcommand_functions=subcommand_functions,
    )


def plugins(parser, args):
    if not args.plugins_command:
        from ramble.plugins import plugins_list as render_plugins_list

        print(render_plugins_list(doctor=False))
        return 0
    action = subcommand_functions[args.plugins_command]
    return action(args)
