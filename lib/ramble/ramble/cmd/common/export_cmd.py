# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Implementation helper for `ramble workspace export` and `ramble campaign export`."""

import json
from pathlib import Path
from typing import Any, Optional

from ramble.cmd.common.run_resolver import (
    resolve_campaign_ir_experiment,
    resolve_cas_root,
    resolve_lakehouse_root,
    resolve_run_target,
)
from ramble.util.logger import logger


def setup_export_parser(subparser):
    subparser.add_argument(
        "source",
        help=(
            "path to an ExperimentIR/CampaignIR JSON file, or a run_id / experiment_name / "
            "unique run_id prefix in --lakehouse"
        ),
    )
    subparser.add_argument(
        "--run-id",
        dest="run_id",
        default=None,
        help="select a specific run_id, experiment_name, or prefix when source is a CampaignIR",
    )
    subparser.add_argument(
        "-l",
        "--lakehouse",
        default=None,
        help="path to lakehouse directory (default: active workspace .ramble/lakehouse or .)",
    )
    subparser.add_argument(
        "--cas-root",
        dest="cas_root",
        default=None,
        help="optional CAS root directory for resolving stored ExperimentIR blobs",
    )
    subparser.add_argument(
        "--format",
        dest="export_format",
        choices=["yaml", "ir", "bundle"],
        default="yaml",
        help="export format: yaml (reproducible ramble.yaml), ir (canonical JSON), or bundle",
    )
    subparser.add_argument(
        "-o",
        "--output",
        default=None,
        help="output file path (or output directory for --format bundle); stdout if omitted",
    )
    subparser.add_argument(
        "--attempt",
        type=int,
        default=None,
        help="attempt number to record in export provenance",
    )
    subparser.add_argument(
        "--campaign-id",
        dest="campaign_id",
        default=None,
        help="restrict target resolution to a specific campaign_id",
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
        help="force SQLite fallback catalog when reading from --lakehouse",
    )


def _load_experiment_from_lakehouse(
    target: str,
    lakehouse_root: Path,
    cas_root_opt: Optional[str],
    prefer_duckdb: bool,
    *,
    campaign_id: Optional[str] = None,
    all_campaigns: bool = False,
) -> Any:
    from ramble.artifacts import HybridArtifactRegistry
    from ramble.artifacts.cas import normalize_sha256_hex
    from ramble.ir import ExperimentIR, loads_ir
    from ramble.lakehouse import LakehouseCatalog

    catalog = LakehouseCatalog(lakehouse_root, prefer_duckdb=prefer_duckdb)
    run_id = resolve_run_target(
        target,
        lakehouse_root,
        campaign_id=campaign_id,
        all_campaigns=all_campaigns,
        prefer_duckdb=prefer_duckdb,
        catalog=catalog,
    )
    run_rows = catalog.query("SELECT * FROM runs WHERE run_id = ?", (run_id,))
    if not run_rows:
        logger.die(f"Run {run_id!r} not found in lakehouse at {lakehouse_root}")
    run_row = run_rows[0]
    cid = str(run_row["campaign_id"])

    ir_sha256 = run_row.get("ir_sha256")
    if ir_sha256:
        cas_root = resolve_cas_root(lakehouse_root, cas_root_opt)
        reg = HybridArtifactRegistry(cas_root=cas_root)
        digest = normalize_sha256_hex(str(ir_sha256))
        if reg.cas.exists(digest):
            loaded = loads_ir(reg.get_cas(digest))
            if isinstance(loaded, ExperimentIR):
                return loaded

    camp_rows = catalog.query("SELECT ir_json FROM campaigns WHERE campaign_id = ?", (cid,))
    if camp_rows and camp_rows[0].get("ir_json"):
        raw = json.loads(str(camp_rows[0]["ir_json"]))
        for raw_exp in raw.get("experiments", []) or []:
            if isinstance(raw_exp, dict) and raw_exp.get("run_id") == run_id:
                return ExperimentIR.from_dict(raw_exp)

    logger.die(
        f"Could not reconstruct ExperimentIR for run {run_id!r} from lakehouse at {lakehouse_root}"
    )


def perform_export(args) -> int:
    from ramble.ir import CampaignIR, ExperimentIR, dumps_ir, load_ir
    from ramble.ir.export import (
        export_campaign_ir_json,
        export_experiment_bundle,
        export_experiment_ir_json,
        export_experiment_yaml,
        render_experiment_yaml,
    )

    source_path = Path(args.source)
    exp_ir: Any = None
    camp_ir: Any = None
    provenance: Any = None

    if source_path.is_file():
        loaded = load_ir(source_path)
        if isinstance(loaded, CampaignIR):
            camp_ir = loaded
            provenance = loaded.provenance
            if args.run_id:
                exp_ir = resolve_campaign_ir_experiment(
                    args.run_id, loaded.experiments, str(source_path)
                )
            elif args.export_format != "ir":
                if not loaded.experiments:
                    logger.die(f"CampaignIR {source_path} contains no experiments to export")
                exp_ir = loaded.experiments[0]
        elif isinstance(loaded, ExperimentIR):
            exp_ir = loaded
    else:
        lh_dir = resolve_lakehouse_root(args.lakehouse)
        exp_ir = _load_experiment_from_lakehouse(
            args.source,
            lh_dir,
            args.cas_root,
            prefer_duckdb=not args.no_duckdb,
            campaign_id=getattr(args, "campaign_id", None),
            all_campaigns=bool(getattr(args, "all_campaigns", False)),
        )

    if args.export_format == "ir":
        target_obj = exp_ir if exp_ir is not None else camp_ir
        if args.output:
            if isinstance(target_obj, CampaignIR):
                out = export_campaign_ir_json(target_obj, Path(args.output))
            else:
                out = export_experiment_ir_json(target_obj, Path(args.output))
            print(f"Exported canonical IR JSON to {out}")
        else:
            print(dumps_ir(target_obj))
        return 0

    if args.export_format == "bundle":
        if not args.output:
            logger.die("--output <directory> is required for --format bundle")
        out_dir = export_experiment_bundle(
            exp_ir,
            Path(args.output),
            provenance=provenance,
            attempt=args.attempt,
        )
        print(f"Exported reproducibility bundle to {out_dir}")
        return 0

    # yaml
    if args.output:
        out = export_experiment_yaml(
            exp_ir,
            Path(args.output),
            provenance=provenance,
            attempt=args.attempt,
        )
        print(f"Exported reproducible YAML to {out}")
    else:
        print(render_experiment_yaml(exp_ir, provenance=provenance, attempt=args.attempt), end="")
    return 0


def run_export(args) -> int:
    return perform_export(args)
