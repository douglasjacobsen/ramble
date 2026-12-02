# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""CI report formatters: JUnit XML, SARIF v2.1.0 JSON, PR Markdown, and JSON (ADR-13)."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Any

from ramble.ir import IR_SCHEMA_VERSION
from ramble.verify.models import AssertionResult


def format_junit_xml(
    results: Sequence[AssertionResult],
    *,
    campaign_id: str,
    campaign_name: str = "",
    env_hash: str = "",
    elapsed_sec: float = 0.0,
    timestamp: str | None = None,
) -> str:
    """Render RFC 004 Section 4.6 JUnit XML report."""
    n_tests = len(results)
    n_failures = sum(1 for r in results if r.status == "FAIL")
    ts_str = timestamp or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    root = ET.Element(
        "testsuites",
        {
            "name": "ramble-verify",
            "tests": str(n_tests),
            "failures": str(n_failures),
            "errors": "0",
            "skipped": "0",
            "time": f"{elapsed_sec:.2f}",
        },
    )
    suite_name = f"campaign:{campaign_id}" + (f"-{campaign_name}" if campaign_name else "")
    suite = ET.SubElement(
        root,
        "testsuite",
        {
            "name": suite_name,
            "tests": str(n_tests),
            "failures": str(n_failures),
            "timestamp": ts_str,
        },
    )
    props = ET.SubElement(suite, "properties")
    ET.SubElement(props, "property", {"name": "schema_version", "value": IR_SCHEMA_VERSION})
    ET.SubElement(props, "property", {"name": "campaign_id", "value": campaign_id})
    if env_hash:
        ET.SubElement(props, "property", {"name": "env_hash", "value": env_hash})

    for res in results:
        classname = (
            f"run.{res.run_id}" if res.scope == "run" and res.run_id else f"campaign.{campaign_id}"
        )
        tc = ET.SubElement(
            suite,
            "testcase",
            {"classname": classname, "name": res.assertion_name, "time": "0.00"},
        )
        if res.status == "FAIL":
            fail_type = (
                "RegressionFailure"
                if res.assertion_type == "baseline_compare"
                else "AssertionFailure"
            )
            body_lines = [
                f"Baseline: {res.baseline_ref} (n={res.n_baseline}, expected={res.expected})",
                f"Candidate: campaign:{res.campaign_id} "
                f"(n={res.n_candidate}, observed={res.observed})",
            ]
            if res.p_value is not None:
                body_lines.append(f"p_value: {res.p_value:.6g}")
            fail_el = ET.SubElement(
                tc, "failure", {"type": fail_type, "message": res.message or "Assertion failed"}
            )
            fail_el.text = "\n".join(body_lines)
        elif res.status == "WARN":
            sys_out = ET.SubElement(tc, "system-out")
            sys_out.text = f"WARN: {res.message}"

    xml_bytes = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    return xml_bytes.decode("utf-8")


def format_sarif_json(
    results: Sequence[AssertionResult],
    *,
    campaign_id: str,
    ramble_version: str = IR_SCHEMA_VERSION,
) -> str:
    """Render valid SARIF v2.1.0 JSON report (RFC 004 Section 4.6)."""
    rule_descriptions = {
        "string": "Log regex string/anti_match verification",
        "fom_comparison": "Figure of Merit formula comparison",
        "application_function": "Application-defined success verification hook",
        "numerical_diff": "Deterministic or numerical tensor/scalar/HDF5 diff",
        "baseline_compare": "Statistical performance/metric regression against baseline",
        "campaign_invariant": "Multi-run campaign invariant check",
    }
    seen_rules: dict[str, dict[str, Any]] = {}
    sarif_results: list[dict[str, Any]] = []

    for res in results:
        atype = res.assertion_type or "unknown"
        rule_id = f"ramble/{atype}"
        if rule_id not in seen_rules:
            seen_rules[rule_id] = {
                "id": rule_id,
                "shortDescription": {
                    "text": rule_descriptions.get(atype, f"Ramble assertion ({atype})")
                },
            }
        level = (
            "error" if res.status == "FAIL" else ("warning" if res.status == "WARN" else "note")
        )
        locations: list[dict[str, Any]] = []
        if res.source_location:
            if ":" in res.source_location:
                uri, line_s = res.source_location.rsplit(":", 1)
                region: dict[str, Any] = {"startLine": int(line_s)} if line_s.isdigit() else {}
            else:
                uri, region = res.source_location, {}
            phys: dict[str, Any] = {"artifactLocation": {"uri": uri}}
            if region:
                phys["region"] = region
            locations.append({"physicalLocation": phys})

        entry: dict[str, Any] = {
            "ruleId": rule_id,
            "level": level,
            "message": {"text": f"Assertion '{res.assertion_name}' {res.status}: {res.message}"},
            "properties": {
                "campaign_id": campaign_id,
                "run_id": res.run_id,
                "scope": res.scope,
                "status": res.status,
                "p_value": res.p_value,
                "observed": res.observed,
                "expected": res.expected,
                "effect_size_pct": res.effect_size_pct,
                "baseline_ref": res.baseline_ref,
                "test_method": res.test_method,
            },
        }
        if locations:
            entry["locations"] = locations
        sarif_results.append(entry)

    sarif_doc = {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "ramble-verify",
                        "semanticVersion": ramble_version,
                        "rules": list(seen_rules.values()),
                    }
                },
                "results": sarif_results,
            }
        ],
    }
    return json.dumps(sarif_doc, indent=2)


def format_markdown_report(
    results: Sequence[AssertionResult],
    *,
    campaign_id: str,
    campaign_name: str = "",
    system: str = "",
    env_hash: str = "",
    diff_hint: str | None = None,
) -> str:
    """Render RFC 004 Section 4.6 PR Markdown diff table."""
    n_pass = sum(1 for r in results if r.status == "PASS")
    n_warn = sum(1 for r in results if r.status == "WARN")
    n_fail = sum(1 for r in results if r.status == "FAIL")
    overall = "FAIL" if n_fail > 0 else ("WARN" if n_warn > 0 else "PASS")

    camp_label = f"{campaign_id}" + (f"-{campaign_name}" if campaign_name else "")
    lines = [
        f"### Ramble Verification Report — **{overall}** "
        f"({n_pass} PASS · {n_warn} WARN · {n_fail} FAIL)",
    ]
    meta_parts = [f"**Campaign:** `{camp_label}`"]
    if system:
        meta_parts.append(f"**System:** `{system}`")
    if env_hash:
        meta_parts.append(f"**Env:** `{env_hash[:19]}`")
    lines.append(" · ".join(meta_parts))
    lines.append("")
    lines.append(
        "| Assertion | Scope | Metric | Baseline (n) | Candidate (n) "
        "| Delta | 95% CI / p-value | Status |"
    )
    lines.append("| :--- | :--- | :--- | ---: | ---: | ---: | :--- | :---: |")

    for r in results:
        metric = f"`{r.metric_name}`" if r.metric_name else "—"
        base_s = f"`{r.expected}`" if r.expected is not None else "—"
        if r.n_baseline is not None:
            base_s += f" ({r.n_baseline})"
        cand_s = f"`{r.observed}`" if r.observed is not None else "—"
        if r.n_candidate is not None:
            cand_s += f" ({r.n_candidate})"
        delta_s = f"**{r.effect_size_pct:+.2f}%**" if r.effect_size_pct is not None else "—"
        stat_parts: list[str] = []
        if r.ci_low is not None and r.ci_high is not None:
            stat_parts.append(f"`[{r.ci_low:+.2f}%, {r.ci_high:+.2f}%]`")
        if r.p_value is not None:
            stat_parts.append(f"(`p={r.p_value:.4g}`)")
        stat_s = " ".join(stat_parts) if stat_parts else "—"
        lines.append(
            f"| `{r.assertion_name}` | {r.scope} | {metric} | {base_s} | {cand_s} | "
            f"{delta_s} | {stat_s} | **{r.status}** |"
        )

    if diff_hint:
        lines.extend(
            [
                "",
                "<details><summary>Inspect & Reproduce</summary>",
                "",
                "```bash",
                diff_hint,
                "```",
                "</details>",
            ]
        )
    return "\n".join(lines) + "\n"


def format_json_report(
    results: Sequence[AssertionResult],
    *,
    campaign_id: str,
    exit_code: int = 0,
    metadata: Mapping[str, Any] | None = None,
) -> str:
    """Render structured JSON verification report."""
    doc = {
        "schema_version": IR_SCHEMA_VERSION,
        "campaign_id": campaign_id,
        "exit_code": exit_code,
        "summary": {
            "total": len(results),
            "pass": sum(1 for r in results if r.status == "PASS"),
            "warn": sum(1 for r in results if r.status == "WARN"),
            "fail": sum(1 for r in results if r.status == "FAIL"),
        },
        "metadata": dict(metadata or {}),
        "results": [r.to_dict() for r in results],
    }
    return json.dumps(doc, indent=2)


__all__ = [
    "format_junit_xml",
    "format_sarif_json",
    "format_markdown_report",
    "format_json_report",
]
