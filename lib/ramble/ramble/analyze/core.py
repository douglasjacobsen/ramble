# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Ramble 2.0 Analysis SDK (`ramble.analyze`, ADR-14)."""

from __future__ import annotations

import json
import math
import operator
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from ramble.analyze.backend import (
    CANONICAL_TABLES,
    AnalyticalDataset,
    QueryEngine,
    SchemaOrigin,
    load_dataset_from_path,
)
from ramble.analyze.profilers import parse_kineto_trace, parse_nsys_or_xprof_json
from ramble.ir import IR_SCHEMA_VERSION
from ramble.verify.evaluators import safe_eval_formula
from ramble.verify.models import AssertionResult
from ramble.verify.reporters import format_markdown_report
from ramble.verify.stats import (
    Direction,
    StatMethod,
    benjamini_hochberg_adjust,
    run_statistical_comparison,
)
from ramble.verify.v1_readers import (
    evaluate_safe_predicate,
    get_v1_results_reader,
)


def _parse_json_dict(raw: Any) -> dict[str, Any]:
    if isinstance(raw, Mapping):
        return dict(raw)
    if isinstance(raw, str) and raw.strip():
        try:
            loaded = json.loads(raw)
            if isinstance(loaded, Mapping):
                return dict(loaded)
        except json.JSONDecodeError:
            pass
    return {}


def _to_dataframe(
    rows: list[dict[str, Any]], *, prefer: Literal["pandas", "polars", "records"] = "pandas"
) -> Any:
    if prefer == "polars":
        try:
            import polars as pl  # type: ignore[import-not-found]

            return pl.DataFrame(rows)
        except ImportError:
            pass
    if prefer in ("pandas", "polars"):
        try:
            import pandas as pd

            return pd.DataFrame(rows)
        except ImportError:
            pass
    return rows


@dataclass(frozen=True)
class ParetoResult:
    """Multi-objective Pareto frontier result (RFC 004 Section 5.1)."""

    frontier_runs: Any
    all_runs: Any
    hypervolume: float | None
    knee_run_id: str | None
    frontier_run_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class DiffReport:
    """Statistical comparison report shared with `ramble.verify` (INV-5)."""

    rows: list[dict[str, Any]]
    assertions: list[AssertionResult]
    summary_markdown: str

    def to_polars(self) -> Any:
        try:
            import polars as pl  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "DiffReport.to_polars() requires optional dependency 'polars'. "
                "Install with: pip install 'ramble[analysis]'"
            ) from exc
        return pl.DataFrame(self.rows)

    def to_pandas(self) -> Any:
        try:
            import pandas as pd
        except ImportError as exc:
            raise ImportError("DiffReport.to_pandas() requires 'pandas'.") from exc
        return pd.DataFrame(self.rows)


@dataclass(frozen=True)
class StructuralRunDiff:
    """Five-axis structural provenance & result diff (`ramble diff <runA> <runB>`)."""

    run_a: str
    run_b: str
    ir_and_params: dict[str, Any] = field(default_factory=dict)
    environment: dict[str, Any] = field(default_factory=dict)
    hardware: dict[str, Any] = field(default_factory=dict)
    metrics_and_curves: dict[str, Any] = field(default_factory=dict)
    assertions_and_artifacts: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_a": self.run_a,
            "run_b": self.run_b,
            "ir_and_params": self.ir_and_params,
            "environment": self.environment,
            "hardware": self.hardware,
            "metrics_and_curves": self.metrics_and_curves,
            "assertions_and_artifacts": self.assertions_and_artifacts,
        }

    def format_text(self) -> str:
        lines = [f"=== Ramble 5-Axis Diff: {self.run_a} vs {self.run_b} ==="]
        sections = [
            ("1. IR & Parameters", self.ir_and_params),
            ("2. Software Environment", self.environment),
            ("3. Hardware & Topology", self.hardware),
            ("4. Metrics & Curves", self.metrics_and_curves),
            ("5. Assertions & Artifacts", self.assertions_and_artifacts),
        ]
        for title, body in sections:
            if not body:
                continue
            lines.append(f"\n[{title}]")
            lines.append(json.dumps(body, indent=2, sort_keys=True, default=str))
        return "\n".join(lines)

    def format_markdown(self) -> str:
        lines = [f"### Ramble 5-Axis Run Diff: `{self.run_a}` vs `{self.run_b}`", ""]
        if self.environment:
            status = "IDENTICAL" if self.environment.get("identical") else "CHANGED"
            lines.append(
                f"- **Environment (`env_hash`):** `{status}` "
                f"(`{self.environment.get('env_hash_a')}` vs "
                f"`{self.environment.get('env_hash_b')}`)"
            )
        if self.ir_and_params:
            lines.append(
                f"- **Params Changed:** `{len(self.ir_and_params.get('changed', {}))}` · "
                f"Added: `{len(self.ir_and_params.get('added', {}))}` · "
                f"Removed: `{len(self.ir_and_params.get('removed', {}))}`"
            )
        if self.metrics_and_curves and self.metrics_and_curves.get("metrics"):
            lines.extend(
                [
                    "",
                    "| Metric | Run A | Run B | Abs Delta | Pct Delta |",
                    "| :--- | ---: | ---: | ---: | ---: |",
                ]
            )
            for mname, mdiff in sorted(self.metrics_and_curves["metrics"].items()):
                pct = f"{mdiff['pct_delta']:+.2f}%" if mdiff.get("pct_delta") is not None else "—"
                abs_d = f"{mdiff['abs_delta']:+.4g}" if mdiff.get("abs_delta") is not None else "—"
                lines.append(
                    f"| `{mname}` | `{mdiff.get('run_a')}` | `{mdiff.get('run_b')}` "
                    f"| `{abs_d}` | `{pct}` |"
                )
        return "\n".join(lines) + "\n"


def _compute_hypervolume_nd(points: list[tuple[float, ...]], ref: tuple[float, ...]) -> float:
    """Exact hypervolume in minimization coordinates dominated by `ref`."""
    # Keep only points strictly inside ref in every dimension
    valid = [p for p in points if all(pi < ri for pi, ri in zip(p, ref))]
    if not valid:
        return 0.0
    dim = len(ref)
    if dim == 1:
        return max(0.0, ref[0] - min(p[0] for p in valid))
    if dim == 2:
        # Exact O(K log K) 2D skyline area
        valid.sort(key=operator.itemgetter(0, 1))
        hv = 0.0
        cur_y = ref[1]
        for x, y in valid:
            if y < cur_y:
                hv += (ref[0] - x) * (cur_y - y)
                cur_y = y
        return hv
    # Recursive dimension slicing along last axis (ascending sweep)
    valid.sort(key=operator.itemgetter(-1))
    hv = 0.0
    prefix: list[tuple[float, ...]] = []
    for idx, p in enumerate(valid):
        prefix.append(p[:-1])
        next_z = valid[idx + 1][-1] if idx + 1 < len(valid) else ref[-1]
        dz = next_z - p[-1]
        if dz > 0.0:
            hv += dz * _compute_hypervolume_nd(prefix, ref[:-1])
    return hv


class CampaignAnalysis:
    """Zero-copy read-only analytical handle over one or more Ramble 2.0 campaigns or v1 DBs."""

    def __init__(
        self,
        dataset: AnalyticalDataset,
        *,
        prefer_duckdb: bool = True,
        peak_tflops_by_system: Mapping[str, Mapping[str, float]] | None = None,
    ) -> None:
        self._dataset = dataset
        self._prefer_duckdb = prefer_duckdb
        self._engine = QueryEngine(dataset, prefer_duckdb=prefer_duckdb)
        self._peak_tflops_by_system: dict[str, dict[str, float]] = {
            k: dict(v) for k, v in (peak_tflops_by_system or {}).items()
        }

    @classmethod
    def from_tables(
        cls,
        *,
        campaigns: Sequence[Mapping[str, Any]] = (),
        runs: Sequence[Mapping[str, Any]] = (),
        attempts: Sequence[Mapping[str, Any]] = (),
        metrics_summary: Sequence[Mapping[str, Any]] = (),
        metrics_timeseries: Sequence[Mapping[str, Any]] = (),
        assertions: Sequence[Mapping[str, Any]] = (),
        artifacts: Sequence[Mapping[str, Any]] = (),
        schema_origin: SchemaOrigin = "lakehouse_v2",
        prefer_duckdb: bool = True,
        peak_tflops_by_system: Mapping[str, Mapping[str, float]] | None = None,
    ) -> CampaignAnalysis:
        ds = AnalyticalDataset(
            campaigns=[dict(r) for r in campaigns],
            runs=[dict(r) for r in runs],
            attempts=[dict(r) for r in attempts],
            metrics_summary=[dict(r) for r in metrics_summary],
            metrics_timeseries=[dict(r) for r in metrics_timeseries],
            assertions=[dict(r) for r in assertions],
            artifacts=[dict(r) for r in artifacts],
            schema_origin=schema_origin,
        )
        return cls(ds, prefer_duckdb=prefer_duckdb, peak_tflops_by_system=peak_tflops_by_system)

    @property
    def schema_origin(self) -> SchemaOrigin:
        return self._dataset.schema_origin

    @property
    def engine_name(self) -> Literal["duckdb", "sqlite"]:
        return self._engine.engine_name

    def close(self) -> None:
        self._engine.close()

    # ------------------------------------------------------------------
    # Internal Enriched Run Records Helper
    # ------------------------------------------------------------------

    def _enriched_runs(self) -> list[dict[str, Any]]:
        metrics_by_run: dict[tuple[str, str], dict[str, float]] = {}
        for m in self._dataset.metrics_summary:
            key = (str(m.get("campaign_id", "")), str(m.get("run_id", "")))
            val = m.get("value")
            if val is not None and not isinstance(val, bool):
                try:
                    metrics_by_run.setdefault(key, {})[str(m["metric_name"])] = float(val)
                except (ValueError, TypeError):
                    pass

        out: list[dict[str, Any]] = []
        for r in self._dataset.runs:
            cid = str(r.get("campaign_id", ""))
            rid = str(r.get("run_id", ""))
            params = _parse_json_dict(r.get("params"))
            metrics = dict(metrics_by_run.get((cid, rid), {}))
            if isinstance(r.get("metrics"), Mapping):
                for mk, mv in r["metrics"].items():
                    if isinstance(mv, (int, float)) and not isinstance(mv, bool):
                        metrics[str(mk)] = float(mv)
            rec = dict(r)
            rec["params"] = params
            rec["metrics"] = metrics
            out.append(rec)
        return out

    def _extract_value(self, run: Mapping[str, Any], field_name: str) -> Any:
        if field_name in run and field_name not in ("params", "metrics"):
            return run[field_name]
        if field_name.startswith("params."):
            return _parse_json_dict(run.get("params")).get(field_name[len("params.") :])
        if field_name.startswith("metrics."):
            return (run.get("metrics") or {}).get(field_name[len("metrics.") :])
        params = _parse_json_dict(run.get("params"))
        if field_name in params:
            return params[field_name]
        metrics = run.get("metrics") or {}
        if field_name in metrics:
            return metrics[field_name]
        return run.get(field_name)

    # ------------------------------------------------------------------
    # Filtering, Unioning & Read-Only SQL
    # ------------------------------------------------------------------

    def filter(
        self,
        *,
        status: Sequence[str] | None = None,
        system: str | None = None,
        workload: str | None = None,
        where: str | None = None,
    ) -> CampaignAnalysis:
        allowed_status = {str(s).upper() for s in status} if status is not None else None
        kept_runs: list[dict[str, Any]] = []
        kept_keys: set[tuple[str, str]] = set()

        for rec in self._enriched_runs():
            if (
                allowed_status is not None
                and str(rec.get("status", "")).upper() not in allowed_status
            ):
                continue
            if system is not None and str(rec.get("system", "")) != system:
                continue
            if workload is not None and str(rec.get("workload", "")) != workload:
                continue
            if where is not None and not evaluate_safe_predicate(rec, where):
                continue
            kept_keys.add((str(rec.get("campaign_id", "")), str(rec.get("run_id", ""))))

        kept_runs = [
            dict(r)
            for r in self._dataset.runs
            if (str(r.get("campaign_id", "")), str(r.get("run_id", ""))) in kept_keys
        ]

        kept_cids = {cid for cid, _ in kept_keys}
        ds = AnalyticalDataset(
            campaigns=[
                dict(c)
                for c in self._dataset.campaigns
                if str(c.get("campaign_id", "")) in kept_cids
            ],
            runs=kept_runs,
            attempts=[
                dict(a)
                for a in self._dataset.attempts
                if (str(a.get("campaign_id", "")), str(a.get("run_id", ""))) in kept_keys
            ],
            metrics_summary=[
                dict(m)
                for m in self._dataset.metrics_summary
                if (str(m.get("campaign_id", "")), str(m.get("run_id", ""))) in kept_keys
            ],
            metrics_timeseries=[
                dict(t)
                for t in self._dataset.metrics_timeseries
                if (str(t.get("campaign_id", "")), str(t.get("run_id", ""))) in kept_keys
            ],
            assertions=[
                dict(s)
                for s in self._dataset.assertions
                if s.get("run_id") is None
                or (str(s.get("campaign_id", "")), str(s.get("run_id", ""))) in kept_keys
            ],
            artifacts=[
                dict(a)
                for a in self._dataset.artifacts
                if a.get("run_id") is None
                or (str(a.get("campaign_id", "")), str(a.get("run_id", ""))) in kept_keys
            ],
            schema_origin=self.schema_origin,
            source_path=self._dataset.source_path,
        )
        return CampaignAnalysis(
            ds,
            prefer_duckdb=self._prefer_duckdb,
            peak_tflops_by_system=self._peak_tflops_by_system,
        )

    def union_with(
        self,
        *others: CampaignAnalysis,
        label_column: str | None = "source_label",
    ) -> CampaignAnalysis:
        all_handles = [self, *others]
        origins = {h.schema_origin for h in all_handles}
        combined_origin: SchemaOrigin = next(iter(origins)) if len(origins) == 1 else "mixed"
        combined = AnalyticalDataset(schema_origin=combined_origin)
        merged_peaks: dict[str, dict[str, float]] = {}

        for idx, handle in enumerate(all_handles):
            merged_peaks.update(handle._peak_tflops_by_system)
            label = f"{handle.schema_origin}:{idx}"
            for tbl in CANONICAL_TABLES:
                target_list = getattr(combined, tbl)
                for row in getattr(handle._dataset, tbl):
                    rcopy = dict(row)
                    if tbl == "runs" and label_column and not rcopy.get(label_column):
                        rcopy[label_column] = label
                    target_list.append(rcopy)

        return CampaignAnalysis(
            combined,
            prefer_duckdb=self._prefer_duckdb,
            peak_tflops_by_system=merged_peaks,
        )

    def query(
        self,
        sql: str,
        params: Mapping[str, Any] | Sequence[Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Execute read-only SQL over all 7 tables + 6 views (DuckDB with SQLite fallback)."""
        _, rows = self._engine.execute_readonly(sql, params=params)
        return rows

    def query_with_columns(
        self,
        sql: str,
        params: Mapping[str, Any] | Sequence[Any] | None = None,
    ) -> tuple[list[str], list[dict[str, Any]]]:
        return self._engine.execute_readonly(sql, params=params)

    # ------------------------------------------------------------------
    # Zero-Copy DataFrame Exports
    # ------------------------------------------------------------------

    def to_records(self, table: str = "v_runs_wide") -> list[dict[str, Any]]:
        _, rows = self._engine.fetch_table_records(table)
        return rows

    def to_arrow(self, table: str = "v_runs_wide") -> Any:
        return self._engine.fetch_arrow(table)

    def to_polars(self, table: str = "v_runs_wide", *, lazy: bool = False) -> Any:
        try:
            import polars as pl  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "to_polars() requires optional dependency 'polars'. "
                "Install with: pip install 'ramble[analysis]'"
            ) from exc
        arrow_tbl = self.to_arrow(table)
        df = pl.from_arrow(arrow_tbl)
        return df.lazy() if lazy else df

    def to_pandas(self, table: str = "v_runs_wide") -> Any:
        try:
            import pandas as pd
        except ImportError as exc:
            raise ImportError("to_pandas() requires 'pandas'.") from exc
        rows = self.to_records(table)
        return pd.DataFrame(rows)

    def timeseries(
        self,
        metrics: Sequence[str] | None = None,
        *,
        run_ids: Sequence[str] | None = None,
        scope: Literal["global", "node", "rank"] = "global",
        concat_attempts: bool = True,
        backend: Literal["polars", "pandas", "arrow", "records"] = "pandas",
    ) -> Any:
        source_tbl = "v_timeseries_stitched" if concat_attempts else "metrics_timeseries"
        rows = self.to_records(source_tbl)
        filtered = [
            r
            for r in rows
            if (metrics is None or r.get("metric_name") in metrics)
            and (run_ids is None or r.get("run_id") in run_ids)
            and (r.get("scope") in (None, scope))
        ]
        if backend == "records":
            return filtered
        if backend == "arrow":
            try:
                import pyarrow as pa
            except ImportError as exc:
                raise ImportError("backend='arrow' requires pyarrow") from exc
            return pa.Table.from_pylist(filtered) if filtered else pa.table({})
        if backend == "polars":
            try:
                import polars as pl  # type: ignore[import-not-found]

                return pl.DataFrame(filtered)
            except ImportError as exc:
                raise ImportError(
                    "backend='polars' requires optional dependency 'polars'."
                ) from exc
        return _to_dataframe(filtered, prefer="pandas")

    # ------------------------------------------------------------------
    # Built-In HPC + AI Analytical Primitives
    # ------------------------------------------------------------------

    def scaling_efficiency(
        self,
        metric: str,
        *,
        scale_param: str = "n_nodes",
        mode: Literal["strong", "weak"] = "strong",
        higher_is_better: bool = False,
        group_by: Sequence[str] = ("workload", "system", "env_hash"),
        baseline_scale: int | float | None = None,
        ci_level: float = 0.95,
    ) -> Any:
        """Compute strong/weak scaling efficiency & Karp-Flatt serial fraction (p = N / N_0)."""
        runs = [
            r for r in self._enriched_runs() if str(r.get("status", "")).upper() == "SUCCEEDED"
        ]
        groups: dict[tuple[Any, ...], dict[float, list[float]]] = {}
        for r in runs:
            scale_raw = self._extract_value(r, scale_param)
            if scale_raw is None:
                scale_raw = self._extract_value(r, f"params.{scale_param}")
            val = (r.get("metrics") or {}).get(metric)
            if val is None:
                val = r.get(metric)
            if scale_raw is None or val is None:
                continue
            gkey = tuple(self._extract_value(r, gk) for gk in group_by)
            groups.setdefault(gkey, {}).setdefault(float(scale_raw), []).append(float(val))

        z_crit = 1.96 if abs(ci_level - 0.95) < 0.01 else 1.645
        out_rows: list[dict[str, Any]] = []
        for gkey, scale_map in sorted(groups.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
            scales = sorted(scale_map.keys())
            n0 = float(baseline_scale) if baseline_scale is not None else scales[0]
            if n0 not in scale_map:
                continue
            base_vals = scale_map[n0]
            base_mean = sum(base_vals) / len(base_vals)
            for n_val in scales:
                vals = scale_map[n_val]
                n_runs = len(vals)
                mean_v = sum(vals) / n_runs
                std_v = (
                    math.sqrt(sum((x - mean_v) ** 2 for x in vals) / (n_runs - 1))
                    if n_runs > 1
                    else 0.0
                )
                half_w = z_crit * (std_v / math.sqrt(n_runs)) if n_runs > 1 else 0.0
                p_ratio = n_val / n0
                ideal_speedup = p_ratio if mode == "strong" else 1.0
                if mode == "strong":
                    actual_speedup = (
                        (mean_v / base_mean) if higher_is_better else (base_mean / mean_v)
                    )
                    efficiency = actual_speedup / p_ratio
                else:
                    efficiency = (
                        ((mean_v / n_val) / (base_mean / n0))
                        if higher_is_better
                        else (base_mean / mean_v)
                    )
                    actual_speedup = efficiency * p_ratio

                # Karp-Flatt serial fraction using relative processor ratio p = N / N_0
                kf: float | None = None
                if n_val > n0 and actual_speedup > 0.0 and p_ratio > 1.0:
                    kf = ((1.0 / actual_speedup) - (1.0 / p_ratio)) / (1.0 - (1.0 / p_ratio))

                row: dict[str, Any] = dict(zip(group_by, gkey))
                row.update(
                    {
                        "scale_value": n_val,
                        "n_runs": n_runs,
                        "mean": mean_v,
                        "std": std_v,
                        "ci_low": mean_v - half_w,
                        "ci_high": mean_v + half_w,
                        "ideal_speedup": ideal_speedup,
                        "actual_speedup": actual_speedup,
                        "efficiency": efficiency,
                        "karp_flatt_serial_fraction": kf,
                    }
                )
                out_rows.append(row)
        return _to_dataframe(out_rows, prefer="pandas")

    def mfu_summary(
        self,
        *,
        tflops_metric: str | None = None,
        tokens_per_sec_metric: str | None = None,
        model_flops_per_token: float | None = None,
        accel_count_param: str = "n_gpus",
        dtype: Literal["fp32", "tf32", "bf16", "fp16", "fp8", "fp4"] = "bf16",
        peak_tflops_override: float | None = None,
        activation_checkpointing: bool = False,
    ) -> Any:
        """Compute MFU, HFU, $/1M tokens, and J/token across SUCCEEDED runs."""
        runs = [
            r for r in self._enriched_runs() if str(r.get("status", "")).upper() == "SUCCEEDED"
        ]
        rows: list[dict[str, Any]] = []
        for r in runs:
            metrics = r.get("metrics") or {}
            n_accel_raw = self._extract_value(r, accel_count_param)
            if n_accel_raw is None:
                n_accel_raw = self._extract_value(r, f"params.{accel_count_param}")
            n_accel = float(n_accel_raw) if n_accel_raw is not None else 1.0

            tps = (
                float(metrics[tokens_per_sec_metric])
                if tokens_per_sec_metric and tokens_per_sec_metric in metrics
                else None
            )
            achieved_tflops: float | None = None
            if tflops_metric and tflops_metric in metrics:
                achieved_tflops = float(metrics[tflops_metric])
            elif tps is not None and model_flops_per_token is not None and n_accel > 0.0:
                achieved_tflops = (tps * model_flops_per_token) / (1e12 * n_accel)

            sys_name = str(r.get("system", ""))
            peak_tflops = peak_tflops_override
            if peak_tflops is None:
                peak_tflops = self._peak_tflops_by_system.get(sys_name, {}).get(dtype)

            mfu_pct = (
                100.0 * achieved_tflops / peak_tflops
                if achieved_tflops is not None and peak_tflops and peak_tflops > 0.0
                else None
            )
            hfu_pct = (
                (mfu_pct * (4.0 / 3.0) if activation_checkpointing else mfu_pct)
                if mfu_pct is not None
                else None
            )

            wall_sec = r.get("wall_sec")
            cost_usd = r.get("cost_usd")
            energy_kwh = r.get("energy_kwh")
            total_tokens = (tps * float(wall_sec)) if (tps is not None and wall_sec) else None
            usd_per_1m = (
                (float(cost_usd) / (total_tokens / 1e6))
                if (cost_usd is not None and total_tokens and total_tokens > 0.0)
                else None
            )
            joules_per_tok = (
                ((float(energy_kwh) * 3.6e6) / total_tokens)
                if (energy_kwh is not None and total_tokens and total_tokens > 0.0)
                else None
            )
            rows.append(
                {
                    "campaign_id": r.get("campaign_id"),
                    "run_id": r.get("run_id"),
                    "system": sys_name,
                    "workload": r.get("workload"),
                    "n_accel": n_accel,
                    "dtype": dtype,
                    "achieved_tflops_per_accel": achieved_tflops,
                    "peak_tflops_per_accel": peak_tflops,
                    "mfu_pct": mfu_pct,
                    "hfu_pct": hfu_pct,
                    "usd_per_1m_tokens": usd_per_1m,
                    "joules_per_token": joules_per_tok,
                }
            )
        return _to_dataframe(rows, prefer="pandas")

    def pareto_frontier(
        self,
        x: str,
        y: str,
        *,
        minimize_x: bool = True,
        maximize_y: bool = True,
        extra_objectives: Sequence[tuple[str, Literal["min", "max"]]] = (),
        constraints: Mapping[str, str] | None = None,
        ref_point: tuple[float, ...] | None = None,
    ) -> ParetoResult:
        """Exact O(N log N) 2D skyline (or d-D non-dominated sort), hypervolume & knee point."""
        objectives: list[tuple[str, bool]] = [
            (x, minimize_x),
            (y, not maximize_y),
            *[(name, mode == "min") for name, mode in extra_objectives],
        ]

        candidates: list[tuple[dict[str, Any], tuple[float, ...]]] = []
        for r in self._enriched_runs():
            if str(r.get("status", "")).upper() != "SUCCEEDED":
                continue
            # Check constraints (e.g., {"eval/accuracy": ">= 0.85"})
            if constraints:
                ok_c = True
                for ck, cexpr in constraints.items():
                    cval = self._extract_value(r, ck)
                    if cval is None:
                        ok_c = False
                        break
                    expr_str = cexpr.strip()
                    if expr_str.startswith(("==", "!=", "<=", ">=", "<", ">")):
                        expr_str = f"value {expr_str}"
                    if not bool(safe_eval_formula(expr_str, {"value": float(cval)})):
                        ok_c = False
                        break
                if not ok_c:
                    continue

            coords: list[float] = []
            missing = False
            for oname, is_min in objectives:
                v = self._extract_value(r, oname)
                if v is None:
                    missing = True
                    break
                fv = float(v)
                coords.append(fv if is_min else -fv)
            if missing:
                continue
            row_copy = {
                "run_id": r.get("run_id"),
                "campaign_id": r.get("campaign_id"),
                "workload": r.get("workload"),
                "system": r.get("system"),
                **{oname: float(self._extract_value(r, oname)) for oname, _ in objectives},
            }
            candidates.append((row_copy, tuple(coords)))

        if not candidates:
            empty_df = _to_dataframe([], prefer="pandas")
            return ParetoResult(
                frontier_runs=empty_df,
                all_runs=empty_df,
                hypervolume=0.0,
                knee_run_id=None,
                frontier_run_ids=(),
            )

        dim = len(objectives)
        frontier_indices: set[int] = set()
        if dim == 2:
            # Exact O(N log N) 2D skyline sweep in minimization coordinates
            order = sorted(
                range(len(candidates)), key=lambda i: (candidates[i][1][0], candidates[i][1][1])
            )
            best_y = float("inf")
            last_kept_pt: tuple[float, float] | None = None
            for idx in order:
                pt = (candidates[idx][1][0], candidates[idx][1][1])
                if pt[1] < best_y:
                    frontier_indices.add(idx)
                    best_y = pt[1]
                    last_kept_pt = pt
                elif last_kept_pt is not None and pt == last_kept_pt:
                    frontier_indices.add(idx)
        else:
            # Exact d-D non-dominated sort
            n = len(candidates)
            for i in range(n):
                pi = candidates[i][1]
                dominated = False
                for j in range(n):
                    if i == j:
                        continue
                    pj = candidates[j][1]
                    if all(pj[k] <= pi[k] for k in range(dim)) and any(
                        pj[k] < pi[k] for k in range(dim)
                    ):
                        dominated = True
                        break
                if not dominated:
                    frontier_indices.add(i)

        all_rows: list[dict[str, Any]] = []
        frontier_rows: list[dict[str, Any]] = []
        frontier_pts: list[tuple[str, tuple[float, ...]]] = []
        for idx, (row_dict, pt) in enumerate(candidates):
            is_opt = idx in frontier_indices
            row_with_flag = dict(row_dict)
            row_with_flag["is_pareto_optimal"] = is_opt
            all_rows.append(row_with_flag)
            if is_opt:
                frontier_rows.append(row_with_flag)
                frontier_pts.append((str(row_dict["run_id"]), pt))

        # Sort frontier rows by primary objective ascending in minimization space
        frontier_pts.sort(key=operator.itemgetter(1))
        frontier_ids = tuple(rid for rid, _ in frontier_pts)

        # Compute hypervolume in minimization space
        if ref_point is not None:
            ref_min = tuple(
                float(rv) if is_min else -float(rv)
                for rv, (_, is_min) in zip(ref_point, objectives)
            )
        else:
            ref_min = tuple(
                max(pt[k] for _, pt in candidates)
                + max(
                    1e-6,
                    0.1
                    * (
                        max(pt[k] for _, pt in candidates) - min(pt[k] for _, pt in candidates)
                        or 1.0
                    ),
                )
                for k in range(dim)
            )
        hv = _compute_hypervolume_nd([pt for _, pt in frontier_pts], ref_min)

        # Compute knee point (maximum normalized perpendicular distance to utopian chord)
        knee_rid: str | None = None
        if len(frontier_pts) == 1:
            knee_rid = frontier_pts[0][0]
        elif len(frontier_pts) >= 2:
            mins = [min(pt[k] for _, pt in frontier_pts) for k in range(dim)]
            spans = [(max(pt[k] for _, pt in frontier_pts) - mins[k]) or 1.0 for k in range(dim)]
            norm_pts = [
                (rid, tuple((pt[k] - mins[k]) / spans[k] for k in range(dim)))
                for rid, pt in frontier_pts
            ]
            if dim == 2:
                x1, y1 = norm_pts[0][1]
                x2, y2 = norm_pts[-1][1]
                dx, dy = x2 - x1, y2 - y1
                denom = math.hypot(dx, dy) or 1.0
                best_dist = -1.0
                for rid, (nx, ny) in norm_pts:
                    dist = abs(dy * nx - dx * ny + x2 * y1 - y2 * x1) / denom
                    if dist > best_dist:
                        best_dist = dist
                        knee_rid = rid
            else:
                # Closest normalized point to utopian origin (0, ..., 0)
                knee_rid = min(norm_pts, key=lambda pair: math.sqrt(sum(c * c for c in pair[1])))[
                    0
                ]

        return ParetoResult(
            frontier_runs=_to_dataframe(frontier_rows, prefer="pandas"),
            all_runs=_to_dataframe(all_rows, prefer="pandas"),
            hypervolume=hv,
            knee_run_id=knee_rid,
            frontier_run_ids=frontier_ids,
        )

    def statistical_diff(
        self,
        baseline: CampaignAnalysis | str,
        candidate: CampaignAnalysis | str | None = None,
        *,
        metrics: Sequence[str] | None = None,
        method: StatMethod = "auto",
        alpha: float = 0.05,
        max_regression_pct: float = 3.0,
        fdr_correction: Literal["none", "bh"] = "bh",
        group_by: Sequence[str] = ("workload",),
        direction: Direction = "higher_is_better",
        bootstrap_resamples: int = 10000,
        bootstrap_seed: int = 20260101,
    ) -> DiffReport:
        """Delegates directly to `ramble.verify.stats` so notebooks match CI gates bit-for-bit."""
        base_handle = baseline if isinstance(baseline, CampaignAnalysis) else load(baseline)
        cand_handle = (
            self
            if candidate is None
            else (candidate if isinstance(candidate, CampaignAnalysis) else load(candidate))
        )

        base_runs = [
            r
            for r in base_handle._enriched_runs()
            if str(r.get("status", "")).upper() == "SUCCEEDED"
        ]
        cand_runs = [
            r
            for r in cand_handle._enriched_runs()
            if str(r.get("status", "")).upper() == "SUCCEEDED"
        ]

        if metrics is None:
            metric_set: set[str] = set()
            for r in cand_runs:
                metric_set.update((r.get("metrics") or {}).keys())
            metric_list = sorted(metric_set)
        else:
            metric_list = list(metrics)

        def _group_key(run: Mapping[str, Any]) -> tuple[Any, ...]:
            vals: list[Any] = []
            for gk in group_by:
                if gk == "params":
                    vals.append(json.dumps(_parse_json_dict(run.get("params")), sort_keys=True))
                else:
                    vals.append(self._extract_value(run, gk))
            return tuple(vals)

        raw_comparisons: list[tuple[str, tuple[Any, ...], Any]] = []
        for mname in metric_list:
            b_groups: dict[tuple[Any, ...], list[float]] = {}
            c_groups: dict[tuple[Any, ...], list[float]] = {}
            for r in base_runs:
                v = (r.get("metrics") or {}).get(mname)
                if v is not None:
                    b_groups.setdefault(_group_key(r), []).append(float(v))
            for r in cand_runs:
                v = (r.get("metrics") or {}).get(mname)
                if v is not None:
                    c_groups.setdefault(_group_key(r), []).append(float(v))
            for gkey in sorted(c_groups.keys(), key=lambda t: tuple(str(x) for x in t)):
                sr = run_statistical_comparison(
                    b_groups.get(gkey, ()),
                    c_groups[gkey],
                    method=method,
                    direction=direction,
                    alpha=alpha,
                    max_regression_pct=max_regression_pct,
                    bootstrap_resamples=bootstrap_resamples,
                    bootstrap_seed=bootstrap_seed,
                )
                raw_comparisons.append((mname, gkey, sr))

        raw_pvals = [sr.p_value for _, _, sr in raw_comparisons]
        if fdr_correction == "bh" and sum(1 for p in raw_pvals if p is not None) > 1:
            adj_pvals = benjamini_hochberg_adjust(raw_pvals)
        else:
            adj_pvals = list(raw_pvals)

        rows: list[dict[str, Any]] = []
        assertions: list[AssertionResult] = []
        camp_id = str(cand_runs[0].get("campaign_id", "analysis")) if cand_runs else "analysis"

        for (mname, gkey, sr), adj_p in zip(raw_comparisons, adj_pvals):
            eff_p = adj_p if adj_p is not None else sr.p_value
            regressed = sr.regressed
            if (
                fdr_correction == "bh"
                and eff_p is not None
                and sr.method in ("welch_t", "mann_whitney_u")
                and not sr.zero_variance
            ):
                regressed = bool(regressed and eff_p < alpha)
            status: Literal["PASS", "WARN", "FAIL"] = (
                "FAIL"
                if regressed
                else (
                    "WARN" if sr.insufficient_samples or sr.warning == "zero_baseline" else "PASS"
                )
            )
            group_dict = dict(zip(group_by, gkey))
            rows.append(
                {
                    **group_dict,
                    "metric": mname,
                    "baseline_est": None if math.isnan(sr.baseline_est) else sr.baseline_est,
                    "candidate_est": None if math.isnan(sr.candidate_est) else sr.candidate_est,
                    "n_baseline": sr.n_baseline,
                    "n_candidate": sr.n_candidate,
                    "delta_pct": sr.delta_pct,
                    "ci_low": sr.ci_low,
                    "ci_high": sr.ci_high,
                    "p_value": eff_p,
                    "method": sr.method,
                    "status": status,
                }
            )
            suffix = (
                "[" + ",".join(f"{k}={v}" for k, v in group_dict.items()) + "]"
                if group_dict
                else ""
            )
            assertions.append(
                AssertionResult(
                    schema_version=IR_SCHEMA_VERSION,
                    campaign_id=camp_id,
                    run_id=None,
                    assertion_name=f"stat_diff:{mname}{suffix}",
                    assertion_type="baseline_compare",
                    scope="campaign",
                    status=status,
                    metric_name=mname,
                    observed=None if math.isnan(sr.candidate_est) else sr.candidate_est,
                    expected=None if math.isnan(sr.baseline_est) else sr.baseline_est,
                    p_value=eff_p,
                    baseline_ref=base_handle.schema_origin,
                    message=f"{mname} delta={sr.delta_pct}",
                    effect_size_pct=sr.delta_pct,
                    ci_low=sr.ci_low,
                    ci_high=sr.ci_high,
                    n_baseline=sr.n_baseline,
                    n_candidate=sr.n_candidate,
                    test_method=sr.method,
                )
            )

        md = format_markdown_report(assertions, campaign_id=camp_id)
        return DiffReport(rows=rows, assertions=assertions, summary_markdown=md)

    def compare_with_v1(
        self,
        v1_source: CampaignAnalysis | str | Path,
        *,
        metrics: Sequence[str] | None = None,
        reader: str = "bigquery_v1",
        table: str | None = None,
        where: str | None = None,
        column_map: dict[str, str] | None = None,
        method: StatMethod = "auto",
        alpha: float = 0.05,
        max_regression_pct: float = 3.0,
        group_by: Sequence[str] = ("workload",),
        direction: Direction = "higher_is_better",
    ) -> DiffReport:
        """Load `v1_source` (if URI/path) via `load_v1_results` and run `statistical_diff`."""
        v1_handle = (
            v1_source
            if isinstance(v1_source, CampaignAnalysis)
            else load_v1_results(
                v1_source,
                reader=reader,
                table=table,
                where=where,
                column_map=column_map,
            )
        )
        return self.statistical_diff(
            v1_handle,
            metrics=metrics,
            method=method,
            alpha=alpha,
            max_regression_pct=max_regression_pct,
            group_by=group_by,
            direction=direction,
        )

    # ------------------------------------------------------------------
    # Five-Axis Structural Provenance & Result Diff (`ramble diff`)
    # ------------------------------------------------------------------

    def diff_runs(
        self,
        run_a: str,
        run_b: str,
        *,
        only: Sequence[str] | None = None,
        other: CampaignAnalysis | None = None,
    ) -> StructuralRunDiff:
        """Compute RFC 004 Section 5.2 five-axis structural diff between two runs."""
        axes = set(only) if only is not None else {"ir", "env", "hw", "metrics", "assertions"}
        target_b = other or self

        rec_a = next((r for r in self._enriched_runs() if r.get("run_id") == run_a), None)
        rec_b = next((r for r in target_b._enriched_runs() if r.get("run_id") == run_b), None)
        if rec_a is None:
            raise KeyError(f"Run '{run_a}' not found in dataset")
        if rec_b is None:
            raise KeyError(f"Run '{run_b}' not found in target dataset")

        # 1. IR & Parameters Diff
        ir_diff: dict[str, Any] = {}
        if "ir" in axes:
            pa = _parse_json_dict(rec_a.get("params"))
            pb = _parse_json_dict(rec_b.get("params"))
            all_keys = sorted(set(pa) | set(pb))
            ir_diff = {
                "workload_a": rec_a.get("workload"),
                "workload_b": rec_b.get("workload"),
                "added": {k: pb[k] for k in all_keys if k not in pa},
                "removed": {k: pa[k] for k in all_keys if k not in pb},
                "changed": {
                    k: {"run_a": pa[k], "run_b": pb[k]}
                    for k in all_keys
                    if k in pa and k in pb and pa[k] != pb[k]
                },
            }

        # 2. Software Environment (`env_hash`) Diff
        env_diff: dict[str, Any] = {}
        if "env" in axes:
            eh_a = rec_a.get("env_hash")
            eh_b = rec_b.get("env_hash")
            identical = eh_a == eh_b
            env_diff = {
                "identical": identical,
                "env_hash_a": eh_a,
                "env_hash_b": eh_b,
                "summary": f"IDENTICAL ({eh_a})" if identical else f"CHANGED ({eh_a} -> {eh_b})",
            }

        # 3. Hardware & Topology Diff
        hw_diff: dict[str, Any] = {}
        if "hw" in axes:
            att_a = [a for a in self._dataset.attempts if a.get("run_id") == run_a]
            att_b = [a for a in target_b._dataset.attempts if a.get("run_id") == run_b]
            last_a = max(att_a, key=lambda a: int(a.get("attempt", 0))) if att_a else {}
            last_b = max(att_b, key=lambda a: int(a.get("attempt", 0))) if att_b else {}
            hw_diff = {
                "system_a": rec_a.get("system"),
                "system_b": rec_b.get("system"),
                "nodes_a": last_a.get("nodes"),
                "nodes_b": last_b.get("nodes"),
                "excluded_nodes_a": last_a.get("excluded_nodes"),
                "excluded_nodes_b": last_b.get("excluded_nodes"),
                "host_topology_hash_a": last_a.get("host_topology_hash"),
                "host_topology_hash_b": last_b.get("host_topology_hash"),
            }

        # 4. Metrics & Curve Diff
        metrics_diff: dict[str, Any] = {}
        if "metrics" in axes:
            ma = rec_a.get("metrics") or {}
            mb = rec_b.get("metrics") or {}
            m_table: dict[str, dict[str, Any]] = {}
            for mname in sorted(set(ma) | set(mb)):
                va = ma.get(mname)
                vb = mb.get(mname)
                abs_d = (vb - va) if (va is not None and vb is not None) else None
                pct_d = (
                    (100.0 * (vb - va) / abs(va))
                    if (va is not None and vb is not None and va != 0.0)
                    else None
                )
                m_table[mname] = {
                    "run_a": va,
                    "run_b": vb,
                    "abs_delta": abs_d,
                    "pct_delta": pct_d,
                }
            metrics_diff = {
                "metrics": m_table,
                "wall_sec": {"run_a": rec_a.get("wall_sec"), "run_b": rec_b.get("wall_sec")},
                "cost_usd": {"run_a": rec_a.get("cost_usd"), "run_b": rec_b.get("cost_usd")},
                "energy_kwh": {"run_a": rec_a.get("energy_kwh"), "run_b": rec_b.get("energy_kwh")},
            }

        # 5. Assertions & Artifacts Diff
        asrt_art_diff: dict[str, Any] = {}
        if "assertions" in axes:
            asrt_a = {
                str(a.get("assertion_name")): a.get("status")
                for a in self._dataset.assertions
                if a.get("run_id") == run_a
            }
            asrt_b = {
                str(a.get("assertion_name")): a.get("status")
                for a in target_b._dataset.assertions
                if a.get("run_id") == run_b
            }
            flips = {
                name: {"run_a": asrt_a.get(name), "run_b": asrt_b.get(name)}
                for name in sorted(set(asrt_a) | set(asrt_b))
                if asrt_a.get(name) != asrt_b.get(name)
            }
            art_a = {
                str(a.get("role")): a.get("sha256_or_fingerprint")
                for a in self._dataset.artifacts
                if a.get("run_id") == run_a
            }
            art_b = {
                str(a.get("role")): a.get("sha256_or_fingerprint")
                for a in target_b._dataset.artifacts
                if a.get("run_id") == run_b
            }
            art_changes = {
                role: {"run_a": art_a.get(role), "run_b": art_b.get(role)}
                for role in sorted(set(art_a) | set(art_b))
                if art_a.get(role) != art_b.get(role)
            }
            asrt_art_diff = {
                "assertion_flips": flips,
                "artifact_fingerprint_changes": art_changes,
            }

        return StructuralRunDiff(
            run_a=run_a,
            run_b=run_b,
            ir_and_params=ir_diff,
            environment=env_diff,
            hardware=hw_diff,
            metrics_and_curves=metrics_diff,
            assertions_and_artifacts=asrt_art_diff,
        )

    # ------------------------------------------------------------------
    # Thicket / Hatchet Profiler Bridge (`to_thicket(join_params=True)`)
    # ------------------------------------------------------------------

    def to_thicket(
        self,
        *,
        join_params: bool = True,
        roles: Sequence[str] = ("profile_cali", "trace_kineto", "trace_nsys", "trace_xprof"),
        include_metrics: Sequence[str] | None = None,
        cache_dir: Path | None = None,
        thicket_module: Any = None,
    ) -> Any:
        """Load profiler artifacts into a multi-run Thicket ensemble with metadata joined."""
        th_mod: Any = thicket_module
        if th_mod is None:
            try:
                import thicket as _thicket_mod  # type: ignore[import-not-found]
            except ImportError as exc:
                raise ImportError(
                    "to_thicket() requires optional dependencies 'llnl-thicket' "
                    "and 'llnl-hatchet'. Install with: pip install 'ramble[analysis]'"
                ) from exc
            th_mod = _thicket_mod

        runs_by_id = {str(r["run_id"]): r for r in self._enriched_runs()}
        matching_arts = [
            a
            for a in self._dataset.artifacts
            if a.get("run_id") in runs_by_id
            and str(a.get("role", "")) in roles
            and str(a.get("status", "ACTIVE")) == "ACTIVE"
        ]
        if not matching_arts:
            raise ValueError(f"No active profiler artifacts found matching roles {roles}")

        cali_paths: list[str] = []
        cali_run_ids: list[str] = []
        trace_records: list[tuple[str, str, list[dict[str, Any]]]] = []

        for art in matching_arts:
            uri = str(art.get("uri", ""))
            local_p = Path(uri[len("file://") :] if uri.startswith("file://") else uri)
            role = str(art.get("role", ""))
            rid = str(art["run_id"])
            if role == "profile_cali":
                cali_paths.append(str(local_p))
                cali_run_ids.append(rid)
            elif role == "trace_kineto":
                trace_records.append((rid, role, parse_kineto_trace(local_p)))
            else:
                trace_records.append((rid, role, parse_nsys_or_xprof_json(local_p)))

        if cali_paths:
            th = th_mod.Thicket.from_caliperreader(cali_paths, disable_tqdm=True)
            ordered_rids = cali_run_ids
        else:
            # Build via Thicket adapter / synthetic frame constructor for Kineto/Nsight traces
            if hasattr(th_mod.Thicket, "from_ramble_traces"):
                th = th_mod.Thicket.from_ramble_traces(trace_records)
            else:
                th = th_mod.Thicket.from_caliperreader(
                    [rid for rid, _, _ in trace_records], disable_tqdm=True
                )
            ordered_rids = [rid for rid, _, _ in trace_records]

        if join_params and hasattr(th, "metadata"):
            meta_rows: list[dict[str, Any]] = []
            for rid in ordered_rids:
                run = runs_by_id[rid]
                row: dict[str, Any] = {
                    "campaign_id": run.get("campaign_id"),
                    "run_id": rid,
                    "workload": run.get("workload"),
                    "system": run.get("system"),
                    "env_hash": run.get("env_hash"),
                    "wall_sec": run.get("wall_sec"),
                    "cost_usd": run.get("cost_usd"),
                    "energy_kwh": run.get("energy_kwh"),
                    "attempts": run.get("attempts"),
                }
                for pk, pv in _parse_json_dict(run.get("params")).items():
                    row[f"param.{pk}"] = pv
                for mk, mv in (run.get("metrics") or {}).items():
                    if include_metrics is None or mk in include_metrics:
                        row[f"metric.{mk}"] = mv
                meta_rows.append(row)

            # Attach onto th.metadata (works with real pandas DataFrame or lightweight mock)
            if hasattr(th.metadata, "index") and len(th.metadata) == len(meta_rows):
                for col in sorted({k for r in meta_rows for k in r}):
                    th.metadata[col] = [r.get(col) for r in meta_rows]
            elif isinstance(th.metadata, list):
                th.metadata.extend(meta_rows)
            elif isinstance(th.metadata, dict):
                th.metadata["ramble_runs"] = meta_rows
        return th


# ---------------------------------------------------------------------------
# Top-Level SDK Entry Points (`load`, `load_many`, `load_v1_results`, `diff_runs`)
# ---------------------------------------------------------------------------


def load(
    source: str | Path | AnalyticalDataset,
    *,
    campaign_id: str | None = None,
    state_store: Any = None,
    include_live_events: bool = True,
    read_only: bool = True,
    prefer_duckdb: bool = True,
    peak_tflops_by_system: Mapping[str, Mapping[str, float]] | None = None,
) -> CampaignAnalysis:
    """Open a workspace directory, Parquet lakehouse, or SQLite fallback in read-only mode."""
    if isinstance(source, AnalyticalDataset):
        ds = source
    else:
        raw_str = str(source)
        path_str = raw_str[len("file://") :] if raw_str.startswith("file://") else raw_str
        ds = load_dataset_from_path(Path(path_str))

    # Optionally overlay in-flight StateStore snapshot runs when include_live_events=True
    if include_live_events and state_store is not None and campaign_id is not None:
        snap = state_store.get_campaign_snapshot(campaign_id)
        if snap is not None:
            existing_rids = {r.get("run_id") for r in ds.runs}
            for rid, rsnap in snap.runs.items():
                if rid not in existing_rids:
                    ds.runs.append(
                        {
                            "schema_version": IR_SCHEMA_VERSION,
                            "run_id": rid,
                            "campaign_id": campaign_id,
                            "workload": rsnap.workload,
                            "system": rsnap.system,
                            "env_hash": rsnap.env_hash,
                            "params": "{}",
                            "status": (
                                rsnap.status.value
                                if hasattr(rsnap.status, "value")
                                else str(rsnap.status)
                            ),
                            "attempts": rsnap.current_attempt,
                        }
                    )
                    for mname, mval in rsnap.latest_metrics.items():
                        ds.metrics_summary.append(
                            {
                                "schema_version": IR_SCHEMA_VERSION,
                                "campaign_id": campaign_id,
                                "run_id": rid,
                                "metric_name": mname,
                                "value": float(mval),
                                "context": "fom",
                                "source": "sdk",
                            }
                        )

    if campaign_id is not None:
        ds = AnalyticalDataset(
            campaigns=[c for c in ds.campaigns if c.get("campaign_id") == campaign_id],
            runs=[r for r in ds.runs if r.get("campaign_id") == campaign_id],
            attempts=[a for a in ds.attempts if a.get("campaign_id") == campaign_id],
            metrics_summary=[m for m in ds.metrics_summary if m.get("campaign_id") == campaign_id],
            metrics_timeseries=[
                t for t in ds.metrics_timeseries if t.get("campaign_id") == campaign_id
            ],
            assertions=[a for a in ds.assertions if a.get("campaign_id") == campaign_id],
            artifacts=[a for a in ds.artifacts if a.get("campaign_id") == campaign_id],
            schema_origin=ds.schema_origin,
            source_path=ds.source_path,
        )

    return CampaignAnalysis(
        ds,
        prefer_duckdb=prefer_duckdb,
        peak_tflops_by_system=peak_tflops_by_system,
    )


def load_many(
    sources: Sequence[str | Path | CampaignAnalysis],
    *,
    campaign_ids: Sequence[str] | None = None,
    prefer_duckdb: bool = True,
) -> CampaignAnalysis:
    """Union multiple workspaces, v2 campaigns, or v1 CampaignAnalysis handles into one view."""
    if not sources:
        return CampaignAnalysis(AnalyticalDataset(), prefer_duckdb=prefer_duckdb)
    handles = [
        src if isinstance(src, CampaignAnalysis) else load(src, prefer_duckdb=prefer_duckdb)
        for src in sources
    ]
    combined = handles[0].union_with(*handles[1:]) if len(handles) > 1 else handles[0]
    if campaign_ids is not None:
        cid_set = set(campaign_ids)
        ds = combined._dataset
        filtered_ds = AnalyticalDataset(
            campaigns=[c for c in ds.campaigns if c.get("campaign_id") in cid_set],
            runs=[r for r in ds.runs if r.get("campaign_id") in cid_set],
            attempts=[a for a in ds.attempts if a.get("campaign_id") in cid_set],
            metrics_summary=[m for m in ds.metrics_summary if m.get("campaign_id") in cid_set],
            metrics_timeseries=[
                t for t in ds.metrics_timeseries if t.get("campaign_id") in cid_set
            ],
            assertions=[a for a in ds.assertions if a.get("campaign_id") in cid_set],
            artifacts=[a for a in ds.artifacts if a.get("campaign_id") in cid_set],
            schema_origin=ds.schema_origin,
        )
        return CampaignAnalysis(filtered_ds, prefer_duckdb=prefer_duckdb)
    return combined


def load_v1_results(
    uri: str | Path,
    *,
    reader: Literal["bigquery_v1", "sql_v1", "json_v1"] | str = "bigquery_v1",
    table: str | None = None,
    where: str | None = None,
    column_map: dict[str, str] | None = None,
    limit: int | None = None,
    reader_instance: Any = None,
    prefer_duckdb: bool = True,
) -> CampaignAnalysis:
    """Read-only projection of an unchanged Ramble v1 results DB into `CampaignAnalysis`."""
    rdr = reader_instance or get_v1_results_reader(reader)
    records = rdr.read_runs_records(
        uri=str(uri),
        table=table,
        where=where,
        column_map=column_map,
        limit=limit,
    )
    runs_rows: list[dict[str, Any]] = []
    metrics_rows: list[dict[str, Any]] = []
    campaigns_seen: dict[str, dict[str, Any]] = {}

    for rec in records:
        cid = str(rec.get("campaign_id", "v1_results_db"))
        rid = str(rec.get("run_id", ""))
        if cid not in campaigns_seen:
            campaigns_seen[cid] = {
                "schema_version": IR_SCHEMA_VERSION,
                "campaign_id": cid,
                "name": cid,
                "mode": "matrix",
                "ir_json": "{}",
                "state_store_uri": str(uri),
                "status": "SUCCEEDED",
            }
        runs_rows.append(
            {
                "schema_version": IR_SCHEMA_VERSION,
                "run_id": rid,
                "campaign_id": cid,
                "application": rec.get("application"),
                "workload": rec.get("workload", "unknown"),
                "experiment_name": rec.get("experiment_name", rid),
                "system": rec.get("system", "v1"),
                "env_hash": rec.get("env_hash", "sha256:" + "0" * 64),
                "params": json.dumps(rec.get("params", {}), sort_keys=True),
                "status": rec.get("status", "SUCCEEDED"),
                "attempts": 1,
                "end_ts": rec.get("end_ts", ""),
                "wall_sec": rec.get("wall_sec"),
                "cost_usd": rec.get("cost_usd"),
                "energy_kwh": rec.get("energy_kwh"),
            }
        )
        for mname, mval in (rec.get("metrics") or {}).items():
            metrics_rows.append(
                {
                    "schema_version": IR_SCHEMA_VERSION,
                    "campaign_id": cid,
                    "run_id": rid,
                    "attempt": 1,
                    "metric_name": str(mname),
                    "value": float(mval),
                    "unit": (rec.get("metrics_units") or {}).get(mname, ""),
                    "context": "fom",
                    "source": "regex",
                    "fom_type": "MEASURE",
                }
            )

    ds = AnalyticalDataset(
        campaigns=list(campaigns_seen.values()),
        runs=runs_rows,
        metrics_summary=metrics_rows,
        schema_origin="v1_results_db",
    )
    return CampaignAnalysis(ds, prefer_duckdb=prefer_duckdb)


def diff_runs(
    analysis: CampaignAnalysis,
    run_a: str,
    run_b: str,
    *,
    only: Sequence[str] | None = None,
    other: CampaignAnalysis | None = None,
) -> StructuralRunDiff:
    """Convenience wrapper for 5-axis structural run diff."""
    return analysis.diff_runs(run_a, run_b, only=only, other=other)


__all__ = [
    "ParetoResult",
    "DiffReport",
    "StructuralRunDiff",
    "CampaignAnalysis",
    "load",
    "load_many",
    "load_v1_results",
    "diff_runs",
]
