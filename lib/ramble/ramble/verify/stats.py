# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Single Statistical Truth shared by `ramble.verify` and `ramble.analyze` (INV-5, ADR-13).

Core pure-Python 3.10+ stdlib implementation with optional SciPy acceleration.
"""

from __future__ import annotations

import math
import operator
import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

Direction = Literal["higher_is_better", "lower_is_better", "two_sided"]
StatMethod = Literal["none", "pct_tolerance", "welch_t", "mann_whitney_u", "bootstrap_ci", "auto"]
InsufficientAction = Literal["warn", "fail", "skip", "fallback_pct"]


@dataclass(frozen=True)
class SummaryStats:
    """Pre-aggregated baseline/candidate summary when raw samples are absent."""

    mean: float
    std: float
    n: int


@dataclass(frozen=True)
class StatTestResult:
    """Unified statistical comparison output consumed by `ramble.verify` & `ramble.analyze`."""

    method: str
    direction: Direction
    baseline_est: float
    candidate_est: float
    delta_pct: float | None
    p_value: float | None
    ci_low: float | None
    ci_high: float | None
    n_baseline: int
    n_candidate: int
    regressed: bool
    insufficient_samples: bool = False
    zero_variance: bool = False
    warning: str | None = None
    details: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Pure-Python Descriptive & Special Math Utilities
# ---------------------------------------------------------------------------


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs)


def _median(xs: Sequence[float]) -> float:
    s = sorted(xs)
    n = len(s)
    mid = n // 2
    if n % 2 == 1:
        return float(s[mid])
    return 0.5 * (s[mid - 1] + s[mid])


def _sample_var(xs: Sequence[float], mean_val: float | None = None) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    m = _mean(xs) if mean_val is None else mean_val
    return sum((x - m) ** 2 for x in xs) / (n - 1)


def _sample_std(xs: Sequence[float], mean_val: float | None = None) -> float:
    return math.sqrt(max(0.0, _sample_var(xs, mean_val)))


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile for q in [0, 1]."""
    n = len(sorted_vals)
    if n == 0:
        return float("nan")
    if n == 1:
        return float(sorted_vals[0])
    pos = max(0.0, min(1.0, q)) * (n - 1)
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _betacf(a: float, b: float, x: float) -> float:
    """Modified Lentz continued fraction for regularized incomplete beta."""
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """Compute regularized incomplete beta I_x(a, b) in pure Python."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_cdf(t_val: float, df: float) -> float:
    """Student-t CDF (uses scipy.stats.t when installed, else pure-Python incomplete beta)."""
    try:
        from scipy import stats as scipy_stats

        return float(scipy_stats.t.cdf(t_val, df))
    except ImportError:
        pass
    if df <= 0.0:
        return 0.5
    if math.isinf(t_val):
        return 1.0 if t_val > 0 else 0.0
    x = df / (df + t_val * t_val)
    ib = _regularized_incomplete_beta(0.5 * df, 0.5, x)
    if t_val >= 0.0:
        return 1.0 - 0.5 * ib
    return 0.5 * ib


def _normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def compute_delta_pct(
    baseline_est: float,
    candidate_est: float,
    direction: Direction = "higher_is_better",
) -> float | None:
    """Compute signed delta % where negative values always indicate regression."""
    denom = abs(baseline_est)
    if denom == 0.0:
        return None
    if direction == "lower_is_better":
        return 100.0 * (baseline_est - candidate_est) / denom
    # higher_is_better and two_sided
    return 100.0 * (candidate_est - baseline_est) / denom


def _is_practically_regressed(
    delta_pct: float | None,
    direction: Direction,
    max_regression_pct: float,
    *,
    baseline_est: float,
    candidate_est: float,
    atol: float | None = None,
) -> bool:
    if delta_pct is None:
        if atol is not None:
            diff = candidate_est - baseline_est
            if direction == "higher_is_better":
                return diff < -atol
            if direction == "lower_is_better":
                return diff > atol
            return abs(diff) > atol
        return False
    tau = abs(max_regression_pct)
    if direction == "two_sided":
        return abs(delta_pct) > tau
    return delta_pct < -tau


def iqr_anomaly_filter(values: Sequence[float], factor: float = 3.0) -> list[float]:
    """Filter extreme outliers outside [Q1 - factor*IQR, Q3 + factor*IQR] (e.g., iqr_3x)."""
    if len(values) < 4:
        return list(values)
    s = sorted(values)
    q1 = _percentile(s, 0.25)
    q3 = _percentile(s, 0.75)
    iqr = q3 - q1
    if iqr <= 0.0:
        return list(values)
    lo = q1 - factor * iqr
    hi = q3 + factor * iqr
    filtered = [v for v in values if lo <= v <= hi]
    return filtered if filtered else list(values)


# ---------------------------------------------------------------------------
# Statistical Test Implementations (RFC 004 Section 4.4)
# ---------------------------------------------------------------------------


def pct_tolerance_test(
    baseline: Sequence[float] | None,
    candidate: Sequence[float] | None,
    *,
    baseline_summary: SummaryStats | None = None,
    candidate_summary: SummaryStats | None = None,
    direction: Direction = "higher_is_better",
    max_regression_pct: float = 3.0,
    atol: float | None = None,
) -> StatTestResult:
    b_vals = [float(x) for x in (baseline or ())]
    c_vals = [float(y) for y in (candidate or ())]
    nb = len(b_vals) if b_vals else (baseline_summary.n if baseline_summary else 0)
    nc = len(c_vals) if c_vals else (candidate_summary.n if candidate_summary else 0)

    if nb < 1 or nc < 1:
        return StatTestResult(
            method="pct_tolerance",
            direction=direction,
            baseline_est=float("nan"),
            candidate_est=float("nan"),
            delta_pct=None,
            p_value=None,
            ci_low=None,
            ci_high=None,
            n_baseline=nb,
            n_candidate=nc,
            regressed=False,
            insufficient_samples=True,
            warning="insufficient_samples_for_pct_tolerance",
        )

    b_est = _mean(b_vals) if b_vals else baseline_summary.mean  # type: ignore[union-attr]
    c_est = _mean(c_vals) if c_vals else candidate_summary.mean  # type: ignore[union-attr]
    delta = compute_delta_pct(b_est, c_est, direction)
    warn: str | None = None
    if delta is None and atol is None:
        warn = "zero_baseline"
    regressed = _is_practically_regressed(
        delta,
        direction,
        max_regression_pct,
        baseline_est=b_est,
        candidate_est=c_est,
        atol=atol,
    )
    return StatTestResult(
        method="pct_tolerance",
        direction=direction,
        baseline_est=b_est,
        candidate_est=c_est,
        delta_pct=delta,
        p_value=None,
        ci_low=None,
        ci_high=None,
        n_baseline=nb,
        n_candidate=nc,
        regressed=regressed,
        warning=warn,
    )


def welch_t_test(
    baseline: Sequence[float] | None,
    candidate: Sequence[float] | None,
    *,
    baseline_summary: SummaryStats | None = None,
    candidate_summary: SummaryStats | None = None,
    direction: Direction = "higher_is_better",
    alpha: float = 0.05,
    max_regression_pct: float = 3.0,
    atol: float | None = None,
) -> StatTestResult:
    """Welch's unequal-variance t-test with RFC 004 zero-variance directional guard."""
    b_vals = [float(x) for x in (baseline or ())]
    c_vals = [float(y) for y in (candidate or ())]

    if b_vals:
        nb = len(b_vals)
        mx = _mean(b_vals)
        sx = _sample_std(b_vals, mx)
    elif baseline_summary is not None:
        nb = baseline_summary.n
        mx = baseline_summary.mean
        sx = baseline_summary.std
    else:
        nb, mx, sx = 0, float("nan"), 0.0

    if c_vals:
        nc = len(c_vals)
        my = _mean(c_vals)
        sy = _sample_std(c_vals, my)
    elif candidate_summary is not None:
        nc = candidate_summary.n
        my = candidate_summary.mean
        sy = candidate_summary.std
    else:
        nc, my, sy = 0, float("nan"), 0.0

    if nb < 3 or nc < 3:
        return StatTestResult(
            method="welch_t",
            direction=direction,
            baseline_est=mx,
            candidate_est=my,
            delta_pct=compute_delta_pct(mx, my, direction) if nb >= 1 and nc >= 1 else None,
            p_value=None,
            ci_low=None,
            ci_high=None,
            n_baseline=nb,
            n_candidate=nc,
            regressed=False,
            insufficient_samples=True,
            warning="insufficient_samples_for_welch_t",
        )

    delta = compute_delta_pct(mx, my, direction)
    # RFC 004 Zero-Variance Directional Guard
    if sx == 0.0 and sy == 0.0:
        if my == mx:
            return StatTestResult(
                method="welch_t",
                direction=direction,
                baseline_est=mx,
                candidate_est=my,
                delta_pct=0.0 if delta is not None else None,
                p_value=1.0,
                ci_low=0.0 if delta is not None else None,
                ci_high=0.0 if delta is not None else None,
                n_baseline=nb,
                n_candidate=nc,
                regressed=False,
                zero_variance=True,
                warning="zero_variance_identical",
            )
        practical = _is_practically_regressed(
            delta,
            direction,
            max_regression_pct,
            baseline_est=mx,
            candidate_est=my,
            atol=atol,
        )
        # Directional deterministic speedups must never falsely fail
        if direction in ("higher_is_better", "lower_is_better"):
            is_worse_dir = (my < mx) if direction == "higher_is_better" else (my > mx)
            p_val = 0.0 if is_worse_dir else 1.0
            regressed = bool(is_worse_dir and practical)
        else:
            p_val = 0.0
            regressed = practical
        return StatTestResult(
            method="welch_t",
            direction=direction,
            baseline_est=mx,
            candidate_est=my,
            delta_pct=delta,
            p_value=p_val,
            ci_low=delta,
            ci_high=delta,
            n_baseline=nb,
            n_candidate=nc,
            regressed=regressed,
            zero_variance=True,
            warning="zero_variance_directional_guard",
        )

    vx = (sx * sx) / nb
    vy = (sy * sy) / nc
    se2 = vx + vy
    se = math.sqrt(se2)
    t_stat = (my - mx) / se

    denom_df = ((vx * vx) / (nb - 1) if vx > 0.0 else 0.0) + (
        (vy * vy) / (nc - 1) if vy > 0.0 else 0.0
    )
    df = (se2 * se2) / denom_df if denom_df > 0.0 else float(nb + nc - 2)

    if direction == "higher_is_better":
        # H1: candidate < baseline (t < 0)
        p_val = student_t_cdf(t_stat, df)
    elif direction == "lower_is_better":
        # H1: candidate > baseline (t > 0)
        p_val = student_t_cdf(-t_stat, df)
    else:
        p_val = 2.0 * student_t_cdf(-abs(t_stat), df)
    p_val = max(0.0, min(1.0, p_val))

    practical = _is_practically_regressed(
        delta,
        direction,
        max_regression_pct,
        baseline_est=mx,
        candidate_est=my,
        atol=atol,
    )
    regressed = bool(p_val < alpha and practical)

    # Approximate 95% (1-alpha) CI on delta_pct via normal/t critical value
    try:
        from scipy import stats as scipy_stats

        t_crit = float(scipy_stats.t.ppf(1.0 - alpha / 2.0, df))
    except ImportError:
        t_crit = 1.96 if alpha <= 0.05 else 1.645
    ci_low: float | None = None
    ci_high: float | None = None
    if delta is not None and abs(mx) > 0.0:
        margin_pct = 100.0 * (t_crit * se) / abs(mx)
        ci_low = delta - margin_pct
        ci_high = delta + margin_pct

    return StatTestResult(
        method="welch_t",
        direction=direction,
        baseline_est=mx,
        candidate_est=my,
        delta_pct=delta,
        p_value=p_val,
        ci_low=ci_low,
        ci_high=ci_high,
        n_baseline=nb,
        n_candidate=nc,
        regressed=regressed,
        details={"t_stat": t_stat, "df": df, "se": se},
    )


def _rank_with_ties(combined: Sequence[float]) -> tuple[list[float], float]:
    """Return 1-indexed average ranks and tie correction sum(t^3 - t)."""
    n = len(combined)
    indexed = sorted(enumerate(combined), key=operator.itemgetter(1))
    ranks = [0.0] * n
    tie_sum = 0.0
    i = 0
    while i < n:
        j = i + 1
        while j < n and indexed[j][1] == indexed[i][1]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        count = j - i
        if count > 1:
            tie_sum += float(count**3 - count)
        for k in range(i, j):
            ranks[indexed[k][0]] = avg_rank
        i = j
    return ranks, tie_sum


def mann_whitney_u_test(
    baseline: Sequence[float],
    candidate: Sequence[float],
    *,
    direction: Direction = "higher_is_better",
    alpha: float = 0.05,
    max_regression_pct: float = 3.0,
    atol: float | None = None,
) -> StatTestResult:
    """Mann-Whitney U rank-sum test with tie correction and min-sample guard (n >= 5)."""
    b_vals = [float(x) for x in baseline]
    c_vals = [float(y) for y in candidate]
    nb, nc = len(b_vals), len(c_vals)
    b_med = _median(b_vals) if nb >= 1 else float("nan")
    c_med = _median(c_vals) if nc >= 1 else float("nan")
    delta = compute_delta_pct(b_med, c_med, direction) if nb >= 1 and nc >= 1 else None

    if nb < 5 or nc < 5:
        return StatTestResult(
            method="mann_whitney_u",
            direction=direction,
            baseline_est=b_med,
            candidate_est=c_med,
            delta_pct=delta,
            p_value=None,
            ci_low=None,
            ci_high=None,
            n_baseline=nb,
            n_candidate=nc,
            regressed=False,
            insufficient_samples=True,
            warning="insufficient_samples_for_mann_whitney_u",
        )

    # All identical across X U Y -> p = 1.0 (PASS)
    if len(set(b_vals) | set(c_vals)) == 1:
        return StatTestResult(
            method="mann_whitney_u",
            direction=direction,
            baseline_est=b_med,
            candidate_est=c_med,
            delta_pct=0.0 if delta is not None else None,
            p_value=1.0,
            ci_low=None,
            ci_high=None,
            n_baseline=nb,
            n_candidate=nc,
            regressed=False,
            zero_variance=True,
            warning="all_values_identical",
        )

    p_val: float
    u_stat: float
    try:
        from scipy import stats as scipy_stats

        alt = (
            "less"
            if direction == "higher_is_better"
            else ("greater" if direction == "lower_is_better" else "two-sided")
        )
        # Note: scipy mannwhitneyu(x, y, alternative="less") tests x < y;
        # candidate < baseline -> mannwhitneyu(candidate, baseline, "less")
        res = scipy_stats.mannwhitneyu(c_vals, b_vals, alternative=alt)
        u_stat = float(res.statistic)
        p_val = float(res.pvalue)
    except ImportError:
        combined = c_vals + b_vals
        ranks, tie_sum = _rank_with_ties(combined)
        r_c = sum(ranks[:nc])
        u_stat = r_c - nc * (nc + 1) / 2.0
        n_tot = nb + nc
        mean_u = 0.5 * nb * nc
        var_u = (nb * nc / 12.0) * (
            (n_tot + 1.0) - (tie_sum / (n_tot * (n_tot - 1.0)) if n_tot > 1 else 0.0)
        )
        if var_u <= 0.0:
            p_val = 1.0
        else:
            sd = math.sqrt(var_u)
            if direction == "higher_is_better":
                z = (u_stat - mean_u + 0.5) / sd
                p_val = _normal_cdf(z)
            elif direction == "lower_is_better":
                z = (u_stat - mean_u - 0.5) / sd
                p_val = 1.0 - _normal_cdf(z)
            else:
                z = (abs(u_stat - mean_u) - 0.5) / sd
                p_val = 2.0 * (1.0 - _normal_cdf(max(0.0, z)))
    p_val = max(0.0, min(1.0, p_val))
    rank_biserial = 1.0 - (2.0 * u_stat) / (nb * nc)

    practical = _is_practically_regressed(
        delta,
        direction,
        max_regression_pct,
        baseline_est=b_med,
        candidate_est=c_med,
        atol=atol,
    )
    regressed = bool(p_val < alpha and practical)
    return StatTestResult(
        method="mann_whitney_u",
        direction=direction,
        baseline_est=b_med,
        candidate_est=c_med,
        delta_pct=delta,
        p_value=p_val,
        ci_low=None,
        ci_high=None,
        n_baseline=nb,
        n_candidate=nc,
        regressed=regressed,
        details={"u_stat": u_stat, "rank_biserial": rank_biserial},
    )


def bootstrap_ci_test(
    baseline: Sequence[float],
    candidate: Sequence[float],
    *,
    direction: Direction = "higher_is_better",
    alpha: float = 0.05,
    max_regression_pct: float = 3.0,
    n_resamples: int = 10000,
    seed: int = 20260101,
    estimator: Literal["mean", "median"] = "mean",
    ci_rule: Literal["standard", "conservative"] = "standard",
    atol: float | None = None,
) -> StatTestResult:
    """Deterministic seeded bootstrap CI test on delta_pct with zero-variance & min-n guards."""
    b_vals = [float(x) for x in baseline]
    c_vals = [float(y) for y in candidate]
    nb, nc = len(b_vals), len(c_vals)
    est_fn = _mean if estimator == "mean" else _median
    b_est = est_fn(b_vals) if nb >= 1 else float("nan")
    c_est = est_fn(c_vals) if nc >= 1 else float("nan")
    delta = compute_delta_pct(b_est, c_est, direction) if nb >= 1 and nc >= 1 else None

    if nb < 5 or nc < 5:
        return StatTestResult(
            method="bootstrap_ci",
            direction=direction,
            baseline_est=b_est,
            candidate_est=c_est,
            delta_pct=delta,
            p_value=None,
            ci_low=None,
            ci_high=None,
            n_baseline=nb,
            n_candidate=nc,
            regressed=False,
            insufficient_samples=True,
            warning="insufficient_samples_for_bootstrap_ci",
        )

    sb = _sample_std(b_vals)
    sc = _sample_std(c_vals)
    if sb == 0.0 and sc == 0.0:
        practical = _is_practically_regressed(
            delta,
            direction,
            max_regression_pct,
            baseline_est=b_est,
            candidate_est=c_est,
            atol=atol,
        )
        if direction in ("higher_is_better", "lower_is_better"):
            is_worse = (c_est < b_est) if direction == "higher_is_better" else (c_est > b_est)
            p_val = 0.0 if is_worse else 1.0
            regressed = bool(is_worse and practical)
        else:
            p_val = 1.0 if c_est == b_est else 0.0
            regressed = practical
        return StatTestResult(
            method="bootstrap_ci",
            direction=direction,
            baseline_est=b_est,
            candidate_est=c_est,
            delta_pct=delta,
            p_value=p_val,
            ci_low=delta,
            ci_high=delta,
            n_baseline=nb,
            n_candidate=nc,
            regressed=regressed,
            zero_variance=True,
            warning="zero_variance_degenerate_ci",
        )

    rng = random.Random(seed)
    resamples = max(200, int(n_resamples))
    boot_deltas: list[float] = []
    choices = rng.choices
    for _ in range(resamples):
        xb = choices(b_vals, k=nb)
        yc = choices(c_vals, k=nc)
        eb = est_fn(xb)
        ec = est_fn(yc)
        d = compute_delta_pct(eb, ec, direction)
        if d is not None:
            boot_deltas.append(d)

    if not boot_deltas:
        return StatTestResult(
            method="bootstrap_ci",
            direction=direction,
            baseline_est=b_est,
            candidate_est=c_est,
            delta_pct=delta,
            p_value=None,
            ci_low=None,
            ci_high=None,
            n_baseline=nb,
            n_candidate=nc,
            regressed=False,
            warning="zero_baseline",
        )

    boot_deltas.sort()
    ci_low = _percentile(boot_deltas, alpha / 2.0)
    ci_high = _percentile(boot_deltas, 1.0 - alpha / 2.0)

    # Empirical bootstrap p-value against H0: no regression (delta_pct >= 0 for directional)
    m_boot = len(boot_deltas)
    if direction in ("higher_is_better", "lower_is_better"):
        # Fraction of bootstrap resamples >= 0 (shifted distribution)
        n_ge_zero = sum(1 for d in boot_deltas if d >= 0.0)
        p_val = (n_ge_zero + 1.0) / (m_boot + 1.0)
    else:
        n_ge = sum(1 for d in boot_deltas if d >= 0.0)
        n_le = sum(1 for d in boot_deltas if d <= 0.0)
        p_val = min(1.0, 2.0 * (min(n_ge, n_le) + 1.0) / (m_boot + 1.0))

    tau = abs(max_regression_pct)
    if direction == "two_sided":
        if ci_rule == "conservative":
            regressed = bool(ci_low < -tau or ci_high > tau)
        else:
            regressed = bool(ci_high < -tau or ci_low > tau)
    else:
        if ci_rule == "conservative":
            regressed = bool(ci_low < -tau)
        else:
            regressed = bool(ci_high < -tau)

    return StatTestResult(
        method="bootstrap_ci",
        direction=direction,
        baseline_est=b_est,
        candidate_est=c_est,
        delta_pct=delta,
        p_value=p_val,
        ci_low=ci_low,
        ci_high=ci_high,
        n_baseline=nb,
        n_candidate=nc,
        regressed=regressed,
        details={"resamples": resamples, "seed": seed, "estimator": estimator, "ci_rule": ci_rule},
    )


def run_statistical_comparison(
    baseline: Sequence[float] | None,
    candidate: Sequence[float] | None,
    *,
    method: StatMethod = "auto",
    baseline_summary: SummaryStats | None = None,
    candidate_summary: SummaryStats | None = None,
    direction: Direction = "higher_is_better",
    alpha: float = 0.05,
    max_regression_pct: float = 3.0,
    bootstrap_resamples: int = 10000,
    bootstrap_seed: int = 20260101,
    bootstrap_estimator: Literal["mean", "median"] = "mean",
    ci_rule: Literal["standard", "conservative"] = "standard",
    on_insufficient_samples: InsufficientAction = "fallback_pct",
    atol: float | None = None,
) -> StatTestResult:
    """Unified dispatcher for all 6 StatTestKind modes + `on_insufficient_samples` policy."""
    b_vals = [float(x) for x in (baseline or ())]
    c_vals = [float(y) for y in (candidate or ())]
    nb = len(b_vals) if b_vals else (baseline_summary.n if baseline_summary else 0)
    nc = len(c_vals) if c_vals else (candidate_summary.n if candidate_summary else 0)

    chosen: StatMethod = method
    if method == "auto":
        if len(b_vals) >= 5 and len(c_vals) >= 5:
            chosen = "bootstrap_ci"
        elif nb >= 3 and nc >= 3:
            chosen = "welch_t"
        else:
            chosen = "welch_t"  # triggers insufficient-samples handling below

    if chosen in ("none", "pct_tolerance"):
        return pct_tolerance_test(
            b_vals,
            c_vals,
            baseline_summary=baseline_summary,
            candidate_summary=candidate_summary,
            direction=direction,
            max_regression_pct=max_regression_pct,
            atol=atol,
        )

    if chosen == "welch_t":
        res = welch_t_test(
            b_vals,
            c_vals,
            baseline_summary=baseline_summary,
            candidate_summary=candidate_summary,
            direction=direction,
            alpha=alpha,
            max_regression_pct=max_regression_pct,
            atol=atol,
        )
    elif chosen == "mann_whitney_u":
        res = mann_whitney_u_test(
            b_vals,
            c_vals,
            direction=direction,
            alpha=alpha,
            max_regression_pct=max_regression_pct,
            atol=atol,
        )
    elif chosen == "bootstrap_ci":
        res = bootstrap_ci_test(
            b_vals,
            c_vals,
            direction=direction,
            alpha=alpha,
            max_regression_pct=max_regression_pct,
            n_resamples=bootstrap_resamples,
            seed=bootstrap_seed,
            estimator=bootstrap_estimator,
            ci_rule=ci_rule,
            atol=atol,
        )
    else:
        raise ValueError(f"Unsupported stat_test method: {chosen!r}")

    if (
        res.insufficient_samples
        and on_insufficient_samples == "fallback_pct"
        and nb >= 1
        and nc >= 1
    ):
        fb = pct_tolerance_test(
            b_vals,
            c_vals,
            baseline_summary=baseline_summary,
            candidate_summary=candidate_summary,
            direction=direction,
            max_regression_pct=max_regression_pct,
            atol=atol,
        )
        return StatTestResult(
            method=f"{chosen}->pct_tolerance",
            direction=fb.direction,
            baseline_est=fb.baseline_est,
            candidate_est=fb.candidate_est,
            delta_pct=fb.delta_pct,
            p_value=None,
            ci_low=None,
            ci_high=None,
            n_baseline=fb.n_baseline,
            n_candidate=fb.n_candidate,
            regressed=fb.regressed,
            insufficient_samples=True,
            warning="insufficient_samples_for_stat_test",
            details={"fallback": "pct_tolerance"},
        )
    return res


def benjamini_hochberg_adjust(p_values: Sequence[float | None]) -> list[float | None]:
    """Benjamini-Hochberg FDR p-value adjustment preserving None positions.

    Formula: p_(i)^adj = min(1.0, min_{k >= i} (M / k) * p_(k)) for 1-indexed k.
    """
    indexed = [(idx, float(p)) for idx, p in enumerate(p_values) if p is not None]
    m = len(indexed)
    out: list[float | None] = [None] * len(p_values)
    if m == 0:
        return out
    indexed.sort(key=operator.itemgetter(1))
    adjusted = [0.0] * m
    running_min = 1.0
    for rank_idx in range(m - 1, -1, -1):
        rank = rank_idx + 1
        raw_adj = (m / rank) * indexed[rank_idx][1]
        running_min = min(running_min, raw_adj)
        adjusted[rank_idx] = max(0.0, min(1.0, running_min))
    for rank_idx, (orig_idx, _) in enumerate(indexed):
        out[orig_idx] = adjusted[rank_idx]
    return out


__all__ = [
    "Direction",
    "StatMethod",
    "InsufficientAction",
    "SummaryStats",
    "StatTestResult",
    "student_t_cdf",
    "compute_delta_pct",
    "iqr_anomaly_filter",
    "pct_tolerance_test",
    "welch_t_test",
    "mann_whitney_u_test",
    "bootstrap_ci_test",
    "run_statistical_comparison",
    "benjamini_hochberg_adjust",
]
