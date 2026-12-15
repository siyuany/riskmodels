# -*- encoding: utf-8 -*-
"""Statistical helpers for rule-learning evaluation.

One-sided Fisher exact tests, Benjamini-Hochberg FDR adjustment and Wilson
confidence intervals for binomial bad rates.  These helpers are shared by the
upper-level risk rule miner and do not depend on the rule learners.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import fisher_exact, norm

__all__ = ["fisher_one_sided", "bh_fdr", "wilson_interval"]


def fisher_one_sided(hit_bad, hit_good, other_bad, other_good, direction) -> float:
    """One-sided Fisher exact p-value for a rule hit vs non-hit 2x2 table.

    The table is ``[[hit_bad, hit_good], [other_bad, other_good]]``.
    ``direction='high'`` tests whether the hit group's bad rate is greater
    (``alternative='greater'``); ``'low'`` tests whether it is lower
    (``alternative='less'``).  Returns the p-value as a Python float.
    """
    if direction not in ("high", "low"):
        raise ValueError("direction must be 'high' or 'low'")
    alternative = "greater" if direction == "high" else "less"
    table = [[hit_bad, hit_good], [other_bad, other_good]]
    result = fisher_exact(table, alternative=alternative)
    return float(result.pvalue)


def bh_fdr(p_values) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values), in original order.

    The input is one-dimensional p-values; NaNs are treated as missing and
    excluded from the family size, remaining NaN in the same positions of the
    output.  Empty input (or all-NaN input) returns an empty/all-NaN float
    array.  For valid p-values the result is capped at 1 and is monotone in
    the sorted p-value order (reverse cumulative minimum of ``p * m / rank``).
    """
    p = np.asarray(p_values, dtype=float).reshape(-1)
    q = np.full(p.shape, np.nan, dtype=float)
    valid = ~np.isnan(p)
    if not valid.any():
        return q

    pv = p[valid]
    if np.any((pv < 0) | (pv > 1)):
        raise ValueError("p-values must be in [0, 1] (or NaN for missing)")
    m = pv.size
    order = np.argsort(pv, kind="stable")
    ranked = pv[order]
    adjusted = ranked * m / np.arange(1, m + 1, dtype=float)
    # Reverse cumulative minimum enforces BH monotonicity in sorted order.
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.minimum(adjusted, 1.0)

    q_valid = np.empty(m, dtype=float)
    q_valid[order] = adjusted
    q[valid] = q_valid
    return q


def wilson_interval(k, n, level: float = 0.95) -> tuple[float, float]:
    """Wilson score confidence interval for a binomial proportion ``k / n``.

    Uses ``z = norm.ppf(1 - (1 - level) / 2)`` and the standard Wilson formula.
    The no-observation convention is ``n == 0, k == 0 -> (0.0, 1.0)``; a
    non-zero count with ``n == 0``, or counts outside ``0 <= k <= n``, raises
    ``ValueError``.  Endpoints are clipped to [0, 1] to absorb floating-point
    rounding.
    """
    if not (0 < level < 1):
        raise ValueError("level must be strictly between 0 and 1")
    if n == 0:
        if k == 0:
            return (0.0, 1.0)
        raise ValueError("k must be 0 when n is 0")
    if n < 0 or k < 0 or k > n:
        raise ValueError("require 0 <= k <= n and n > 0 (or k == n == 0)")

    z = float(norm.ppf(1 - (1 - level) / 2))
    p = float(k) / float(n)
    z2 = z * z
    denominator = 1 + z2 / n
    center = (p + z2 / (2 * n)) / denominator
    half_width = (
        z
        * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
        / denominator
    )
    lo = max(0.0, center - half_width)
    hi = min(1.0, center + half_width)
    return (float(lo), float(hi))
