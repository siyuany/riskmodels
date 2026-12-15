# -*- encoding: utf-8 -*-
"""Task 4: Fisher exact, BH-FDR and Wilson confidence interval helpers."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import fisher_exact, norm

import syriskmodels.rule_learning.stats as stats
from syriskmodels.rule_learning.stats import bh_fdr, fisher_one_sided, wilson_interval


def test_fisher_one_sided_plan_high_matches_scipy():
    p = fisher_one_sided(20, 30, 80, 870, "high")
    expected = fisher_exact([[20, 30], [80, 870]], alternative="greater")[1]
    assert p == pytest.approx(expected)
    assert isinstance(p, float)


def test_fisher_one_sided_low_uses_less_alternative():
    p = fisher_one_sided(20, 30, 80, 870, "low")
    expected = fisher_exact([[20, 30], [80, 870]], alternative="less")[1]
    assert p == pytest.approx(expected)
    # The low-direction p-value of a clearly "greater" table is large.
    assert p > 0.5


def test_fisher_one_sided_direction_validation_and_degenerate_table():
    with pytest.raises(ValueError, match="direction"):
        fisher_one_sided(1, 1, 1, 1, "both")
    assert fisher_one_sided(0, 0, 0, 0, "high") == pytest.approx(1.0)


def test_bh_fdr_plan_example_preserves_original_order():
    q = bh_fdr(np.array([0.01, 0.04, 0.03, 0.005]))
    assert np.allclose(q, [0.02, 0.04, 0.04, 0.02])
    # Sorted by p, q-values are nondecreasing.
    order = np.argsort([0.01, 0.04, 0.03, 0.005], kind="stable")
    assert np.all(np.diff(q[order]) >= 0)


def test_bh_fdr_p_zero_one_all_pass_and_monotonicity():
    assert np.allclose(bh_fdr([0.0, 1.0]), [0.0, 1.0])
    assert bh_fdr([0.0])[0] == 0.0
    assert np.allclose(bh_fdr([1.0, 1.0]), [1.0, 1.0])
    # All stay below alpha; reverse cumulative min keeps order monotonic.
    q = bh_fdr([0.001, 0.002, 0.003])
    assert np.all(q <= 0.05)
    assert np.all(np.diff(q) >= 0)
    assert np.all(q <= 1.0)


def test_bh_fdr_ties_are_equal_and_not_inflated():
    q = bh_fdr([0.02, 0.02, 0.04])
    # Sorted: 0.02, 0.02, 0.04; reverse cummin gives 0.03, 0.03, 0.04.
    assert np.allclose(q, [0.03, 0.03, 0.04])
    assert q[0] == q[1]


def test_bh_fdr_empty_and_nan_inputs():
    q_empty = bh_fdr([])
    assert isinstance(q_empty, np.ndarray)
    assert q_empty.shape == (0,)

    q = bh_fdr([0.01, np.nan, 0.04])
    assert np.isnan(q[1])
    assert np.allclose(q[[0, 2]], [0.02, 0.04])
    q_all_nan = bh_fdr([np.nan, np.nan])
    assert q_all_nan.shape == (2,) and np.isnan(q_all_nan).all()


def test_bh_fdr_rejects_out_of_range_p_values():
    with pytest.raises(ValueError):
        bh_fdr([0.01, 1.5])


def test_wilson_interval_plan_bounds_and_formula():
    lo, hi = wilson_interval(10, 100, 0.95)
    assert 0 < lo < 0.1 < hi < 1 and lo < hi
    # Explicit standard formula comparison.
    k, n, level = 10, 100, 0.95
    z = norm.ppf(1 - (1 - level) / 2)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    assert lo == pytest.approx(center - half)
    assert hi == pytest.approx(center + half)


def test_wilson_interval_zero_of_zero_and_edge_counts():
    assert wilson_interval(0, 0) == (0.0, 1.0)
    lo0, hi0 = wilson_interval(0, 20)
    lon, hin = wilson_interval(20, 20)
    assert 0.0 <= lo0 < hi0 <= 1.0 and 0.0 <= lon < hin <= 1.0
    assert hi0 < 0.3 and lon > 0.7
    # Higher confidence means a wider interval.
    lo90, hi90 = wilson_interval(10, 100, 0.90)
    lo95, hi95 = wilson_interval(10, 100, 0.95)
    assert lo95 < lo90 and hi95 > hi90


def test_wilson_interval_validation():
    with pytest.raises(ValueError):
        wilson_interval(1, 0)
    with pytest.raises(ValueError):
        wilson_interval(-1, 10)
    with pytest.raises(ValueError):
        wilson_interval(11, 10)
    with pytest.raises(ValueError):
        wilson_interval(1, 10, 1.2)


def test_stats_module_exports():
    assert set(stats.__all__) >= {"fisher_one_sided", "bh_fdr", "wilson_interval"}
    assert stats.fisher_one_sided is fisher_one_sided
    assert stats.bh_fdr is bh_fdr
    assert stats.wilson_interval is wilson_interval
