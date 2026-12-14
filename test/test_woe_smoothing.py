# -*- encoding: utf-8 -*-
"""W3 方法学 Phase 1：WOE/IV legacy 分支（T3.1）与 0.3.1 参考 oracle。

本文件只覆盖 Phase 1 的 legacy ``compute_woe_iv``。Phase 2 的
``pseudo_count`` 平滑性质（T3.2–T3.6）由后续实现卡补充；这里不把未实现
行为写成通过。
"""
import numpy as np
import pandas as pd
import pytest

from syriskmodels.scorecard.bins.optimal import TreeOptimBin
from syriskmodels.scorecard.core.counts import BinCountTable
from syriskmodels.scorecard.core.woe import WOEResult, compute_woe_iv


# --------------------------------------------------------------------------- #
# P0.3 / T3.1：0.3.1 的参考实现（冻结的 oracle，不依赖被测新函数）
# --------------------------------------------------------------------------- #

def legacy_oracle_031(good, bad, epsilon=0.5):
    """0.3.1 ``binning_format`` 的 WOE/IV 算式参考拷贝。

    与 0.3.1 一样：0 计数先替换为 epsilon，再按列归一化；不启用平滑。
    返回 ``(good_dist, bad_dist, woe, bin_iv, total_iv)``。
    """
    good_arr = np.asarray(good)
    bad_arr = np.asarray(bad)
    good_sub = np.where(good_arr == 0, epsilon, good_arr)
    bad_sub = np.where(bad_arr == 0, epsilon, bad_arr)
    good_dist = good_sub / good_sub.sum()
    bad_dist = bad_sub / bad_sub.sum()
    woe = np.log(good_dist / bad_dist)
    bin_iv = (good_dist - bad_dist) * woe
    return good_dist, bad_dist, woe, bin_iv, float(bin_iv.sum())


# 覆盖 0 计数、等量计数、不同 epsilon 的固定计数向量（不依赖随机数）
COUNT_CASES = (
    (np.array([10, 0, 5, 0]), np.array([0, 4, 5, 2])),
    (np.array([0, 3, 0]), np.array([0, 0, 2])),
    (np.array([7, 7, 7]), np.array([3, 3, 3])),
    (np.array([1, 2, 3, 4]), np.array([4, 3, 2, 1])),
)


def test_t31_legacy_matches_031_oracle_exactly():
    """T3.1：legacy 分支与 0.3.1 参考 oracle 逐位一致。"""
    for good, bad in COUNT_CASES:
        result = compute_woe_iv(good, bad)
        oracle = legacy_oracle_031(good, bad)
        assert isinstance(result, WOEResult)
        assert result.good_dist.tobytes() == oracle[0].tobytes()
        assert result.bad_dist.tobytes() == oracle[1].tobytes()
        assert result.woe.tobytes() == oracle[2].tobytes()
        assert result.bin_iv.tobytes() == oracle[3].tobytes()
        assert result.total_iv == oracle[4]


def test_t31_legacy_matches_031_with_custom_epsilon():
    """T3.1 补充：epsilon 参数要真的进入公式，且与 oracle 逐位一致。"""
    good = np.array([0, 2, 5])
    bad = np.array([0, 0, 4])
    result = compute_woe_iv(good, bad, epsilon=1.25)
    oracle = legacy_oracle_031(good, bad, epsilon=1.25)
    assert result.woe.tobytes() == oracle[2].tobytes()
    assert result.bin_iv.tobytes() == oracle[3].tobytes()
    assert result.total_iv == oracle[4]
    # 与默认 epsilon=0.5 的结果应不同（证明确实使用了传参）
    assert not np.array_equal(result.woe, compute_woe_iv(good, bad).woe)


def test_t31_legacy_matches_binning_format():
    """T3.1：与 WOEBin.binning_format 的 woe/bin_iv/total_iv 逐位一致。"""
    good = np.array([10, 0, 5, 0])
    bad = np.array([0, 4, 5, 2])
    binning = pd.DataFrame({
        'variable': ['x'] * 4,
        'bin_chr': ['[0,1)', '[1,2)', '[2,3)', '[3,4)'],
        'good': good,
        'bad': bad,
        'is_sv': [False, False, False, False],
    })
    fmt = TreeOptimBin().binning_format(binning)
    result = compute_woe_iv(good, bad)
    assert fmt['woe'].to_numpy().tobytes() == result.woe.tobytes()
    assert fmt['bin_iv'].to_numpy().tobytes() == result.bin_iv.tobytes()
    assert float(fmt['total_iv'].iloc[0]) == result.total_iv


def test_t31_legacy_matches_bin_count_table():
    """T3.1：与 BinCountTable.woe/bin_iv/total_iv 逐位一致。"""
    good = np.array([10, 0, 5, 0])
    bad = np.array([0, 4, 5, 2])
    table = BinCountTable(
        variable='x',
        bin_chr=np.array(['[0,1)', '[1,2)', '[2,3)', '[3,4)'], dtype=object),
        good=good,
        bad=bad,
        is_numeric=True,
        epsilon=0.5,
    )
    result = compute_woe_iv(good, bad)
    assert table.woe.tobytes() == result.woe.tobytes()
    assert table.bin_iv.tobytes() == result.bin_iv.tobytes()
    assert table.total_iv == result.total_iv


def test_legacy_defaults_to_none_method_and_namedtuple_fields():
    good = np.array([4, 2, 1])
    bad = np.array([1, 2, 4])
    result = compute_woe_iv(good, bad)
    default = compute_woe_iv(good, bad, method='none')
    for field in ('good_dist', 'bad_dist', 'woe', 'bin_iv'):
        assert getattr(result, field).tobytes() == getattr(default, field).tobytes()
    assert result.total_iv == default.total_iv
    assert tuple(result._fields) == (
        'good_dist', 'bad_dist', 'woe', 'bin_iv', 'total_iv')
    assert len(result) == 5


def test_unknown_method_reports_allowed_values():
    with pytest.raises(ValueError, match='method'):
        compute_woe_iv([1, 2], [2, 1], method='bogus')


def test_pseudo_count_is_phase2_not_implemented():
    """P0/P1 边界：Phase 1 不实现 WOE 平滑，不能静默回退到 legacy。"""
    with pytest.raises(NotImplementedError, match='Phase 2'):
        compute_woe_iv([1, 2], [2, 1], method='pseudo_count')


def test_cap_not_supported_for_legacy():
    with pytest.raises(ValueError, match='cap'):
        compute_woe_iv([1, 2], [2, 1], cap=2.0)


def test_good_bad_shape_mismatch_is_rejected():
    with pytest.raises(ValueError, match='等长'):
        compute_woe_iv([1, 2], [1, 2, 3])
