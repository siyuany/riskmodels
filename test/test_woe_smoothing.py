# -*- encoding: utf-8 -*-
"""W3 方法学 Phase 1–2：WOE/IV 统一入口与 pseudo_count 平滑（T3.1–T3.10）。

包含 0.3.1 legacy oracle（T3.1）、pseudo_count 性质（T3.2–T3.6）、
搜索/输出同源与 apply 语义（T3.7–T3.8）、单类回退（T3.9）、
空箱删除开关（T3.10）与独立 golden ``test/golden/woe_smoothing.json``。
"""
import json
import logging as pylogging
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from syriskmodels.scorecard.bins.optimal import TreeOptimBin
from syriskmodels.scorecard.core.counts import BinCountTable
from syriskmodels.scorecard.core.valid import WOESpec
from syriskmodels.scorecard.core.woe import (
    WOEResult,
    compute_woe_iv,
)
from syriskmodels.scorecard import woebin, woebin_ply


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


def _smooth_probe_frame():
    """T3.8 的固定数据：1000 行、4 个数值变量（seed 0）。"""
    rng = np.random.default_rng(0)
    n = 1000
    x = rng.normal(size=(n, 4))
    y = rng.binomial(1, 1 / (1 + np.exp(-(0.8 * x[:, 0] + 0.5 * x[:, 1]))))
    return pd.DataFrame(x, columns=['x0', 'x1', 'x2', 'x3']).assign(y=y)


# --------------------------------------------------------------------------- #
# Phase 2：pseudo_count 的性质（T3.2–T3.6）
# --------------------------------------------------------------------------- #

def test_t32_pseudo_count_independent_counts_give_zero_woe():
    """T3.2：箱内好坏比例等于总体 → 平滑 WOE 全为 0（abs ≤ 1e-12）。"""
    good = np.array([2, 4, 6])
    bad = np.array([3, 6, 9])
    result = compute_woe_iv(good, bad, method='pseudo_count')
    assert np.max(np.abs(result.woe)) <= 1e-12
    assert result.total_iv <= 1e-12


def test_t33_pseudo_count_empty_bin_is_neutral():
    """T3.3：空箱 WOE=0、bin_iv=0，count_distr=0。"""
    good = np.array([10, 0, 5])
    bad = np.array([1, 0, 4])
    result = compute_woe_iv(good, bad, method='pseudo_count')
    assert abs(float(result.woe[1])) <= 1e-12
    assert abs(float(result.bin_iv[1])) <= 1e-12
    table = BinCountTable(
        variable='x',
        bin_chr=np.array(['a', 'b', 'c'], dtype=object),
        good=good, bad=bad, is_numeric=False,
        woe_spec=WOESpec(method='pseudo_count'))
    assert table.count_distr[1] == 0
    assert abs(float(table.woe[1])) <= 1e-12


def test_t34_pseudo_count_zero_bad_bin_direction_is_fixed():
    """T3.4：3 好 0 坏箱：legacy −1.1375（方向错）→ 平滑 +1.4254。"""
    good = np.array([3, 1896])
    bad = np.array([0, 101])
    legacy = compute_woe_iv(good, bad, method='none')
    smooth = compute_woe_iv(good, bad, method='pseudo_count')
    assert legacy.woe[0] == pytest.approx(-1.13726, abs=1e-4)
    assert smooth.woe[0] > 0
    assert smooth.woe[0] == pytest.approx(1.4254, abs=1e-4)
    assert np.isfinite(smooth.woe).all()


def test_t35_pseudo_count_zero_good_bin_finite_and_negative():
    """T3.5：0 好 2 坏 → WOE<0 且全表无 inf/NaN。"""
    result = compute_woe_iv(
        np.array([0, 5]), np.array([2, 8]), method='pseudo_count')
    assert result.woe[0] < 0
    assert np.isfinite(result.woe).all()
    assert np.isfinite(result.bin_iv).all()
    assert np.isfinite(result.total_iv)


def test_t36_strength_shrinks_zero_count_bins_monotonically():
    """T3.6：κ 从 1→5，零计数箱 |WOE| 严格递减。"""
    good = np.array([3, 1896])
    bad = np.array([0, 101])
    magnitudes = [
        abs(float(compute_woe_iv(
            good, bad, method='pseudo_count', strength=k).woe[0]))
        for k in (1.0, 2.0, 5.0)
    ]
    assert magnitudes[0] > magnitudes[1] > magnitudes[2]
    assert all(np.isfinite(magnitudes))


def test_pseudo_count_strength_and_cap_validation():
    for bad_strength in (0.0, -1.0, 100.1):
        with pytest.raises(ValueError, match='strength'):
            compute_woe_iv([1, 2], [2, 1], method='pseudo_count',
                           strength=bad_strength)
    with pytest.warns(UserWarning, match='strength'):
        compute_woe_iv([1, 2], [2, 1], method='pseudo_count', strength=11.0)
    with pytest.raises(ValueError, match='cap'):
        compute_woe_iv([1, 2], [2, 1], method='pseudo_count', cap=0.0)
    result = compute_woe_iv(
        [3, 1896], [0, 101], method='pseudo_count', cap=0.5)
    assert np.max(np.abs(result.woe)) <= 0.5
    np.testing.assert_allclose(
        result.bin_iv,
        (result.good_dist - result.bad_dist) * result.woe,
        rtol=0, atol=1e-15)
    assert result.total_iv == pytest.approx(float(result.bin_iv.sum()),
                                            rel=0, abs=1e-15)


# --------------------------------------------------------------------------- #
# T3.7：搜索 / 输出同源
# --------------------------------------------------------------------------- #

def test_t37_bin_count_table_and_binning_format_share_pseudo_woe():
    """同一计数上 BinCountTable.woe 与 binning_format.woe 逐位一致（1e-12）。"""
    good = np.array([10, 0, 5, 0])
    bad = np.array([0, 4, 5, 2])
    spec = WOESpec(method='pseudo_count', strength=2.0)
    binning = pd.DataFrame({
        'variable': ['x'] * 4,
        'bin_chr': ['[0,1)', '[1,2)', '[2,3)', '[3,4)'],
        'good': good, 'bad': bad,
        'is_sv': [False] * 4,
    })
    fmt = TreeOptimBin(woe_spec=spec).binning_format(binning)
    table = BinCountTable(
        variable='x', bin_chr=binning['bin_chr'].to_numpy(dtype=object),
        good=good, bad=bad, is_numeric=True, woe_spec=spec)
    np.testing.assert_allclose(table.woe, fmt['woe'].to_numpy(),
                               rtol=0, atol=1e-12)
    np.testing.assert_allclose(table.bin_iv, fmt['bin_iv'].to_numpy(),
                               rtol=0, atol=1e-12)
    assert table.total_iv == pytest.approx(
        float(fmt['total_iv'].iloc[0]), rel=0, abs=1e-12)
    direct = compute_woe_iv(good, bad, method='pseudo_count', strength=2.0)
    np.testing.assert_allclose(fmt['woe'].to_numpy(), direct.woe,
                               rtol=0, atol=1e-12)


def test_t37_pseudo_count_search_objective_equals_final_segment_woe():
    """搜索期选择目标的 IV == compute_woe_iv(最终段计数, pseudo_count)。

    复核反例（评审官 thread seq3）：good=[12,12,0,0,3,0,20,15,19]、
    bad=[3,9,11,5,6,14,12,14,5]；最终段 [24,0,3,0,35,19]/[12,16,6,14,26,5]。
    旧实现按初始段各加 κπ 得 1.4494（错）；正确值是 1.6081577。
    """
    from syriskmodels.scorecard.core.base import _tree_cut_search_smoothed
    from syriskmodels.scorecard.core.kernels import tree_cut_search

    good = np.array([12, 12, 0, 0, 3, 0, 20, 15, 19])
    bad = np.array([3, 9, 11, 5, 6, 14, 12, 14, 5])
    ratios = (good + bad) / (good + bad).sum()
    legacy_seg = tree_cut_search(
        good, bad, ratios, epsilon=0.5, bin_num_limit=5, min_iv_inc=0.05,
        count_distr_limit=0.02, ensure_monotonic=False)
    seg, last_iv = _tree_cut_search_smoothed(
        good, bad, ratios, strength=1.0, bin_num_limit=5, min_iv_inc=0.05,
        count_distr_limit=0.02, ensure_monotonic=False)
    assert not np.array_equal(legacy_seg, seg)
    assert seg.tolist() == [0, 2, 4, 5, 6, 8, 9]
    gg = np.array([good[seg[i]:seg[i + 1]].sum()
                   for i in range(len(seg) - 1)])
    bb = np.array([bad[seg[i]:seg[i + 1]].sum()
                   for i in range(len(seg) - 1)])
    assert gg.tolist() == [24, 0, 3, 0, 35, 19]
    assert bb.tolist() == [12, 16, 6, 14, 26, 5]
    target = compute_woe_iv(gg, bb, method='pseudo_count').total_iv
    assert last_iv == pytest.approx(target, rel=0, abs=1e-12)
    assert last_iv == pytest.approx(1.6081577, abs=1e-6)
    # 旧「按初始段加 κπ」的错误实现会得到 1.4494349，明确钉住回归
    assert abs(last_iv - 1.4494349) > 1e-3


def test_t37_pseudo_count_forces_numpy_engine_and_logs(caplog):
    """P2.3：平滑开启时 engine 强制 numpy 并写 INFO 日志；none 不强制。"""
    from syriskmodels.scorecard.core.factory import WOEBinFactory

    with caplog.at_level(pylogging.INFO):
        binner = WOEBinFactory.build(
            ['quantile', 'tree'],
            woe_spec={'method': 'pseudo_count'}, engine='auto')
    assert binner.bins[1].engine == 'numpy'
    assert any('numpy' in rec.getMessage() for rec in caplog.records)
    plain = WOEBinFactory.build(['quantile', 'tree'], engine='auto')
    assert plain.bins[1].engine == 'auto'


def test_t37_in_search_true_changes_tree_split_false_keeps_legacy():
    """端到端：in_search=True 走平滑 IV（切分可变）；False 切分同 legacy。"""
    rng = np.random.default_rng(29)
    n = 300
    x = rng.normal(size=n)
    y = rng.binomial(1, 1 / (1 + np.exp(-(0.6 * x))))
    frame = pd.DataFrame({'x': x, 'y': y})
    kwargs = dict(y='y', x=['x'], methods=['quantile', 'tree'],
                  initial_bins=20, no_cores=1)
    legacy = woebin(frame, **kwargs)
    smooth_in = woebin(frame, woe_spec={'method': 'pseudo_count'}, **kwargs)
    smooth_out = woebin(
        frame, woe_spec={'method': 'pseudo_count', 'in_search': False},
        **kwargs)
    assert legacy['x']['bin'].tolist() == smooth_out['x']['bin'].tolist()
    assert smooth_in['x']['bin'].tolist() != legacy['x']['bin'].tolist()
    assert smooth_in['x'].attrs['search_iv'] == 'pseudo_count'
    assert smooth_out['x'].attrs['search_iv'] == 'legacy'


# --------------------------------------------------------------------------- #
# T3.8：apply 语义（旧的 bins 不会被重算）
# --------------------------------------------------------------------------- #

def test_t38_apply_semantics_same_bins_and_woe_only_changes():
    frame = _smooth_probe_frame()
    x = ['x0', 'x1', 'x2', 'x3']
    common = dict(y='y', x=x, methods=['quantile', 'tree'],
                  initial_bins=20, no_cores=1)
    legacy = woebin(frame, **common)
    smooth_off = woebin(
        frame, woe_spec={'method': 'pseudo_count', 'in_search': False},
        **common)
    for var in ('x0', 'x1'):
        assert legacy[var]['bin'].tolist() == smooth_off[var]['bin'].tolist()
        assert legacy[var]['breaks'].tolist() == smooth_off[var]['breaks'].tolist()
        assert not np.allclose(legacy[var]['woe'], smooth_off[var]['woe'])
        # in_search=False 报告标注 search_iv='legacy'
        assert smooth_off[var].attrs['search_iv'] == 'legacy'
    for value in ('index', 'bin'):
        pd.testing.assert_frame_equal(
            woebin_ply(frame, legacy, value=value),
            woebin_ply(frame, smooth_off, value=value))
    legacy_woe = woebin_ply(frame, legacy, value='woe')
    smooth_woe = woebin_ply(frame, smooth_off, value='woe')
    assert not np.allclose(legacy_woe['x0_woe'], smooth_woe['x0_woe'])
    # 旧 bins 的 woe 已物化：直接改表里的 woe，apply 读的是表而不是重算
    old = legacy['x0'].copy(deep=True)
    old.loc[0, 'woe'] = 123.456
    applied = woebin_ply(frame, {'x0': old}, value='woe')['x0_woe']
    assert (applied == 123.456).any()


def test_t38_pseudo_count_attrs_and_default_untouched():
    frame = _smooth_probe_frame()
    x = ['x0', 'x1']
    legacy = woebin(frame, y='y', x=x, methods=['quantile', 'tree'],
                    initial_bins=20, no_cores=1)
    smooth = woebin(frame, y='y', x=x, methods=['quantile', 'tree'],
                    initial_bins=20, no_cores=1,
                    woe_spec=WOESpec(method='pseudo_count'))
    assert legacy['x0'].attrs == {}
    assert smooth['x0'].attrs['search_iv'] == 'pseudo_count'
    assert smooth['x0'].attrs['woe_spec']['method'] == 'pseudo_count'
    assert np.isfinite(smooth['x0']['woe']).all()


def test_t38_sc_bins_to_df_and_make_scorecard_use_materialized_woe():
    from syriskmodels.scorecard import make_scorecard, sc_bins_to_df

    frame = _smooth_probe_frame()
    bins = woebin(frame, y='y', x=['x0', 'x1'],
                  methods=['quantile', 'tree'], initial_bins=20, no_cores=1,
                  woe_spec={'method': 'pseudo_count', 'in_search': False})
    woe_df, iv_df = sc_bins_to_df(bins)
    for var in ('x0', 'x1'):
        assert iv_df.loc[var, 'IV'] == pytest.approx(
            float(bins[var]['total_iv'].iloc[0]), rel=0, abs=1e-12)
    sc = make_scorecard(bins, {'const': 0.0, 'x0_woe': 1.0})
    got = sc.loc[sc['variable'] == 'x0', 'woe'].astype(float).to_numpy()
    np.testing.assert_allclose(got, bins['x0']['woe'].to_numpy(),
                               rtol=0, atol=1e-15)


# --------------------------------------------------------------------------- #
# T3.9：单类目标回退
# --------------------------------------------------------------------------- #

def test_t39_single_class_falls_back_to_legacy_with_warning():
    binning = pd.DataFrame({
        'variable': ['x', 'x'],
        'bin_chr': ['[0,1)', '[1,2)'],
        'good': [0, 0], 'bad': [10, 5],
        'is_sv': [False, False],
    })
    with pytest.warns(UserWarning, match='单类'):
        out = TreeOptimBin(
            woe_spec={'method': 'pseudo_count'}).binning_format(binning)
    legacy = TreeOptimBin().binning_format(binning)
    assert np.isfinite(out['woe']).all()
    np.testing.assert_array_equal(out['woe'].to_numpy(),
                                  legacy['woe'].to_numpy())


# --------------------------------------------------------------------------- #
# T3.10：drop_empty_bins / min_bin_count
# --------------------------------------------------------------------------- #

def _empty_bin_frame():
    rng = np.random.default_rng(2)
    n = 200
    return pd.DataFrame({
        'x': np.linspace(0, 19, n),
        'y': rng.binomial(1, 0.3, n),
    })


def test_t310_drop_empty_bins_removes_rows_and_syncs_breaks():
    frame = _empty_bin_frame()
    kwargs = dict(y='y', x=['x'], breaks_list={'x': [5, 10, 50, 60]},
                  no_cores=1)
    default = woebin(frame, woe_spec={'method': 'pseudo_count'}, **kwargs)
    legacy = woebin(frame, **kwargs)
    assert len(default['x']) == len(legacy['x']) == 5
    assert (default['x']['count'] == 0).any()

    dropped = woebin(
        frame, woe_spec={'method': 'pseudo_count', 'drop_empty_bins': True},
        **kwargs)
    assert len(dropped['x']) == 3
    assert (dropped['x']['count'] > 0).all()
    assert dropped['x']['count'].sum() == len(frame)
    # 合并后的区间必须覆盖全部取值（apply 不产生 NaN）
    mapped = woebin_ply(frame, dropped, value='index')['x_index']
    assert mapped.notna().all()
    assert 'dropped_empty_bins' in dropped['x'].attrs


def test_t310_min_bin_count_auto_merges_and_user_breaks_warn():
    frame = _smooth_probe_frame()
    auto = woebin(
        frame, y='y', x=['x0'], methods=['quantile', 'tree'],
        initial_bins=20, no_cores=1,
        woe_spec={'method': 'pseudo_count', 'min_bin_count': 100})
    non_special = auto['x0'].loc[~auto['x0']['is_special_values'], 'count']
    assert non_special.min() >= 100

    small = _empty_bin_frame()
    with pytest.warns(UserWarning, match='min_bin_count'):
        user_breaks = woebin(
            small, y='y', x=['x'], breaks_list={'x': [5, 10, 50, 60]},
            no_cores=1,
            woe_spec={'method': 'pseudo_count', 'min_bin_count': 100})
    # 用户 breaks 不自动改：仍是 5 个箱
    assert len(user_breaks['x']) == 5


# --------------------------------------------------------------------------- #
# 独立 golden：test/golden/woe_smoothing.json（只含手工计数场景）
# --------------------------------------------------------------------------- #

GOLDEN_PATH = Path(__file__).resolve().parent / 'golden' / 'woe_smoothing.json'
GOLDEN_FLOAT_DIGITS = 8


def _golden_cases():
    return [
        {
            'name': 'zero_bad_bin_strength1',
            'good': [3, 1896], 'bad': [0, 101],
            'epsilon': 0.5, 'method': 'pseudo_count', 'strength': 1.0,
            'cap': None,
        },
        {
            'name': 'empty_bin_strength2_cap05',
            'good': [10, 0, 5], 'bad': [1, 0, 4],
            'epsilon': 0.5, 'method': 'pseudo_count', 'strength': 2.0,
            'cap': 0.5,
        },
        {
            'name': 'independent_counts_strength3',
            'good': [2, 4, 6], 'bad': [3, 6, 9],
            'epsilon': 0.5, 'method': 'pseudo_count', 'strength': 3.0,
            'cap': None,
        },
    ]


def _golden_result(case):
    result = compute_woe_iv(
        np.asarray(case['good']), np.asarray(case['bad']),
        epsilon=case['epsilon'], method=case['method'],
        strength=case['strength'], cap=case['cap'])
    return {
        'good_dist': [round(float(x), GOLDEN_FLOAT_DIGITS) for x in result.good_dist],
        'bad_dist': [round(float(x), GOLDEN_FLOAT_DIGITS) for x in result.bad_dist],
        'woe': [round(float(x), GOLDEN_FLOAT_DIGITS) for x in result.woe],
        'bin_iv': [round(float(x), GOLDEN_FLOAT_DIGITS) for x in result.bin_iv],
        'total_iv': round(float(result.total_iv), GOLDEN_FLOAT_DIGITS),
    }


@pytest.mark.golden
def test_woe_smoothing_golden_snapshot():
    with open(GOLDEN_PATH, encoding='utf-8') as fh:
        golden = json.load(fh)
    assert golden['golden_version'] == 1
    for case in _golden_cases():
        assert case['name'] in golden['cases']
        expected = golden['cases'][case['name']]
        assert expected['input'] == {
            k: case[k] for k in ('good', 'bad', 'epsilon', 'method',
                                  'strength', 'cap')}
        assert _golden_result(case) == expected['result'], case['name']


def test_woe_spec_pickle_round_trip():
    spec = WOESpec(method='pseudo_count', strength=2.0, cap=1.5,
                   in_search=False, min_bin_count=30, drop_empty_bins=True)
    assert pickle.loads(pickle.dumps(spec)) == spec


def test_cap_not_supported_for_legacy():
    with pytest.raises(ValueError, match='cap'):
        compute_woe_iv([1, 2], [2, 1], cap=2.0)


def test_good_bad_shape_mismatch_is_rejected():
    with pytest.raises(ValueError, match='等长'):
        compute_woe_iv([1, 2], [1, 2, 3])
