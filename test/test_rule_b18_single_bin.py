# -*- encoding: utf-8 -*-
"""B-18 专项回归：类别列无可分切点时输出单箱（非空表），下游可用。"""
import warnings

import numpy as np
import pandas as pd
import pytest

from syriskmodels.scorecard import (
    QuantileInitBin,
    sc_bins_to_df,
    woebin,
    woebin_ply,
)
from syriskmodels.scorecard.core.base import (
    _is_single_bin_marker,
    _parse_numeric_label,
)


def _categorical_dtm():
    return pd.DataFrame({
        'variable': ['cat'] * 6,
        'y': [0, 1, 0, 1, 0, 1],
        'value': pd.Series(['b', 'a', 'b', 'c', 'a', 'b'], dtype='category'),
    })


def test_single_bin_marker_is_strict():
    """无切点标记只认严格两项 ±inf；类别 breaks 不能被误判。"""
    assert _is_single_bin_marker([-np.inf, np.inf])
    assert _is_single_bin_marker(['-inf', 'inf'])
    assert not _is_single_bin_marker([-np.inf, 0.0, np.inf])
    assert not _is_single_bin_marker(['a', 'b'])
    assert not _is_single_bin_marker(['b%,%c', 'a'])
    assert not _is_single_bin_marker([np.nan, np.inf])
    assert _parse_numeric_label('[-inf,inf)') is not None


def test_b18_category_single_bin_direct():
    """直接调 binning_breaks：单行、全类别标签、计数守恒、类别顺序固定。"""
    dtm = _categorical_dtm()
    out = QuantileInitBin().binning_breaks(dtm, [-np.inf, np.inf])
    assert len(out) == 1
    assert out['variable'].iloc[0] == 'cat'
    assert out['bin_chr'].iloc[0] == 'a%,%b%,%c'
    assert int(out['good'].sum()) == 3
    assert int(out['bad'].sum()) == 3
    assert int(out['good'].iloc[0]) == 3
    assert int(out['bad'].iloc[0]) == 3
    assert list(out['bin_chr'].cat.categories) == ['a%,%b%,%c']
    # 确定性（同一输入两次一致）
    again = QuantileInitBin().binning_breaks(dtm, [-np.inf, np.inf])
    pd.testing.assert_frame_equal(out, again)


def test_b18_category_single_bin_unused_levels_not_in_label():
    """category dtype 的未观测 level 不进入单箱标签（只拼观测类别）。"""
    s = pd.Categorical(['b', 'a', 'b', 'c'],
                       categories=['a', 'b', 'c', 'unused'])
    dtm = pd.DataFrame({'variable': ['cat'] * 4,
                        'y': [0, 1, 0, 1],
                        'value': s})
    out = QuantileInitBin().binning_breaks(dtm, [-np.inf, np.inf])
    assert out['bin_chr'].iloc[0] == 'a%,%b%,%c'
    assert 'unused' not in out['bin_chr'].iloc[0]


def test_b18_public_pipeline_single_bin_downstream(germancredit_df):
    """公开链：woebin 单箱 → woebin_ply / sc_bins_to_df 可用、不抛异常。"""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        bins = woebin(germancredit_df, y='creditability', x=['purpose'],
                      methods=['quantile', 'rule'], initial_bins=20,
                      no_cores=1)
    out = bins['purpose']
    assert len(out) == 1
    assert int(out['count'].sum()) == len(germancredit_df)
    assert list(out.columns) == [
        'variable', 'bin', 'count', 'count_distr', 'good', 'bad', 'badprob',
        'lift', 'woe', 'bin_iv', 'total_iv', 'breaks', 'is_special_values',
    ]
    assert out['is_special_values'].tolist() == [False]
    cats = sorted(pd.unique(germancredit_df['purpose'].dropna()), key=str)
    assert out['bin'].iloc[0] == '%,%'.join(str(c) for c in cats)
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]

    for value in ('woe', 'bin', 'index'):
        ply = woebin_ply(germancredit_df, bins, value=value, no_cores=1)
        assert ply[f'purpose_{value}'].notna().all()
    woe_df, iv_df = sc_bins_to_df(bins)
    assert not woe_df.empty
    assert not iv_df.empty


def test_b18_numeric_no_cut_boundary_unchanged():
    """数值无切点仍走原数值分支（单箱 [-inf,inf)，不是类别标签）。"""
    dtm = pd.DataFrame({'variable': ['num'] * 10,
                        'y': [0, 1] * 5,
                        'value': np.arange(10, dtype='float64')})
    out = QuantileInitBin().binning_breaks(dtm, [-np.inf, np.inf])
    assert len(out) == 1
    assert out['bin_chr'].iloc[0] == '[-inf,inf)'
