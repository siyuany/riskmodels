# -*- encoding: utf-8 -*-
"""W3 方法学 Phase 3：稳定性约束分箱（§3.2，T2.1–T2.10）。"""
import warnings

import numpy as np
import pandas as pd
import pytest

from syriskmodels.evaluate import psi as real_evaluate_psi
from syriskmodels.scorecard import woebin, woebin_ply
from syriskmodels.scorecard.core import (
    ValidSpec, woebin_valid_report,
)
from syriskmodels.scorecard.core.kernels import _batch_psi_rows, tree_cut_search


def _xy_case(seed=0, n=3000):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    y = rng.binomial(1, 1 / (1 + np.exp(-(0.8 * x)))).astype(int)
    df = pd.DataFrame({'x': x, 'y': y})
    return df.iloc[:2000].reset_index(drop=True), df.iloc[2000:].reset_index(drop=True)


def _drift_pair(seed=0):
    """T2 用：valid 的训练第 3 箱权重 ×3（seed 0 的固定构造）。"""
    tr, va = _xy_case(seed)
    w = np.where((va['x'] >= -0.4115) & (va['x'] < 0.6593), 3.0, 1.0)
    va2 = va.sample(n=800, replace=True, weights=w,
                    random_state=1).reset_index(drop=True)
    return tr, va, va2


def _kw():
    return dict(methods=['quantile', 'tree'], initial_bins=20, no_cores=1)


def test_t21_psi_mode_none_breaks_unchanged():
    tr, va, va2 = _drift_pair()
    base = woebin(tr, y='y', x=['x'], **_kw())
    none = woebin(tr, y='y', x=['x'], **_kw(), valid=va2,
                  valid_spec={'valid_min_rows': 100, 'psi_mode': 'none'})
    assert none['x']['bin'].tolist() == base['x']['bin'].tolist()
    assert none['x']['breaks'].tolist() == base['x']['breaks'].tolist()


def test_t22_psi_reuses_evaluate_psi_and_batch_equivalent(monkeypatch):
    import syriskmodels.scorecard.core.valid as vmod
    calls = {'n': 0}

    def spy(a, b, *args, **kwargs):
        calls['n'] += 1
        return real_evaluate_psi(a, b, *args, **kwargs)

    monkeypatch.setattr(vmod, 'evaluate_psi', spy)
    tr, va, _ = _drift_pair()
    woebin(tr, y='y', x=['x'], **_kw(), valid=va,
           valid_spec={'valid_min_rows': 100})
    assert calls['n'] > 0

    rng = np.random.default_rng(0)
    max_diff = 0.0
    for _ in range(1000):
        b = int(rng.integers(2, 8))
        p = rng.integers(0, 50, b).astype(float)
        q = rng.integers(0, 50, b).astype(float)
        if p.sum() == 0:
            p[0] = 1
        if q.sum() == 0:
            q[0] = 1
        got = float(_batch_psi_rows(p[None, :], q[None, :])[0])
        want = float(real_evaluate_psi(p, q))
        max_diff = max(max_diff, abs(got - want))
    assert max_diff <= 1e-12


def test_t23_post_merge_lowers_psi_and_reduces_bins():
    tr, va, va2 = _drift_pair()
    bins = woebin(tr, y='y', x=['x'], **_kw(), valid=va2,
                  valid_spec={'valid_min_rows': 100})
    rep = woebin_valid_report(tr, va2, bins, target='y')
    row = rep.iloc[0]
    assert row['status'] == 'COARSENED'
    assert row['merges'] >= 1
    assert row['n_bins_after'] < row['n_bins_before']
    assert row['psi_after'] <= 0.10 + 1e-12
    assert row['n_bins_after'] >= 2


def test_t24_post_merge_never_worsens_psi():
    tr, va, va2 = _drift_pair()
    bins = woebin(tr, y='y', x=['x'], **_kw(), valid=va2,
                  valid_spec={'valid_min_rows': 100})
    row = woebin_valid_report(tr, va2, bins, target='y').iloc[0]
    assert row['psi_after'] <= row['psi_before']


def test_t25_min_bins_floor():
    tr, va, va2 = _drift_pair()
    bins = woebin(tr, y='y', x=['x'], **_kw(), valid=va2,
                  valid_spec={'valid_min_rows': 100, 'min_bins': 4})
    row = woebin_valid_report(tr, va2, bins, target='y').iloc[0]
    assert row['n_bins_after'] == 4
    assert row['status'] == 'COARSENED'


def test_t26_unfixable_psi_is_unstable_with_warning_and_policy():
    tr, va, va2 = _drift_pair()
    spec = {'valid_min_rows': 100, 'psi_mode': 'post_merge', 'min_bins': 2,
            'psi_soft': 0.0001, 'psi_hard': 0.0005}
    with pytest.warns(UserWarning, match='UNSTABLE'):
        bins = woebin(tr, y='y', x=['x'], **_kw(), valid=va2,
                      valid_spec=spec)
    row = woebin_valid_report(tr, va2, bins, target='y').iloc[0]
    assert row['status'] == 'UNSTABLE'
    assert row['n_bins_after'] == 2
    with pytest.warns(UserWarning, match='UNSTABLE'):
        out = woebin(tr, y='y', x=['x'], **_kw(), valid=va2,
                     valid_spec={**spec, 'unstable_policy': 'status'})
    assert out['x'] == 'UNSTABLE' and isinstance(out['x'], str)


def test_t27_hard_constraint_rejects_high_psi_candidate_in_kernel():
    good = np.array([100, 100, 100, 100], dtype='int64')
    bad = np.array([10, 10, 10, 10], dtype='int64')
    ratios = (good + bad) / (good + bad).sum()
    vg = np.array([10., 1., 1., 100.])
    vb = vg.copy()
    base_kw = dict(epsilon=0.5, bin_num_limit=5, min_iv_inc=0.05,
                   count_distr_limit=0.02, ensure_monotonic=False)
    free = tree_cut_search(good, bad, ratios, **base_kw)
    assert free.tolist() == [0, 1, 2, 3, 4]
    hard = tree_cut_search(good, bad, ratios, valid_good=vg,
                           valid_bad=vb, psi_limit=0.01, **base_kw)
    assert hard.tolist() == [0, 4]     # all high-PSI candidates rejected


def test_t28_soft_lambda_zero_equals_none():
    tr, va, va2 = _drift_pair()
    base = woebin(tr, y='y', x=['x'], **_kw())
    soft0 = woebin(tr, y='y', x=['x'], **_kw(), valid=va2,
                   valid_spec={'valid_min_rows': 100, 'psi_mode': 'soft',
                               'psi_lambda': 0.0})
    none = woebin(tr, y='y', x=['x'], **_kw(), valid=va2,
                  valid_spec={'valid_min_rows': 100, 'psi_mode': 'none'})
    assert soft0['x']['bin'].tolist() == none['x']['bin'].tolist()
    assert soft0['x']['bin'].tolist() == base['x']['bin'].tolist()


def test_t29_multi_window_uses_worst_window_and_reports_overall():
    tr, va, va2 = _drift_pair()
    bins = woebin(tr, y='y', x=['x'], **_kw(),
                  valid={'w_good': va, 'w_bad': va2},
                  valid_spec={'valid_min_rows': 100})
    rep = woebin_valid_report(tr, {'w_good': va, 'w_bad': va2}, bins,
                              target='y')
    assert set(rep['window']) == {'w_good', 'w_bad', 'overall'}
    assert (rep['psi_window'] == 'w_bad').all()
    got = rep.loc[rep['window'].isin(['w_good', 'w_bad']), 'psi'].max()
    overall = rep.loc[rep['window'] == 'overall', 'psi'].iloc[0]
    assert overall == pytest.approx(got, rel=0, abs=1e-12)
    assert (rep.loc[rep['window'] == 'overall', 'status'].iloc[0]
            in {'COARSENED', 'UNSTABLE'})


def test_t210_valid_gate_deterministic_10_runs():
    tr, va, va2 = _drift_pair()
    outs = [woebin(tr, y='y', x=['x'], **_kw(), valid=va2,
                   valid_spec={'valid_min_rows': 100})['x']['bin'].tolist()
            for _ in range(10)]
    assert all(x == outs[0] for x in outs[1:])
