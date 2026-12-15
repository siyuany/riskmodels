# -*- encoding: utf-8 -*-
"""AUC 方向口径：model_perf 默认不再把 AUC<0.5 翻成 1-AUC。"""
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from syriskmodels.evaluate import ks_score, model_eval, model_perf
from syriskmodels.stability import Period, StabilityConfig, compute_stability


def _inverted():
    return pd.Series([0, 1] * 50), pd.Series([.8, .2] * 50)


def test_model_perf_inverted_returns_raw_auc_and_warns():
    y, p = _inverted()
    with pytest.warns(UserWarning, match=r'AUC=0\.0000 < 0\.5') as caught:
        perf = model_perf(y, p)
    assert perf['auc'] == pytest.approx(roc_auc_score(y, p), abs=1e-15)
    assert perf['auc'] == pytest.approx(0.0, abs=1e-15)
    assert perf['auc'] < 0.5
    assert perf['ks'] == pytest.approx(ks_score(y, p), abs=0.0)
    assert '方向' in str(caught[0].message)
    assert '不再翻成' in str(caught[0].message)


def test_model_perf_normal_direction_matches_sklearn_without_warning():
    y = pd.Series([0, 1] * 50)
    p = pd.Series([.2, .8] * 50)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        perf = model_perf(y, p)
    assert not [w for w in caught if issubclass(w.category, UserWarning)]
    assert perf['auc'] == pytest.approx(roc_auc_score(y, p), abs=1e-15)
    assert perf['auc'] == pytest.approx(1.0, abs=1e-15)

    # 非退化随机例也必须与 sklearn 一致
    rng = np.random.default_rng(7)
    y2 = pd.Series(rng.integers(0, 2, 500))
    p2 = pd.Series(rng.normal(size=500) + y2.to_numpy())
    with warnings.catch_warnings(record=True) as caught2:
        warnings.simplefilter('always')
        perf2 = model_perf(y2, p2)
    assert not [w for w in caught2 if issubclass(w.category, UserWarning)]
    assert perf2['auc'] == pytest.approx(roc_auc_score(y2, p2), abs=1e-15)


def test_model_perf_boundary_and_single_class_empty_unchanged():
    # AUC 恰好 0.5 不应告警
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        perf = model_perf(pd.Series([0, 1]), pd.Series([0.5, 0.5]))
    assert not [w for w in caught if issubclass(w.category, UserWarning)]
    assert perf['auc'] == pytest.approx(0.5)

    cases = [
        (pd.Series([0, 0, 0]), pd.Series([.1, .2, .3])),
        (pd.Series([1, 1, 1]), pd.Series([.1, .2, .3])),
        (pd.Series([], dtype=float), pd.Series([], dtype=float)),
        (pd.Series([0, 1, 0]), pd.Series([np.nan, np.nan, np.nan])),
    ]
    for y, p in cases:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            perf = model_perf(y, p)
        assert np.isnan(perf['auc']) and np.isnan(perf['ks'])
        assert not [w for w in caught if issubclass(w.category, UserWarning)]


def test_model_eval_uses_raw_direction_and_docstring_updated():
    y, p = _inverted()
    df = pd.DataFrame({'y': y, 'prob': p})
    with pytest.warns(UserWarning, match=r'AUC=0\.0000 < 0\.5'):
        result = model_eval(df, 'y', 'prob')
    assert result['auc'] == pytest.approx(roc_auc_score(y, p), abs=1e-15)
    assert result['auc'] == pytest.approx(0.0)
    assert result['bad_rate'] == pytest.approx(0.5)
    assert result['ks'] == pytest.approx(ks_score(y, p), abs=0.0)
    assert '始终 >= 0.5' not in (model_eval.__doc__ or '')
    assert '始终 >= 0.5' not in (model_perf.__doc__ or '')
    assert 'UserWarning' in (model_perf.__doc__ or '')


def test_build_scorecard_perf_path_uses_raw_direction():
    """build_scorecard 的 artifacts.perf 由 pipeline.evaluate_performance 生成。"""
    from syriskmodels.contrib.pipeline import evaluate_performance

    y, p = _inverted()
    # evaluate_performance 需要 per-flag 的 target/prob（perf）与 score（gains）
    df = pd.DataFrame({
        'target': list(y) * 2,
        'prob': list(p) * 2,
        'score': np.linspace(0.01, 0.99, 200),
        '_train_test_flag_': ['01_train'] * 100 + ['03_oot'] * 100,
    })
    cfg = SimpleNamespace(target='target', random_test_set=0)
    with pytest.warns(UserWarning, match=r'AUC=0\.0000 < 0\.5'):
        perf, _gains = evaluate_performance(df, cfg)
    assert (perf['auc'] == 0.0).all()
    assert (perf['ks'] == 1.0).all()


def test_stability_auc_uses_raw_direction():
    df = pd.DataFrame({
        't': np.repeat([0, 1], 100),
        'score': np.tile([.8, .2], 100),
        'target': np.tile([0, 1], 100),
    })
    cfg = StabilityConfig(
        time_col='t',
        periods=(Period('P1', 0, 1), Period('P2', 1, 2)),
        min_period_size=10,
        monitor_variables=False,
    )
    with pytest.warns(UserWarning, match=r'AUC=0\.0000 < 0\.5'):
        rep = compute_stability(df, {}, cfg)
    summary = rep.summary.set_index('period')
    assert (summary['auc'] == 0.0).all()
    assert (summary['auc_delta'] == 0.0).all()
    assert (summary['ks'] == 1.0).all()
