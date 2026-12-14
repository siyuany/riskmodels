# -*- encoding: utf-8 -*-
"""W3 Phase 4 的 stepwise_lr 公共签名/返回契约（只覆盖本卡范围）。"""
import inspect
import pickle

import numpy as np
import pandas as pd
import pytest

from syriskmodels.models import stepwise_lr


EXPECTED_PARAMS = [
    'df', 'y', 'x', 'cv', 'max_num_features', 'initial_features',
    'direction', 'objective', 'n_repeats', 'alpha', 'min_delta', 'search',
    'beam_width', 'max_steps', 'random_state', 'return_trace', 'lr_kwargs',
]


def _frame():
    rng = np.random.default_rng(5)
    n = 300
    X = rng.normal(size=(n, 4))
    logit = -0.3 + 0.7 * X[:, 0] + 0.4 * X[:, 1]
    y = rng.binomial(1, 1 / (1 + np.exp(-logit)))
    return pd.DataFrame(X, columns=['a', 'b', 'c', 'd']).assign(target=y)


def test_stepwise_signature_order_and_defaults():
    """§3.4.5 的签名（只追加；默认 legacy/greedy/1/False）。"""
    sig = inspect.signature(stepwise_lr)
    assert list(sig.parameters) == EXPECTED_PARAMS
    defaults = {name: p.default for name, p in sig.parameters.items()}
    assert defaults['cv'] == 3
    assert defaults['max_num_features'] == 30
    assert defaults['initial_features'] is None
    assert defaults['direction'] == 'bidirectional'
    assert defaults['objective'] == 'legacy'
    assert defaults['n_repeats'] == 1
    assert defaults['alpha'] == 0.05
    assert defaults['min_delta'] == 0.001
    assert defaults['search'] == 'greedy'
    assert defaults['beam_width'] == 1
    assert defaults['max_steps'] == 100
    assert defaults['random_state'] == 0
    assert defaults['return_trace'] is False
    assert sig.parameters['lr_kwargs'].kind is inspect.Parameter.VAR_KEYWORD


def test_default_call_still_returns_two_tuple_old_types():
    frame = _frame()
    x = ['a', 'b', 'c', 'd']
    out = stepwise_lr(frame, y='target', x=x, cv=2)
    assert isinstance(out, tuple) and len(out) == 2
    assert isinstance(out[0], float)
    assert isinstance(out[1], list)
    assert set(out[1]) <= set(x)
    # 显式 legacy 与默认等价（默认不翻转）
    assert out == stepwise_lr(frame, y='target', x=x, cv=2,
                             objective='legacy')


def test_return_trace_is_opt_in_three_tuple():
    frame = _frame()
    x = ['a', 'b', 'c', 'd']
    out2 = stepwise_lr(frame, y='target', x=x, cv=2)
    out3 = stepwise_lr(frame, y='target', x=x, cv=2, return_trace=True)
    assert len(out2) == 2 and len(out3) == 3
    assert isinstance(out3[2], pd.DataFrame)
    assert out2[0] == out3[0] and out2[1] == out3[1]


def test_stepwise_lr_is_picklable():
    assert pickle.loads(pickle.dumps(stepwise_lr)) is stepwise_lr


def test_invalid_new_enum_values_raise_value_error():
    frame = _frame()
    with pytest.raises(ValueError, match='objective'):
        stepwise_lr(frame, y='target', x=['a'], objective='bogus')
    with pytest.raises(ValueError, match='search'):
        stepwise_lr(frame, y='target', x=['a'], search='bogus')


def test_docstring_states_new_best_metrics_semantics():
    doc = stepwise_lr.__doc__ or ''
    assert 'best_metrics' in doc
    assert 'Vbar' in doc
    assert 'legacy' in doc
    assert 'auc_paired' in doc
    assert 'return_trace' in doc


def test_legacy_logistic_cv_helper_api_not_removed():
    """旧内部 helper 仍是可用的两参数方法；stepwise_lr 对外返回不变。"""
    from syriskmodels.models import LogisticRegressionCV
    sig = inspect.signature(LogisticRegressionCV.fit_and_eval)
    assert list(sig.parameters) == ['self', 'X', 'y']
