# -*- encoding: utf-8 -*-
"""W3 方法学 Phase 4：stepwise_lr 新目标（auc_paired）与 beam search。

覆盖 ``docs/plans/w3-methodology.md`` §6.1 的 T4.1–T4.13：
legacy 逐位等价、配对公式、Holm、min_delta、beam、trace、splitter、
确定性与入口检查。慢速 T4.2/T4.3 用 ``@pytest.mark.slow``。
"""
import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from syriskmodels.models import (
    _accept_auc_paired,
    _evaluate_auc_paired,
    _holm_adjust,
    _paired_auc_stats,
    _STEPWISE_TRACE_COLUMNS,
    stepwise_lr,
)


# --------------------------------------------------------------------------- #
# 数据与 0.3.1 参考实现（P0.3 oracle）
# --------------------------------------------------------------------------- #

def _legacy_031_frame():
    """与 test_valid_binning.py 的 P0.3 小表同源（400 行，5 特征）。"""
    rng = np.random.default_rng(20261214)
    n = 400
    f0 = rng.random(n)
    f1 = rng.random(n)
    f2 = rng.random(n)
    f3 = rng.random(n)
    f4 = rng.random(n)
    noise = rng.random(n)
    score = (1.2 * (f0 - 0.5) + 0.6 * (f1 - 0.5)
             + 0.3 * (f2 - 0.5) + 0.3 * (noise - 0.5))
    y = (score > 0).astype(int)
    return pd.DataFrame({'f0': f0, 'f1': f1, 'f2': f2, 'f3': f3,
                         'f4': f4, 'target': y})


def _small_frame_2():
    rng = np.random.default_rng(17)
    n = 300
    X = rng.normal(size=(n, 4))
    logit = -0.3 + 0.8 * X[:, 0] - 0.5 * X[:, 1] + 0.4 * X[:, 2]
    y = rng.binomial(1, 1 / (1 + np.exp(-logit)))
    return pd.DataFrame(X, columns=['a', 'b', 'c', 'd']).assign(target=y)


def _small_frame_3():
    rng = np.random.default_rng(29)
    n = 260
    X = rng.normal(size=(n, 3))
    logit = -0.2 + 0.6 * X[:, 0] + 0.3 * X[:, 2]
    y = (logit + 0.25 * rng.normal(size=n) > 0).astype(int)
    return pd.DataFrame(X, columns=['u', 'v', 'w']).assign(target=y)


def _reference_legacy_stepwise_031(df, y, x, cv=2, max_num_features=30,
                                   initial_features=None,
                                   direction='bidirectional', **lr_kwargs):
    """0.3.1 ``stepwise_lr`` 的冻结参考实现（P0.3，用在 T4.1 的对照）。

    只使用未改动的 ``LogisticRegressionCV`` 与老控制流；不调用新代码。
    """
    from syriskmodels.models import LogisticRegressionCV

    feature_pool = x
    if initial_features is None:
        selected_features = []
    else:
        if isinstance(initial_features, str):
            selected_features = [initial_features]
        elif not isinstance(initial_features, list):
            selected_features = list(initial_features)
        else:
            selected_features = initial_features
    best_metrics = None
    assert direction in ('forward', 'backward', 'bidirectional'), \
        f'direction参数为 forward, backward, bidirectional 三者之一，输入{direction}不合法'

    def get_features_perf(feature_list):
        lr_cv = LogisticRegressionCV(cv=cv, **lr_kwargs)
        return lr_cv.fit_and_eval(df[feature_list].to_numpy(), df[y])

    if direction == 'backward' and len(selected_features) > 0:
        best_metrics = get_features_perf(selected_features)
    elif direction == 'backward' and len(feature_pool) > 0:
        selected_features = list(x)
        best_metrics = get_features_perf(selected_features)
        feature_pool = [f for f in x if f not in selected_features]

    while True:
        perf_records = {}
        improved = False
        if direction in ['forward', 'bidirectional']:
            for feature in feature_pool:
                train_features = selected_features + [feature]
                perf_records[tuple(train_features)] = get_features_perf(
                    train_features)
        if direction in ['backward', 'bidirectional']:
            if len(selected_features) > 1:
                for feature in selected_features:
                    train_features = selected_features.copy()
                    train_features.remove(feature)
                    perf_records[tuple(train_features)] = get_features_perf(
                        train_features)
        for key, value in perf_records.items():
            if best_metrics is None or (best_metrics < value and
                                        len(key) <= max_num_features):
                selected_features = list(key)
                best_metrics = value
                improved = True
                feature_pool = [f for f in x if f not in selected_features]
        if not improved:
            break
    return best_metrics, selected_features


FRAMES = (_legacy_031_frame(), _small_frame_2(), _small_frame_3())


@pytest.mark.parametrize('frame_idx', [0, 1, 2])
@pytest.mark.parametrize('direction', ['forward', 'backward', 'bidirectional'])
def test_t41_legacy_exact_equivalence_to_031(frame_idx, direction):
    """T4.1：3 个固定数据集 × 3 direction，legacy 逐位等价 0.3.1 oracle。"""
    frame = FRAMES[frame_idx]
    x = [c for c in frame.columns if c != 'target']
    expected = _reference_legacy_stepwise_031(
        frame, y='target', x=x, cv=2, direction=direction)
    got = stepwise_lr(frame, y='target', x=x, cv=2, direction=direction,
                      objective='legacy')
    assert got == expected
    if frame_idx == 0:
        # 不传 objective 的旧调用就是 legacy（默认不翻转）
        default = stepwise_lr(frame, y='target', x=x, cv=2,
                              direction=direction)
        assert default == expected


# Probe A 数据生成（§3.4.2 / 附录 B.2；seed 11 对应计划表中“7 / 4”那行）
def _probe_a_frame():
    rng = np.random.default_rng(11)
    n = 20000
    p = 33
    X = rng.normal(size=(n, p))
    logit = -1.4 + 1.1 * X[:, 0] + 0.9 * X[:, 1] + 0.7 * X[:, 2]
    y = rng.binomial(1, 1 / (1 + np.exp(-logit)))
    return pd.DataFrame(X, columns=[f'x{i}' for i in range(p)]).assign(target=y)


@pytest.mark.slow
def test_t42_auc_paired_selects_three_signals():
    """T4.2：探针 A（n=20000，3 信号+30 噪声，seed 11）选对 3 个信号。"""
    frame = _probe_a_frame()
    x = [c for c in frame.columns if c != 'target']
    best, selected = stepwise_lr(
        frame, y='target', x=x, cv=5, n_repeats=2,
        objective='auc_paired', search='greedy', random_state=0)
    assert set(selected) == {'x0', 'x1', 'x2'}
    assert best > 0.82


@pytest.mark.slow
def test_t43_legacy_still_accepts_noise_on_probe_a():
    """T4.3：同一份探针 A 数据上 legacy 仍至少选入 1 个噪声（缺陷钉住）。"""
    frame = _probe_a_frame()
    x = [c for c in frame.columns if c != 'target']
    _, selected = stepwise_lr(
        frame, y='target', x=x, cv=3, direction='bidirectional',
        objective='legacy')
    noise = [c for c in selected if c not in {'x0', 'x1', 'x2'}]
    assert len(noise) >= 1


def test_t44_pure_noise_returns_empty_set():
    """T4.4：y 与所有 x 独立时 auc_paired 返回 (0.5, [])。"""
    rng = np.random.default_rng(1000)
    n, p = 1000, 5
    X = rng.normal(size=(n, p))
    y = rng.binomial(1, 0.3, n)  # 完全独立于 X
    frame = pd.DataFrame(X, columns=[f'f{i}' for i in range(p)])
    frame['target'] = y
    best, selected = stepwise_lr(
        frame, y='target', x=[f'f{i}' for i in range(p)], cv=5, n_repeats=2,
        objective='auc_paired', random_state=0)
    assert best == 0.5
    assert selected == []


def test_t45_paired_formula_exact():
    """T4.5：手工 10 个折级 AUC 差，Δbar/SE/t/p 与手算一致（1e-12）。"""
    diffs = np.array([0.010, -0.004, 0.020, 0.000, 0.015,
                      0.008, -0.012, 0.004, 0.018, 0.006])
    base = np.linspace(0.70, 0.75, 10)
    cand = base + diffs
    st = _paired_auc_stats(cand, base)
    exp_delta = float(diffs.mean())
    exp_se = float(diffs.std(ddof=1) / math.sqrt(10))
    exp_t = exp_delta / exp_se
    exp_p = float(stats.t.sf(exp_t, df=9))
    assert math.isclose(st['paired_delta'], exp_delta, abs_tol=1e-12)
    assert math.isclose(st['paired_se'], exp_se, abs_tol=1e-12)
    assert math.isclose(st['t_stat'], exp_t, abs_tol=1e-12)
    assert math.isclose(st['p_value'], exp_p, abs_tol=1e-12)
    assert st['df'] == 9
    assert _evaluate_auc_paired(cand, base) == st
    # SE=0 的边界：正差 -> t=+inf,p=0；非正差 -> t=-inf,p=1
    pos0 = _paired_auc_stats(base + 0.01, base)
    assert pos0['t_stat'] == float('inf') and pos0['p_value'] == 0.0
    zero0 = _paired_auc_stats(base, base)
    assert zero0['t_stat'] == float('-inf') and zero0['p_value'] == 1.0


def test_t46_holm_adjust_and_acceptance():
    """T4.6：3 个已知 p 值的 Holm adjusted p 与手算一致；只接受校正显著者。"""
    raw = np.array([0.01, 0.04, 0.03])
    adjusted = _holm_adjust(raw)
    np.testing.assert_allclose(adjusted, [0.03, 0.06, 0.06], atol=1e-15,
                               rtol=0)
    # 上限 1 与单调化
    np.testing.assert_allclose(_holm_adjust([0.7, 0.8]), [1.0, 1.0],
                               atol=1e-15, rtol=0)
    accepted = [_accept_auc_paired(p, 0.01, 0.05, 0.001) for p in adjusted]
    assert accepted == [True, False, False]


def test_t47_min_delta_gate():
    """T4.7：显著但 Δbar 小于地板不选；Δbar 达标才选；实际运行也尊重地板。"""
    assert not _accept_auc_paired(0.001, 0.0005, 0.05, 0.001)
    assert _accept_auc_paired(0.001, 0.002, 0.05, 0.001)
    frame = _legacy_031_frame()
    x = [c for c in frame.columns if c != 'target']
    # 第一条被评估的候选 Δbar 明显 >0.001；把地板设成 0.9 后应立刻停下
    best, selected = stepwise_lr(
        frame, y='target', x=x, cv=3, n_repeats=1,
        objective='auc_paired', min_delta=0.9, random_state=0)
    assert best == 0.5 and selected == []


def _beam_frame():
    rng = np.random.default_rng(42)
    n = 1000
    p = 5
    X = rng.normal(size=(n, p))
    logit = -0.5 + 0.8 * X[:, 0] + 0.6 * X[:, 1] + 0.5 * X[:, 2]
    y = rng.binomial(1, 1 / (1 + np.exp(-logit)))
    return pd.DataFrame(X, columns=[f'f{i}' for i in range(p)]).assign(target=y)


def test_t48_beam_width_1_equals_greedy():
    """T4.8：同数据同种子，beam(1) 与 greedy 的 trace/返回集合完全相同。"""
    frame = _beam_frame()
    x = [f'f{i}' for i in range(5)]
    common = dict(y='target', x=x, cv=3, n_repeats=1,
                  objective='auc_paired', return_trace=True, random_state=0)
    g = stepwise_lr(frame, **common, search='greedy')
    b = stepwise_lr(frame, **common, search='beam', beam_width=1)
    assert g[0] == b[0]
    assert g[1] == b[1]
    pd.testing.assert_frame_equal(g[2], b[2])


def test_t49_beam_width_3_not_worse_than_greedy():
    """T4.9：固定构造场景中 beam(3) 的 Vbar 严格优于 greedy。"""
    frame = _beam_frame()
    x = [f'f{i}' for i in range(5)]
    common = dict(y='target', x=x, cv=3, n_repeats=1,
                  objective='auc_paired', random_state=0)
    g_best, g_sel = stepwise_lr(frame, **common, search='greedy')
    b_best, b_sel = stepwise_lr(frame, **common, search='beam', beam_width=3)
    assert b_best >= g_best
    assert b_sel == ['f0', 'f1']
    assert g_sel == ['f0']
    assert len(b_sel) > len(g_sel)


def test_t410_direction_semantics_and_max_num_features():
    """T4.10：forward 只增、backward 只减（initial 的子集）、bidi 均允许；
    选中特征数不超过 max_num_features。"""
    frame = _beam_frame()
    x = [f'f{i}' for i in range(5)]
    common = dict(y='target', cv=3, n_repeats=1, objective='auc_paired',
                  return_trace=True, random_state=0)

    _, sel_f, tr_f = stepwise_lr(frame, x=x, direction='forward',
                                 max_num_features=2, **common)
    actions_f = set(tr_f['action']) - {'init'}
    assert actions_f <= {'add'}
    assert set(sel_f) <= set(x) and len(sel_f) <= 2
    assert int(tr_f['n_features'].max()) <= 2

    init = ['f0', 'f1', 'f2']
    _, sel_b, tr_b = stepwise_lr(frame, x=x, direction='backward',
                                 initial_features=init,
                                 max_num_features=3, **common)
    actions_b = set(tr_b['action']) - {'init'}
    assert actions_b <= {'remove'}
    assert set(sel_b) <= set(init)
    assert len(sel_b) <= 3

    _, sel_i, tr_i = stepwise_lr(frame, x=x, direction='bidirectional',
                                 max_num_features=3, **common)
    assert set(tr_i['action']) <= {'init', 'add', 'remove'}
    assert len(sel_i) <= 3
    assert set(sel_i) <= set(x)


def test_t411_trace_schema_and_return_types():
    """T4.11：trace 列名/类型与 §3.4.5 一致；return_trace=False 仍返回二元组。"""
    frame = _beam_frame()
    x = [f'f{i}' for i in range(5)]
    out = stepwise_lr(frame, y='target', x=x, cv=3, n_repeats=1,
                      objective='auc_paired', return_trace=False)
    assert isinstance(out, tuple) and len(out) == 2
    best, selected, trace = stepwise_lr(
        frame, y='target', x=x, cv=3, n_repeats=1,
        objective='auc_paired', return_trace=True)
    assert list(trace.columns) == _STEPWISE_TRACE_COLUMNS
    assert list(trace.columns) == [
        'step', 'candidate', 'action', 'n_features', 'mean_auc', 'se_auc',
        'paired_delta', 'paired_se', 't_stat', 'p_value', 'p_adjusted',
        'alpha', 'min_delta', 'accepted', 'reason', 'n_fits',
    ]
    assert set(trace['action']) <= {'add', 'remove', 'init'}
    assert set(trace['reason']) <= {
        'improved', 'not_significant', 'below_min_delta',
        'at_max_features', 'no_candidates', 'non_improving'}
    for col in ('step', 'n_features', 'n_fits'):
        assert pd.api.types.is_integer_dtype(trace[col])
    for col in ('mean_auc', 'se_auc', 'paired_delta', 'paired_se', 't_stat',
                'p_value', 'p_adjusted', 'alpha', 'min_delta'):
        assert pd.api.types.is_float_dtype(trace[col]), col
    assert trace['accepted'].dtype == bool
    assert trace.loc[0, 'action'] == 'init'
    assert trace['candidate'].map(lambda x: isinstance(x, tuple)).all()


def test_t412_custom_splitter_n_repeats_warns_and_consumes_once():
    """T4.12：自定义 generator + n_repeats>1：告警、只消费一次、不崩。"""
    from sklearn.model_selection import StratifiedKFold

    frame = _beam_frame()
    x = [f'f{i}' for i in range(5)]
    y = frame['target'].to_numpy()

    def gen_splits():
        skf = StratifiedKFold(n_splits=2, shuffle=False)
        for tr, te in skf.split(np.zeros((len(y), 1)), y):
            yield tr, te

    with pytest.warns(UserWarning, match='n_repeats'):
        best, selected = stepwise_lr(
            frame, y='target', x=x, cv=gen_splits(), n_repeats=2,
            objective='auc_paired', random_state=0)
    assert isinstance(best, float) and isinstance(selected, list)
    # 也接受零参 callable 返回 generator（build_scorecard 的现有用法）
    with pytest.warns(UserWarning, match='n_repeats'):
        best2, _ = stepwise_lr(
            frame, y='target', x=x, cv=gen_splits, n_repeats=2,
            objective='auc_paired', random_state=0)
    assert isinstance(best2, float)


def test_t413_determinism_same_seed_and_other_seed_no_crash():
    """T4.13：同 random_state 两次 trace 完全一致；不同 seed 不崩溃。"""
    frame = _beam_frame()
    x = [f'f{i}' for i in range(5)]
    kw = dict(y='target', x=x, cv=5, n_repeats=2,
              objective='auc_paired', return_trace=True)
    a = stepwise_lr(frame, random_state=0, **kw)
    b = stepwise_lr(frame, random_state=0, **kw)
    assert a[0] == b[0] and a[1] == b[1]
    pd.testing.assert_frame_equal(a[2], b[2])
    c = stepwise_lr(frame, random_state=7, **kw)
    assert isinstance(c[0], float) and isinstance(c[1], list)
    assert list(c[2].columns) == _STEPWISE_TRACE_COLUMNS


def test_entry_nan_and_single_class_checks():
    """§3.4.7：入口 NaN/inf 与单类目标给可操作 ValueError。"""
    frame = _beam_frame()
    x = [f'f{i}' for i in range(5)]
    bad = frame.copy()
    bad.loc[bad.index[0], 'f0'] = np.nan
    with pytest.raises(ValueError, match='NaN'):
        stepwise_lr(bad, y='target', x=x, objective='auc_paired')
    one = frame.copy()
    one['target'] = 0
    with pytest.raises(ValueError, match='两个类别'):
        stepwise_lr(one, y='target', x=x, objective='auc_paired')
    # 整数 cv 需要每类至少 cv 个样本
    tiny = pd.DataFrame({'a': [0.0, 1.0, 0.0, 1.0], 'target': [0, 0, 0, 1]})
    with pytest.raises(ValueError, match='cv'):
        stepwise_lr(tiny, y='target', x=['a'], cv=3,
                    objective='auc_paired')


def test_max_steps_caps_new_objective():
    """补充：auc_paired 的 max_steps=1 只能完成一步，特征数不超过 1。"""
    frame = _beam_frame()
    x = [f'f{i}' for i in range(5)]
    _, selected = stepwise_lr(
        frame, y='target', x=x, cv=3, n_repeats=1,
        objective='auc_paired', max_steps=1, random_state=0)
    assert len(selected) <= 1
