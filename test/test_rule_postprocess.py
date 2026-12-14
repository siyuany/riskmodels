# -*- encoding: utf-8 -*-
"""W3 Phase 2 规则后处理（prune_rules / rule_optimize 新 keyword-only 参数）用例。

覆盖：
* 默认路径逐位不变（改动前用旧代码实测的 golden）；
* MDL 代理剪枝的取舍（保留省得回 64 bits 的规则，删掉尾部低收益规则）；
* min_hit_bad / max_rules 的筛选语义与边界；
* None 透传、空表、dtype 保持；
* 100 条规则 <= 1 ms。
"""

import time

import numpy as np
import pandas as pd

from syriskmodels.rule import (
    _default_label_cost,
    _rule_label_cost,
    make_rule_stat,
    prune_rules,
    rule_optimize,
)


# --------------------------------------------------------------------------- #
# fixture
# --------------------------------------------------------------------------- #
def _toy():
    """确定性小样例：规则 r_high 被选中（与改动前逐位一致的 golden 数据）。"""
    n = 100
    x = np.concatenate([np.linspace(0.51, 0.99, 25), np.linspace(0.0, 0.5, 75)])
    bad = np.zeros(n, dtype=int)
    bad[:20] = 1
    df = pd.DataFrame({'x': x, 'bad': bad})
    stat = make_rule_stat(lambda d: d['bad'].sum(),
                          lambda d: (1 - d['bad']).sum())

    def r_high(d):
        return d['x'] > 0.5

    def r_low(d):
        return d['x'] <= 0.5

    def r_mid(d):
        return (d['x'] > 0.2) & (d['x'] < 0.6)

    return df, stat, (r_high, r_low, r_mid)


#: 改动前（旧 rule_optimize）实测的 golden：单行，所有列 dtype 都是 object。
GOLDEN = pd.DataFrame({
    'rule': ['r_high'],
    'hit_good': [5.0],
    'hit_bad': [20.0],
    'hit_rate': [0.25],
    'badrate': [0.8],
    'foil': [40.0],
}, dtype=object)

#: 两条规则：r_keep 省回 139 bits >= 64 留存；r_tail 只省回 ~32 bits < 64 被删。
TAIL_FIXTURE = pd.DataFrame({
    'rule': ['r_keep', 'r_tail'],
    'hit_good': [10.0, 500.0],
    'hit_bad': [100.0, 100.0],
    'hit_rate': [0.5, 0.5],
    'badrate': [0.9, 0.2],
    'foil': [2.0, 0.5],
})

#: 两条互相“反方向”的规则 → 两条都值得留 ⇒ 默认调用 prune_rules 为 noop。
KEEP_ALL = pd.DataFrame({
    'rule': ['r1', 'r2'],
    'hit_good': [20.0, 200.0],
    'hit_bad': [200.0, 20.0],
    'hit_rate': [0.5, 0.5],
    'badrate': [0.9, 0.1],
    'foil': [2.0, 2.0],
})


def _dl(full, sub, rule_bits=64.0):
    """DL(S) = rule_bits|S| + Σ_{i∈S}L_i + Σ_{i∉S}L0_i（S ⊆ full，p0 取 full）。"""
    b = full['hit_bad'].to_numpy(dtype='float64')
    g = full['hit_good'].to_numpy(dtype='float64')
    p0 = b.sum() / (b.sum() + g.sum())
    keep = full['rule'].isin(set(sub['rule'])).to_numpy()
    return (rule_bits * int(keep.sum())
            + float(_rule_label_cost(b[keep], g[keep]).sum())
            + float(_default_label_cost(b[~keep], g[~keep], p0).sum()))


# --------------------------------------------------------------------------- #
# 默认路径逐位不变
# --------------------------------------------------------------------------- #
def test_rule_optimize_default_identical():
    df, stat, rules = _toy()
    got = rule_optimize(df, stat, *rules)
    pd.testing.assert_frame_equal(got, GOLDEN)
    # 显式传默认值也必须是同一条路径
    got2 = rule_optimize(df, stat, *rules, prune=False, rule_bits=64.0,
                         min_hit_bad=None, max_rules=None)
    pd.testing.assert_frame_equal(got2, GOLDEN)


def test_prune_rules_default_noop():
    out = prune_rules(KEEP_ALL)
    pd.testing.assert_frame_equal(out, KEEP_ALL)


def test_prune_rules_keeps_dtypes_and_order():
    out = prune_rules(TAIL_FIXTURE)
    assert list(out.columns) == list(TAIL_FIXTURE.columns)
    assert out['rule'].tolist() == ['r_keep']
    assert out.dtypes.tolist() == TAIL_FIXTURE.dtypes.tolist()


# --------------------------------------------------------------------------- #
# MDL 代理剪枝
# --------------------------------------------------------------------------- #
def test_prune_rules_mdl_drops_tail_rule():
    out = prune_rules(TAIL_FIXTURE)
    assert len(out) == 1
    assert out['rule'].tolist() == ['r_keep']
    assert _dl(TAIL_FIXTURE, out) <= _dl(TAIL_FIXTURE, TAIL_FIXTURE)


def test_prune_rules_mdl_respects_rule_bits():
    """rule_bits 调小 → 原本该删的规则可能留得住（阈值可调）。"""
    out = prune_rules(TAIL_FIXTURE, rule_bits=1.0)
    assert out['rule'].tolist() == ['r_keep', 'r_tail']


def test_prune_rules_min_hit_bad_and_max_rules():
    df = pd.DataFrame({
        'rule': ['r0', 'r1', 'r2', 'r3', 'r4'],
        'hit_good': [1.0, 2.0, 3.0, 4.0, 5.0],
        'hit_bad': [0.0, 1.0, 5.0, 10.0, 50.0],
        'hit_rate': [0.1] * 5,
        'badrate': [0.0] * 5,
        'foil': [0.0] * 5,
    })
    out = prune_rules(df, min_hit_bad=5, mdl=False)
    assert out['rule'].tolist() == ['r2', 'r3', 'r4']
    out = prune_rules(df, max_rules=2, mdl=False)
    assert out['rule'].tolist() == ['r0', 'r1']
    out = prune_rules(df, min_hit_bad=5, max_rules=2, mdl=False)
    assert out['rule'].tolist() == ['r2', 'r3']
    # 边界：0 / 超大 / 空表，不抛异常
    assert prune_rules(df, min_hit_bad=0, mdl=False)['rule'].tolist() == df['rule'].tolist()
    assert prune_rules(df, max_rules=0).shape == (0, len(df.columns))
    assert prune_rules(df, max_rules=1000, mdl=False)['rule'].tolist() == df['rule'].tolist()
    assert prune_rules(df, min_hit_bad=10 ** 9).shape == (0, len(df.columns))


def test_rule_optimize_filters_are_opt_in():
    df, stat, rules = _toy()
    # 只给 min_hit_bad → 只过滤，不跑 MDL（r_high 的 hit_bad=20 保留）
    out = rule_optimize(df, stat, *rules, min_hit_bad=20)
    assert out['rule'].tolist() == ['r_high']
    # 给了超出命中数的下限 → 空表（不是 None）
    out = rule_optimize(df, stat, *rules, min_hit_bad=25)
    assert out.shape == (0, 6)
    # prune=True → 该规则只省回 ~0 bits < 64，被删空
    out = rule_optimize(df, stat, *rules, prune=True)
    assert out.shape == (0, 6)


def test_prune_rules_none_and_empty_passthrough():
    assert prune_rules(None) is None
    empty = pd.DataFrame(columns=GOLDEN.columns)
    out = prune_rules(empty)
    assert isinstance(out, pd.DataFrame) and len(out) == 0
    assert list(out.columns) == list(GOLDEN.columns)


def test_prune_rules_100_rules_under_1ms():
    rng = np.random.default_rng(1)
    big = pd.DataFrame({
        'rule': [f'r{i}' for i in range(100)],
        'hit_good': rng.integers(0, 1000, 100).astype(float),
        'hit_bad': rng.integers(0, 1000, 100).astype(float),
        'hit_rate': 0.0,
        'badrate': 0.0,
        'foil': 0.0,
    })
    times = []
    for _ in range(20):
        t0 = time.perf_counter()
        prune_rules(big)
        times.append(time.perf_counter() - t0)
    assert min(times) < 1e-3, f'100 rules prune took {min(times) * 1e3:.3f} ms'
