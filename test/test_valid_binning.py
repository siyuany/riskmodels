# -*- encoding: utf-8 -*-
"""W3 方法学 Phase 1：ValidSpec / WOESpec 的字段、默认值与解析校验。

对应 ``docs/plans/w3-methodology.md`` §3.1.4、§3.2.4、§3.3.5 与 P1.2。
本文件只验证配置对象，不调用/不实现 gate。
"""
import ast
import dataclasses
import inspect
import warnings

import numpy as np
import pandas as pd
import pytest

from syriskmodels.evaluate import psi as evaluate_psi
from syriskmodels.scorecard import woebin, woebin_psi, woebin_ply
from syriskmodels.scorecard.bins.optimal import TreeOptimBin
from syriskmodels.scorecard.core import (
    REPORT_COLUMNS,
    VALID_REPORT_STATUSES,
    ValidSpec,
    WOESpec,
    woebin_valid_report,
)


def test_valid_spec_defaults_match_plan():
    """ValidSpec 的 18 个字段与默认值逐项对齐 §3.1.4 表。"""
    s = ValidSpec()
    expected = {
        'enabled': True,
        'gate_criterion': 'joint_gate',
        'psi_mode': 'post_merge',
        'psi_soft': 0.10,
        'psi_hard': 0.25,
        'psi_threshold': 'fixed',
        'psi_include_special': False,
        'psi_lambda': 1.0,
        'iv_ratio_min': 0.5,
        'trend_min': 0.8,
        'min_bins': 2,
        'max_valid_checks': 2,
        'valid_min_rows': 500,
        'valid_role': 'validation',
        'unstable_policy': 'flag',
        'include_special': False,
        'bootstrap': 0,
        'crossfit': 0,
    }
    assert set(expected) == {f.name for f in dataclasses.fields(ValidSpec)}
    for name, value in expected.items():
        assert getattr(s, name) == value, name


def test_woe_spec_defaults_match_plan():
    """WOESpec 的 6 个字段与默认值逐项对齐 §3.3.5 表。"""
    s = WOESpec()
    expected = {
        'method': 'none',
        'strength': 1.0,
        'cap': None,
        'in_search': None,
        'min_bin_count': 0,
        'drop_empty_bins': False,
    }
    assert set(expected) == {f.name for f in dataclasses.fields(WOESpec)}
    for name, value in expected.items():
        assert getattr(s, name) == value, name
    assert s.effective_in_search is False
    assert WOESpec(method='pseudo_count').effective_in_search is True
    assert WOESpec(method='pseudo_count', in_search=False).effective_in_search is False


def test_valid_spec_is_frozen():
    s = ValidSpec()
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.psi_soft = 0.2  # type: ignore[misc]


def test_parse_none_dict_and_identity():
    assert ValidSpec.parse(None) == ValidSpec()
    assert WOESpec.parse(None) == WOESpec()
    s = ValidSpec.parse({'psi_soft': 0.08, 'psi_hard': 0.2,
                         'iv_ratio_min': 0.7, 'valid_role': 'validation'})
    assert s.psi_soft == 0.08 and s.iv_ratio_min == 0.7
    assert ValidSpec.parse(s) is s
    w = WOESpec.parse({'method': 'pseudo_count', 'strength': 2.0})
    assert w.method == 'pseudo_count' and w.strength == 2.0
    assert WOESpec.parse(w) is w


@pytest.mark.parametrize('spec_cls', [ValidSpec, WOESpec])
def test_parse_unknown_field_mentions_field_and_allowed(spec_cls):
    with pytest.raises(ValueError) as exc:
        spec_cls.parse({'not_a_field': 1})
    msg = str(exc.value)
    assert 'not_a_field' in msg
    assert 'allowed' in msg or '允许' in msg


@pytest.mark.parametrize('spec_cls', [ValidSpec, WOESpec])
def test_parse_wrong_container_type_raises(spec_cls):
    with pytest.raises(ValueError, match='需要'):
        spec_cls.parse([1, 2, 3])


@pytest.mark.parametrize('field,value,needle', [
    ('gate_criterion', 'bogus', 'joint_gate'),
    ('psi_mode', 'bogus', 'post_merge'),
    ('psi_threshold', 'bogus', 'fixed'),
    ('valid_role', 'bogus', 'validation'),
    ('unstable_policy', 'bogus', 'flag'),
])
def test_valid_spec_invalid_enum_reports_field_and_allowed(field, value, needle):
    with pytest.raises(ValueError) as exc:
        ValidSpec(**{field: value})
    msg = str(exc.value)
    assert field in msg
    assert needle in msg


def test_woe_spec_invalid_enum_and_types():
    with pytest.raises(ValueError) as exc:
        WOESpec(method='bogus')
    assert 'method' in str(exc.value) and 'pseudo_count' in str(exc.value)
    for kwargs in (
        {'strength': 0.0}, {'strength': 100.1}, {'strength': '1.0'},
        {'cap': 0.0, 'method': 'pseudo_count'},
        {'min_bin_count': -1}, {'drop_empty_bins': 1},
        {'in_search': 'yes'},
    ):
        with pytest.raises(ValueError):
            WOESpec(**kwargs)


def test_woe_spec_cap_only_with_pseudo_count():
    with pytest.raises(ValueError) as exc:
        WOESpec(cap=3.0)
    assert 'cap' in str(exc.value) and 'pseudo_count' in str(exc.value)
    assert WOESpec(method='pseudo_count', cap=3.0).cap == 3.0


def test_valid_spec_range_checks():
    invalid = [
        {'psi_soft': 0.0}, {'psi_soft': 1.0}, {'psi_soft': '0.1'},
        {'psi_hard': 0.0}, {'psi_hard': 1.1},
        {'psi_soft': 0.30, 'psi_hard': 0.20},  # soft > hard
        {'psi_lambda': -0.1}, {'iv_ratio_min': -0.1},
        {'trend_min': -1.1}, {'trend_min': 1.1},
        {'min_bins': 1}, {'max_valid_checks': 0}, {'max_valid_checks': 6},
        {'valid_min_rows': 0}, {'bootstrap': -1}, {'crossfit': -1},
    ]
    for kwargs in invalid:
        with pytest.raises(ValueError):
            ValidSpec(**kwargs)


def test_valid_spec_bool_fields_strict():
    for field in ('enabled', 'psi_include_special', 'include_special'):
        with pytest.raises(ValueError, match=field):
            ValidSpec(**{field: 1})


def test_valid_spec_warns_for_oot_and_min_iv_and_reuse():
    with pytest.warns(UserWarning, match="valid_role='oot'"):
        ValidSpec(valid_role='oot')
    with pytest.warns(UserWarning, match='min_iv'):
        ValidSpec(gate_criterion='min_iv')
    with pytest.warns(UserWarning, match='max_valid_checks'):
        ValidSpec(max_valid_checks=3)


def test_default_valid_spec_emits_no_warning():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        ValidSpec()
        WOESpec()
    assert caught == []


def test_woe_spec_strength_warns_above_10():
    with pytest.warns(UserWarning, match='strength'):
        WOESpec(method='pseudo_count', strength=11.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        WOESpec(method='pseudo_count', strength=10.0)
    assert caught == []


def test_report_columns_and_status_contract():
    assert REPORT_COLUMNS == (
        'variable', 'window', 'status', 'n_train', 'n_valid',
        'n_bins_before', 'n_bins_after', 'iv_train', 'iv_valid',
        'iv_ratio', 'psi', 'trend', 'trend_status', 'valid_checks',
        'action', 'unstable_reason', 'psi_mode', 'psi_soft', 'psi_hard',
        'psi_window', 'merges', 'psi_before', 'psi_after',
    )
    assert VALID_REPORT_STATUSES == (
        'OK', 'COARSENED', 'UNSTABLE', 'NO_VALID', 'SKIPPED')
    assert callable(woebin_valid_report)


# --------------------------------------------------------------------------- #
# P0.3：0.3.1 的 stepwise 三方向结果 oracle（改前证据）
# --------------------------------------------------------------------------- #

def _p03_stepwise_frame():
    """固定的 400 行小表（只用 ``Generator.random`` 流）。"""
    import numpy as np
    import pandas as pd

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


def test_p03_stepwise_031_oracle_three_directions():
    """P0.3：0.3.1 ``stepwise_lr`` 三个 direction 的冻结结果。

    这些值来自 2026-12-14 的 0.3.1 develop（`stepwise_lr(..., cv=2,
    max_num_features=4)`），用于 Phase 4 重构前的等价性对照；Phase 4 改默认
    后应在此显式更新/移入对应测试。
    """
    from syriskmodels.models import stepwise_lr

    frame = _p03_stepwise_frame()
    x = ['f0', 'f1', 'f2', 'f3', 'f4']
    expected = {
        'forward': (0.984446500462604, ['f0', 'f1', 'f2']),
        'backward': (0.984446500462604, ['f0', 'f1', 'f2']),
        'bidirectional': (0.984446500462604, ['f0', 'f1', 'f2']),
    }
    for direction, (best, selected) in expected.items():
        got_best, got_selected = stepwise_lr(
            frame, y='target', x=x, cv=2, direction=direction,
            max_num_features=4)
        assert got_best == best, direction
        assert got_selected == selected, direction


# --------------------------------------------------------------------------- #
# W3 Phase 3 — T1.1–T1.9（valid gate）
# --------------------------------------------------------------------------- #

def _stable_frame(seed=2024, n=4000, n_features=20):
    """20 个强信号、彼此高相关的特征（无漂移随机切分下 20/20 OK）。"""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    x = z[:, None] + 0.4 * rng.normal(size=(n, n_features))
    y = rng.binomial(1, 1 / (1 + np.exp(-1.2 * z))).astype(int)
    return pd.DataFrame(x, columns=[f'x{i}' for i in range(n_features)]).assign(y=y)


def _split_frame(df, seed):
    order = np.random.default_rng(seed).permutation(len(df))
    n_train = int(round(len(df) * 0.75))
    tr = df.iloc[order[:n_train]].reset_index(drop=True)
    va = df.iloc[order[n_train:]].reset_index(drop=True)
    return tr, va


def test_t11_valid_none_equals_default_unchanged():
    """T1.1：valid=None（旧 golden 之外的快速逐位确认）。"""
    df = _stable_frame(n=2000, n_features=3)
    tr, va = _split_frame(df, 1)
    kw = dict(y='y', x=['x0', 'x1', 'x2'], methods=['quantile', 'tree'],
              initial_bins=20, no_cores=1)
    a = woebin(tr, **kw)
    b = woebin(tr, valid=None, valid_spec=None, **kw)
    for c in ['x0', 'x1', 'x2']:
        pd.testing.assert_frame_equal(a[c], b[c])


def test_woebin_signature_appends_valid_after_woe_spec():
    names = list(inspect.signature(woebin).parameters)
    assert names[-4:] == ['woe_spec', 'valid', 'valid_spec', 'kwargs']
    wc = list(inspect.signature(
        __import__('syriskmodels.scorecard.core.base',
                   fromlist=['WOEBin']).WOEBin.__call__).parameters)
    assert wc[-2:] == ['valid_dtm', 'valid_spec']


def test_t12_no_drift_random_split_keeps_all_breaks():
    """T1.2：同分布随机切分 3 个种子，20/20 变量 OK 且 breaks 不变。"""
    df = _stable_frame()
    xs = [f'x{i}' for i in range(20)]
    for seed in (1, 2, 3):
        tr, va = _split_frame(df, seed)
        base = woebin(tr, y='y', x=xs, methods=['quantile', 'tree'],
                      initial_bins=20, no_cores=1)
        gated = woebin(tr, y='y', x=xs, methods=['quantile', 'tree'],
                       initial_bins=20, no_cores=1, valid=va)
        for c in xs:
            assert gated[c]['breaks'].tolist() == base[c]['breaks'].tolist(), c
        rep = woebin_valid_report(tr, va, gated, target='y')
        assert set(rep['status']) == {'OK'}
        assert (rep['valid_checks'] == 1).all()
        assert (rep['n_bins_before'] == rep['n_bins_after']).all()


def test_t13_drift_detected_and_other_variables_unchanged():
    """T1.3：对 x0 的某箱权重 ×3 → x0 COARSENED，其他变量不动。"""
    rng = np.random.default_rng(77)
    n = 5000
    z = rng.normal(size=(n, 5))
    logit = (1.1 * z[:, 0] + 0.9 * z[:, 1] + 0.8 * z[:, 2]
             + 0.7 * z[:, 3] + 0.6 * z[:, 4])
    y = rng.binomial(1, 1 / (1 + np.exp(-logit))).astype(int)
    df = pd.DataFrame(z, columns=[f'x{i}' for i in range(5)]).assign(y=y)
    xs = [f'x{i}' for i in range(5)]
    # 4000 train / 1000 valid，valid ≥ valid_min_rows=500
    order = np.random.default_rng(2).permutation(n)
    tr = df.iloc[order[:4000]].reset_index(drop=True)
    va = df.iloc[order[4000:]].reset_index(drop=True)
    base = woebin(tr, y='y', x=xs, methods=['quantile', 'tree'],
                  initial_bins=20, no_cores=1)
    mapped = woebin_ply(va, base, value='bin')['x0_bin']
    vc = mapped.value_counts()
    lab = vc.index[0]
    w = np.where(mapped == lab, 3.0, 1.0)
    drifted = va.sample(n=len(va), replace=True, weights=w,
                        random_state=7).reset_index(drop=True)
    gated = woebin(tr, y='y', x=xs, methods=['quantile', 'tree'],
                   initial_bins=20, no_cores=1, valid=drifted)
    rep = woebin_valid_report(tr, drifted, gated, target='y').set_index('variable')
    assert rep.loc['x0', 'status'] in {'COARSENED', 'UNSTABLE'}
    assert rep.loc['x0', 'n_bins_after'] < rep.loc['x0', 'n_bins_before']
    for c in xs[1:]:
        assert rep.loc[c, 'status'] == 'OK', c
        assert gated[c]['breaks'].tolist() == base[c]['breaks'].tolist(), c


def test_t14_valid_checks_within_budget():
    """T1.4：valid_checks <= max_valid_checks（默认 2）。"""
    df = _stable_frame(n=2000, n_features=3)
    tr, va = _split_frame(df, 4)
    spec = {'valid_min_rows': 100, 'max_valid_checks': 2}
    rep = woebin_valid_report(
        tr, va,
        woebin(tr, y='y', x=['x0', 'x1', 'x2'], methods=['quantile', 'tree'],
               initial_bins=20, no_cores=1, valid=va, valid_spec=spec),
        target='y')
    assert rep['valid_checks'].max() <= 2
    assert rep['valid_checks'].min() >= 1


def test_t15_merge_selection_never_sees_valid():
    """T1.5：合并选对签名只含训练计数；分箱主链签名不接收 valid。"""
    from syriskmodels.scorecard.core.valid import _select_merge_pair
    sig = inspect.signature(_select_merge_pair)
    assert not any('valid' in p.lower() for p in sig.parameters)
    for fn in (woebin,):
        assert not any('valid' in p.lower() for p in
                       list(inspect.signature(fn).parameters)[:12])
    from syriskmodels.scorecard.core.base import WOEBin, OptimBinMixin
    for fn in (WOEBin.woebin, TreeOptimBin.woebin_with_table,
               OptimBinMixin.initial_count_table):
        assert not any('valid' in p.lower() for p in
                       inspect.signature(fn).parameters)
    # AST：核心搜索链调用里没有 valid 实参
    src = inspect.getsource(TreeOptimBin.woebin_with_table)
    import textwrap
    tree = ast.parse(textwrap.dedent(src))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg:
                    assert 'valid' not in kw.arg.lower(), kw.arg


def test_t16_report_psi_matches_evaluate_psi_and_woebin_psi():
    """T1.6：report.psi == evaluate.psi(p,q) == woebin_psi(first)。"""
    df = _stable_frame(n=4000, n_features=20)
    tr, va = _split_frame(df, 5)
    xs = [f'x{i}' for i in range(20)]
    bins = woebin(tr, y='y', x=xs, methods=['quantile', 'tree'],
                  initial_bins=20, no_cores=1, valid=va)
    rep = woebin_valid_report(tr, va, bins, target='y').set_index('variable')
    wp = woebin_psi(tr, va, bins)
    wp_first = wp.groupby('variable')['psi'].first()
    for c in xs[:5]:
        q = woebin_ply(va, bins, value='bin')[f'{c}_bin'].value_counts()
        q = q.reindex(bins[c]['bin'].astype(str)).fillna(0).to_numpy()
        p = bins[c]['count'].to_numpy(dtype='float64')
        expected = evaluate_psi(p, q)
        assert rep.loc[c, 'psi'] == pytest.approx(expected, rel=0, abs=1e-12)
        assert rep.loc[c, 'psi'] == pytest.approx(wp_first[c], rel=0, abs=1e-12)


def test_t17_valid_gate_is_deterministic():
    """T1.7：同输入 5 次运行 bins 与报告逐位相同。"""
    df = _stable_frame(n=2000, n_features=4)
    tr, va = _split_frame(df, 3)
    xs = [f'x{i}' for i in range(4)]
    reps = []
    out = None
    for _ in range(5):
        out = woebin(tr, y='y', x=xs, methods=['quantile', 'tree'],
                     initial_bins=20, no_cores=1, valid=va,
                     valid_spec={'valid_min_rows': 100})
        reps.append(woebin_valid_report(tr, va, out, target='y'))
    for r in reps[1:]:
        pd.testing.assert_frame_equal(r, reps[0])
    assert out is not None


def test_t18_missing_target_small_valid_oot_warning():
    """T1.8：缺目标列 ValueError；小 valid SKIPPED；role='oot' 告警。"""
    df = _stable_frame(n=2000, n_features=2)
    tr, va = _split_frame(df, 6)
    with pytest.raises(ValueError, match='y'):
        woebin(tr, y='y', x=['x0'], methods=['quantile'], no_cores=1,
               valid=va.drop(columns=['y']))
    with pytest.warns(UserWarning):
        small = woebin(tr, y='y', x=['x0'], methods=['quantile'], no_cores=1,
                       valid=va.head(10), valid_spec={'valid_min_rows': 500})
    sr = woebin_valid_report(tr, va.head(10), small, target='y')
    assert set(sr['status']) == {'SKIPPED'}
    assert (sr['unstable_reason'] == 'valid_min_rows').all()
    with pytest.warns(UserWarning, match='OOT'):
        woebin(tr, y='y', x=['x0'], methods=['quantile'], no_cores=1,
               valid=va, valid_spec={'valid_role': 'oot'})
    # valid=None 时 invalid valid_spec 仍被校验
    with pytest.raises(ValueError):
        woebin(tr, y='y', x=['x0'], methods=['quantile'], no_cores=1,
               valid_spec={'not_a_field': 1})


def test_t19_valid_not_imported_by_kernels():
    """T1.9：分箱内核模块不 import valid（valid 只在 API/gate 层用）。"""
    import syriskmodels.scorecard.core.kernels as kernels
    src = inspect.getsource(kernels)
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert 'valid' not in node.module, node.module
        if isinstance(node, ast.Import):
            for a in node.names:
                assert 'valid' not in a.name


def test_valid_report_fallback_accepts_wide_valid_and_no_valid():
    """复核阻断 1：无 metadata 的 bins + 宽表 valid 可重算；无 valid → NO_VALID。"""
    df = _stable_frame(n=2000, n_features=3)
    tr, va = _split_frame(df, 8)
    xs = ['x0', 'x1', 'x2']
    base = woebin(tr, y='y', x=xs, methods=['quantile', 'tree'],
                  initial_bins=20, no_cores=1)
    rep = woebin_valid_report(tr, va, base, target='y')
    assert len(rep) == 3
    assert list(rep.columns) == list(REPORT_COLUMNS)
    assert list(rep['variable']) == sorted(xs)
    assert rep.attrs['spec'] == ValidSpec()
    novalid = woebin_valid_report(tr, None, base, target='y')
    assert len(novalid) == 3
    assert set(novalid['status']) == {'NO_VALID'}


def test_unstable_policy_status_keeps_valid_report():
    """复核阻断 2：unstable_policy='status' 的 UNSTABLE 报告不能丢。"""
    rng = np.random.default_rng(0)
    n = 3000
    x = rng.normal(size=n)
    y = rng.binomial(1, 1 / (1 + np.exp(-(0.8 * x)))).astype(int)
    df = pd.DataFrame({'x': x, 'y': y})
    tr = df.iloc[:2000].reset_index(drop=True)
    va = df.iloc[2000:].reset_index(drop=True)
    w = np.where((va['x'] >= -0.4115) & (va['x'] < 0.6593), 3.0, 1.0)
    va2 = va.sample(n=800, replace=True, weights=w,
                    random_state=1).reset_index(drop=True)
    spec = {'valid_min_rows': 100, 'psi_mode': 'post_merge',
            'min_bins': 2, 'psi_soft': 0.0001, 'psi_hard': 0.0005}
    with pytest.warns(UserWarning, match='UNSTABLE'):
        out = woebin(tr, y='y', x=['x'], methods=['quantile', 'tree'],
                     initial_bins=20, no_cores=1, valid=va2,
                     valid_spec={**spec, 'unstable_policy': 'status'})
    assert out['x'] == 'UNSTABLE' and isinstance(out['x'], str)
    rep = woebin_valid_report(tr, va2, out, target='y')
    assert len(rep) == 1
    assert rep.iloc[0]['status'] == 'UNSTABLE'
    assert rep.attrs['spec'].unstable_policy == 'status'
    with pytest.warns(UserWarning, match='UNSTABLE'):
        flag = woebin(tr, y='y', x=['x'], methods=['quantile', 'tree'],
                      initial_bins=20, no_cores=1, valid=va2,
                      valid_spec=spec)
    rep_flag = woebin_valid_report(tr, va2, flag, target='y')
    assert rep_flag.iloc[0]['status'] == rep.iloc[0]['status']


def test_gate_failed_after_merges_is_unstable_not_coarsened():
    """复核另 1：降级后仍不满足 gate（iv_ratio 极低）→ UNSTABLE，不是 COARSENED。"""
    rng = np.random.default_rng(0)
    n = 3000
    x = rng.normal(size=n)
    y = rng.binomial(1, 1 / (1 + np.exp(-(0.8 * x)))).astype(int)
    df = pd.DataFrame({'x': x, 'y': y})
    tr = df.iloc[:2000].reset_index(drop=True)
    va = df.iloc[2000:].reset_index(drop=True)
    va['y'] = np.random.default_rng(42).permutation(va['y'].to_numpy())
    with pytest.warns(UserWarning, match='UNSTABLE'):
        out = woebin(tr, y='y', x=['x'], methods=['quantile', 'tree'],
                     initial_bins=20, no_cores=1, valid=va,
                     valid_spec={'valid_min_rows': 100})
    rep = woebin_valid_report(tr, va, out, target='y').iloc[0]
    assert rep['status'] == 'UNSTABLE'
    assert rep['unstable_reason'] == 'gate_failed'
    assert rep['merges'] >= 1


def test_gate_iv_uses_woe_spec_smoothing():
    """复核另 3：gate 的 IV 与 woe_spec 的平滑设置同源。"""
    from syriskmodels.scorecard.core.valid import _state_iv
    from syriskmodels.scorecard.core.woe import compute_woe_iv
    g = np.array([3.0, 1896.0])
    b = np.array([0.0, 101.0])
    sp = [False, False]
    legacy = _state_iv(g, b, sp, False, WOESpec())
    pseudo = _state_iv(g, b, sp, False, WOESpec(method='pseudo_count'))
    expected = compute_woe_iv(g, b, method='pseudo_count').total_iv
    assert pseudo == pytest.approx(expected, rel=0, abs=1e-15)
    assert pseudo != legacy


# --------------------------------------------------------------------------- #
# #29 热修：多变量 valid gate 的 attrs 消费方 + auto psi_soft 可见
# --------------------------------------------------------------------------- #

def _gc_valid_pair(germancredit_df):
    order = np.random.default_rng(2024).permutation(len(germancredit_df))
    tr = germancredit_df.iloc[order[:700]].reset_index(drop=True)
    va = germancredit_df.iloc[order[700:]].reset_index(drop=True)
    return tr, va


def test_valid_gate_multi_variable_attrs_consumers(germancredit_df):
    """多变量 valid gate 后 attrs 相等安全；sc_bins_to_df / woebin_plot 可用。"""
    import matplotlib.pyplot as plt
    from syriskmodels.scorecard import sc_bins_to_df, woebin_breaks, woebin_plot

    tr, va = _gc_valid_pair(germancredit_df)
    xs = ['duration.in.month', 'credit.amount']
    bins = woebin(tr, y='creditability', x=xs, methods=['quantile', 'tree'],
                  initial_bins=20, no_cores=1, valid=va,
                  valid_spec={'valid_min_rows': 100})
    assert all(isinstance(bins[v], pd.DataFrame) for v in xs)
    for v in xs:
        assert isinstance(bins[v].attrs['valid_report'], list)
        assert isinstance(bins[v].attrs['valid_spec'], dict)
        assert 'psi_soft_effective' in bins[v].attrs
    # 直接 pd.concat 不再因 DataFrame attrs 触发 Truth value ambiguous
    concat = pd.concat([bins[v] for v in xs], ignore_index=True)
    assert len(concat) == sum(len(bins[v]) for v in xs)

    woe_df, iv_df = sc_bins_to_df(bins)
    assert set(woe_df['variable']) == set(xs)
    assert not iv_df.empty
    figs = woebin_plot(bins)
    assert set(figs) == set(xs)
    plt.close('all')
    # 其它公开消费者仍正常
    assert woebin_ply(va, bins, value='woe', no_cores=1).notna().all().all()
    assert not woebin_psi(tr, va, bins).empty
    brk, spc = woebin_breaks(bins)
    assert set(brk) == set(xs) and set(spc) <= set(xs)
    assert woebin_valid_report(tr, va, bins, target='creditability').shape[0] == len(xs)


def test_auto_psi_threshold_effective_visible_in_report_and_attrs():
    """#29：auto 生效阈值可在 report.attrs / bins attrs / psi_soft 列读到。"""
    rng = np.random.default_rng(0)
    n = 3000
    x = rng.normal(size=n)
    y = rng.binomial(1, 1 / (1 + np.exp(-(0.8 * x)))).astype(int)
    df = pd.DataFrame({'x': x, 'y': y})
    tr = df.iloc[:2000].reset_index(drop=True)
    va = df.iloc[2000:].reset_index(drop=True)
    bins = woebin(tr, y='y', x=['x'], methods=['quantile', 'tree'],
                  initial_bins=20, no_cores=1, valid=va,
                  valid_spec={'valid_min_rows': 100,
                              'psi_threshold': 'auto'})
    rep = woebin_valid_report(tr, va, bins, target='y')
    assert list(rep.columns) == list(REPORT_COLUMNS) and len(rep.columns) == 23
    eff = float(rep.attrs['psi_soft_effective']['x'])
    assert eff == pytest.approx(float(bins['x'].attrs['psi_soft_effective']))
    assert rep.iloc[0]['psi_soft'] == pytest.approx(eff)
    # auto 在小样本上比固定 0.10 更严格；最终 psi 在阈值内、之前超出
    assert 0 < eff < 0.10
    assert rep.iloc[0]['psi_after'] <= eff + 1e-12
    assert rep.iloc[0]['psi_before'] > eff
    # spec 里的配置值仍保留 0.10（不篡改配置）
    assert rep.attrs['spec'].psi_soft == 0.10
    assert rep.attrs['spec'].psi_threshold == 'auto'
