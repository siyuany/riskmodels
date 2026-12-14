# -*- encoding: utf-8 -*-
"""W3 方法学 Phase 1：ValidSpec / WOESpec 的字段、默认值与解析校验。

对应 ``docs/plans/w3-methodology.md`` §3.1.4、§3.2.4、§3.3.5 与 P1.2。
本文件只验证配置对象，不调用/不实现 gate。
"""
import dataclasses
import warnings

import pytest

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


def test_report_skeleton_and_column_contract():
    # 签名/列定义已冻结；Phase 1 只有骨架，不实现 gate。
    assert REPORT_COLUMNS == (
        'variable', 'window', 'status', 'n_train', 'n_valid',
        'n_bins_before', 'n_bins_after', 'iv_train', 'iv_valid',
        'iv_ratio', 'psi', 'trend', 'trend_status', 'valid_checks',
        'action', 'unstable_reason',
    )
    assert VALID_REPORT_STATUSES == (
        'OK', 'COARSENED', 'UNSTABLE', 'NO_VALID', 'SKIPPED')
    assert callable(woebin_valid_report)
    with pytest.raises(NotImplementedError, match='Phase 1'):
        woebin_valid_report(None, None, {})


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
