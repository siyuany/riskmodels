# -*- encoding: utf-8 -*-
"""Task 5: RiskRuleMiner core (lift, Fisher/BH/Wilson and basic gates)."""
from __future__ import annotations

import inspect
import math

import numpy as np
import pandas as pd
import pytest

import syriskmodels.rule_learning as rl
from syriskmodels.rule_learning import Rule, RiskRuleMiner
from syriskmodels.rule_learning.stats import bh_fdr, fisher_one_sided, wilson_interval


def _make_df():
    rng = np.random.default_rng(0)
    n = 600
    month = np.repeat(
        ['2025-01', '2025-02', '2025-03', '2025-04', '2025-05', '2025-06'], 100
    )
    age = rng.integers(18, 46, n)
    purpose = rng.choice(['car', 'home', 'other'], n, p=[.3, .4, .3])
    high = (age <= 30) & (purpose == 'car')
    low = (age > 30) & (purpose == 'home')
    bad = rng.binomial(1, np.where(high, 0.75, np.where(low, 0.02, 0.35)))
    return pd.DataFrame({
        'month': month, 'age': age, 'purpose': purpose, 'bad': bad,
    })


def _miner(**kw):
    kw.setdefault('target', 'bad')
    kw.setdefault('time_col', 'month')
    # Task 6 stability gate is on by default (min_window_count=30); this
    # 600-row fixture has fewer hits per window, so use a 5-hit window floor
    # to keep the Task 5 gate tests focused on their own thresholds.
    kw.setdefault('min_window_count', 5)
    return RiskRuleMiner(**kw)


def _base():
    return _miner(direction='both').fit(_make_df())


def test_risk_rule_miner_exports_and_signature_defaults():
    assert rl.RiskRuleMiner is RiskRuleMiner
    from syriskmodels.rule_learning import RiskRuleMiner as imported
    assert imported is RiskRuleMiner
    params = inspect.signature(RiskRuleMiner).parameters
    assert list(params) == [
        'target', 'time_col', 'direction', 'lift_high', 'lift_low',
        'algorithm', 'window', 'feature_cols', 'validation_windows',
        'min_support', 'min_rule_count', 'min_class_count',
        'min_window_count', 'min_windows', 'min_window_pass_ratio',
        'alpha', 'ci_level', 'max_rules_per_direction', 'learner_params',
    ]
    assert params['direction'].default == 'both'
    assert params['lift_high'].default == 2.0
    assert params['lift_low'].default == 0.5
    assert params['algorithm'].default == 'ripper'
    assert params['window'].default == 'M'
    assert params['feature_cols'].default is None
    assert params['validation_windows'].default is None
    assert params['min_support'].default == 0.005
    assert params['min_rule_count'].default == 30
    assert params['min_class_count'].default == 10
    assert params['min_window_count'].default == 30
    assert params['min_windows'].default == 3
    assert params['min_window_pass_ratio'].default == 2 / 3
    assert params['alpha'].default == 0.05
    assert params['ci_level'].default == 0.95
    assert params['max_rules_per_direction'].default is None
    assert params['learner_params'].default is None


def test_high_direction_selects_high_lift_rules_and_has_required_columns():
    df = _make_df()
    m = _miner(direction='high')
    assert m.fit(df) is m
    assert m.rules_.shape[0] == 1
    assert set(m.rules_['direction']) == {'high'}
    assert (m.rules_['lift'] >= 2.0).all()
    assert m.feature_cols_ == ('age', 'purpose')
    required = {
        'direction', 'rule_id', 'rule', 'conditions', 'n', 'support',
        'bad', 'good', 'bad_rate', 'lift', 'p_value', 'q_value',
        'ci_low', 'ci_high', 'is_significant', 'n_windows',
        'n_pass_windows', 'n_reverse_windows', 'is_stable',
        'stability_note', 'passed',
    }
    assert required <= set(m.rules_.columns)
    assert set(m.candidate_metrics_.columns) == required | {'drop_reason'}
    assert m.candidate_metrics_['p_value'].notna().all()
    assert m.candidate_metrics_['q_value'].notna().all()
    assert m.candidate_metrics_['is_significant'].all()
    assert m.rules_['passed'].all()
    assert not m.window_metrics_.empty
    assert list(m.window_metrics_.columns) == [
        'rule_id', 'direction', 'window', 'n', 'bad', 'good', 'bad_rate',
        'lift', 'eligible', 'threshold_pass', 'reverse_window',
    ]
    assert set(m.window_metrics_['window']) == {
        '2025-01', '2025-02', '2025-03', '2025-04', '2025-05', '2025-06'}
    assert (m.rules_['n_windows'] == 6).all()
    assert m.validation_metrics_ is None


def test_low_direction_selects_low_lift_rules():
    df = _make_df()
    m = _miner(direction='low').fit(df)
    assert m.rules_.shape[0] == 3
    assert set(m.rules_['direction']) == {'low'}
    assert (m.rules_['lift'] <= 0.5).all()
    assert len(m.candidate_metrics_) == 5
    assert (m.candidate_metrics_['direction'] == 'low').all()


def test_both_directions_order_high_first_then_low_and_sorted_lift():
    m = _base()
    assert len(m.rules_) == 4
    assert m.rules_['direction'].tolist() == ['high', 'low', 'low', 'low']
    assert m.rules_.loc[0, 'lift'] >= 2.0
    high = m.rules_.query("direction == 'high'")
    low = m.rules_.query("direction == 'low'")
    assert high['lift'].is_monotonic_decreasing
    assert low['lift'].is_monotonic_increasing
    assert len(m.candidate_metrics_) == 6
    reasons = m.candidate_metrics_.loc[
        m.candidate_metrics_['drop_reason'] == 'lift', 'direction'
    ].tolist()
    assert reasons and set(reasons) == {'low'}


def test_basic_metrics_p_bh_wilson_recompute_from_candidate_table():
    df = _make_df()
    m = _base()
    N = len(df)
    bad_total = int(df['bad'].sum())
    overall = bad_total / N
    assert math.isclose(m.candidate_metrics_.loc[0, 'support'], 80 / N)
    for _, row in m.candidate_metrics_.iterrows():
        assert row['n'] == row['bad'] + row['good']
        assert row['bad_rate'] == pytest.approx(row['bad'] / row['n'])
        assert row['lift'] == pytest.approx(row['bad_rate'] / overall)
        p = fisher_one_sided(
            int(row['bad']), int(row['good']),
            bad_total - int(row['bad']), (N - bad_total) - int(row['good']),
            row['direction'],
        )
        assert row['p_value'] == pytest.approx(p)
        lo, hi = wilson_interval(int(row['bad']), int(row['n']), 0.95)
        assert row['ci_low'] == pytest.approx(lo)
        assert row['ci_high'] == pytest.approx(hi)
        assert bool(row['is_significant']) == bool(row['q_value'] <= 0.05)

    q = bh_fdr(m.candidate_metrics_['p_value'].to_numpy(dtype=float))
    assert np.allclose(m.candidate_metrics_['q_value'].to_numpy(dtype=float), q)
    # BH's family is all six candidates (one high + five low), before gating.
    assert len(m.candidate_metrics_) == 6


def test_lift_thresholds_include_equality_on_both_directions():
    df = _make_df()
    base = _base()
    high = base.rules_.query("direction == 'high'").iloc[0]
    low = base.rules_.query("direction == 'low'").iloc[0]

    at_high = _miner(direction='both', lift_high=float(high['lift'])).fit(df)
    assert len(at_high.rules_.query("direction == 'high'")) == 1
    above_high = _miner(direction='both', lift_high=float(high['lift']) + 1e-12).fit(df)
    assert above_high.rules_.query("direction == 'high'").empty
    assert 'lift' in above_high.candidate_metrics_.query(
        "direction == 'high'").iloc[0]['drop_reason']

    at_low = _miner(direction='both', lift_low=float(low['lift'])).fit(df)
    assert len(at_low.rules_.query("direction == 'low'")) >= 1
    below_low = _miner(direction='both', lift_low=float(low['lift']) - 1e-12).fit(df)
    assert below_low.rules_.query("direction == 'low'").empty


def test_min_class_count_gate_and_boundary():
    df = _make_df()
    base = _base()
    high = base.rules_.query("direction == 'high'").iloc[0]
    bb = int(high['bad'])
    at_boundary = _miner(direction='both', min_class_count=bb).fit(df)
    assert len(at_boundary.rules_.query("direction == 'high'")) == 1
    over = _miner(direction='both', min_class_count=bb + 1).fit(df)
    row = over.candidate_metrics_.query("direction == 'high'").iloc[0]
    assert row['drop_reason'] == 'min_class_count'
    assert over.rules_.query("direction == 'high'").empty


def test_min_sample_rule_count_and_support_ceiling_boundaries():
    df = _make_df()
    base = _base()
    n_high = int(base.rules_.query("direction == 'high'").iloc[0]['n'])
    at_count = _miner(direction='both', min_rule_count=n_high).fit(df)
    assert len(at_count.rules_.query("direction == 'high'")) == 1
    over_count = _miner(direction='both', min_rule_count=n_high + 1).fit(df)
    assert over_count.candidate_metrics_.query(
        "direction == 'high'").iloc[0]['drop_reason'] == 'min_sample'

    # N=600: min_support=.133 -> ceil(79.8)=80 (keep); .134 -> ceil(80.4)=81 (drop).
    keep = _miner(
        direction='both', min_rule_count=1, min_support=0.133
    ).fit(df)
    assert len(keep.rules_.query("direction == 'high'")) == 1
    drop = _miner(
        direction='both', min_rule_count=1, min_support=0.134
    ).fit(df)
    assert drop.candidate_metrics_.query(
        "direction == 'high'").iloc[0]['drop_reason'] == 'min_sample'


def test_alpha_gate_marks_candidates_not_significant():
    df = _make_df()
    m = _miner(direction='both', alpha=1e-100).fit(df)
    assert m.rules_.empty
    assert (m.candidate_metrics_['is_significant'] == False).all()  # noqa: E712
    assert set(m.candidate_metrics_['drop_reason']).issuperset({'not_significant'})
    assert (m.candidate_metrics_['q_value'].notna()).all()


def test_overall_bad_rate_zero_or_one_raises():
    df = _make_df()
    for value in (0, 1):
        bad_df = df.assign(bad=value)
        with pytest.raises(ValueError, match='overall bad rate'):
            _miner().fit(bad_df)


def test_target_must_be_binary_and_time_must_parse():
    df = _make_df()
    with pytest.raises(ValueError):
        _miner().fit(df.assign(bad=df['bad'].map({0: '0', 1: '1'})))
    with pytest.raises(ValueError, match='time_col'):
        bad_time = df.copy()
        bad_time.loc[0, 'month'] = 'not-a-date'
        _miner().fit(bad_time)


def test_feature_cols_validation_and_exclusion():
    df = _make_df()
    with pytest.raises(ValueError):
        _miner(feature_cols=['age', 'bad']).fit(df)
    with pytest.raises(ValueError):
        _miner(feature_cols=['age', 'month']).fit(df)
    with pytest.raises(ValueError):
        _miner(feature_cols=['age', 'does_not_exist']).fit(df)
    m = _miner(direction='high', feature_cols=['age']).fit(df)
    assert m.feature_cols_ == ('age',)
    assert 'purpose' not in m.feature_cols_


def test_algorithm_irep_can_run():
    df = _make_df()
    m = _miner(direction='both', algorithm='irep').fit(df)
    assert len(m.rules_) >= 1
    assert set(m.rules_['direction']) <= {'high', 'low'}
    assert (m.rules_['lift'] >= 2.0).all() | (m.rules_['lift'] <= 0.5).all()
    assert set(m.rules_['direction']) == {'high'}


def test_max_rules_per_direction_caps_each_direction_and_preserves_q():
    df = _make_df()
    full = _base()
    capped = _miner(direction='both', max_rules_per_direction=1).fit(df)
    assert len(capped.rules_) == 2
    assert capped.rules_['direction'].tolist() == ['high', 'low']
    assert len(full.candidate_metrics_) == len(capped.candidate_metrics_) == 6
    full_q = full.candidate_metrics_.sort_values('rule_id')['q_value'].to_numpy()
    capped_q = capped.candidate_metrics_.sort_values('rule_id')['q_value'].to_numpy()
    assert np.array_equal(full_q, capped_q)
    # Truncation keeps the top-lift rule per direction, not a global top K.
    assert capped.rules_.iloc[0]['rule_id'] == full.rules_.iloc[0]['rule_id']
    assert capped.rules_.iloc[1]['rule_id'] == full.rules_.query(
        "direction == 'low'").iloc[0]['rule_id']
    assert len(capped.rules_) == len(capped.rules_.query("direction == 'high'")) + len(
        capped.rules_.query("direction == 'low'"))


def test_get_rule_and_rule_conditions_and_no_input_mutation():
    df = _make_df()
    before = df.copy(deep=True)
    m = _base()
    pd.testing.assert_frame_equal(df, before)
    r0 = m.get_rule(0)
    assert isinstance(r0, Rule)
    assert r0.matches(df[['age', 'purpose']]).sum() == int(m.rules_.iloc[0]['n'])
    assert m.rules_.iloc[0]['conditions'] == r0.conditions
    assert len(m.rules_.iloc[0]['rule']) > 0
    assert ' AND ' in m.rules_.iloc[0]['rule']


def test_invalid_direction_algorithm_and_learner_params_are_used():
    with pytest.raises(ValueError):
        _miner(direction='sideways')
    with pytest.raises(ValueError):
        _miner(algorithm='unknown')
    df = _make_df()
    # learner_params is forwarded (and not mutated by fit).
    p = {'random_state': 3}
    p_before = dict(p)
    m = _miner(direction='both', learner_params=p).fit(df)
    assert p == p_before
    assert len(m.rules_) >= 1


# --------------------------------------------------------------------------- #
# Task 6: time-window stability and future validation windows
# --------------------------------------------------------------------------- #

_STABLE_SPECS = [
    ('2025-01', 12, 20), ('2025-02', 12, 20),
    ('2025-03', 12, 20), ('2025-04', 9, 50),
]
_REVERSE_SPECS = [
    ('2025-01', 10, 10), ('2025-02', 10, 10),
    ('2025-03', 10, 10), ('2025-04', 5, 50),
]


def _window_df(specs, n_per=100, n_hit=20):
    """Each window has n_hit target hits and a controlled window bad total."""
    rows = []
    for month, hit_bad, total_bad in specs:
        segment = np.array(['target'] * n_hit + ['other'] * (n_per - n_hit),
                           dtype=object)
        bad = np.zeros(n_per, dtype=int)
        bad[:hit_bad] = 1
        other_bad = total_bad - hit_bad
        if not 0 <= other_bad <= n_per - n_hit:
            raise AssertionError((month, hit_bad, total_bad))
        bad[n_hit:n_hit + other_bad] = 1
        rows.append(pd.DataFrame({
            'month': month, 'segment': segment, 'bad': bad,
        }))
    return pd.concat(rows, ignore_index=True)


def _window_miner(**kw):
    kw.setdefault('target', 'bad')
    kw.setdefault('time_col', 'month')
    kw.setdefault('direction', 'high')
    kw.setdefault('feature_cols', ['segment'])
    kw.setdefault('min_window_count', 10)
    return RiskRuleMiner(**kw)


def _target_candidate(m):
    return m.candidate_metrics_.loc[
        m.candidate_metrics_['rule'].str.contains('target', regex=False)
    ]


def test_window_stability_three_pass_one_nonpass_is_stable():
    df = _window_df(_STABLE_SPECS)
    m = _window_miner().fit(df)
    assert len(m.rules_) == 1
    row = m.rules_.iloc[0]
    assert row['rule'] == 'segment == "target"'
    assert int(row['n_windows']) == 4
    assert int(row['n_pass_windows']) == 3
    assert int(row['n_reverse_windows']) == 0
    assert bool(row['is_stable']) is True
    assert row['stability_note'] == ''

    w = m.window_metrics_.sort_values('window').reset_index(drop=True)
    assert w['window'].tolist() == [
        '2025-01', '2025-02', '2025-03', '2025-04']
    assert w['eligible'].all()
    np.testing.assert_allclose(w['lift'].to_numpy(),
                               [3.0, 3.0, 3.0, 0.9], rtol=0, atol=1e-12)
    assert w['threshold_pass'].tolist() == [True, True, True, False]
    assert w['reverse_window'].tolist() == [False, False, False, False]


def test_window_reverse_window_blocks_stability_with_reason():
    df = _window_df(_REVERSE_SPECS)
    m = _window_miner().fit(df)
    assert m.rules_.empty
    cand = _target_candidate(m)
    assert len(cand) == 1
    row = cand.iloc[0]
    assert int(row['n_windows']) == 4
    assert int(row['n_pass_windows']) == 3
    assert int(row['n_reverse_windows']) == 1
    assert bool(row['is_stable']) is False
    assert row['drop_reason'] == 'not_stable'
    assert 'reverse' in row['stability_note']
    w = m.window_metrics_.sort_values('window')
    np.testing.assert_allclose(w['lift'].to_numpy(),
                               [5.0, 5.0, 5.0, 0.5], rtol=0, atol=1e-12)
    assert w['threshold_pass'].tolist() == [True, True, True, False]
    assert w['reverse_window'].tolist() == [False, False, False, True]


def test_window_fewer_than_min_windows_is_unstable_with_note():
    df = _window_df(_STABLE_SPECS[:2])
    m = _window_miner().fit(df)
    assert m.rules_.empty
    cand = _target_candidate(m)
    assert len(cand) == 1
    row = cand.iloc[0]
    assert int(row['n_windows']) == 2
    assert int(row['n_pass_windows']) == 2
    assert bool(row['is_stable']) is False
    assert row['drop_reason'] == 'not_stable'
    assert 'eligible windows 2 < min_windows 3' in row['stability_note']


def test_window_degenerate_base_is_ineligible_nan_and_not_counted():
    df = _window_df(_STABLE_SPECS)
    df.loc[df['month'] == '2025-02', 'bad'] = 1  # window base = 1
    df.loc[df['month'] == '2025-04', 'bad'] = 0  # window base = 0
    m = _window_miner().fit(df)
    target = _target_candidate(m)
    assert len(target) == 1
    rid = int(target.iloc[0]['rule_id'])
    assert int(target.iloc[0]['n_windows']) == 2  # only Jan/Mar eligible
    w = m.window_metrics_.loc[m.window_metrics_['rule_id'] == rid].set_index('window')
    assert w.loc['2025-02', 'eligible'] == False  # noqa: E712
    assert w.loc['2025-04', 'eligible'] == False  # noqa: E712
    assert np.isnan(w.loc['2025-02', 'lift'])
    assert np.isnan(w.loc['2025-04', 'lift'])
    for month in ('2025-02', '2025-04'):
        assert w.loc[month, 'threshold_pass'] == False  # noqa: E712
        assert w.loc[month, 'reverse_window'] == False  # noqa: E712
    assert w.loc['2025-01', 'eligible'] and w.loc['2025-03', 'eligible']


def test_window_quarter_periods_are_supported():
    quarter_months = [
        ('2025-01', 12, 20), ('2025-04', 12, 20),
        ('2025-07', 12, 20), ('2025-10', 9, 50),
    ]
    df = _window_df(quarter_months)
    m = _window_miner(window='Q').fit(df)
    assert len(m.rules_) == 1
    assert set(m.window_metrics_['window']) == {
        '2025Q1', '2025Q2', '2025Q3', '2025Q4'}
    assert bool(m.rules_.iloc[0]['is_stable']) is True
    assert int(m.rules_.iloc[0]['n_windows']) == 4


def test_window_low_direction_uses_inverse_thresholds():
    df = _window_df([
        ('2025-01', 0, 50), ('2025-02', 0, 50),
        ('2025-03', 0, 50), ('2025-04', 16, 20),
    ])
    m = _window_miner(direction='low').fit(df)
    assert m.rules_.empty
    cand = _target_candidate(m).iloc[0]
    assert int(cand['n_windows']) == 4
    assert int(cand['n_pass_windows']) == 3
    assert int(cand['n_reverse_windows']) == 1
    assert cand['drop_reason'] == 'not_stable'
    w = m.window_metrics_.sort_values('window')
    assert w['threshold_pass'].tolist() == [True, True, True, False]
    assert w['reverse_window'].tolist() == [False, False, False, True]
    np.testing.assert_allclose(w['lift'].to_numpy(),
                               [0.0, 0.0, 0.0, 4.0], rtol=0, atol=1e-12)


def test_validation_windows_are_future_and_excluded_from_learning():
    train = _window_df(_STABLE_SPECS)
    val = _window_df([('2025-05', 15, 60)])
    combined = pd.concat([train, val], ignore_index=True)
    plain = _window_miner().fit(train)
    with_val = _window_miner(validation_windows=['2025-05']).fit(combined)

    # Validation rows must not affect candidates, q-values, windows or rules.
    pd.testing.assert_frame_equal(plain.candidate_metrics_,
                                  with_val.candidate_metrics_)
    pd.testing.assert_frame_equal(plain.window_metrics_,
                                  with_val.window_metrics_)
    pd.testing.assert_frame_equal(plain.rules_, with_val.rules_)

    assert list(with_val.validation_metrics_.columns) == [
        'rule_id', 'val_n', 'val_bad', 'val_bad_rate', 'val_lift',
        'val_p_value', 'val_usable', 'val_note',
    ]
    assert len(with_val.validation_metrics_) == len(with_val.rules_) == 1
    v = with_val.validation_metrics_.iloc[0]
    assert v['rule_id'] == with_val.rules_.iloc[0]['rule_id']
    assert int(v['val_n']) == 20
    assert int(v['val_bad']) == 15
    assert v['val_bad_rate'] == pytest.approx(15 / 20)
    assert v['val_lift'] == pytest.approx((15 / 20) / (60 / 100))
    assert v['val_p_value'] == pytest.approx(
        fisher_one_sided(15, 5, 60 - 15, 40 - 5, 'high'))
    assert bool(v['val_usable']) is True
    assert v['val_note'] == 'ok'


def test_validation_windows_validation_errors():
    train = _window_df(_STABLE_SPECS)
    with pytest.raises(ValueError, match='not found'):
        _window_miner(validation_windows=['2025-05']).fit(train)
    with pytest.raises(ValueError, match='strictly later'):
        _window_miner(validation_windows=['2025-03']).fit(train)
    with pytest.raises(ValueError, match='no learning'):
        _window_miner(validation_windows=[
            '2025-01', '2025-02', '2025-03', '2025-04',
        ]).fit(train)
    with pytest.raises(ValueError, match='not be empty'):
        _window_miner(validation_windows=[]).fit(train)

    # The last observed month itself is a legal (strictly later) validation.
    ok = _window_miner(validation_windows=['2025-04']).fit(train)
    assert ok.validation_metrics_ is not None
    assert len(ok.rules_) == 1


def test_validation_degenerate_base_and_small_hits_are_unusable_not_dropped():
    train = _window_df(_STABLE_SPECS)
    val_base = _window_df([('2025-05', 10, 30)])
    for value in (0, 1):
        val = val_base.copy()
        val['bad'] = value
        df = pd.concat([train, val], ignore_index=True)
        m = _window_miner(validation_windows=['2025-05']).fit(df)
        assert len(m.rules_) == 1
        assert len(m.validation_metrics_) == 1
        v = m.validation_metrics_.iloc[0]
        assert bool(v['val_usable']) is False
        assert np.isnan(v['val_lift'])
        assert 'degenerate_base' in v['val_note']

    # Validation base is usable here, but only 5 hits have the high class
    # (< min_class_count=10): keep the row, mark lift unusable/NaN.
    val_small = _window_df([('2025-05', 5, 30)])
    df = pd.concat([train, val_small], ignore_index=True)
    m = _window_miner(validation_windows=['2025-05']).fit(df)
    assert len(m.rules_) == 1 and len(m.validation_metrics_) == 1
    v = m.validation_metrics_.iloc[0]
    assert int(v['val_n']) == 20 and int(v['val_bad']) == 5
    assert bool(v['val_usable']) is False
    assert np.isnan(v['val_lift'])
    assert v['val_note'] == 'min_class_count'
