# -*- encoding: utf-8 -*-
"""示例 07：IREP / RIPPER 规则学习与 RiskRuleMiner 风险规则筛选。

覆盖：IREPLearner、RIPPERLearner 各一次；RiskRuleMiner 的 high/low 方向、
time_col 按月分窗（window='M'）、风险 lift、单侧 Fisher p、BH-FDR q、Wilson CI、
时间窗稳定性，以及 future-only validation_windows。
运行（仓库根目录）：PYTHONPATH=src ~/.venvs/jep/bin/python docs/w3/examples/07_rule_learning.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from syriskmodels.rule_learning import (
    IREPLearner, RIPPERLearner, RiskRuleMiner, Rule,
)


def _train_irep_and_ripper() -> None:
    # IREPLearner：学 y = (x <= 2)，噪声列不应被选入规则。
    X_i = pd.DataFrame({'x': np.arange(10), 'noise': [0, 1] * 5})
    y_i = pd.Series((np.arange(10) <= 2).astype(int))
    irep = IREPLearner(random_state=7).fit(X_i, y_i)
    assert irep.predict(X_i).tolist() == y_i.tolist()
    assert len(irep.rules_) == 1
    irep_acc = (irep.predict(X_i) == y_i.to_numpy()).mean()
    print('IREPLearner :', str(irep.rules_[0]), '| train_acc =', f'{irep_acc:.2f}')

    # RIPPERLearner：学两条件 AND 规则 (x <= 5) AND (cat == 'a')。
    X_r = pd.DataFrame({'x': np.arange(20), 'cat': ['a', 'b'] * 10})
    y_r = pd.Series(np.where((X_r['x'] <= 5) & (X_r['cat'] == 'a'), 1, 0))
    ripper = RIPPERLearner(random_state=3).fit(X_r, y_r)
    assert ripper.predict(X_r).tolist() == y_r.tolist()
    assert len(ripper.rules_) == 1
    ripper_acc = (ripper.predict(X_r) == y_r.to_numpy()).mean()
    print('RIPPERLearner:', str(ripper.rules_[0]), '| train_acc =', f'{ripper_acc:.2f}')


def _window_block(month: str, hit_bad: int, total_bad: int,
                  n_rows: int = 200, n_hit: int = 40) -> pd.DataFrame:
    """Build one month: 40 'target' rows + 160 'other' rows, exact bad counts."""
    segment = np.array(['target'] * n_hit + ['other'] * (n_rows - n_hit), dtype=object)
    bad = np.zeros(n_rows, dtype=int)
    bad[:hit_bad] = 1
    other_bad = total_bad - hit_bad
    bad[n_hit:n_hit + other_bad] = 1
    return pd.DataFrame({'month': month, 'segment': segment, 'bad': bad})


def _window_data() -> pd.DataFrame:
    """4 learning windows (Jan-Apr) + 1 future validation window (May).

    Each month: 200 rows, overall bad rate 20%.  'target' has 70% bad in
    Jan-Mar, 37.5% in Apr (non-pass but no reverse), and in validation (May) 70%.
    """
    train = [_window_block(m, hit_bad, 40) for m, hit_bad in (
        ('2025-01', 28), ('2025-02', 28), ('2025-03', 28), ('2025-04', 15),
    )]
    val = [_window_block('2025-05', 28, 40)]
    return pd.concat(train + val, ignore_index=True)


def _print_miner_result() -> None:
    df = _window_data()
    miner = RiskRuleMiner(
        target='bad', time_col='month', direction='both',
        feature_cols=['segment'], window='M',
        validation_windows=['2025-05'],
    ).fit(df)

    assert len(miner.rules_) == 2
    assert miner.rules_['direction'].tolist() == ['high', 'low']
    high = miner.rules_.query("direction == 'high'").iloc[0]
    low = miner.rules_.query("direction == 'low'").iloc[0]
    assert high['lift'] >= 2.0 and low['lift'] <= 0.5
    assert (miner.rules_['n_windows'] == 4).all()
    assert (miner.rules_['n_pass_windows'] == 3).all()
    assert (miner.rules_['n_reverse_windows'] == 0).all()
    assert miner.rules_['is_stable'].all()
    assert set(miner.window_metrics_['window']) == {
        '2025-01', '2025-02', '2025-03', '2025-04',
    }
    assert len(miner.window_metrics_) == 8  # 2 rules x 4 learning windows
    assert len(miner.validation_metrics_) == 2
    assert miner.validation_metrics_['val_usable'].all()
    assert isinstance(miner.get_rule(0), Rule)
    assert 'segment' in str(miner.get_rule(0))

    print('\nRiskRuleMiner (direction=both, window=M, validation=2025-05):')
    print('candidate pool =', len(miner.candidate_metrics_),
          '| final rules =', len(miner.rules_),
          '| dropped reasons =',
          miner.candidate_metrics_['drop_reason'].fillna('-').value_counts().to_dict())

    cols = ['direction', 'rule', 'n', 'lift', 'p_value', 'q_value',
            'ci_low', 'ci_high', 'n_windows', 'n_pass_windows',
            'n_reverse_windows', 'is_stable']
    print('\nrules_（经过全部门槛并排序）:')
    print(miner.rules_[cols].to_string(index=False, float_format=lambda v: f'{v:.4g}'))

    print('\nwindow_metrics_（每规则逐月，含未达标窗）:')
    wcols = ['direction', 'window', 'n', 'lift', 'eligible',
             'threshold_pass', 'reverse_window']
    print(miner.window_metrics_[wcols].to_string(index=False, float_format=lambda v: f'{v:.4g}'))

    print('\nvalidation_metrics_（只对最终 rules_；不参与候选/阈值/稳定性筛选）:')
    print(miner.validation_metrics_.to_string(index=False, float_format=lambda v: f'{v:.4g}'))
    print('OK: IREP + RIPPER + RiskRuleMiner（high/low、分窗、lift、p/q、CI、稳定性、validation）')


if __name__ == '__main__':
    _train_irep_and_ripper()
    _print_miner_result()
