#!/usr/bin/env python
# -*- encoding: utf-8 -*-
"""示例 03：stepwise_lr 的 auc_paired 目标与 beam search（真实数据 germancredit）。

运行（仓库根）：
    PYTHONPATH=src ~/.venvs/jep/bin/python docs/w3/examples/03_stepwise_auc_paired.py

说明：objective='legacy' / search='greedy' / beam_width=1 仍是默认；
本示例显式打开 objective='auc_paired'。新目标下 best_metrics 是 CV 平均 AUC。
"""
from syriskmodels.datasets import load_germancredit
from syriskmodels.models import stepwise_lr
from syriskmodels.scorecard import woebin, woebin_ply

FEATURES = [
    'duration.in.month', 'credit.amount', 'age.in.years',
    'installment.rate.in.percentage.of.disposable.income',
    'number.of.existing.credits.at.this.bank',
    'number.of.people.being.liable.to.provide.maintenance.for',
]


def main() -> None:
    df = load_germancredit()
    bins = woebin(df, y='creditability', x=FEATURES, no_cores=1)
    X = woebin_ply(df[FEATURES], bins, no_cores=1)
    X['creditability'] = df['creditability'].to_numpy()
    cols = [c + '_woe' for c in FEATURES]

    # greedy + 配对检验 + return_trace
    best, selected, trace = stepwise_lr(
        X, y='creditability', x=cols, cv=3,
        objective='auc_paired', n_repeats=1, alpha=0.05, min_delta=0.001,
        max_num_features=3, search='greedy', random_state=0, return_trace=True,
    )
    print('auc_paired (greedy) best Vbar =', round(best, 4))
    print('selected =', selected)
    print('trace columns =', list(trace.columns))
    print(trace[['step', 'action', 'n_features', 'mean_auc', 'p_adjusted',
                 'accepted', 'reason']].head(4).to_string(index=False))
    assert len(trace.columns) == 16
    assert len(selected) >= 1 and selected == ['duration.in.month_woe']

    # beam_width=2：同一个 auc_paired 目标，按宽度做逐层搜索
    best_b, selected_b, trace_b = stepwise_lr(
        X, y='creditability', x=cols, cv=3,
        objective='auc_paired', n_repeats=1, max_num_features=3,
        search='beam', beam_width=2, random_state=0, return_trace=True,
    )
    print('auc_paired (beam_width=2) best Vbar =', round(best_b, 4),
          'selected =', selected_b)
    assert len(trace_b.columns) == 16

    print('OK: auc_paired + return_trace + beam_width=2 均跑通（默认仍 legacy）')


if __name__ == '__main__':
    main()
