#!/usr/bin/env python
# -*- encoding: utf-8 -*-
"""示例 02：验证集感知分箱（valid gate / valid_spec），真实数据 germancredit。

运行（仓库根）：
    PYTHONPATH=src ~/.venvs/jep/bin/python docs/w3/examples/02_valid_gate.py

做法：先用 700 行训练、300 行验证（随机、固定种子）；valid gate 用验证集对训练
分箱做一次性确认，必要时按训练 IV 损失合并（最多 max_valid_checks=2 次）。
valid=None 的默认路径必须与旧行为一致（本脚本做一个快速对照）。
"""
import warnings

import numpy as np

from syriskmodels.datasets import load_germancredit
from syriskmodels.scorecard import (
    ValidSpec,
    sc_bins_to_df,
    woebin,
    woebin_plot,
    woebin_valid_report,
)


def main() -> None:
    warnings.simplefilter('ignore')
    df = load_germancredit()
    y = 'creditability'
    features = [c for c in df.columns if c != y]

    order = np.random.default_rng(2024).permutation(len(df))
    train = df.iloc[order[:700]].reset_index(drop=True)
    valid = df.iloc[order[700:]].reset_index(drop=True)
    assert len(valid) == 300

    # 默认 valid_min_rows=500 会把 300 行的 valid 判成 SKIPPED；这里显式调小
    spec = ValidSpec(valid_min_rows=200, max_valid_checks=2)
    bins = woebin(train, y=y, x=features, no_cores=1,
                  valid=valid, valid_spec=spec)
    report = woebin_valid_report(train, valid, bins, target=y)

    print('status counts:', report['status'].value_counts().to_dict())
    print(report[['variable', 'status', 'n_bins_before', 'n_bins_after',
                  'iv_ratio', 'psi', 'valid_checks']].head(8).to_string(index=False))
    print('report columns =', len(report.columns),
          '| attrs spec =', type(report.attrs['spec']).__name__)

    assert len(report) == len(features) == 20
    assert set(report['status']) <= {
        'OK', 'COARSENED', 'UNSTABLE', 'SKIPPED', 'NO_VALID'}
    assert (report['valid_checks'] <= spec.max_valid_checks).all()
    assert report.attrs['spec'].valid_min_rows == 200
    # 每个变量带 valid_report attrs（诊断不写进 bins 的列）
    assert 'valid_report' in bins['age.in.years'].attrs

    # #29：多变量 valid gate 的 bins 必须能进入公开下游（attrs 相等安全）
    woe_df, iv_df = sc_bins_to_df(bins)
    assert not woe_df.empty and not iv_df.empty
    plots = woebin_plot(bins)
    assert set(plots) == set(features)
    import matplotlib.pyplot as plt
    plt.close('all')
    print('downstream OK: sc_bins_to_df rows =', len(woe_df),
          ', woebin_plot variables =', len(plots))

    # valid=None 与不传 valid 必须完全一致（旧默认路径不变）
    plain = woebin(train, y=y, x=features, no_cores=1)
    explicit_none = woebin(train, y=y, x=features, no_cores=1,
                           valid=None, valid_spec=None)
    for v in features:
        assert plain[v]['breaks'].tolist() == explicit_none[v]['breaks'].tolist()
    print('OK: valid gate 报告 =', report['status'].value_counts().to_dict(),
          '；valid=None 与默认逐变量 breaks 一致')


if __name__ == '__main__':
    main()
