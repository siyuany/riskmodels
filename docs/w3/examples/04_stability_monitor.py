#!/usr/bin/env python
# -*- encoding: utf-8 -*-
"""示例 04：跨时间稳定性监控（stability），真实数据 germancredit + 合成时间列。

运行（仓库根）：
    PYTHONPATH=src ~/.venvs/jep/bin/python docs/w3/examples/04_stability_monitor.py

步骤：在 germancredit 上加一个确定性的 `apply_month` 列 → 用 ScorecardConfig
跑一次 build_scorecard 得到已打分的样本与 bins → compute_stability 按 4 期看
稳定性 → write_monitor_report 写 monitor.json（临时目录，不污染仓库）。
"""
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from syriskmodels.contrib import ScorecardConfig
from syriskmodels.contrib.build_scorecard import build_scorecard
from syriskmodels.datasets import load_germancredit
from syriskmodels.stability import (
    StabilityConfig,
    compute_stability,
    write_monitor_report,
)


def main() -> None:
    df = load_germancredit()
    # 1000 行均分成 12 个“月”（只为演示，真实项目用你的申请日期）
    df['apply_month'] = (
        pd.Timestamp('2023-01-01')
        + pd.to_timedelta((np.arange(len(df)) % 12) * 31, unit='D')
    )
    features = tuple(c for c in df.columns
                     if c not in ('creditability', 'apply_month'))
    cfg = ScorecardConfig(
        features=features, target='creditability',
        train_filter=lambda x: x.index < 800,
        oot_filter=lambda x: x.index >= 800,
        cv=3, binning_kwargs={'no_cores': 1},
        plot_dir=None, output_excel_file=None,
    )
    art = build_scorecard(df, None, None, None, None, None, config=cfg)

    stab_cfg = StabilityConfig(
        time_col='apply_month', n_periods=4,
        min_period_size=200, target_col='creditability',
    )
    report = compute_stability(art.scored_sample, art.bins, stab_cfg)
    print(report.summary[['period', 'n', 'auc', 'psi_score', 'level']]
          .to_string(index=False))
    assert len(report.summary) == 4
    assert set(report.summary['level']) <= {
        'ok', 'warn', 'alert', 'insufficient_sample'}

    with tempfile.TemporaryDirectory() as tmpdir:
        out = write_monitor_report(report, out_dir=tmpdir, run_id='demo')
        files = sorted(p.name for p in out.iterdir())
        print('monitor files =', files)
        assert 'monitor.json' in files
        payload = json.loads((out / 'monitor.json').read_text(encoding='utf-8'))
        assert payload['suite'] == 'stability'
        assert len(payload['summary']) == 4

    print('OK: compute_stability -> StabilityReport -> monitor.json 跑通')


if __name__ == '__main__':
    main()
