#!/usr/bin/env python
# -*- encoding: utf-8 -*-
"""示例 05：ScorecardConfig + build_scorecard 薄适配器（真实数据 germancredit）。

运行（仓库根）：
    PYTHONPATH=src ~/.venvs/jep/bin/python docs/w3/examples/05_scorecard_config.py

展示 W3 的配置入口：旧 21 个参数仍可照旧用；也可以组装 ScorecardConfig，
再 `build_scorecard(df, None, None, None, None, None, config=cfg)`。
"""
import tempfile
from pathlib import Path

import pandas as pd

from syriskmodels import ScorecardConfig
from syriskmodels.contrib import ScorecardArtifacts
from syriskmodels.contrib.build_scorecard import build_scorecard
from syriskmodels.datasets import load_germancredit


def main() -> None:
    df = load_germancredit()
    features = tuple(c for c in df.columns if c != 'creditability')

    with tempfile.TemporaryDirectory() as tmpdir:
        out = Path(tmpdir) / 'scorecard.xlsx'
        cfg = ScorecardConfig(
            features=features,
            target='creditability',
            train_filter=lambda x: x.index < 800,
            oot_filter=lambda x: x.index >= 800,
            output_excel_file=str(out),
            cv=3,
            binning_kwargs={'no_cores': 1},
            plot_dir=None,          # 不建 pic/
        )
        art = build_scorecard(df, None, None, None, None, None, config=cfg)

        assert isinstance(art, ScorecardArtifacts)
        assert art.excel_path == out and out.exists()
        assert not (Path(tmpdir) / 'pic').exists()
        assert len(art.selected_variables) >= 1
        assert art.perf.shape[0] == 3  # 01_train / 02_test / 03_oot

        print('selected_variables =', art.selected_variables)
        print('bins =', len(art.bins), '| perf rows =', len(art.perf),
              '| psi rows =', len(art.psi))
        print('excel_path =', art.excel_path.name)
        print('scored_sample columns include prob/score:',
              {'prob', 'score'} <= set(art.scored_sample.columns))
        print('stability =', art.stability, '(None: opt-in S15 未开启)')

        # Excel 6 个 sheet（compare_model_fields 为空时没有 Swap分析）
        sheets = pd.ExcelFile(out).sheet_names
        assert sheets == ['样本统计', 'WOE分析', 'IV分析', '模型表达',
                          '模型评估', 'PSI分析'], sheets
        print('sheets =', sheets)

        # 配置对象的旧参数还原（供迁移/对比）
        legacy = cfg.to_legacy_kwargs()
        assert len(legacy) == 20  # 不含 sample_df
        print('to_legacy_kwargs rows =', len(legacy), '| plot_dir =', cfg.plot_dir)

    print('OK: ScorecardConfig -> build_scorecard -> ScorecardArtifacts 全链路跑通')


if __name__ == '__main__':
    main()
