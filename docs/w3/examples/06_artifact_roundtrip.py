# -*- encoding: utf-8 -*-
"""示例 06：模型交付闭环——训练 → 保存 → 新进程加载 → 无 target 新样本打分。

覆盖：save_artifacts / load_artifacts / score_new / ScorecardArtifact。
本脚本不保存 statsmodels 对象、不使用 pickle；新进程只凭 artifact 目录打分。
运行（仓库根目录）：PYTHONPATH=src ~/.venvs/jep/bin/python docs/w3/examples/06_artifact_roundtrip.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from syriskmodels.contrib import (
    MissingFeatureError,
    ScorecardConfig,
    load_artifacts,
    save_artifacts,
    score_new,
)
from syriskmodels.contrib.build_scorecard import build_scorecard
from syriskmodels.datasets import load_germancredit


def main() -> None:
    df = load_germancredit().reset_index(drop=True)
    # 固定切分；只选 4 个原始特征，控制示例运行时间。
    split = np.where(np.arange(len(df)) % 10 < 7, 'train', 'oot')
    df['_split'] = split
    features = ('duration.in.month', 'credit.amount', 'age.in.years', 'purpose')
    cfg = ScorecardConfig(
        features=features,
        target='creditability',
        train_filter=lambda d: d['_split'] == 'train',
        oot_filter=lambda d: d['_split'] == 'oot',
        cv=2,
        plot_dir=None,
        output_excel_file=None,
        binning_kwargs={'no_cores': 1},
    )
    art = build_scorecard(df, None, None, None, None, None, config=cfg)

    with tempfile.TemporaryDirectory(prefix='syriskmodels_w4_') as td:
        root = Path(td)
        artifact_dir = save_artifacts(art, root / 'model_artifact')
        files = sorted(p.name for p in artifact_dir.iterdir())
        assert files == ['bins.parquet', 'manifest.json',
                         'manifest.sha256', 'scorecard.json'], files
        assert not any(p.suffix == '.pkl' for p in artifact_dir.iterdir())

        manifest = json.loads((artifact_dir / 'manifest.json').read_text('utf-8'))
        assert manifest['schema_version'] == 1
        loaded = load_artifacts(artifact_dir)  # 新进程也会做同样加载
        assert 'const' in art.coef and 'const' not in loaded.coef
        assert loaded.feature_columns == tuple(
            v[:-4] for v in loaded.selected_variables)
        assert loaded.intercept == art.coef['const']
        print('loaded: feature_columns =', loaded.feature_columns,
              '| coef (no const) =', list(loaded.coef))

        # 新样本只含原始特征 + 一个业务附带列；没有 target。
        new_df = art.scored_sample[list(loaded.feature_columns)].copy()
        new_df.insert(0, 'customer_id', [f'C{i:04d}' for i in range(len(new_df))])
        assert 'creditability' not in new_df.columns
        input_path = root / 'new_sample.parquet'
        output_path = root / 'new_scores.parquet'
        new_df.to_parquet(input_path, index=False)

        # 干净 Python 进程：仅 load_artifacts + score_new，不接触原 art/model_result。
        code = '\n'.join([
            'import pandas as pd',
            'from syriskmodels.contrib import load_artifacts, score_new',
            f'a = load_artifacts({str(artifact_dir)!r})',
            f'df = pd.read_parquet({str(input_path)!r})',
            'o = score_new(df, a)',
            f'o.to_parquet({str(output_path)!r}, index=False)',
            'assert len(o) == len(df) and o["prob"].notna().all()',
        ])
        subprocess.run([sys.executable, '-c', code], check=True,
                       cwd=str(Path(__file__).resolve().parents[3]),
                       env=os.environ.copy())
        got = pd.read_parquet(output_path)
        assert got['customer_id'].tolist() == new_df['customer_id'].tolist()
        np.testing.assert_allclose(
            got['prob'].to_numpy(), art.scored_sample['prob'].to_numpy(),
            rtol=0, atol=1e-12)
        assert np.array_equal(got['score'].to_numpy(),
                              art.scored_sample['score'].to_numpy())
        print('OK: new process load_artifacts -> score_new; '
              'prob allclose<=1e-12, rounded score exact, extra columns kept')

        # 错误类型：缺列是明确的 MissingFeatureError（属性 missing_columns）。
        try:
            score_new(new_df.drop(columns=[loaded.feature_columns[0]]), loaded)
        except MissingFeatureError as exc:
            assert exc.missing_columns == (loaded.feature_columns[0],)
            print('OK: missing column -> MissingFeatureError:', exc.missing_columns)
        else:
            raise AssertionError('缺少特征列应抛 MissingFeatureError')

        # 加载后的 bins 只用于推理：训练期 attrs（valid 报告等）不随 artifact 持久化。
        assert not any('valid_report' in b.attrs for b in loaded.bins.values())
        print('OK: ScorecardConfig -> build_scorecard -> save_artifacts -> '
              'load_artifacts -> score_new')


if __name__ == '__main__':
    main()
