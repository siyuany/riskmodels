#!/usr/bin/env python
# -*- encoding: utf-8 -*-
"""W3 stepwise 性能基线（Phase 0 before + Phase 4 after，``w3-methodology.md``）。

输入仍是 creditcard ``head(50000)`` 的 WOE 矩阵（W2 bench 同款；p=12/30、
n=50k、direction=bidirectional、max_num_features=6，对齐计划“6 步”预算）。
after 文件在同一数据上比较：

* ``legacy``：默认路径（cv=3，单次 CV，0.3.1 口径；应与 before 等价）；
* ``auc_paired_r2``：auc_paired, cv=5, n_repeats=2, greedy（§3.4.3 推荐）；
* ``auc_paired_r1``：auc_paired, cv=5, n_repeats=1, greedy；
* ``auc_paired_beam3``：auc_paired, cv=5, n_repeats=2, search='beam',
  beam_width=3。

命令::

    PYTHONHASHSEED=0 ~/.venvs/jep/bin/python bench/bench_stepwise.py \\
        --rows 50000 --features 30 --repeats 3 --warmup 1 \\
        --output bench/results/w3_stepwise_after.json

只调用公共 API（``woebin``/``woebin_ply``/``stepwise_lr``）；固定
``no_cores=1``；不修改 ``src/``。计数桩只包装 ``LogisticRegression.fit``
（统计实际逻辑回归拟合次数）与 legacy 的 ``LogisticRegressionCV.fit_and_eval``
（统计 CV 评估次数），不改变算法。
"""
import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    build_payload,
    default_numeric_variables,
    load_dataset,
    time_case,
    write_payload,
)

from syriskmodels import models as _models  # noqa: E402
from syriskmodels.scorecard import woebin, woebin_ply  # noqa: E402

DEFAULT_OUTPUT = (Path(__file__).resolve().parent / 'results'
                  / 'w3_stepwise_after.json')

KINDS = ('legacy', 'auc_paired_r2', 'auc_paired_r1', 'auc_paired_beam3')


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description='W3 stepwise 性能基线（after）')
    p.add_argument('--rows', '--nrows', dest='nrows', type=int, default=50000,
                   help='creditcard head 行数（默认 50000，W2 bench 同款）')
    p.add_argument('--features', type=int, nargs='+', default=[12, 30],
                   help='WOE 特征列数（默认 12 30）')
    p.add_argument('--kinds', nargs='+', choices=KINDS, default=list(KINDS),
                   help='要跑的 objective/search 配置（默认全部）')
    p.add_argument('--cv', type=int, default=3,
                   help='legacy 的 cv，默认 3（与 before 一致）')
    p.add_argument('--paired-cv', type=int, default=5,
                   help='auc_paired 的 K，默认 5')
    p.add_argument('--direction', default='bidirectional',
                   choices=['forward', 'backward', 'bidirectional'])
    p.add_argument('--max-features', type=int, default=6,
                   help='max_num_features，默认 6（对齐计划 6 步预算）')
    p.add_argument('--max-steps', type=int, default=100)
    p.add_argument('--alpha', type=float, default=0.05)
    p.add_argument('--min-delta', type=float, default=0.001)
    p.add_argument('--random-state', type=int, default=0)
    p.add_argument('--repeats', type=int, default=3, help='计时次数，默认 3')
    p.add_argument('--warmup', type=int, default=1, help='预热次数，默认 1')
    p.add_argument('--output', default=str(DEFAULT_OUTPUT))
    return p.parse_args(argv)


def build_woe_matrix(nrows: int):
    """creditcard head -> WOE 矩阵（一次性预处理，不计入 stepwise 计时）。"""
    df, meta = load_dataset('creditcard', nrows)
    target = 'Class'
    features = default_numeric_variables(df, target)
    bins = woebin(
        df, y=target, x=features, methods=['quantile', 'tree'],
        initial_bins=20, bin_num_limit=5, no_cores=1)
    woe = woebin_ply(df[features], bins, value='woe', no_cores=1)
    cols = [f'{c}_woe' for c in features]
    woe = woe[cols].copy()
    woe[target] = df[target].to_numpy()
    return woe, features, meta


def _kind_config(kind: str, args) -> Dict[str, Any]:
    if kind == 'legacy':
        return {'objective': 'legacy', 'cv': args.cv, 'n_repeats': 1,
                'search': 'greedy', 'beam_width': 1}
    cv = args.paired_cv
    if kind == 'auc_paired_r2':
        return {'objective': 'auc_paired', 'cv': cv, 'n_repeats': 2,
                'search': 'greedy', 'beam_width': 1}
    if kind == 'auc_paired_r1':
        return {'objective': 'auc_paired', 'cv': cv, 'n_repeats': 1,
                'search': 'greedy', 'beam_width': 1}
    if kind == 'auc_paired_beam3':
        return {'objective': 'auc_paired', 'cv': cv, 'n_repeats': 2,
                'search': 'beam', 'beam_width': 3}
    raise ValueError(kind)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    woe, source_features, meta = build_woe_matrix(args.nrows)
    target = 'Class'

    # 计数桩：实际 LogisticRegression.fit 次数（所有 objective 通用）+
    # legacy 的 LogisticRegressionCV.fit_and_eval 调用次数。
    original_fit = _models.LogisticRegression.fit
    original_fit_and_eval = _models.LogisticRegressionCV.fit_and_eval
    state = {'fits': 0, 'cv_calls': 0}

    def counted_fit(self, *args_, **kwargs_):
        state['fits'] += 1
        return original_fit(self, *args_, **kwargs_)

    def counted_fit_and_eval(self, X, y):
        state['cv_calls'] += 1
        return original_fit_and_eval(self, X, y)

    _models.LogisticRegression.fit = counted_fit
    _models.LogisticRegressionCV.fit_and_eval = counted_fit_and_eval

    cases: List[Dict[str, Any]] = []
    try:
        for p in args.features:
            if p > len(source_features):
                raise ValueError(
                    f'--features {p} 超过可用数值变量数 {len(source_features)}')
            cols = [f'{c}_woe' for c in source_features[:p]]
            frame = woe[cols + [target]]

            for kind in args.kinds:
                cfg = _kind_config(kind, args)
                last: Dict[str, Any] = {}

                def run():
                    state['fits'] = 0
                    state['cv_calls'] = 0
                    best_metrics, selected = _models.stepwise_lr(
                        frame, y=target, x=cols,
                        cv=cfg['cv'], direction=args.direction,
                        max_num_features=args.max_features,
                        objective=cfg['objective'],
                        n_repeats=cfg['n_repeats'],
                        alpha=args.alpha, min_delta=args.min_delta,
                        search=cfg['search'], beam_width=cfg['beam_width'],
                        max_steps=args.max_steps,
                        random_state=args.random_state)
                    last['fits'] = state['fits']
                    last['cv_calls'] = state['cv_calls']
                    last['best_metrics'] = (
                        None if best_metrics is None else float(best_metrics))
                    last['selected'] = list(selected)
                    return best_metrics, selected

                timing = time_case(run, repeats=args.repeats,
                                   warmup=args.warmup)
                n_folds = (cfg['cv'] * cfg['n_repeats']
                           if cfg['objective'] == 'auc_paired' else cfg['cv'])
                case_id = (
                    f'creditcard_woe_rows{args.nrows}_vars{p}'
                    f'_{kind}_cv{cfg["cv"]}_nr{cfg["n_repeats"]}'
                    f'_{cfg["search"]}_bw{cfg["beam_width"]}'
                    f'_max{args.max_features}')
                cases.append({
                    'case_id': case_id,
                    'dataset': 'creditcard_woe',
                    'n_rows': int(args.nrows),
                    'n_features': int(p),
                    'n_variables': int(p),
                    'variables': cols,
                    'source_variables': list(source_features[:p]),
                    'target': target,
                    'objective': cfg['objective'],
                    'cv': int(cfg['cv']),
                    'n_repeats': int(cfg['n_repeats']),
                    'n_folds': int(n_folds),
                    'search': cfg['search'],
                    'beam_width': int(cfg['beam_width']),
                    'direction': args.direction,
                    'max_num_features': int(args.max_features),
                    'alpha': float(args.alpha),
                    'min_delta': float(args.min_delta),
                    'random_state': args.random_state,
                    'timing': timing,
                    'n_fits': int(last.get('fits', 0)),
                    'n_logistic_fits': int(last.get('fits', 0)),
                    'n_cv_calls': int(last.get('cv_calls', 0)),
                    'n_selected': len(last.get('selected', [])),
                    'selected_features': last.get('selected', []),
                    'best_metrics': last.get('best_metrics'),
                })
                print(
                    f"  {case_id}: median={timing['median_seconds']:.3f}s "
                    f"n_fits={cases[-1]['n_fits']} "
                    f"n_cv_calls={cases[-1]['n_cv_calls']} "
                    f"selected={cases[-1]['n_selected']}")
    finally:
        _models.LogisticRegression.fit = original_fit
        _models.LogisticRegressionCV.fit_and_eval = original_fit_and_eval

    payload = build_payload(
        suite='w3_stepwise_after',
        cases=cases,
        extra={
            'recipe': {
                'before': 'bench/results/w3_stepwise_before.json',
                'dataset': 'creditcard head(nrows)',
                'woe_transform': "woebin(quantile+tree, initial_bins=20, "
                                 "bin_num_limit=5) -> woebin_ply(value='woe')",
                'features': source_features,
                'target': target,
                'direction': args.direction,
                'max_num_features': args.max_features,
                'kinds': list(args.kinds),
                'auc_paired_config': {
                    'K': args.paired_cv, 'R_r2': 2, 'R_r1': 1,
                    'alpha': args.alpha, 'min_delta': args.min_delta,
                    'random_state': args.random_state,
                    'search': ['greedy', 'beam'],
                    'beam_width': 3,
                },
                'n_fits_definition':
                    '一次完整 stepwise_lr 调用中 LogisticRegression.fit 的次数',
                'n_cv_calls_definition':
                    'legacy: LogisticRegressionCV.fit_and_eval 调用次数；'
                    'auc_paired: 0（该路径直接用 LogisticRegression，不经过它）',
                'n_folds_definition':
                    'legacy: cv；auc_paired: cv * n_repeats（整数 cv）',
            },
            'dataset_meta': meta,
            'args': vars(args),
        },
    )
    path = write_payload(payload, args.output)
    print(f'\nbaseline written: {path}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
