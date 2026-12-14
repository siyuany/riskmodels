#!/usr/bin/env python
# -*- encoding: utf-8 -*-
"""W3 Phase 3 Fisher 2×2 向量化 bench（before=scipy / after=vec）。

用法（仓库根目录）::

    PYTHONHASHSEED=0 ~/.venvs/jep/bin/python bench/bench_rule_fisher.py \
        --backend scipy --output bench/results/w3_rule_fisher_before.json
    PYTHONHASHSEED=0 ~/.venvs/jep/bin/python bench/bench_rule_fisher.py \
        --backend vec --output bench/results/w3_rule_fisher_after.json

测四类指标（与 docs/plans/w3-rule-mining.md §6.3 的阈值一一对应）：
* ``fisher_segment``：捕获的候选表上，scipy 逐表 vs 向量化批量的耗时；
* ``worst_lift0_e2e``：``woebin(methods=['quantile','rule'], lift=0)`` 端到端；
* ``default_quantile_rule_e2e``：默认 ``quantile+rule``（lift=3）端到端；
* ``prune_rules_100``：100 条规则的 ``prune_rules`` 耗时。

``--backend scipy`` 通过把 ``kernels.rule_cut_search`` 包成
``fisher_backend='scipy'`` 得到“改动前”的端到端时间（不改源码）。
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import scipy.stats  # noqa: F401  (kept for environment symmetry)

from common import (  # noqa: E402
    build_payload,
    default_numeric_variables,
    load_dataset,
    time_case,
    write_payload,
)

from syriskmodels.rule import prune_rules  # noqa: E402
from syriskmodels.scorecard import woebin  # noqa: E402
from syriskmodels.scorecard.core import kernels  # noqa: E402


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description='W3 Fisher 2×2 向量化 bench')
    ap.add_argument('--backend', choices=['scipy', 'vec'], required=True)
    ap.add_argument('--dataset', default='creditcard')
    ap.add_argument('--nrows', type=int, default=50000)
    ap.add_argument('--n-variables', type=int, default=7)
    ap.add_argument('--initial-bins', type=int, default=20)
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--warmup', type=int, default=1)
    ap.add_argument('--output', default=None)
    return ap.parse_args(argv)


class _ScipyBackend:
    """上下文：让 rule_cut_search 走 fisher_backend='scipy'（before 时间）。"""

    def __enter__(self):
        self._orig = kernels.rule_cut_search
        orig = self._orig

        def wrapped(*args, **kwargs):
            kwargs['fisher_backend'] = 'scipy'
            return orig(*args, **kwargs)

        kernels.rule_cut_search = wrapped
        return self

    def __exit__(self, *exc):
        kernels.rule_cut_search = self._orig
        return False


def _capture_tables(df, target, variables, initial_bins):
    """跑一次 lift=0 的 woebin，包装 _fisher_two_sided_vec 记录候选表。"""
    rec = []
    orig = kernels._fisher_two_sided_vec

    def wrapped(gl, bl, gr, br):
        for a, b, c, d in zip(gl, bl, gr, br):
            rec.append([int(a), int(b), int(c), int(d)])
        return orig(gl, bl, gr, br)

    kernels._fisher_two_sided_vec = wrapped
    try:
        woebin(df, y=target, x=variables, methods=['quantile', 'rule'],
               initial_bins=initial_bins, no_cores=1, lift=0.0)
    finally:
        kernels._fisher_two_sided_vec = orig
    return rec


def _timing(seconds):
    import statistics
    return {
        'seconds': [round(s, 6) for s in seconds],
        'min_seconds': round(min(seconds), 6),
        'median_seconds': round(statistics.median(seconds), 6),
        'repeats': len(seconds),
    }


def _time_fn(fn, repeats, warmup):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return _timing(ts)


def main(argv=None):
    args = parse_args(argv)
    df, meta = load_dataset(args.dataset, args.nrows)
    target = meta['target']
    variables = default_numeric_variables(df, target, limit=args.n_variables)

    # 1) 捕获候选表（与 backend 无关；先做，避免 backend 包装影响）
    tables = _capture_tables(df, target, variables, args.initial_bins)
    tabs = np.asarray(tables, dtype=np.int64) if tables else np.zeros((0, 4), np.int64)

    # 2) fisher 段：scipy 逐表 vs vec 批量
    pairs = [[[int(t[0]), int(t[1])], [int(t[2]), int(t[3])]] for t in tables]
    scipy_seg = _time_fn(
        lambda: [scipy.stats.fisher_exact(p).pvalue for p in pairs],
        args.repeats, args.warmup)
    vec_seg = _time_fn(
        lambda: kernels._fisher_two_sided_vec(tabs[:, 0], tabs[:, 1],
                                             tabs[:, 2], tabs[:, 3]),
        args.repeats, args.warmup)

    # 3) 端到端 + 4) prune_rules
    with (_ScipyBackend() if args.backend == 'scipy' else _NullCtx()):
        worst = _time_fn(
            lambda: woebin(df, y=target, x=variables, methods=['quantile', 'rule'],
                           initial_bins=args.initial_bins, no_cores=1, lift=0.0),
            args.repeats, args.warmup)
        default = _time_fn(
            lambda: woebin(df, y=target, x=variables, methods=['quantile', 'rule'],
                           initial_bins=args.initial_bins, no_cores=1),
            args.repeats, args.warmup)

    rng = np.random.default_rng(1)
    big = {
        'rule': [f'r{i}' for i in range(100)],
        'hit_good': rng.integers(0, 1000, 100).astype(float),
        'hit_bad': rng.integers(0, 1000, 100).astype(float),
        'hit_rate': np.zeros(100),
        'badrate': np.zeros(100),
        'foil': np.zeros(100),
    }
    import pandas as pd
    big = pd.DataFrame(big)
    prune_t = _time_fn(lambda: prune_rules(big), args.repeats, args.warmup)

    n_tables = int(len(tables))
    cases = [
        {
            'case_id': f'fisher_segment_{n_tables}tables_scipy',
            'kind': 'fisher_segment', 'backend': 'scipy',
            'n_tables': n_tables, 'timing': scipy_seg,
        },
        {
            'case_id': f'fisher_segment_{n_tables}tables_vec',
            'kind': 'fisher_segment', 'backend': 'vec',
            'n_tables': n_tables, 'timing': vec_seg,
        },
        {
            'case_id': 'worst_lift0_e2e',
            'kind': 'e2e', 'backend': args.backend,
            'dataset': args.dataset, 'n_rows': int(len(df)),
            'n_variables': len(variables), 'lift': 0.0,
            'timing': worst,
        },
        {
            'case_id': 'default_quantile_rule_e2e',
            'kind': 'e2e', 'backend': args.backend,
            'dataset': args.dataset, 'n_rows': int(len(df)),
            'n_variables': len(variables),
            'timing': default,
        },
        {
            'case_id': 'prune_rules_100',
            'kind': 'prune_rules', 'n_rules': 100,
            'timing': prune_t,
        },
    ]

    payload = build_payload(
        suite='w3_rule_fisher',
        cases=cases,
        extra={
            'backend': args.backend,
            'command': ' '.join([Path(sys.argv[0]).name] + sys.argv[1:]),
            'thresholds': {
                'fisher_segment_114_ms': 25.6,
                'worst_lift0_e2e_s': 0.15,
                'default_quantile_rule_e2e_s': 0.10,
                'prune_rules_100_ms': 1.0,
            },
            'args': vars(args),
        },
    )
    path = write_payload(payload, args.output)
    print(f'written: {path}')
    print(f'  tables={n_tables}  scipy_seg={scipy_seg["min_seconds"]*1000:.1f}ms '
          f'vec_seg={vec_seg["min_seconds"]*1000:.1f}ms  '
          f'worst={worst["min_seconds"]*1000:.1f}ms  '
          f'default={default["min_seconds"]*1000:.1f}ms  '
          f'prune100={prune_t["min_seconds"]*1000:.2f}ms')
    return 0


class _NullCtx:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


if __name__ == '__main__':
    sys.exit(main())
