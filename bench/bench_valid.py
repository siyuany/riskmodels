#!/usr/bin/env python
# -*- encoding: utf-8 -*-
"""W3 valid gate 的“binning + valid 扫描”性能基线（``w3-methodology.md`` P0.2）。

对每个数据集、每个 ``initial_bins``（20 / 100 两档）测量：

* ``binning``：``woebin(train)`` 的时间（与 W2 bench 同口径）；
* ``valid_scan``：用 train 的 breaks 调 ``woebin(valid, breaks_list=...)`` 重算 valid 计数；
* ``valid_apply``：``woebin_ply(valid, bins, value='bin')`` 的对照时间；
* ``combined``：上面 binning + valid_scan 的端到端时间。

**重要**：为隔离“valid 扫描”的额外成本，本基线把与 train 相同的行集
当作 valid（``valid_source='same_rows_as_train_for_workload_only'``）。
这只是计时的 workload，不是方法学评估（PSI/IV 等统计结论不由此得出）。
真正的 train/valid 切分由后续 valid gate 测试/方法学回测负责。

命令::

    PYTHONHASHSEED=0 ~/.venvs/jep/bin/python bench/bench_valid.py \\
        --repeats 3 --warmup 1 --output bench/results/w3_valid_before.json

只调用公共 API；固定 no_cores=1；不修改 src/。
"""
import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    build_payload,
    default_numeric_variables,
    default_variables,
    load_dataset,
    time_case,
    write_payload,
)

from syriskmodels.scorecard import (  # noqa: E402
    woebin,
    woebin_breaks,
    woebin_ply,
)

DEFAULT_OUTPUT = Path(__file__).resolve().parent / 'results' / 'w3_valid_before.json'


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description='W3 valid gate 性能基线（P0.2）')
    p.add_argument('--datasets', nargs='+',
                   default=['creditcard', 'germancredit'],
                   choices=['creditcard', 'germancredit'])
    p.add_argument('--creditcard-nrows', type=int, default=50000,
                   help='creditcard head 行数（默认 50000，W2 bench 同款）')
    p.add_argument('--initial-bins', type=int, nargs='+', default=[20, 100])
    p.add_argument('--repeats', type=int, default=3, help='计时次数，默认 3')
    p.add_argument('--warmup', type=int, default=1, help='预热次数，默认 1')
    p.add_argument('--output', default=str(DEFAULT_OUTPUT))
    return p.parse_args(argv)


def _n_bins(bins) -> int:
    total = 0
    for value in bins.values():
        if hasattr(value, 'columns') and 'is_special_values' in value.columns:
            total += int((~value['is_special_values']).sum())
    return total


def _case(dataset, df, target, features, initial_bins, repeats, warmup):
    common_kwargs = dict(
        y=target, x=list(features), methods=['quantile', 'tree'],
        initial_bins=initial_bins, bin_num_limit=5, no_cores=1)

    def binning_fn():
        return woebin(df, **common_kwargs)

    binning_timing = time_case(binning_fn, repeats=repeats, warmup=warmup)
    bins = binning_fn()
    brk, spc = woebin_breaks(bins)

    def valid_scan_fn():
        return woebin(df, y=target, x=list(features), breaks_list=brk,
                      special_values=spc, no_cores=1)

    valid_scan_timing = time_case(valid_scan_fn, repeats=repeats, warmup=warmup)

    def valid_apply_fn():
        return woebin_ply(df[list(features)], bins, value='bin', no_cores=1)

    valid_apply_timing = time_case(valid_apply_fn, repeats=repeats, warmup=warmup)

    def combined_fn():
        b = woebin(df, **common_kwargs)
        brk2, spc2 = woebin_breaks(b)
        woebin(df, y=target, x=list(features), breaks_list=brk2,
               special_values=spc2, no_cores=1)
        return b

    combined_timing = time_case(combined_fn, repeats=repeats, warmup=warmup)

    return {
        'case_id': (f'{dataset}_rows{len(df)}_vars{len(features)}'
                    f'_quantile+tree_ib{initial_bins}_lim5_validscan'),
        'dataset': dataset,
        'n_rows': int(len(df)),
        'n_train': int(len(df)),
        'n_valid': int(len(df)),
        'n_variables': int(len(features)),
        'variables': list(features),
        'target': target,
        'methods': ['quantile', 'tree'],
        'initial_bins': int(initial_bins),
        'bin_num_limit': 5,
        'valid_source': 'same_rows_as_train_for_workload_only',
        'valid_scan_note': ('同一行集只用于计时；不代表方法学上的 train/valid 切分，'
                            '不用于 PSI/IV 结论'),
        'n_bins_total': _n_bins(bins),
        'timing': combined_timing,
        'components': {
            'binning': binning_timing,
            'valid_scan': valid_scan_timing,
            'valid_apply': valid_apply_timing,
        },
    }


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    cases: List[Dict[str, Any]] = []
    for dataset in args.datasets:
        nrows = args.creditcard_nrows if dataset == 'creditcard' else None
        df, meta = load_dataset(dataset, nrows)
        target = meta['target']
        if dataset == 'creditcard':
            features = default_numeric_variables(df, target, limit=7)
        else:
            features = default_variables(df, target)
        for ib in args.initial_bins:
            case = _case(dataset, df, target, features, ib,
                         args.repeats, args.warmup)
            cases.append(case)
            print(f"  {case['case_id']}: combined_median="
                  f"{case['timing']['median_seconds']:.3f}s "
                  f"binning={case['components']['binning']['median_seconds']:.3f}s "
                  f"valid_scan={case['components']['valid_scan']['median_seconds']:.3f}s "
                  f"valid_apply={case['components']['valid_apply']['median_seconds']:.3f}s")

    payload = build_payload(
        suite='w3_valid_before',
        cases=cases,
        extra={
            'recipe': {
                'valid_source': 'same_rows_as_train_for_workload_only',
                'nvalid_note': ('valid 与 train 同行集仅用于隔离扫描成本；'
                                '不是统计评估；真正的切分在后续卡'),
                'creditcard_features': 'default_numeric_variables(limit=7)',
                'germancredit_features': 'default_variables (all 20)',
                'methods': ['quantile', 'tree'],
                'bin_num_limit': 5,
                'valid_scan_impl': "woebin(valid, breaks_list=woebin_breaks(bins))",
                'valid_apply_impl': "woebin_ply(valid, bins, value='bin')",
                'combined_impl': 'woebin(train) + woebin_breaks + woebin(valid, breaks_list)',
            },
            'args': vars(args),
        },
    )
    path = write_payload(payload, args.output)
    print(f'\nbaseline written: {path}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
