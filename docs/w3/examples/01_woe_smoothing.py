#!/usr/bin/env python
# -*- encoding: utf-8 -*-
"""示例 01：WOE 平滑（woe_spec / WOESpec），真实数据：germancredit。

运行（仓库根）：
    PYTHONPATH=src ~/.venvs/jep/bin/python docs/w3/examples/01_woe_smoothing.py

对比默认（method='none'）与 pseudo_count 的 WOE / IV；默认路径不变，平滑是 opt-in。
"""
from syriskmodels.datasets import load_germancredit
from syriskmodels.scorecard import WOESpec, woebin

FEATURES = [
    'duration.in.month', 'credit.amount', 'age.in.years',
    'number.of.existing.credits.at.this.bank',
]


def main() -> None:
    df = load_germancredit()
    y = 'creditability'
    legacy = woebin(df, y=y, x=FEATURES, no_cores=1)
    smoothed = woebin(
        df, y=y, x=FEATURES, no_cores=1,
        woe_spec=WOESpec(method='pseudo_count', strength=1.0),
    )

    print(f'{"feature":44s} {"IV legacy":>10s} {"IV smoothed":>12s} {"max|ΔWOE|":>10s}')
    max_delta = 0.0
    for name in FEATURES:
        a, b = legacy[name], smoothed[name]
        assert list(a.columns) == list(b.columns) and len(a) == len(b)
        delta = float((a['woe'] - b['woe']).abs().max())
        max_delta = max(max_delta, delta)
        print(f'{name:44s} {a["total_iv"].iloc[0]:10.4f} '
              f'{b["total_iv"].iloc[0]:12.4f} {delta:10.4f}')

    assert max_delta > 0.01, 'pseudo_count 应改变至少一个变量的 WOE'
    # 默认仍是 none：不传 woe_spec 时 bins 上没有 woe_spec attrs
    assert 'woe_spec' not in legacy[FEATURES[0]].attrs
    assert smoothed[FEATURES[0]].attrs['search_iv'] == 'pseudo_count'
    print("\nOK: woe_spec=None 仍是 legacy；pseudo_count 的 search_iv =",
          smoothed[FEATURES[0]].attrs['search_iv'])


if __name__ == '__main__':
    main()
