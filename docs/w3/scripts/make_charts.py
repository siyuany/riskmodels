#!/usr/bin/env python
# -*- encoding: utf-8 -*-
"""Generate the W3 performance SVGs from the archived bench JSONs.

Usage (from repo root):
    PYTHONPATH=src ~/.venvs/jep/bin/python docs/w3/scripts/make_charts.py

Source data: docs/w3/perf-data/*.json
Output:      docs/w3/assets/perf-*.svg
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]      # docs/w3
PERF = ROOT / 'perf-data'
OUT = ROOT / 'assets'


def _load(name):
    return json.loads((PERF / name).read_text(encoding='utf-8'))


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, format='svg', bbox_inches='tight')
    plt.close(fig)


def stepwise_chart():
    """Bar chart: median seconds for legacy / auc_paired r1 / r2 / beam3."""
    d = _load('w3_stepwise_after.json')
    med = {c['case_id']: c['timing']['median_seconds'] for c in d['cases']}

    def find(nvars, needle):
        for k, v in med.items():
            if f'_vars{nvars}_' in k and needle in k:
                return v
        raise KeyError((nvars, needle))

    configs = [
        ('legacy', 'legacy_cv3', '#4c72b0'),
        ('auc_paired r1', 'auc_paired_r1', '#55a868'),
        ('auc_paired r2', 'auc_paired_r2', '#c44e52'),
        ('auc_paired beam3', 'beam3', '#8172b2'),
    ]
    x = np.arange(2)
    width = 0.19
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for i, (label, needle, color) in enumerate(configs):
        vals = [find(12, needle), find(30, needle)]
        xs = x + (i - 1.5) * width
        bars = ax.bar(xs, vals, width, label=label, color=color)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.25,
                    f'{v:.2f}', ha='center', va='bottom', fontsize=7)
    ax.set_xticks(x, ['12 features (50k rows)', '30 features (50k rows)'])
    ax.set_ylabel('median seconds (lower is better)')
    ax.set_title('stepwise_lr: legacy vs auc_paired / beam (same round)')
    ax.legend(fontsize=8)
    ax.set_ylim(0, 40)
    _save(fig, 'perf-stepwise.svg')


def fisher_chart():
    """Bar chart: scipy vs vec medians (log y) for the three Fisher cases."""
    before = _load('w3_rule_fisher_before.json')
    after = _load('w3_rule_fisher_after.json')
    mb = {c['case_id']: c['timing']['median_seconds'] for c in before['cases']}
    ma = {c['case_id']: c['timing']['median_seconds'] for c in after['cases']}
    labels = ['133 tables\n(scipy vs vec)', 'worst lift0 e2e\n(before/after)',
              'default quantile+rule e2e\n(before/after)']
    left = [mb['fisher_segment_133tables_scipy'], mb['worst_lift0_e2e'],
            mb['default_quantile_rule_e2e']]
    right = [ma['fisher_segment_133tables_vec'], ma['worst_lift0_e2e'],
             ma['default_quantile_rule_e2e']]
    x = np.arange(3)
    width = 0.35
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(x - width / 2, left, width, label='before (scipy)', color='#4c72b0')
    ax.bar(x + width / 2, right, width, label='after (vec)', color='#dd8452')
    ax.set_yscale('log')
    for i, (a, b) in enumerate(zip(left, right)):
        ax.text(i - width / 2, a * 1.15, f'{a:.4f}', ha='center', fontsize=7)
        ax.text(i + width / 2, b * 1.15, f'{b:.4f}', ha='center', fontsize=7)
        ax.text(i, max(a, b) * 2.6, f'{a / b:.2f}×', ha='center', fontsize=8)
    ax.set_xticks(x, labels)
    ax.set_ylabel('median seconds (log scale; lower is better)')
    ax.set_title('Fisher 2x2 vectorisation: scipy -> vec')
    ax.legend(fontsize=8)
    _save(fig, 'perf-fisher.svg')


def woe_chart():
    """Bar chart: smoothed vs off with budget markers for 3 WOE cases."""
    d = _load('w3_woe_smoothing_after.json')
    s = d['summary']
    pairs = [
        ('germancredit tree ib20', 'germancredit_tree_ib20_smoothed',
         'off_germancredit_tree_ib20_off'),
        ('creditcard tree ib100', 'creditcard_tree_ib100_smoothed',
         'off_creditcard_tree_ib100_off'),
        ('creditcard chi2 ib100', 'creditcard_chi2_ib100_smoothed',
         'off_creditcard_chi2_ib100_off'),
    ]
    x = np.arange(3)
    width = 0.35
    sm = [s[a]['median_seconds'] for _, a, _ in pairs]
    off = [s[b]['median_seconds'] for _, _, b in pairs]
    bud = [s[a]['budget_seconds'] for _, a, _ in pairs]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(x - width / 2, sm, width, label='pseudo_count (smoothed)', color='#c44e52')
    ax.bar(x + width / 2, off, width, label='woe_spec=None (off)', color='#4c72b0')
    ax.scatter(x - width / 2, bud, marker='_', s=400, color='black',
               label='pre-registered budget', zorder=3)
    for i in range(3):
        ax.text(i - width / 2, sm[i] + 0.002, f'{sm[i]:.4f}',
                ha='center', fontsize=7)
        ax.text(i + width / 2, off[i] + 0.002, f'{off[i]:.4f}',
                ha='center', fontsize=7)
    ax.set_xticks(x, [p[0] for p in pairs])
    ax.set_ylim(0, 0.17)
    ax.set_ylabel('median seconds (lower is better)')
    ax.set_title('WOE pseudo_count smoothing: smoothed vs off, budget markers')
    ax.legend(fontsize=8)
    _save(fig, 'perf-woe-smoothing.svg')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    stepwise_chart()
    fisher_chart()
    woe_chart()
    print('written:', ', '.join(p.name for p in sorted(OUT.glob('perf-*.svg'))))


if __name__ == '__main__':
    main()
