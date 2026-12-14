#!/usr/bin/env python
# -*- encoding: utf-8 -*-
"""Draw the W3 build_scorecard S1–S16 pipeline as an SVG.

Usage (from repo root):
    PYTHONPATH=src ~/.venvs/jep/bin/python docs/w3/scripts/make_architecture_chart.py

Source diagram: docs/w3/assets/pipeline.mmd (same stage names).
Output:         docs/w3/assets/pipeline.svg
"""
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]          # docs/w3
OUT = ROOT / 'assets' / 'pipeline.svg'

STAGES = [
    ('S1', 'check_data_contract'),
    ('S2', 'compute_sample_stats'),
    ('S3', 'split_samples'),
    ('S4', 'fit_binning'),
    ('S5', 'filter_by_iv'),
    ('S6', 'select_by_trend_consistency'),
    ('S7', 'run_stepwise'),
    ('S8', 'fine_tune_glm'),
    ('S9', 'compute_vif'),
    ('S10', 'build_scorecard_table'),
    ('S11', 'score_samples'),
    ('S12', 'evaluate_performance'),
    ('S13', 'evaluate_psi'),
    ('S14', 'run_swap'),
    ('S15', 'evaluate_stability (opt-in)'),
    ('S16', 'write_excel / write_woe_plots'),
]


def main():
    cols, rows = 4, 4
    fig, ax = plt.subplots(figsize=(14, 7.2))
    ax.set_xlim(0, cols * 3.2)
    ax.set_ylim(0, rows * 1.35 + 0.4)
    ax.axis('off')
    ax.set_title('build_scorecard pipeline (S1–S16)  →  ScorecardArtifacts', fontsize=14)

    boxes = {}
    for i, (sid, label) in enumerate(STAGES):
        row, col = divmod(i, cols)
        x = col * 3.2 + 0.1
        y = (rows - 1 - row) * 1.35 + 0.3
        box = FancyBboxPatch(
            (x, y), 2.8, 0.85,
            boxstyle='round,pad=0.02,rounding_size=0.08',
            linewidth=1.2,
            edgecolor='#2b5c8a' if sid != 'S15' else '#8a5a2b',
            facecolor='#eaf2fb' if sid != 'S15' else '#fbf1e5',
        )
        ax.add_patch(box)
        ax.text(x + 0.08, y + 0.62, sid, fontsize=11, fontweight='bold',
                va='center', ha='left')
        ax.text(x + 0.55, y + 0.42, label, fontsize=8.3, va='center', ha='left')
        boxes[sid] = (x, y)

    # arrows: sequence within rows + wrap to next row
    for i in range(len(STAGES) - 1):
        a = boxes[STAGES[i][0]]
        b = boxes[STAGES[i + 1][0]]
        if i % cols == cols - 1:  # wrap down-left to next row start
            start = (a[0] + 2.9, a[1] + 0.42)
            end = (b[0] - 0.05, b[1] + 0.42)
            ax.add_patch(FancyArrowPatch(start, end, connectionstyle='arc3,rad=0.2',
                                         arrowstyle='->', mutation_scale=12,
                                         color='#555555', linewidth=1.0))
        else:
            start = (a[0] + 2.82, a[1] + 0.42)
            end = (b[0] - 0.05, b[1] + 0.42)
            ax.add_patch(FancyArrowPatch(start, end, arrowstyle='->',
                                         mutation_scale=12, color='#555555',
                                         linewidth=1.0))

    ax.text(0.1, 0.02,
            'S15 runs only when ScorecardConfig.stability is not None (default: skipped). '
            'S14 missing compare columns: logging.warn + skip.',
            fontsize=8, color='#444444')
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, format='svg', bbox_inches='tight')
    plt.close(fig)
    print('written:', OUT)


if __name__ == '__main__':
    main()
