# -*- encoding: utf-8 -*-
"""W3 架构 Phase 4：build_scorecard 的写出层（Excel / WOE 图）。

7 个 sheet 的名字、顺序与布局逐字保持旧 ``build_scorecard`` 的行为。
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from syriskmodels.evaluate import model_eval
from syriskmodels.scorecard import woebin_plot


def write_excel(artifacts, path) -> Path:
    """写出 7 个 sheet；布局与 0.3.1 的 ``build_scorecard`` 一致。"""
    from syriskmodels.contrib.pipeline import ScorecardArtifacts  # noqa: F401

    cfg = artifacts.config
    path = Path(path)
    with pd.ExcelWriter(path) as excel_file:
        # 1) 样本统计：分组字段块（先），再 _train_test_flag_ 块
        row_cnt = 0
        for table in artifacts.sample_stats.values():
            table.to_excel(excel_file, sheet_name='样本统计', startrow=row_cnt)
            row_cnt += len(table) + 2

        # 2) WOE 分析 / IV 分析
        artifacts.woe_df.to_excel(
            excel_file, sheet_name='WOE分析', index_label='index')
        artifacts.iv_df.to_excel(
            excel_file, sheet_name='IV分析', index_label='变量')

        # 3) 模型表达：模型摘要 + VIF（startcol=11, startrow=14）+ 评分卡
        model_summary = pd.DataFrame(
            {'': artifacts.model_result.summary().as_text().split('\n')})
        model_summary.to_excel(
            excel_file, sheet_name='模型表达', index=False, header=False)
        artifacts.vif.to_excel(
            excel_file, sheet_name='模型表达', index=False,
            startcol=11, startrow=14)
        artifacts.scorecard.to_excel(
            excel_file, sheet_name='模型表达', index=False,
            startrow=len(model_summary) + 3)

        # 4) 模型评估：主 perf + 分组 perf + gains + alternative_target
        perf = artifacts.perf
        perf.to_excel(excel_file, sheet_name='模型评估')
        row_cnt = len(perf) + 2
        if cfg.sample_stat_group_fields is not None:
            fields = [f for f in cfg.sample_stat_group_fields
                      if f in artifacts.scored_sample.columns]
            for field in fields:
                perf_group = artifacts.scored_sample.groupby(field).apply(
                    model_eval, target=cfg.target, pred='prob')
                perf_group.to_excel(
                    excel_file, sheet_name='模型评估', startrow=row_cnt)
                row_cnt += len(perf_group) + 2

        train_gains_table = artifacts.gains['train']
        pd.DataFrame(['Train Gains Table']).to_excel(
            excel_file, sheet_name='模型评估', index=False, header=False,
            startrow=row_cnt)
        train_gains_table.to_excel(
            excel_file, sheet_name='模型评估', startrow=row_cnt + 1)
        row_cnt += len(train_gains_table) + 3

        if cfg.random_test_set:
            test_gains_table = artifacts.gains.get('test')
            if test_gains_table is not None:
                pd.DataFrame(['Test Gains Table']).to_excel(
                    excel_file, sheet_name='模型评估', index=False,
                    header=False, startrow=row_cnt)
                test_gains_table.to_excel(
                    excel_file, sheet_name='模型评估', startrow=row_cnt + 1)
                row_cnt += len(train_gains_table) + 3

        oot_gains_table = artifacts.gains['oot']
        pd.DataFrame(['OOT Gains Table']).to_excel(
            excel_file, sheet_name='模型评估', index=False, header=False,
            startrow=row_cnt)
        oot_gains_table.to_excel(
            excel_file, sheet_name='模型评估', startrow=row_cnt + 1)
        row_cnt += len(oot_gains_table) + 3

        if cfg.alternative_target is not None:
            for y in cfg.alternative_target:
                perf_alt = artifacts.scored_sample.groupby(
                    '_train_test_flag_').apply(
                    model_eval, target=y, pred='prob')
                pd.DataFrame([y]).to_excel(
                    excel_file, sheet_name='模型评估', index=False,
                    header=False, startrow=row_cnt)
                perf_alt.to_excel(
                    excel_file, sheet_name='模型评估', startrow=row_cnt + 1)
                row_cnt += len(perf_alt) + 3

        # 5) PSI 分析
        artifacts.psi.to_excel(excel_file, sheet_name='PSI分析', index=False)

        # 6) Swap 分析（仅 compare_model_fields 非空时才建这个 sheet）
        row_cnt = 0
        for swap_tbl in artifacts.swap.values():
            swap_tbl.to_excel(
                excel_file, sheet_name='Swap分析', startrow=row_cnt)
            row_cnt += len(swap_tbl) + 5

    return path


def write_woe_plots(bins, selected_variables, plot_dir) -> tuple[Path, ...]:
    """把入选变量的 WOE 图写到 ``plot_dir/{var}.png``；``None`` 跳过。"""
    if plot_dir is None:
        return ()
    plot_path = Path(plot_dir)
    if not plot_path.exists():
        plot_path.mkdir(parents=True)
    if not plot_path.is_dir():
        raise NotADirectoryError('当前目录下pic路径不是目录，无法保存WOE图')

    selected_variables = list(selected_variables)
    woe_plots = woebin_plot(
        {k[:-4]: bins[k[:-4]] for k in selected_variables})
    paths = []
    for v, plt in woe_plots.items():
        p = plot_path / f'{v}.png'
        plt.savefig(p)
        paths.append(p)
    return tuple(paths)
