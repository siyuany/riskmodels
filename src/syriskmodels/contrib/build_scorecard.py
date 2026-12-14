# -*- encoding: utf-8 -*-
"""build_scorecard 的薄适配器（W3 架构 Phase 3）。

旧 21 参数（含 sample_df）顺序与默认值保持不变，只在末尾追加 ``config``。
所有计算在 ``contrib.pipeline`` 的 S1–S16 阶段函数里；本模块只负责
① 把参数组装成 :class:`ScorecardConfig`；② 以依赖注入方式把模块级
``risk_trends_consistency`` 传进去（保住既有 monkeypatch 点）；③ 调
``run_pipeline`` 并返回 :class:`ScorecardArtifacts`。
"""
from __future__ import annotations

from syriskmodels.contrib.config import ScorecardConfig, ScorecardConfigError
from syriskmodels.contrib.pipeline import ScorecardArtifacts, run_pipeline
from syriskmodels.contrib.var_select import risk_trends_consistency
from syriskmodels.scorecard import woebin


# 旧 build_scorecard 的 20 个命名参数默认值（sample_df 除外）。
_LEGACY_DEFAULTS = {
    'features': None,
    'target': None,
    'train_filter': None,
    'oot_filter': None,
    'output_excel_file': None,
    'variable_iv_limit': 0.02,
    'sample_stat_group_fields': None,
    'alternative_target': None,
    'regression_p_limit': 0.05,
    'random_test_set': 0.2,
    'special_values': None,
    'binning_methods': None,
    'binning_kwargs': None,
    'cv': None,
    'base_points': 600,
    'base_odds': 50,
    'pdo': 20,
    'compare_model_fields': None,
    'random_state': 0,
    'risk_consistency_dataset': 'valid',
}


def build_scorecard(sample_df,
                    features,
                    target,
                    train_filter,
                    oot_filter,
                    output_excel_file,
                    variable_iv_limit=0.02,
                    sample_stat_group_fields=None,
                    alternative_target=None,
                    regression_p_limit=0.05,
                    random_test_set=0.2,
                    special_values=None,
                    binning_methods=None,
                    binning_kwargs=None,
                    cv=None,
                    base_points=600,
                    base_odds=50,
                    pdo=20,
                    compare_model_fields=None,
                    random_state=0,
                    risk_consistency_dataset='valid',
                    config=None):
    """评分卡流水线（薄适配器）。

    Args:
        sample_df: 样本数据。
        features: 特征列；空序列表示取 ``sample_df`` 除 target 外的全部列。
        target: 目标列名。
        train_filter, oot_filter: 返回布尔 Series/数组的样本筛选函数。
        output_excel_file: Excel 输出路径；None 则不写 Excel。
        variable_iv_limit: IV 初筛阈值（0 <= v < 1）。
        sample_stat_group_fields: 样本统计分组列（None 不分组）。
        alternative_target: 其他标签列（逗号 list 或字符串）。
        regression_p_limit: 精调 p 值阈值（0 < v < 1）。
        random_test_set: 验证集比例（0 <= v < 1）。
        special_values: 透传给 woebin 的特殊值。
        binning_methods: 分箱方法序列；None → ``('quantile', 'tree')``。
        binning_kwargs: 透传给 woebin 的关键字参数。
        cv: 交叉验证折数 / 分组列名 / splitter；None → 3。
        base_points, base_odds, pdo: 评分卡转换参数。
        compare_model_fields: swap 分析的对比模型列。
        random_state: 随机种子（验证集抽样流与旧实现一致）。
        risk_consistency_dataset: ``'valid'``（默认，验证集）或 ``'oot'``；
            ``'oot'`` 会把样本外信息带入特征选择环节，运行时会显式告警。
        config: 可选 :class:`ScorecardConfig`。提供时其余参数必须保持默认值
            （未提供的传 None），否则抛 :class:`ScorecardConfigError`。

    Returns:
        :class:`ScorecardArtifacts`（0.3.x 返回 None；忽略返回值的旧调用不受影响）。
    """
    if config is not None:
        if not isinstance(config, ScorecardConfig):
            raise ScorecardConfigError('config 必须是 ScorecardConfig 或 None')
        provided = {
            'features': features, 'target': target,
            'train_filter': train_filter, 'oot_filter': oot_filter,
            'output_excel_file': output_excel_file,
            'variable_iv_limit': variable_iv_limit,
            'sample_stat_group_fields': sample_stat_group_fields,
            'alternative_target': alternative_target,
            'regression_p_limit': regression_p_limit,
            'random_test_set': random_test_set,
            'special_values': special_values,
            'binning_methods': binning_methods,
            'binning_kwargs': binning_kwargs,
            'cv': cv, 'base_points': base_points, 'base_odds': base_odds,
            'pdo': pdo, 'compare_model_fields': compare_model_fields,
            'random_state': random_state,
            'risk_consistency_dataset': risk_consistency_dataset,
        }
        conflicts = []
        for name, value in provided.items():
            default = _LEGACY_DEFAULTS[name]
            if value is None:
                same = default is None
            elif isinstance(value, (list, tuple)) and isinstance(default, (list, tuple)):
                same = list(value) == list(default)
            else:
                same = value == default
            if not same:
                conflicts.append(name)
        if conflicts:
            raise ScorecardConfigError(
                'config 非 None 时，其余参数必须保持默认值；冲突参数: '
                + ', '.join(conflicts))
        cfg = config
    else:
        cfg = ScorecardConfig(
            features=() if features is None else features,
            target=target,
            train_filter=train_filter,
            oot_filter=oot_filter,
            output_excel_file=output_excel_file,
            variable_iv_limit=variable_iv_limit,
            sample_stat_group_fields=sample_stat_group_fields,
            alternative_target=alternative_target,
            regression_p_limit=regression_p_limit,
            random_test_set=random_test_set,
            special_values=special_values,
            binning_methods=(('quantile', 'tree')
                             if binning_methods is None else binning_methods),
            binning_kwargs={} if binning_kwargs is None else binning_kwargs,
            cv=cv,
            base_points=base_points,
            base_odds=base_odds,
            pdo=pdo,
            compare_model_fields=compare_model_fields,
            random_state=random_state,
            risk_consistency_dataset=risk_consistency_dataset,
        )

    # consistency_fn 在运行时读模块全局 -> monkeypatch 仍生效（B-10 契约）
    return run_pipeline(
        sample_df, cfg,
        consistency_fn=risk_trends_consistency,
        binning_fn=woebin,
    )
