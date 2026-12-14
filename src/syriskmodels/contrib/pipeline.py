# -*- encoding: utf-8 -*-
"""W3 架构 Phase 2：``build_scorecard`` 的分阶段管线（§3.1 S1–S16）。

阶段是纯函数：显式输入 → 显式输出；``run_pipeline`` 只负责串联。
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

import syriskmodels.logging as logging
from syriskmodels.contrib.config import (
    NoSampleError,
    NoVariableSelectedError,
    ScorecardConfig,
    ScorecardConfigError,
)
from syriskmodels.evaluate import gains_table, model_eval, psi, swap_analysis_simple
from syriskmodels.models import group_split_cv, stepwise_lr
from syriskmodels.scorecard import (
    make_scorecard,
    sc_bins_to_df,
    woebin,
    woebin_ply,
    woebin_psi,
)
from syriskmodels.utils import sample_stats


@dataclass(frozen=True)
class SplitResult:
    """S3 样本切分结果。"""

    train: pd.DataFrame
    valid: pd.DataFrame
    oot: pd.DataFrame
    flags: pd.Series
    consistency: pd.DataFrame
    rand: pd.Series | None = None


@dataclass(frozen=True)
class ScorecardArtifacts:
    """S16 完成后返回的完整产物。"""

    config: ScorecardConfig
    features: tuple[str, ...]
    split: SplitResult
    sample_stats: dict[str, pd.DataFrame]
    bins: dict[str, pd.DataFrame]
    woe_df: pd.DataFrame
    iv_df: pd.DataFrame
    selected_variables: tuple[str, ...]
    steps_selected: dict[str, tuple[str, ...]]
    model_result: Any
    coef: dict[str, float]
    vif: pd.DataFrame
    scorecard: pd.DataFrame
    scored_sample: pd.DataFrame
    perf: pd.DataFrame
    gains: dict[str, pd.DataFrame]
    psi: pd.DataFrame
    swap: dict[str, pd.DataFrame]
    stability: Any
    excel_path: Path | None
    plot_paths: tuple[Path, ...]


def _group_fields(df: pd.DataFrame, cfg: ScorecardConfig) -> list[str]:
    if cfg.sample_stat_group_fields is None:
        return []
    return [f for f in cfg.sample_stat_group_fields if f in df.columns]


# ---------------------------------------------------------------------------
# S1–S4
# ---------------------------------------------------------------------------
def check_data_contract(df: pd.DataFrame, cfg: ScorecardConfig) -> tuple[str, ...]:
    """S1：target 必须存在；features 取与 df 列的交集（稳定保序），空则全列。"""
    if cfg.target not in df.columns:
        raise ScorecardConfigError(f'数据集中不存在目标字段{cfg.target}')

    if cfg.features:
        present = [f for f in cfg.features if f in df.columns]
        missing = [f for f in cfg.features if f not in df.columns]
        if missing:
            logging.warn('build_scorecard: 以下特征列不在数据集中，已忽略: %s',
                         ', '.join(missing))
        if not present:
            raise ScorecardConfigError(
                'features 与数据集列的交集为空，没有可用特征')
        features = tuple(dict.fromkeys(present))
    else:
        features = tuple(c for c in df.columns if c != cfg.target)
        if not features:
            raise ScorecardConfigError('features 为空且数据集中没有可用特征')
    return features


def compute_sample_stats(df: pd.DataFrame, cfg: ScorecardConfig) -> dict[str, pd.DataFrame]:
    """S2：按分组字段统计（字段交集为空时返回空 dict，不抛）。"""
    out: dict[str, pd.DataFrame] = {}
    for field in _group_fields(df, cfg):
        out[field] = df.groupby(field).apply(sample_stats, target=cfg.target)
    return out


def split_samples(df: pd.DataFrame, cfg: ScorecardConfig) -> SplitResult:
    """S3：按 train_filter / oot_filter / random_test_set 切分。

    不修改入参 df。``consistency`` 按 ``risk_consistency_dataset`` 的语义
    取自 valid / oot（valid 为空时回退 train 并告警）。
    """
    train_mask = np.asarray(cfg.train_filter(df), dtype=bool)
    oot_mask = np.asarray(cfg.oot_filter(df), dtype=bool)
    flags = pd.Series(
        np.where(train_mask, '01_train', np.where(oot_mask, '03_oot', '')),
        index=df.index, name='_train_test_flag_', dtype=object,
    )
    rand = None
    if cfg.random_test_set:
        rng = np.random.default_rng(cfg.random_state)
        rand = pd.Series(rng.random(len(df)), index=df.index, name='_rand_')
        cond = (flags == '01_train').to_numpy() & (rand.to_numpy() < cfg.random_test_set)
        flags = flags.mask(cond, '02_test')

    flagged = df.copy()
    flagged['_train_test_flag_'] = flags.to_numpy()
    if rand is not None:
        flagged['_rand_'] = rand.to_numpy()

    target_ok = flagged[cfg.target].isin([0, 1]).to_numpy()
    flag_values = flags.to_numpy()

    def _slice(code: str) -> pd.DataFrame:
        return flagged[(flag_values == code) & target_ok].copy().reset_index(drop=True)

    train = _slice('01_train')
    valid = _slice('02_test')
    oot = _slice('03_oot')

    if len(train) == 0:
        raise NoSampleError('训练集为空（train_filter 未命中或 target 不在 [0,1]）')
    if len(oot) == 0:
        raise NoSampleError('OOT 为空（oot_filter 未命中或 target 不在 [0,1]）')

    if cfg.risk_consistency_dataset == 'oot':
        msg = ("build_scorecard: risk_consistency_dataset='oot' —— 变量筛选"
               '使用 OOT 数据，样本外信息进入特征选择环节，模型效果与 PSI '
               "评估将偏乐观（B-10）。如无业务明确要求，请使用默认 'valid'。")
        logging.warn(msg)
        warnings.warn(msg, UserWarning, stacklevel=2)
        consistency = oot
    else:
        consistency = valid
        if len(consistency) == 0:
            logging.warn(
                'build_scorecard: 验证集（02_test）为空（random_test_set=0 或'
                '无命中样本），风险趋势一致性筛选回退使用训练集；'
                '该筛选对训练集近似恒通过，等价于不做趋势筛选。')
            consistency = train

    return SplitResult(train=train, valid=valid, oot=oot, flags=flags,
                       consistency=consistency, rand=rand)


def fit_binning(split: SplitResult, cfg: ScorecardConfig, features=None, *,
                binning_fn: Callable | None = None):
    """S4：分箱；``binning_fn`` 默认是 scorecard.woebin，可注入。"""
    if binning_fn is None:
        binning_fn = woebin
    if features is None:
        features = cfg.features
    bins = binning_fn(
        split.train,
        x=list(features),
        y=cfg.target,
        special_values=cfg.special_values,
        methods=list(cfg.binning_methods),
        **dict(cfg.binning_kwargs),
    )
    woe_df, iv_df = sc_bins_to_df(bins)
    return bins, woe_df, iv_df


# ---------------------------------------------------------------------------
# S5–S8
# ---------------------------------------------------------------------------
def filter_by_iv(iv_df: pd.DataFrame, cfg: ScorecardConfig) -> tuple[str, ...]:
    """S5：IV 阈值 + 单调性初筛。空 → ``NoVariableSelectedError``。"""
    selected = iv_df[
        (iv_df['IV'] > cfg.variable_iv_limit)
        & iv_df['单调性'].isin(['increasing', 'decreasing'])
    ].index.tolist()
    if not selected:
        raise NoVariableSelectedError('initial_filter', len(iv_df), 0)
    return tuple(selected)


def select_by_trend_consistency(consistency_df, bins, selected, target, *,
                                consistency_fn) -> tuple[str, ...]:
    """S6：趋势一致性筛选；``consistency_fn`` 由调用方注入（保 monkeypatch 点）。"""
    result = consistency_fn(
        consistency_df,
        sc_bins={v: bins[v] for v in selected},
        target=target,
    )
    selected_out = tuple(k for k, v in result.items() if v == 1.0)
    if not selected_out:
        raise NoVariableSelectedError('trend_consistency', len(selected), 0)
    return selected_out


def _prepare_train_woe(train: pd.DataFrame, bins, selected, target: str) -> pd.DataFrame:
    train_X = woebin_ply(train[list(selected)], bins, value='woe')
    train_X = train_X.copy()
    train_X[target] = train[target].to_numpy()
    return train_X


def run_stepwise(train: pd.DataFrame, bins, selected, target: str, cfg: ScorecardConfig,
                 *, train_woe: pd.DataFrame | None = None):
    """S7：逐步回归；返回带 ``_woe`` 后缀的入选变量。"""
    selected = list(selected)
    train_X = (train_woe if train_woe is not None
               else _prepare_train_woe(train, bins, selected, target))
    x_cols = [f + '_woe' for f in selected]

    if cfg.cv is None:
        cv_arg: Any = 3
    elif isinstance(cfg.cv, str):
        cv_arg = (lambda col=cfg.cv: group_split_cv(train[col]))
    else:
        cv_arg = cfg.cv

    call_kwargs: dict[str, Any] = {
        'x': x_cols,
        'cv': cv_arg,
        'max_num_features': 30,
    }
    call_kwargs.update(dict(cfg.stepwise_kwargs))
    _, selected_out = stepwise_lr(train_X, target, **call_kwargs)
    selected_out = tuple(selected_out)
    if not selected_out:
        raise NoVariableSelectedError('stepwise', len(selected), 0)
    return selected_out


def fine_tune_glm(train_woe: pd.DataFrame, selected, target: str,
                  cfg: ScorecardConfig):
    """S8：GLM 精调（系数方向 / p 值）；剩 0 个变量 → ``NoVariableSelectedError``。"""
    selected = list(selected)
    n_before = len(selected)
    limit = cfg.max_finetune_rounds if cfg.max_finetune_rounds is not None else n_before
    lr_model_result = None

    for _ in range(limit):
        X = train_woe[selected].copy()
        X = sm.add_constant(X)
        lr_model_result = sm.GLM(
            endog=train_woe[target], exog=X, family=sm.families.Binomial()
        ).fit()

        coef_params = lr_model_result.params.iloc[1:]
        coef_pvalues = lr_model_result.pvalues.iloc[1:]
        if np.any(coef_params > 0) or np.any(coef_pvalues > cfg.regression_p_limit):
            t_values = lr_model_result.tvalues.iloc[1:]
            rm_var = t_values.index[t_values == t_values.max()].item()
            selected.remove(rm_var)
            if not selected:
                raise NoVariableSelectedError('finetune', n_before, 0)
        else:
            break
    else:
        logging.warn('build_scorecard: 精调达到 max_finetune_rounds=%s 上限，'
                     '继续使用当前模型', limit)
        # cap 命中时最后一轮可能刚删掉一个变量：此时 lr_model_result 是
        # 删除前的模型，和 selected 不一致。用最终 selected 重新 fit 一次，
        # 保证返回的 (model_result, selected) 形状一致。
        X = sm.add_constant(train_woe[selected].copy())
        lr_model_result = sm.GLM(
            endog=train_woe[target], exog=X, family=sm.families.Binomial()
        ).fit()

    return lr_model_result, tuple(selected)


def compute_vif(X: pd.DataFrame, selected) -> pd.DataFrame:
    """S9：VIF（用 add_constant 后的矩阵，索引 +1 跳过截距列）。"""
    vif = {}
    X_arr = X.to_numpy()
    for idx, feature in enumerate(X.columns[1:].tolist()):
        vif[feature] = variance_inflation_factor(X_arr, idx + 1)
    out = pd.Series(vif).rename('VIF').to_frame()
    return out.loc[list(selected), ]


def build_scorecard_table(bins, coef, cfg: ScorecardConfig) -> pd.DataFrame:
    """S10：评分卡转换。"""
    return make_scorecard(
        bins, coef,
        base_points=cfg.base_points,
        base_odds=cfg.base_odds,
        pdo=cfg.pdo,
    )


def score_samples(df: pd.DataFrame, bins, selected, model_result,
                  cfg: ScorecardConfig) -> pd.DataFrame:
    """S11：全样本打分（返回副本，含 ``prob`` / ``score``）。"""
    out = df.copy()
    raw_features = [v[:-4] for v in selected]
    all_sample_X = woebin_ply(out[raw_features], bins)
    all_sample_X = all_sample_X[list(selected)]
    all_sample_X = sm.add_constant(all_sample_X)
    out['prob'] = model_result.predict(all_sample_X)

    A = cfg.pdo / np.log(2)
    B = cfg.base_points - A * np.log(cfg.base_odds)
    out['score'] = np.round(
        A * np.log((1 - out['prob']) / out['prob']) + B)
    return out


# ---------------------------------------------------------------------------
# S12–S15
# ---------------------------------------------------------------------------
def _gains_tables(df_scored: pd.DataFrame, cfg: ScorecardConfig):
    target = cfg.target
    flag = df_scored['_train_test_flag_']

    train_df = df_scored[(flag == '01_train') & df_scored[target].isin([0, 1])]
    _, breaks = gains_table(train_df[target], train_df['score'], return_breaks=True)
    breaks[0] = -np.inf
    breaks[-1] = np.inf

    gains = {'train': gains_table(train_df[target], train_df['score'], breaks=breaks)}
    if cfg.random_test_set:
        test_df = df_scored[(flag == '02_test') & df_scored[target].isin([0, 1])]
        gains['test'] = gains_table(test_df[target], test_df['score'], breaks=breaks)
    oot_df = df_scored[(flag == '03_oot') & df_scored[target].isin([0, 1])]
    gains['oot'] = gains_table(oot_df[target], oot_df['score'], breaks=breaks)
    return gains


def evaluate_performance(df_scored: pd.DataFrame, cfg: ScorecardConfig):
    """S12：分组效果评估 + gains tables（train/test/oot）。"""
    perf = df_scored.groupby('_train_test_flag_').apply(
        model_eval, target=cfg.target, pred='prob')
    gains = _gains_tables(df_scored, cfg)
    return perf, gains


def evaluate_psi(train, oot, bins, selected, gains, cfg: ScorecardConfig) -> pd.DataFrame:
    """S13：复用 woebin_psi 与 evaluate.psi 计算变量与模型分数 PSI。"""
    var_psi = woebin_psi(
        train, oot,
        bins={k: v for k, v in bins.items() if k + '_woe' in selected},
    )
    model_psi = pd.DataFrame({
        'variable': 'model_score',
        'bin': gains['train'].index,
        'base_distr': gains['train']['TotalPercent'],
        'cmp_distr': gains['oot']['TotalPercent'],
    }).assign(psi=lambda x: psi(x['base_distr'], x['cmp_distr']))
    return pd.concat([var_psi, model_psi], ignore_index=True)


def run_swap(df_scored: pd.DataFrame, cfg: ScorecardConfig) -> dict[str, pd.DataFrame]:
    """S14：swap 分析（compare_model_fields 为空则返回空 dict）。"""
    out: dict[str, pd.DataFrame] = {}
    for model in (cfg.compare_model_fields or ()):
        if model not in df_scored.columns:
            logging.warn('build_scorecard: compare_model_fields 中的列不存在，'
                         '已跳过该对比模型: %s', model)
            continue
        logging.info('新模型 vs %s', model.upper())
        swap_tbl = swap_analysis_simple(
            df_scored,
            benchmark_model='score',
            challenger_model=model,
            target_col=cfg.target,
            reject_ratio=0.2,
        )
        out[model] = swap_tbl
        logging.info('%s', swap_tbl)
    return out


def evaluate_stability(df_scored: pd.DataFrame, bins, cfg: ScorecardConfig,
                       *, base_df=None):
    """S15：稳定性监控（Phase 6）。

    ``cfg.stability is None`` 时直接返回 None（默认路径不产生任何文件）。
    否则调用 ``stability.compute_stability``，并把 ``monitor.json`` 写到
    ``cfg.monitor_output_dir/stability/<run_id>/``（§3.5.4）。
    ``base_df`` 必须是已打分数据（含 score_col / target_col / time_col）；
    ``base='train'`` 时 run_pipeline 传已打分的训练子集。
    """
    if cfg.stability is None:
        return None

    from syriskmodels.stability import (
        StabilityConfig,
        compute_stability,
        write_monitor_report,
    )

    stab_cfg = cfg.stability
    if not isinstance(stab_cfg, StabilityConfig):
        raise ScorecardConfigError('stability 必须是 StabilityConfig 或 None')

    # §3.5.2：StabilityConfig.target_col 默认来自 ScorecardConfig.target。
    # 默认值 'target' 视为未显式指定；替换为 scorecard 的 target。
    if stab_cfg.target_col == 'target' and cfg.target != 'target':
        stab_cfg = replace(stab_cfg, target_col=cfg.target)

    report = compute_stability(df_scored, bins, stab_cfg, base_df=base_df)

    # §3.5.4 产物落盘：<monitor_output_dir>/stability/<run_id>/monitor.json
    if cfg.monitor_output_dir:
        write_monitor_report(report, out_dir=cfg.monitor_output_dir)
    return report


# ---------------------------------------------------------------------------
# 编排
# ---------------------------------------------------------------------------
def run_pipeline(df: pd.DataFrame, cfg: ScorecardConfig, *,
                 consistency_fn=None, binning_fn=None) -> ScorecardArtifacts:
    """按 S1–S16 跑完整评分卡管线，返回 ``ScorecardArtifacts``。"""
    from syriskmodels.contrib.var_select import risk_trends_consistency

    if consistency_fn is None:
        consistency_fn = risk_trends_consistency
    if binning_fn is None:
        binning_fn = woebin

    # S1
    features = check_data_contract(df, cfg)
    # S2
    sample_stats_dict = compute_sample_stats(df, cfg)
    # S3
    split = split_samples(df, cfg)

    flagged = df.copy()
    flagged['_train_test_flag_'] = split.flags.to_numpy()
    if split.rand is not None:
        flagged['_rand_'] = split.rand.to_numpy()
    flag_stats = flagged.groupby('_train_test_flag_').apply(
        sample_stats, target=cfg.target)
    sample_stats_dict = dict(sample_stats_dict)
    sample_stats_dict['_train_test_flag_'] = flag_stats

    # S4
    bins, woe_df, iv_df = fit_binning(split, cfg, features=features,
                                       binning_fn=binning_fn)
    # S5
    selected_iv = filter_by_iv(iv_df, cfg)
    steps: dict[str, tuple[str, ...]] = {'initial_filter': selected_iv}
    # S6
    selected_trend = select_by_trend_consistency(
        split.consistency, bins, selected_iv, cfg.target,
        consistency_fn=consistency_fn)
    steps['trend_consistency'] = selected_trend
    # S7（train_woe 只构造一次：run_stepwise 复用，避免重复 woebin_ply）
    train_X = _prepare_train_woe(split.train, bins, selected_trend, cfg.target)
    selected_step = run_stepwise(split.train, bins, selected_trend, cfg.target, cfg,
                                 train_woe=train_X)
    steps['stepwise'] = selected_step

    # S8
    model_result, selected_final = fine_tune_glm(
        train_X, selected_step, cfg.target, cfg)
    steps['finetune'] = selected_final

    # S9
    X = sm.add_constant(train_X[list(selected_final)].copy())
    vif = compute_vif(X, selected_final)
    # S10
    coef = model_result.params.to_dict()
    scorecard = build_scorecard_table(bins, coef, cfg)
    # S11
    scored = score_samples(flagged, bins, selected_final, model_result, cfg)
    # S12
    perf, gains = evaluate_performance(scored, cfg)

    flag = scored['_train_test_flag_']
    train_scored = scored[(flag == '01_train') & scored[cfg.target].isin([0, 1])]
    oot_scored = scored[(flag == '03_oot') & scored[cfg.target].isin([0, 1])]
    # S13
    psi_df = evaluate_psi(train_scored, oot_scored, bins, selected_final,
                          gains, cfg)
    # S14
    swap = run_swap(scored, cfg)
    # S15 (default None = skip; base='train' 时用已打分的训练子集作基准期：
    # split.train 还没有 score/prob，不能直接给 compute_stability)
    train_scored_base = scored[
        (scored['_train_test_flag_'] == '01_train')
        & scored[cfg.target].isin([0, 1])
    ]
    stability = evaluate_stability(scored, bins, cfg, base_df=train_scored_base)

    artifacts = ScorecardArtifacts(
        config=cfg,
        features=features,
        split=split,
        sample_stats=sample_stats_dict,
        bins=bins,
        woe_df=woe_df,
        iv_df=iv_df,
        selected_variables=selected_final,
        steps_selected=steps,
        model_result=model_result,
        coef=coef,
        vif=vif,
        scorecard=scorecard,
        scored_sample=scored,
        perf=perf,
        gains=gains,
        psi=psi_df,
        swap=swap,
        stability=stability,
        excel_path=None,
        plot_paths=(),
    )

    # S16 报告写出
    excel_path = None
    if cfg.output_excel_file is not None:
        from syriskmodels.contrib.report import write_excel
        excel_path = write_excel(artifacts, cfg.output_excel_file)
    plot_paths: tuple[Path, ...] = ()
    if cfg.plot_dir is not None:
        from syriskmodels.contrib.report import write_woe_plots
        plot_paths = write_woe_plots(bins, selected_final, cfg.plot_dir)
    artifacts = replace(artifacts, excel_path=excel_path, plot_paths=plot_paths)

    # 兼容开关：写回调用方 df（默认不写）
    if cfg.mutate_input:
        warnings.warn(
            'build_scorecard: mutate_input=True 会把 _train_test_flag_/_rand_/'
            'prob/score 写回调用方 sample_df（0.3.x 的旧行为）；该开关将在 '
            '0.6.0 移除，请改用 artifacts.scored_sample。',
            DeprecationWarning, stacklevel=2)
        df['_train_test_flag_'] = split.flags.to_numpy()
        if split.rand is not None:
            df['_rand_'] = split.rand.to_numpy()
        df['prob'] = scored['prob'].to_numpy()
        df['score'] = scored['score'].to_numpy()

    # console 摘要（3 条）：其余输出走 logging.info
    print(f'selected variables: {",".join(selected_final)}')
    print(model_result.summary())
    print(psi_df)

    logging.info('build_scorecard: %s variables, excel=%s, plots=%d',
                 len(selected_final), excel_path, len(plot_paths))
    return artifacts
