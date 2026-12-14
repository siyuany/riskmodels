# -*- encoding: utf-8 -*-
"""W3 架构 Phase 1：``ScorecardConfig`` 与评分卡管线的配置错误。

``ScorecardConfig`` 是 :func:`syriskmodels.contrib.build_scorecard.build_scorecard`
的不可变配置对象；21 个旧参数（含 ``sample_df``）中除 ``sample_df`` 外的
20 个字段逐项对齐旧签名（见 docs/plans/w3-architecture.md §3.3.1）。
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from numbers import Real
from types import MappingProxyType
from typing import Any, Callable, Literal, Mapping

import pandas as pd


class ScorecardConfigError(AssertionError, ValueError):
    """配置 / 数据契约错误。

    同时继承 ``AssertionError`` 与 ``ValueError``：旧实现用裸 ``assert``
    做校验，用户代码可能写了 ``except AssertionError``；两类 except 都
    继续有效。也修复了 ``python -O`` 下 assert 被移除导致校验失效的问题。
    """


class NoSampleError(ScorecardConfigError):
    """训练集或 OOT 为空。"""


class NoVariableSelectedError(ScorecardConfigError):
    """初筛 / 趋势一致性 / stepwise / 精调之后没有可用变量。"""

    def __init__(self, stage: str, n_before: int, n_after: int = 0):
        self.stage = stage
        self.n_before = int(n_before)
        self.n_after = int(n_after)
        super().__init__(
            f'变量筛选后没有可用变量（stage={stage}，n_before={n_before}，'
            f'n_after={n_after}）。可放宽 variable_iv_limit 或更换特征后重试。'
        )


_LEGACY_PARAM_NAMES = (
    'features', 'target', 'train_filter', 'oot_filter', 'output_excel_file',
    'variable_iv_limit', 'sample_stat_group_fields', 'alternative_target',
    'regression_p_limit', 'random_test_set', 'special_values',
    'binning_methods', 'binning_kwargs', 'cv', 'base_points', 'base_odds',
    'pdo', 'compare_model_fields', 'random_state', 'risk_consistency_dataset',
)


def _as_str_tuple(value, name: str) -> tuple[str, ...] | None:
    """None → None；str → 1 元组；其余转 tuple 并检查元素是 str。"""
    if value is None:
        return None
    if isinstance(value, str):
        return (value,)
    if not isinstance(value, (tuple, list)):
        raise ScorecardConfigError(f'{name} 必须是字符串或字符串序列，得到 {type(value).__name__}')
    out = tuple(value)
    if any(not isinstance(v, str) for v in out):
        raise ScorecardConfigError(f'{name} 的元素必须都是字符串')
    return out


@dataclass(frozen=True)
class ScorecardConfig:
    """build_scorecard 的不可变配置（§3.3.1）。"""

    # ---- 数据契约（原本是位置参数） ----
    features: tuple[str, ...] = ()
    target: str = ''
    train_filter: Callable[[pd.DataFrame], pd.Series] | None = None
    oot_filter: Callable[[pd.DataFrame], pd.Series] | None = None
    output_excel_file: str | None = None

    # ---- 超参（默认值 = 旧签名） ----
    variable_iv_limit: float = 0.02
    sample_stat_group_fields: tuple[str, ...] | None = None
    alternative_target: tuple[str, ...] | None = None
    regression_p_limit: float = 0.05
    random_test_set: float = 0.2
    special_values: tuple | dict | None = None
    binning_methods: tuple[str, ...] = ('quantile', 'tree')
    binning_kwargs: Mapping[str, Any] = field(
        default_factory=lambda: MappingProxyType({}))
    stepwise_kwargs: Mapping[str, Any] = field(
        default_factory=lambda: MappingProxyType({}))
    cv: int | str | None = None
    base_points: int = 600
    base_odds: int = 50
    pdo: int = 20
    compare_model_fields: tuple[str, ...] | None = None
    random_state: int = 0
    risk_consistency_dataset: Literal['valid', 'oot'] = 'valid'

    # ---- 行为开关（新增） ----
    mutate_input: bool = False
    plot_dir: str | None = 'pic'
    max_finetune_rounds: int | None = None
    stability: Any = None
    monitor_output_dir: str = 'dist'

    def __post_init__(self) -> None:  # noqa: C901 - 配置校验集中在一处
        # 规范化序列类型（用户通常传 list / str）
        if isinstance(self.features, str):
            object.__setattr__(self, 'features', (self.features,))
        elif self.features is None:
            object.__setattr__(self, 'features', ())
        else:
            object.__setattr__(self, 'features', tuple(self.features))

        for name in ('sample_stat_group_fields', 'alternative_target',
                     'compare_model_fields'):
            object.__setattr__(self, name, _as_str_tuple(getattr(self, name), name))

        # 数据契约
        if any(not isinstance(v, str) for v in self.features):
            raise ScorecardConfigError('features 的元素必须都是字符串')
        if not isinstance(self.target, str) or not self.target.strip():
            raise ScorecardConfigError('target 必须是非空字符串（必填）')
        if not callable(self.train_filter):
            raise ScorecardConfigError('train_filter 必须是可调用对象（必填）')
        if not callable(self.oot_filter):
            raise ScorecardConfigError('oot_filter 必须是可调用对象（必填）')

        if self.output_excel_file is not None:
            if not isinstance(self.output_excel_file, (str, os.PathLike)):
                raise ScorecardConfigError('output_excel_file 必须是 str 或 None')
            path = os.fspath(self.output_excel_file)
            object.__setattr__(self, 'output_excel_file', path)
            if path and not os.path.isdir(os.path.dirname(os.path.abspath(path))):
                raise ScorecardConfigError(
                    f'output_excel_file 的父目录不存在：{path}')

        # 数值范围
        if not isinstance(self.variable_iv_limit, Real) or not (0.0 <= self.variable_iv_limit < 1.0):
            raise ScorecardConfigError('variable_iv_limit 必须满足 0.0 <= v < 1.0')
        if not isinstance(self.regression_p_limit, Real) or not (0.0 < self.regression_p_limit < 1.0):
            raise ScorecardConfigError('regression_p_limit 必须满足 0.0 < v < 1.0')
        if not isinstance(self.random_test_set, Real) or not (0.0 <= self.random_test_set < 1.0):
            raise ScorecardConfigError('random_test_set 必须满足 0.0 <= v < 1.0')
        for name in ('base_points', 'base_odds', 'pdo'):
            value = getattr(self, name)
            if not isinstance(value, Real) or value <= 0:
                raise ScorecardConfigError(f'{name} 必须 > 0')
        if isinstance(self.random_state, bool) or not isinstance(self.random_state, (int,)):
            raise ScorecardConfigError('random_state 必须是非负整数')
        if self.random_state < 0:
            raise ScorecardConfigError('random_state 必须 >= 0')

        # 分箱方法
        methods = tuple(self.binning_methods) if self.binning_methods is not None else ()
        if not methods:
            raise ScorecardConfigError('binning_methods 不能为空')
        if any(not isinstance(m, str) for m in methods):
            raise ScorecardConfigError('binning_methods 的元素必须都是字符串')
        if methods[0] not in ('quantile', 'hist'):
            raise ScorecardConfigError(
                "binning_methods 首元素必须是 'quantile' 或 'hist'")
        if any(m not in ('tree', 'chi2') for m in methods[1:]):
            raise ScorecardConfigError(
                "binning_methods 除首元素外只能是 'tree' 或 'chi2'")
        object.__setattr__(self, 'binning_methods', methods)

        # kwargs 映射 → 只读副本
        for name in ('binning_kwargs', 'stepwise_kwargs'):
            value = getattr(self, name)
            if value is None:
                value = {}
            if not isinstance(value, Mapping):
                raise ScorecardConfigError(f'{name} 必须是 Mapping')
            object.__setattr__(self, name, MappingProxyType(dict(value)))

        # cv：None（默认→3）/ 整数 >=2 / 字符串（分组列）/ 带 split 的对象
        if self.cv is not None:
            if isinstance(self.cv, bool):
                raise ScorecardConfigError('cv 不能是 bool')
            if isinstance(self.cv, int):
                if self.cv < 2:
                    raise ScorecardConfigError('cv 为整数时必须 >= 2')
            elif isinstance(self.cv, str):
                if not self.cv:
                    raise ScorecardConfigError('cv 为字符串时不能为空')
            elif not hasattr(self.cv, 'split'):
                raise ScorecardConfigError(
                    'cv 必须是 None、>=2 的整数、列名字符串或带 split 的对象')

        if self.risk_consistency_dataset not in ('valid', 'oot'):
            raise ScorecardConfigError(
                "risk_consistency_dataset 必须是 'valid' 或 'oot'")

        if not isinstance(self.mutate_input, bool):
            raise ScorecardConfigError('mutate_input 必须是 bool')
        if self.plot_dir is not None:
            if isinstance(self.plot_dir, os.PathLike):
                object.__setattr__(self, 'plot_dir', os.fspath(self.plot_dir))
            if not isinstance(self.plot_dir, str) or not self.plot_dir:
                raise ScorecardConfigError('plot_dir 必须是 None 或非空字符串')
        if self.max_finetune_rounds is not None:
            if isinstance(self.max_finetune_rounds, bool) or not isinstance(self.max_finetune_rounds, int) \
                    or self.max_finetune_rounds < 1:
                raise ScorecardConfigError('max_finetune_rounds 必须是 None 或 >= 1 的整数')
        if not isinstance(self.monitor_output_dir, str) or not self.monitor_output_dir:
            raise ScorecardConfigError('monitor_output_dir 必须是非空字符串')

    def to_legacy_kwargs(self) -> dict[str, Any]:
        """还原成旧 ``build_scorecard`` 的 20 个命名参数（不含 sample_df）。"""
        return {
            'features': list(self.features),
            'target': self.target,
            'train_filter': self.train_filter,
            'oot_filter': self.oot_filter,
            'output_excel_file': self.output_excel_file,
            'variable_iv_limit': self.variable_iv_limit,
            'sample_stat_group_fields': (
                list(self.sample_stat_group_fields)
                if self.sample_stat_group_fields is not None else None),
            'alternative_target': (
                list(self.alternative_target)
                if self.alternative_target is not None else None),
            'regression_p_limit': self.regression_p_limit,
            'random_test_set': self.random_test_set,
            'special_values': self.special_values,
            'binning_methods': list(self.binning_methods),
            'binning_kwargs': dict(self.binning_kwargs),
            'cv': self.cv,
            'base_points': self.base_points,
            'base_odds': self.base_odds,
            'pdo': self.pdo,
            'compare_model_fields': (
                list(self.compare_model_fields)
                if self.compare_model_fields is not None else None),
            'random_state': self.random_state,
            'risk_consistency_dataset': self.risk_consistency_dataset,
        }
