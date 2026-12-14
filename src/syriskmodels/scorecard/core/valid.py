# -*- encoding: utf-8 -*-
"""W3 valid gate 的配置对象与校验（方法学 Phase 1）。

本模块只包含纯新增的配置数据结构、解析/校验与报告骨架，**不接入**
``woebin``（接线是后续卡）。字段与默认值对齐
``docs/plans/w3-methodology.md`` §3.1.4、§3.2.4、§3.3.5。
"""
from __future__ import annotations

import math
import numbers
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any, Optional

__all__ = [
    'ValidSpec',
    'WOESpec',
    'woebin_valid_report',
    'REPORT_COLUMNS',
    'VALID_REPORT_STATUSES',
    'GATE_CRITERIA',
    'PSI_MODES',
    'PSI_THRESHOLD_MODES',
    'VALID_ROLES',
    'UNSTABLE_POLICIES',
    'WOE_METHODS',
]

GATE_CRITERIA = ('joint_gate', 'min_iv')
PSI_MODES = ('none', 'post_merge', 'hard', 'soft')
PSI_THRESHOLD_MODES = ('fixed', 'auto')
VALID_ROLES = ('validation', 'oot')
UNSTABLE_POLICIES = ('flag', 'status')
WOE_METHODS = ('none', 'pseudo_count')

#: ``woebin_valid_report`` 的固定列（§3.1.4）
REPORT_COLUMNS = (
    'variable', 'window', 'status', 'n_train', 'n_valid',
    'n_bins_before', 'n_bins_after', 'iv_train', 'iv_valid', 'iv_ratio',
    'psi', 'trend', 'trend_status', 'valid_checks', 'action',
    'unstable_reason',
)

#: 报告 status 枚举（§3.1.4）
VALID_REPORT_STATUSES = ('OK', 'COARSENED', 'UNSTABLE', 'NO_VALID', 'SKIPPED')


# --------------------------------------------------------------------------- #
# 校验辅助
# --------------------------------------------------------------------------- #

def _check_bool(name: str, value: Any) -> None:
    if not isinstance(value, bool):
        raise ValueError(
            f'{name} 必须是 bool（True/False），收到 {value!r} '
            f'({type(value).__name__})')


def _check_enum(name: str, value: Any, allowed: tuple) -> None:
    if value not in allowed:
        allowed_text = ' / '.join(repr(v) for v in allowed)
        raise ValueError(
            f'{name} 必须是 {allowed_text} 之一，收到 {value!r}')


def _check_int(name: str, value: Any, *, ge: Optional[int] = None,
               le: Optional[int] = None) -> None:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(
            f'{name} 必须是整数，收到 {value!r} ({type(value).__name__})')
    if ge is not None and value < ge:
        raise ValueError(f'{name} 必须 >= {ge}，收到 {value!r}')
    if le is not None and value > le:
        raise ValueError(f'{name} 必须 <= {le}，收到 {value!r}')


def _check_real(name: str, value: Any, *, gt: Optional[float] = None,
                ge: Optional[float] = None, lt: Optional[float] = None,
                le: Optional[float] = None) -> None:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(
            f'{name} 必须是数值，收到 {value!r} ({type(value).__name__})')
    if not math.isfinite(float(value)):
        raise ValueError(f'{name} 必须是有限数值，收到 {value!r}')
    if gt is not None and not value > gt:
        raise ValueError(f'{name} 必须 > {gt}，收到 {value!r}')
    if ge is not None and not value >= ge:
        raise ValueError(f'{name} 必须 >= {ge}，收到 {value!r}')
    if lt is not None and not value < lt:
        raise ValueError(f'{name} 必须 < {lt}，收到 {value!r}')
    if le is not None and not value <= le:
        raise ValueError(f'{name} 必须 <= {le}，收到 {value!r}')


# --------------------------------------------------------------------------- #
# WOESpec
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class WOESpec:
    """WOE 平滑配置（§3.3.5）。

    Phase 1 只落配置对象与校验；``compute_woe_iv`` 的 ``pseudo_count``
    实现属于 Phase 2。默认 ``method='none'``：不改 0.3.1 行为。
    """

    method: str = 'none'
    strength: float = 1.0
    cap: Optional[float] = None
    in_search: Optional[bool] = None
    min_bin_count: int = 0
    drop_empty_bins: bool = False

    def __post_init__(self) -> None:
        _check_enum('method', self.method, WOE_METHODS)
        _check_real('strength', self.strength, gt=0, le=100)
        if self.strength > 10:
            warnings.warn(
                f"WOESpec: strength={self.strength!r} > 10（强收缩），"
                '会把 WOE 明显压向 0；请确认这是有意设置',
                UserWarning, stacklevel=2)
        if self.cap is not None:
            _check_real('cap', self.cap, gt=0)
            if self.method != 'pseudo_count':
                raise ValueError(
                    "cap 只允许与 method='pseudo_count' 一起使用；"
                    f"当前 method={self.method!r}")
        if self.in_search is not None:
            _check_bool('in_search', self.in_search)
        _check_int('min_bin_count', self.min_bin_count, ge=0)
        _check_bool('drop_empty_bins', self.drop_empty_bins)

    @property
    def effective_in_search(self) -> bool:
        """``in_search=None`` 时的 auto 规则：method 非 none 则为 True。"""
        if self.in_search is None:
            return self.method != 'none'
        return bool(self.in_search)

    @classmethod
    def parse(cls, value: Any = None) -> 'WOESpec':
        """解析 ``None`` / dict / ``WOESpec``；未知字段或非法值报错。"""
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        if isinstance(value, Mapping):
            allowed = {f.name for f in fields(cls)}
            unknown = sorted(set(value) - allowed)
            if unknown:
                raise ValueError(
                    f'WOESpec 未知字段 {unknown!r}；允许的字段: '
                    f'{sorted(allowed)}')
            return cls(**dict(value))
        raise ValueError(
            f'WOESpec 需要 dict、WOESpec 或 None，收到 '
            f'{type(value).__name__}: {value!r}')


# --------------------------------------------------------------------------- #
# ValidSpec
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class ValidSpec:
    """验证集 gate 的配置（§3.1.4 / §3.2.4）。

    默认全部取 #3 计划的推荐默认值；``enabled`` 的默认 True 仅在
    ``woebin`` 同时收到非空 ``valid`` 时才有意义（``valid=None`` 时不启用），
    本模块不做接线。
    """

    enabled: bool = True
    gate_criterion: str = 'joint_gate'
    psi_mode: str = 'post_merge'
    psi_soft: float = 0.10
    psi_hard: float = 0.25
    psi_threshold: str = 'fixed'
    psi_include_special: bool = False
    psi_lambda: float = 1.0
    iv_ratio_min: float = 0.5
    trend_min: float = 0.8
    min_bins: int = 2
    max_valid_checks: int = 2
    valid_min_rows: int = 500
    valid_role: str = 'validation'
    unstable_policy: str = 'flag'
    include_special: bool = False
    bootstrap: int = 0
    crossfit: int = 0

    def __post_init__(self) -> None:
        _check_bool('enabled', self.enabled)
        _check_enum('gate_criterion', self.gate_criterion, GATE_CRITERIA)
        _check_enum('psi_mode', self.psi_mode, PSI_MODES)
        _check_enum('psi_threshold', self.psi_threshold, PSI_THRESHOLD_MODES)
        _check_enum('valid_role', self.valid_role, VALID_ROLES)
        _check_enum('unstable_policy', self.unstable_policy,
                    UNSTABLE_POLICIES)

        _check_real('psi_soft', self.psi_soft, gt=0, lt=1)
        _check_real('psi_hard', self.psi_hard, gt=0, le=1)
        if self.psi_soft > self.psi_hard:
            raise ValueError(
                f'psi_soft 必须 <= psi_hard，收到 psi_soft={self.psi_soft!r}, '
                f'psi_hard={self.psi_hard!r}')
        _check_real('psi_lambda', self.psi_lambda, ge=0)
        _check_real('iv_ratio_min', self.iv_ratio_min, ge=0)
        _check_real('trend_min', self.trend_min, ge=-1, le=1)

        _check_int('min_bins', self.min_bins, ge=2)
        _check_int('max_valid_checks', self.max_valid_checks, ge=1, le=5)
        _check_int('valid_min_rows', self.valid_min_rows, ge=1)
        _check_int('bootstrap', self.bootstrap, ge=0)
        _check_int('crossfit', self.crossfit, ge=0)

        _check_bool('psi_include_special', self.psi_include_special)
        _check_bool('include_special', self.include_special)

        if self.gate_criterion == 'min_iv':
            warnings.warn(
                "ValidSpec: gate_criterion='min_iv' 是实验对照模式，"
                '逐候选 valid 比较存在选择偏差；仅用于对照回测',
                UserWarning, stacklevel=2)
        if self.valid_role == 'oot':
            warnings.warn(
                "ValidSpec: valid_role='oot' 会把样本外信息带入选择"
                '（与 B-10 同级的泄漏），报告会偏乐观；请改用 validation 集',
                UserWarning, stacklevel=2)
        if self.max_valid_checks > 2:
            warnings.warn(
                f'ValidSpec: max_valid_checks={self.max_valid_checks} > 2，'
                'valid 复用增加（选择偏差风险上升）',
                UserWarning, stacklevel=2)

    @classmethod
    def parse(cls, value: Any = None) -> 'ValidSpec':
        """解析 ``None`` / dict / ``ValidSpec``；未知字段或非法值报错。"""
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        if isinstance(value, Mapping):
            allowed = {f.name for f in fields(cls)}
            unknown = sorted(set(value) - allowed)
            if unknown:
                raise ValueError(
                    f'ValidSpec 未知字段 {unknown!r}；允许的字段: '
                    f'{sorted(allowed)}')
            return cls(**dict(value))
        raise ValueError(
            f'ValidSpec 需要 dict、ValidSpec 或 None，收到 '
            f'{type(value).__name__}: {value!r}')


# --------------------------------------------------------------------------- #
# woebin_valid_report：Phase 1 骨架
# --------------------------------------------------------------------------- #

def woebin_valid_report(dt_train, dt_valid, bins, target=None, spec=None):
    """生成验证集 gate 的逐变量报告（**Phase 1 骨架**）。

    签名与返回列（:data:`REPORT_COLUMNS`）已经冻结；与 gate 一起的真实
    报告计算属于 Phase 3，本卡只提供入口，不实现 gate，也不会被 ``woebin``
    调用。
    """
    raise NotImplementedError(
        'woebin_valid_report 目前是 Phase 1 骨架：报告计算需要 Phase 3 的'
        ' valid gate 接线；本卡不实现 gate。列定义见 REPORT_COLUMNS。')
