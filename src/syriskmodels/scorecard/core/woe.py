# -*- encoding: utf-8 -*-
"""WOE / IV 的统一计算入口（W3 方法学 Phase 1–2）。

本模块对应 ``docs/plans/w3-methodology.md`` §3.3.2 的 P1.1 与 P2.1：

* ``method='none'``：legacy 口径 —— 0 计数按 ``epsilon`` 替换后再归一化，
  与 0.3.1 的 ``WOEBin.binning_format`` / ``BinCountTable.woe`` 逐位一致；
* ``method='pseudo_count'``：伪计数平滑 —— 每箱先加 ``κ`` 个按总体好坏比例
  分配的伪样本，再做正常归一化（``κ`` 即 ``strength``）。

``cap`` 只允许与 ``pseudo_count`` 一起使用：WOE 硬裁剪后再重算 ``bin_iv``。
单类目标（G=0 或 B=0）时 ``π`` 无定义，平滑分支回退 legacy ε 并发出
``UserWarning``，不抛异常。
"""
import warnings
from typing import NamedTuple, Optional

import numpy as np

__all__ = [
    'compute_woe_iv',
    'WOEResult',
    'WOE_METHODS',
]

#: 与 ``ValidSpec`` / ``WOESpec`` 的枚举保持一致（valid.py 不反向依赖本模块）
WOE_METHODS = ('none', 'pseudo_count')


class WOEResult(NamedTuple):
    """``compute_woe_iv`` 的返回值（可当 5 元组解包）。

    字段顺序与 ``docs/plans/w3-methodology.md`` §3.0.3 的约定一致：
    ``good_dist, bad_dist, woe, bin_iv, total_iv``。
    """

    good_dist: np.ndarray
    bad_dist: np.ndarray
    woe: np.ndarray
    bin_iv: np.ndarray
    total_iv: float


def _legacy_woe_iv(good_arr, bad_arr, epsilon):
    """0.3.1 的 ε 替换口径（逐行复刻，勿改运算次序）。"""
    good_sub = np.where(good_arr == 0, epsilon, good_arr)
    bad_sub = np.where(bad_arr == 0, epsilon, bad_arr)
    good_sum = good_sub.sum()
    bad_sum = bad_sub.sum()
    good_dist = good_sub / good_sum
    bad_dist = bad_sub / bad_sum
    woe = np.log(good_dist / bad_dist)
    bin_iv = (good_dist - bad_dist) * woe
    total_iv = float(bin_iv.sum())
    return WOEResult(good_dist, bad_dist, woe, bin_iv, total_iv)


def _validate_strength(strength) -> None:
    if isinstance(strength, bool) or not isinstance(strength, (int, float, np.integer, np.floating)):
        raise ValueError(
            f'strength 必须是数值，收到 {strength!r} ({type(strength).__name__})')
    if not np.isfinite(float(strength)) or not (0 < float(strength) <= 100):
        raise ValueError(
            f'strength 必须满足 0 < strength <= 100，收到 {strength!r}')
    if float(strength) > 10:
        warnings.warn(
            f'strength={strength!r} > 10（强收缩），会把 WOE 明显压向 0；'
            '请确认这是有意设置', UserWarning, stacklevel=3)


def _validate_cap(cap) -> None:
    if isinstance(cap, bool) or not isinstance(cap, (int, float, np.integer, np.floating)):
        raise ValueError(f'cap 必须是数值或 None，收到 {cap!r}')
    if not np.isfinite(float(cap)) or float(cap) <= 0:
        raise ValueError(f'cap 必须 > 0，收到 {cap!r}')


def compute_woe_iv(good, bad, epsilon: float = 0.5, method: str = 'none',
                   strength: float = 1.0, cap: Optional[float] = None) -> WOEResult:
    """计算各箱的 WOE、IV 分量与总 IV。

    参数:
        good: 各箱好样本数（一维数组/Series；int 或 float）。
        bad: 各箱坏样本数（与 ``good`` 等长）。
        epsilon: 0 计数的替换值，默认 ``0.5``（legacy 口径）。
        method: ``'none'``（legacy，默认）或 ``'pseudo_count'``。
        strength: 伪计数强度 κ（仅 ``pseudo_count`` 使用），要求
            ``0 < strength <= 100``；``>10`` 时发出 ``UserWarning``。
        cap: WOE 硬裁剪上界（仅 ``pseudo_count`` 时允许）；裁剪后
            ``bin_iv`` 用裁剪后的 WOE 重算。默认 ``None``。

    返回:
        :class:`WOEResult`（``good_dist, bad_dist, woe, bin_iv, total_iv``）。

    单类目标（G=0 或 B=0）时 ``method='pseudo_count'`` 回退 legacy ε
    口径并发出 ``UserWarning``（不抛异常）。
    """
    if method not in WOE_METHODS:
        raise ValueError(
            f"method 必须是 {WOE_METHODS!r} 之一，收到 {method!r}")

    good_arr = np.asarray(good)
    bad_arr = np.asarray(bad)
    if good_arr.ndim != 1 or bad_arr.ndim != 1 or good_arr.shape != bad_arr.shape:
        raise ValueError(
            f'good/bad 必须是一维且等长，收到 shape {good_arr.shape} / {bad_arr.shape}')

    if method == 'none':
        if cap is not None:
            raise ValueError(
                "cap 只允许与 method='pseudo_count' 一起使用；legacy 分支不支持 cap")
        return _legacy_woe_iv(good_arr, bad_arr, epsilon)

    # ---- pseudo_count（§3.3.2）----
    _validate_strength(strength)
    if cap is not None:
        _validate_cap(cap)

    good_f = good_arr.astype(np.float64, copy=False)
    bad_f = bad_arr.astype(np.float64, copy=False)
    G = float(good_f.sum())
    B = float(bad_f.sum())
    N = G + B

    if N <= 0 or G <= 0 or B <= 0:
        warnings.warn(
            'WOE 平滑需要两类样本都存在（G>0 且 B>0）；当前为单类目标，'
            '已回退 legacy epsilon 路径（WOE/IV 仍可能有限但不再满足'
            '「独立即 0」等平滑性质）', UserWarning, stacklevel=2)
        return _legacy_woe_iv(good_arr, bad_arr, epsilon)

    pi_g = G / N
    pi_b = B / N
    ng = good_f + float(strength) * pi_g
    nb = bad_f + float(strength) * pi_b
    good_dist = ng / ng.sum()
    bad_dist = nb / nb.sum()
    woe = np.log(good_dist / bad_dist)
    if cap is not None:
        woe = np.clip(woe, -float(cap), float(cap))
    bin_iv = (good_dist - bad_dist) * woe
    total_iv = float(bin_iv.sum())
    return WOEResult(good_dist, bad_dist, woe, bin_iv, total_iv)

