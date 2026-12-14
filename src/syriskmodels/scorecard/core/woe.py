# -*- encoding: utf-8 -*-
"""WOE / IV 的统一计算入口（W3 方法学 Phase 1）。

本模块对应 ``docs/plans/w3-methodology.md`` §3.3.2 的 P1.1：
只实现 **legacy 分支**（``method='none'``，0 计数按 ``epsilon`` 替换），
与 0.3.1 的 ``WOEBin.binning_format`` / ``BinCountTable.woe`` 逐位一致。

Phase 2 的 ``pseudo_count`` 平滑不在本卡实现：``compute_woe_iv`` 遇到
``method='pseudo_count'`` 会明确抛 ``NotImplementedError``，不会静默回退
到 legacy 或旧公式。
"""
from typing import NamedTuple, Optional

import numpy as np

__all__ = ['compute_woe_iv', 'WOEResult', 'WOE_METHODS']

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


def compute_woe_iv(good, bad, epsilon: float = 0.5, method: str = 'none',
                   strength: float = 1.0, cap: Optional[float] = None) -> WOEResult:
    """计算各箱的 WOE、IV 分量与总 IV。

    参数:
        good: 各箱好样本数（一维数组/Series；int 或 float）。
        bad: 各箱坏样本数（与 ``good`` 等长）。
        epsilon: 0 计数的替换值，默认 ``0.5``（legacy 口径）。
        method: 计算方式；Phase 1 只支持 ``'none'``（legacy）。
        strength: 伪计数强度；Phase 1 不使用（仅为将来 API 对齐保留）。
        cap: WOE 硬裁剪；Phase 1 不支持（仅 ``pseudo_count`` 时允许）。

    返回:
        :class:`WOEResult`（``good_dist, bad_dist, woe, bin_iv, total_iv``）。

    注意:
        ``method='pseudo_count'`` 是 Phase 2 的实现范围，当前抛
        ``NotImplementedError``；未知的 ``method`` 抛 ``ValueError``。
    """
    if method not in WOE_METHODS:
        raise ValueError(
            f"method 必须是 {WOE_METHODS!r} 之一，收到 {method!r}")
    if method == 'pseudo_count':
        raise NotImplementedError(
            "method='pseudo_count' 属于 W3 Phase 2（WOE 平滑）的实现范围，"
            '当前 Phase 1 只实现 legacy 分支')
    if cap is not None:
        raise ValueError(
            "cap 只允许与 method='pseudo_count' 一起使用；legacy 分支不支持 cap")

    good_arr = np.asarray(good)
    bad_arr = np.asarray(bad)
    if good_arr.ndim != 1 or bad_arr.ndim != 1 or good_arr.shape != bad_arr.shape:
        raise ValueError(
            f'good/bad 必须是一维且等长，收到 shape {good_arr.shape} / {bad_arr.shape}')

    # ---- 以下逐行复刻 0.3.1 binning_format 的 sub0 算式，保证逐位一致 ----
    # 注意：不预先 astype('float64')，让 np.where(..., 0.5, x) 自己的 dtype
    # 提升规则与 legacy 一致（epsilon 为 float 时结果为 float64）。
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
