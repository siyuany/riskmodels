# -*- encoding: utf-8 -*-
"""NumPy 精确等价分箱内核（W2 Phase 3–5）。

本模块承载 Tree / ChiMerge / Rule 粗分箱的搜索内核：**只接受定长数组与
标量参数，输出段边界索引**，不接触 pandas/object/变长字符串（字符串仅在
边界组装层处理）。设计目标（W2 任务书硬性约束）：

1. **精确等价**：与 W1 develop 的 pandas 实现逐位一致 —— 差分测试见
   ``test/test_binning_equivalence.py``（旧实现参考拷贝为 oracle）。
   为保证逐位一致，内核显式复刻了 legacy 的浮点行为：

   * int 计数段和：前缀和差分（int64 精确，与 groupby.sum 一致，已验证）；
   * float ``count_distr`` 段和：pandas ``groupby.sum(float64)`` 使用
     **Kahan 补偿求和**（经 20 组对抗性随机试验逐位验证），内核以相同
     顺序、相同补偿算术复刻（:func:`kahan_prefix_sums` /
     :func:`kahan_suffix_sums_batched`）；
   * IV：复刻 ``TreeOptimBin.iv`` 的算式与运算次序 ——
     ``np.where(x==0, eps, x)`` → ``np.sum``（numpy pairwise，
     ``axis=1`` 批量与逐行标量逐位一致，已验证）→ 除法 → ``np.log``；
   * bad_prob 单调约束：复刻 ``utils.monotonic`` 对 NaN（任何 NaN →
     非单调）与等值（视为单调）的语义；
   * tie-breaking：IV 相同取**最小候选索引**（legacy 为稳定排序 +
     升序插入，等价于 ``np.argmax`` 的首个最大值）。

2. **性能**：候选评估全部批量向量化；每轮复杂度 O(k·C) 的 numpy 元素
   运算 + O(k) 的 Kahan 扫描步，替代 legacy 每候选一次 groupby 全量重建
   （O(k²) 量级的 pandas 开销）。

3. **Numba 可移植**（Phase 7）：内核不做 pandas/object 操作，Numba 版本
   必须以相同算式与求和顺序实现，输出与本模块逐位一致；``fastmath``
   必须为 False。

段边界约定：``seg_bounds = [b0=0, b1, ..., bm=k]``，段 i 覆盖初始计数表
行 ``[b_i, b_{i+1})``（行序 = legacy ``initial_binning`` 输出行序：数值型
区间升序、类别型 badprob 降序）。
"""
import math
from typing import List

import numpy as np
import pandas as pd
from scipy.special import gammaln, logsumexp

import syriskmodels.logging as logging

__all__ = [
    'kahan_prefix_sums',
    'kahan_suffix_sums_batched',
    'tree_cut_search',
    'chi2_pair_stats',
    'chi2_merge_search',
    'rule_cut_search',
    'rule_segments',
    'segments_to_breaks',
    'resolve_engine',
    'NUMBA_MIN_BINS',
    'NUMBA_MIN_ROWS',
    'NUMBA_MAX_TREE_LIMIT',
]


# --------------------------------------------------------------------------- #
# 后端选择（W2 Phase 7）
# --------------------------------------------------------------------------- #

#: auto 模式启用 Numba 的最小初始分箱数（低于它 NumPy 内核已 <1ms，
#: JIT/加载固定成本得不偿失）
NUMBA_MIN_BINS = 64
#: auto 模式启用 Numba 的最小样本行数
NUMBA_MIN_ROWS = 5000
#: tree 内核允许 Numba 的最大 bin_num_limit：分区 IV 求和长度
#: T = 段数+1 ≤ bin_num_limit+2 必须 ≤ 8 —— numpy ``np.sum`` 仅在 n ≤ 8
#: 时是纯标量归约（可跨平台逐位复刻）；n ≥ 9 走 SIMD 相关路径，
#: Numba 无法保证与 NumPy 参考实现逐位一致（任务书 §7.4：以 NumPy
#: 参考实现为准）。chi2 内核无变长求和，不受此限制。
NUMBA_MAX_TREE_LIMIT = 6


def resolve_engine(requested: str, n_bins: int, n_rows: int,
                   bin_num_limit: int = None) -> str:
    """选择分箱内核后端：``'numpy'`` 或 ``'numba'``（任务书 §7.3）。

    规则:
        * ``'numpy'`` → 恒为 NumPy 参考实现；
        * ``'auto'``（默认）→ 初始分箱数 ≥ ``NUMBA_MIN_BINS`` 且样本行数
          ≥ ``NUMBA_MIN_ROWS``（tree 另需 ``bin_num_limit ≤
          NUMBA_MAX_TREE_LIMIT``）且 numba 可用时才用 Numba；小数据
          **不 import numba**（避免 ~1s 的包导入与 JIT 固定成本）；
        * ``'numba'`` → 显式请求；numba 不可用或触发 tree 求和长度护栏时
          降级 NumPy 并 ``logging.warn`` 说明原因（绝不静默改变后端语义
          而不留痕）；
        * 非法取值 → ``ValueError``。

    Numba 与 NumPy 后端的输出**逐位一致**（差分测试保证）；后端选择不
    与 multiprocessing 混用（并行由 woebin(no_cores>1) 的进程层负责）。
    """
    if requested not in ('auto', 'numpy', 'numba'):
        raise ValueError(
            f"engine 必须是 'auto'/'numpy'/'numba' 之一，输入 {requested!r} 不合法")
    if requested == 'numpy':
        return 'numpy'

    if requested == 'auto':
        if n_bins < NUMBA_MIN_BINS or n_rows < NUMBA_MIN_ROWS:
            return 'numpy'
        if bin_num_limit is not None and bin_num_limit > NUMBA_MAX_TREE_LIMIT:
            return 'numpy'

    # 到这里才允许触碰 numba（import 成本只发生在真正可能使用时）
    from syriskmodels.scorecard.core import kernels_numba

    if not kernels_numba.NUMBA_AVAILABLE:
        if requested == 'numba':
            logging.warn('engine="numba" 但 numba 不可用，已回退 numpy 后端')
        return 'numpy'
    if bin_num_limit is not None and bin_num_limit > NUMBA_MAX_TREE_LIMIT:
        if requested == 'numba':
            logging.warn(
                f'engine="numba" 降级为 numpy：bin_num_limit={bin_num_limit}'
                f' > {NUMBA_MAX_TREE_LIMIT}（分区求和长度 > 8，numpy pairwise'
                ' 归约不可逐位复刻，以 NumPy 参考实现为准）')
        return 'numpy'
    return 'numba'


# --------------------------------------------------------------------------- #
# Kahan 补偿求和（与 pandas groupby.sum(float64) 逐位一致）
# --------------------------------------------------------------------------- #

def kahan_prefix_sums(values: np.ndarray, start: int, end: int) -> np.ndarray:
    """``values[start..j]``（前向、含 j）的 Kahan 前缀和，j = start..end-1。

    返回数组 ``out``，``out[j - start]`` = Kahan(values[start..j])。
    每个前缀的累加路径与 pandas ``groupby.sum`` 对该区间的求和**逐位一致**
    （相同的补偿算术与顺序；返回 sum 不做末尾补偿修正，与 pandas 相同）。
    """
    n = end - start
    out = np.empty(max(n, 0), dtype='float64')
    s = 0.0
    c = 0.0
    for i, v in enumerate(values[start:end].tolist()):
        y = v - c
        t = s + y
        c = (t - s) - y
        s = t
        out[i] = s
    return out


def kahan_suffix_sums_batched(
    values: np.ndarray,
    start: int,
    end: int,
    cand: np.ndarray,
) -> np.ndarray:
    """对每个候选 c（start ≤ c ≤ end-2）计算 ``values[c+1 .. end-1]`` 的
    **前向** Kahan 和。

    候选批向量化：位置 j 只有已进入自身区间（c < j）的候选参与累加；
    ``cand`` 必须升序（活跃集是其前缀切片）。每个候选的累加路径与
    pandas ``groupby.sum`` 一致（前向、逐元素补偿）。
    """
    cand = np.asarray(cand)
    n_c = cand.shape[0]
    s = np.zeros(n_c, dtype='float64')
    comp = np.zeros(n_c, dtype='float64')
    if n_c == 0:
        return s
    vals = values[start:end].tolist()
    for j in range(start + 1, end):
        # 活跃候选数：#{c < j}（cand 升序 → 前缀切片）
        a = int(np.searchsorted(cand, j, side='left'))
        if a == 0:
            continue
        v = vals[j - start]
        sv = s[:a]
        cv = comp[:a]
        y = v - cv
        t = sv + y
        comp[:a] = (t - sv) - y
        s[:a] = t
    return s


# --------------------------------------------------------------------------- #
# Tree 内核
# --------------------------------------------------------------------------- #

def _batch_psi_rows(base_counts, cmp_counts, epsilon: float = 1e-3):
    """候选分区的逐行 PSI，与 ``evaluate.psi`` 的预处理逐位一致。

    ``evaluate.psi`` 对每行先 NaN→0、归一化；若任一项为 0，则整体加
    ``epsilon=1e-3`` 后再归一化，最后 sum((p-q)*log(p/q))。本函数在矩阵上
    做同一组运算（只用于硬/软约束的候选批量筛选；最终报告仍调用
    ``evaluate.psi``）。
    """
    p = np.asarray(base_counts, dtype='float64').copy()
    q = np.asarray(cmp_counts, dtype='float64').copy()
    ps = p.sum(axis=1)
    qs = q.sum(axis=1)
    p = p / ps[:, None]
    q = q / qs[:, None]
    # evaluate.psi 对两侧各自独立预处理：哪一侧有 0，就对哪一侧整体加 epsilon。
    for arr in (p, q):
        zero = (arr == 0).any(axis=1)
        if zero.any():
            z = arr[zero] + epsilon
            arr[zero] = z / z.sum(axis=1)[:, None]
    with np.errstate(divide='ignore', invalid='ignore'):
        val = (p - q) * np.log(p / q)
    return val.sum(axis=1)


def tree_cut_search(
    good: np.ndarray,
    bad: np.ndarray,
    ratios: np.ndarray,
    epsilon: float,
    bin_num_limit: int,
    min_iv_inc: float,
    count_distr_limit: float,
    ensure_monotonic: bool,
    valid_good: np.ndarray = None,
    valid_bad: np.ndarray = None,
    psi_limit: float = None,
    psi_soft: float = None,
    psi_lambda: float = 0.0,
) -> np.ndarray:
    """TreeOptimBin 贪心切分搜索的 NumPy 精确等价实现。

    复刻 legacy 语义（逐条对应 W1 develop ``TreeOptimBin.woebin``）：

    * cp 标记：初始仅最后一行 cp=True；每轮候选 = ~cp 的行（升序）；
      被接受的切点置 cp=True（段边界行天然不可再切）；
    * 每轮对**所有**候选计算切分后分区的 total_iv；
    * 约束：分区所有段 count_distr > count_distr_limit（严格大于；
      Kahan 段和逐位复刻）；ensure_monotonic=True 时 bad_prob 序列
      单调（含等值；任何 NaN → 非单调 → 拒绝）；
    * 接受条件：``(curr_iv - last_iv + 1e-8) / (last_iv + 1e-8) >
      min_iv_inc``（运算次序一致；last_iv 初始为 0）；
    * 择优：IV 最大者；并列取最小索引（legacy 稳定排序等价）；
    * 终止：本轮无合格候选，或段数 > bin_num_limit（循环条件在候选
      生成**前**检查 → 最终段数上限为 bin_num_limit + 1，保持 legacy
      的 off-by-one 行为）。

    参数:
        good/bad: 初始计数表的好/坏样本数（int64，行序即段内顺序）
        ratios: 初始 count_distr（float64，= count / count.sum()，与
            legacy ``initial_binning`` 的输出列逐位一致）
        epsilon: IV 计算的 0 计数替换值（legacy ``self.epsilon``）
        bin_num_limit/min_iv_inc/count_distr_limit/ensure_monotonic:
            与 ``TreeOptimBin`` 同名参数一致
        valid_good/valid_bad: 可选，验证集按初始粗分箱的 good/bad 计数
            （与 good/bad 等长）。None 时完全走旧路径（逐位不变）。
        psi_limit: ``psi_mode='hard'`` 的候选约束上限：候选分区 PSI >
            psi_limit 的切分不进入 IV 择优。
        psi_soft/psi_lambda: ``psi_mode='soft'`` 的软惩罚
            ``J = IV - psi_lambda * max(0, PSI - psi_soft)``；为 0/None
            时退回纯 IV 目标。

    返回:
        seg_bounds: int64 数组 [0, b1, ..., k]
    """
    good = np.asarray(good, dtype='int64')
    bad = np.asarray(bad, dtype='int64')
    ratios = np.asarray(ratios, dtype='float64')
    k = int(good.shape[0])

    pre_g = np.zeros(k + 1, dtype='int64')
    pre_b = np.zeros(k + 1, dtype='int64')
    if k > 0:
        np.cumsum(good, out=pre_g[1:])
        np.cumsum(bad, out=pre_b[1:])

    use_psi = (valid_good is not None and valid_bad is not None and
               (psi_limit is not None or float(psi_lambda or 0.0) > 0.0))
    if use_psi:
        vg_all = np.asarray(valid_good, dtype='float64')
        vb_all = np.asarray(valid_bad, dtype='float64')
        if vg_all.shape != good.shape or vb_all.shape != bad.shape:
            raise ValueError('valid_good/valid_bad 必须与 good/bad 等长')
        if vg_all.sum() + vb_all.sum() <= 0:
            use_psi = False
        else:
            pre_vg = np.zeros(k + 1, dtype='float64')
            pre_vb = np.zeros(k + 1, dtype='float64')
            if k > 0:
                np.cumsum(vg_all, out=pre_vg[1:])
                np.cumsum(vb_all, out=pre_vb[1:])
    use_soft = use_psi and float(psi_lambda or 0.0) > 0.0 and psi_soft is not None

    bounds: List[int] = [0, k]
    cp = np.zeros(k, dtype=bool)
    if k > 0:
        cp[k - 1] = True
    last_iv = 0.0  # legacy 初始为 int 0；与 float 运算逐位等价

    while (len(bounds) - 1) <= bin_num_limit:
        cand = np.flatnonzero(~cp)
        if cand.size == 0:
            break

        bounds_arr = np.asarray(bounds, dtype='int64')
        n_seg = bounds_arr.shape[0] - 1
        seg_of = np.searchsorted(bounds_arr, cand, side='right') - 1
        s_of = bounds_arr[seg_of]

        # ---- count_distr 约束（仅新产生的两个子段需检查：未变段在既往
        # 轮次已通过，且 Kahan 段和是确定性函数，结果不变）----
        distr_ok = np.ones(cand.size, dtype=bool)
        for si in range(n_seg):
            m = seg_of == si
            if not m.any():
                continue
            s, e = bounds[si], bounds[si + 1]
            c_loc = cand[m]
            # 左子段 [s..c]：定起点前缀 Kahan 扫描
            pref = kahan_prefix_sums(ratios, s, e - 1)
            left = pref[c_loc - s] > count_distr_limit
            # 右子段 [c+1..e)：候选批向量化前向 Kahan
            right = kahan_suffix_sums_batched(
                ratios, s, e, c_loc) > count_distr_limit
            distr_ok[m] = left & right

        # ---- 候选分区 IV / bad_prob（矩阵批量；算式与 legacy 逐位一致）----
        seg_g = pre_g[bounds_arr[1:]] - pre_g[bounds_arr[:-1]]
        seg_b = pre_b[bounds_arr[1:]] - pre_b[bounds_arr[:-1]]
        gsub_seg = np.where(seg_g == 0, epsilon, seg_g).astype('float64')
        bsub_seg = np.where(seg_b == 0, epsilon, seg_b).astype('float64')

        gL = pre_g[cand + 1] - pre_g[s_of]
        bL = pre_b[cand + 1] - pre_b[s_of]
        gR = seg_g[seg_of] - gL
        bR = seg_b[seg_of] - bL

        C = cand.size
        T = n_seg + 1
        rows = np.arange(C)
        t_idx = np.arange(T)
        # 列 t：t <= j → 原段 t；t >= j+1 → 原段 t-1；j/j+1 列随后覆写为左右子段
        src = np.where(t_idx[None, :] <= seg_of[:, None],
                       t_idx[None, :], t_idx[None, :] - 1)
        src = np.clip(src, 0, n_seg - 1)

        Gsub = gsub_seg[src]
        Bsub = bsub_seg[src]
        Gsub[rows, seg_of] = np.where(gL == 0, epsilon, gL).astype('float64')
        Gsub[rows, seg_of + 1] = np.where(gR == 0, epsilon, gR).astype('float64')
        Bsub[rows, seg_of] = np.where(bL == 0, epsilon, bL).astype('float64')
        Bsub[rows, seg_of + 1] = np.where(bR == 0, epsilon, bR).astype('float64')

        G = Gsub.sum(axis=1)
        B = Bsub.sum(axis=1)
        gd = Gsub / G[:, None]
        bd = Bsub / B[:, None]
        with np.errstate(divide='ignore', invalid='ignore'):
            iv_c = ((gd - bd) * np.log(gd / bd)).sum(axis=1)

        psi_c = None
        if use_psi:
            # 候选分区 PSI：训练段总数（原始计数，不做 epsilon 替换）
            # 与验证段总数（同一 src 映射）按 evaluate.psi 的预处理计算。
            Tc = (seg_g + seg_b)[src].astype('float64')
            Tc[rows, seg_of] = (gL + bL).astype('float64')
            Tc[rows, seg_of + 1] = (gR + bR).astype('float64')
            vseg_g = pre_vg[bounds_arr[1:]] - pre_vg[bounds_arr[:-1]]
            vseg_b = pre_vb[bounds_arr[1:]] - pre_vb[bounds_arr[:-1]]
            vgL = pre_vg[cand + 1] - pre_vg[s_of]
            vbL = pre_vb[cand + 1] - pre_vb[s_of]
            vgR = vseg_g[seg_of] - vgL
            vbR = vseg_b[seg_of] - vbL
            vG = vseg_g[src].astype('float64')
            vB = vseg_b[src].astype('float64')
            vG[rows, seg_of] = vgL.astype('float64')
            vG[rows, seg_of + 1] = vgR.astype('float64')
            vB[rows, seg_of] = vbL.astype('float64')
            vB[rows, seg_of + 1] = vbR.astype('float64')
            psi_c = _batch_psi_rows(Tc, vG + vB)

        # ---- 接受条件（算式与运算次序同 legacy）----
        if use_soft:
            score = iv_c - float(psi_lambda) * np.maximum(
                0.0, psi_c - float(psi_soft))
            rel_inc = ((score - last_iv) + 1e-8) / (np.abs(last_iv) + 1e-8)
        else:
            score = iv_c
            rel_inc = ((iv_c - last_iv) + 1e-8) / (last_iv + 1e-8)
        eligible = distr_ok & (rel_inc > min_iv_inc)
        if use_psi and psi_limit is not None:
            eligible = eligible & (psi_c <= float(psi_limit))

        if ensure_monotonic and eligible.any():
            seg_cnt = seg_g + seg_b
            CntM = seg_cnt[src].astype('float64')
            CntM[rows, seg_of] = (gL + bL).astype('float64')
            CntM[rows, seg_of + 1] = (gR + bR).astype('float64')
            BadM = seg_b[src].astype('float64')
            BadM[rows, seg_of] = bL.astype('float64')
            BadM[rows, seg_of + 1] = bR.astype('float64')
            with np.errstate(divide='ignore', invalid='ignore'):
                bp = BadM / CntM
            d = np.diff(bp, axis=1)
            # utils.monotonic 语义：任何 NaN → 非单调；等值 → 单调
            mono_ok = np.all(d >= 0, axis=1) | np.all(d <= 0, axis=1)
            eligible = eligible & mono_ok

        if not eligible.any():
            break

        masked = np.where(eligible, score, -np.inf)
        best = int(np.argmax(masked))   # 并列取最小候选索引（cand 升序）
        best_idx = int(cand[best])
        last_iv = float(score[best])

        pos = int(np.searchsorted(bounds_arr, best_idx, side='right'))
        bounds.insert(pos, best_idx + 1)
        cp[best_idx] = True

    return np.asarray(bounds, dtype='int64')


# --------------------------------------------------------------------------- #
# ChiMerge 内核
# --------------------------------------------------------------------------- #

def chi2_pair_stats(good: np.ndarray, bad: np.ndarray) -> np.ndarray:
    """相邻分箱对 (i-1, i) 的 Yates 修正 χ² 数组（位置 0 为 NaN）。

    与 legacy ``ChiMergeOptimBin.chi2_stat``（scipy
    ``chi2_contingency(correction=True)``）逐位一致：

    * 2×2 表为 ``[[good_i, bad_i], [good_{i-1}, bad_{i-1}]]``；
    * 首行（无 lag，NaN）→ NaN；
    * 行/列边际含 0 → 0.0（legacy 在调用 scipy 前显式短路）；
    * 其余 = 闭式 Yates：``Σ max(0, |O-E|-0.5)² / E``，E 由边际外积/总和
      得到；求和按 scipy 的 2×2 flatten（行主序）左结合次序
      ``((t00+t01)+t10)+t11``。已用多组边界表（含过修正区 D<n/2 →
      scipy 精确返回 0）与 scipy 输出逐位比对验证。计数为整数 →
      边际与总和的浮点转换精确，结合序无关。
    """
    good = np.asarray(good)
    bad = np.asarray(bad)
    n = good.shape[0]
    chi2 = np.full(n, np.nan, dtype='float64')
    if n < 2:
        return chi2

    a = good[1:].astype('float64')    # good_i
    b = bad[1:].astype('float64')     # bad_i
    c = good[:-1].astype('float64')   # good_{i-1}
    d = bad[:-1].astype('float64')    # bad_{i-1}

    r0 = a + b
    r1 = c + d
    c0 = a + c
    c1 = b + d
    tot = r0 + r1

    with np.errstate(divide='ignore', invalid='ignore'):
        e00 = r0 * c0 / tot
        e01 = r0 * c1 / tot
        e10 = r1 * c0 / tot
        e11 = r1 * c1 / tot
        t00 = np.maximum(np.abs(a - e00) - 0.5, 0.0)
        t01 = np.maximum(np.abs(b - e01) - 0.5, 0.0)
        t10 = np.maximum(np.abs(c - e10) - 0.5, 0.0)
        t11 = np.maximum(np.abs(d - e11) - 0.5, 0.0)
        val = ((t00 * t00 / e00 + t01 * t01 / e01)
               + t10 * t10 / e10) + t11 * t11 / e11

    zero_marginal = (r0 == 0) | (r1 == 0) | (c0 == 0) | (c1 == 0)
    chi2[1:] = np.where(zero_marginal, 0.0, val)
    return chi2


def chi2_merge_search(
    good: np.ndarray,
    bad: np.ndarray,
    ratios: np.ndarray,
    chi2_limit: float,
    count_distr_limit: float,
    bin_num_limit: int,
) -> np.ndarray:
    """ChiMergeOptimBin 合并循环的 NumPy 精确等价实现。

    复刻 legacy 决策语义（逐条对应 W1 develop
    ``ChiMergeOptimBin.woebin``）：

    * 每轮重算全部相邻对 χ²（首行 NaN；``min`` 为 pandas skipna 语义，
      即对 chi2[1:] 取最小；单分箱时 min=NaN → 各分支条件为 False）；
    * 分支优先级：``min_chi2 < chi2_limit`` → 取 χ² 等于最小值的**首个**
      行；否则 ``min_count_distr < count_distr_limit`` → 取 count_distr
      最小值首行，且 ``idx == 0`` 或（``idx < n-1`` 且
      ``chi2[idx] > chi2[idx+1]``）时 ``idx += 1``；否则
      ``n_bins > bin_num_limit`` → 同分支一取最小 χ² 首行；否则终止；
    * 合并：idx 并入 idx-1 —— good/bad 整数加法（精确）、count_distr
      为**标量浮点左加**（复刻 legacy 增量维护的舍入路径，区别于
      tree 的 Kahan 段和）、bin_chr 以 ``'%,%'`` 拼接（在组装层完成）；
    * 数值型 bin_chr 的逐轮正则折叠只影响中间字符串，最终 breaks 恒为
      各段末区间右边界（见 :func:`segments_to_breaks` 的等价性说明）。

    参数:
        good/bad: 初始计数表（int64）
        ratios: 初始 count_distr（float64）
        chi2_limit: ``chi2.isf(p, df=1)``
        count_distr_limit/bin_num_limit: 同 legacy

    返回:
        seg_bounds: int64 数组 [0, b1, ..., k]
    """
    good = np.array(good, dtype='int64')
    bad = np.array(bad, dtype='int64')
    distr = np.array(ratios, dtype='float64')
    k = int(good.shape[0])
    bounds = list(range(k + 1))

    chi2 = chi2_pair_stats(good, bad)

    while True:
        n = int(good.shape[0])
        min_chi2 = float(np.min(chi2[1:])) if n >= 2 else np.nan
        min_distr = float(np.min(distr))

        if min_chi2 < chi2_limit:
            # 分箱坏占比差异不显著（NaN < x 恒为 False，与 pandas 一致）
            idx = 1 + int(np.argmin(chi2[1:]))
        elif min_distr < count_distr_limit:
            # 分箱占比过少
            idx = int(np.argmin(distr))
            if idx == 0 or (idx < n - 1 and chi2[idx] > chi2[idx + 1]):
                idx = idx + 1
        elif n > bin_num_limit:
            # 分箱数太多
            idx = 1 + int(np.argmin(chi2[1:]))
        else:
            break

        # 合并 idx 到 idx-1（增量维护，与 legacy 标量运算逐位一致）
        good[idx - 1] = good[idx - 1] + good[idx]
        bad[idx - 1] = bad[idx - 1] + bad[idx]
        distr[idx - 1] = distr[idx - 1] + distr[idx]
        good = np.delete(good, idx)
        bad = np.delete(bad, idx)
        distr = np.delete(distr, idx)
        del bounds[idx]

        chi2 = chi2_pair_stats(good, bad)

    return np.asarray(bounds, dtype='int64')


# --------------------------------------------------------------------------- #
# Rule 内核
# --------------------------------------------------------------------------- #

#: 2×2 Fisher two-sided 的“概率并列”宽容度。scipy 用 1+1e-14；lgamma 的
#: 消去误差 ~1e-13，沿用 1e-10（#11 spike 的实测取值）。
_FISHER_GAMMA = 1.0 + 1e-10
_FISHER_LOG_GAMMA = math.log(_FISHER_GAMMA)
_FISHER_K_SD = 20.0
_FISHER_TAIL_P = 1e-4


def _fisher_logpmf(x, r1, c1, n):
    """超几何 pmf 的对数（lgamma）；x 可广播，r1/c1/n 标量或同形数组。"""
    c2 = n - c1
    return (gammaln(c1 + 1) - gammaln(x + 1) - gammaln(c1 - x + 1)
            + gammaln(c2 + 1) - gammaln(r1 - x + 1) - gammaln(c2 - r1 + x + 1)
            - (gammaln(n + 1) - gammaln(r1 + 1) - gammaln(n - r1 + 1)))


def _fisher_two_sided_one(a, b, c, d):
    """完整支撑的 two-sided p（尾部回退用；与 scipy 一致到 ~1e-12）。"""
    r1, c1, n = a + b, a + c, a + b + c + d
    lo, hi = max(0, r1 - (b + d)), min(r1, c1)
    xs = np.arange(lo, hi + 1, dtype=np.int64)
    lp = _fisher_logpmf(xs, r1, c1, n)
    lw = lp - lp.max()
    logp = logsumexp(lw[lw <= lw[a - lo] + _FISHER_LOG_GAMMA]) - logsumexp(lw)
    return float(min(np.exp(min(logp, 0.0)), 1.0))


def _fisher_two_sided_vec(good_left, bad_left, good_right, bad_right):
    """2×2 超几何精确检验（two-sided）的向量化实现（W3 Phase 3）。

    输入是长度 k 的一维整数数组，对应 2×2 表
    ``[[good_left, bad_left], [good_right, bad_right]]``；
    返回长度 k 的 p 值（float64）。

    与 ``scipy.stats.fisher_exact(..., alternative='two-sided')`` 同口径：
    退化表（任一行/列和为 0）→ 1.0；否则 p = Σ{pmf(x) ≤ pmf(a)·(1+1e-10)}。
    实现：logpmf 用 lgamma；先取 mode±20sd 窗口归一化求和；观测值出窗
    或 p<1e-4 时回退完整支撑（#11 spike 的两条修正，见
    docs/plans/w3-rule-mining.md §3.2.3 的 5/5b）。
    """
    a = np.asarray(good_left, dtype=np.int64).ravel()
    b = np.asarray(bad_left, dtype=np.int64).ravel()
    c = np.asarray(good_right, dtype=np.int64).ravel()
    d = np.asarray(bad_right, dtype=np.int64).ravel()
    k = a.size
    out = np.ones(k)
    if k == 0:
        return out
    r1 = a + b
    r2 = c + d
    c1 = a + c
    c2 = b + d
    n = r1 + r2
    ok = (r1 > 0) & (r2 > 0) & (c1 > 0) & (c2 > 0)
    if not ok.any():
        return out
    i = np.flatnonzero(ok)
    aa, r1i, c1i, c2i, ni = a[i], r1[i], c1[i], c2[i], n[i]
    lo = np.maximum(0, r1i - c2i)
    hi = np.minimum(r1i, c1i)
    mode = ((c1i + 1) * (r1i + 1)) // (ni + 2)
    pr = c1i / ni
    var = r1i * pr * (1 - pr) * (ni - r1i) / (ni - 1)
    sd = np.sqrt(np.maximum(var, 0.0))
    W = np.ceil(_FISHER_K_SD * sd).astype(np.int64) + 5
    away = (aa < mode - W) | (aa > mode + W)   # 出窗 → 完整支撑（#11）
    xlo = np.where(away, lo, np.maximum(lo, mode - W))
    xhi = np.where(away, hi, np.minimum(hi, mode + W))
    size = (xhi - xlo + 1).astype(np.int64)
    L = int(size.max())
    j = np.arange(L)[None, :]
    valid = j < size[:, None]
    xs = np.where(valid, xlo[:, None] + j, xlo[:, None])
    lp = _fisher_logpmf(xs, r1i[:, None], c1i[:, None], ni[:, None])
    lp = np.where(valid, lp, -np.inf)
    m = lp.max(axis=1, keepdims=True)
    lw = lp - m
    ltot = logsumexp(lw, axis=1)
    lpa = lw[np.arange(len(i)), np.clip(aa - xlo, 0, L - 1)]
    mask = valid & (lw <= (lpa + _FISHER_LOG_GAMMA)[:, None])
    logp = logsumexp(np.where(mask, lw, -np.inf), axis=1) - ltot
    pv = np.exp(np.minimum(logp, 0.0))
    out[i] = np.minimum(pv, 1.0)
    for jj in np.flatnonzero(out < _FISHER_TAIL_P):
        out[jj] = _fisher_two_sided_one(int(a[jj]), int(b[jj]),
                                        int(c[jj]), int(d[jj]))
    return out


def rule_cut_search(
    good: np.ndarray,
    bad: np.ndarray,
    ratios: np.ndarray,
    eps_lift: float,
    min_lift: float,
    min_hit_samples: int,
    p_threshold: float,
    direction: str,
    fisher_backend: str = 'vec',
):
    """RuleOptimBin 最优切点 + 监控分箱搜索的向量化精确等价实现。

    复刻 legacy 语义（逐条对应 W1 develop ``RuleOptimBin.woebin`` /
    ``cut_binning``）：

    * 候选 = 切点 idx ∈ [0, n-2]，左段 [0..idx]、右段 [idx+1..n-1]
      （groupby 'left'<'right' 排序 → 左行在前）；
    * ``bad_prob_all = bad.sum()/count.sum()``（int 精确和 → float 除法）；
      ``lift = (bad_prob + eps_lift) / bad_prob_all``；
      ``foil = bad * log2(lift)``；候选度量 = 左右 foil 的 max；
    * 前置门（与 legacy 短路顺序等价）：
      direction='bad' → ``any(lift > min_lift)``；'good' → ``any(lift <
      min_lift)``；且 ``min(count_left, count_right) > min_hit_samples``；
      **只有通过前置门的候选才做 Fisher 检验**（默认走 :func:`_fisher_two_sided_vec`；
      ``fisher_backend='scipy'`` 时逐候选调 ``scipy.stats.fisher_exact``）
      （输入 [[g_l,b_l],[g_r,b_r]]，pvalue < p_threshold 才保留度量，
      否则度量置 0 —— legacy 门失败时把两行 foil 置 0，max=0 等价）；
    * 择优：度量最大者；并列取最小 idx（legacy 稳定排序等价）；
      最优度量 == 0（含全部门失败）→ 返回 None（legacy 返回
      ``[-inf, inf]`` 单箱）；
    * 监控分箱：``cum_count_distr = np.cumsum(ratios)``（与 pandas
      ``Series.cumsum`` 逐位一致，已验证）；
      ``bad_prob`` 左 >= 右（含等值；任何 NaN → False，与 pandas
      ``is_monotonic_decreasing`` 一致）时走"坏率下降"分支：
      ``reject_ratio = ratios[best]``，monitor = 首个
      ``cum >= min(reject_ratio + 0.05, 1)`` 的索引，无解或
      ``> n-2`` → +inf；否则走"坏率提升"分支：
      ``reject_ratio = 1 - cum[best]``，monitor = 最后一个
      ``cum <= max(1 - reject_ratio - 0.05, 0)`` 的索引，无解 → -inf
      （浮点运算次序与 legacy 表达式逐步一致）。

    ``fisher_backend``：'vec'（默认）走本模块的向量化 two-sided 实现
    :func:`_fisher_two_sided_vec`（与 scipy 数值等价，容差见
    docs/plans/w3-rule-mining.md §6.2）；'scipy' 保留原逐候选
    ``scipy.stats.fisher_exact`` 路径，供 A/B 与回退。

    返回:
        ``(best_cut_idx, monitor_cut_idx)``；无可分箱切点时返回 ``None``。
    """

    good = np.asarray(good, dtype='int64')
    bad = np.asarray(bad, dtype='int64')
    ratios = np.asarray(ratios, dtype='float64')
    n = int(good.shape[0])
    if n < 2:
        return None

    pre_g = np.zeros(n + 1, dtype='int64')
    pre_b = np.zeros(n + 1, dtype='int64')
    np.cumsum(good, out=pre_g[1:])
    np.cumsum(bad, out=pre_b[1:])
    total_g = int(pre_g[n])
    total_b = int(pre_b[n])
    total_cnt = total_g + total_b

    with np.errstate(divide='ignore', invalid='ignore'):
        bad_prob_all = total_b / total_cnt

        idx = np.arange(n - 1)
        gL = pre_g[idx + 1]
        bL = pre_b[idx + 1]
        gR = total_g - gL
        bR = total_b - bL
        cntL = gL + bL
        cntR = total_cnt - cntL

        bp_l = bL / cntL
        bp_r = bR / cntR
        lift_l = (bp_l + eps_lift) / bad_prob_all
        lift_r = (bp_r + eps_lift) / bad_prob_all
        foil_l = bL * np.log2(lift_l)
        foil_r = bR * np.log2(lift_r)

    if direction == 'bad':
        lift_cond = (lift_l > min_lift) | (lift_r > min_lift)
    else:
        lift_cond = (lift_l < min_lift) | (lift_r < min_lift)
    count_gate = np.minimum(cntL, cntR) > min_hit_samples
    pre_gate = lift_cond & count_gate

    metric = np.zeros(n - 1, dtype='float64')
    gate_idx = np.flatnonzero(pre_gate)
    if gate_idx.size:
        if fisher_backend == 'vec':
            pvals = _fisher_two_sided_vec(gL[gate_idx], bL[gate_idx],
                                          gR[gate_idx], bR[gate_idx])
            for c, pv in zip(gate_idx, pvals):
                if pv < p_threshold:
                    # np.fmax：与 pandas Series.max() 的 skipna 语义一致
                    metric[c] = float(np.fmax(foil_l[c], foil_r[c]))
        elif fisher_backend == 'scipy':
            from scipy.stats import fisher_exact
            for c in gate_idx:
                # 与 legacy 相同的 fisher_exact 调用（仅前置门通过的候选）
                pv = fisher_exact(
                    [[int(gL[c]), int(bL[c])], [int(gR[c]), int(bR[c])]]).pvalue
                if pv < p_threshold:
                    metric[c] = float(np.fmax(foil_l[c], foil_r[c]))
        else:
            raise ValueError(f"unknown fisher_backend: {fisher_backend!r}")

    best = int(np.argmax(metric))          # 并列取最小 idx（升序首个最大值）
    best_metric = float(metric[best])
    if best_metric == 0:
        # legacy：无法找到最优切点 → [-inf, inf]
        return None

    # ---- 监控分箱 ----
    cum = np.cumsum(ratios)
    bp_l_best = float(bp_l[best])
    bp_r_best = float(bp_r[best])
    decreasing = (not np.isnan(bp_l_best) and not np.isnan(bp_r_best)
                  and bp_l_best >= bp_r_best)

    if decreasing:
        # 坏率下降，拒绝极小值
        reject_ratio = float(ratios[best])
        threshold = min(reject_ratio + 0.05, 1)
        pos = np.flatnonzero(cum >= threshold)
        monitor = float(pos[0]) if pos.size else np.nan
        if np.isnan(monitor) or monitor > n - 2:
            monitor = np.inf
    else:
        # 坏率提升，拒绝极大值
        reject_ratio = 1 - float(cum[best])
        threshold = max((1 - reject_ratio) - 0.05, 0)
        pos = np.flatnonzero(cum <= threshold)
        monitor = float(pos[-1]) if pos.size else np.nan
        if np.isnan(monitor):
            monitor = -np.inf

    return best, monitor


def rule_segments(best_cut_idx: int, monitor_cut_idx: float,
                  n_bins: int) -> np.ndarray:
    """把 rule 的 (best, monitor) 切点组装为段边界。

    复刻 legacy ``pd.cut(binning.index, np.sort(np.unique(
    [-inf, best, monitor, inf])))``（right=True → 段为 (c_i, c_{i+1}]）
    与 ``groupby(observed=False)`` 的行序语义。
    """
    cuts = np.unique(np.array(
        [-np.inf, float(best_cut_idx), float(monitor_cut_idx), np.inf]))
    bounds = [0]
    for c in cuts[1:-1]:
        bounds.append(int(c) + 1)
    bounds.append(int(n_bins))
    return np.asarray(bounds, dtype='int64')


# --------------------------------------------------------------------------- #
# 段边界 → breaks 组装（legacy 语义）
# --------------------------------------------------------------------------- #

def segments_to_breaks(
    bin_chr: np.ndarray,
    is_numeric: bool,
    seg_bounds: np.ndarray,
    categories: tuple = None,
) -> pd.Series:
    """把段边界组装为 legacy 语义的 breaks Series。

    数值型：breaks = 各段**最后一个**初始区间标签的右边界字符串经
    ``pd.to_numeric`` 转 float64。与 legacy（正则折叠
    ``,[.\\d]+\\)%,%\\[[.\\d]+,`` 后取 ``^\\[(.*), *(.*)\\)`` 的 group(2)）
    恒等：折叠成功时 group(2) 即末区间右边界；内边界为负数/科学计数导致
    折叠正则失配时，贪婪匹配的 group(2) 仍是末区间右边界（已逐例验证，
    差分测试覆盖负数边界场景）。

    类别型：段内分箱名按行序以 ``'%,%'`` 拼接。**dtype 复刻 legacy 的
    groupby-agg 行为**（W2 Phase 3 差分发现的 pandas 语义）：

    * 若所有段拼接结果都属于初始 categories（即每段都是"单一初始类别"，
      无实际合并）→ legacy 的 ``agg(bin_chr=join)`` 保持 **category
      dtype**（categories/ordered 与输入一致，values 为段序）。下游
      ``binning_breaks`` 的 ``cat.set_categories(breaks)`` 对 categorical
      入参采用其 **categories**（= 初始 breaks 顺序）而非 values ——
      最终分箱行序为初始顺序；
    * 任一段发生真实合并（拼接串不在 categories 中）→ legacy agg 退化为
      str dtype，``set_categories`` 采用 values（段序）。

    返回 Series 的 ``name`` 固定为 ``'bin_chr'``（legacy 返回
    ``best_binning['bin_chr']`` 同名列）。
    """
    bin_chr = np.asarray(bin_chr, dtype=object)
    segs = [(int(a), int(b)) for a, b in
            zip(np.asarray(seg_bounds)[:-1], np.asarray(seg_bounds)[1:])]

    if is_numeric:
        labels = []
        for a, b in segs:
            last = str(bin_chr[b - 1])
            labels.append(last[last.rindex(',') + 1:-1])
        return pd.to_numeric(
            pd.Series(labels, dtype=object, name='bin_chr'))

    joined = ['%,%'.join([str(x) for x in bin_chr[a:b]]) for a, b in segs]
    if categories is not None:
        # categories 可能是 pd.Index（携带 name —— legacy 经 groupby-agg 的
        # category dtype 保留并传播到最终输出的 categories.names）或普通序列
        cats_index = categories if isinstance(categories, pd.Index) \
            else pd.Index([str(c) for c in categories])
        cat_set = {str(c) for c in cats_index}
        if all(j in cat_set for j in joined):
            return pd.Series(
                pd.Categorical(joined, categories=cats_index, ordered=True),
                name='bin_chr')
    return pd.Series(joined, name='bin_chr')
