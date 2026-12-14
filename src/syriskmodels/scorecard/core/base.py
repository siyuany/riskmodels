# -*- encoding: utf-8 -*-
"""
分箱核心基类模块

提供分箱器的基础类和 Mixin
"""
from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import List, Dict, Optional, Union, Any
import re
import warnings
import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

import syriskmodels.logging as logging
from syriskmodels.scorecard.core.valid import WOESpec
from syriskmodels.scorecard.core.woe import compute_woe_iv


def _parse_numeric_label(label):
    """``[a,b)`` → ``(a, b)`` 字符串；类别标签返回 None。"""
    m = re.match(r'^\[(.*),(.*)\)$', str(label))
    if m is None:
        return None
    try:
        float(m.group(1))
        float(m.group(2))
    except ValueError:
        return None
    return m.group(1), m.group(2)


def _is_single_bin_marker(breaks) -> bool:
    """是否为「无切点」标记 ``[-inf, inf]``（仅严格两项，可转 float）。"""
    try:
        vals = [float(x) for x in breaks]
    except (TypeError, ValueError):
        return False
    return len(vals) == 2 and vals[0] == float('-inf') and vals[1] == float('inf')


def _coalesce_small_bins(binning, threshold, is_numeric=None):
    """把连续的非特殊值小箱与相邻箱合并（``min_bin_count`` / ``drop_empty_bins``）。

    只处理非特殊值箱（``is_sv == False``）；不改用户传入的 ``breaks`` 写法，
    返回新的 raw binning DataFrame 与「被合并掉的原始标签列表」。
    """
    if len(binning) == 0:
        return binning, []
    labels = [str(x) for x in binning['bin_chr'].tolist()]
    good = binning['good'].to_numpy()
    bad = binning['bad'].to_numpy()
    if 'is_sv' in binning.columns:
        is_sv = binning['is_sv'].to_numpy(dtype=bool)
    else:  # pragma: no cover - WOEBin 路径总有 is_sv
        is_sv = np.zeros(len(binning), dtype=bool)
    if is_numeric is None:
        non_sv_labels = [labels[i] for i in range(len(labels)) if not is_sv[i]]
        is_numeric = all(
            _parse_numeric_label(x) is not None for x in non_sv_labels)

    merged_labels = []
    out = []
    i = 0
    n = len(labels)
    while i < n:
        if is_sv[i]:
            out.append({'label': labels[i], 'good': int(good[i]),
                        'bad': int(bad[i]), 'is_sv': True})
            i += 1
            continue
        j = i
        while j < n and not is_sv[j]:
            j += 1
        block = [{'label': labels[k], 'good': int(good[k]),
                  'bad': int(bad[k]), 'is_sv': False} for k in range(i, j)]
        while len(block) > 1:
            small = [k for k, x in enumerate(block)
                     if x['good'] + x['bad'] < threshold]
            if not small:
                break
            k = small[0]
            left = k - 1 if k > 0 else 0
            right = k if k > 0 else 1
            a, b = block[left], block[right]
            if is_numeric:
                pa = _parse_numeric_label(a['label'])
                pb = _parse_numeric_label(b['label'])
                if pa is None or pb is None:  # pragma: no cover
                    new_label = a['label'] + '%,%' + b['label']
                else:
                    new_label = f'[{pa[0]},{pb[1]})'
            else:
                new_label = a['label'] + '%,%' + b['label']
            merged_labels.extend([a['label'], b['label']])
            block[left:right + 1] = [{
                'label': new_label,
                'good': a['good'] + b['good'],
                'bad': a['bad'] + b['bad'],
                'is_sv': False,
            }]
        out.extend(block)
        i = j

    variable = binning['variable'].iloc[0] if 'variable' in binning.columns else ''
    new_df = pd.DataFrame({
        'variable': [variable] * len(out),
        'bin_chr': pd.Series([x['label'] for x in out], dtype=object),
        'good': np.asarray([x['good'] for x in out], dtype='int64'),
        'bad': np.asarray([x['bad'] for x in out], dtype='int64'),
        'is_sv': np.asarray([x['is_sv'] for x in out], dtype=bool),
    })
    if 'variable' not in binning.columns:
        new_df = new_df.drop(columns=['variable'])
    return new_df, merged_labels


def _tree_cut_search_smoothed(good, bad, ratios, strength, bin_num_limit,
                               min_iv_inc, count_distr_limit,
                               ensure_monotonic):
    """TreeOptimBin 贪心搜索，候选分区 IV 用 §3.3.2 的最终段 pseudo_count。

    与 ``kernels.tree_cut_search`` 的控制流一致；区别只在候选 IV：
    先按候选切分把初始段合成最终段，再在**每个最终段**上加一份
    κπ_g / κπ_b（不是每个初始段一份）。返回 ``(seg_bounds, last_iv)``；
    ``last_iv`` 是最后一次被接受候选的 total_iv
    （== ``compute_woe_iv(最终段计数, method='pseudo_count').total_iv``）。
    """
    from syriskmodels.scorecard.core.kernels import (
        kahan_prefix_sums,
        kahan_suffix_sums_batched,
    )

    good = np.asarray(good, dtype='int64')
    bad = np.asarray(bad, dtype='int64')
    ratios = np.asarray(ratios, dtype='float64')
    k = int(good.shape[0])
    G_total = float(good.sum())
    B_total = float(bad.sum())
    N = G_total + B_total
    if N <= 0 or G_total <= 0 or B_total <= 0:
        raise ValueError('pseudo_count tree 搜索需要 G>0 且 B>0')
    pi_g = G_total / N
    pi_b = B_total / N
    strength = float(strength)

    pre_g = np.zeros(k + 1, dtype='int64')
    pre_b = np.zeros(k + 1, dtype='int64')
    if k > 0:
        np.cumsum(good, out=pre_g[1:])
        np.cumsum(bad, out=pre_b[1:])

    bounds: List[int] = [0, k]
    cp = np.zeros(k, dtype=bool)
    if k > 0:
        cp[k - 1] = True
    last_iv = 0.0

    while (len(bounds) - 1) <= bin_num_limit:
        cand = np.flatnonzero(~cp)
        if cand.size == 0:
            break

        bounds_arr = np.asarray(bounds, dtype='int64')
        n_seg = bounds_arr.shape[0] - 1
        seg_of = np.searchsorted(bounds_arr, cand, side='right') - 1
        s_of = bounds_arr[seg_of]

        # count_distr 约束：与 kernels.tree_cut_search 相同（Kahan 段和）
        distr_ok = np.ones(cand.size, dtype=bool)
        for si in range(n_seg):
            m = seg_of == si
            if not m.any():
                continue
            s, e = bounds[si], bounds[si + 1]
            c_loc = cand[m]
            pref = kahan_prefix_sums(ratios, s, e - 1)
            left = pref[c_loc - s] > count_distr_limit
            right = kahan_suffix_sums_batched(
                ratios, s, e, c_loc) > count_distr_limit
            distr_ok[m] = left & right

        seg_g = pre_g[bounds_arr[1:]] - pre_g[bounds_arr[:-1]]
        seg_b = pre_b[bounds_arr[1:]] - pre_b[bounds_arr[:-1]]
        gL = pre_g[cand + 1] - pre_g[s_of]
        bL = pre_b[cand + 1] - pre_b[s_of]
        gR = seg_g[seg_of] - gL
        bR = seg_b[seg_of] - bL

        C = cand.size
        T = n_seg + 1
        rows = np.arange(C)
        t_idx = np.arange(T)
        src = np.where(t_idx[None, :] <= seg_of[:, None],
                       t_idx[None, :], t_idx[None, :] - 1)
        src = np.clip(src, 0, n_seg - 1)

        Gmat = seg_g[src].astype('float64')
        Bmat = seg_b[src].astype('float64')
        Gmat[rows, seg_of] = gL.astype('float64')
        Gmat[rows, seg_of + 1] = gR.astype('float64')
        Bmat[rows, seg_of] = bL.astype('float64')
        Bmat[rows, seg_of + 1] = bR.astype('float64')

        # §3.3.2：候选切分后的每个**最终段**各加一份 κπ（不是每个初始段）
        Gsub = Gmat + strength * pi_g
        Bsub = Bmat + strength * pi_b
        Gtot = Gsub.sum(axis=1)
        Btot = Bsub.sum(axis=1)
        gd = Gsub / Gtot[:, None]
        bd = Bsub / Btot[:, None]
        iv_c = ((gd - bd) * np.log(gd / bd)).sum(axis=1)

        rel_inc = ((iv_c - last_iv) + 1e-8) / (last_iv + 1e-8)
        eligible = distr_ok & (rel_inc > min_iv_inc)

        if ensure_monotonic and eligible.any():
            CntM = Gmat + Bmat
            bp = Bmat / CntM
            d = np.diff(bp, axis=1)
            mono_ok = np.all(d >= 0, axis=1) | np.all(d <= 0, axis=1)
            eligible = eligible & mono_ok

        if not eligible.any():
            break

        masked = np.where(eligible, iv_c, -np.inf)
        best = int(np.argmax(masked))
        best_idx = int(cand[best])
        last_iv = float(iv_c[best])
        pos = int(np.searchsorted(bounds_arr, best_idx, side='right'))
        bounds.insert(pos, best_idx + 1)
        cp[best_idx] = True

    return np.asarray(bounds, dtype='int64'), last_iv


def _is_woe_smoothed_tree(binner) -> bool:
    """该分箱器是否需要在搜索期用 pseudo_count IV（只对树分箱生效）。"""
    spec = getattr(binner, 'woe_spec', None)
    if spec is None or spec.method == 'none' or not spec.effective_in_search:
        return False
    try:
        from syriskmodels.scorecard.bins.optimal import TreeOptimBin
    except Exception:  # pragma: no cover
        return False
    return isinstance(binner, TreeOptimBin)


def _tree_woebin_with_table_smoothed(binner, dtm, breaks=None, parent=None):
    """与 ``TreeOptimBin.woebin_with_table`` 同流程，但搜索 IV 用 §3.3.2。

    ``_tree_cut_search_smoothed`` 直接按最终段计数套用 pseudo_count 公式；
    ``ratios`` / count_distr 约束仍用真实计数（与 legacy 的约束口径一致）。
    """
    from syriskmodels.scorecard.core.kernels import (
        resolve_engine,
        segments_to_breaks,
    )

    table = binner.initial_count_table(dtm, breaks, parent=parent)
    if (int(table.good.sum()) <= 0 or int(table.bad.sum()) <= 0):
        # 单类目标：与 compute_woe_iv 一样回退 legacy 搜索
        return binner.woebin_with_table(dtm, breaks=breaks, parent=parent)
    count = table.count
    ratios = count / count.sum()
    engine = resolve_engine(binner.engine, table.n_bins, len(dtm),
                            bin_num_limit=binner.bin_num_limit)
    if engine == 'numba':  # pragma: no cover - 已在 engine setter 强制 numpy
        engine = 'numpy'
    seg_bounds, _ = _tree_cut_search_smoothed(
        table.good, table.bad, ratios,
        strength=binner.woe_spec.strength,
        bin_num_limit=binner.bin_num_limit,
        min_iv_inc=binner.min_iv_inc,
        count_distr_limit=binner.count_distr_limit,
        ensure_monotonic=binner.ensure_monotonic,
    )
    out = segments_to_breaks(
        table.bin_chr, table.is_numeric, seg_bounds,
        categories=table.categories)
    return out, table, seg_bounds


def _is_tree_binner(binner) -> bool:
    try:
        from syriskmodels.scorecard.bins.optimal import TreeOptimBin
    except Exception:  # pragma: no cover
        return False
    return isinstance(binner, TreeOptimBin)


def _tree_woebin_with_table_stability(binner, dtm, breaks, parent,
                                       valid_dtm, spec, special_values):
    """tree 搜索的 hard / soft 稳定性约束入口（§3.2.2）。

    只对单窗口、未启用 search 期 WOE 平滑的 tree 生效；调用
    ``kernels.tree_cut_search(..., valid_good/valid_bad, psi_limit,
    psi_soft, psi_lambda)`` 在候选层过滤/惩罚 PSI。
    """
    from syriskmodels.scorecard.core.kernels import (
        resolve_engine, segments_to_breaks, tree_cut_search)

    table = binner.initial_count_table(dtm, breaks, parent=parent)
    valid_good = valid_bad = None
    try:
        from syriskmodels.scorecard.core.valid import _counts_from_valid
        v = valid_dtm.reset_index(drop=True)
        split = binner.dtm_binning_sv(v, special_values)
        vns = split['ns_dtm']
        if vns is not None and len(vns) > 0:
            out_like = pd.DataFrame({
                'variable': [vns['variable'].iloc[0]] * table.n_bins,
                'bin': np.asarray([str(x) for x in table.bin_chr], dtype=object),
                'is_special_values': np.zeros(table.n_bins, dtype=bool),
                'breaks': np.nan,
            })
            info = _counts_from_valid(out_like, vns)
            valid_good = info['good']
            valid_bad = info['bad']
    except Exception:
        valid_good = valid_bad = None

    psi_limit = float(spec.psi_hard) if spec.psi_mode == 'hard' else None
    if spec.psi_mode == 'soft':
        psi_soft = float(spec.psi_soft)
        psi_lambda = float(spec.psi_lambda)
    else:
        psi_soft = None
        psi_lambda = 0.0

    count = table.count
    ratios = count / count.sum()
    engine = resolve_engine(binner.engine, table.n_bins, len(dtm),
                            bin_num_limit=binner.bin_num_limit)
    if engine == 'numba':  # pragma: no cover - engine setter 已强制 numpy
        engine = 'numpy'
    seg_bounds = tree_cut_search(
        table.good, table.bad, ratios,
        epsilon=binner.epsilon,
        bin_num_limit=binner.bin_num_limit,
        min_iv_inc=binner.min_iv_inc,
        count_distr_limit=binner.count_distr_limit,
        ensure_monotonic=binner.ensure_monotonic,
        valid_good=valid_good, valid_bad=valid_bad,
        psi_limit=psi_limit, psi_soft=psi_soft, psi_lambda=psi_lambda,
    )
    out = segments_to_breaks(
        table.bin_chr, table.is_numeric, seg_bounds,
        categories=table.categories)
    return out, table, seg_bounds


class WOEBin(ABC):
    """WOEBin: 分箱操作基类
    
    所有分箱类都继承自本类。分箱类型包括：
    - 细分箱 (*InitBin): 等频或等宽初始化分箱
    - 粗分箱 (*OptimBin): 在细分箱基础上简化分箱结果
    
    WOEBin 实例为可调用对象，接受 dtm、breaks、special_values 参数。
    
    分箱名约定:
    - 数值型变量：[a,b) 左闭右开区间
    - 类别变量：c1%,%c2%,%...%,%cn (用%,%拼接)
    
    切分点约定:
    - 数值型变量：区间右边界 b
    - 类别变量：与分箱名相同
    
    参数:
        eps: WOE/IV计算中替换 0 的值，默认 0.5
        woe_spec: WOE 平滑配置（``WOESpec`` / dict / None）。默认 None
            等价于 ``WOESpec(method='none')``，与 0.3.1 逐位一致。
        **kwargs: 其他参数
    """
    
    def __init__(self, eps: float = 0.5, woe_spec=None, **kwargs):
        self.epsilon = eps
        self.woe_spec = WOESpec.parse(woe_spec)
        self._engine = 'auto'
        if self.woe_spec.method != 'none' and not self.woe_spec.effective_in_search:
            logging.info(
                "WOE 平滑：in_search=False → 搜索期用 legacy IV，仅输出 WOE 平滑"
                "（search_iv='legacy'）")
        self.kwargs = kwargs

    @property
    def engine(self):
        """分箱内核后端；启用 WOE 平滑时强制为 NumPy（P2.3）。"""
        return self._engine

    @engine.setter
    def engine(self, value):
        if self.woe_spec.method != 'none' and value != 'numpy':
            logging.info(
                f'WOE 平滑（method={self.woe_spec.method!r}）已启用：'
                f'engine 强制使用 numpy 后端（原 engine={value!r}）；'
                'Numba 与平滑的逐位一致尚未验证')
            value = 'numpy'
        self._engine = value
    
    @staticmethod
    def add_missing_spl_val(dtm: pd.DataFrame, spl_val: Optional[List]) -> Optional[List]:
        """如果数据集中存在空值，则将 'missing' 加入到 special_values 中"""
        special_values = spl_val
        if dtm['value'].isnull().any():
            if spl_val is None:
                special_values = ['missing']
            elif 'missing' not in spl_val:
                special_values = ['missing'] + spl_val
        return special_values
    
    @staticmethod
    def split_vec_to_df(vec: List[Any]) -> pd.DataFrame:
        """特殊值/断点列表转 DataFrame
        
        参数:
            vec: 特殊值列表，如 ['missing', '1', '2', '3%,%4']
        
        返回:
            DataFrame，包含 bin_chr, rowid, value 三列
        
        示例:
            >>> WOEBin.split_vec_to_df(['missing', '1', '2', '3%,%4'])
               bin_chr  rowid value
            0  missing      0   NaN
            1        1      1     1
            2        2      2     2
            3    3%,%4      3     3
            4    3%,%4      3     4
        """
        assert vec is not None, 'vec cannot be None'
        vec = [str(i) for i in vec]
        a = pd.DataFrame({'bin_chr': vec}).assign(rowid=lambda x: x.index)
        b = pd.DataFrame([i.split('%,%') for i in vec], index=vec).stack().replace(
            'missing', np.nan).reset_index(name='value').rename(
                columns={'level_0': 'bin_chr'})[['bin_chr', 'value']]
        df = pd.merge(a, b, on='bin_chr')
        return df
    
    @classmethod
    def split_special_values(
        cls,
        dtm: pd.DataFrame,
        spl_val: Optional[List]
    ) -> Dict[str, Optional[pd.DataFrame]]:
        """拆分特殊值和非特殊值数据

        W2 重构（B-4 / B-5）：不再通过 ``fillna("missing") + merge`` 匹配特殊值
        —— pandas 3 下 object↔float64 的 merge 键直接抛 ``ValueError``（B-4），
        ``astype(int)`` 也不再允许 NaN（B-5）。改为**布尔掩码 + 值→bin_chr
        映射**，语义与 pandas 2 时代保持一致：

        * ``'missing'`` 条目匹配 NaN 行，bin_chr 为原条目字符串；
        * 数值列：特殊值字符串解析为数值后与原始值做数值相等匹配；
          bin_chr 标签沿用 legacy 规则 —— 原列为整数 dtype 且特殊值不含
          NaN 时为 ``str(int(v))``（与旧 ``astype(原dtype)`` 的截断一致），
          否则为 ``str(float(v))``（如 ``-999.0``）；含 NaN 的整数列保持
          float 语义（B-5，旧实现在此路径直接抛错，无 legacy 行为可保留）；
          组合条目（``'3%,%4'``）按 legacy 语义拆分为独立分箱
          （bin_chr 为单个数值的字符串形式）；
        * 类别列：特殊值字符串与原始值直接相等匹配，组合条目整体作为一个
          bin_chr；
        * 非特殊值部分 ``dtm_ns`` 的 ``value`` 保持原 dtype（旧实现经
          fillna+merge 后再 ``astype`` 还原，两者结果一致）。

        参数:
            dtm: 输入数据 (variable, y, value 三列)
            spl_val: 特殊值列表

        返回:
            字典 {'dtm_sv': 特殊值数据（含 bin_chr/rowid 列，索引为原始 idx），
                  'dtm_ns': 非特殊值数据（索引为原始 idx）}
        """
        dtm = dtm.copy()
        dtm['idx'] = dtm.index
        spl_val = cls.add_missing_spl_val(dtm, spl_val)

        if spl_val is None:
            dtm_ns = dtm.set_index(dtm['idx'], drop=True)
            return {'dtm_sv': None, 'dtm_ns': dtm_ns}

        sv_df = cls.split_vec_to_df(spl_val)
        value_col = dtm['value']
        is_num = is_numeric_dtype(value_col)

        n = len(dtm)
        nan_mask = value_col.isna().to_numpy()
        matched = np.zeros(n, dtype=bool)
        match_bin = np.empty(n, dtype=object)
        match_rowid = np.empty(n, dtype='float64')

        sv_values = sv_df['value'].tolist()       # str；'missing' → NaN
        sv_bin_chrs = sv_df['bin_chr'].tolist()   # 原始条目字符串
        sv_rowids = sv_df['rowid'].tolist()

        if is_num:
            original_dtype = value_col.dtype
            # 与旧 astype 行为一致：非数值字符串抛 ValueError
            sv_num = [np.nan if pd.isna(v) else float(v) for v in sv_values]
            has_nan_sv = any(np.isnan(v) for v in sv_num)
            # B-5：仅当特殊值不含 NaN 且原列为整数 dtype 时才回落整数语义
            as_int = (not has_nan_sv) and pd.api.types.is_integer_dtype(
                original_dtype)
            # 统一转为 float64 做数值相等匹配（整数在 2^53 内精确表示；
            # 同时兼容 nullable Int64 等扩展 dtype）
            arr = value_col.to_numpy(dtype='float64', na_value=np.nan)

            for v, bin_name, rowid in zip(sv_num, sv_bin_chrs, sv_rowids):
                if np.isnan(v):
                    m = nan_mask                    # 'missing' 条目
                    label = bin_name
                else:
                    if as_int:
                        # 截断语义与旧 astype(int) 一致
                        v = float(int(v))
                        label = str(int(v))
                    else:
                        label = str(float(v))
                    m = (arr == v) & ~nan_mask
                match_bin[m] = label
                match_rowid[m] = float(rowid)
                matched |= m
        else:
            arr_obj = value_col.to_numpy(dtype=object)
            for v, bin_name, rowid in zip(sv_values, sv_bin_chrs, sv_rowids):
                if pd.isna(v):
                    m = nan_mask                    # 'missing' 条目
                else:
                    m = (arr_obj == v) & ~nan_mask
                match_bin[m] = bin_name
                match_rowid[m] = float(rowid)
                matched |= m

        if matched.any():
            dtm_sv = dtm.loc[matched].copy()
            dtm_sv['bin_chr'] = match_bin[matched]
            dtm_sv['rowid'] = match_rowid[matched]
            # 与 legacy 一致：特殊值部分的 NaN value 记为 'missing'（object 化）
            sv_nan = dtm_sv['value'].isna()
            if sv_nan.any():
                dtm_sv['value'] = dtm_sv['value'].astype(object)
                dtm_sv.loc[sv_nan, 'value'] = 'missing'
            dtm_sv = dtm_sv.set_index(dtm_sv['idx'], drop=True)
        else:
            dtm_sv = None

        if (~matched).any():
            dtm_ns = dtm.loc[~matched].copy()
            dtm_ns = dtm_ns.set_index(dtm_ns['idx'], drop=True)
        else:
            dtm_ns = None

        return {'dtm_sv': dtm_sv, 'dtm_ns': dtm_ns}
    
    @classmethod
    def binning(cls, dtm: pd.DataFrame, bin_chr: pd.Series) -> pd.DataFrame:
        """给定 dtm、分箱名序列生成 binning 统计表

        W2（Phase 2）向量化：旧实现对每个分组调用 Python lambda
        （``_n0``/``_n1`` = ``np.sum(x == 0/1)``），改为布尔→int64 列 +
        ``groupby.sum``（cython 聚合）。输出与旧实现完全一致：分组按
        (variable, bin_chr) 排序、``observed=False`` 保留空类别、NaN 组键
        被 groupby 丢弃、good/bad 为 int64。

        参数:
            dtm: 输入数据 (variable, y, value 三列)
            bin_chr: 每个样本对应的分箱名称（与 dtm 索引对齐的 Series）

        返回:
            binning DataFrame，包含 variable, bin_chr, good, bad 四列
        """
        tmp = pd.DataFrame({
            'variable': dtm['variable'],
            'bin_chr': bin_chr,
            '_good': (dtm['y'] == 0).astype('int64'),
            '_bad': (dtm['y'] == 1).astype('int64'),
        })
        binning = tmp.groupby(['variable', 'bin_chr'], observed=False)[
            ['_good', '_bad']
        ].sum().rename(
            columns={'_good': 'good', '_bad': 'bad'}
        ).reset_index()

        return binning

    @classmethod
    def dtm_binning_sv(cls, dtm: pd.DataFrame, spl_val: Optional[List]) -> Dict[str, Optional[pd.DataFrame]]:
        """将原数据集拆分为特殊值数据集、非特殊值数据集，并对特殊值部分做分箱统计。

        该实现保持与 legacy 版 `WOEBin.dtm_binning_sv` 行为一致：
        - 数值型变量：每个特殊数字单独成箱
        - 类别型变量：按照特殊值列表中的组合成箱
        - 返回：
            {'binning_sv': 特殊值分箱统计结果, 'ns_dtm': 非特殊值部分 dtm}
        """
        split_dtm = cls.split_special_values(dtm, spl_val)

        dtm_sv = split_dtm['dtm_sv']
        dtm_ns = split_dtm['dtm_ns']

        if dtm_sv is None or dtm_sv.shape[0] == 0:
            binning_sv = None
        else:
            binning_sv = cls.binning(dtm_sv, dtm_sv['bin_chr'])

        return {'binning_sv': binning_sv, 'ns_dtm': dtm_ns}
    
    @abstractmethod
    def woebin(self, dtm: pd.DataFrame, breaks: Optional[List] = None) -> List:
        """分箱主方法（抽象方法，子类必须实现）
        
        参数:
            dtm: 不含特殊值的数据 (variable, y, value 三列)
            breaks: 切分点列表（粗分箱使用）
        
        返回:
            切分点列表
        """
        pass
    
    def __call__(
        self,
        dtm: pd.DataFrame,
        breaks: Optional[List] = None,
        special_values: Optional[List] = None,
        max_cate_num: int = 50,
        replace_blank: Union[float, int] = np.nan,
        valid_dtm: Optional[Any] = None,
        valid_spec: Optional[Any] = None,
    ) -> Union[pd.DataFrame, str]:
        """执行分箱
        
        参数:
            dtm: 输入数据 (variable, y, value 三列)
            breaks: 用户指定切分点
            special_values: 特殊值列表
            max_cate_num: 最大类别数
            replace_blank: 空字符串替换值
            valid_dtm: 仅 API 层调用；验证集（同 dtm 的 y/variable/value
                三列）或 ``{window: DataFrame}``。默认 None 时行为不变。
            valid_spec: ``ValidSpec`` / dict；None 时用默认 ValidSpec。
        
        返回:
            分箱统计 DataFrame 或状态字符串 ('CONST', 'TOO_MANY_VALUES')
        """
        from syriskmodels.scorecard.constants import VariableStatus
        from syriskmodels.scorecard.utils.validation import check_uniques
        from syriskmodels.scorecard.utils.validation import replace_blank_string
        from syriskmodels.scorecard.utils.validation import _values_are_sortable

        user_breaks = breaks is not None

        vspec = None
        if valid_dtm is not None:
            from syriskmodels.scorecard.core.valid import ValidSpec as _VS
            vspec = valid_spec if isinstance(valid_spec, _VS) else _VS.parse(valid_spec)

        # 替换空字符串，保持 legacy 语义：'' → np.nan
        dtm = dtm.copy()
        dtm['value'] = replace_blank_string(dtm['value'])

        # B-16：唯一值不可排序的混合类型 object 列 → 归一为 str（并告警）。
        # 判据是「能否排序」探测（与下游 np.unique 的路径同构），不是 infer_dtype 标签
        # —— 标签与可排序性并不对应（int+float 可排序，infer_dtype 却也是 mixed-*）。
        if (not is_numeric_dtype(dtm['value'])
                and not _values_are_sortable(dtm['value'])):
            _var = dtm['variable'].iloc[0] if len(dtm) else '<unknown>'
            logging.warn(
                f"变量 {_var} 含不可比较的混合类型（唯一值无法排序），"
                f"已按字符串统一取值；如需保留数值语义请先自行转换 dtype")
            dtm['value'] = dtm['value'].astype(str)

        # 检查唯一值
        status = check_uniques(dtm['value'], max_cate_num)

        if status == VariableStatus.CONSTANT:
            return 'CONST'
        elif status == VariableStatus.TOO_MANY_CATEGORIES:
            return 'TOO_MANY_VALUES'

        # 拆分特殊值并对特殊值部分做分箱
        binning_split = self.dtm_binning_sv(dtm, special_values)
        bin_sv = binning_split['binning_sv']
        dtm_ns = binning_split['ns_dtm']

        # 非特殊值分箱
        if dtm_ns is None or len(dtm_ns) == 0:
            bin_ns = None
        else:
            if breaks is not None:
                # 使用用户指定的切分点
                bin_ns = self.binning_breaks(dtm_ns, breaks)
            else:
                # 调用 woebin 方法计算切分点
                _ctx_set = False
                if (valid_dtm is not None and vspec is not None
                        and vspec.enabled and vspec.psi_mode in ('hard', 'soft')):
                    _wd = (valid_dtm if isinstance(valid_dtm, Mapping)
                           else {'valid': valid_dtm})
                    if len(_wd) == 1:
                        self._valid_search_ctx = {
                            'valid_dtm': _wd,
                            'spec': vspec,
                            'special_values': special_values,
                        }
                        _ctx_set = True
                if _is_woe_smoothed_tree(self):
                    # 独立使用 TreeOptimBin 时也走平滑搜索（search 期 IV 同源）
                    breaks = _tree_woebin_with_table_smoothed(self, dtm_ns)[0]
                else:
                    breaks = self.woebin(dtm_ns)
                if _ctx_set:
                    self.__dict__.pop('_valid_search_ctx', None)
                bin_ns = self.binning_breaks(dtm_ns, breaks)

        # 合并特殊值和非特殊值结果 — 保持与 legacy 一致的 pd.concat(keys=...) 方式
        bin_list = {'binning_sv': bin_sv, 'binning': bin_ns}
        binning = pd.concat(bin_list, keys=bin_list.keys())
        binning = binning.reset_index()
        binning = binning.assign(is_sv=lambda x: x.level_0 == 'binning_sv')

        # 格式化并计算统计量
        spec = self.woe_spec
        if spec.min_bin_count > 0 and not user_breaks:
            # 只对自动分箱生效；用户 breaks 不改，仅告警（§3.3.5）
            binning, _ = _coalesce_small_bins(
                binning, spec.min_bin_count, is_numeric=None)
        out = self.binning_format(binning)
        if spec.min_bin_count > 0 and user_breaks:
            small = out.loc[~out['is_special_values'], 'count']
            if len(small) and (small < spec.min_bin_count).any():
                warned = out.loc[
                    (~out['is_special_values'])
                    & (out['count'] < spec.min_bin_count), 'bin'
                ].tolist()
                warnings.warn(
                    f"woe_spec.min_bin_count={spec.min_bin_count} 只对自动分箱"
                    f"生效；用户 breaks 不自动改，仅告警。小样本箱: {warned}",
                    UserWarning, stacklevel=2)
        if valid_dtm is not None:
            from syriskmodels.scorecard.core.valid import apply_valid_gate
            if vspec.enabled:
                gated = apply_valid_gate(self, out, dtm, valid_dtm, vspec)
                if isinstance(gated, str):   # unstable_policy='status'
                    return gated
                out = gated
        return out

    @classmethod
    def apply(
        cls,
        dtm: pd.DataFrame,
        bin_res: pd.DataFrame,
        value: str = 'woe'
    ) -> pd.Series:
        """将单变量原始取值转换为 WOE / index / bin 值。

        该实现保持与 legacy 版 `WOEBin.apply` 行为一致，确保 `woebin_ply`、
        `woebin_psi` 等上层 API 的兼容性。
        """
        from syriskmodels.scorecard.utils.validation import replace_blank_string

        # 提取特殊值列表
        special_values = bin_res['breaks'][bin_res['is_special_values']].tolist()
        if 'missing' in special_values:
            special_values.remove('missing')
        if len(special_values) == 0:
            special_values = None

        # 提取普通分箱切分点
        breaks = bin_res['breaks'][~bin_res['is_special_values']]

        # 预处理原始值
        dtm = dtm.copy()
        dtm['value'] = replace_blank_string(dtm['value'])
        # W2（B-4/B-5 重构）：split_special_values 不再原地给调用方帧添加
        # 'idx' 列，这里显式自建（后续 merge 依赖该列对齐原始行）
        dtm['idx'] = dtm.index

        # 拆分特殊值 / 非特殊值
        split_dtm = cls.split_special_values(dtm, special_values)
        dtm_sv = split_dtm['dtm_sv']
        dtm_ns = split_dtm['dtm_ns']

        if dtm_sv is not None:
            dtm_sv = dtm_sv[['idx', 'bin_chr', 'value', 'y']]

        if dtm_ns is not None:
            break_df = cls.split_vec_to_df(breaks)
            # 数值型：使用切分点做区间分箱
            if is_numeric_dtype(dtm_ns['value']):
                break_list = ['-inf'] + list(
                    set(break_df.value.tolist()).difference(
                        {np.nan, '-inf', 'inf', 'Inf', '-Inf'}
                    )
                ) + ['inf']
                break_list = sorted(list(map(float, break_list)))
                labels = [
                    f'[{break_list[i]},{break_list[i + 1]})'
                    for i in range(len(break_list) - 1)
                ]
                dtm_ns['bin_chr'] = pd.cut(
                    dtm_ns['value'],
                    break_list,
                    right=False,
                    labels=labels
                ).astype(str)
            else:
                # 类别型：直接按映射表合并
                dtm_ns = pd.merge(dtm_ns, break_df, how='left', on='value')

            dtm_ns = dtm_ns[['idx', 'bin_chr', 'value', 'y']]

        # 合并特殊值与普通值
        new_dtm = pd.concat([dtm_sv, dtm_ns], ignore_index=True)
        dtm = pd.merge(dtm, new_dtm[['idx', 'bin_chr']], on='idx', how='left')

        # 将分箱结果映射为所需取值（woe/index/bin）
        bin_res = bin_res.copy()
        bin_res['index'] = bin_res.index
        bin_res['bin_chr'] = bin_res['bin']
        dtm = pd.merge(dtm, bin_res[['bin_chr', value]], on='bin_chr', how='left')
        dtm = dtm.set_index(dtm['idx'], drop=True)

        variable = dtm['variable'].iloc[0]
        feature_name = '_'.join([variable, value])
        dtm = dtm.rename(columns={value: feature_name})

        return dtm[feature_name]
    
    def binning_breaks(self, dtm: pd.DataFrame, breaks: List) -> pd.DataFrame:
        """按照给定的 breaks 进行分箱
        
        参数:
            dtm: 输入数据
            breaks: 切分点列表
        
        返回:
            分箱统计 DataFrame (variable, bin_chr, good, bad)

        类别列无切点时（``breaks`` 为 ``[-inf, inf]`` 无切点标记）：与数值列
        语义一致，输出单箱而非 0 行空表；``bin_chr`` 为全部观测类别按
        ``str`` 排序后用 ``'%,%'`` 拼接的标签（B-18）。数值分支不变。
        """
        break_df = self.split_vec_to_df(breaks)
        
        # binning
        if is_numeric_dtype(dtm['value']):
            break_list = ['-inf'] + list(
                set(break_df.value.tolist()).difference(
                    {np.nan, '-inf', 'inf', 'Inf', '-Inf'})) + ['inf']
            break_list = sorted(list(map(float, break_list)))
            labels = [
                '[{},{})'.format(break_list[i], break_list[i + 1])
                for i in range(len(break_list) - 1)
            ]
            bin_chr = pd.cut(dtm['value'], break_list, right=False, labels=labels)
            
            binning = self.binning(dtm, bin_chr)
        else:
            if _is_single_bin_marker(breaks):
                # B-18：类别列无切点（RuleOptimBin 返回 [-inf, inf]）时，
                # 不再用 '-inf'/'inf' 去 merge 类别值（会得到 0 行空表），
                # 而是与数值分支语义一致：输出一箱，标签为全部观测类别。
                cats = sorted(dtm['value'].dropna().unique(), key=str)
                label = '%,%'.join(str(c) for c in cats)
                tmp = dtm.assign(bin_chr=label)
                binning = self.binning(tmp, tmp['bin_chr'])
                binning['bin_chr'] = (
                    binning['bin_chr'].astype('category')
                    .cat.set_categories([label], ordered=True))
                return binning.sort_values(
                    by='bin_chr').reset_index(drop=True)
            dtm = pd.merge(dtm, break_df, how='left', on='value')
            binning = self.binning(dtm, dtm['bin_chr'])
            # 保持分箱顺序与传入参数一致
            binning['bin_chr'] = binning['bin_chr'].astype(
                'category').cat.set_categories(
                    breaks, ordered=True)
            binning = binning.sort_values(by='bin_chr').reset_index(drop=True)
        
        return binning
    
    def binning_format(self, binning: pd.DataFrame) -> pd.DataFrame:
        """格式化分箱统计结果
        
        计算: count, count_distr, good, bad, badprob, lift, woe, bin_iv, total_iv, breaks
        
        参数:
            binning: 原始分箱统计 DataFrame
        
        返回:
            格式化后的 DataFrame

        WOE/IV 统一走 ``core.woe.compute_woe_iv``（T3.7）。``WOESpec`` 的
        ``drop_empty_bins=True`` 时先合并 count=0 的空箱（默认 False 不变）；
        ``method='pseudo_count'`` 时输出平滑 WOE/IV，并在 ``.attrs`` 标出
        ``woe_spec`` 与 ``search_iv``（``'pseudo_count'`` 或 ``'legacy'``）。
        """
        _pattern = re.compile(r"^\[(.*), *(.*)\)((%,%missing)*)")
        
        def _extract_breaks(x):
            gp23 = _pattern.match(x)
            breaks_string = x if gp23 is None else gp23.group(2)
            return breaks_string

        spec = self.woe_spec
        dropped_empty = []
        if getattr(spec, 'drop_empty_bins', False) and len(binning) > 0:
            binning, dropped_empty = _coalesce_small_bins(
                binning, 1, is_numeric=None)

        # B-17：空表（count.sum()==0）时 ``bad.sum()/count.sum()`` 是标量 0/0，
        # 会抛 RuntimeWarning: invalid value encountered in scalar divide。
        # 显式守卫：分母为 0 → 全体坏率视为 NaN，lift 随之 NaN（与"全好非空表
        # lift 为 NaN"的既有语义一致）；空表原样返回（W1 oracle 也产空表，不动）。
        _count_total = binning['good'].sum() + binning['bad'].sum()
        _bad_rate_all = (binning['bad'].sum() / _count_total
                         if _count_total else np.nan)

        woe_result = compute_woe_iv(
            binning['good'].to_numpy(), binning['bad'].to_numpy(),
            epsilon=self.epsilon, method=spec.method,
            strength=spec.strength, cap=spec.cap)

        # 与 legacy 保持一致的链式计算（WOE/IV 来自统一的 compute_woe_iv）
        binning = binning.assign(
            count=lambda x: x['good'] + x['bad'],
            bad_dist=woe_result.bad_dist,
            good_dist=woe_result.good_dist,
        ).assign(
            count_distr=lambda x: x['count'] / x['count'].sum(),
            badprob=lambda x: x['bad'] / x['count'],
            woe=woe_result.woe,
        ).assign(
            lift=lambda x: x['badprob'] / _bad_rate_all,
            bin_iv=woe_result.bin_iv,
        ).assign(total_iv=woe_result.total_iv)
        
        binning['breaks'] = binning['bin_chr'].apply(_extract_breaks)
        binning['is_special_values'] = binning['is_sv']
        binning['bin'] = binning['bin_chr'].astype('str')
        
        out = binning[[
            'variable', 'bin', 'count', 'count_distr', 'good', 'bad', 'badprob',
            'lift', 'woe', 'bin_iv', 'total_iv', 'breaks', 'is_special_values'
        ]]
        if spec.method != 'none' or spec.drop_empty_bins or spec.min_bin_count:
            out.attrs['woe_spec'] = dict(spec.__dict__)
            out.attrs['search_iv'] = (
                'pseudo_count'
                if spec.method != 'none' and spec.effective_in_search
                else 'legacy')
            if spec.drop_empty_bins:
                out.attrs['dropped_empty_bins'] = list(dropped_empty)
        return out


class InitBin(WOEBin):
    """细分箱基类
    
    用于初始化分箱，通常是等频或等宽分箱
    """
    
    @staticmethod
    def check_empty_bins(dtm: pd.DataFrame, breaks: List) -> List:
        """检查并移除空分箱
        
        参数:
            dtm: 输入数据
            breaks: 切分点列表
        
        返回:
            移除空分箱后的切分点
        """
        import re
        
        bins = pd.cut(dtm['value'], breaks, right=False)
        bin_sample_count = bins.value_counts()
        
        if np.any(bin_sample_count == 0):
            # 有空分箱，移除
            bin_sample_count = bin_sample_count[bin_sample_count != 0]
            bin_right = set([
                re.match(r'\[(.+),(.+)\)', str(i)).group(1)
                for i in bin_sample_count.index.astype('str')
                if re.match(r'\[(.+),(.+)\)', str(i))
            ]).difference({'-inf', 'inf'})
            breaks = sorted(list(map(float, ['-inf'] + list(bin_right) + ['inf'])))
        
        return breaks


class OptimBinMixin:
    """粗分箱 Mixin
    
    提供 initial_binning 方法，根据细分箱切分点生成分箱统计表
    """
    
    def initial_binning(self, dtm, breaks):
        """根据细分箱切分点生成分箱统计表
        
        参数:
            dtm: 输入数据
            breaks: 细分箱切分点
        
        返回:
            分箱统计 DataFrame
        """
        binning = self.binning_breaks(dtm, breaks)
        return self._initial_binning_finish(
            binning, is_numeric_dtype(dtm['value']))

    @staticmethod
    def _initial_binning_finish(binning, is_numeric):
        """initial_binning 的收尾步骤（W2 Phase 6 拆出，供缓存路径复用）。

        对给定 binning 表（列：variable/bin_chr/good/bad，行序 =
        ``binning_breaks`` 输出）补充 count/count_distr，并对类别型按
        badprob 降序重排 —— 与拆分前的 ``initial_binning`` 逐位一致；
        缓存路径以相同行序/dtype 的输入调用本方法，保证不稳定排序
        （quicksort）产生相同结果。
        """
        binning['count'] = binning['good'] + binning['bad']
        binning['count_distr'] = binning['count'] / binning['count'].sum()

        if not is_numeric:
            binning['badprob'] = binning['bad'] / binning['count']
            binning = binning.sort_values(
                by='badprob', ascending=False).reset_index(drop=True)

        return binning

    def initial_count_table(self, dtm, breaks, parent=None):
        """根据细分箱切分点生成粗分箱计数表（W2 Phase 2）。

        返回 :class:`~syriskmodels.scorecard.core.counts.BinCountTable`，
        行序与 ``initial_binning`` 输出**完全一致**（数值型按区间升序；
        类别型按 badprob 降序）。Tree / ChiMerge / Rule 内核只依赖该结构，
        不再在候选循环里操作原始 DataFrame。

        参数:
            dtm: 输入数据 (variable, y, value 三列)
            breaks: 细分箱切分点
            parent: 可选缓存 ``(父级 BinCountTable, 段边界)``（W2 Phase 6，
                由 :class:`ComposedWOEBin` 传入）。命中时通过段聚合构造
                计数表，避免对 ``dtm`` 重复 pd.cut/merge + groupby 全量
                扫描；构造结果与全新扫描逐位一致（校验失败自动回退扫描）。

        返回:
            BinCountTable
        """
        from syriskmodels.scorecard.core.counts import (
            BinCountTable,
            binning_from_segments,
        )

        is_num = is_numeric_dtype(dtm['value'])

        if parent is not None:
            parent_table, parent_bounds = parent
            if parent_bounds is not None:
                cached = binning_from_segments(
                    parent_table, parent_bounds, breaks, is_num)
                if cached is not None:
                    binning = self._initial_binning_finish(cached, is_num)
                    return BinCountTable.from_binning_df(
                        binning, is_numeric=is_num, epsilon=self.epsilon,
                        woe_spec=self.woe_spec)

        binning = self.initial_binning(dtm, breaks)
        return BinCountTable.from_binning_df(
            binning,
            is_numeric=is_num,
            epsilon=self.epsilon,
            woe_spec=self.woe_spec,
        )


class ComposedWOEBin(WOEBin):
    """组合分箱器
    
    将多个 WOEBin 实例按顺序组合使用。

    W2 Phase 6：链路上各级粗分箱复用上一级的计数表 —— 每级内核返回
    ``(breaks, 输入计数表, 段边界)``（``woebin_with_table``），下一级的
    ``initial_count_table`` 由段聚合构造（免 pd.cut/merge + groupby 全量
    重扫），``__call__`` 的最终 ``binning_breaks`` 同样命中缓存。缓存以
    **对象同一性**（weakref）为键，仅在库内部调用链上生效；单独调用
    ``woebin(dtm, breaks)`` / 自定义分箱器（无 ``woebin_with_table``）
    自动走原始扫描路径，行为不变。
    
    参数:
        bins: WOEBin 实例列表
        **kwargs: 其他参数
    """
    
    def __init__(self, bins: List[WOEBin], **kwargs):
        super().__init__(**kwargs)
        self.bins = bins
        # (weakref(dtm), weakref(breaks), (table, seg_bounds))；仅性能提示，
        # 不参与任何语义（weakref 不可 pickle → __getstate__ 中丢弃）
        self._counts_cache = None
    
    def woebin(self, dtm: pd.DataFrame, breaks: Optional[List] = None) -> List:
        """按顺序执行所有分箱器
        
        参数:
            dtm: 输入数据
            breaks: 初始切分点（可选）
        
        返回:
            最终切分点列表
        """
        import weakref

        current_breaks = breaks
        parent = None

        ctx = getattr(self, '_valid_search_ctx', None)
        for i, binner in enumerate(self.bins):
            smoothed_tree = _is_woe_smoothed_tree(binner)
            stability_tree = (ctx is not None and not smoothed_tree
                              and _is_tree_binner(binner))
            if i == 0 and current_breaks is None:
                # 第一个分箱器，无初始切分点
                if smoothed_tree:
                    current_breaks, table, seg_bounds = (
                        _tree_woebin_with_table_smoothed(binner, dtm))
                    parent = None if table is None else (table, seg_bounds)
                elif stability_tree:
                    vd = ctx['valid_dtm']
                    if isinstance(vd, Mapping):
                        vd = next(iter(vd.values()))
                    current_breaks, table, seg_bounds = (
                        _tree_woebin_with_table_stability(
                            binner, dtm, None, None, vd, ctx['spec'],
                            ctx.get('special_values')))
                    parent = None if table is None else (table, seg_bounds)
                else:
                    current_breaks = binner.woebin(dtm)
                    parent = None
            else:
                # 后续分箱器，使用前一个的切分点
                if smoothed_tree:
                    current_breaks, table, seg_bounds = (
                        _tree_woebin_with_table_smoothed(
                            binner, dtm, breaks=current_breaks, parent=parent))
                    parent = None if table is None else (table, seg_bounds)
                elif stability_tree:
                    vd = ctx['valid_dtm']
                    if isinstance(vd, Mapping):
                        vd = next(iter(vd.values()))
                    current_breaks, table, seg_bounds = (
                        _tree_woebin_with_table_stability(
                            binner, dtm, current_breaks, parent, vd,
                            ctx['spec'], ctx.get('special_values')))
                    parent = None if table is None else (table, seg_bounds)
                else:
                    with_table = getattr(binner, 'woebin_with_table', None)
                    if with_table is not None:
                        current_breaks, table, seg_bounds = with_table(
                            dtm, breaks=current_breaks, parent=parent)
                        parent = None if table is None else (table, seg_bounds)
                    else:
                        current_breaks = binner.woebin(
                            dtm, breaks=current_breaks)
                        parent = None

        # 为 __call__ 的最终 binning_breaks 缓存计数表（同一性校验）
        self._counts_cache = None
        if parent is not None:
            try:
                self._counts_cache = (
                    weakref.ref(dtm), weakref.ref(current_breaks), parent)
            except TypeError:
                # breaks 为不可弱引用对象（如 ndarray）→ 放弃缓存
                self._counts_cache = None

        return current_breaks

    def binning_breaks(self, dtm: pd.DataFrame, breaks: List) -> pd.DataFrame:
        """按照给定 breaks 分箱；命中 Phase 6 缓存时由段聚合直接构造。

        缓存命中条件（全部满足才使用，否则走父类原始扫描）：
        1. ``dtm`` 与本实例最近一次 ``woebin`` 收到的是**同一对象**
           （weakref 同一性；对象被回收后引用失效 → 自动 miss）；
        2. ``breaks`` 与该次 ``woebin`` 的返回是**同一对象**；
        3. ``binning_from_segments`` 的一致性校验通过（breaks 与段
           一一对应）。
        """
        cache = self._counts_cache
        if cache is not None:
            dtm_ref, breaks_ref, parent = cache
            if dtm_ref() is dtm and breaks_ref() is breaks:
                from syriskmodels.scorecard.core.counts import (
                    binning_from_segments,
                )
                cached = binning_from_segments(
                    parent[0], parent[1], breaks,
                    is_numeric_dtype(dtm['value']))
                if cached is not None:
                    return cached
        return super().binning_breaks(dtm, breaks)

    def __getstate__(self):
        state = self.__dict__.copy()
        # weakref 不可 pickle；缓存仅是性能提示，跨进程直接丢弃
        state['_counts_cache'] = None
        return state

    def __repr__(self):
        bin_names = [b.__class__.__name__ for b in self.bins]
        return f"ComposedWOEBin({bin_names})"
