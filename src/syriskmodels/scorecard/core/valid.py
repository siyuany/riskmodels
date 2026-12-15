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

import numpy as np
import pandas as pd

from syriskmodels.evaluate import psi as evaluate_psi
from syriskmodels.scorecard.core.woe import compute_woe_iv

__all__ = [
    'ValidSpec',
    'WOESpec',
    'woebin_valid_report',
    'apply_valid_gate',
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

#: ``woebin_valid_report`` 的基础列（§3.1.4）
REPORT_BASE_COLUMNS = (
    'variable', 'window', 'status', 'n_train', 'n_valid',
    'n_bins_before', 'n_bins_after', 'iv_train', 'iv_valid', 'iv_ratio',
    'psi', 'trend', 'trend_status', 'valid_checks', 'action',
    'unstable_reason',
)
#: §3.2.4 追加的稳定性列
REPORT_STABILITY_COLUMNS = (
    'psi_mode', 'psi_soft', 'psi_hard', 'psi_window', 'merges',
    'psi_before', 'psi_after',
)
#: ``woebin_valid_report`` 的固定列
REPORT_COLUMNS = REPORT_BASE_COLUMNS + REPORT_STABILITY_COLUMNS

#: 报告 status 枚举（§3.1.4）
VALID_REPORT_STATUSES = ('OK', 'COARSENED', 'UNSTABLE', 'NO_VALID', 'SKIPPED')


class _UnstableResult(str):
    """unstable_policy='status' 的返回值。

    仍是 ``str``（等于 ``'UNSTABLE'``），但可携带 ``_valid_report`` /
    ``_valid_spec``，供 ``woebin_valid_report`` 精确取回该变量的 UNSTABLE 行。
    """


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
                "ValidSpec: valid_role='oot'（OOT）会把样本外信息带入选择"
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
# Phase 3：valid gate 与稳定性约束的实现
# --------------------------------------------------------------------------- #

def _as_window_map(valid_dtm):
    """None / DataFrame / dict → dict[window, DataFrame]。"""
    if valid_dtm is None:
        return {}
    if isinstance(valid_dtm, Mapping):
        return dict(valid_dtm)
    return {'valid': valid_dtm}


def _sum_by_block(arr, blocks):
    a = np.asarray(arr, dtype='float64')
    return np.array([a[list(b)].sum() for b in blocks], dtype='float64')


def _n_regular(special):
    return int(len(special) - int(np.asarray(special, dtype=bool).sum()))


def _merge_blocks(blocks, special, k):
    """合并相邻普通块 k 与 k+1。"""
    new_blocks = list(blocks[:k]) + [tuple(blocks[k]) + tuple(blocks[k + 1])] + list(blocks[k + 2:])
    new_special = list(special[:k]) + [False] + list(special[k + 2:])
    return new_blocks, new_special


def _candidate_pairs(special):
    sp = list(special)
    for k in range(len(sp) - 1):
        if not sp[k] and not sp[k + 1]:
            yield k


def _badprob_gap(g, b, k):
    c1 = g[k] + b[k]
    c2 = g[k + 1] + b[k + 1]
    if c1 <= 0 or c2 <= 0:
        return float('inf')
    return abs(float(b[k] / c1) - float(b[k + 1] / c2))


def _state_iv(g, b, special, include_special, woe_spec=None):
    keep = np.ones(len(g), dtype=bool) if include_special else ~np.asarray(special, dtype=bool)
    if not keep.any():
        return 0.0
    ws = woe_spec if woe_spec is not None else WOESpec()
    return float(compute_woe_iv(
        g[keep], b[keep], method=ws.method, strength=ws.strength,
        cap=ws.cap).total_iv)


def _state_metrics(blocks, special, train_good, train_bad, win_infos, spec,
                   psi_soft_eff, woe_spec=None):
    """当前分块状态的 gate 指标（§3.1.2）。"""
    g = _sum_by_block(train_good, blocks)
    b = _sum_by_block(train_bad, blocks)
    tr_count = g + b
    sp = np.asarray(special, dtype=bool)
    n_bins = int((~sp).sum())
    iv_train = _state_iv(g, b, sp, spec.include_special, woe_spec)
    per = {}
    for w, info in win_infos.items():
        vg = _sum_by_block(info['good'], blocks)
        vb = _sum_by_block(info['bad'], blocks)
        vc = vg + vb
        keep_psi = np.ones(len(g), dtype=bool) if spec.psi_include_special else ~sp
        if vc[keep_psi].sum() > 0:
            psi_w = float(evaluate_psi(tr_count[keep_psi], vc[keep_psi]))
        else:
            psi_w = float('nan')
        iv_valid = _state_iv(vg, vb, sp, spec.include_special, woe_spec)
        ratio = iv_valid / max(iv_train, 1e-6)
        trend = float('nan')
        trend_status = 'skipped'
        if n_bins >= 3:
            tr_bp = np.divide(b, tr_count, out=np.full_like(b, np.nan), where=tr_count > 0)
            va_bp = np.divide(vb, vc, out=np.full_like(vb, np.nan), where=vc > 0)
            mask = (~sp) & np.isfinite(tr_bp) & np.isfinite(va_bp)
            if mask.sum() >= 3 and (np.unique(tr_bp[mask]).size > 1 or
                                    np.unique(va_bp[mask]).size > 1):
                try:
                    from scipy.stats import spearmanr
                    r = spearmanr(tr_bp[mask], va_bp[mask]).statistic
                except Exception:  # pragma: no cover
                    r = float('nan')
                if np.isfinite(r):
                    trend = float(r)
                    trend_status = 'ok'
                else:
                    trend_status = 'not_evaluable'
            else:
                trend_status = 'not_evaluable'
        trend_ok = (n_bins < 3) or (trend_status == 'skipped') or (
            trend_status == 'ok' and trend >= spec.trend_min)
        per[w] = {
            'psi': psi_w, 'iv_valid': float(iv_valid), 'iv_ratio': float(ratio),
            'trend': trend, 'trend_status': trend_status,
            'trend_ok': bool(trend_ok),
        }
    usable_psi = {w: x['psi'] for w, x in per.items() if np.isfinite(x['psi'])}
    if usable_psi:
        psi_window = max(usable_psi, key=usable_psi.get)
        psi_decision = float(usable_psi[psi_window])
    else:  # pragma: no cover - usable 窗口有数据时应有限
        psi_window = None
        psi_decision = float('nan')
    iv_ratio = min((x['iv_ratio'] for x in per.values()), default=float('nan'))
    trend_ok = all(x['trend_ok'] for x in per.values())
    if spec.gate_criterion == 'min_iv':
        # 实验模式：只看 IV（不含 PSI/趋势）的旧习惯近似，ValidSpec 已告警。
        other_ok = bool(iv_ratio >= spec.iv_ratio_min)
        gate_ok = other_ok
    else:
        other_ok = bool((iv_ratio >= spec.iv_ratio_min) and trend_ok)
        gate_ok = bool((psi_decision <= psi_soft_eff) and other_ok)
    return {
        'g': g, 'b': b, 'tr_count': tr_count, 'n_bins': n_bins,
        'iv_train': float(iv_train), 'per_window': per,
        'psi': usable_psi, 'psi_decision': psi_decision,
        'psi_window': psi_window, 'iv_ratio': float(iv_ratio),
        'trend_ok': bool(trend_ok), 'other_ok': bool(other_ok),
        'gate_ok': bool(gate_ok),
    }


def _select_merge_pair(good, bad, blocks, special, include_special,
                       woe_spec=None):
    """只用训练计数选合并对：IV 损失最小；tie-break badprob gap 小/左（T1.5）。

    签名故意只含训练计数参数，不含任何 valid 信息。
    """
    g = np.asarray(good, dtype='float64')
    b = np.asarray(bad, dtype='float64')
    bg = _sum_by_block(g, blocks)
    bb = _sum_by_block(b, blocks)
    cur = _state_iv(bg, bb, special, include_special, woe_spec)
    best = None
    for k in _candidate_pairs(special):
        nb, ns = _merge_blocks(blocks, special, k)
        ng = _sum_by_block(g, nb)
        nbb = _sum_by_block(b, nb)
        after = _state_iv(ng, nbb, ns, include_special, woe_spec)
        loss = cur - after
        gap = _badprob_gap(bg, bb, k)
        key = (loss, gap, k)
        if best is None or key < best[0]:
            best = (key, k)
    return None if best is None else best[1]


def _choose_psi_merge(blocks, special, train_good, train_bad, win_infos, spec,
                      psi_soft_eff, woe_spec=None):
    """后置合并候选：先最小化 max_w PSI，再 min Σ_w PSI，再 tie-break。"""
    bg = _sum_by_block(train_good, blocks)
    bb = _sum_by_block(train_bad, blocks)
    best = None
    for k in _candidate_pairs(special):
        nb, ns = _merge_blocks(blocks, special, k)
        m = _state_metrics(nb, ns, train_good, train_bad, win_infos, spec,
                           psi_soft_eff, woe_spec)
        psis = [x['psi'] for x in m['per_window'].values() if np.isfinite(x['psi'])]
        sum_psi = float(np.sum(psis)) if psis else float('inf')
        gap = _badprob_gap(bg, bb, k)
        key = (m['psi_decision'], sum_psi, gap, k)
        if best is None or key < best[0]:
            best = (key, k, m)
    return None if best is None else (best[1], best[2])


def _auto_psi_soft(blocks, special, train_good, train_bad, win_infos, spec):
    """§3.2.6 固定种子 bootstrap 校准 psi_soft（只用训练分布 + N_valid）。"""
    tr_count = _sum_by_block(train_good, blocks) + _sum_by_block(train_bad, blocks)
    keep = np.ones(len(tr_count), dtype=bool) if spec.psi_include_special else ~np.asarray(special, dtype=bool)
    p = tr_count[keep].astype('float64')
    if p.sum() <= 0:
        return spec.psi_soft
    p = p / p.sum()
    vals = []
    rng = np.random.default_rng(0)
    for _w, info in win_infos.items():
        n = int(info['count'].sum())
        if n <= 0:
            continue
        sims = []
        for _ in range(200):
            q = rng.multinomial(n, p).astype('float64') / n
            sims.append(float(evaluate_psi(p, q)))
        vals.append(float(np.quantile(sims, 0.95)))
    return float(min(vals)) if vals else spec.psi_soft


def _counts_from_valid(out, valid_dtm):
    """把 valid 数据用训练 bins 的 bin 标签映射，返回逐原箱计数（向量化快路径）。"""
    from pandas.api.types import is_numeric_dtype
    v = valid_dtm.reset_index(drop=True)
    values = v['value']
    y = v['y'].to_numpy()
    labels = out['bin'].astype(str).to_numpy()
    sp = out['is_special_values'].to_numpy(dtype=bool)
    n = len(labels)
    codes = np.full(len(v), -1, dtype='int64')
    try:
        if is_numeric_dtype(values):
            vals = values.to_numpy(dtype='float64', na_value=np.nan)
            non_idx = np.flatnonzero(~sp)
            import re
            edges = []
            for idx in non_idx:
                m = re.match(r'^\[(.*),(.*)\)$', labels[idx])
                if m is None:
                    raise ValueError('numeric label parse failed')
                edges.append(float(m.group(1)))
            edges.append(np.inf)
            c = np.searchsorted(np.asarray(edges, dtype='float64'),
                                vals, side='right') - 1
            c = np.where(np.isnan(vals), -1,
                         np.clip(c, 0, max(len(non_idx) - 1, 0)))
            known = c >= 0
            codes[known] = non_idx[c[known]]
            # 特殊值行：按 breaks 字符串（数值/ missing）覆盖
            sp_breaks = out['breaks'].to_numpy(dtype=object)
            for idx in np.flatnonzero(sp):
                br = sp_breaks[idx]
                if str(br) == 'missing' or (br is None):
                    mask = np.isnan(vals)
                else:
                    try:
                        mask = (vals == float(br)) & ~np.isnan(vals)
                    except (TypeError, ValueError):
                        mask = values.astype(str).to_numpy() == str(br)
                codes[mask] = idx
        else:
            token_to_idx = {}
            for idx in np.flatnonzero(~sp):
                for tok in labels[idx].split('%,%'):
                    token_to_idx[tok] = idx
            for i, x in enumerate(values.astype(str).to_numpy()):
                codes[i] = token_to_idx.get(x, -1)
            sp_breaks = out['breaks'].to_numpy(dtype=object)
            for idx in np.flatnonzero(sp):
                br = sp_breaks[idx]
                if str(br) == 'missing':
                    mask = values.isna().to_numpy()
                else:
                    mask = values.astype(str).to_numpy() == str(br)
                codes[mask] = idx
    except Exception:
        # 罕见的特殊值组合/混合 dtype → 回到 WOEBin.apply 的通用路径
        from syriskmodels.scorecard.core.base import WOEBin
        dtm = pd.DataFrame({
            'y': v['y'].to_numpy(),
            'variable': out['variable'].iloc[0] if len(out) else 'x',
            'value': v['value'].to_numpy(),
        })
        mapped = WOEBin.apply(dtm, out, value='bin')
        labels_idx = {lab: i for i, lab in enumerate(labels)}
        mapped_arr = mapped.to_numpy()
        codes = np.array([labels_idx.get(x, -1) if isinstance(x, str) else -1
                          for x in mapped_arr], dtype='int64')
    known = codes >= 0
    nb = n
    count = np.bincount(codes[known], minlength=nb).astype('float64')
    good = np.bincount(codes[known],
                       weights=(y[known] == 0).astype('float64'),
                       minlength=nb).astype('float64')
    bad = np.bincount(codes[known],
                      weights=(y[known] == 1).astype('float64'),
                      minlength=nb).astype('float64')
    return {'count': count, 'good': good, 'bad': bad,
            'n': int(len(v)), 'unseen': int((~known).sum())}

def _labels_to_new_label(out, block, is_numeric):
    labels = out['bin'].astype(str).to_numpy()[list(block)]
    if len(labels) == 1:
        return labels[0]
    if is_numeric:
        import re
        m1 = re.match(r'^\[(.*),(.*)\)$', labels[0])
        m2 = re.match(r'^\[(.*),(.*)\)$', labels[-1])
        if m1 is not None and m2 is not None:
            return f'[{m1.group(1)},{m2.group(2)})'
    return '%,%'.join(labels)


def _rebuild_after_merge(binner, out, blocks, special):
    """用合并后的块通过 binner.binning_format 重建（列集合与 woe 语义不变）。"""
    import re
    labels = out['bin'].astype(str).tolist()
    orig_sp = out['is_special_values'].to_numpy(dtype=bool)
    non_sp = [labels[i] for i in range(len(labels)) if not orig_sp[i]]
    is_numeric = all(re.match(r'^\[(.*),(.*)\)$', x) is not None for x in non_sp) if non_sp else True
    var = out['variable'].iloc[0] if 'variable' in out.columns else ''
    rows = []
    for k, block in enumerate(blocks):
        sub = out.iloc[list(block)]
        rows.append({
            'variable': var,
            'bin_chr': _labels_to_new_label(out, block, is_numeric),
            'good': int(sub['good'].sum()),
            'bad': int(sub['bad'].sum()),
            'is_sv': bool(special[k]),
        })
    raw = pd.DataFrame(rows)
    new_out = binner.binning_format(raw)
    # 保留元数据（woe_spec 等）
    for k, v in out.attrs.items():
        if k != 'valid_report':
            new_out.attrs[k] = v
    return new_out


def _valid_spec_record(spec):
    """ValidSpec → 原始 dict（避免对象进 pandas attrs，保证 attrs 可比较）。"""
    return {f.name: getattr(spec, f.name) for f in fields(ValidSpec)}


def _report_frame(rows):
    cols = list(REPORT_COLUMNS)
    if not rows:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(rows)
    for c in cols:
        if c not in df.columns:
            df[c] = np.nan
    return df[cols]


def _mk_row(variable, window, status, *, n_train, n_valid, n_bins_before,
            n_bins_after, metrics=None, per_window=None, spec, checks,
            action, unstable_reason, merges, psi_before, psi_after,
            psi_window):
    m = (per_window or {})
    row = {
        'variable': variable, 'window': window, 'status': status,
        'n_train': int(n_train), 'n_valid': int(n_valid),
        'n_bins_before': int(n_bins_before), 'n_bins_after': int(n_bins_after),
        'iv_train': np.nan, 'iv_valid': np.nan, 'iv_ratio': np.nan,
        'psi': np.nan, 'trend': np.nan, 'trend_status': 'skipped',
        'valid_checks': int(checks), 'action': action,
        'unstable_reason': unstable_reason,
        'psi_mode': spec.psi_mode, 'psi_soft': float(spec.psi_soft),
        'psi_hard': float(spec.psi_hard), 'psi_window': psi_window,
        'merges': int(merges), 'psi_before': psi_before,
        'psi_after': psi_after,
    }
    if metrics is not None:
        row['iv_train'] = metrics['iv_train']
        if m:
            row['iv_valid'] = m.get('iv_valid', np.nan)
            row['iv_ratio'] = m.get('iv_ratio', np.nan)
            row['psi'] = m.get('psi', np.nan)
            row['trend'] = m.get('trend', np.nan)
            row['trend_status'] = m.get('trend_status', 'skipped')
    return row


def apply_valid_gate(binner, out, train_dtm, valid_dtm, spec):
    """对单个变量的训练分箱表执行 §3.1.3 的 valid gate / §3.2 稳定性约束。

    由 ``WOEBin.__call__`` 在得到训练分箱表后调用。返回：
    * 默认 ``unstable_policy='flag'``：DataFrame（可能被合并），
      ``.attrs['valid_report']`` 为该变量的报告行；
    * ``unstable_policy='status'`` 且最终 UNSTABLE：字符串 ``'UNSTABLE'``。
    """
    if not isinstance(out, pd.DataFrame) or len(out) == 0:
        return out
    windows = _as_window_map(valid_dtm)
    if not windows:
        return out
    var = str(out['variable'].iloc[0]) if 'variable' in out.columns else ''
    n_train = int(out['count'].sum()) if 'count' in out.columns else int(len(out))
    n_bins_before = int((~out['is_special_values'].to_numpy(dtype=bool)).sum())
    train_good = out['good'].to_numpy(dtype='float64')
    train_bad = out['bad'].to_numpy(dtype='float64')
    blocks = [tuple([i]) for i in range(len(out))]
    special = out['is_special_values'].to_numpy(dtype=bool).tolist()
    _ws = out.attrs.get('woe_spec')
    woe_spec = (_ws if isinstance(_ws, WOESpec)
                else WOESpec.parse(_ws) if _ws is not None else WOESpec())

    usable = {}
    skip_reason = {}
    for w, vd in windows.items():
        if vd is None:
            skip_reason[w] = 'missing_in_valid'
            continue
        if len(vd) < spec.valid_min_rows:
            skip_reason[w] = 'valid_min_rows'
            continue
        if vd['value'].dropna().nunique() <= 1:
            skip_reason[w] = 'constant_in_valid'
            continue
        try:
            info = _counts_from_valid(out, vd)
        except Exception:  # pragma: no cover - apply 失败时不影响训练切分
            skip_reason[w] = 'valid_apply_failed'
            continue
        if info['count'].sum() <= 0:
            skip_reason[w] = 'no_mapped_rows'
            continue
        usable[w] = info
    for w, why in skip_reason.items():
        nv = len(windows[w]) if windows[w] is not None else 0
        warnings.warn(
            f'woebin valid gate: {var} window={w!r} SKIPPED（{why}, '
            f'n_valid={nv}）', UserWarning, stacklevel=2)

    def _skip_report():
        rows = []
        for w in windows:
            nr = usable.get(w)
            rows.append(_mk_row(
                var, w, 'SKIPPED', n_train=n_train, n_valid=int(len(windows[w])) if windows[w] is not None else 0,
                n_bins_before=n_bins_before, n_bins_after=n_bins_before,
                spec=spec, checks=0, action='skip',
                unstable_reason=skip_reason.get(w), merges=0,
                psi_before=np.nan, psi_after=np.nan, psi_window=None))
        if len(windows) > 1:
            rows.append(_mk_row(
                var, 'overall', 'SKIPPED', n_train=n_train, n_valid=0,
                n_bins_before=n_bins_before, n_bins_after=n_bins_before,
                spec=spec, checks=0, action='skip',
                unstable_reason='all_windows_skipped', merges=0,
                psi_before=np.nan, psi_after=np.nan, psi_window=None))
        return rows

    if not usable:
        rows = _skip_report()
        out.attrs['valid_report'] = _report_frame(rows).to_dict('records')
        out.attrs['valid_spec'] = _valid_spec_record(spec)
        return out

    if spec.psi_threshold == 'auto':
        psi_soft_eff = _auto_psi_soft(blocks, special, train_good, train_bad,
                                      usable, spec)
    else:
        psi_soft_eff = float(spec.psi_soft)

    metrics = _state_metrics(blocks, special, train_good, train_bad, usable,
                             spec, psi_soft_eff, woe_spec)
    psi_before = metrics['psi_decision']
    checks = 1
    merges = 0
    mode = spec.psi_mode
    if mode == 'soft' and float(spec.psi_lambda) == 0.0:
        # §3.2.8 T2.8：soft, lambda=0 等价于无约束（切分同 none）
        mode = 'none'

    if mode != 'none':
        if mode == 'post_merge':
            while (metrics['psi_decision'] > psi_soft_eff and
                   metrics['n_bins'] > spec.min_bins):
                cand = _choose_psi_merge(blocks, special, train_good, train_bad,
                                         usable, spec, psi_soft_eff, woe_spec)
                if cand is None:
                    break
                k, after = cand
                if after['psi_decision'] >= metrics['psi_decision']:
                    break
                blocks, special = _merge_blocks(blocks, special, k)
                merges += 1
                metrics = after
            # L3：仍 >psi_hard → 强制合并到 min_bins（即使不改善）
            while (metrics['psi_decision'] > spec.psi_hard and
                   metrics['n_bins'] > spec.min_bins):
                cand = _choose_psi_merge(blocks, special, train_good, train_bad,
                                         usable, spec, psi_soft_eff, woe_spec)
                if cand is None:
                    break
                blocks, special = _merge_blocks(blocks, special, cand[0])
                merges += 1
                metrics = cand[1]
        elif mode in ('hard', 'soft'):
            # 这两个模式的逐候选内核约束在 kernels 里实现；此处兜底做 post_merge。
            while (metrics['psi_decision'] > psi_soft_eff and
                   metrics['n_bins'] > spec.min_bins):
                cand = _choose_psi_merge(blocks, special, train_good, train_bad,
                                         usable, spec, psi_soft_eff, woe_spec)
                if cand is None:
                    break
                k, after = cand
                if after['psi_decision'] >= metrics['psi_decision']:
                    break
                blocks, special = _merge_blocks(blocks, special, k)
                merges += 1
                metrics = after
            while (metrics['psi_decision'] > spec.psi_hard and
                   metrics['n_bins'] > spec.min_bins):
                cand = _choose_psi_merge(blocks, special, train_good, train_bad,
                                         usable, spec, psi_soft_eff, woe_spec)
                if cand is None:
                    break
                blocks, special = _merge_blocks(blocks, special, cand[0])
                merges += 1
                metrics = cand[1]

        # 通用 gate：仍不通过且还有预算 → 只用训练 IV 损失选合并对
        while (not metrics['gate_ok'] and checks < spec.max_valid_checks and
               metrics['n_bins'] > spec.min_bins and
               metrics['psi_decision'] <= psi_soft_eff):
            k = _select_merge_pair(train_good, train_bad, blocks, special,
                                   spec.include_special, woe_spec)
            if k is None:
                break
            blocks, special = _merge_blocks(blocks, special, k)
            merges += 1
            checks += 1
            metrics = _state_metrics(blocks, special, train_good, train_bad,
                                     usable, spec, psi_soft_eff, woe_spec)

    # 状态判定
    if mode == 'none':
        status = 'OK'
        reason = None
    else:
        psi_hard_ok = metrics['psi_decision'] <= spec.psi_hard
        psi_soft_ok = metrics['psi_decision'] <= psi_soft_eff
        if psi_hard_ok and metrics['other_ok']:
            if psi_soft_ok:
                status = 'OK' if merges == 0 else 'COARSENED'
            else:
                # L2：合并已无法再改善 PSI，但仍 <= psi_hard → 保留当前切分
                status = 'COARSENED'
            reason = None
        else:
            status = 'UNSTABLE'
            reason = ('psi_gt_hard' if not psi_hard_ok else 'gate_failed')

    final_out = out if merges == 0 else _rebuild_after_merge(
        binner, out, blocks, special)

    rows = []
    final_n_bins = metrics['n_bins']
    for w in windows:
        if w in skip_reason:
            rows.append(_mk_row(
                var, w, 'SKIPPED', n_train=n_train,
                n_valid=int(len(windows[w])) if windows[w] is not None else 0,
                n_bins_before=n_bins_before, n_bins_after=final_n_bins,
                spec=spec, checks=checks,
                action='skip', unstable_reason=skip_reason[w], merges=merges,
                psi_before=psi_before,
                psi_after=metrics['psi_decision'],
                psi_window=metrics['psi_window']))
            continue
        pw = metrics['per_window'].get(w, {})
        rows.append(_mk_row(
            var, w, status, n_train=n_train, n_valid=usable[w]['n'],
            n_bins_before=n_bins_before, n_bins_after=final_n_bins,
            metrics=metrics, per_window=pw, spec=spec, checks=checks,
            action=('merge' if merges else ('unstable' if status == 'UNSTABLE' else 'keep')),
            unstable_reason=reason if status == 'UNSTABLE' else None,
            merges=merges, psi_before=psi_before,
            psi_after=metrics['psi_decision'],
            psi_window=metrics['psi_window']))
    if len(windows) > 1:
        _ww = metrics['psi_window']
        _worst = (metrics['per_window'].get(_ww, {}) if _ww else {})
        rows.append(_mk_row(
            var, 'overall', status, n_train=n_train,
            n_valid=sum(usable[w]['n'] for w in usable),
            n_bins_before=n_bins_before, n_bins_after=final_n_bins,
            metrics=metrics, per_window={
                'iv_valid': _worst.get('iv_valid', np.nan),
                'iv_ratio': _worst.get('iv_ratio', np.nan),
                'psi': metrics['psi_decision'],
                'trend': _worst.get('trend', np.nan),
                'trend_status': _worst.get('trend_status', 'skipped'),
                'trend_ok': _worst.get('trend_ok', False),
            },
            spec=spec, checks=checks,
            action=('merge' if merges else ('unstable' if status == 'UNSTABLE' else 'keep')),
            unstable_reason=reason if status == 'UNSTABLE' else None,
            merges=merges, psi_before=psi_before,
            psi_after=metrics['psi_decision'],
            psi_window=metrics['psi_window']))

    _effective = float(psi_soft_eff)
    for _row in rows:
        _row['psi_soft'] = _effective
    report = _report_frame(rows)
    report.attrs['psi_soft_effective'] = _effective
    if status == 'COARSENED':
        logging_warn(
            f'woebin valid gate: {var} COARSENED（merges={merges}, '
            f'psi={metrics["psi_decision"]:.4g}, checks={checks}）')
    elif status == 'UNSTABLE':
        warnings.warn(
            f'woebin valid gate: {var} UNSTABLE（reason={reason}, '
            f'psi={metrics["psi_decision"]:.4g}）; 当前策略 '
            f'unstable_policy={spec.unstable_policy!r}', UserWarning, stacklevel=2)
        logging_warn(f'woebin valid gate: {var} UNSTABLE ({reason})')
    logging_info(
        f'woebin valid gate: {var} status={status} psi='
        f'{metrics["psi_decision"]:.4g} checks={checks} merges={merges}')

    if status == 'UNSTABLE' and spec.unstable_policy == 'status':
        res = _UnstableResult('UNSTABLE')
        res._valid_report = report
        res._valid_spec = spec
        res._psi_soft_effective = _effective
        return res

    final_out.attrs['valid_report'] = report.to_dict('records')
    final_out.attrs['valid_spec'] = _valid_spec_record(spec)
    final_out.attrs['psi_soft_effective'] = _effective
    return final_out


def _log_helpers():
    from syriskmodels import logging as _logging
    return _logging


def logging_warn(msg):
    _log_helpers().warn(msg)


def logging_info(msg):
    _log_helpers().info(msg)


def woebin_valid_report(dt_train, dt_valid, bins, target=None, spec=None):
    """生成验证集 gate 的逐变量报告（§3.1.4 / §3.2.4）。

    优先使用 ``woebin(..., valid=...)`` 时写入各变量 DataFrame
    ``.attrs['valid_report']`` 的 gate 快照（与内部判定逐行一致，含
    n_bins_before/after、valid_checks、merges、psi_before/after 等）。
    若 bins 没有该 metadata（例如外部直接构造），则基于最终 bins 重算一份
    单次诊断（n_bins_before == n_bins_after，valid_checks=1）。

    返回列 = :data:`REPORT_COLUMNS`；按 ``variable, window`` 排序；
    ``.attrs['spec']`` 为规范化后的 :class:`ValidSpec`。
    """
    frames = []
    effective = {}
    spec_out = spec if isinstance(spec, ValidSpec) else None
    for v, val in bins.items():
        if isinstance(val, pd.DataFrame) and 'valid_report' in val.attrs:
            rep = val.attrs['valid_report']
            frames.append(rep.copy() if isinstance(rep, pd.DataFrame)
                          else pd.DataFrame(rep))
            if spec_out is None and 'valid_spec' in val.attrs:
                vs = val.attrs['valid_spec']
                spec_out = vs if isinstance(vs, ValidSpec) else ValidSpec.parse(vs)
            if 'psi_soft_effective' in val.attrs:
                effective[v] = float(val.attrs['psi_soft_effective'])
        elif hasattr(val, '_valid_report'):
            frames.append(pd.DataFrame(val._valid_report))
            if spec_out is None:
                spec_out = getattr(val, '_valid_spec', None)
            eff = getattr(val, '_psi_soft_effective', None)
            if eff is not None:
                effective[v] = float(eff)
    if spec_out is not None and not isinstance(spec_out, ValidSpec):
        spec_out = ValidSpec.parse(spec_out)
    if frames:
        out = pd.concat(frames, ignore_index=True)
    else:
        # 兜底：没有 gate 元数据时，对最终 bins 重算一次（不再合并）。
        spec_out = spec_out or ValidSpec.parse(spec)
        out = _recompute_report(dt_train, dt_valid, bins, target, spec_out)
    if spec_out is None:
        spec_out = ValidSpec.parse(spec)
    # 统一列顺序 & 排序
    for c in REPORT_COLUMNS:
        if c not in out.columns:
            out[c] = np.nan
    out = out[list(REPORT_COLUMNS)].sort_values(
        ['variable', 'window'], kind='mergesort').reset_index(drop=True)
    out.attrs['spec'] = spec_out
    out.attrs['psi_soft_effective'] = effective
    return out




def _to_long_valid(vdf, v, target):
    """宽表(或长表) valid → 当前变量的长表 (y, variable, value)。"""
    if not isinstance(vdf, pd.DataFrame):
        return None
    if {'y', 'value', 'variable'} <= set(vdf.columns):
        return vdf
    if target is None:
        raise ValueError(
            'woebin_valid_report: 传宽表 valid 时必须给 target（目标列名）')
    if target not in vdf.columns:
        raise ValueError(
            f'woebin_valid_report: valid 需要与 y 同名的列 {target!r}')
    if v not in vdf.columns:
        return None
    return pd.DataFrame({
        'y': vdf[target].to_numpy(),
        'variable': v,
        'value': vdf[v].to_numpy(),
    })


def _recompute_report(dt_train, dt_valid, bins, target, spec):
    """兜底：没有 gate 元数据时，对最终 bins 做一次只读诊断。

    ``dt_valid`` 可为宽表（与 woebin 的 dt/valid 同 schema）或长表；
    宽表按变量构造 ``{'y': ..., 'variable': v, 'value': ...}``。
    未提供 valid（None / {}）时输出 ``status='NO_VALID'`` 的行。
    """
    rows = []
    windows = _as_window_map(dt_valid)
    for v, val in bins.items():
        if not isinstance(val, pd.DataFrame) or len(val) == 0:
            continue
        sp = val['is_special_values'].to_numpy(dtype=bool)
        n_bins = int((~sp).sum())
        train_good = val['good'].to_numpy(dtype='float64')
        train_bad = val['bad'].to_numpy(dtype='float64')
        blocks = [tuple([i]) for i in range(len(val))]
        special = sp.tolist()
        if not windows:
            rows.append(_mk_row(
                v, 'valid', 'NO_VALID', n_train=int(val['count'].sum()),
                n_valid=0, n_bins_before=n_bins, n_bins_after=n_bins,
                spec=spec, checks=0, action='none', merges=0,
                unstable_reason='no_valid_provided', psi_before=np.nan,
                psi_after=np.nan, psi_window=None))
            continue
        long_by_w = {}
        skip = {}
        for w, vdf in windows.items():
            if vdf is None:
                skip[w] = 'missing_in_valid'
                continue
            long = _to_long_valid(vdf, v, target)
            if long is None:
                skip[w] = 'missing_in_valid'
                continue
            long_by_w[w] = long
        usable = {}
        for w, long in long_by_w.items():
            if len(long) < spec.valid_min_rows:
                skip[w] = 'valid_min_rows'; continue
            if long['value'].dropna().nunique() <= 1:
                skip[w] = 'constant_in_valid'; continue
            try:
                usable[w] = _counts_from_valid(val, long)
            except Exception:  # pragma: no cover
                skip[w] = 'valid_apply_failed'
        if not usable:
            for w in windows:
                rows.append(_mk_row(
                    v, w, 'SKIPPED', n_train=int(val['count'].sum()),
                    n_valid=int(len(long_by_w[w])) if w in long_by_w else 0,
                    n_bins_before=n_bins, n_bins_after=n_bins, spec=spec,
                    checks=0, action='skip', unstable_reason=skip.get(w),
                    merges=0, psi_before=np.nan, psi_after=np.nan,
                    psi_window=None))
            continue
        _wsv = val.attrs.get('woe_spec')
        _wsp = (_wsv if isinstance(_wsv, WOESpec)
                else WOESpec.parse(_wsv) if _wsv is not None else WOESpec())
        m = _state_metrics(blocks, special, train_good, train_bad, usable, spec,
                           float(spec.psi_soft), _wsp)
        for w in windows:
            if w in skip:
                rows.append(_mk_row(
                    v, w, 'SKIPPED', n_train=int(val['count'].sum()),
                    n_valid=int(len(long_by_w[w])) if w in long_by_w else 0,
                    n_bins_before=n_bins, n_bins_after=n_bins, spec=spec,
                    checks=1, action='skip', unstable_reason=skip[w],
                    merges=0, psi_before=m['psi_decision'],
                    psi_after=m['psi_decision'], psi_window=m['psi_window']))
            else:
                status = 'OK' if m['gate_ok'] else 'UNSTABLE'
                rows.append(_mk_row(
                    v, w, status, n_train=int(val['count'].sum()),
                    n_valid=usable[w]['n'], n_bins_before=n_bins,
                    n_bins_after=n_bins, metrics=m,
                    per_window=m['per_window'][w], spec=spec,
                    checks=1,
                    action='keep' if status == 'OK' else 'unstable',
                    unstable_reason=None if status == 'OK' else 'gate_failed',
                    merges=0, psi_before=m['psi_decision'],
                    psi_after=m['psi_decision'],
                    psi_window=m['psi_window']))
    return _report_frame(rows)
