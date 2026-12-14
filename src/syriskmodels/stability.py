# -*- encoding: utf-8 -*-
"""跨时间稳定性与监控（W3 架构计划 Phase 5，纯新增）。

只观测，不改分箱、不改模型：给定已打分的样本（含时间列）、已训练的分箱
``bins`` 与 :class:`StabilityConfig`，按时段产出

* ``summary``：period / n / bad_rate / auc / ks / auc_delta / ks_delta /
  psi_score / psi_var_max / level
* ``psi_detail``：period / variable / psi
* ``alerts``：period / metric / value / threshold / level

PSI 只调用 :func:`syriskmodels.evaluate.psi` 与
:func:`syriskmodels.scorecard.api.evaluation.woebin_psi`，**不在本模块复制
PSI 公式**（同一性约束：方法学的稳定性分箱与这里的监控必须共用同一口径）。
AUC/KS 复用 :func:`syriskmodels.evaluate.model_perf`（全好/全坏 → NaN）。

告警分级（§3.5.3）::

    insufficient_sample  n < min_period_size（只看样本量，不判稳定性）
    alert               psi_score >= psi_alert 或 psi_var_max >= psi_alert
    warn                psi_warn <= psi_score < psi_alert
    ok                  其余

本模块不 import ``bench/``（不随 wheel 发布）；不产生任何切分点。
"""

from __future__ import annotations

import contextlib
import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from syriskmodels.evaluate import gains_table, model_perf, psi
from syriskmodels.scorecard.api.evaluation import woebin_psi

__all__ = [
    'Period',
    'StabilityConfig',
    'StabilityReport',
    'StabilityError',
    'StabilityConfigError',
    'slice_periods',
    'compute_stability',
    'write_monitor_report',
]


class StabilityError(Exception):
    """跨时间稳定性与监控的基类异常。"""


class StabilityConfigError(StabilityError, ValueError):
    """``StabilityConfig`` 字段非法，或配置与数据不匹配。"""


@dataclass(frozen=True)
class Period:
    """显式时段：[start, end) 半开区间，label 是它的短名字。"""

    label: str
    start: Any
    end: Any


def _require(cond, msg):
    if not cond:
        raise StabilityConfigError(msg)


@dataclass(frozen=True)
class StabilityConfig:
    """跨时间稳定性监控的配置（§3.5.2）。

    ``periods`` / ``freq`` / ``n_periods`` 三选一；其余字段默认值见计划。
    """

    time_col: str
    periods: 'tuple[Period, ...] | None' = None
    freq: 'str | None' = None
    n_periods: 'int | None' = None
    base: str = 'first'
    psi_warn: float = 0.10
    psi_alert: float = 0.25
    min_period_size: int = 200
    monitor_variables: bool = True
    score_col: str = 'score'
    target_col: str = 'target'

    def __post_init__(self):
        _require(isinstance(self.time_col, str) and self.time_col,
                 'time_col 必须是非空字符串')
        for name in ('score_col', 'target_col'):
            v = getattr(self, name)
            _require(isinstance(v, str) and v, f'{name} 必须是非空字符串')
        _require(isinstance(self.monitor_variables, bool),
                 'monitor_variables 必须是 bool')

        n_spec = sum(x is not None for x in (self.periods, self.freq, self.n_periods))
        _require(n_spec == 1,
                 'periods / freq / n_periods 三选一：必须且只能给一个')

        if self.periods is not None:
            if isinstance(self.periods, (str, bytes)) or not hasattr(self.periods, '__iter__'):
                raise StabilityConfigError('periods 必须是 Period 的序列')
            periods = tuple(self.periods)
            _require(len(periods) >= 1, 'periods 不能为空')
            labels = []
            for p in periods:
                _require(isinstance(p, Period), 'periods 的元素必须是 Period')
                _require(isinstance(p.label, str) and p.label,
                         'Period.label 必须是非空字符串')
                try:
                    _require(p.start < p.end, f'Period {p.label!r} 必须 start < end')
                except TypeError as exc:
                    raise StabilityConfigError(
                        f'Period {p.label!r} 的 start/end 不可比较: {exc}') from exc
                labels.append(p.label)
            _require(len(set(labels)) == len(labels), 'Period.label 不能重复')
            try:
                ordered = sorted(periods, key=lambda p: p.start)
                for a, b in zip(ordered, ordered[1:]):
                    _require(not (b.start < a.end),
                             f'periods 不能重叠: {a.label!r} 与 {b.label!r}')
            except TypeError as exc:
                raise StabilityConfigError(f'periods 的 start 不可比较: {exc}') from exc
            object.__setattr__(self, 'periods', periods)

        if self.freq is not None:
            _require(isinstance(self.freq, str) and self.freq,
                     'freq 必须是非空字符串')
            try:
                from pandas.tseries.frequencies import to_offset
                to_offset(self.freq)
            except Exception as exc:
                raise StabilityConfigError(
                    f'freq 不是合法的 pandas offset alias: {self.freq!r}') from exc

        if self.n_periods is not None:
            _require(isinstance(self.n_periods, (int, np.integer))
                     and not isinstance(self.n_periods, bool)
                     and int(self.n_periods) >= 2,
                     'n_periods 必须是 >= 2 的整数')

        for name in ('psi_warn', 'psi_alert'):
            v = getattr(self, name)
            try:
                ok = math.isfinite(float(v))
            except (TypeError, ValueError):
                ok = False
            _require(ok, f'{name} 必须是有限数值')
        _require(0 < float(self.psi_warn) < float(self.psi_alert),
                 '需满足 0 < psi_warn < psi_alert')

        _require(isinstance(self.min_period_size, (int, np.integer))
                 and not isinstance(self.min_period_size, bool)
                 and int(self.min_period_size) >= 1,
                 'min_period_size 必须是 >= 1 的整数')

        _require(isinstance(self.base, str) and self.base, 'base 必须是非空字符串')
        if self.periods is not None:
            allowed = {'first', 'train'} | {p.label for p in self.periods}
            _require(self.base in allowed,
                     f'base={self.base!r} 不是 "first"/"train"/某个 period label')
        else:
            _require(self.base in ('first', 'train'),
                     'freq / n_periods 模式下 base 只能是 "first" 或 "train"')


# --------------------------------------------------------------------------- #
# 时段切分
# --------------------------------------------------------------------------- #
def _time_series(work, cfg):
    """把 time_col 规整成可比较的序列（数值原样；否则尝试 datetime）。"""
    raw = work[cfg.time_col]
    if pd.api.types.is_numeric_dtype(raw) or pd.api.types.is_datetime64_any_dtype(raw):
        return raw
    try:
        return pd.to_datetime(raw)
    except Exception as exc:  # noqa: BLE001
        raise StabilityConfigError(
            f'time_col={cfg.time_col!r} 既非数值也无法解析为时间: {exc}') from exc


def _freq_labels(t, cfg):
    """按 pandas offset alias 切段；返回（labels 数组, 有序 label 列表, 边界表）。"""
    dt = pd.to_datetime(pd.Series(t)).reset_index(drop=True)
    tmp = pd.DataFrame({'t': dt})
    gb = tmp.groupby(pd.Grouper(key='t', freq=cfg.freq))
    # 注意：gb.ngroup() 的索引是按“组排序后的原行索引”给的（不是原行序）。
    # 未按时间排序的输入若直接 .to_numpy() 会把 _period 贴错行 —— 必须 reindex 回原行序。
    codes = gb.ngroup().reindex(tmp.index).to_numpy()
    bounds = gb.size().index  # 含空组；label = 左边界（按时间升序）
    if len(bounds) and (bounds == bounds.normalize()).all():
        fmt = '%Y-%m-%d'
    else:
        fmt = '%Y-%m-%d %H:%M:%S'
    label_of = np.array([pd.Timestamp(b).strftime(fmt) for b in bounds], dtype=object)
    labels = label_of[codes]
    rows = []
    for i, b in enumerate(bounds):
        lab = label_of[i]
        n = int((labels == lab).sum())
        if n == 0:
            continue
        nxt = bounds[i + 1] if i + 1 < len(bounds) else None
        if nxt is None:
            try:
                nxt = pd.Timestamp(b) + pd.tseries.frequencies.to_offset(cfg.freq)
            except Exception:  # noqa: BLE001
                nxt = pd.NaT
        rows.append({'period': lab, 'start': pd.Timestamp(b), 'end': nxt, 'n': n})
    order = [r['period'] for r in rows]  # 按时间（bounds 升序），不是首现顺序
    return labels, order, rows


def _n_periods_labels(t, cfg):
    tt = np.asarray(t)
    order = np.argsort(tt, kind='stable')
    ranks = np.empty(len(tt), dtype=np.int64)
    ranks[order] = np.arange(len(tt))
    codes = (ranks * int(cfg.n_periods) // len(tt)).astype(np.int64)
    all_labels = np.array([f'P{i + 1}' for i in range(int(cfg.n_periods))], dtype=object)
    labels = all_labels[codes]
    order = [lab for lab in all_labels.tolist() if (labels == lab).any()]
    rows = []
    for lab in order:
        sub = tt[labels == lab]
        rows.append({'period': lab,
                     'start': sub.min() if len(sub) else pd.NaT,
                     'end': sub.max() if len(sub) else pd.NaT,
                     'n': int(len(sub))})
    return labels, order, rows


def slice_periods(df: pd.DataFrame, cfg: StabilityConfig) -> pd.DataFrame:
    """按时段切分，返回**副本**并新增 ``_period`` 列。

    * 时间列为 NaN 的行被丢弃（数量记在 ``out.attrs['n_dropped_na_time']``）；
    * 区间一律 ``[start, end)`` 半开（边界值归右期）；
    * 支持 ``periods``（显式）/ ``freq``（pandas offset alias）/ ``n_periods``（等频）；
    * 非空时段少于 2 个 → :class:`StabilityError`。
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError('df 必须是 pandas.DataFrame')
    if not isinstance(cfg, StabilityConfig):
        raise TypeError('cfg 必须是 StabilityConfig')
    if cfg.time_col not in df.columns:
        raise StabilityConfigError(f'time_col={cfg.time_col!r} 不在 df 中')

    time = _time_series(df, cfg)
    na_mask = time.isna().to_numpy()
    n_dropped = int(na_mask.sum())
    work = df.loc[~na_mask].copy()
    t = time.loc[~na_mask]

    if cfg.periods is not None:
        labels = np.array([None] * len(work), dtype=object)
        ts = pd.Series(t.to_numpy(), index=work.index)
        for p in cfg.periods:
            mask = ((ts >= p.start) & (ts < p.end)).to_numpy()
            labels[mask] = p.label
        order = [p.label for p in cfg.periods if (labels == p.label).any()]
        rows = []
        for p in cfg.periods:
            n = int((labels == p.label).sum())
            if n:
                rows.append({'period': p.label, 'start': p.start,
                             'end': p.end, 'n': n})
    elif cfg.freq is not None:
        labels, order, rows = _freq_labels(t.to_numpy(), cfg)
    else:
        labels, order, rows = _n_periods_labels(t.to_numpy(), cfg)

    keep = pd.notna(labels)
    work = work.loc[keep].copy()
    work['_period'] = labels[keep].astype(object)

    if len(order) < 2:
        raise StabilityError('至少需要 2 个非空时段')

    bounds = pd.DataFrame(rows, columns=['period', 'start', 'end', 'n'])
    bounds['n'] = bounds['n'].astype(int)
    work.attrs['n_dropped_na_time'] = n_dropped
    work.attrs['periods'] = list(order)
    work.attrs['period_bounds'] = bounds
    return work


# --------------------------------------------------------------------------- #
# 指标
# --------------------------------------------------------------------------- #
def _score_dist(scores, breaks, categories):
    """用与 gains_table 相同的 breaks 求分数分布（pd.cut 口径一致）。"""
    cat = pd.cut(scores, bins=breaks)
    vc = cat.value_counts(sort=False)
    vc = vc.reindex(categories, fill_value=0)
    arr = vc.to_numpy(dtype='float64')
    total = arr.sum()
    if total > 0:
        arr = arr / total
    return arr


@contextlib.contextmanager
def _reuse_woebin_ply():
    """compute_stability 内部用：缓存同一基准帧的 woebin_ply 结果。

    woebin_psi(base, cmp, bins) 每次调用都会重新 woebin_ply(base)；
    12 期 × 20 变量时这是主要开销（实测 ~2.4s → ~1.6s）。这里在
    compute_stability 期间给 transform.woebin_ply 套一个按
    (对象身份, value, replace_blank) 记忆的包装，退出时恢复原函数。
    """
    from syriskmodels.scorecard.api import transform as _tf

    orig = _tf.woebin_ply
    cache = {}

    def cached(dt, bins, *args, **kwargs):
        key = (id(dt), kwargs.get('value'), kwargs.get('replace_blank'))
        if key not in cache:
            cache[key] = orig(dt, bins, *args, **kwargs)
        return cache[key]

    _tf.woebin_ply = cached
    try:
        yield
    finally:
        _tf.woebin_ply = orig


def _variable_psi(base_frame, cmp_frame, bins):
    """调 woebin_psi，返回（variable → psi 的 dict）。"""
    detail = woebin_psi(base_frame, cmp_frame, bins)
    if detail is None or len(detail) == 0:
        return {}
    return detail.groupby('variable')['psi'].first().to_dict()


def _base_time_overlaps(base_df, cfg, bounds):
    if cfg.time_col not in base_df.columns:
        return False
    raw = base_df[cfg.time_col]
    try:
        if (pd.api.types.is_numeric_dtype(raw)
                or pd.api.types.is_datetime64_any_dtype(raw)):
            bt = raw
        else:
            bt = pd.to_datetime(raw)
    except Exception:  # noqa: BLE001
        return False
    for _, row in bounds.iterrows():
        start, end = row['start'], row['end']
        try:
            if pd.isna(end):   # 末期没有下一段边界 → 视为开区间（只看 >= start）
                hit = (bt >= start).any()
            else:              # [start, end) 半开：边界时间归右期
                hit = ((bt >= start) & (bt < end)).any()
        except TypeError:
            continue
        if hit:
            return True
    return False


def compute_stability(df_scored, bins, cfg: StabilityConfig, *, base_df=None):
    """按时段算稳定性指标与告警，返回 :class:`StabilityReport`。

    复用 ``evaluate.model_perf``（auc/ks）、``evaluate.psi``（分数 PSI，breaks
    来自 ``gains_table(..., return_breaks=True)``）与
    ``scorecard.api.evaluation.woebin_psi``（变量 PSI）。

    注意：分数 breaks 只覆盖基准期的分数范围，比较期落在范围外的分数会被
    ``pd.cut`` 丢成 NaN；若某期分数全在范围外 → 分布为空 → ``psi_score`` 为
    NaN，此时 ``level`` 记 ``alert``（不能当 ``ok``）。基准期太小（如 1 行）
    ``gains_table`` 无法分箱时退化为单箱（各期 psi=0）。
    """
    if not isinstance(cfg, StabilityConfig):
        raise TypeError('cfg 必须是 StabilityConfig')
    for col in (cfg.score_col, cfg.target_col, cfg.time_col):
        if col not in df_scored.columns:
            raise StabilityConfigError(f'{col!r} 不在 df_scored 中')

    sliced = slice_periods(df_scored, cfg)
    n_dropped = int(sliced.attrs.get('n_dropped_na_time', 0))
    labels = list(sliced.attrs.get('periods', []))
    bounds = sliced.attrs.get('period_bounds')
    groups = {lab: sliced.loc[sliced['_period'] == lab] for lab in labels}

    # ---- 基准期 ----
    base_label = None
    if cfg.base == 'first':
        base_label = labels[0]
        base_frame = groups[base_label]
    elif cfg.base == 'train':
        if base_df is None:
            raise StabilityConfigError("base='train' 需要提供 base_df")
        if not _base_time_overlaps(base_df, cfg, bounds):
            raise StabilityConfigError(
                "base='train' 但训练集不在任何时段内（time_col 与 periods 不相交）")
        base_frame = base_df
    else:
        if cfg.base not in groups:
            raise StabilityConfigError(f'base={cfg.base!r} 不是有效的 period label')
        base_label = cfg.base
        base_frame = groups[base_label]

    for col in (cfg.score_col, cfg.target_col):
        if col not in base_frame.columns:
            raise StabilityConfigError(f'基准数据缺少列 {col!r}')

    # ---- 分数 PSI：breaks 由基准期分数经 gains_table 得到，各期同箱 ----
    base_scores = base_frame[cfg.score_col]
    base_y = base_frame[cfg.target_col]
    try:
        _, breaks = gains_table(base_y, base_scores, return_breaks=True)
    except Exception:  # noqa: BLE001 — 极小基准（如 1 行）gains_table 无法分箱
        breaks = None
    if breaks is None or len(breaks) < 2:
        # 退化：基准期太小无法用 gains_table 定 breaks → 单箱，各期 psi=0
        breaks = np.array([-np.inf, np.inf], dtype=float)
    base_cat = pd.cut(base_scores, bins=breaks)
    categories = base_cat.cat.categories
    base_dist = _score_dist(base_scores, breaks, categories)

    rows = []
    psi_rows = []
    alert_rows = []

    with _reuse_woebin_ply():
        for lab in labels:
          d = groups[lab]
          n = int(len(d))
          y = d[cfg.target_col]
          s = d[cfg.score_col]
          perf = model_perf(y, s)  # 全好/全坏 → NaN，不抛
          auc = float(perf['auc'])
          ks = float(perf['ks'])
          valid_y = y[y.isin([0, 1])]
          bad_rate = float(valid_y.mean()) if len(valid_y) else float('nan')

          dist = _score_dist(s, breaks, categories)
          if dist.sum() > 0:
              psi_score = float(psi(base_dist, dist))
          else:
              # 该期分数全落在基准期 breaks 之外 → 分布为空 → PSI 无定义
              psi_score = float('nan')

          psi_var_max = float('nan')
          if cfg.monitor_variables and bins:
              var_map = _variable_psi(base_frame, d, bins)
              for var, val in var_map.items():
                  psi_rows.append({'period': lab, 'variable': var,
                                   'psi': float(val)})
              if var_map:
                  psi_var_max = float(max(var_map.values()))

          if n < cfg.min_period_size:
              level = 'insufficient_sample'
          elif not np.isfinite(psi_score):
              # PSI 算不出来（分数全越界）不是“安全” → 按 alert 处理，交人复核
              level = 'alert'
          elif (psi_score >= cfg.psi_alert) or (psi_var_max >= cfg.psi_alert):
              level = 'alert'
          elif psi_score >= cfg.psi_warn:
              level = 'warn'
          else:
              level = 'ok'

          rows.append({
              'period': lab, 'n': n, 'bad_rate': bad_rate,
              'auc': auc, 'ks': ks,
              'auc_delta': np.nan, 'ks_delta': np.nan,
              'psi_score': psi_score, 'psi_var_max': psi_var_max,
              'level': level,
          })

          if level == 'insufficient_sample':
              alert_rows.append({'period': lab, 'metric': 'n', 'value': float(n),
                                 'threshold': float(cfg.min_period_size),
                                 'level': level})
          elif not np.isfinite(psi_score):
              alert_rows.append({'period': lab, 'metric': 'psi_score',
                                 'value': float('nan'),
                                 'threshold': float(cfg.psi_alert),
                                 'level': 'alert'})
          else:
              if psi_score >= cfg.psi_alert:
                  alert_rows.append({'period': lab, 'metric': 'psi_score',
                                     'value': psi_score,
                                     'threshold': float(cfg.psi_alert),
                                     'level': 'alert'})
              elif psi_score >= cfg.psi_warn:
                  alert_rows.append({'period': lab, 'metric': 'psi_score',
                                     'value': psi_score,
                                     'threshold': float(cfg.psi_warn),
                                     'level': 'warn'})
              if psi_var_max >= cfg.psi_alert:
                  alert_rows.append({'period': lab, 'metric': 'psi_var_max',
                                     'value': psi_var_max,
                                     'threshold': float(cfg.psi_alert),
                                     'level': 'alert'})

    summary_cols = ['period', 'n', 'bad_rate', 'auc', 'ks', 'auc_delta',
                    'ks_delta', 'psi_score', 'psi_var_max', 'level']
    summary = pd.DataFrame(rows, columns=summary_cols)

    # auc/ks 相对基准期的 delta（不设阈值，只给数）
    if base_label is not None:
        base_auc = float(summary.loc[summary['period'] == base_label, 'auc'].iloc[0])
        base_ks = float(summary.loc[summary['period'] == base_label, 'ks'].iloc[0])
    else:
        bperf = model_perf(base_frame[cfg.target_col], base_frame[cfg.score_col])
        base_auc, base_ks = float(bperf['auc']), float(bperf['ks'])
    summary['auc_delta'] = summary['auc'] - base_auc
    summary['ks_delta'] = summary['ks'] - base_ks

    psi_detail = pd.DataFrame(psi_rows, columns=['period', 'variable', 'psi'])
    alerts = pd.DataFrame(alert_rows,
                          columns=['period', 'metric', 'value', 'threshold', 'level'])
    return StabilityReport(summary=summary, psi_detail=psi_detail, alerts=alerts,
                           config=cfg, n_dropped_na_time=n_dropped,
                           periods=bounds)


# --------------------------------------------------------------------------- #
# 报告对象与落盘
# --------------------------------------------------------------------------- #
def _clean_json(v):
    if isinstance(v, (pd.Timestamp,)):
        return None if pd.isna(v) else v.isoformat()
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        f = float(v)
        return None if math.isnan(f) else f
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if v is pd.NaT or v is None:
        return None
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    return v


def _records(df):
    out = []
    for rec in df.to_dict('records'):
        out.append({k: _clean_json(v) for k, v in rec.items()})
    return out


def _environment():
    import platform
    import sys

    import scipy

    return {
        'python': sys.version.split()[0],
        'platform': platform.platform(),
        'numpy': np.__version__,
        'pandas': pd.__version__,
        'scipy': scipy.__version__,
    }


@dataclass(frozen=True)
class StabilityReport:
    """稳定性监控结果（``summary`` / ``psi_detail`` / ``alerts``）。"""

    summary: pd.DataFrame
    psi_detail: pd.DataFrame
    alerts: pd.DataFrame
    config: StabilityConfig
    n_dropped_na_time: int
    periods: 'pd.DataFrame | None' = None  # 时段↔样本量↔起止时间（periods.csv 用）

    def to_json(self, path=None) -> Path:
        """写 monitor.json；``path`` 为空时按默认 run_id 落 dist/stability/。"""
        if path is None:
            return write_monitor_report(self, formats=('json',)) / 'monitor.json'
        return _write_json(self, Path(path))

    def to_excel(self, path) -> Path:
        """写 monitor.xlsx（summary / psi_detail / alerts 三个 sheet）。"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with pd.ExcelWriter(path) as writer:
            self.summary.to_excel(writer, sheet_name='summary', index=False)
            self.psi_detail.to_excel(writer, sheet_name='psi_detail', index=False)
            self.alerts.to_excel(writer, sheet_name='alerts', index=False)
        return path

    def format_text(self) -> str:
        """控制台摘要（不 print，返回字符串）。"""
        lines = [
            f'Stability report (base={self.config.base}, '
            f'n_dropped_na_time={self.n_dropped_na_time})',
            self.summary.to_string(index=False),
        ]
        if len(self.alerts):
            lines.append('alerts:')
            lines.append(self.alerts.to_string(index=False))
        return '\n'.join(lines)


def _payload(report: StabilityReport):
    cfg = report.config
    return {
        'suite': 'stability',
        'generated_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'environment': _environment(),
        'config': {
            'time_col': cfg.time_col,
            'periods': None if cfg.periods is None else [
                {'label': p.label, 'start': _clean_json(p.start),
                 'end': _clean_json(p.end)} for p in cfg.periods],
            'freq': cfg.freq,
            'n_periods': cfg.n_periods,
            'base': cfg.base,
            'psi_warn': cfg.psi_warn,
            'psi_alert': cfg.psi_alert,
            'min_period_size': cfg.min_period_size,
            'monitor_variables': cfg.monitor_variables,
            'score_col': cfg.score_col,
            'target_col': cfg.target_col,
        },
        'n_dropped_na_time': int(report.n_dropped_na_time),
        'summary': _records(report.summary),
        'psi_detail': _records(report.psi_detail),
        'alerts': _records(report.alerts),
        'periods': [] if report.periods is None else _records(report.periods),
    }


def _write_json(report: StabilityReport, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as fh:
        json.dump(_payload(report), fh, ensure_ascii=False, indent=2, default=str)
        fh.write('\n')
    return path


def write_monitor_report(report: StabilityReport, *, out_dir='dist', run_id=None,
                         formats=('json',)) -> Path:
    """落盘：``<out_dir>/stability/<run_id>/monitor.json``（及可选 xlsx / csv）。

    ``formats`` 可以含 ``'json'`` / ``'xlsx'`` / ``'csv'``（默认只做 json）。
    返回产物目录（Path）。
    """
    if run_id is None:
        run_id = 'stability_' + datetime.now().strftime('%Y%m%dT%H%M%S')
    folder = Path(out_dir) / 'stability' / str(run_id)
    folder.mkdir(parents=True, exist_ok=True)

    fmts = set(formats or ())
    _write_json(report, folder / 'monitor.json')
    if 'xlsx' in fmts:
        report.to_excel(folder / 'monitor.xlsx')
    if 'csv' in fmts:
        if report.periods is not None:
            report.periods.to_csv(folder / 'periods.csv', index=False)
        else:
            report.summary[['period', 'n']].to_csv(folder / 'periods.csv', index=False)
    return folder
