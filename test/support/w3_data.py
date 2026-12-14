# -*- encoding: utf-8 -*-
"""W3 验收数据生成器（合成数据 + 五元指纹）。

按 ``docs/plans/w3-test-data.md`` §3.3 实现（Phase 1–3）：

* 只用 ``np.random.default_rng(seed).random()`` / ``.integers()``（P1，对齐
  ``test/test_rng_fingerprint.py`` 钉住的流）；不碰全局随机状态；
* 目标坏数用 **排序取 top-k** 精确命中（不用 binomial）；
* 五元指纹：``params_sha256 / stream_sha256 / data_sha256 / column_crc32 /
  generator_version``；
* 场景：``main_50k_7f``、``stability_3x20k``（+ ``_mild``）、
  ``stability_12x1k``、``woe_edges_200``、``no_signal_5k``、
  ``mixed_types_500``。

本模块**不 import** ``syriskmodels`` 的任何算法模块：只依赖 numpy / pandas /
标准库。验收断言由消费方测试（``test/test_w3_data_generator.py``）负责。
"""
from __future__ import annotations

import hashlib
import json
import zlib

import numpy as np
import pandas as pd

GENERATOR_VERSION = 1
DEFAULT_SEED = 20261214
MANIFEST_VERSION = 1
CONTRACT = 'same scenario+seed+params+generator_version -> same stream_sha256 & data_sha256'

DATE_START = '2025-01-01'

# --------------------------------------------------------------------------- #
# 漂移注入的目标箱占比（§3.3.4）
#
# 校准方式：基准分布取均匀 5 箱 [0.2]*5，取 q(λ) ∝ exp(-λ·i)，数值求 λ 使
# sum((0.2 - q) * ln(0.2 / q)) 恰等于目标 PSI。下面的数字是 6 位小数、归一化后
# 的 q；实际生成后用 ``evaluate.psi`` 口径复算（见 meta['drift']）。
# --------------------------------------------------------------------------- #
_Q_BY_PSI = {
    '0.05': [0.268038, 0.228642, 0.195036, 0.166369, 0.141916],
    '0.10': [0.298829, 0.238370, 0.190143, 0.151673, 0.120986],
    '0.15': [0.323378, 0.244804, 0.185322, 0.140292, 0.106204],
    '0.30': [0.381370, 0.255592, 0.171296, 0.114802, 0.076940],
}


def _shares(target_psi: float) -> list:
    """目标 PSI → 5 箱占比（已归一化）。"""
    key = f'{target_psi:.2f}'
    q = np.asarray(_Q_BY_PSI[key], dtype='float64')
    return (q / q.sum()).tolist()


# --------------------------------------------------------------------------- #
# 场景参数表（§3.3.2）。只放 JSON 可序列化的值。
# --------------------------------------------------------------------------- #
SCENARIOS = {
    'main_50k_7f': {
        'n_rows': 50000,
        'n_features': 7,
        'bad_rate': 0.05,
        'signal_betas': [1.2, 0.8, 0.5, 0.0, 0.0, 0.0, 0.0],
        'noise_scale': 0.5,
        'corr_f0_f1': 0.5,
        'train_ratio': 0.7,
    },
    'stability_3x20k': {
        'n_periods': 3,
        'period_size': 20000,
        'n_features': 20,
        'bad_rate_by_period': [0.05, 0.06, 0.08],
        'drift_targets': [0.0, 0.15, 0.30],
        'signal_betas': [1.2, 0.8, 0.5] + [0.0] * 17,
        'noise_scale': 0.5,
        'corr_f0_f1': 0.5,
        'n_bins': 5,
    },
    'stability_3x20k_mild': {
        'n_periods': 3,
        'period_size': 20000,
        'n_features': 20,
        'bad_rate_by_period': [0.05, 0.055, 0.06],
        'drift_targets': [0.0, 0.05, 0.10],
        'signal_betas': [1.2, 0.8, 0.5] + [0.0] * 17,
        'noise_scale': 0.5,
        'corr_f0_f1': 0.5,
        'n_bins': 5,
    },
    'stability_12x1k': {
        'n_periods': 12,
        'period_size': 1000,
        'n_features': 20,
        'bad_rate_by_period': [0.05] * 12,
        'drift_targets': [0.0] * 12,
        'signal_betas': [1.2, 0.8, 0.5] + [0.0] * 17,
        'noise_scale': 0.5,
        'corr_f0_f1': 0.5,
        'n_bins': 5,
    },
    'woe_edges_200': {
        'n_rows': 200,
        'n_features': 2,
        'bad_rate': 0.05,
    },
    'no_signal_5k': {
        'n_rows': 5000,
        'n_features': 11,
        'bad_rate': 0.05,
        'corr_f0_f1': 0.0,
    },
    'mixed_types_500': {
        'n_rows': 500,
        'n_features': 3,
        'bad_rate': 0.05,
        'signal_betas': [1.2, 0.8],
        'noise_scale': 0.5,
        'corr_f0_f1': 0.5,
    },
}


# --------------------------------------------------------------------------- #
# RNG 记录器（只暴露 random / integers）
# --------------------------------------------------------------------------- #
class RngRecorder:
    """包一层 Generator：只允许 ``random`` / ``integers``，并累计 ``stream_sha256``。"""

    __slots__ = ('_rng', '_hasher', '_calls')

    def __init__(self, rng: np.random.Generator):
        self._rng = rng
        self._hasher = hashlib.sha256()
        self._calls = 0

    def random(self, size=None):
        arr = np.asarray(self._rng.random(size))
        self._feed(arr)
        return arr

    def integers(self, low, high=None, size=None):
        arr = np.asarray(self._rng.integers(low, high, size))
        self._feed(arr)
        return arr

    def _feed(self, arr: np.ndarray) -> None:
        arr = np.ascontiguousarray(arr)
        if arr.dtype.kind == 'f':
            arr = arr.astype('<f8', copy=False)
            tag = b'float64'
        elif arr.dtype.kind in 'iu':
            arr = arr.astype('<i8', copy=False)
            tag = b'int64'
        else:  # pragma: no cover - 生成器从不生成其它 dtype
            raise TypeError(f'RngRecorder 只记录数值数组，得到 {arr.dtype}')
        self._hasher.update(self._calls.to_bytes(4, 'little'))
        self._hasher.update(tag)
        self._hasher.update(str(arr.shape).encode('ascii'))
        self._hasher.update(arr.tobytes())
        self._calls += 1

    @property
    def stream_sha256(self) -> str:
        return self._hasher.hexdigest()


# --------------------------------------------------------------------------- #
# 通用小工具
# --------------------------------------------------------------------------- #
def _features(rec: RngRecorder, n: int, k: int, corr_f0_f1: float = 0.0) -> np.ndarray:
    """逐元素构造 k 列特征：每列 = 4 个独立 U 的二进制加权和 - 常数。"""
    out = np.empty((n, k), dtype='float64')
    for j in range(k):
        u = rec.random((n, 4))
        out[:, j] = (u[:, 0] * 0.5 + u[:, 1] * 0.25 + u[:, 2] * 0.125
                     + u[:, 3] * 0.0625) - 0.46875
    if k >= 2 and corr_f0_f1:
        w = float(corr_f0_f1)
        out[:, 1] = w * out[:, 0] + (1.0 - w) * out[:, 1]
    return out


def _score(rec: RngRecorder, feats: np.ndarray, betas, noise_scale: float) -> np.ndarray:
    n = feats.shape[0]
    score = np.full(n, -0.25, dtype='float64')
    for j, beta in enumerate(betas):
        score = score + beta * feats[:, j]
    return score + noise_scale * (rec.random(n) - 0.5)


def _topk_labels(score: np.ndarray, bad_rate: float) -> np.ndarray:
    """精确 top-k 坏样本（不用 binomial）。"""
    n = score.shape[0]
    k = int(round(bad_rate * n))
    y = np.zeros(n, dtype='int64')
    if k > 0:
        y[np.argsort(score, kind='stable')[-k:]] = 1
    return y


def _topk_labels_from_key(key: np.ndarray, bad_rate: float) -> np.ndarray:
    """用独立随机键取 top-k（no_signal_5k：完全不看特征）。"""
    return _topk_labels(key, bad_rate)


def _fixed_rank_edges(values: np.ndarray, n_bins: int) -> np.ndarray:
    """固定秩边界：``sorted[rank_i*n - 1]``（不用 np.quantile，避免插值差异）。"""
    s = np.sort(values)
    n = s.shape[0]
    ranks = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    return np.array([float(s[int(round(r * n)) - 1]) for r in ranks], dtype='float64')


def _allocate_counts(q, n: int) -> np.ndarray:
    """最大余数法取整；余数按箱序（稳定）左侧分配。"""
    raw = np.asarray(q, dtype='float64') * n
    base = np.floor(raw).astype(np.int64)
    rem = int(n - base.sum())
    if rem > 0:
        order = np.argsort(-(raw - base), kind='stable')
        for i in order[:rem]:
            base[i] += 1
    return base


def _psi_counts(base_counts, cmp_counts) -> float:
    """与 ``evaluate.psi`` 同式的 PSI（这里只为 meta 落数，不 import 被测包）。"""
    b = np.asarray(base_counts, dtype='float64')
    c = np.asarray(cmp_counts, dtype='float64')
    b = b / b.sum()
    c = c / c.sum()
    return float(np.sum((b - c) * np.log(b / c)))


def _month_start(period_index: int) -> str:
    """'2025-01-01' 起逐月（字符串输出，避开时区）。"""
    total = period_index
    year = 2025 + total // 12
    month = total % 12 + 1
    return f'{year:04d}-{month:02d}-01'


# --------------------------------------------------------------------------- #
# 场景实现
# --------------------------------------------------------------------------- #
def _gen_main(n, k, bad_rate, signal_betas, noise_scale, corr_f0_f1, train_ratio, rec):
    feats = _features(rec, n, k, corr_f0_f1)
    score = _score(rec, feats, signal_betas, noise_scale)
    y = _topk_labels(score, bad_rate)
    split = np.where(np.arange(n) < int(round(train_ratio * n)), 'train', 'valid')
    df = pd.DataFrame({f'f{j}': feats[:, j] for j in range(k)})
    df['target'] = y
    df['split'] = pd.Series(split, dtype=object)
    return df, {'split_counts': df['split'].value_counts().to_dict()}


def _gen_drift(rec, n_periods, period_size, k, bad_rates, drift_targets,
               signal_betas, noise_scale, corr_f0_f1, n_bins):
    """稳定性子场景：逐期生成，第 0 期定边界，其后按目标箱占比注入 f0 漂移。"""
    frames = []
    edges = None
    bounds = None
    shares = None
    psi_achieved = []
    p0_counts = None
    for t in range(n_periods):
        feats = _features(rec, period_size, k, corr_f0_f1)
        if t == 0:
            edges = _fixed_rank_edges(feats[:, 0], n_bins)
            s = np.sort(feats[:, 0])
            bounds = np.concatenate(([float(s[0])], edges, [float(s[-1])]))
            bid0 = np.searchsorted(edges, feats[:, 0], side='right')
            p0_counts = np.bincount(bid0, minlength=n_bins).astype(np.int64)
            shares = [p0_counts.tolist()]
        elif drift_targets[t] > 0:
            q = _shares(float(drift_targets[t]))
            counts = _allocate_counts(q, period_size)
            bid = np.repeat(np.arange(n_bins), counts)
            bid = bid[np.argsort(rec.random(period_size), kind='stable')]
            u = rec.random(period_size)
            feats[:, 0] = bounds[bid] + u * (bounds[bid + 1] - bounds[bid])
            shares.append(counts.tolist())
            psi_achieved.append(_psi_counts(p0_counts, counts))
        else:
            bid = np.searchsorted(edges, feats[:, 0], side='right')
            shares.append(np.bincount(bid, minlength=n_bins).astype(np.int64).tolist())
            psi_achieved.append(_psi_counts(p0_counts, shares[-1]))
        score = _score(rec, feats, signal_betas, noise_scale)
        y = _topk_labels(score, bad_rates[t])
        frame = pd.DataFrame({f'f{j}': feats[:, j] for j in range(k)})
        frame['target'] = y
        frame['period'] = np.full(period_size, t, dtype='int64')
        frame['date'] = pd.Series([_month_start(t)] * period_size, dtype=object)
        frames.append(frame)
    df = pd.concat(frames, ignore_index=True)
    drift = {
        'targets': [float(x) for x in drift_targets],
        'psi_achieved': [0.0 if i == 0 else float(psi_achieved[i - 1])
                         for i in range(n_periods)],
        'n_bins': n_bins,
        'edges': [float(e) for e in edges],
        'shares': shares,
    }
    return df, {'drift': drift}


def _gen_no_signal(n, k, bad_rate, corr_f0_f1, rec):
    feats = _features(rec, n, k, corr_f0_f1)
    key = rec.random(n)                       # 独立随机键，完全不看特征
    y = _topk_labels_from_key(key, bad_rate)
    df = pd.DataFrame({f'f{j}': feats[:, j] for j in range(k)})
    df['target'] = y
    return df, {}


def _gen_mixed_types(n, bad_rate, signal_betas, noise_scale, corr_f0_f1, rec):
    feats = _features(rec, n, 2, corr_f0_f1)
    u = rec.random(n)
    cat = ['low' if v < 0.5 else 1 for v in u]     # str + int 混排
    score = _score(rec, feats, signal_betas, noise_scale)
    y = _topk_labels(score, bad_rate)
    df = pd.DataFrame({'f0': feats[:, 0], 'f1': feats[:, 1],
                       'cat_mixed': pd.Series(cat, dtype=object),
                       'target': y})
    return df, {}


def _woe_edges_frame(rec: RngRecorder, n: int):
    cat = ['small'] * 3 + ['zero_bad'] * 4 + ['zero_good'] * 4 + ['normal'] * 189
    y = [0, 0, 1] + [0] * 4 + [1] * 4 + [0] * 184 + [1] * 5
    u = rec.random(n)
    order = np.argsort(u, kind='stable')
    edge_num = np.empty(n, dtype='float64')
    edge_num[order[:100]] = -(1.0 + u[order[:100]])
    edge_num[order[100:]] = 1.0 + u[order[100:]]
    df = pd.DataFrame({'edge_num': edge_num,
                       'edge_cat': pd.Series(cat, dtype=object),
                       'target': np.asarray(y, dtype='int64')})
    meta = {
        'breaks_list': {'edge_num': ['0', '1'],
                        'edge_cat': ['small', 'zero_bad', 'zero_good', 'normal']},
        'expected_cells': {
            'edge_num': {'[0.0,1.0)': {'count': 0, 'good': 0, 'bad': 0}},
            'edge_cat': {'small': {'count': 3, 'good': 2, 'bad': 1},
                         'zero_bad': {'count': 4, 'good': 4, 'bad': 0},
                         'zero_good': {'count': 4, 'good': 0, 'bad': 4},
                         'normal': {'count': 189, 'good': 184, 'bad': 5}},
        },
    }
    return df, meta


# --------------------------------------------------------------------------- #
# 指纹
# --------------------------------------------------------------------------- #
def _canonical_json(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=False, allow_nan=False).encode('utf-8')


def _column_crc32(series: pd.Series) -> str:
    """单列 CRC32（沿用 golden 的 ``_column_checksum`` 思路：逐行 repr 规范化）。"""
    parts = []
    for value in series.tolist():
        if isinstance(value, float):
            parts.append('nan' if value != value else repr(value))
        elif isinstance(value, (np.floating,)):
            v = float(value)
            parts.append('nan' if v != v else repr(v))
        elif isinstance(value, (np.integer,)):
            parts.append(str(int(value)))
        else:
            parts.append(repr(value))
    return format(zlib.crc32('\x1f'.join(parts).encode('utf-8')) & 0xFFFFFFFF, '08x')


def _data_sha256(df: pd.DataFrame) -> str:
    """规范化 DataFrame 字节的 sha256（§3.3.6）。"""
    h = hashlib.sha256()
    n = len(df)
    for col in df.columns:
        name = str(col).encode('utf-8')
        h.update(len(name).to_bytes(4, 'little'))
        h.update(name)
        s = df[col]
        kind = s.dtype.kind
        if kind == 'f':
            h.update(b'float64')
            h.update(n.to_bytes(8, 'little'))
            h.update(np.ascontiguousarray(s.to_numpy(dtype='<f8')).tobytes())
        elif kind in 'iu':
            h.update(b'int64')
            h.update(n.to_bytes(8, 'little'))
            h.update(np.ascontiguousarray(s.to_numpy(dtype='<i8')).tobytes())
        else:
            h.update(b'object')
            h.update(n.to_bytes(8, 'little'))
            vals = [v if isinstance(v, str) else str(v) for v in s.tolist()]
            h.update(b'\x1f'.join(v.encode('utf-8') for v in vals))
    return h.hexdigest()


def canonical_fingerprint(df: pd.DataFrame, meta: dict) -> dict:
    """五元指纹：params / stream / data / column_crc32 / generator_version。"""
    payload = {
        'scenario': meta['scenario'],
        'seed': meta['seed'],
        'params': meta['params'],
        'generator_version': meta['generator_version'],
    }
    return {
        'params_sha256': hashlib.sha256(_canonical_json(payload)).hexdigest(),
        'stream_sha256': meta['stream_sha256'],
        'data_sha256': _data_sha256(df),
        'column_crc32': {str(c): _column_crc32(df[c]) for c in df.columns},
        'generator_version': meta['generator_version'],
    }


# --------------------------------------------------------------------------- #
# 主入口
# --------------------------------------------------------------------------- #
def generate(scenario: str, seed: int = DEFAULT_SEED, params: dict | None = None):
    """生成场景，返回 ``(df, meta)``。meta 含 ``fingerprint`` 五元指纹。"""
    if scenario not in SCENARIOS:
        raise KeyError(f'未知场景 {scenario!r}；可选: {sorted(SCENARIOS)}')
    p = dict(SCENARIOS[scenario])
    if params:
        unknown = set(params) - set(p)
        if unknown:
            raise KeyError(f'未知参数 {sorted(unknown)}（场景 {scenario}）')
        p.update(params)

    rec = RngRecorder(np.random.default_rng(int(seed)))
    if scenario == 'main_50k_7f':
        df, extra = _gen_main(p['n_rows'], p['n_features'], p['bad_rate'],
                              p['signal_betas'], p['noise_scale'],
                              p['corr_f0_f1'], p['train_ratio'], rec)
    elif scenario in ('stability_3x20k', 'stability_3x20k_mild', 'stability_12x1k'):
        df, extra = _gen_drift(rec, p['n_periods'], p['period_size'],
                               p['n_features'], p['bad_rate_by_period'],
                               p['drift_targets'], p['signal_betas'],
                               p['noise_scale'], p['corr_f0_f1'], p['n_bins'])
    elif scenario == 'no_signal_5k':
        df, extra = _gen_no_signal(p['n_rows'], p['n_features'], p['bad_rate'],
                                   p['corr_f0_f1'], rec)
    elif scenario == 'mixed_types_500':
        df, extra = _gen_mixed_types(p['n_rows'], p['bad_rate'], p['signal_betas'],
                                     p['noise_scale'], p['corr_f0_f1'], rec)
    elif scenario == 'woe_edges_200':
        df, extra = _woe_edges_frame(rec, p['n_rows'])
    else:  # pragma: no cover - 不可达（SCENARIOS 已穷举）
        raise AssertionError(scenario)

    meta = {
        'scenario': scenario,
        'seed': int(seed),
        'generator_version': GENERATOR_VERSION,
        'params': p,
        'n_rows': int(len(df)),
        'columns': [str(c) for c in df.columns],
        'stream_sha256': rec.stream_sha256,
    }
    meta.update(extra)
    meta['fingerprint'] = canonical_fingerprint(df, meta)
    return df, meta


__all__ = ['SCENARIOS', 'GENERATOR_VERSION', 'DEFAULT_SEED', 'MANIFEST_VERSION',
           'CONTRACT', 'RngRecorder', 'generate', 'canonical_fingerprint']
