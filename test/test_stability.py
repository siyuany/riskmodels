# -*- encoding: utf-8 -*-
"""W3 架构 Phase 5：stability.py 的用例（T-9..T-15 + 配置校验 + 性能）。

全部用合成数据；写盘一律 tmp_path（不污染仓库 dist/）。
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from syriskmodels.evaluate import gains_table
from syriskmodels.evaluate import psi as evaluate_psi
from syriskmodels.stability import (
    Period,
    StabilityConfig,
    StabilityConfigError,
    StabilityError,
    StabilityReport,
    compute_stability,
    slice_periods,
    write_monitor_report,
)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _tiny():
    return pd.DataFrame({
        't': [0, 1, 2, 3, 4, 5],
        'score': np.linspace(0.1, 0.9, 6),
        'target': [0, 1, 0, 1, 0, 1],
    })


def _explicit_cfg(**kw):
    kw.setdefault('time_col', 't')
    kw.setdefault('periods', (Period('P1', 0, 2), Period('P2', 2, 4),
                              Period('P3', 4, 6)))
    return StabilityConfig(**kw)


def _psi_data(n=1000, seed=0):
    """基准期 + 三期：把基准分数按给定比例重排成三种 PSI 水平。

    返回 (df, breaks, base_scores, base_dist, cmp_counts)。
    """
    rng = np.random.default_rng(seed)
    base_scores = pd.Series(np.linspace(0.0005, 0.9995, n))
    y = pd.Series(rng.binomial(1, 0.3, n))
    _, breaks = gains_table(y, base_scores, return_breaks=True)
    cats = pd.cut(base_scores, bins=breaks)
    base_counts = cats.value_counts(sort=False).reindex(
        cats.cat.categories, fill_value=0)
    base_dist = base_counts.to_numpy(dtype=float) / base_counts.sum()

    # 10 个箱的配比（由指数倾斜解出，psi≈0.05 / 0.15 / 0.30）
    weights = {
        'warn': [0.05, 0.0574, 0.0658, 0.0755, 0.0865, 0.0992, 0.1138,
                 0.1305, 0.1496, 0.1716],
        'alert': [0.0354, 0.0430, 0.0524, 0.0638, 0.0777, 0.0945, 0.1151,
                  0.1401, 0.1705, 0.2076],
        'ok': [0.0686, 0.0742, 0.0802, 0.0867, 0.0938, 0.1014, 0.1097,
               0.1186, 0.1282, 0.1387],
    }
    cmp_counts = {}
    for key, w in weights.items():
        c = np.round(np.array(w) * n).astype(int)
        c[-1] += n - c.sum()
        cmp_counts[key] = c

    def _from_counts(counts):
        out = []
        for i, cat in enumerate(cats.cat.categories):
            pool = base_scores[(cats == cat).to_numpy()].to_numpy()
            out.extend([float(np.median(pool))] * int(counts[i]))
        return np.asarray(out, dtype=float)

    frames = [pd.DataFrame({'t': 0, 'score': base_scores.to_numpy(), 'target': y.to_numpy()})]
    for i, key in enumerate(('ok', 'warn', 'alert'), start=1):
        sc = _from_counts(cmp_counts[key])
        yy = rng.binomial(1, 0.3, len(sc))
        frames.append(pd.DataFrame({'t': i, 'score': sc, 'target': yy}))
    df = pd.concat(frames, ignore_index=True)
    return df, breaks, base_scores, base_dist, cmp_counts


# --------------------------------------------------------------------------- #
# T-9 显式 periods
# --------------------------------------------------------------------------- #
def test_stability_periods_explicit():
    df = _tiny()
    cfg = _explicit_cfg()
    out = slice_periods(df, cfg)
    # [start, end) 半开：t=2 归 P2、t=4 归 P3
    assert out['_period'].tolist() == ['P1', 'P1', 'P2', 'P2', 'P3', 'P3']
    assert out.index.tolist() == df.index.tolist()
    # 副本：原 df 不被加列
    assert '_period' not in df.columns

    # NA 时间 → 丢弃并计数
    df2 = df.copy()
    df2.loc[0, 't'] = np.nan
    out2 = slice_periods(df2, cfg)
    assert out2.attrs['n_dropped_na_time'] == 1
    assert len(out2) == 5

    # 非空时段 < 2 → StabilityError
    cfg_one = StabilityConfig(
        time_col='t', periods=(Period('A', 0, 1), Period('B', 10, 20)))
    with pytest.raises(StabilityError):
        slice_periods(df, cfg_one)


# --------------------------------------------------------------------------- #
# T-10 freq
# --------------------------------------------------------------------------- #
def test_stability_periods_from_freq():
    dates = pd.to_datetime([
        '2024-01-05', '2024-01-20', '2024-02-10', '2024-03-01', '2024-03-15'])
    df = pd.DataFrame({'t': dates, 'score': np.linspace(0.1, 0.9, 5),
                       'target': [0, 1, 0, 1, 0]})
    cfg = StabilityConfig(time_col='t', freq='MS')
    out = slice_periods(df, cfg)
    assert out['_period'].nunique() == 3
    assert len(out) == 5
    # 月份标签唯一且可读
    assert sorted(out['_period'].unique()) == ['2024-01-01', '2024-02-01', '2024-03-01']


# --------------------------------------------------------------------------- #
# T-11 三选一 + 字段校验
# --------------------------------------------------------------------------- #
def test_stability_periods_mutually_exclusive():
    p = (Period('P1', 0, 1), Period('P2', 1, 2))
    with pytest.raises(StabilityConfigError):
        StabilityConfig(time_col='t', periods=p, freq='MS')
    with pytest.raises(StabilityConfigError):
        StabilityConfig(time_col='t', periods=p, n_periods=3)
    with pytest.raises(StabilityConfigError):
        StabilityConfig(time_col='t', freq='MS', n_periods=3)
    with pytest.raises(StabilityConfigError):
        StabilityConfig(time_col='t')  # 一个都不给


def test_stability_config_defaults_and_validation():
    cfg = StabilityConfig(time_col='t', n_periods=2)
    assert cfg.periods is None and cfg.freq is None
    assert cfg.base == 'first'
    assert cfg.psi_warn == 0.10 and cfg.psi_alert == 0.25
    assert cfg.min_period_size == 200
    assert cfg.monitor_variables is True
    assert cfg.score_col == 'score'
    assert cfg.target_col == 'target'

    # n_periods < 2
    with pytest.raises(StabilityConfigError):
        StabilityConfig(time_col='t', n_periods=1)
    # 阈值顺序
    with pytest.raises(StabilityConfigError):
        StabilityConfig(time_col='t', n_periods=2, psi_warn=0.3, psi_alert=0.25)
    with pytest.raises(StabilityConfigError):
        StabilityConfig(time_col='t', n_periods=2, psi_warn=-0.1)
    # min_period_size
    with pytest.raises(StabilityConfigError):
        StabilityConfig(time_col='t', n_periods=2, min_period_size=0)
    # 重叠 / 重复 label / start>=end
    with pytest.raises(StabilityConfigError):
        StabilityConfig(time_col='t', periods=(Period('A', 0, 5), Period('B', 4, 9)))
    with pytest.raises(StabilityConfigError):
        StabilityConfig(time_col='t', periods=(Period('A', 0, 2), Period('A', 2, 4)))
    with pytest.raises(StabilityConfigError):
        StabilityConfig(time_col='t', periods=(Period('A', 2, 2), Period('B', 2, 4)))
    # 未知 base
    with pytest.raises(StabilityConfigError):
        _explicit_cfg(base='NOPE')
    # 非法 freq
    with pytest.raises(StabilityConfigError):
        StabilityConfig(time_col='t', freq='not_a_freq')


def test_slice_periods_missing_time_col():
    with pytest.raises(StabilityConfigError):
        slice_periods(pd.DataFrame({'score': [1.0]}),
                      StabilityConfig(time_col='t', n_periods=2))


def test_stability_periods_n_periods():
    df = pd.DataFrame({'t': np.arange(100), 'score': np.linspace(0, 1, 100),
                       'target': np.tile([0, 1], 50)})
    out = slice_periods(df, StabilityConfig(time_col='t', n_periods=4))
    assert out['_period'].nunique() == 4
    assert out['_period'].value_counts().tolist() == [25, 25, 25, 25]


# --------------------------------------------------------------------------- #
# T-12 与 evaluate.psi 同一性
# --------------------------------------------------------------------------- #
def test_stability_psi_matches_evaluate_psi():
    df, breaks, base_scores, base_dist, _ = _psi_data()
    cfg = StabilityConfig(
        time_col='t', periods=(Period('P0', 0, 1), Period('P1', 1, 2)),
        monitor_variables=False, min_period_size=1)
    rep = compute_stability(df, {}, cfg)
    assert isinstance(rep, StabilityReport)

    row1 = rep.summary.loc[rep.summary['period'] == 'P1'].iloc[0]
    cmp_scores = df.loc[df['t'] == 1, 'score']
    vc = pd.cut(cmp_scores, bins=breaks).value_counts(sort=False)
    cat = pd.cut(base_scores, bins=breaks)
    vc = vc.reindex(cat.cat.categories, fill_value=0)
    cmp_dist = vc.to_numpy(dtype=float) / vc.sum()
    expected = float(evaluate_psi(base_dist, cmp_dist))
    assert abs(row1['psi_score'] - expected) <= 1e-12
    # 基准期自身 psi = 0
    row0 = rep.summary.loc[rep.summary['period'] == 'P0'].iloc[0]
    assert row0['psi_score'] == 0.0


# --------------------------------------------------------------------------- #
# T-13 告警分级 ok / warn / alert
# --------------------------------------------------------------------------- #
def test_stability_alert_levels():
    df, _, _, _, _ = _psi_data()
    cfg = StabilityConfig(
        time_col='t',
        periods=tuple(Period(f'P{i}', i, i + 1) for i in range(4)),
        monitor_variables=False, min_period_size=100)
    rep = compute_stability(df, {}, cfg)
    lv = rep.summary.set_index('period')['level'].to_dict()
    assert lv['P0'] == 'ok'            # 基准期
    assert lv['P1'] == 'ok'            # psi ≈ 0.05
    assert lv['P2'] == 'warn'          # psi ≈ 0.15
    assert lv['P3'] == 'alert'         # psi ≈ 0.30
    assert set(rep.alerts['level']) >= {'warn', 'alert'}
    assert 'psi_score' in set(rep.alerts['metric'])


# --------------------------------------------------------------------------- #
# T-14 小样本 & 零坏样本
# --------------------------------------------------------------------------- #
def test_stability_insufficient_sample_and_zero_bad():
    rng = np.random.default_rng(5)
    p0 = pd.DataFrame({'t': 0, 'score': rng.normal(size=400),
                       'target': rng.binomial(1, 0.3, 400)})
    p1 = pd.DataFrame({'t': 1, 'score': rng.normal(size=10),
                       'target': rng.binomial(1, 0.3, 10)})
    p2 = pd.DataFrame({'t': 2, 'score': rng.normal(size=300), 'target': 0})
    df = pd.concat([p0, p1, p2], ignore_index=True)
    cfg = StabilityConfig(
        time_col='t',
        periods=tuple(Period(f'P{i}', i, i + 1) for i in range(3)),
        monitor_variables=False, min_period_size=100)
    rep = compute_stability(df, {}, cfg)
    s = rep.summary.set_index('period')
    assert s.loc['P1', 'level'] == 'insufficient_sample'
    assert pd.isna(s.loc['P2', 'auc'])
    assert pd.isna(s.loc['P2', 'ks'])
    assert 'insufficient_sample' in set(rep.alerts['level'])


# --------------------------------------------------------------------------- #
# T-15 落盘
# --------------------------------------------------------------------------- #
def test_monitor_report_written_under_dist(tmp_path):
    df, _, _, _, _ = _psi_data()
    cfg = StabilityConfig(
        time_col='t',
        periods=tuple(Period(f'P{i}', i, i + 1) for i in range(4)),
        monitor_variables=False, min_period_size=100)
    rep = compute_stability(df, {}, cfg)

    folder = write_monitor_report(rep, out_dir=tmp_path)
    assert folder == tmp_path / 'stability' / folder.name
    assert folder.name.startswith('stability_')
    mj = folder / 'monitor.json'
    assert mj.exists()
    data = json.loads(mj.read_text(encoding='utf-8'))
    assert len(data['summary']) == len(rep.summary)
    assert data['suite'] == 'stability'
    assert data['n_dropped_na_time'] == rep.n_dropped_na_time

    f2 = write_monitor_report(rep, out_dir=tmp_path, run_id='myrun')
    assert f2 == tmp_path / 'stability' / 'myrun'
    assert (f2 / 'monitor.json').exists()

    f3 = write_monitor_report(rep, out_dir=tmp_path, run_id='allfmt',
                              formats=('json', 'xlsx', 'csv'))
    assert (f3 / 'monitor.xlsx').exists()
    assert (f3 / ('periods' + '.' + 'csv')).exists()
    assert (f3 / 'monitor.json').exists()

    # 其它报告方法
    assert 'Stability report' in rep.format_text()
    assert rep.to_json(tmp_path / 'one.json').exists()
    assert rep.to_excel(tmp_path / 'one.xlsx').exists()


def test_repo_dist_not_touched_by_tests():
    # 测试不得在仓库 dist/ 下创建 stability 产物（默认 out_dir 只在真实调用时用）
    # 注：仓库 dist/ 可能已被其它构建产物占用；这里只检查 stability 子目录没有新增。
    repo_dist = Path(__file__).resolve().parent.parent / 'dist' / 'stability'
    assert not repo_dist.exists() or all(
        p.stat().st_mtime < time.time() - 1 for p in repo_dist.glob('*'))


# --------------------------------------------------------------------------- #
# 变量级 PSI（woebin_psi 复用）
# --------------------------------------------------------------------------- #
def test_stability_variable_psi_and_alert():
    rng = np.random.default_rng(11)
    n = 600
    df = pd.DataFrame({
        't': np.repeat([0, 1], n // 2),
        'score': rng.normal(size=n),
        'target': rng.binomial(1, 0.3, n),
    })
    for i in range(2):
        df[f'x{i}'] = rng.normal(size=n)
    # 让第二期的 x0 明显漂移
    df.loc[df['t'] == 1, 'x0'] = rng.normal(1.5, 1.0, n // 2)

    from syriskmodels.scorecard import woebin
    bins = woebin(df, y='target', x=['x0', 'x1'], methods=['quantile'],
                  initial_bins=10)
    cfg = StabilityConfig(
        time_col='t', periods=(Period('P0', 0, 1), Period('P1', 1, 2)),
        min_period_size=50)
    rep = compute_stability(df, bins, cfg)
    assert set(rep.psi_detail['period']) == {'P0', 'P1'}
    assert set(rep.psi_detail['variable']) == {'x0', 'x1'}
    assert rep.summary.loc[rep.summary['period'] == 'P1', 'psi_var_max'].iloc[0] > 0
    assert rep.psi_detail.loc[rep.psi_detail['period'] == 'P0', 'psi'].abs().max() < 1e-12


# --------------------------------------------------------------------------- #
# 性能：1000 行 × 12 期 × 20 变量 ≤ 2s
# --------------------------------------------------------------------------- #
def test_stability_performance_1000x12x20():
    rng = np.random.default_rng(123)
    n = 1000
    df = pd.DataFrame({
        't': rng.integers(0, 12, n),
        'score': rng.normal(size=n),
        'target': rng.binomial(1, 0.3, n),
    })
    for i in range(20):
        df[f'x{i}'] = rng.normal(size=n)
    from syriskmodels.scorecard import woebin
    bins = woebin(df, y='target', x=[f'x{i}' for i in range(20)],
                  methods=['quantile'], initial_bins=10)
    cfg = StabilityConfig(time_col='t', n_periods=12, min_period_size=50)

    best = float('inf')
    for _ in range(2):
        t0 = time.perf_counter()
        rep = compute_stability(df, bins, cfg)
        best = min(best, time.perf_counter() - t0)
    assert len(rep.summary) == 12
    assert best <= 2.0, f'compute_stability took {best:.2f}s > 2s'


# --------------------------------------------------------------------------- #
# base='train' / base=某个 period label
# --------------------------------------------------------------------------- #
def test_stability_base_train_and_label():
    rng = np.random.default_rng(7)
    n = 300
    df = pd.DataFrame({'t': np.repeat([1, 2, 3], 100),
                       'score': rng.normal(size=n),
                       'target': rng.binomial(1, 0.3, n)})
    p = (Period('P1', 1, 2), Period('P2', 2, 3), Period('P3', 3, 4))

    # base = 某个 period label：该期的 psi=0、delta=0
    cfg = StabilityConfig(time_col='t', periods=p, monitor_variables=False,
                          min_period_size=50, base='P2')
    rep = compute_stability(df, {}, cfg)
    s = rep.summary.set_index('period')
    assert s.loc['P2', 'psi_score'] == 0.0 and s.loc['P2', 'auc_delta'] == 0.0

    # base = 'train'：用 base_df 作基准（且须与时段有交集）
    cfg2 = StabilityConfig(time_col='t', periods=p[1:], monitor_variables=False,
                           min_period_size=50, base='train')
    rep2 = compute_stability(df, {}, cfg2, base_df=df[df['t'].isin([1, 2])])
    assert len(rep2.summary) == 2
    with pytest.raises(StabilityConfigError):
        compute_stability(df, {}, cfg2)  # 缺 base_df
    with pytest.raises(StabilityConfigError):
        compute_stability(df, {}, cfg2, base_df=df.assign(t=99))  # 不在时段内


def test_stability_monitor_variables_with_empty_bins_does_not_crash():
    df = _tiny()
    cfg = _explicit_cfg(monitor_variables=True, min_period_size=1)
    rep = compute_stability(df, {}, cfg)   # bins={} → 无变量可算，不崩
    assert rep.psi_detail.empty
    assert rep.summary['psi_var_max'].isna().all()


# --------------------------------------------------------------------------- #
# 第 1 轮验收退回的回归（freq 对齐 / base='train' 末期 / 分数越界 NaN）
# --------------------------------------------------------------------------- #
def test_stability_freq_unsorted_rows_align():
    """未按时间排序的 df：_period 必须逐行对齐（不能把 3 月行贴成 1 月）。"""
    dates = pd.to_datetime(
        ['2024-03-01', '2024-03-15', '2024-01-05', '2024-01-20', '2024-02-10'])
    df = pd.DataFrame({'t': dates, 'score': np.linspace(0.1, 0.9, 5),
                       'target': [0, 1, 0, 1, 0]})
    cfg = StabilityConfig(time_col='t', freq='MS')
    out = slice_periods(df, cfg)
    assert out['_period'].tolist() == [
        '2024-03-01', '2024-03-01', '2024-01-01', '2024-01-01', '2024-02-01']
    # order 按时间升序（不是首现顺序）→ base='first' 指向最早一期
    assert list(out.attrs['periods']) == ['2024-01-01', '2024-02-01', '2024-03-01']
    assert out.attrs['period_bounds']['end'].notna().all()
    rep = compute_stability(df, {}, StabilityConfig(
        time_col='t', freq='MS', min_period_size=1, monitor_variables=False))
    assert rep.summary['period'].tolist() == ['2024-01-01', '2024-02-01', '2024-03-01']


def test_stability_freq_base_train_last_period_only():
    """base='train' + freq：base_df 只落在最后一期，也应判为在时段内。"""
    dates = pd.to_datetime(
        ['2024-01-05', '2024-01-20', '2024-02-10', '2024-03-01', '2024-03-15'])
    df = pd.DataFrame({'t': dates, 'score': np.linspace(0.1, 0.9, 5),
                       'target': [0, 1, 0, 1, 0]})
    cfg = StabilityConfig(time_col='t', freq='MS', base='train',
                          min_period_size=1, monitor_variables=False)
    rep = compute_stability(df, {}, cfg,
                            base_df=df[df['t'] == pd.Timestamp('2024-03-15')])
    assert len(rep.summary) == 3


def test_stability_base_overlap_half_open_boundary():
    """base='train' 的时段归属用 [start, end)：恰好等于 end 的时间不算上一期。"""
    from syriskmodels.stability import _base_time_overlaps
    bound = pd.DataFrame([{'period': 'A', 'start': 0, 'end': 1, 'n': 1}])
    cfg = StabilityConfig(time_col='t', n_periods=2)
    assert _base_time_overlaps(pd.DataFrame({'t': [0.5]}), cfg, bound) is True
    assert _base_time_overlaps(pd.DataFrame({'t': [1.0]}), cfg, bound) is False


def test_stability_out_of_range_scores_alert_not_ok():
    """整期分数都在基准期 breaks 之外 → psi 无定义，不能给 'ok'。"""
    df = pd.DataFrame({
        't': [0, 0, 1, 1],
        'score': [0.2, 0.4, 100.0, 100.0],
        'target': [0, 1, 0, 1],
    })
    cfg = StabilityConfig(time_col='t',
                          periods=(Period('P0', 0, 1), Period('P1', 1, 2)),
                          monitor_variables=False, min_period_size=1)
    rep = compute_stability(df, {}, cfg)
    s = rep.summary.set_index('period')
    assert pd.isna(s.loc['P1', 'psi_score'])
    assert s.loc['P1', 'level'] == 'alert'
    assert (rep.alerts['period'] == 'P1').any()
