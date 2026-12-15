# -*- encoding: utf-8 -*-
"""W3 架构 Phase 0–4 契约测试（T-1..T-9）+ Phase 6 的 T-16。

Phase 0 基线（此前的 build_scorecard 实测）：7 个 sheet 名、``perf`` 列名、
``psi_df`` 列名、``pic/*.png`` 数量。基线是普通常量，不做 golden 快照。
"""
import dataclasses
import inspect
import warnings

import numpy as np
import openpyxl
import pandas as pd
import pytest

from syriskmodels.contrib.build_scorecard import build_scorecard
from syriskmodels.contrib.config import (
    NoVariableSelectedError,
    ScorecardConfig,
    ScorecardConfigError,
)
from syriskmodels.contrib.pipeline import (
    ScorecardArtifacts,
    check_data_contract,
    run_pipeline,
    split_samples,
)
from syriskmodels.scorecard import woebin


# --- Phase 0 基线（在当前实现上实测，2026-12-14） -------------------------- #
BASELINE_SHEET_NAMES = [
    '样本统计', 'WOE分析', 'IV分析', '模型表达', '模型评估', 'PSI分析', 'Swap分析',
]
BASELINE_PERF_COLUMNS = ['bad_rate', 'auc', 'ks']
BASELINE_PERF_INDEX_NAME = '_train_test_flag_'
BASELINE_PSI_COLUMNS = ['variable', 'bin', 'base_distr', 'cmp_distr', 'psi']
BASELINE_PIC_COUNT = 1


def _make_df(n=600, seed=5):
    rng = np.random.default_rng(seed)
    f1 = rng.normal(size=n).round(6)
    return pd.DataFrame({
        'f1': f1,
        'f2': rng.normal(size=n).round(6),
        'f3': rng.integers(0, 4, n).astype(float),
        'Class': rng.binomial(1, 1 / (1 + np.exp(-(1.5 * f1 - 0.5)))),
        'Time': rng.integers(0, 200000, n),
    })


def _filter_kwargs():
    return {
        'features': ['f1', 'f2', 'f3'],
        'target': 'Class',
        'train_filter': lambda x: x['Time'] <= 140000,
        'oot_filter': lambda x: x['Time'] > 140000,
    }


def _run_kwargs(tmp_path, **extra):
    kw = dict(_filter_kwargs())
    kw.update({
        'output_excel_file': str(tmp_path / 'sc.xlsx'),
        'cv': 2,
        'binning_kwargs': {'no_cores': 1},
    })
    kw.update(extra)
    return kw


def _base_config_kwargs(**extra):
    kw = dict(_filter_kwargs())
    kw.update({
        'train_filter': kw['train_filter'],
        'oot_filter': kw['oot_filter'],
    })
    kw.update(extra)
    return kw


def _valid_config(**extra):
    """构造一个合法的 ScorecardConfig（默认值来自旧签名）。"""
    kw = _base_config_kwargs(**extra)
    return ScorecardConfig(**kw)


# --------------------------------------------------------------------------- #
# T-1 / T-2 配置对象
# --------------------------------------------------------------------------- #
def test_config_defaults_equal_legacy_signature():
    """T-1：ScorecardConfig 字段默认值逐项对齐旧 build_scorecard 签名。"""
    sig = inspect.signature(build_scorecard)
    params = list(sig.parameters)
    assert params[-1] == 'config'
    assert len(params) == 22
    legacy_names = [n for n in params if n not in ('sample_df', 'config')]
    assert len(legacy_names) == 20

    required = [n for n in legacy_names
                if sig.parameters[n].default is inspect.Parameter.empty]
    assert set(required) == {
        'features', 'target', 'train_filter', 'oot_filter', 'output_excel_file',
    }

    cfg = _valid_config()
    for name in legacy_names:
        default = sig.parameters[name].default
        actual = getattr(cfg, name)
        if default is inspect.Parameter.empty:
            continue  # 数据契约的 5 个必填参数另测
        if name == 'binning_methods':
            assert default is None and actual == ('quantile', 'tree')
        elif name == 'binning_kwargs':
            assert default is None and dict(actual) == {}
        else:
            assert actual == default, name

    assert cfg.features == ('f1', 'f2', 'f3')
    assert cfg.cv is None
    assert cfg.risk_consistency_dataset == 'valid'
    assert cfg.mutate_input is False
    assert cfg.plot_dir == 'pic'

    legacy = cfg.to_legacy_kwargs()
    assert list(legacy) == legacy_names
    assert legacy['binning_methods'] == ['quantile', 'tree']

    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.target = 'other'  # noqa: F841 - frozen 必须抛 FrozenInstanceError


def test_config_rejects_invalid_values():
    """T-2：非法值抛 ScorecardConfigError（同时 isinstance AssertionError / ValueError）。"""
    bad = [
        {'variable_iv_limit': 1.0},
        {'regression_p_limit': 0.0},
        {'random_test_set': 1.5},
        {'binning_methods': ('tree', 'quantile')},
        {'risk_consistency_dataset': 'train'},
        {'random_state': -1},
        {'cv': 1},
        {'max_finetune_rounds': 0},
        {'plot_dir': ''},
        {'base_points': 0},
        {'features': (1,)},
        {'target': ''},
        {'train_filter': None},
        {'output_excel_file': '/definitely/not/exist/sc.xlsx'},
    ]
    for over in bad:
        with pytest.raises(ScorecardConfigError) as ei:
            _valid_config(**over)
        assert isinstance(ei.value, AssertionError), over
        assert isinstance(ei.value, ValueError), over


def test_config_rejects_explicit_arguments_together(tmp_path):
    """config 非 None 时，其余参数必须保持默认值。"""
    cfg = _valid_config(output_excel_file=str(tmp_path / 'sc.xlsx'))
    with pytest.raises(ScorecardConfigError):
        build_scorecard(_make_df(), ['f1'], None, None, None, None, config=cfg)


def test_no_variable_selected_error_is_config_error():
    e = NoVariableSelectedError('stepwise', 3, 0)
    assert e.stage == 'stepwise' and e.n_before == 3 and e.n_after == 0
    assert isinstance(e, ScorecardConfigError)
    assert isinstance(e, AssertionError) and isinstance(e, ValueError)


# --------------------------------------------------------------------------- #
# T-3 切分
# --------------------------------------------------------------------------- #
def test_split_flags_match_legacy():
    """T-3：切分 flag 与旧实现的 ``np.random.default_rng(seed).random(n)`` 流一致。"""
    df = _make_df()
    cfg = _valid_config(random_test_set=0.2, random_state=0)
    before = list(df.columns)

    split = split_samples(df, cfg)
    assert list(df.columns) == before  # split_samples 不写回入参

    rng = np.random.default_rng(0)
    rand = rng.random(len(df))
    base = df['Time']
    flag = pd.Series(
        pd.NA, index=df.index, dtype=object)
    flag[base <= 140000] = '01_train'
    flag[base > 140000] = '03_oot'
    assert flag.notna().all()
    flag = flag.mask((flag == '01_train') & (rand < 0.2), '02_test')

    assert split.flags.value_counts().to_dict() == flag.value_counts().to_dict()
    assert split.flags.to_list() == flag.to_list()
    assert set(split.train['_train_test_flag_']) == {'01_train'}
    assert set(split.valid['_train_test_flag_']) == {'02_test'}
    assert set(split.oot['_train_test_flag_']) == {'03_oot'}
    assert len(split.train) + len(split.valid) + len(split.oot) == \
        int(df['Class'].isin([0, 1]).sum())
    assert split.consistency is split.valid


# --------------------------------------------------------------------------- #
# T-4 无变量时不崩溃在远处，而是有 stage 的 NoVariableSelectedError
# --------------------------------------------------------------------------- #
def test_no_variable_selected_raises_with_stage(tmp_path, monkeypatch):
    """T-4：纯噪声数据 → NoVariableSelectedError（stage 明确，n_after == 0）。"""
    rng = np.random.default_rng(7)
    n = 800
    df = pd.DataFrame({f'f{i}': rng.normal(size=n).round(6) for i in range(1, 5)})
    df['Class'] = rng.binomial(1, 0.3, n)
    df['Time'] = rng.integers(0, 200000, n)
    monkeypatch.chdir(tmp_path)

    with pytest.raises(NoVariableSelectedError) as ei:
        build_scorecard(
            df, features=['f1', 'f2', 'f3', 'f4'], target='Class',
            train_filter=lambda x: x['Time'] <= 140000,
            oot_filter=lambda x: x['Time'] > 140000,
            output_excel_file=str(tmp_path / 'sc.xlsx'),
            cv=2, binning_kwargs={'no_cores': 1},
        )
    e = ei.value
    assert e.stage in {'initial_filter', 'trend_consistency', 'stepwise', 'finetune'}
    assert e.n_after == 0
    assert e.n_before > 0
    assert 'stage=' in str(e)


# --------------------------------------------------------------------------- #
# T-5 / T-6 / T-7 / T-8
# --------------------------------------------------------------------------- #
def test_artifacts_complete(tmp_path, monkeypatch):
    """T-5：build_scorecard 返回 ScorecardArtifacts，各关键字段非空。"""
    monkeypatch.chdir(tmp_path)
    df = _make_df()
    art = build_scorecard(df, **_run_kwargs(tmp_path, compare_model_fields=['f1']))
    assert isinstance(art, ScorecardArtifacts)
    assert art.features == ('f1', 'f2', 'f3')
    assert isinstance(art.bins, dict) and art.bins
    assert isinstance(art.coef, dict) and art.coef
    assert isinstance(art.scorecard, pd.DataFrame) and not art.scorecard.empty
    assert isinstance(art.scored_sample, pd.DataFrame)
    assert {'prob', 'score'} <= set(art.scored_sample.columns)
    assert isinstance(art.perf, pd.DataFrame) and not art.perf.empty
    assert isinstance(art.psi, pd.DataFrame) and not art.psi.empty
    assert set(art.gains) == {'train', 'test', 'oot'}
    assert isinstance(art.split.train, pd.DataFrame)
    assert set(art.steps_selected) == {
        'initial_filter', 'trend_consistency', 'stepwise', 'finetune'}
    assert all(v.endswith('_woe') for v in art.selected_variables)
    assert art.excel_path == tmp_path / 'sc.xlsx'
    assert art.excel_path.exists()
    assert len(art.plot_paths) >= 1


def test_input_df_not_mutated(tmp_path, monkeypatch):
    """T-6：默认不写回入参；mutate_input=True 才恢复旧行为并发 DeprecationWarning。"""
    monkeypatch.chdir(tmp_path)
    df = _make_df()
    before = list(df.columns)
    build_scorecard(df, **_run_kwargs(tmp_path, output_excel_file=str(tmp_path / 'a.xlsx')))
    assert list(df.columns) == before

    df2 = _make_df()
    cfg = _valid_config(
        output_excel_file=str(tmp_path / 'b.xlsx'), cv=2,
        binning_kwargs={'no_cores': 1}, mutate_input=True,
    )
    with pytest.warns(DeprecationWarning):
        build_scorecard(df2, None, None, None, None, None, config=cfg)
    assert {'_train_test_flag_', '_rand_', 'prob', 'score'} <= set(df2.columns)


def test_pic_dir_not_created_when_plot_dir_none(tmp_path, monkeypatch):
    """T-7/T-9：plot_dir=None 不生成 pic/；write_woe_plots 被跳过。"""
    monkeypatch.chdir(tmp_path)
    df = _make_df()
    cfg = _valid_config(
        output_excel_file=str(tmp_path / 's.xlsx'), cv=2,
        binning_kwargs={'no_cores': 1}, plot_dir=None,
    )
    art = build_scorecard(df, None, None, None, None, None, config=cfg)
    assert not (tmp_path / 'pic').exists()
    assert art.plot_paths == ()
    assert art.excel_path.exists()


def test_excel_layout_unchanged(tmp_path, monkeypatch):
    """T-8：7 个 sheet 名、perf 列名与 PSI 列名保持 Phase 0 基线。"""
    monkeypatch.chdir(tmp_path)
    df = _make_df()
    art = build_scorecard(df, **_run_kwargs(tmp_path, compare_model_fields=['f1']))

    wb = openpyxl.load_workbook(tmp_path / 'sc.xlsx', read_only=True)
    assert wb.sheetnames == BASELINE_SHEET_NAMES
    assert list(art.perf.columns) == BASELINE_PERF_COLUMNS
    assert art.perf.index.name == BASELINE_PERF_INDEX_NAME
    assert list(art.psi.columns) == BASELINE_PSI_COLUMNS
    assert len(list((tmp_path / 'pic').glob('*.png'))) == BASELINE_PIC_COUNT


# --------------------------------------------------------------------------- #
# 管线注入 / 数据契约
# --------------------------------------------------------------------------- #
def test_run_pipeline_injects_binning_and_consistency(tmp_path, monkeypatch):
    """S1–S16 的注入点：binning_fn 与 consistency_fn 均可替换。"""
    monkeypatch.chdir(tmp_path)
    df = _make_df()
    cfg = _valid_config(
        output_excel_file=str(tmp_path / 'inj.xlsx'), cv=2,
        binning_kwargs={'no_cores': 1}, plot_dir=None,
    )
    calls = {'binning': 0, 'seen': None}

    def fake_binning(*args, **kwargs):
        calls['binning'] += 1
        return woebin(*args, **kwargs)

    def fake_consistency(consistency_df, sc_bins, target):
        calls['seen'] = consistency_df['_train_test_flag_'].unique().tolist()
        return {k: 1.0 for k in sc_bins}

    art = run_pipeline(df, cfg, binning_fn=fake_binning,
                       consistency_fn=fake_consistency)
    assert calls['binning'] == 1
    assert calls['seen'] == ['02_test']
    assert isinstance(art.stability, type(None))
    assert list(df.columns) == ['f1', 'f2', 'f3', 'Class', 'Time']


def test_check_data_contract_missing_target_and_empty_inter():
    df = _make_df()
    cfg = _valid_config()
    assert check_data_contract(df, cfg) == ('f1', 'f2', 'f3')

    bad = _valid_config(target='nope', features=('f1',))
    with pytest.raises(ScorecardConfigError):
        check_data_contract(df, bad)

    bad2 = _valid_config(features=('nope1', 'nope2'))
    with pytest.raises(ScorecardConfigError):
        check_data_contract(df, bad2)


def test_config_path_equals_legacy_kwargs_path(tmp_path, monkeypatch):
    """config 路径与旧 kwargs 路径产物一致（只比可选产物，不比 Excel 时间戳）。"""
    monkeypatch.chdir(tmp_path)
    df = _make_df()
    a = build_scorecard(df, **_run_kwargs(tmp_path, output_excel_file=str(tmp_path / 'a.xlsx')))
    cfg = _valid_config(
        output_excel_file=str(tmp_path / 'b.xlsx'), cv=2,
        binning_kwargs={'no_cores': 1},
    )
    b = build_scorecard(df, None, None, None, None, None, config=cfg)
    assert a.selected_variables == b.selected_variables
    assert a.coef.keys() == b.coef.keys()
    pd.testing.assert_frame_equal(a.perf, b.perf)
    pd.testing.assert_frame_equal(a.psi, b.psi)


def test_report_write_excel_and_write_woe_plots(tmp_path, monkeypatch):
    """write_excel / write_woe_plots 可直接调用；plot_dir=None 跳过画图。"""
    from syriskmodels.contrib.report import write_excel, write_woe_plots

    monkeypatch.chdir(tmp_path)
    art = build_scorecard(_make_df(), **_run_kwargs(tmp_path))
    out = write_excel(art, tmp_path / 'direct.xlsx')
    assert out.exists()
    wb = openpyxl.load_workbook(out, read_only=True)
    assert wb.sheetnames[:6] == BASELINE_SHEET_NAMES[:6]  # 无 compare_model_fields → 无 Swap分析

    assert write_woe_plots(art.bins, art.selected_variables, None) == ()
    paths = write_woe_plots(art.bins, art.selected_variables, tmp_path / 'plots')
    assert paths and all(p.exists() for p in paths)


def test_max_finetune_rounds_cap_refits_consistent_model(tmp_path, monkeypatch):
    """回归（第 1 轮退回）：cap 命中后用最终 selected 重新拟合，模型/selected 一致。"""
    monkeypatch.chdir(tmp_path)
    cfg = _valid_config(
        output_excel_file=str(tmp_path / 'cap.xlsx'), cv=2,
        binning_kwargs={'no_cores': 1}, max_finetune_rounds=1, plot_dir=None,
    )
    art = build_scorecard(_make_df(), None, None, None, None, None, config=cfg)
    assert len(art.selected_variables) >= 1
    assert list(art.model_result.params.index) == ['const', *art.selected_variables]
    assert art.model_result.params.shape[0] == len(art.selected_variables) + 1
    assert art.scored_sample['prob'].notna().all()


def test_run_swap_skips_missing_compare_column(tmp_path, monkeypatch, caplog):
    """回归（第 1 轮退回）：compare_model_fields 缺失列 → logging.warn 并跳过。"""
    import logging as stdlogging

    monkeypatch.chdir(tmp_path)
    with caplog.at_level(stdlogging.WARNING):
        art = build_scorecard(
            _make_df(), **_run_kwargs(tmp_path, compare_model_fields=['no_such_col']))
    assert art.swap == {}
    assert any('no_such_col' in r.getMessage() for r in caplog.records)
    wb = openpyxl.load_workbook(tmp_path / 'sc.xlsx', read_only=True)
    assert 'Swap分析' not in wb.sheetnames


def test_default_path_writes_no_extra_files(tmp_path, monkeypatch):
    """T-16：stability=None 的默认路径只写 Excel + pic/，不产生 dist/ 等额外文件。"""
    monkeypatch.chdir(tmp_path)
    art = build_scorecard(_make_df(), **_run_kwargs(tmp_path))
    assert art.stability is None
    assert {p.name for p in tmp_path.iterdir()} == {'sc.xlsx', 'pic'}
    assert not (tmp_path / 'dist').exists()


def test_stability_s15_computes_report_and_writes_monitor(tmp_path, monkeypatch):
    """S15：stability 非 None → compute_stability → artifacts.stability + monitor.json。"""
    import json as _json

    from syriskmodels.stability import StabilityConfig, StabilityReport

    monkeypatch.chdir(tmp_path)
    stab = StabilityConfig(time_col='Time', n_periods=2, min_period_size=50)
    cfg = _valid_config(
        output_excel_file=str(tmp_path / 'st.xlsx'), cv=2,
        binning_kwargs={'no_cores': 1}, plot_dir=None, stability=stab,
        monitor_output_dir=str(tmp_path / 'monitor_out'),
    )
    art = build_scorecard(_make_df(), None, None, None, None, None, config=cfg)

    assert isinstance(art.stability, StabilityReport)
    assert len(art.stability.summary) == 2
    assert {'period', 'n', 'psi_score', 'level'} <= set(art.stability.summary.columns)
    # StabilityConfig.target_col 的默认值（'target'）来自 ScorecardConfig.target
    assert art.stability.config.target_col == 'Class'

    files = list((tmp_path / 'monitor_out' / 'stability').glob('*/monitor.json'))
    assert len(files) == 1
    payload = _json.loads(files[0].read_text(encoding='utf-8'))
    assert payload['suite'] == 'stability'
    assert len(payload['summary']) == len(art.stability.summary)
    assert not (tmp_path / 'dist').exists()


def test_stability_s15_base_train_uses_scored_train_subset(tmp_path, monkeypatch):
    """回归（第 1 轮退回）：base='train' 的 base_df 必须是已打分的训练子集。"""
    from syriskmodels.stability import StabilityConfig, StabilityReport

    monkeypatch.chdir(tmp_path)
    stab = StabilityConfig(time_col='Time', n_periods=2, min_period_size=50,
                           base='train')
    cfg = _valid_config(
        output_excel_file=str(tmp_path / 'st.xlsx'), cv=2,
        binning_kwargs={'no_cores': 1}, plot_dir=None, stability=stab,
        monitor_output_dir=str(tmp_path / 'monitor_out'),
    )
    art = build_scorecard(_make_df(), None, None, None, None, None, config=cfg)
    assert isinstance(art.stability, StabilityReport)
    assert len(art.stability.summary) == 2


def test_build_scorecard_binning_kwargs_valid_gate_multi_variable(
        germancredit_df, tmp_path):
    """#29：build_scorecard 经 binning_kwargs 透传 valid 的多变量 gate 路径可用。"""
    df = germancredit_df.copy().reset_index(drop=True)
    rng = np.random.default_rng(2024)
    df['_split'] = np.where(rng.random(len(df)) < 0.7, 'train', 'oot')
    valid = df.loc[df['_split'] == 'oot'].reset_index(drop=True)
    cfg = ScorecardConfig(
        features=('duration.in.month', 'credit.amount', 'age.in.years'),
        target='creditability',
        train_filter=lambda d: d['_split'] == 'train',
        oot_filter=lambda d: d['_split'] == 'oot',
        output_excel_file=str(tmp_path / 'sc.xlsx'),
        cv=2,
        binning_kwargs={
            'no_cores': 1,
            'valid': valid,
            'valid_spec': {'valid_min_rows': 100},
        },
        plot_dir=None,
    )
    art = build_scorecard(df, None, None, None, None, None, config=cfg)
    assert isinstance(art, ScorecardArtifacts)
    # 多变量 valid gate 的 bins 成功进入 sc_bins_to_df，pipeline 才能走完
    assert len(art.bins) >= 2
    assert len(art.features) >= 2
