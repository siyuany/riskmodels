# -*- encoding: utf-8 -*-
"""W4 模型交付闭环：T1–T14 测试（设计 v2 / #41）。"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from syriskmodels.contrib import (
    ArtifactFormatError,
    ArtifactScoringError,
    ArtifactVersionError,
    MissingFeatureError,
    ScorecardArtifact,
    ScorecardArtifactError,
    ScorecardConfig,
    ScorecardConfigError,
    UnseenCategoryError,
    load_artifacts,
    save_artifacts,
    score_new,
)
from syriskmodels.contrib.build_scorecard import build_scorecard

ROOT = Path(__file__).resolve().parent.parent
ARTIFACT_FILES = {'bins.parquet', 'manifest.json', 'manifest.sha256',
                  'scorecard.json'}
SMALL_FEATURES = ('duration.in.month', 'credit.amount', 'age.in.years',
                  'purpose')


def _cfg(features, **kwargs):
    """固定 split 的 ScorecardConfig；所有分箱调用单进程。"""
    cfg = dict(
        features=tuple(features), target='creditability',
        train_filter=lambda d: d['_split'] == 'train',
        oot_filter=lambda d: d['_split'] == 'oot',
        cv=2, plot_dir=None, output_excel_file=None,
        binning_kwargs={'no_cores': 1},
    )
    cfg.update(kwargs)
    return ScorecardConfig(**cfg)


def _with_split(germancredit_df, seed=2024):
    df = germancredit_df.copy().reset_index(drop=True)
    rng = np.random.default_rng(seed)
    df['_split'] = np.where(rng.random(len(df)) < 0.7, 'train', 'oot')
    return df


@pytest.fixture(scope='session')
def gc_bundle(germancredit_df, tmp_path_factory):
    df = _with_split(germancredit_df)
    features = tuple(c for c in df.columns
                     if c not in ('creditability', '_split'))
    art = build_scorecard(df, None, None, None, None, None,
                          config=_cfg(features))
    coef_before = copy.deepcopy(art.coef)
    scorecard_before = art.scorecard.copy(deep=True)
    artifact_dir = tmp_path_factory.mktemp('w4_delivery') / 'artifact'
    ret = save_artifacts(art, artifact_dir)
    loaded = load_artifacts(artifact_dir)
    input_df = art.scored_sample[list(loaded.feature_columns)].copy()
    return SimpleNamespace(
        df=df, features=features, art=art, loaded=loaded,
        artifact_dir=Path(ret), input_df=input_df,
        coef_before=coef_before, scorecard_before=scorecard_before,
    )



def test_error_hierarchy_matches_design():
    assert issubclass(ScorecardArtifactError, ScorecardConfigError)
    for cls in (ArtifactFormatError, ArtifactVersionError,
                ArtifactScoringError, MissingFeatureError,
                UnseenCategoryError):
        assert issubclass(cls, ScorecardArtifactError), cls
    for cls in (MissingFeatureError, UnseenCategoryError):
        assert issubclass(cls, ArtifactScoringError), cls


def test_t01_roundtrip_format_and_coef(gc_bundle):
    b = gc_bundle
    files = {p.name for p in b.artifact_dir.iterdir()}
    assert files == ARTIFACT_FILES
    assert not any('pkl' in p.name or 'pickle' in p.name for p in b.artifact_dir.iterdir())

    manifest = json.loads((b.artifact_dir / 'manifest.json').read_text('utf-8'))
    assert manifest['format'] == 'syriskmodels.scorecard-artifact'
    assert manifest['schema_version'] == 1
    assert manifest['feature_columns'] == list(b.loaded.feature_columns)
    assert manifest['feature_columns'] == list(
        tuple(v[:-4] for v in b.art.selected_variables)
    )
    assert len(b.loaded.feature_columns) < len(b.art.features)
    assert set(b.loaded.feature_columns) != set(b.art.features)
    assert manifest['feature_types'] == b.loaded.feature_types

    assert 'const' in b.art.coef
    assert 'const' not in b.loaded.coef
    assert set(b.loaded.coef) == set(b.loaded.selected_variables)
    assert b.loaded.intercept == b.art.coef['const']
    for v in b.loaded.selected_variables:
        assert b.loaded.coef[v] == b.art.coef[v]

    # bins 保留值、dtype（含 Categorical breaks/categories 名称），scorecard 审计表也可读回
    for c in b.loaded.feature_columns:
        pd.testing.assert_frame_equal(b.loaded.bins[c], b.art.bins[c])
    pd.testing.assert_frame_equal(b.loaded.scorecard, b.art.scorecard)

    sha = hashlib.sha256((b.artifact_dir / 'bins.parquet').read_bytes()).hexdigest()
    assert manifest['tables']['bins']['sha256'] == sha
    assert hashlib.sha256(
        (b.artifact_dir / 'manifest.json').read_bytes()
    ).hexdigest() == (b.artifact_dir / 'manifest.sha256').read_text().strip()


def test_t02_scored_sample_alignment(gc_bundle):
    b = gc_bundle
    df = b.input_df.copy()
    before = df.copy(deep=True)
    out = score_new(df, b.loaded)
    assert df.equals(before)  # 不修改入参
    assert out.index.equals(df.index)
    assert list(out.columns) == list(df.columns) + ['prob', 'score']
    assert out['prob'].dtype == np.float64 and out['score'].dtype == np.float64

    ref = b.art.scored_sample
    np.testing.assert_allclose(out['prob'].to_numpy(), ref['prob'].to_numpy(),
                               rtol=0, atol=1e-12)
    assert np.array_equal(out['score'].to_numpy(), ref['score'].to_numpy())
    A = b.loaded.pdo / np.log(2)
    B = b.loaded.base_points - A * np.log(b.loaded.base_odds)
    raw_ref = A * np.log((1 - ref['prob'].to_numpy()) / ref['prob'].to_numpy()) + B
    raw_out = A * np.log((1 - out['prob'].to_numpy()) / out['prob'].to_numpy()) + B
    np.testing.assert_allclose(raw_out, raw_ref, rtol=0, atol=1e-12)


def test_t03_new_process_roundtrip(gc_bundle, tmp_path):
    b = gc_bundle
    x_path = tmp_path / 'x_input.txt'
    b.input_df.to_csv(x_path, index=True)
    out_path = tmp_path / 'out.npz'
    code = '\n'.join([
        'import numpy as np, pandas as pd',
        'from syriskmodels.contrib import load_artifacts, score_new',
        f'a = load_artifacts({str(b.artifact_dir)!r})',
        f'df = pd.read_csv({str(x_path)!r}, index_col=0)',
        'o = score_new(df, a)',
        f'np.savez({str(out_path)!r}, prob=o["prob"].to_numpy(), score=o["score"].to_numpy())',
    ])
    env = os.environ.copy()
    env['PYTHONPATH'] = str(ROOT / 'src') + os.pathsep + env.get('PYTHONPATH', '')
    proc = subprocess.run([sys.executable, '-c', code], cwd=str(ROOT), env=env,
                          capture_output=True, text=True, timeout=180)
    assert proc.returncode == 0, proc.stderr[-2000:]
    z = np.load(out_path)
    ref = b.art.scored_sample
    np.testing.assert_allclose(z['prob'], ref['prob'].to_numpy(), rtol=0, atol=1e-12)
    assert np.array_equal(z['score'], ref['score'].to_numpy())
    assert not list(b.artifact_dir.glob('*.pkl'))


def test_t04_missing_columns(gc_bundle):
    b = gc_bundle
    missing = b.loaded.feature_columns[0]
    df = b.input_df.drop(columns=[missing])
    with pytest.raises(MissingFeatureError) as ei:
        score_new(df, b.loaded)
    assert ei.value.missing_columns == (missing,)
    assert missing in str(ei.value)


def test_t05_unseen_category(gc_bundle):
    b = gc_bundle
    assert 'purpose' in b.loaded.feature_columns
    df = b.input_df.copy()
    df.loc[df.index[:2], 'purpose'] = '__NEW_CATEGORY__'
    with pytest.raises(UnseenCategoryError) as ei:
        score_new(df, b.loaded)
    e = ei.value
    assert e.columns == ('purpose',)
    assert e.column == 'purpose'
    assert e.n_rows == 2
    assert '__NEW_CATEGORY__' in e.sample_values['purpose']
    assert e.details['purpose']['n_rows'] == 2


def test_t06_numeric_outside_training_range(gc_bundle):
    b = gc_bundle
    num_col = next(c for c in b.loaded.feature_columns
                   if b.loaded.feature_types[c] == 'numeric')
    df = b.input_df.copy()
    df.loc[df.index[:2], num_col] = 1e9
    df.loc[df.index[2:4], num_col] = -1e9
    out = score_new(df, b.loaded)
    assert len(out) == len(df)
    assert np.isfinite(out['prob'].to_numpy()).all()
    assert np.isfinite(out['score'].to_numpy()).all()
    # 不在训练范围不是 UnseenCategoryError：走尾箱得到有限分
    assert not out['prob'].isna().any()


def _has_missing_bin(loaded, col):
    b = loaded.bins[col]
    return bool(b.loc[b['is_special_values'], 'bin'].astype(str).eq('missing').any())


@pytest.fixture(scope='module')
def gc_missing(germancredit_df, tmp_path_factory):
    df = _with_split(germancredit_df)
    idx = df.index[df['_split'] == 'train'][:20]
    df.loc[idx, 'purpose'] = np.nan
    art = build_scorecard(df, None, None, None, None, None,
                          config=_cfg(SMALL_FEATURES))
    out_dir = tmp_path_factory.mktemp('w4_missing') / 'artifact'
    save_artifacts(art, out_dir)
    return SimpleNamespace(art=art, loaded=load_artifacts(out_dir))


def test_t07_missing_value_with_and_without_bin(gc_bundle, gc_missing):
    b = gc_bundle
    num_col = next(c for c in b.loaded.feature_columns
                   if b.loaded.feature_types[c] == 'numeric')
    assert not _has_missing_bin(b.loaded, num_col)
    df = b.input_df.copy()
    df.loc[df.index[0], num_col] = np.nan
    with pytest.raises(ArtifactScoringError) as ei:
        score_new(df, b.loaded)
    assert ei.value.columns == (num_col,)
    assert ei.value.n_rows == 1
    assert num_col in str(ei.value)

    m = gc_missing
    assert m.loaded.feature_types.get('purpose') == 'categorical'
    assert 'purpose' in m.loaded.feature_columns
    assert _has_missing_bin(m.loaded, 'purpose')
    inp = m.art.scored_sample[list(m.loaded.feature_columns)].copy()
    assert inp['purpose'].isna().any()
    out = score_new(inp, m.loaded)
    assert np.isfinite(out['prob'].to_numpy()).all()


def _rewrite_manifest(directory: Path, mutate):
    p = directory / 'manifest.json'
    m = json.loads(p.read_text('utf-8'))
    mutate(m)
    b = (json.dumps(m, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8')
    p.write_bytes(b)
    (directory / 'manifest.sha256').write_text(hashlib.sha256(b).hexdigest() + '\n')


def test_t08_version_integrity_and_package_warning(gc_bundle, tmp_path):
    b = gc_bundle
    import shutil

    # schema 999 并同步 manifest.sha256 → ArtifactVersionError
    d = tmp_path / 'schema999'
    shutil.copytree(b.artifact_dir, d)
    _rewrite_manifest(d, lambda m: m.__setitem__('schema_version', 999))
    with pytest.raises(ArtifactVersionError) as ei:
        load_artifacts(d)
    assert ei.value.found == 999 and ei.value.supported == (1,)
    assert '999' in str(ei.value)

    # manifest 改一字节但 sha 不改 → ArtifactFormatError
    d2 = tmp_path / 'badmanifest'
    shutil.copytree(b.artifact_dir, d2)
    raw = (d2 / 'manifest.json').read_bytes()
    (d2 / 'manifest.json').write_bytes(raw + b' ')
    with pytest.raises(ArtifactFormatError):
        load_artifacts(d2)

    # 删表 → format error；改表一字节（manifest sha 未改）→ format error
    d3 = tmp_path / 'missingbins'
    shutil.copytree(b.artifact_dir, d3)
    (d3 / 'bins.parquet').unlink()
    with pytest.raises(ArtifactFormatError):
        load_artifacts(d3)

    d3b = tmp_path / 'badbins'
    shutil.copytree(b.artifact_dir, d3b)
    bp = d3b / 'bins.parquet'
    bb = bytearray(bp.read_bytes())
    bb[-1] ^= 1
    bp.write_bytes(bytes(bb))
    with pytest.raises(ArtifactFormatError):
        load_artifacts(d3b)

    # package_version 不同：仅 load 一次 UserWarning，随后 load/score 照常
    d4 = tmp_path / 'oldpkg'
    shutil.copytree(b.artifact_dir, d4)
    _rewrite_manifest(d4, lambda m: m.__setitem__('package_version', '0.0.0-test'))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        loaded = load_artifacts(d4)
    assert any(issubclass(x.category, UserWarning) for x in w)
    assert loaded.package_version == '0.0.0-test'
    with warnings.catch_warnings(record=True) as w2:
        warnings.simplefilter('always')
        out = score_new(b.input_df.copy(), loaded)
    assert not w2
    assert len(out) == len(b.input_df)


def test_t09_existing_prob_or_score(gc_bundle):
    b = gc_bundle
    for col in ('prob', 'score'):
        df = b.input_df.copy()
        df[col] = 0.0
        with pytest.raises(ArtifactScoringError) as ei:
            score_new(df, b.loaded)
        assert col in str(ei.value)
        assert col in ei.value.columns


def test_t10_reorder_extra_type_duplicate_zero_one(gc_bundle):
    b = gc_bundle
    loaded = b.loaded
    base = score_new(b.input_df.copy(), loaded)

    df = b.input_df.copy()
    df['customer_id'] = np.arange(len(df)) + 10000
    df['_train_test_flag_'] = 'ignored'
    df['_rand_'] = 0.0
    df['creditability'] = np.where(np.arange(len(df)) % 2 == 0, 1, 0)
    extras = ['customer_id', '_train_test_flag_', '_rand_', 'creditability']
    df = df.loc[:, list(reversed(list(df.columns)))]
    out = score_new(df, loaded)
    np.testing.assert_allclose(out['prob'].to_numpy(), base['prob'].to_numpy(),
                               rtol=0, atol=1e-12)
    assert np.array_equal(out['score'].to_numpy(), base['score'].to_numpy())
    for c in extras:
        assert c in out.columns and out[c].equals(df[c])

    # 数值特征列改为字符串 '123' → ArtifactScoringError（类型层，不是 Unseen）
    num_col = next(c for c in loaded.feature_columns
                   if loaded.feature_types[c] == 'numeric')
    df_bad = b.input_df.copy()
    df_bad[num_col] = df_bad[num_col].astype(str)
    with pytest.raises(ArtifactScoringError) as ei:
        score_new(df_bad, loaded)
    assert type(ei.value) is ArtifactScoringError
    assert num_col in ei.value.columns

    # 重复列名
    df_dup = pd.concat([b.input_df, b.input_df[['purpose']]], axis=1)
    with pytest.raises(ArtifactScoringError) as ei:
        score_new(df_dup, loaded)
    assert 'purpose' in str(ei.value)

    # 0 行 / 1 行
    empty = b.input_df.iloc[:0].copy()
    out0 = score_new(empty, loaded)
    assert len(out0) == 0 and list(out0.columns) == list(empty.columns) + ['prob', 'score']
    assert out0['prob'].dtype == np.float64 and out0['score'].dtype == np.float64

    one = b.input_df.iloc[[17]].copy()
    out1 = score_new(one, loaded)
    assert out1.index.tolist() == [17]
    np.testing.assert_allclose(out1['prob'], base.loc[[17], 'prob'],
                               rtol=0, atol=1e-12)
    assert out1['score'].iloc[0] == base.loc[17, 'score']


def test_t11_error_aggregation_priority_and_details(gc_bundle):
    b = gc_bundle
    loaded = b.loaded
    cats = [c for c in loaded.feature_columns
            if loaded.feature_types[c] == 'categorical']
    assert len(cats) >= 2
    cat0, cat1 = cats[0], cats[1]
    missing_col = next(c for c in loaded.feature_columns if c != cat0)

    # 缺列优先于未见类别
    df = b.input_df.copy()
    df.loc[df.index[:2], cat0] = '__NEW_0__'
    df = df.drop(columns=[missing_col])
    with pytest.raises(MissingFeatureError) as ei:
        score_new(df, loaded)
    assert missing_col in ei.value.missing_columns
    assert not isinstance(ei.value, UnseenCategoryError)

    # 两列都有未见：一个 UnseenCategoryError，聚合全部列、n_rows 去重
    df = b.input_df.copy()
    df.loc[df.index[[0, 2]], cat0] = '__NEW_0__'
    df.loc[df.index[[1, 2]], cat1] = '__NEW_1__'
    with pytest.raises(UnseenCategoryError) as ei:
        score_new(df, loaded)
    e = ei.value
    assert e.columns == (cat0, cat1)
    assert e.n_rows == 3
    assert e.details[cat0]['n_rows'] == 2
    assert e.details[cat1]['n_rows'] == 2
    assert e.column is None

    # 未见 + 缺失无箱并存：优先 Unseen，但 details 同时列出两类列
    num_col = next(c for c in loaded.feature_columns
                   if loaded.feature_types[c] == 'numeric')
    assert not _has_missing_bin(loaded, num_col)
    df = b.input_df.copy()
    df.loc[df.index[0], cat0] = '__NEW_0__'
    df.loc[df.index[5], num_col] = np.nan
    with pytest.raises(UnseenCategoryError) as ei:
        score_new(df, loaded)
    e = ei.value
    assert e.columns == (cat0,)
    assert e.n_rows == 1
    assert e.details[num_col]['missing_no_bin_n_rows'] == 1
    assert e.details[cat0]['unseen_n_rows'] == 1


@pytest.fixture(scope='module')
def gc_smooth(germancredit_df, tmp_path_factory):
    df = _with_split(germancredit_df)
    cfg = _cfg(SMALL_FEATURES,
               binning_kwargs={'no_cores': 1,
                               'woe_spec': {'method': 'pseudo_count'}})
    art = build_scorecard(df, None, None, None, None, None, config=cfg)
    out_dir = tmp_path_factory.mktemp('w4_smooth') / 'artifact'
    save_artifacts(art, out_dir)
    return SimpleNamespace(art=art, loaded=load_artifacts(out_dir))


def test_t12_smoothed_woe_is_materialized(gc_smooth):
    s = gc_smooth
    assert s.loaded.feature_columns
    inp = s.art.scored_sample[list(s.loaded.feature_columns)].copy()
    out = score_new(inp, s.loaded)
    np.testing.assert_allclose(out['prob'].to_numpy(),
                               s.art.scored_sample['prob'].to_numpy(),
                               rtol=0, atol=1e-12)
    assert np.array_equal(out['score'].to_numpy(),
                          s.art.scored_sample['score'].to_numpy())


def test_t13_attrs_not_restored(gc_bundle):
    b = gc_bundle
    assert b.loaded.bins
    forbidden = ('valid_report', 'valid_spec', 'woe_spec', 'psi_soft_effective')
    for col, frame in b.loaded.bins.items():
        assert not any(k in frame.attrs for k in forbidden), col


def test_t14_save_does_not_mutate_source(gc_bundle):
    b = gc_bundle
    assert b.art.coef == b.coef_before
    assert b.art.scorecard.equals(b.scorecard_before)
    assert 'const' in b.art.coef
