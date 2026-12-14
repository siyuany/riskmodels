# -*- encoding: utf-8 -*-
"""W3 验收数据生成器的契约测试（docs/plans/w3-test-data.md §6.1 T8.x）。

覆盖四类：场景落点（shape / 坏率 / PSI / 边界箱 counts）、五元指纹（同 seed 稳定、
改 seed 与改参数敏感）、RNG 约束（源码扫描 + 不扰全局 RNG）、CLI 与 manifest。
"""
import ast
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from test.support.w3_data import (
    DEFAULT_SEED, GENERATOR_VERSION, SCENARIOS, canonical_fingerprint, generate)

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / 'tools' / 'gen_w3_data.py'
MANIFEST = ROOT / 'test' / 'w3_data' / 'expected_fingerprints.json'

NAMES = ['main_50k_7f', 'stability_3x20k', 'stability_3x20k_mild',
         'stability_12x1k', 'woe_edges_200', 'no_signal_5k', 'mixed_types_500']


@pytest.fixture(scope='module')
def main_case():
    return generate('main_50k_7f')


@pytest.fixture(scope='module')
def stab_case():
    return generate('stability_3x20k')


@pytest.fixture(scope='module')
def mild_case():
    return generate('stability_3x20k_mild')


@pytest.fixture(scope='module')
def case12():
    return generate('stability_12x1k')


@pytest.fixture(scope='module')
def edges_case():
    return generate('woe_edges_200')


@pytest.fixture(scope='module')
def nosig_case():
    return generate('no_signal_5k')


@pytest.fixture(scope='module')
def mixed_case():
    return generate('mixed_types_500')


def test_scenarios_registered():
    assert set(NAMES) <= set(SCENARIOS)
    assert GENERATOR_VERSION >= 1


def test_main_50k_7f_contract(main_case):
    df, meta = main_case
    assert df.shape == (50000, 9)
    assert list(df.columns) == [f'f{i}' for i in range(7)] + ['target', 'split']
    assert int(df['target'].sum()) == 2500                      # 5.0% 精确
    assert df['split'].value_counts().to_dict() == {'train': 35000, 'valid': 15000}
    assert df.groupby('split')['target'].nunique().eq(2).all()
    assert meta['n_rows'] == 50000


def test_stability_3x20k_contract(stab_case):
    df, meta = stab_case
    g = df.groupby('period')['target'].agg(['size', 'sum'])
    assert g['size'].tolist() == [20000, 20000, 20000]
    assert g['sum'].tolist() == [1000, 1200, 1600]             # 5% / 6% / 8%
    assert df['period'].unique().tolist() == [0, 1, 2]
    assert df.groupby('period')['date'].first().tolist() == [
        '2025-01-01', '2025-02-01', '2025-03-01']
    # 目标 PSI 落点（±0.01）；同时用原始数据按 edges 重新分箱独立复算
    drift = meta['drift']
    assert drift['targets'] == [0.0, 0.15, 0.30]
    for t in (1, 2):
        assert abs(drift['psi_achieved'][t] - drift['targets'][t]) <= 0.01
        f0 = df.loc[df['period'] == t, 'f0'].to_numpy()
        bid = np.searchsorted(drift['edges'], f0, side='right')
        counts = np.bincount(bid, minlength=drift['n_bins']).tolist()
        assert counts == drift['shares'][t]
        from syriskmodels.evaluate import psi
        assert abs(psi(drift['shares'][0], counts) - drift['targets'][t]) <= 0.01


def test_stability_3x20k_mild_psi(mild_case):
    df, meta = mild_case
    d = meta['drift']
    assert d['targets'] == [0.0, 0.05, 0.10]
    assert abs(d['psi_achieved'][1] - 0.05) <= 0.01
    assert abs(d['psi_achieved'][2] - 0.10) <= 0.01
    assert df.groupby('period')['target'].sum().tolist() == [1000, 1100, 1200]


def test_stability_12x1k_contract(case12):
    df, meta = case12
    g = df.groupby('period')['target'].agg(['size', 'sum'])
    assert len(g) == 12
    assert g['size'].tolist() == [1000] * 12
    assert g['sum'].tolist() == [50] * 12
    dates = df.groupby('period')['date'].first().tolist()
    assert len(set(dates)) == 12
    assert dates[0] == '2025-01-01' and dates[-1] == '2025-12-01'


def test_woe_edges_200_counts(edges_case):
    from syriskmodels.scorecard import woebin
    df, meta = edges_case
    assert df.shape == (200, 3)
    assert int(df['target'].sum()) == 10                       # 5.0% of 200
    b = woebin(df, y='target', x=['edge_num', 'edge_cat'],
               breaks_list=meta['breaks_list'], no_cores=1)
    en = b['edge_num'].set_index('bin')
    assert en.loc['[0.0,1.0)', 'count'] == 0                   # 空箱
    ec = b['edge_cat'].set_index('bin')
    assert [int(ec.loc[k, 'count']) for k in ('small', 'zero_bad', 'zero_good')] \
        == [3, 4, 4]
    assert int(ec.loc['small', 'bad']) == 1
    assert int(ec.loc['zero_bad', 'bad']) == 0
    assert int(ec.loc['zero_good', 'bad']) == 4
    assert np.isfinite(b['edge_num']['woe']).all()
    assert np.isfinite(b['edge_cat']['woe']).all()
    assert meta['expected_cells']['edge_cat']['small']['count'] == 3


def test_no_signal_5k_contract(nosig_case):
    df, meta = nosig_case
    assert df.shape == (5000, 12)
    assert int(df['target'].sum()) == 250
    cors = [abs(float(np.corrcoef(df[f'f{j}'], df['target'])[0, 1]))
            for j in range(11)]
    assert max(cors) <= 0.04, f'no_signal 特征与 target 相关过高: {max(cors):.4f}'


def test_mixed_types_500_contract(mixed_case):
    df, meta = mixed_case
    assert df.shape == (500, 4)
    assert df['cat_mixed'].dtype == object
    kinds = {type(v).__name__ for v in df['cat_mixed'].tolist()}
    assert kinds == {'str', 'int'}, kinds
    assert int(df['target'].sum()) == 25


def test_five_fingerprint_fields(main_case):
    df, meta = main_case
    fp = meta['fingerprint']
    assert set(fp) == {'params_sha256', 'stream_sha256', 'data_sha256',
                       'column_crc32', 'generator_version'}
    for k in ('params_sha256', 'stream_sha256', 'data_sha256'):
        assert len(fp[k]) == 64 and int(fp[k], 16) >= 0
    assert len(fp['column_crc32']) == df.shape[1]
    assert all(len(v) == 8 for v in fp['column_crc32'].values())
    assert fp['generator_version'] == GENERATOR_VERSION
    assert fp == canonical_fingerprint(df, meta)


def test_same_seed_fingerprint_stable():
    a = generate('no_signal_5k', seed=7)[1]['fingerprint']
    b = generate('no_signal_5k', seed=7)[1]['fingerprint']
    assert a == b


def test_seed_and_params_sensitivity():
    a = generate('no_signal_5k', seed=7)[1]['fingerprint']
    b = generate('no_signal_5k', seed=8)[1]['fingerprint']
    assert a['data_sha256'] != b['data_sha256']
    assert a['params_sha256'] != b['params_sha256']
    c = generate('no_signal_5k', seed=7, params={'bad_rate': 0.04})[1]['fingerprint']
    assert c['params_sha256'] != a['params_sha256']
    assert c['data_sha256'] != a['data_sha256']


def test_one_row_edit_changes_crc_and_digest():
    df, meta = generate('woe_edges_200')
    df2 = df.copy()
    df2.loc[0, 'edge_num'] = df2.loc[0, 'edge_num'] + 1.0
    fp1 = canonical_fingerprint(df, meta)
    fp2 = canonical_fingerprint(df2, meta)
    assert fp1['data_sha256'] != fp2['data_sha256']
    assert fp1['column_crc32']['edge_num'] != fp2['column_crc32']['edge_num']
    assert fp1['column_crc32']['target'] == fp2['column_crc32']['target']


def test_generator_source_uses_only_allowed_rng_calls():
    src = (ROOT / 'test' / 'support' / 'w3_data.py').read_text(encoding='utf-8')
    tree = ast.parse(src)
    banned = {'standard_normal', 'binomial', 'lognormal', 'choice', 'permutation'}
    used = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)} & banned
    assert not used, f'出现被 P1 禁止的 RNG 调用: {sorted(used)}'
    assert 'np.random.default_rng' in src
    # 不碰全局 RNG：np.random.seed / random.seed / np.random.rand 等都不应出现
    assert 'np.random.seed' not in src and 'random.seed' not in src
    assert 'np.random.rand(' not in src and 'np.random.randn' not in src


def test_global_rng_state_untouched():
    np.random.seed(123)
    expect = np.random.random(3)
    np.random.seed(123)
    generate('woe_edges_200')
    got = np.random.random(3)
    assert np.array_equal(expect, got)


def test_generate_does_not_mutate_scenarios():
    before = json.dumps(SCENARIOS, sort_keys=True)
    generate('no_signal_5k', params={'bad_rate': 0.04})
    assert json.dumps(SCENARIOS, sort_keys=True) == before


def test_cli_roundtrip_and_gzip_mtime_zero(tmp_path):
    out = tmp_path / 'w3out'
    r = subprocess.run([sys.executable, str(CLI), '--scenario', 'woe_edges_200',
                        '--seed', str(DEFAULT_SEED), '--out', str(out)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert (out / 'data.csv.gz').exists() and (out / 'meta.json').exists()
    meta = json.loads((out / 'meta.json').read_text(encoding='utf-8'))
    _, m = generate('woe_edges_200', seed=DEFAULT_SEED)
    assert meta['fingerprint'] == m['fingerprint']
    # gzip 头 mtime=0（字节 4..8 为小端 int）
    head = (out / 'data.csv.gz').read_bytes()[:10]
    assert head[:2] == b'\x1f\x8b'
    assert int.from_bytes(head[4:8], 'little') == 0


def test_cli_rejects_out_in_repo():
    bad = ROOT / 'forbidden_w3_out'
    r = subprocess.run([sys.executable, str(CLI), '--scenario', 'woe_edges_200',
                        '--out', str(bad)], capture_output=True, text=True)
    assert r.returncode != 0
    assert not bad.exists()


def test_manifest_covers_all_scenarios_and_matches():
    m = json.loads(MANIFEST.read_text(encoding='utf-8'))
    assert m['manifest_version'] == 1
    assert set(m['scenarios']) == {f'{n}/{DEFAULT_SEED}' for n in NAMES}
    df, meta = generate('woe_edges_200', seed=DEFAULT_SEED)
    ent = m['scenarios'][f'woe_edges_200/{DEFAULT_SEED}']
    for k in ('params_sha256', 'stream_sha256', 'data_sha256'):
        assert ent[k] == meta['fingerprint'][k]
    assert ent['column_crc32'] == meta['fingerprint']['column_crc32']
    assert ent['n_rows'] == 200 and ent['columns'] == list(df.columns)


def test_verify_manifest_cli_passes():
    r = subprocess.run([sys.executable, str(CLI), '--verify-manifest'],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr
    assert '0 FAIL' in r.stdout
