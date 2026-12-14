#!/usr/bin/env python
# -*- encoding: utf-8 -*-
"""W3 验收数据生成器 CLI（``docs/plans/w3-test-data.md`` §3.3.7）。

用法::

    python tools/gen_w3_data.py --scenario main_50k_7f --seed 20261214 \
        --out dist/w3/data/main_50k_7f
    python tools/gen_w3_data.py --verify-manifest
    python tools/gen_w3_data.py --write-manifest

* 数据落 ``--out``（必须在 ``dist/`` 或临时目录下，防止误写仓库）；写
  ``data.csv.gz``（gzip mtime=0）+ ``meta.json``；
* ``--verify-manifest`` 按入库的 ``test/w3_data/expected_fingerprints.json``
  重算并比对（同 scenario+seed+params+generator_version 必须同指纹）。
"""
from __future__ import annotations

import argparse
import gzip
import io
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from test.support.w3_data import (  # noqa: E402
    CONTRACT, DEFAULT_SEED, GENERATOR_VERSION, MANIFEST_VERSION, SCENARIOS,
    generate,
)

DEFAULT_MANIFEST = ROOT / 'test' / 'w3_data' / 'expected_fingerprints.json'


def _write_csv_gz(df, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'wb') as raw:
        # mtime=0: gzip 头不带时间戳，落盘字节稳定（不作为 data_sha256 契约）
        with gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0) as gz:
            with io.TextIOWrapper(gz, encoding='utf-8', newline='') as txt:
                df.to_csv(txt, index=False)


def _check_out(out: Path) -> Path:
    """--out 只允许 dist/ 或临时目录下（防误写仓库）。"""
    out = out.resolve()
    allowed = [(Path.cwd() / 'dist').resolve(), Path(tempfile.gettempdir()).resolve()]
    if not any(out == a or a in out.parents for a in allowed):
        raise SystemExit(
            f'--out 必须位于 dist/ 或临时目录下（当前: {out}）；'
            '防止误写仓库。')
    return out


def _manifest_entry(df, meta) -> dict:
    fp = meta['fingerprint']
    return {
        'generator_version': fp['generator_version'],
        'params_sha256': fp['params_sha256'],
        'stream_sha256': fp['stream_sha256'],
        'data_sha256': fp['data_sha256'],
        'n_rows': int(len(df)),
        'columns': list(df.columns),
        'dtypes': {str(c): str(df[c].dtype) for c in df.columns},
        'column_crc32': fp['column_crc32'],
        'portable': True,
    }


def _cmd_generate(args) -> int:
    seed = args.seed if args.seed is not None else DEFAULT_SEED
    out = Path(args.out) if args.out else (
        Path('dist') / 'w3' / 'data' / f'{args.scenario}_{seed}')
    out = _check_out(Path(out))
    out.mkdir(parents=True, exist_ok=True)
    df, meta = generate(args.scenario, seed=seed)
    _write_csv_gz(df, out / 'data.csv.gz')
    with open(out / 'meta.json', 'w', encoding='utf-8') as fh:
        json.dump(meta, fh, ensure_ascii=False, sort_keys=True, indent=2)
    fp = meta['fingerprint']
    print(f'scenario={args.scenario} seed={seed} rows={len(df)}')
    print(f'out={out}')
    print(f'data_sha256={fp["data_sha256"]}')
    print(f'stream_sha256={fp["stream_sha256"]}')
    print(f'params_sha256={fp["params_sha256"]}')
    return 0


def _cmd_verify_manifest(args) -> int:
    manifest_path = Path(args.manifest) if args.manifest else DEFAULT_MANIFEST
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    bad = 0
    for key in sorted(manifest['scenarios']):
        exp = manifest['scenarios'][key]
        scenario, seed = key.rsplit('/', 1)
        df, meta = generate(scenario, seed=int(seed))
        fp = meta['fingerprint']
        got = _manifest_entry(df, meta)
        mismatches = [f for f in ('generator_version', 'params_sha256',
                                  'stream_sha256', 'data_sha256', 'n_rows',
                                  'columns', 'column_crc32')
                      if got[f] != exp.get(f)]
        if mismatches:
            bad += 1
            print(f'FAIL {key}: {mismatches}')
        else:
            print(f'OK   {key}  data_sha256={fp["data_sha256"][:16]}…')
    print(f'verify-manifest: {len(manifest["scenarios"]) - bad} OK, {bad} FAIL')
    return 1 if bad else 0


def _cmd_write_manifest(args) -> int:
    manifest_path = Path(args.manifest) if args.manifest else DEFAULT_MANIFEST
    scenarios = {}
    for name in SCENARIOS:
        df, meta = generate(name, seed=DEFAULT_SEED)
        scenarios[f'{name}/{DEFAULT_SEED}'] = _manifest_entry(df, meta)
    doc = {
        'manifest_version': MANIFEST_VERSION,
        'contract': CONTRACT,
        'generator_version': GENERATOR_VERSION,
        'default_seed': DEFAULT_SEED,
        'scenarios': scenarios,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, 'w', encoding='utf-8') as fh:
        json.dump(doc, fh, ensure_ascii=False, sort_keys=True, indent=2)
        fh.write('\n')
    print(f'wrote {manifest_path} ({len(scenarios)} scenarios)')
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description='W3 验收数据生成器 CLI')
    ap.add_argument('--scenario', choices=sorted(SCENARIOS))
    ap.add_argument('--seed', type=int, default=None,
                    help=f'默认 {DEFAULT_SEED}')
    ap.add_argument('--out', default=None,
                    help='输出目录（只允许 dist/ 或临时目录）')
    ap.add_argument('--verify-manifest', action='store_true')
    ap.add_argument('--write-manifest', action='store_true')
    ap.add_argument('--manifest', default=None,
                    help=f'manifest 路径（默认 {DEFAULT_MANIFEST}）')
    args = ap.parse_args(argv)

    if args.verify_manifest:
        return _cmd_verify_manifest(args)
    if args.write_manifest:
        return _cmd_write_manifest(args)
    if not args.scenario:
        ap.error('需要 --scenario，或 --verify-manifest / --write-manifest')
    return _cmd_generate(args)


if __name__ == '__main__':
    raise SystemExit(main())
