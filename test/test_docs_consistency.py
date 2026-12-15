# -*- encoding: utf-8 -*-
"""W3 文档一致性测试。

覆盖：文档结构、README 版本/链接、公开 API 签名与 inspect.signature 对齐、
示例覆盖与可运行、Markdown 链接与锚点、图表/数据来源、.gitignore 边界。
"""
from __future__ import annotations

import importlib
import inspect
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / 'docs'
W3 = DOCS / 'w3'

REQUIRED_W3_PAGES = [
    '01-feature-list.md', '02-quickstart.md', '03-usage-guide.md',
    '04-api-reference.md', '05-performance.md', '06-examples.md',
]

# 文档签名核对：至少 6 个；这里列 20 个。
API_OBJECTS = [
    ('syriskmodels.scorecard', 'woebin'),
    ('syriskmodels.scorecard', 'woebin_ply'),
    ('syriskmodels.scorecard', 'woebin_psi'),
    ('syriskmodels.scorecard', 'make_scorecard'),
    ('syriskmodels.scorecard', 'WOESpec'),
    ('syriskmodels.scorecard', 'compute_woe_iv'),
    ('syriskmodels.scorecard', 'ValidSpec'),
    ('syriskmodels.scorecard', 'woebin_valid_report'),
    ('syriskmodels.models', 'stepwise_lr'),
    ('syriskmodels.stability', 'StabilityConfig'),
    ('syriskmodels.stability', 'compute_stability'),
    ('syriskmodels.stability', 'slice_periods'),
    ('syriskmodels.stability', 'write_monitor_report'),
    ('syriskmodels', 'ScorecardConfig'),
    ('syriskmodels.contrib', 'run_pipeline'),
    ('syriskmodels.contrib', 'write_excel'),
    ('syriskmodels.contrib', 'write_woe_plots'),
    ('syriskmodels.contrib.build_scorecard', 'build_scorecard'),
    ('syriskmodels.rule', 'prune_rules'),
    ('syriskmodels.rule', 'rule_optimize'),
]


def _norm(s: str) -> str:
    return re.sub(r'\s+', ' ', s).strip()


def _read(path: Path) -> str:
    return path.read_text(encoding='utf-8')


def test_index_and_required_pages_exist():
    assert (DOCS / 'README.md').exists()
    for name in REQUIRED_W3_PAGES:
        p = W3 / name
        assert p.exists() and p.stat().st_size > 500, name
    idx = _read(DOCS / 'README.md')
    for name in REQUIRED_W3_PAGES:
        assert name in idx, f'docs/README.md 没有索引到 {name}'


def test_readme_w3_overview_and_version_match():
    py = tomllib.loads(_read(ROOT / 'pyproject.toml'))
    version = py['project']['version']
    init = _read(ROOT / 'src' / 'syriskmodels' / '__init__.py')
    m = re.search(r"__version__\s*=\s*['\"]([^'\"]+)", init)
    assert m and m.group(1) == version
    readme = _read(ROOT / 'README.md')
    assert f'当前版本 **{version}**' in readme
    assert 'W3 功能概览' in readme and '默认不翻转' in readme
    assert 'docs/README.md' in readme
    assert 'docs/w3/01-feature-list.md' in readme
    assert 'W3 默认翻转（Phase 5）留待后续' in readme
    w3_index = _read(DOCS / 'README.md')
    assert f'**{version}**' in w3_index
    assert '默认不翻转' in w3_index and 'Phase 5' in w3_index


def test_api_signatures_match_inspect():
    text = _norm(_read(W3 / '04-api-reference.md'))
    checked = 0
    for module_name, attr in API_OBJECTS:
        obj = getattr(importlib.import_module(module_name), attr)
        sig = _norm(str(inspect.signature(obj)))
        assert sig in text, f'{attr} 的签名在 04-api-reference.md 里找不到或已过时'
        checked += 1
    assert checked >= 6
    assert 'inspect.signature' in _read(W3 / '04-api-reference.md')


def test_charts_and_sources_exist():
    svgs = sorted((W3 / 'assets').glob('*.svg'))
    assert len(svgs) >= 3, svgs
    for svg in svgs:
        head = _read(svg)[:300]
        assert '<svg' in head
    assert (W3 / 'assets' / 'pipeline.mmd').exists()
    assert (W3 / 'assets' / 'stability.mmd').exists()
    assert (W3 / 'scripts' / 'make_charts.py').exists()
    assert (W3 / 'scripts' / 'make_architecture_chart.py').exists()
    # 数据副本与说明
    assert (W3 / 'perf-data' / 'README.md').exists()
    for n in ('w3_stepwise_before.json', 'w3_stepwise_after.json',
              'w3_rule_fisher_before.json', 'w3_rule_fisher_after.json',
              'w3_woe_smoothing_after.json', 'bench_recheck_20261214.json'):
        assert (W3 / 'perf-data' / n).exists(), n


def test_performance_numbers_trace_to_json():
    perf = _read(W3 / '05-performance.md')

    def _cases(name):
        import json
        d = json.loads(_read(W3 / 'perf-data' / name))
        return {c['case_id']: c['timing']['median_seconds'] for c in d['cases']}

    step = _cases('w3_stepwise_after.json')
    for _k, v in step.items():
        assert f'{v:.3f}' in perf
    fis = _cases('w3_rule_fisher_before.json')
    assert f'{fis["fisher_segment_133tables_scipy"]:.6f}' in perf
    assert f'{fis["fisher_segment_133tables_vec"]:.6f}' in perf
    assert f'{fis["fisher_segment_133tables_scipy"] / fis["fisher_segment_133tables_vec"]:.2f}' in perf
    woe = _read(W3 / 'perf-data' / 'w3_woe_smoothing_after.json')
    import json
    summary = json.loads(woe)['summary']
    for k in ('germancredit_tree_ib20_smoothed', 'creditcard_tree_ib100_smoothed',
              'creditcard_chi2_ib100_smoothed'):
        assert f'{summary[k]["median_seconds"]:.6f}' in perf


def test_examples_cover_required_features():
    files = sorted((W3 / 'examples').glob('*.py'))
    assert len(files) >= 5, files
    text = '\n'.join(_read(p) for p in files)
    for kw in ('woe_spec', 'valid_spec', 'auc_paired', 'compute_stability',
               'ScorecardConfig'):
        assert kw in text, kw
    assert 'beam' in text


def test_examples_run_exit_zero():
    files = sorted((W3 / 'examples').glob('*.py'))
    assert len(files) >= 5
    env = os.environ.copy()
    env['PYTHONPATH'] = str(ROOT / 'src') + (
        os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    for p in files:
        r = subprocess.run([sys.executable, str(p)], cwd=str(ROOT), env=env,
                           capture_output=True, text=True, timeout=300)
        assert r.returncode == 0, f'{p.name} exit={r.returncode}\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}'


def _slug(text: str) -> str:
    # GitHub slugger: lowercase, strip punctuation, then replace every space
    # one-for-one (consecutive spaces become consecutive hyphens).
    s = text.strip().lower()
    s = re.sub(r'[^\w\s-]', '', s)
    return re.sub(r'\s', '-', s)


def test_markdown_links_and_anchors_resolve():
    md_files = [ROOT / 'README.md', DOCS / 'README.md'] + sorted(W3.glob('*.md'))
    anchors = {}
    for f in md_files:
        a = set()
        for line in _read(f).splitlines():
            m = re.match(r'^(#{1,6})\s+(.*)$', line)
            if m:
                a.add(_slug(m.group(2)))
        anchors[f.resolve()] = a

    link_re = re.compile(r'!?\[[^\]]*\]\(([^)\n]+)\)')
    bad = []
    for f in md_files:
        for m in link_re.finditer(_read(f)):
            tgt = m.group(1).strip()
            if tgt.startswith(('http', 'mailto:')):
                continue
            if tgt.startswith('#'):
                if tgt[1:] not in anchors[f.resolve()]:
                    bad.append((f.name, tgt, 'anchor'))
                continue
            path_part, _, anchor = tgt.partition('#')
            q = (f.parent / path_part).resolve()
            if not q.exists():
                bad.append((f.name, tgt, 'missing'))
            elif anchor and q.suffix == '.md' and anchor not in anchors.get(q, set()):
                bad.append((f.name, tgt, 'anchor'))
    assert not bad, bad


def test_docs_gitignore_boundary():
    gi = [l.strip() for l in _read(ROOT / '.gitignore').splitlines()]
    assert 'docs/' not in gi, '.gitignore 仍在整体忽略 docs/'
    for p in ('docs/references/', 'docs/spikes/', 'docs/spikes_ivratio/',
              'docs/superpowers/'):
        assert p in gi, p

    def _ignored(path):
        return subprocess.run(['git', 'check-ignore', '-q', '--no-index', path],
                              cwd=str(ROOT)).returncode == 0

    assert _ignored('docs/references/Ripper.pdf')
    assert _ignored('docs/spikes/x.py')
    assert _ignored('docs/plans/w3-architecture.md')
    assert not _ignored('docs/README.md')
    assert not _ignored('docs/w3/01-feature-list.md')


def test_docs_do_not_claim_defaults_flipped():
    texts = '\n'.join(_read(p) for p in [DOCS / 'README.md', W3 / '01-feature-list.md',
                                         W3 / '03-usage-guide.md'])
    assert 'Phase 5' in texts
    assert '留待后续' in texts or '未做' in texts
    assert '默认不翻转' in texts


def test_040_release_note_marks_pypi_unavailable_and_usable_alternative():
    """0.4.0 从未上 PyPI：页首要有警示，安装代码块不能再给不可用 pip 命令。"""
    text = _read(DOCS / 'releases' / '0.4.0.md')
    head = text.split('## 升级指引', 1)[0]
    assert '未发布到 PyPI' in head
    assert '0.3.1' in head
    assert '0.4.1' in head and '取代' in head
    blocks = re.findall(r'```[^\n]*\n(.*?)```', text, flags=re.S)
    assert all('pip install -U syriskmodels==0.4.0' not in b for b in blocks)
    code = '\n'.join(blocks)
    assert 'git checkout v0.4.0' in code
    assert 'pip install -e .' in code
    assert (DOCS / 'releases' / '0.4.1.md').exists()
