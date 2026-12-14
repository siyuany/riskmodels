# -*- encoding: utf-8 -*-
"""W3 架构 Phase 7：``scorecard_legacy`` 的隔离护栏（T-17 / T-18）。"""
from pathlib import Path


def test_legacy_module_still_importable():
    """T-17：旧模块路径仍可 import，``woebin`` 仍可调用，且带 deprecated docstring。"""
    import syriskmodels.scorecard_legacy as legacy

    assert callable(legacy.woebin)
    doc = legacy.__doc__ or ''
    assert 'deprecated' in doc.lower()
    assert '0.6.0 起删除' in doc


def test_no_production_module_imports_legacy():
    """T-18：``src/syriskmodels`` 下除自身外不得出现 ``scorecard_legacy``。"""
    root = Path(__file__).resolve().parent.parent / 'src' / 'syriskmodels'
    hits = []
    for path in root.rglob('*.py'):
        if path.name == 'scorecard_legacy.py':
            continue
        if 'scorecard_legacy' in path.read_text(encoding='utf-8'):
            hits.append(str(path.relative_to(root)))
    assert hits == [], f'生产模块引用了 legacy：{hits}'
