# -*- encoding: utf-8 -*-
"""docstring 契约守护：woebin / woebin_ply 声称的参数名、默认值与返回列必须与源码一致。

顶层参数比对 inspect.signature；**kwargs 子项归属分箱器构造函数，故对其构造参数求并集比对——既能抓住 stop_limit 这类幽灵参数，也不误伤 initial_bins 等合法透传参数。
"""
import inspect
import re

from syriskmodels.scorecard import (
    ChiMergeOptimBin, HistogramInitBin, QuantileInitBin, RuleOptimBin,
    TreeOptimBin, woebin, woebin_ply)

KW = re.compile(r'^ {8}- ``([A-Za-z_]\w*)``(.*)$', re.M)
TOP = re.compile(r'^ {4}([A-Za-z_]\w*):', re.M)
DEF = re.compile(r'默认\s*([^\s，。）,]+)')


def _parts(fn):
    body = inspect.getdoc(fn)
    body = body[body.index('参数:'):body.index('返回:')]
    return body, {m.group(1): m.group(2) for m in KW.finditer(body)}


def _num(text):
    m = DEF.search(text or '')
    if not m:
        return None
    raw = m.group(1)
    return float(raw) if '.' in raw else (raw == 'True' if raw[0].isalpha() else int(raw))

def test_names_and_defaults_match_source():
    for fn in (woebin, woebin_ply):                     # (a1) 顶层形参不得是幽灵
        body, _ = _parts(fn)
        sig = inspect.signature(fn).parameters
        ghosts = [n for n in TOP.findall(body) if n not in sig]
        assert not ghosts, f'{fn.__name__} docstring 有幽灵形参: {ghosts}'
    allowed = set()                                     # (a2) kwargs 须为分箱器真参数
    for cls in (QuantileInitBin, HistogramInitBin, TreeOptimBin,
                ChiMergeOptimBin, RuleOptimBin):
        allowed |= set(inspect.signature(cls.__init__).parameters)
    _, kw = _parts(woebin)
    ghosts = [n for n in kw if n not in allowed - {'self', 'kwargs'}]
    assert not ghosts, f'woebin docstring 有分箱器不接受的参数: {ghosts}'
    real = {'count_distr_limit': TreeOptimBin().count_distr_limit,   # (b) 默认值
            'bin_num_limit': TreeOptimBin().bin_num_limit,
            'initial_bins': QuantileInitBin().n_bins,
            'ensure_monotonic': TreeOptimBin().ensure_monotonic}
    bad = {k: (_num(kw.get(k)), v) for k, v in real.items() if _num(kw.get(k)) != v}
    assert not bad, f'docstring 默认值 vs 源码: {bad}'

def test_returned_columns_match_docstring(germancredit_df):
    df = germancredit_df.head(300).reset_index(drop=True)          # (c) 返回列
    feats = [c for c in df.columns if c != 'creditability']
    bins = woebin(df, y='creditability', x=feats, methods=['quantile'], no_cores=1)
    sets = {tuple(b.columns) for b in bins.values() if hasattr(b, 'columns')}
    assert len(sets) == 1, f'不同变量返回列不一致: {sets}'
    real = set(sets.pop())
    seg = inspect.getdoc(woebin).split('分箱结果，包含')[1].split('等列')[0]
    claimed = {c.strip() for c in seg.split(',') if c.strip()}
    assert claimed == real, f'返回列不一致: 多 {claimed - real}，缺 {real - claimed}'
