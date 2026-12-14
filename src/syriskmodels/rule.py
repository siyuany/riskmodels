# -*- encoding: utf-8 -*-

import numpy as np
import pandas as pd


def make_rule_stat(bad_cnt_fn, good_cnt_fn):

  def rule_stat(df):
    cnt = len(df)
    bad = bad_cnt_fn(df)
    good = good_cnt_fn(df)
    badrate = bad / (bad + good)
    return pd.Series({'cnt': cnt, 'bad': bad, 'good': good, 'badrate': badrate})

  return rule_stat


def foil_gain(pos0, neg0, pos1, neg1):
  """FOIL增益计算"""
  if pos0 == 0:
    return -np.inf
  if neg0 == 0:
    neg0 += 0.5

  info1 = np.log2(pos0 / (pos0 + neg0))
  info2 = np.log2(pos1 / (pos1 + neg1))

  return pos0 * (info1 - info2)


def eval_rules(df, stat_fn, *rule):
  rules = list(rule)
  metrics = []

  for rule in rules:
    hit_metric = df.groupby(rule(df)).apply(stat_fn)

    if np.any(hit_metric.index):
      hit_rate = hit_metric['cnt'][
          hit_metric.index].item() / hit_metric['cnt'].sum()
      hit_bad = hit_metric['bad'][hit_metric.index].item()
      hit_good = hit_metric['good'][hit_metric.index].item()
      all_bad = hit_metric['bad'].sum()
      all_good = hit_metric['good'].sum()

      if hit_bad + hit_good == 0:
        hit_badrate = 0
        foil = np.inf
      else:
        hit_badrate = hit_bad / (hit_bad + hit_good)
        foil = foil_gain(hit_bad, hit_good, all_bad, all_good)

        metrics.append({
            'rule': rule.__name__,
            'hit_good': hit_good,
            'hit_bad': hit_bad,
            'hit_rate': hit_rate,
            'badrate': hit_badrate,
            'foil': foil
        })
    else:
      metrics.append({
          'rule': rule.__name__,
          'hit_good': 0,
          'hit_bad': 0,
          'hit_rate': 0,
          'badrate': np.nan,
          'foil': 0
      })

  return pd.DataFrame(metrics)


def rule_optimize(df, stat_fn, *rule, prune=False, rule_bits=64.0,
                  min_hit_bad=None, max_rules=None):
  """按 FOIL 增益贪心选规则；可选的后处理全部默认关闭。

  Parameters
  ----------
  prune : bool
    默认 False。True 时对选出的规则集做 MDL 代理剪枝（见 prune_rules）。
  rule_bits : float
    每条规则的描述成本（bits），默认 64.0（对齐 RIPPER 的 d=64）。
  min_hit_bad : int or None
    覆盖下限：hit_bad 小于它的规则剔除。
  max_rules : int or None
    条数上限：按选择顺序只保留前 N 条。
  """
  rules = list(rule)
  named_rules = {rule.__name__: rule for rule in rules}
  opt_result = None
  tmp_df = df.copy()

  while len(tmp_df) > 0 and len(named_rules) > 0:
    rule_result = eval_rules(tmp_df, stat_fn, *named_rules.values())
    best_rule = rule_result.sort_values(
        'foil', ascending=False).iloc[
            0,
        ]
    best_rule_name = best_rule['rule']

    if best_rule['foil'] > 0:
      rule = named_rules.pop(best_rule_name)
      tmp_df = tmp_df[~rule(tmp_df)]

      if opt_result is None:
        opt_result = best_rule.to_frame().T

      else:
        opt_result = pd.concat([opt_result, best_rule.to_frame().T],
                               ignore_index=True)
    else:
      break

  if opt_result is not None and (
      prune or min_hit_bad is not None or max_rules is not None):
    if prune:
      opt_result = prune_rules(opt_result, rule_bits=rule_bits,
                               min_hit_bad=min_hit_bad,
                               max_rules=max_rules)
    else:
      opt_result = _filter_rules(opt_result, min_hit_bad=min_hit_bad,
                                 max_rules=max_rules)

  return opt_result


def _filter_rules(result, min_hit_bad=None, max_rules=None):
  """按覆盖下限 / 条数上限筛规则（保持原顺序，重置索引）。"""
  out = result
  if min_hit_bad is not None:
    out = out[out['hit_bad'] >= min_hit_bad]
  if max_rules is not None:
    out = out.iloc[:max(int(max_rules), 0)]
  if min_hit_bad is not None or max_rules is not None:
    out = out.reset_index(drop=True)
  return out


def _rule_label_cost(bad, good):
  """规则覆盖样本的标签编码成本（bits）：b·log2(1/q)+g·log2(1/(1−q))。

  q = b/(b+g)；b 或 g 为 0 时按 0 计（计划 §3.1.3）。
  """
  b = np.asarray(bad, dtype='float64')
  g = np.asarray(good, dtype='float64')
  tot = b + g
  q = np.divide(b, tot, out=np.zeros_like(b), where=tot > 0)
  with np.errstate(divide='ignore', invalid='ignore'):
    cost = b * np.log2(1.0 / q) + g * np.log2(1.0 / (1.0 - q))
  return np.where((b > 0) & (g > 0), cost, 0.0)


def _default_label_cost(bad, good, p0):
  """用默认规则（覆盖池坏率 p0）编码时的标签成本（bits）。"""
  b = np.asarray(bad, dtype='float64')
  g = np.asarray(good, dtype='float64')
  if not (0.0 < p0 < 1.0):
    return np.zeros_like(b)
  return b * np.log2(1.0 / p0) + g * np.log2(1.0 / (1.0 - p0))


def prune_rules(result, *, rule_bits=64.0, min_hit_bad=None, max_rules=None,
                  mdl=True):
  """规则集后处理：覆盖下限 → 条数上限 → MDL 代理剪枝。

  输入是 rule_optimize 的返回 DataFrame（hit_bad/hit_good 是选择时的
  边际计数）。返回同列、可能更少的 DataFrame；None 透传；空表也返回
  同列空 DataFrame。不新增列、不改 dtype、保持原顺序。
  ``mdl=False`` 时只做前两步筛选（rule_optimize 只传 min_hit_bad /
  max_rules、不传 prune=True 时用它，避免顺带跑 MDL）。

  DL 代理（实现时对计划 §3.1.3 的补正）：
      DL(S) = rule_bits·|S| + Σ_{i∈S} L_i + Σ_{i∉S} L0_i
      L_i  = b_i·log2(1/q_i) + g_i·log2(1/(1−q_i))，q_i=b_i/(b_i+g_i)
      L0_i = b_i·log2(1/p0) + g_i·log2(1/(1−p0))，p0=Σb/Σ(b+g)
  L0_i 是“删掉这条规则后，它的覆盖样本退回默认规则编码”的成本。
  只用 rule_bits·|S|+ΣL_i 的话，删任何规则 DL 都变小（rule_bits+L_i>0），
  会把规则全删光（实现时实测确认）。补上默认项后，删 i 当且仅当
  L0_i − L_i < rule_bits − 1e-12（规则省的比特抵不上它的描述成本）——
  与“逐条重算 DL 比较”等价，且一次向量化即可判定（计划里的
  repeat-until-no-change 收敛于此）。
  """
  if result is None:
    return None
  out = _filter_rules(result, min_hit_bad=min_hit_bad, max_rules=max_rules)
  out = out.reset_index(drop=True)
  if len(out) == 0 or not mdl:
    return out
  b = out['hit_bad'].to_numpy(dtype='float64')
  g = out['hit_good'].to_numpy(dtype='float64')
  total = float(b.sum() + g.sum())
  if total <= 0:
    return out
  p0 = float(b.sum()) / total
  saving = _default_label_cost(b, g, p0) - _rule_label_cost(b, g)
  keep = saving >= rule_bits - 1e-12
  return out.loc[keep].reset_index(drop=True)
