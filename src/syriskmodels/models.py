# -*- encoding: utf-8 -*-
from types import UnionType
from typing import List, Union, Optional

import math
import warnings

import numpy as np
import pandas as pd

from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, check_cv

import syriskmodels.logging as logging


class LogisticRegressionCV(object):

  def __init__(self, *, cv=3, **logistic_kwargs):
    self._cv = cv
    self._logistic_kwargs = logistic_kwargs

  def fit_and_eval(self, X, y):
    train_predicted = None
    train_actual = None
    valid_predicted = None
    valid_actual = None

    cv_wrapper = check_cv(self._cv, y=y, classifier=True)

    for train_index, test_index in cv_wrapper.split(X, y):
      X_train, X_valid = X[train_index], X[test_index]
      y_train, y_valid = y[train_index], y[test_index]

      logistic_regressor = LogisticRegression(**self._logistic_kwargs)
      logistic_regressor.fit(X_train, y_train)

      train_pred = logistic_regressor.predict_proba(X_train)[:, 1]
      if train_predicted is None:
        train_predicted = train_pred
        train_actual = y_train
      else:
        train_predicted = np.concatenate([train_predicted, train_pred])
        train_actual = np.concatenate([train_actual, y_train])

      valid_pred = logistic_regressor.predict_proba(X_valid)[:, 1]
      if valid_predicted is None:
        valid_predicted = valid_pred
        valid_actual = y_valid
      else:
        valid_predicted = np.concatenate([valid_predicted, valid_pred])
        valid_actual = np.concatenate([valid_actual, y_valid])

    train_auc = roc_auc_score(train_actual, train_predicted)
    valid_auc = roc_auc_score(valid_actual, valid_predicted)
    logging.debug(f'训练集 AUC={train_auc:.2%}，测试集 AUC={valid_auc:.2%}')

    return min(train_auc, valid_auc) - abs(train_auc - valid_auc)


def group_split_cv(group_arr):
  group_arr = np.asarray(group_arr)
  groups = np.unique(group_arr)

  for g in groups:
    train = group_arr != g
    yield np.argwhere(train).ravel(), np.argwhere(~train).ravel()


# --------------------------------------------------------------------------- #
# W3 Phase 4: stepwise_lr 的 auc_paired 目标 / beam search（纯新增 opt-in）
# --------------------------------------------------------------------------- #

_STEPWISE_OBJECTIVES = ('legacy', 'auc_paired')
_STEPWISE_SEARCHES = ('greedy', 'beam')

#: §3.4.5 的 trace 固定列（顺序不可变）
_STEPWISE_TRACE_COLUMNS = [
  'step', 'candidate', 'action', 'n_features', 'mean_auc', 'se_auc',
  'paired_delta', 'paired_se', 't_stat', 'p_value', 'p_adjusted',
  'alpha', 'min_delta', 'accepted', 'reason', 'n_fits',
]

#: §3.4.5 的 reason 取值集合
_STEPWISE_TRACE_REASONS = (
  'improved', 'not_significant', 'below_min_delta',
  'at_max_features', 'no_candidates', 'non_improving',
)


def _is_integer(value):
  return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _validate_stepwise_new_params(objective, n_repeats, alpha, min_delta,
                                  search, beam_width, max_steps,
                                  random_state, return_trace):
  """校验 §3.4.5 的新增参数（全部在进入算法前完成）。"""
  if objective not in _STEPWISE_OBJECTIVES:
    raise ValueError(
      f"objective 必须是 'legacy' 或 'auc_paired' 之一，收到 {objective!r}")
  if search not in _STEPWISE_SEARCHES:
    raise ValueError(
      f"search 必须是 'greedy' 或 'beam' 之一，收到 {search!r}")
  if not _is_integer(n_repeats) or n_repeats < 1:
    raise ValueError(f'n_repeats 必须是 >=1 的整数，收到 {n_repeats!r}')
  if not isinstance(alpha, (int, float, np.integer, np.floating)) or \
      isinstance(alpha, bool) or not (0 < alpha < 1):
    raise ValueError(f'alpha 必须满足 0 < alpha < 1，收到 {alpha!r}')
  if not isinstance(min_delta, (int, float, np.integer, np.floating)) or \
      isinstance(min_delta, bool) or not math.isfinite(float(min_delta)) or \
      min_delta < 0:
    raise ValueError(f'min_delta 必须是 >=0 的有限数值，收到 {min_delta!r}')
  if not _is_integer(beam_width) or beam_width < 1:
    raise ValueError(f'beam_width 必须是 >=1 的整数，收到 {beam_width!r}')
  if not _is_integer(max_steps) or max_steps < 1:
    raise ValueError(f'max_steps 必须是 >=1 的整数，收到 {max_steps!r}')
  if random_state is not None and (
      not _is_integer(random_state) or random_state < 0):
    raise ValueError(
      f'random_state 必须是 >=0 的整数或 None，收到 {random_state!r}')
  if not isinstance(return_trace, bool):
    raise ValueError(f'return_trace 必须是 bool，收到 {return_trace!r}')


def _normalize_feature_arg(value):
  """把 str/list/元组统一成 list（不改调用方传入的 list）。"""
  if value is None:
    return None
  if isinstance(value, str):
    return [value]
  return list(value)


def _validate_stepwise_data(df, y, x_list, initial_list, cv):
  """入口 NaN / 单类 / 折数可支撑性检查（§3.4.7）。

  返回用于新目标的数值矩阵 ``X_all``（列顺序 = x 后接 initial 中未出现的
  特征）；legacy 路径仍用原 ``df[feature_list].to_numpy()`` 以保持逐位兼容。
  """
  if y not in df.columns:
    raise ValueError(f'目标列 {y!r} 不在 df 中')
  missing = [c for c in x_list if c not in df.columns]
  if initial_list:
    missing += [c for c in initial_list if c not in df.columns]
  if missing:
    raise ValueError(f'特征列不存在: {missing!r}')

  y_series = df[y]
  if y_series.isna().any():
    raise ValueError(f'目标列 {y!r} 含 NaN（{int(y_series.isna().sum())} 行）')
  y_values = y_series.to_numpy()
  uniques = np.unique(y_values)
  if len(uniques) != 2:
    raise ValueError(
      f'目标列 {y!r} 必须包含两个类别（二分类），当前只有 {uniques.tolist()!r}；'
      '单类目标无法计算 AUC')
  if _is_integer(cv):
    cv_int = int(cv)
    if cv_int < 2:
      raise ValueError(f'cv 必须是 >=2 的整数，收到 {cv!r}')
    counts = {u: int((y_values == u).sum()) for u in uniques}
    if min(counts.values()) < cv_int:
      raise ValueError(
        f'整数 cv={cv_int} 要求每类样本数 >= cv；当前类别计数 '
        f'{counts!r}。请减小 cv 或增大样本')

  all_names = list(dict.fromkeys(list(x_list) + list(initial_list or [])))
  if all_names:
    try:
      X_all = df[all_names].to_numpy(dtype='float64')
    except (TypeError, ValueError) as exc:
      raise ValueError(
        '特征矩阵必须全部为数值；请先编码类别变量或检查列 dtype') from exc
    if not np.isfinite(X_all).all():
      nan_cols = [c for c in all_names if df[c].isna().any()]
      inf_cols = []
      for c in all_names:
        try:
          if np.isinf(df[c].to_numpy(dtype='float64')).any():
            inf_cols.append(c)
        except (TypeError, ValueError):
          pass
      detail = []
      if nan_cols:
        detail.append('NaN 列: ' + ', '.join(
          f'{c}({int(df[c].isna().sum())} 行)' for c in nan_cols))
      if inf_cols:
        detail.append('inf 列: ' + ', '.join(inf_cols))
      raise ValueError(
        '特征含 NaN/inf，无法拟合逻辑回归：' + '；'.join(detail) +
        '。请先填补或删除这些行')
  else:
    X_all = np.empty((len(df), 0), dtype='float64')
  return X_all, all_names


def _paired_auc_stats(candidate_aucs, baseline_aucs):
  """配对折级 AUC 的均值/SE/单侧 t 检验（§3.4.3）。

  参数:
    candidate_aucs: 候选集合的折级 AUC 向量（K*R 个，成对同折）。
    baseline_aucs: 当前集合的折级 AUC 向量（同一折顺序）。

  返回 dict: mean_auc, se_auc, paired_delta, paired_se, t_stat, p_value, df。
  SE 用 ddof=1 且分母 sqrt(n_folds)；SE=0 时按约定给 t=±inf / p=0|1。
  """
  candidate = np.asarray(candidate_aucs, dtype='float64')
  baseline = np.asarray(baseline_aucs, dtype='float64')
  if candidate.ndim != 1 or candidate.shape != baseline.shape:
    raise ValueError(
      'candidate_aucs/baseline_aucs 必须是一维等长数组，'
      f'收到 {candidate.shape} / {baseline.shape}')
  n = int(candidate.size)
  if n < 2:
    raise ValueError(
      '配对 t 检验至少需要 2 个折级 AUC（K*R >= 2）')

  diff = candidate - baseline
  mean_auc = float(candidate.mean())
  se_auc = float(candidate.std(ddof=1) / math.sqrt(n))
  paired_delta = float(diff.mean())
  paired_se = float(diff.std(ddof=1) / math.sqrt(n))
  if paired_se == 0.0:
    if paired_delta > 0:
      t_stat = float('inf')
      p_value = 0.0
    else:
      t_stat = float('-inf')
      p_value = 1.0
  else:
    t_stat = float(paired_delta / paired_se)
    p_value = float(stats.t.sf(t_stat, df=n - 1))
  return {
    'mean_auc': mean_auc,
    'se_auc': se_auc,
    'paired_delta': paired_delta,
    'paired_se': paired_se,
    't_stat': t_stat,
    'p_value': p_value,
    'df': n - 1,
  }


def _evaluate_auc_paired(candidate_aucs, baseline_aucs):
  """§3.0.3 提到的内部名；等价于 :func:`_paired_auc_stats`。"""
  return _paired_auc_stats(candidate_aucs, baseline_aucs)


def _holm_adjust(p_values):
  """Holm 逐步法（§3.4.3）。

  对 m 个原始单侧 p 值按升序排列后：
  ``adjusted_(i) = max_{k<=i} min(1, (m-k+1) * p_(k))``（k 从 1 起），
  并保持输入的原顺序返回。
  """
  p = np.asarray(p_values, dtype='float64')
  if p.ndim != 1:
    raise ValueError(f'p_values 必须是一维，收到 shape {p.shape}')
  m = int(p.size)
  if m == 0:
    return p.copy()
  order = np.argsort(p, kind='mergesort')
  sorted_p = p[order]
  adjusted = np.empty(m, dtype='float64')
  running = 0.0
  for i in range(m):
    value = min(1.0, float(m - i) * float(sorted_p[i]))
    if value > running:
      running = value
    adjusted[i] = running
  out = np.empty(m, dtype='float64')
  out[order] = adjusted
  return out


def _accept_auc_paired(p_adjusted, paired_delta, alpha, min_delta):
  """§3.4.3 的接受规则：p_holm < alpha 且 Δbar >= min_delta。"""
  return bool(p_adjusted < alpha and paired_delta >= min_delta)


def _fit_eval_paired(X, y, feature_idx, splits, lr_kwargs=None):
  """在同一组折上拟合并返回逐折 AUC 向量（§3.4.3）。

  参数:
    X: 全部候选特征的 2D 数值矩阵（n × p）。
    y: 目标数组（长度 n）。
    feature_idx: 本候选集合的列索引序列（在 X 中的位置）。
    splits: ``[(train_idx, test_idx), ...]``，同一次重复 K 折的全部折。
    lr_kwargs: 传给 ``LogisticRegression`` 的参数。

  返回:
    float ndarray，长度 = len(splits)，每个元素是该折的验证 AUC。
  """
  X = np.asarray(X)
  y = np.asarray(y)
  if lr_kwargs is None:
    lr_kwargs = {}
  idx = list(feature_idx)
  if not idx:
    raise ValueError('_fit_eval_paired 至少需要一个特征列')
  aucs = np.empty(len(splits), dtype='float64')
  for k, (train_index, test_index) in enumerate(splits):
    train_index = np.asarray(train_index)
    test_index = np.asarray(test_index)
    X_train = X[train_index][:, idx]
    X_valid = X[test_index][:, idx]
    y_train = y[train_index]
    y_valid = y[test_index]
    if len(np.unique(y_valid)) < 2:
      raise ValueError(
        f'第 {k + 1} 折的验证集只有一个类别，无法计算 AUC；'
        '请减小 cv、增大样本或调整 splitter')
    lr = LogisticRegression(**lr_kwargs)
    lr.fit(X_train, y_train)
    pred = lr.predict_proba(X_valid)[:, 1]
    try:
      aucs[k] = roc_auc_score(y_valid, pred)
    except ValueError as exc:  # pragma: no cover - 上面的单类检查已兜底
      raise ValueError(
        f'第 {k + 1} 折的 AUC 无法计算（需要每折两类）') from exc
  return aucs


def _make_seed_sequence(random_state, n_repeats):
  """生成确定性的 repeat 种子（不使用全局 RNG）。"""
  if random_state is None:
    ss = np.random.SeedSequence()
  else:
    ss = np.random.SeedSequence(int(random_state))
  state = ss.generate_state(int(n_repeats), dtype=np.uint32)
  return [int(x) for x in state]


def _materialize_custom_splits(cv, X, y):
  """把自定义 splitter / generator / split 列表物化成一次性的 split 列表。"""
  obj = cv
  if obj is None:
    obj = check_cv(None, y=y, classifier=True)
  elif callable(obj) and not hasattr(obj, 'split'):
    obj = obj()
  if hasattr(obj, 'split'):
    iterator = obj.split(X, y)
  else:
    iterator = obj
  splits = []
  try:
    for item in iterator:
      train_index, test_index = item
      splits.append((np.asarray(train_index, dtype=int),
                     np.asarray(test_index, dtype=int)))
  except (TypeError, ValueError) as exc:
    raise ValueError(
      '自定义 cv 必须产生 (train_index, test_index) 迭代对，'
      f'或带 split 的 splitter；收到 {cv!r}') from exc
  if not splits:
    raise ValueError('自定义 cv 没有产生任何折；请检查 splitter')
  if len(splits) < 2:
    raise ValueError('自定义 cv 至少需要 2 折（配对 t 检验的 df 才 > 0）')
  for k, (train_index, test_index) in enumerate(splits):
    if len(test_index) == 0 or len(train_index) == 0:
      raise ValueError(f'自定义 cv 第 {k + 1} 折的 train/test 为空')
    if len(np.unique(y[test_index])) < 2 or len(np.unique(y[train_index])) < 2:
      raise ValueError(
        f'自定义 cv 第 {k + 1} 折只有 1 个类别，无法计算 AUC；'
        '请调整 splitter 或样本')
  return splits


def _make_stepwise_splits(y, cv, n_repeats, random_state, X):
  """为 auc_paired 构造并复用一组折划分。

  整数 cv：R 次重复的 StratifiedKFold(shuffle=True)，每次使用由
  random_state 派生、互不相同的随机种子；自定义 splitter：只消费一次，
  n_repeats>1 时告警并忽略。
  """
  y_arr = np.asarray(y)
  n = len(y_arr)
  if _is_integer(cv):
    cv_int = int(cv)
    seeds = _make_seed_sequence(random_state, n_repeats)
    splits = []
    for seed in seeds:
      skf = StratifiedKFold(
        n_splits=cv_int, shuffle=True, random_state=seed)
      for train_index, test_index in skf.split(np.zeros((n, 1)), y_arr):
        splits.append((np.asarray(train_index), np.asarray(test_index)))
    return splits

  if n_repeats != 1:
    warnings.warn(
      '自定义 cv/splitter 只能消费一次；n_repeats 被忽略（按 1 次处理）',
      UserWarning, stacklevel=3)
  splits = _materialize_custom_splits(cv, X, y_arr)
  return splits


class _PairedAucEvaluator(object):
  """预构造 X 的按特征集合缓存的逐折 AUC 评估器。"""

  def __init__(self, X, y, splits, feature_index, lr_kwargs):
    self.X = X
    self.y = y
    self.splits = splits
    self.feature_index = feature_index
    self.lr_kwargs = lr_kwargs
    self.cache = {}
    self.n_folds = len(splits)
    self.total_fits = 0

  def evaluate(self, features):
    """返回 (fold_aucs, 本次实际新增的 LogisticRegression 拟合数)。"""
    key = tuple(sorted(features))
    if not key:
      return np.full(self.n_folds, 0.5, dtype='float64'), 0
    if key in self.cache:
      return self.cache[key], 0
    idx = [self.feature_index[f] for f in key]
    aucs = _fit_eval_paired(self.X, self.y, idx, self.splits, self.lr_kwargs)
    self.cache[key] = aucs
    self.total_fits += self.n_folds
    return aucs, self.n_folds


def _generate_state_candidates(state, direction, x_list, max_num_features):
  """由当前集合生成一步邻居；返回 [(frozenset, action), ...]（确定性顺序）。"""
  out = []
  if direction in ('forward', 'bidirectional') and \
      len(state) < max_num_features:
    for feature in x_list:
      if feature not in state:
        out.append((frozenset(state | {feature}), 'add'))
  if direction in ('backward', 'bidirectional') and len(state) > 1:
    for feature in sorted(state):
      out.append((frozenset(state - {feature}), 'remove'))
  return out


def _trace_row(step, candidate, action, stat, alpha, min_delta, accepted,
               reason, n_fits):
  """按 §3.4.5 的固定 schema 组装一行 trace。"""
  return {
    'step': int(step),
    'candidate': tuple(sorted(candidate)),
    'action': action,
    'n_features': int(len(candidate)),
    'mean_auc': float(stat['mean_auc']),
    'se_auc': float(stat['se_auc']),
    'paired_delta': float(stat['paired_delta']),
    'paired_se': float(stat['paired_se']),
    't_stat': float(stat['t_stat']),
    'p_value': float(stat['p_value']),
    'p_adjusted': float(stat['p_adjusted']),
    'alpha': float(alpha),
    'min_delta': float(min_delta),
    'accepted': bool(accepted),
    'reason': str(reason),
    'n_fits': int(n_fits),
  }


def _trace_init_row(candidate, aucs, alpha, min_delta, n_fits):
  stat = {
    'mean_auc': float(np.mean(aucs)),
    'se_auc': float(np.std(aucs, ddof=1) / math.sqrt(len(aucs))),
    'paired_delta': 0.0,
    'paired_se': 0.0,
    't_stat': 0.0,
    'p_value': 1.0,
    'p_adjusted': 1.0,
  }
  return _trace_row(0, candidate, 'init', stat, alpha, min_delta, True,
                    'improved', n_fits)


def _candidate_reason(n_features, stat, p_adjusted, alpha, min_delta,
                      accepted):
  if accepted:
    return 'improved'
  if stat['paired_delta'] < min_delta:
    return 'below_min_delta'
  if p_adjusted >= alpha:
    return 'not_significant'
  return 'non_improving'


def _stepwise_auc_paired_greedy(df, y, x_list, cv, max_num_features,
                                initial_list, direction, objective,
                                n_repeats, alpha, min_delta, search,
                                beam_width, max_steps, random_state,
                                return_trace, lr_kwargs, X_all, all_names):
  """auc_paired 的贪心逐步流程（§3.4.3）。"""
  del objective, search, beam_width
  feature_index = {name: i for i, name in enumerate(all_names)}
  y_arr = df[y].to_numpy()
  splits = _make_stepwise_splits(y_arr, cv, n_repeats, random_state, X_all)
  evaluator = _PairedAucEvaluator(X_all, y_arr, splits, feature_index,
                                  lr_kwargs)

  if direction == 'backward' and initial_list is None:
    state = frozenset(x_list)
  else:
    state = frozenset(initial_list or [])
  if len(state) > max_num_features:
    raise ValueError(
      f'初始/backward 起点有 {len(state)} 个特征，超过 max_num_features='
      f'{max_num_features}；请给 initial_features、增大 max_num_features '
      '或改用 forward')

  base_aucs, base_fits = evaluator.evaluate(state)
  rows = []
  if return_trace:
    rows.append(_trace_init_row(state, base_aucs, alpha, min_delta, base_fits))

  for step in range(1, int(max_steps) + 1):
    candidates = _generate_state_candidates(
      state, direction, x_list, max_num_features)
    if not candidates:
      break
    stats = []
    n_fits_list = []
    for cand, _action in candidates:
      aucs, nf = evaluator.evaluate(cand)
      st = _paired_auc_stats(aucs, base_aucs)
      stats.append(st)
      n_fits_list.append(nf)
    p_adj = _holm_adjust([s['p_value'] for s in stats])
    # 以 (Vbar, -|S|, tuple(sorted(S))) 升序；第一个即最佳候选
    best_idx = sorted(
      range(len(candidates)),
      key=lambda i: (-stats[i]['mean_auc'], len(candidates[i][0]),
                     tuple(sorted(candidates[i][0]))))[0]
    best_accept = _accept_auc_paired(
      p_adj[best_idx], stats[best_idx]['paired_delta'], alpha, min_delta)
    if return_trace:
      for i, (cand, action) in enumerate(candidates):
        accepted = bool(i == best_idx and best_accept)
        reason = _candidate_reason(
          len(cand), stats[i], p_adj[i], alpha, min_delta, accepted)
        rows.append(_trace_row(
          step, cand, action, {**stats[i], 'p_adjusted': float(p_adj[i])},
          alpha, min_delta, accepted, reason, n_fits_list[i]))
    if not best_accept:
      break
    state = candidates[best_idx][0]
    base_aucs = evaluator.cache[tuple(sorted(state))]
    base_fits = n_fits_list[best_idx]

  best_metrics = float(np.mean(base_aucs))
  selected = list(sorted(state))
  if return_trace:
    trace = pd.DataFrame(rows, columns=_STEPWISE_TRACE_COLUMNS)
    return best_metrics, selected, trace
  return best_metrics, selected


def _stepwise_auc_paired_beam(df, y, x_list, cv, max_num_features,
                              initial_list, direction, objective,
                              n_repeats, alpha, min_delta, search,
                              beam_width, max_steps, random_state,
                              return_trace, lr_kwargs, X_all, all_names):
  """auc_paired 的 beam search（§3.4.4；beam_width>1）。"""
  del objective, search
  feature_index = {name: i for i, name in enumerate(all_names)}
  y_arr = df[y].to_numpy()
  splits = _make_stepwise_splits(y_arr, cv, n_repeats, random_state, X_all)
  evaluator = _PairedAucEvaluator(X_all, y_arr, splits, feature_index,
                                  lr_kwargs)

  if direction == 'backward' and initial_list is None:
    start = frozenset(x_list)
  else:
    start = frozenset(initial_list or [])
  if len(start) > max_num_features:
    raise ValueError(
      f'初始/backward 起点有 {len(start)} 个特征，超过 max_num_features='
      f'{max_num_features}；请给 initial_features、增大 max_num_features '
      '或改用 forward')

  base_aucs, base_fits = evaluator.evaluate(start)
  beam = [{'features': start, 'aucs': base_aucs}]
  seen = {start}
  rows = []
  if return_trace:
    rows.append(_trace_init_row(start, base_aucs, alpha, min_delta, base_fits))

  for step in range(1, int(max_steps) + 1):
    children = {}
    for parent in beam:
      for cand, action in _generate_state_candidates(
          parent['features'], direction, x_list, max_num_features):
        if cand in seen:
          continue
        key = tuple(sorted(cand))
        if key not in children:
          children[key] = {'features': cand, 'actions': [],
                           'parents': []}
        children[key]['actions'].append((action, parent))
        children[key]['parents'].append(parent)
    if not children:
      break

    child_list = []
    for key in sorted(children):
      child = children[key]
      aucs, nf = evaluator.evaluate(child['features'])
      # 每个候选可能被多个父状态生成：选「配对 p 最小」的父边作为证据。
      best_edge = None
      for action, parent in child['actions']:
        st = _paired_auc_stats(aucs, parent['aucs'])
        if best_edge is None or (
            st['p_value'], -st['paired_delta']) < (
            best_edge[0]['p_value'], -best_edge[0]['paired_delta']):
          best_edge = (st, action, parent)
      child_list.append({
        'key': key, 'features': child['features'],
        'aucs': aucs, 'stat': best_edge[0], 'action': best_edge[1],
        'n_fits': nf,
      })
    p_adj = _holm_adjust([c['stat']['p_value'] for c in child_list])
    for i, child in enumerate(child_list):
      child['p_adjusted'] = float(p_adj[i])
      child['accept'] = _accept_auc_paired(
        p_adj[i], child['stat']['paired_delta'], alpha, min_delta)
    sorted_children = sorted(
      child_list,
      key=lambda c: (-c['stat']['mean_auc'], len(c['features']), c['key']))
    kept = [c for c in sorted_children if c['accept']][:int(beam_width)]

    if return_trace:
      kept_keys = {c['key'] for c in kept}
      for child in sorted_children:
        accepted = child['key'] in kept_keys
        reason = _candidate_reason(
          len(child['features']), child['stat'], child['p_adjusted'],
          alpha, min_delta, accepted)
        rows.append(_trace_row(
          step, child['features'], child['action'],
          {**child['stat'], 'p_adjusted': child['p_adjusted']},
          alpha, min_delta, accepted, reason, child['n_fits']))

    seen.update(c['features'] for c in child_list)
    if not kept:
      break
    beam = [{'features': c['features'], 'aucs': c['aucs']} for c in kept]
    if step >= int(max_steps):
      break

  best = sorted(
    beam,
    key=lambda s: (-float(np.mean(s['aucs'])), len(s['features']),
                   tuple(sorted(s['features']))))[0]
  best_metrics = float(np.mean(best['aucs']))
  selected = list(sorted(best['features']))
  if return_trace:
    trace = pd.DataFrame(rows, columns=_STEPWISE_TRACE_COLUMNS)
    return best_metrics, selected, trace
  return best_metrics, selected


_beam_search = _stepwise_auc_paired_beam


def _stepwise_legacy(df, y, x_list, cv, max_num_features, initial_list,
                     direction, return_trace, lr_kwargs, alpha=0.05,
                     min_delta=0.001):
  """0.3.1 的 stepwise_lr 原算法（逐位保留；仅加可选 trace 记录）。"""
  feature_pool = list(x_list)
  if initial_list is None:
    selected_features = []
  else:
    selected_features = list(initial_list)
  best_metrics = None

  # 仅用于 trace 的 n_fits 审计；custom splitter 取不到折数时填 0。
  legacy_folds = 0
  if return_trace:
    try:
      legacy_folds = int(
        check_cv(cv, y=df[y], classifier=True).get_n_splits())
    except Exception:  # pragma: no cover - 自定义 generator 没有 get_n_splits
      legacy_folds = 0

  def get_features_perf(feature_list):
    lr_cv = LogisticRegressionCV(cv=cv, **lr_kwargs)
    auc = lr_cv.fit_and_eval(df[feature_list].to_numpy(), df[y])
    return auc

  rows = []
  # B-3：纯 backward 以"当前集合"的指标为基线 —— 未指定 initial_features 时
  # 从全量特征集起步（经典后向消除），只有严格改进才接受剔除。
  if direction == 'backward' and len(selected_features) > 0:
    best_metrics = get_features_perf(selected_features)
    if return_trace:
      rows.append(_legacy_trace_row(0, selected_features, 'init', best_metrics,
                       True, 'improved', alpha, min_delta, legacy_folds))
  elif direction == 'backward' and len(feature_pool) > 0:
    selected_features = list(x_list)
    best_metrics = get_features_perf(selected_features)
    if return_trace:
      rows.append(_legacy_trace_row(0, selected_features, 'init', best_metrics,
                       True, 'improved', alpha, min_delta, legacy_folds))
    feature_pool = [f for f in x_list if f not in selected_features]

  step = 0
  while True:
    perf_records = {}
    action_records = {}
    improved = False
    step += 1

    # ---- 候选生成：direction 只控制候选集合 ----
    if direction in ['forward', 'bidirectional']:
      for feature in feature_pool:
        train_features = selected_features + [feature]
        perf_records[tuple(train_features)] = get_features_perf(train_features)
        action_records[tuple(train_features)] = 'add'

    if direction in ['backward', 'bidirectional']:
      if len(selected_features) > 1:
        for feature in selected_features:
          train_features = selected_features.copy()
          train_features.remove(feature)
          perf_records[tuple(train_features)] = get_features_perf(
            train_features)
          action_records[tuple(train_features)] = 'remove'

    # ---- 择优更新：与 direction 无关（B-3 修复前该块被误放在
    # backward/bidirectional 分支内，导致单向搜索永不更新） ----
    for key, value in perf_records.items():
      accepted = bool(
        best_metrics is None or (best_metrics < value and
                                 len(key) <= max_num_features))
      if accepted:
        selected_features = list(key)
        best_metrics = value
        improved = True
        feature_pool = [f for f in x_list if f not in selected_features]
      if return_trace:
        if accepted:
          reason = 'improved'
        elif len(key) > max_num_features:
          reason = 'at_max_features'
        else:
          reason = 'non_improving'
        rows.append(_legacy_trace_row(
          step, key, action_records.get(tuple(key), 'add'), value,
          accepted, reason, alpha, min_delta, legacy_folds))

    if improved:
      logging.info(f'Step {step}:\nSelected features: {selected_features}\n'
                   f'Performance: auc={best_metrics}')
    else:
      logging.info('No improve. Exit.')
      break

  if return_trace:
    trace = pd.DataFrame(rows, columns=_STEPWISE_TRACE_COLUMNS)
    return best_metrics, selected_features, trace
  return best_metrics, selected_features


def _legacy_trace_row(step, candidate, action, metric, accepted, reason,
                      alpha=0.05, min_delta=0.001, n_fits=0):
  """legacy 路径的 trace 行：mean_auc 列存旧 f 值（无配对统计量，填 NaN）。"""
  return {
    'step': int(step),
    'candidate': tuple(candidate),
    'action': action,
    'n_features': int(len(candidate)),
    'mean_auc': float(metric),
    'se_auc': float('nan'),
    'paired_delta': float('nan'),
    'paired_se': float('nan'),
    't_stat': float('nan'),
    'p_value': float('nan'),
    'p_adjusted': float('nan'),
    'alpha': float(alpha),
    'min_delta': float(min_delta),
    'accepted': bool(accepted),
    'reason': str(reason),
    'n_fits': int(n_fits),
  }


def stepwise_lr(df: pd.DataFrame,
                y: str,
                x: Union[str, List[str]],
                cv: int = 3,
                max_num_features: int = 30,
                initial_features: Union[str, List[str]] = None,
                direction: str = 'bidirectional',
                objective: str = 'legacy',
                n_repeats: int = 1,
                alpha: float = 0.05,
                min_delta: float = 0.001,
                search: str = 'greedy',
                beam_width: int = 1,
                max_steps: int = 100,
                random_state: Optional[int] = 0,
                return_trace: bool = False,
                **lr_kwargs):
  """双向逐步逻辑回归特征选择（W3 Phase 4：legacy 兼容 + auc_paired + beam）。

  默认 ``objective='legacy'`` 与 0.3.1 完全一致：返回二元组
  ``(best_metrics, selected_features)``；``best_metrics`` 仍是旧目标
  ``min(train_auc, valid_auc) - |train_auc - valid_auc|``（单次 cv 的折内
  train AUC 与 valid AUC）。**只有**显式传 ``objective='auc_paired'`` 时：

  * 用重复分层 K 折（整数 cv）在每折拟合并计算 AUC；同一组折的配对
    单侧 t 检验（Holm 校正，``alpha``）与 ``min_delta`` 绝对地板决定是否
    接受候选；
  * ``best_metrics`` 是选中集合的 **Vbar（交叉验证平均 AUC）**，类型 float；
    没有任何特征通过时返回 ``(0.5, [])``；
  * ``n_repeats`` 仅在整数 cv 下生效（默认 1；建议从 K=5,R=2 开始用）；
    自定义 splitter/generator 只消费一次，``n_repeats>1`` 时告警并忽略；
  * ``search='beam'`` 时按 ``beam_width`` 做宽度受限的逐层搜索（宽度 1
    与贪心等价，直接复用贪心轨迹）；beam 与 ``n_repeats/alpha/min_delta``
    联动；
  * ``max_steps`` 是 auc_paired 的步数上限（legacy 路径保持原行为，不设上限）；
  * ``return_trace=True`` 时返回三元组
    ``(best_metrics, selected_features, trace_df)``；trace 列见
    ``_STEPWISE_TRACE_COLUMNS``（与 §3.4.5 一致）。候选列是排序后的特征
    名 tuple。legacy 路径的 ``mean_auc`` 列存旧 f 值，配对统计列为 NaN；
  * ``random_state`` 只控制整数 cv 的重复分层 K 折种子（默认 0；None 时
    不可复现，但不使用全局 RNG）。

  参数:
    df: 包含特征列和目标列的数据框。**必须包含 y 对应的列**。
    y: 目标变量列名（字符串），df 中必须存在该列
    x: 候选特征列名列表（也可传单个 str）
    cv: 交叉验证折数，默认 3。也可传入自定义 CV splitter（如 generator）；
      整数 cv 在 auc_paired 下走重复 StratifiedKFold(shuffle=True)
    max_num_features: 最大入选特征数量，默认 30（auc_paired 下的硬上限）
    initial_features: 初始特征列表（强制入选），默认 None
    direction: 搜索方向，可选 ``'forward'``、``'backward'``、``'bidirectional'``，
      默认 ``'bidirectional'``。方向只控制每轮**生成哪些候选**：

      - ``'forward'``: 候选 = 当前集合加入一个池内特征（从空集/initial 起步）
      - ``'backward'``: 候选 = 当前集合剔除一个特征；未指定 ``initial_features``
        时从**全量特征集**起步（经典后向消除），并以当前集合的指标为基线，
        只有严格改进才接受剔除（W2/B-3）
      - ``'bidirectional'``: 候选 = 加入 + 剔除（行为与历史版本一致）

      择优更新逻辑对三种方向一致生效（B-3 修复：旧实现把择优块误放在
      backward/bidirectional 分支内，forward/backward 单向搜索永远返回空）。
    objective: ``'legacy'``（默认，0.3.1 行为）或 ``'auc_paired'``（新目标）
    n_repeats: auc_paired 的重复 CV 次数（整数 cv 才生效），默认 1
    alpha: auc_paired 的 Holm 校正后显著性阈值，默认 0.05
    min_delta: auc_paired 的绝对 AUC 改进地板（Δbar >= min_delta），默认 0.001
    search: ``'greedy'``（默认）或 ``'beam'``；legacy 目标只走原贪心
    beam_width: beam 宽度，默认 1；宽度 1 与贪心等价
    max_steps: auc_paired 的最大步数，默认 100
    random_state: 重复 CV 的随机种子，默认 0
    return_trace: 是否返回 trace DataFrame，默认 False（返回二元组）
    **lr_kwargs: 传递给 ``sklearn.linear_model.LogisticRegression`` 的参数

  返回:
    ``return_trace=False``: ``Tuple[float, List[str]]``
      - ``best_metrics`` (float): legacy 为目标 f；auc_paired 为 Vbar
      - ``selected_features`` (List[str]): 被选中的特征列名列表
    ``return_trace=True``: ``Tuple[float, List[str], pd.DataFrame]``

  示例:
    >>> from syriskmodels.models import stepwise_lr
    >>> from syriskmodels.scorecard import woebin_ply
    >>> train_woe = woebin_ply(train_df[features], bins, value='woe')
    >>> train_woe['target'] = train_df['target']  # 必须包含 target 列
    >>> best_auc, selected = stepwise_lr(
    ...     train_woe, y='target',
    ...     x=[f + '_woe' for f in features], cv=3)
  """
  assert direction in ('forward', 'backward', 'bidirectional'), \
    f'direction参数为 forward, backward, bidirectional 三者之一，输入{direction}不合法'

  _validate_stepwise_new_params(
    objective, n_repeats, alpha, min_delta, search, beam_width, max_steps,
    random_state, return_trace)
  if not _is_integer(max_num_features) or max_num_features < 1:
    raise ValueError(
      f'max_num_features 必须是 >=1 的整数，收到 {max_num_features!r}')

  x_list = _normalize_feature_arg(x) or []
  initial_list = _normalize_feature_arg(initial_features)
  X_all, all_names = _validate_stepwise_data(
    df, y, x_list, initial_list, cv)

  if objective == 'legacy':
    return _stepwise_legacy(
      df, y, x_list, cv, max_num_features, initial_list, direction,
      return_trace, lr_kwargs, alpha, min_delta)

  if search == 'beam' and int(beam_width) > 1:
    return _stepwise_auc_paired_beam(
      df, y, x_list, cv, max_num_features, initial_list, direction,
      objective, n_repeats, alpha, min_delta, search, beam_width,
      max_steps, random_state, return_trace, lr_kwargs, X_all, all_names)
  # 贪心路径（也用于 search='beam', beam_width=1 → 严格等价）
  return _stepwise_auc_paired_greedy(
    df, y, x_list, cv, max_num_features, initial_list, direction,
    objective, n_repeats, alpha, min_delta, search, beam_width,
    max_steps, random_state, return_trace, lr_kwargs, X_all, all_names)
