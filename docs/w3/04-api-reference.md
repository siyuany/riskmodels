# 公开 API 参考（W3 相关）

本页列 W3 新增/变更的公开 API 的**签名、返回值与最小示例**。签名块由
`test/test_docs_consistency.py` 与 `inspect.signature` 自动比对（≥6 个，实际覆盖
十余个）。更完整的参数说明见 [使用说明](03-usage-guide.md) 与 docstring。

约定：`...` 表示省略了本文不复述的已有参数（以签名块为准）；所有相对链接以本文档
所在目录为基准。

## 0. 导入路径速查

```python
# 顶层（syriskmodels.__all__）
from syriskmodels import (
    woebin, woebin_ply, woebin_psi, make_scorecard, stepwise_lr,
    stability, StabilityConfig, compute_stability, ScorecardConfig,
)

# 新能力的常用入口
from syriskmodels.scorecard import (WOESpec, ValidSpec, compute_woe_iv, WOEResult,
                                  woebin_valid_report)
from syriskmodels.scorecard.core import REPORT_COLUMNS, VALID_REPORT_STATUSES
from syriskmodels.models import stepwise_lr
from syriskmodels.stability import (
    Period, StabilityConfig, StabilityReport, compute_stability,
    slice_periods, write_monitor_report,
)
from syriskmodels.contrib import (
    ScorecardConfig, ScorecardConfigError, NoVariableSelectedError,
    NoSampleError, ScorecardArtifacts, SplitResult, run_pipeline,
    write_excel, write_woe_plots,
    ScorecardArtifact, ScorecardArtifactError, ArtifactFormatError,
    ArtifactVersionError, ArtifactScoringError, MissingFeatureError,
    UnseenCategoryError, save_artifacts, load_artifacts, score_new,
    SCHEMA_VERSION,
)
from syriskmodels.contrib.build_scorecard import build_scorecard
from syriskmodels.rule import prune_rules, rule_optimize
from syriskmodels.rule_learning import (
    Condition, Rule, RuleSet, candidate_conditions,
    IREPLearner, RIPPERLearner, foil_gain, RiskRuleMiner,
)
from syriskmodels.rule_learning.stats import (
    fisher_one_sided, bh_fdr, wilson_interval,
)
```

说明：`ScorecardConfigError` / `NoVariableSelectedError` / `NoSampleError` /
`ScorecardArtifacts` / `SplitResult` / `run_pipeline` / `write_excel` /
`write_woe_plots` 由 `syriskmodels.contrib` 导出（`syriskmodels` 顶层只导出了
`ScorecardConfig`）。`WOESpec` / `compute_woe_iv` / `WOEResult` 在
`syriskmodels.scorecard`（顶层 `syriskmodels` 不导出）。模型交付 API
（`save_artifacts` / `load_artifacts` / `score_new` / `ScorecardArtifact` 及异常）也在
`syriskmodels.contrib`；`SCHEMA_VERSION == 1`。

## 1. 分箱 API

### `woebin`

```python
(dt: pandas.DataFrame, y: Union[str, List[str]], x: Union[str, List[str], NoneType] = None, var_skip: Union[str, List[str], NoneType] = None, breaks_list: Optional[Dict[str, List]] = None, special_values: Union[List, Dict[str, List], NoneType] = None, positive: Union[int, float] = 1, no_cores: Optional[int] = 1, methods: Optional[List[Union[str, type]]] = None, max_cate_num: int = 50, replace_blank: Union[float, int] = nan, parallel_timeout: Optional[float] = None, woe_spec: Union[dict, syriskmodels.scorecard.core.valid.WOESpec, NoneType] = None, valid: Optional[Any] = None, valid_spec: Union[dict, syriskmodels.scorecard.core.valid.ValidSpec, NoneType] = None, **kwargs) -> Dict[str, Union[pandas.DataFrame, str]]
```

返回 `Dict[str, DataFrame | str]`：每个变量一张分箱表（13 列：
`variable, bin, count, count_distr, good, bad, badprob, lift, woe, bin_iv,
total_iv, breaks, is_special_values`）；常量变量是 `'CONST'`，类别过多是
`'TOO_MANY_VALUES'`。W3 新增参数：`woe_spec`、`valid`、`valid_spec`（见
[使用说明 §1](03-usage-guide.md#1-woe-平滑woe_spec)、[§2](03-usage-guide.md#2-验证集感知分箱与稳定性约束valid--valid_spec)）。

`bins[var].attrs` 在 `woe_spec` 非 none 时含 `woe_spec`（生效的 dict）与
`search_iv`（`'pseudo_count'` / `'legacy'`）。`valid` 相关诊断不写进 bins 的列
（列集合/返回结构不变），在 `bins` 的 `attrs` 或 `woebin_valid_report` 中：
`attrs['valid_report']` 为 `list[dict]`（每窗一条），`attrs['valid_spec']` 为
原生 dict（可用 `ValidSpec.parse` 读回），`attrs['psi_soft_effective']` 为该变量
实际生效的 PSI soft 阈值（`psi_threshold='auto'` 时为 bootstrap 校准值）。

示例见 [02-quickstart.md](02-quickstart.md) 与示例脚本。

### `woebin_ply`

```python
(dt: pandas.DataFrame, bins: Dict[str, Union[pandas.DataFrame, str]], no_cores: int = 1, replace_blank: bool = False, value: str = 'woe', parallel_timeout: Optional[float] = None) -> pandas.DataFrame
```

`value ∈ {'woe','index','bin'}`；输出列名 `变量名_woe` / `_index` / `_bin`。
`woebin_ply` 的列顺序跟随输入 `dt` 的列顺序（B-15 后稳定）。

### `woebin_psi`

```python
(df_base: pandas.DataFrame, df_cmp: pandas.DataFrame, bins: Dict[str, Union[pandas.DataFrame, str]]) -> pandas.DataFrame
```

返回 5 列 `variable, bin, base_distr, cmp_distr, psi`；行按变量名 `sorted`。
W3：单侧缺失分箱已修（按 0 补齐后计算，发 `UserWarning`）。

### `make_scorecard`

```python
(sc_bins: Dict[str, Union[pandas.DataFrame, str]], coef: Dict[str, float], *, base_points: int = 600, base_odds: int = 50, pdo: int = 20) -> pandas.DataFrame
```

### `WOESpec`

```python
(method: 'str' = 'none', strength: 'float' = 1.0, cap: 'Optional[float]' = None, in_search: 'Optional[bool]' = None, min_bin_count: 'int' = 0, drop_empty_bins: 'bool' = False) -> None
```

frozen dataclass；校验失败抛 `ValueError`（不是 `ScorecardConfigError`）。
`in_search=None` 时 auto 规则 = `method != 'none'`。字段说明见
[使用说明 §1](03-usage-guide.md#1-woe-平滑woe_spec)。

### `compute_woe_iv`

```python
(good, bad, epsilon: float = 0.5, method: str = 'none', strength: float = 1.0, cap: Optional[float] = None) -> syriskmodels.scorecard.core.woe.WOEResult
```

返回 `WOEResult(good_dist, bad_dist, woe, bin_iv, total_iv)`（NamedTuple，可 5 元解包）。
`method='none'` 与 0.3.1 逐位一致；`pseudo_count` 见 [使用说明 §1](03-usage-guide.md#1-woe-平滑woe_spec)。


### `ValidSpec`

```python
(enabled: 'bool' = True, gate_criterion: 'str' = 'joint_gate', psi_mode: 'str' = 'post_merge', psi_soft: 'float' = 0.1, psi_hard: 'float' = 0.25, psi_threshold: 'str' = 'fixed', psi_include_special: 'bool' = False, psi_lambda: 'float' = 1.0, iv_ratio_min: 'float' = 0.5, trend_min: 'float' = 0.8, min_bins: 'int' = 2, max_valid_checks: 'int' = 2, valid_min_rows: 'int' = 500, valid_role: 'str' = 'validation', unstable_policy: 'str' = 'flag', include_special: 'bool' = False, bootstrap: 'int' = 0, crossfit: 'int' = 0) -> None
```

frozen dataclass（18 个字段）。`ValidSpec.parse(value)`：`None`→默认值、`dict`→构造、
已有实例原样返回；未知字段/非法值 → `ValueError`。`valid=None` 时只校验不生效；
`psi_mode` 默认 `'post_merge'`（`'none'` 时只出报告、不做 gate / 不合并）。
字段含义见 [使用说明 §2](03-usage-guide.md#2-验证集感知分箱与稳定性约束valid--valid_spec)。

### `woebin_valid_report`

```python
(dt_train, dt_valid, bins, target=None, spec=None)
```

返回按 `variable, window` 排序的 DataFrame，列 = `REPORT_COLUMNS`（23 列，见
[使用说明 §2](03-usage-guide.md#2-验证集感知分箱与稳定性约束valid--valid_spec)）。
`report.attrs['spec']` 为规范化 `ValidSpec`；状态枚举 `VALID_REPORT_STATUSES =
('OK','COARSENED','UNSTABLE','NO_VALID','SKIPPED')`（从 `syriskmodels.scorecard.core`
导入；`woebin_valid_report` 由 `syriskmodels.scorecard` 导出）。

## 2. 建模 API

### `stepwise_lr`

```python
(df: pandas.DataFrame, y: str, x: Union[str, List[str]], cv: int = 3, max_num_features: int = 30, initial_features: Union[str, List[str]] = None, direction: str = 'bidirectional', objective: str = 'legacy', n_repeats: int = 1, alpha: float = 0.05, min_delta: float = 0.001, search: str = 'greedy', beam_width: int = 1, max_steps: int = 100, random_state: Optional[int] = 0, return_trace: bool = False, **lr_kwargs)
```

- `return_trace=False` → `(best_metrics: float, selected_features: list[str])`。
  `best_metrics`：legacy 是旧 f；`objective='auc_paired'` 是 **Vbar（CV 平均 AUC）**。
- `return_trace=True` → `(best_metrics, selected_features, trace: DataFrame)`；
  16 列固定：`step, candidate, action, n_features, mean_auc, se_auc, paired_delta,
  paired_se, t_stat, p_value, p_adjusted, alpha, min_delta, accepted, reason, n_fits`。
- 默认 `objective='legacy'` 与 0.3.1 逐位一致。`auc_paired` 的接受规则/失败路径见
  [使用说明 §4](03-usage-guide.md#4-stepwise_lrauc_paired-与-beam)。

### `model_perf` / `model_eval`（AUC 方向口径）

`model_perf(y_true, y_pred) -> dict` 返回 `{'auc', 'ks'}`；`model_eval(df, target,
pred) -> pd.Series` 返回 `bad_rate`、`auc`、`ks`。`auc` 是按 `pred` 传入方向
计算的**原始 ROC AUC**（同 `sklearn.metrics.roc_auc_score`）：`<0.5` 时返回原值
并发出 `UserWarning` 提示检查方向，**不**翻成 `1-AUC`；`ks` 统计不变。全好/全坏
或没有有效样本时 `auc`/`ks` 为 NaN。`build_scorecard` 的 `perf` 与
`compute_stability` 的期度 AUC 复用同一 `model_perf` 口径。

## 3. 稳定性 API

### `StabilityConfig`

```python
(time_col: 'str', periods: "'tuple[Period, ...] | None'" = None, freq: "'str | None'" = None, n_periods: "'int | None'" = None, base: 'str' = 'first', psi_warn: 'float' = 0.1, psi_alert: 'float' = 0.25, min_period_size: 'int' = 200, monitor_variables: 'bool' = True, score_col: 'str' = 'score', target_col: 'str' = 'target') -> None
```

`periods` / `freq` / `n_periods` 必须三选一（否则 `StabilityConfigError`）。
字段/默认值见 [使用说明 §3](03-usage-guide.md#3-稳定性监控stability)。

### `Period`

```python
(label: 'str', start: 'Any', end: 'Any') -> None
```

`Period(label, start, end)` 是 `[start, end)` 半开区间。

### `compute_stability`

```python
(df_scored, bins, cfg: 'StabilityConfig', *, base_df=None)
```

返回 [StabilityReport](#stabilityreport)。复用 `evaluate.model_perf`、
`evaluate.psi`、`woebin_psi`（不复制公式）。`base='train'` 需 `base_df`
（必须已打分，含 `score_col/target_col/time_col`）。

### `slice_periods`

```python
(df: 'pd.DataFrame', cfg: 'StabilityConfig') -> 'pd.DataFrame'
```

返回副本并加 `_period` 列；`attrs` 会带 `periods` / `period_bounds` /
`n_dropped_na_time`（时间 NaN 行不参与任何期）。

### `StabilityReport`

| 字段 | 类型 | 内容 |
| --- | --- | --- |
| `summary` | DataFrame | `period, n, bad_rate, auc, ks, auc_delta, ks_delta, psi_score, psi_var_max, level` |
| `psi_detail` | DataFrame | `period, variable, psi` |
| `alerts` | DataFrame | `period, metric, value, threshold, level` |
| `config` | StabilityConfig | 生效配置 |
| `n_dropped_na_time` | int | 时间 NaN 行数 |
| `periods` | DataFrame \| None | 时段↔样本量↔起止时间 |

方法：`to_json(path=None) -> Path`、`to_excel(path) -> Path`、`format_text() -> str`。

### `write_monitor_report`

```python
(report: 'StabilityReport', *, out_dir='dist', run_id=None, formats=('json',)) -> 'Path'
```

写到 `<out_dir>/stability/<run_id>/`（`run_id` 默认 `stability_<YYYYMMDDTHHMMSS>`），
返回目录 Path。`formats` 可含 `'json'` / `'xlsx'` / `'csv'`；默认只 `monitor.json`。
`out_dir` 默认 `'dist'`（已在 .gitignore）；测试/例子请把 `out_dir` 指到临时目录。

## 4. 评分卡管线与配置

### `ScorecardConfig`

```python
(features: 'tuple[str, ...]' = (), target: 'str' = '', train_filter: 'Callable[[pd.DataFrame], pd.Series] | None' = None, oot_filter: 'Callable[[pd.DataFrame], pd.Series] | None' = None, output_excel_file: 'str | None' = None, variable_iv_limit: 'float' = 0.02, sample_stat_group_fields: 'tuple[str, ...] | None' = None, alternative_target: 'tuple[str, ...] | None' = None, regression_p_limit: 'float' = 0.05, random_test_set: 'float' = 0.2, special_values: 'tuple | dict | None' = None, binning_methods: 'tuple[str, ...]' = ('quantile', 'tree'), binning_kwargs: 'Mapping[str, Any]' = <factory>, stepwise_kwargs: 'Mapping[str, Any]' = <factory>, cv: 'int | str | None' = None, base_points: 'int' = 600, base_odds: 'int' = 50, pdo: 'int' = 20, compare_model_fields: 'tuple[str, ...] | None' = None, random_state: 'int' = 0, risk_consistency_dataset: "Literal['valid', 'oot']" = 'valid', mutate_input: 'bool' = False, plot_dir: 'str | None' = 'pic', max_finetune_rounds: 'int | None' = None, stability: 'Any' = None, monitor_output_dir: 'str' = 'dist') -> None
```

frozen dataclass。字段分组、默认值、校验与行为见
[使用说明 §5](03-usage-guide.md#5-scorecardconfig-与-build_scorecard-管线)。

### `ScorecardConfigError` / `NoVariableSelectedError` / `NoSampleError`

- `ScorecardConfigError(AssertionError, ValueError)`。
- `NoVariableSelectedError(stage, n_before, n_after=0)`：属性 `stage`、`n_before`、
  `n_after`；是 `ScorecardConfigError` 子类。
- `NoSampleError(ScorecardConfigError)`：训练集或 OOT 为空。

### `run_pipeline`

```python
(df: 'pd.DataFrame', cfg: 'ScorecardConfig', *, consistency_fn=None, binning_fn=None) -> 'ScorecardArtifacts'
```

S1–S16 串联。`consistency_fn(consistency_df, sc_bins=..., target=...)` 默认
`var_select.risk_trends_consistency`；`binning_fn` 默认 `scorecard.woebin`。
阶段函数可直接单测（`check_data_contract`, `compute_sample_stats`, `split_samples`,
`fit_binning`, `filter_by_iv`, `select_by_trend_consistency`, `run_stepwise`,
`fine_tune_glm`, `compute_vif`, `build_scorecard_table`, `score_samples`,
`evaluate_performance`, `evaluate_psi`, `run_swap`, `evaluate_stability`）。

### `ScorecardArtifacts`

frozen dataclass，字段（按顺序）：

`config, features, split, sample_stats, bins, woe_df, iv_df, selected_variables,
steps_selected, model_result, coef, vif, scorecard, scored_sample, perf, gains,
psi, swap, stability, excel_path, plot_paths`

- `selected_variables` 是带 `_woe` 后缀的最终入模变量（如 `('f1_woe',)`）。
- `steps_selected` 是 `{'initial_filter','trend_consistency','stepwise','finetune'} ->
  tuple[str, ...]`。
- `gains` 键：`train` / `test`（仅 `random_test_set` 非 0）/ `oot`。
- `stability` 是 `StabilityReport | None`（默认 None）。
- `excel_path` 是 `Path | None`（`output_excel_file=None` 时 None）；
  `plot_paths` 是 `tuple[Path, ...]`（`plot_dir=None` 时空元组）。

### `SplitResult`

`train, valid, oot, flags, consistency`（+ 可选 `rand`，若 `random_test_set` 非 0）。
`flags` 是 `_train_test_flag_`（`01_train` / `02_test` / `03_oot`）。

### `build_scorecard`

```python
(sample_df, features, target, train_filter, oot_filter, output_excel_file, variable_iv_limit=0.02, sample_stat_group_fields=None, alternative_target=None, regression_p_limit=0.05, random_test_set=0.2, special_values=None, binning_methods=None, binning_kwargs=None, cv=None, base_points=600, base_odds=50, pdo=20, compare_model_fields=None, random_state=0, risk_consistency_dataset='valid', config=None)
```

- 旧 21 参数顺序/默认值不变；末尾追加 `config=None`。
- **返回 `ScorecardArtifacts`**（0.3.1 返回 None）。
- `config is not None` 时其余参数必须保持默认值（5 个必填传 None）。
- `config=None` 时按旧方式组装 `ScorecardConfig`（`binning_methods=None` →
  `('quantile','tree')`，`binning_kwargs=None` → `{}`）。

### `write_excel` / `write_woe_plots`

```python
(artifacts, path) -> 'Path'
(bins, selected_variables, plot_dir) -> 'tuple[Path, ...]'
```

`write_excel` 复刻 7 个 sheet（`样本统计`, `WOE分析`, `IV分析`, `模型表达`, `模型评估`,
`PSI分析`, `Swap分析`〔仅 compare_model_fields 非空〕）的旧布局。
`write_woe_plots(..., None)` 返回 `()`（跳过画图）。

### 模型交付 API：save_artifacts / load_artifacts / score_new / ScorecardArtifact

```python
(artifacts: 'ScorecardArtifacts', path: 'str | os.PathLike[str]') -> 'Path'
(path: 'str | os.PathLike[str]') -> 'ScorecardArtifact'
(df: 'pd.DataFrame', artifact: 'ScorecardArtifact') -> 'pd.DataFrame'
```

- `save_artifacts(artifacts, path)`：`path` 是目录（必须不存在或为空）；写固定 4 件
  `manifest.json` / `manifest.sha256` / `bins.parquet` / `scorecard.json`；返回
  `Path(path)`。目录写临时目录后原子 rename；**不会修改传入的 `artifacts.coef`**。
- `load_artifacts(path)`：仅读上述固定文件并校验 manifest.sha256、tables sha256、
  `schema_version == 1` 与字段规则；返回 frozen `ScorecardArtifact`；不读 pickle。
  `schema_version` 不支持 → `ArtifactVersionError`；其它文件/JSON/摘要问题 →
  `ArtifactFormatError`。`package_version` 与当前版本不同只在 load 时发一次
  `UserWarning`，不阻止 load/score。
- `score_new(df, artifact)`：输入原始特征、**不需要 target**；返回 `df.copy()` 加
  `prob`、`score`（float64）两列，原列/索引/额外列保留，不修改入参。`prob`/`score`
  与 `score_samples` 同公式、同 `np.round`；同批与 `art.scored_sample` allclose≤1e-12
  且舍入后 `score` 精确相等。0 行输入返回空结果；单行同路径。输入已有 `prob`/`score`、
  重复列、dtype 不符会抛 `ArtifactScoringError`；缺列为 `MissingFeatureError`；
  未见类别为 `UnseenCategoryError`（含 `columns`/`column`/`n_rows`/`sample_values`/
  `details`）；训练无 missing 箱但新样本缺失也抛 `ArtifactScoringError`（详见
  [使用说明 §5](03-usage-guide.md)，其中列出完整校验顺序与错误属性）。
- `ScorecardArtifact` 是 frozen dataclass，字段：
  `bins, scorecard, feature_columns, selected_variables, coef, intercept,
  base_points, base_odds, pdo, schema_version, package_version, feature_types`。
  - `coef` 只有 `selected_variables` 的系数，**不含 `const`**；`intercept` 单独存。
  - `feature_columns = tuple(v[:-4] for v in selected_variables)`（不是
    `ScorecardArtifacts.features`）；`bins` 只含选中原始特征，加载后**无 `.attrs`**
    （valid 报告/woe_spec 等不可恢复）；`scorecard` 仅审计，不是打分来源。
  - 不保存 `model_result` / statsmodels pickle / `config` / 原始行 / target /
    `scored_sample`；只存 `bins` 中已物化的 WOE、系数/截距和评分刻度。
- 错误层级：`ScorecardConfigError → ScorecardArtifactError → {ArtifactFormatError,
  ArtifactVersionError, ArtifactScoringError}`；`MissingFeatureError` 与
  `UnseenCategoryError` 继承 `ArtifactScoringError`。它们均由
  `syriskmodels.contrib` 导出。
- manifest 的 JSON-safe 元数据还含 `feature_types`（`numeric`/`categorical`，用于类型
  校验）与 `bins_categorical`（恢复 `breaks` 的 CategoricalDtype）等实现所需字段。
  完整性校验只防意外损坏，非签名、不能防恶意同时改文件。

可运行示例：[06_artifact_roundtrip.py](examples/06_artifact_roundtrip.py)。

## 5. 规则挖掘

### `prune_rules`

```python
(result, *, rule_bits=64.0, min_hit_bad=None, max_rules=None, mdl=True)
```

`result` 是 `rule_optimize` 的返回 DataFrame（或 None）。返回同列、保持原顺序的
DataFrame（可能更少）；顺序：`min_hit_bad` → `max_rules` → MDL 代理剪枝。

### `rule_optimize`

```python
(df, stat_fn, *rule, prune=False, rule_bits=64.0, min_hit_bad=None, max_rules=None)
```

默认后处理全关（`prune=False`、`min_hit_bad=None`、`max_rules=None`）。

## 6. 规则学习与风险规则挖掘（`syriskmodels.rule_learning`）

与上一节 **`syriskmodels.rule` 旧规则后处理是两套独立 API**，不要混用。使用说明与
口径见 [使用说明 §11](03-usage-guide.md)；可运行示例见
[07_rule_learning.py](examples/07_rule_learning.py)。

### 规则表示与候选条件

```python
Condition(feature, op, value=None)          # op ∈ {"<=", ">", "==", "isna"}
Rule(conditions)                             # conditions: tuple[Condition, ...]；AND
RuleSet(rules, default_label=0)              # 无命中时取 default_label
Rule.matches(X) -> np.ndarray[bool]          # 按位置匹配；pd.NA 视为 False
RuleSet.predict(X) -> np.ndarray[int8]       # 任一 Rule 命中为 1
candidate_conditions(
    X: pd.DataFrame, *, min_category_count: int = 1,
    max_thresholds_per_feature: int | None = None,
) -> list[Condition]
```

- `Condition`: `<=` / `>` 用 pandas 比较，`==` 用 `eq`，`isna` 用 `isna()`；null 比较的
  `pd.NA` 先 `fillna(False)`，不会抛错。`str(Condition)` 如 `age <= 30`、
  `purpose == "car"`、`monthly_income isna`；`str(Rule)` 用 `" AND ".join(...)`。
- `candidate_conditions`: 按输入列序。数值列取**相邻不同有限值**的中点升序，每阈值
  依次产生 `<= t`、`> t`（`±inf` 阈值跳过）；`max_thresholds_per_feature=N` 用累计
  频数的等频分位最多取 N 个阈值。类别/布尔列按首次出现次序给 `== v`，只保留
  非缺失计数 `>= min_category_count` 的值；某列存在缺失时在该列值条件之后追加
  `isna`。空/常量列不报错，结果确定。
- 学习器遵从**单调约束**：同一 Rule 内一个特征最多一个条件；数值特征只能单侧
  `<= t` 或 `> t`，不能拼出 `[a, b)`。最终 `.rules_` 是 `tuple[Rule, ...]`。

### 学习器与统计工具

```python
IREPLearner(random_state=0, grow_ratio=2/3, max_rule_length=None,
            max_rules=None, min_category_count=1,
            max_thresholds_per_feature=None)
RIPPERLearner(random_state=0, grow_ratio=2/3, max_rule_length=None,
              max_rules=None, mdl_d_bits=64.0, optimizations=1,
              min_category_count=1, max_thresholds_per_feature=None)
foil_gain(p0, n0, p1, n1) -> float

fisher_one_sided(hit_bad, hit_good, other_bad, other_good, direction) -> float
bh_fdr(p_values) -> np.ndarray
wilson_interval(k, n, level=0.95) -> tuple[float, float]
```

- 两个 learner 的 `.fit(X, y) -> self`：`y` 仅接受 0/1（含 bool），否则 `ValueError`；
  `.predict(X)` 为 int8，默认 0；`.rules_` 为 tuple[Rule, ...]。
- `IREPLearner`: 逐类 grow/prune 随机切分、FOIL 信息增益生长、IREP 准确率剪枝；
  `grow_ratio` 默认 2/3；`max_rule_length` / `max_rules` 可限。`foil_gain` 的
  `p0==0`（或无正例 p1==0）返回 `-inf`，`n0==0` 时用 `n0+0.5` 防除零。
- `RIPPERLearner`: 净纯度剪枝、MDL 停止（`mdl_d_bits`）与 `optimizations` 轮优化；
  默认 `algorithm='ripper'`。两者都使用同一候选枚举，确定性随机种子。
- 统计：`fisher_one_sided` 的 `direction='high'` → `greater`、`'low'` → `less`
  （`scipy.stats.fisher_exact`）；`bh_fdr` 按原顺序返回 q，NaN 原位保留且排除出检验
  族；`wilson_interval` 是坏率的标准 Wilson 区间，`k=n=0` 返回 `(0.0, 1.0)`。

### `RiskRuleMiner`

```python
RiskRuleMiner(
    target: str, time_col: str, *, direction: str = 'both',
    lift_high: float = 2.0, lift_low: float = 0.5,
    algorithm: str = 'ripper', window: str = 'M',
    feature_cols=None, validation_windows=None,
    min_support: float = 0.005, min_rule_count: int = 30,
    min_class_count: int = 10, min_window_count: int = 30,
    min_windows: int = 3, min_window_pass_ratio: float = 2/3,
    alpha: float = 0.05, ci_level: float = 0.95,
    max_rules_per_direction=None, learner_params=None,
)
.fit(df) -> RiskRuleMiner
.get_rule(i) -> Rule
```

- `fit`：校验 target 为 0/1（`ValueError`）；`feature_cols=None` 时自动排除
  `target`/`time_col`，显式指定则不得包含它们。`direction='high'` 用坏=1，
  `'low'` 翻成好=1（`1-y`），`'both'` 两方向各学一次。`learner_params` 透传学习器
  （如 `{'random_state': 3}`）。整体坏率 0/1 抛 `ValueError`；`time_col` 不能转
  datetime 也抛 `ValueError`。
- 属性与列（顺序）：
  - `rules_`：`direction, rule_id, rule, conditions, n, support, bad, good, bad_rate,
    lift, p_value, q_value, ci_low, ci_high, is_significant, n_windows,
    n_pass_windows, n_reverse_windows, is_stable, stability_note, passed`。
  - `candidate_metrics_`：上述全部列 + `drop_reason`（两个方向最终 RuleSet 的全部
    候选，筛选前；`drop_reason` ∈ `min_sample` / `min_class_count` / `lift` /
    `not_significant` / `not_stable` 或空）。
  - `window_metrics_`：`rule_id, direction, window, n, bad, good, bad_rate, lift,
    eligible, threshold_pass, reverse_window`（每候选 × 每学习窗，含不合格窗）。
  - `validation_metrics_`：`validation_windows` 为 None 时为 None；否则列
    `rule_id, val_n, val_bad, val_bad_rate, val_lift, val_p_value, val_usable,
    val_note`，只包含最终 `rules_` 的规则。
- 关键口径：`lift = bad_rate / 学习行整体坏率`；high `lift >= lift_high`、low
  `lift <= lift_low`（含等号）；`n >= max(min_rule_count, ceil(min_support*N))`；
  high 查 `bad >= min_class_count`、low 查 `good >= min_class_count`；
  `is_significant = (q_value <= alpha)`；`ci_low` / `ci_high` 是坏率 Wilson 区间；
  `q_value` 为两方向最终候选**合并做一次 BH-FDR**（在所有门槛前）。
- 排序：high 按 lift 降序、low 按 lift 升序，同 lift 按 q 升序、rule_id 升序，
  `direction='both'` 先 high 后 low；`max_rules_per_direction=K` 在最终筛选后每方向
  各取 K，不改 `candidate_metrics_` 或 q。
- 时间窗 `window` 转 pandas period（如 `M` / `Q`）；合格窗要求
  `n >= min_window_count` 且窗内整体坏率在 (0,1)，退化窗 lift 为 NaN 且不计；
  `is_stable` 要求合格窗 `>= min_windows`、达标比 `>= min_window_pass_ratio` 且无
  反向窗（high 反向 `lift_w <= lift_low`，low 反向 `lift_w >= lift_high`）。
- `validation_windows` 必须存在且严格晚于全部学习窗，其行不参与候选/统计/稳定性；
  仅对最终 `rules_` 报告，`val_usable=False` 时 `val_lift=NaN`（行保留）。
  **p/q 存在选择偏差，只能作候选筛选，不是独立确证。**

## 7. 与 `inspect.signature` 的自动核对

`test/test_docs_consistency.py::test_api_signatures_match_inspect` 对本文档中的签名块
逐项用 `inspect.signature(obj)` 做空白归一后的字符串包含检查（覆盖 `woebin` 等 20 个
函数/类，含 `ValidSpec`、`woebin_valid_report`，远多于 ≥6 的抽查要求）。签名变更时
文档与测试会一起失败，必须同步。
