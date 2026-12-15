# W3 详细使用说明

本页按「能力 → 参数 → 默认值 → 行为变化 → 失败路径」说明 W3 新增/变更的每一项能力。
函数签名与返回值的精确清单见 [公开 API 参考](04-api-reference.md)；完整可运行代码见
[示例总览](06-examples.md)。

**先记住：W3 默认不翻转。** 所有新能力都要显式打开：`woe_spec` 默认 `None`（=
`method='none'`）、`woebin(..., valid=None)` 默认不启用 valid gate、`stepwise_lr` 默认
`objective='legacy'` / `search='greedy'` / `beam_width=1`、`ScorecardConfig.stability`
默认 `None`。把默认改成新行为的 Phase 5 留待后续，本轮没做。

---

## 1. WOE 平滑（woe_spec）

### 什么时候用

传统 WOE 在 0 计数时用 `epsilon=0.5` 替换：小样本箱（如 3 好 0 坏）的 WOE 会由 ε 与
总量决定，经常方向反了；空箱也会得到非零 WOE / 贡献 IV。`method='pseudo_count'`
用伪计数把 WOE 收缩到更合理的位置（空箱 WOE=0、IV=0）。

### 怎么开

```python
from syriskmodels.scorecard import woebin, WOESpec

# 方式 A：dict
bins = woebin(df, y='creditability', x=features,
              woe_spec={'method': 'pseudo_count'})
# 方式 B：WOESpec（frozen dataclass）
bins = woebin(df, y='creditability', x=features,
              woe_spec=WOESpec(method='pseudo_count', strength=1.0))
```

对应可运行示例：[examples/01_woe_smoothing.py](examples/01_woe_smoothing.py)。
`woe_spec=None`（默认）→ `method='none'`，与 0.3.1 逐位一致（14 条 golden 测试
保持；`test_woe_smoothing.py` 守卫）。

### 参数（`WOESpec` / dict 的键）

| 键 | 类型 | 默认 | 说明 / 校验 |
| --- | --- | --- | --- |
| `method` | `'none'` \| `'pseudo_count'` | `'none'` | 未知值 → `ValueError` |
| `strength` | float | `1.0` | 伪计数强度 κ；要求 `0 < strength <= 100`；`> 10` 发 `UserWarning`（强收缩） |
| `cap` | float \| None | `None` | WOE 硬裁剪上界 `[-cap, +cap]`，裁剪后用裁剪值重算 bin_iv；**只允许**与 `method='pseudo_count'` 同用 |
| `in_search` | bool \| None | `None` | auto：`method != 'none'` 时为 True。True=搜索期也用平滑 IV；False=搜索用 legacy IV、只平滑输出（`bins.attrs['search_iv']='legacy'`） |
| `min_bin_count` | int | `0` | ≥0；自动分箱的最终非特殊值箱上按相邻合并（不重新搜索）；用户 `breaks_list` 不自动改、只发 `UserWarning` |
| `drop_empty_bins` | bool | `False` | True 时删除空箱行并重算 breaks（会改切分）；默认 False 行数不变 |

### 数学定义（伪计数）

记总样本 `N = G + B`，`π_g = G/N，π_b = B/N`，κ = `strength`：

```
ñ_g,b = g_b + κ·π_g
ñ_b,b = b_b + κ·π_b
gd_b = ñ_g,b / Σ_b ñ_g,b        # 好样本分布
bd_b = ñ_b,b / Σ_b ñ_b,b        # 坏样本分布
woe_b = ln(gd_b / bd_b)
bin_iv_b = (gd_b − bd_b) · woe_b
```

性质：独立箱 WOE=0；空箱 WOE=0 且 IV=0；零好/零坏箱有限、方向正确；κ 越大向 0
收缩越强（建议 1–5）。单类目标（G=0 或 B=0）时 π 无定义 → 回退 legacy ε 并
`UserWarning`（不抛异常）。

### 影响范围（很重要）

- **默认路径**：`woe_spec=None` → 与 0.3.1 逐位一致（golden 不变）。
- **开了平滑以后**：WOE / bin_iv / total_iv 改变；`in_search=True`（auto）时搜索目标
  也用平滑 IV → 切分（breaks / count）可能变；`in_search=False` 时切分与 legacy 一致，
  只有 WOE/IV 变。
- **对旧 bins 的 apply**：WOE 物化在 bins 表里（`woebin_ply` 从表取值）→ 旧 bins
  继续 apply 的输出不变（不会被悄悄重算）。
- **`woebin_psi`**：使用 `value='bin'`，同一套切分下 PSI 不受平滑影响。
- **评分卡**：`sc_bins_to_df` 的 IV 和 `make_scorecard` 的 woe 列用新值 → 要**重新拟合
  逻辑回归系数**再生成评分卡；旧系数+新 WOE 没有意义。
- **Numba**：`method != 'none'` 时强制 NumPy 后端（记 `logging.info`）；Numba 与平滑的
  逐位等价尚未验证，不要假设可换。

### 失败路径

| 情况 | 结果 |
| --- | --- |
| `method='bogus'` | `ValueError` |
| `cap` 与 `method='none'` 同用 | `ValueError`（legacy 分支不支持 cap） |
| `strength<=0` / `>100` / NaN | `ValueError`；`>10` 只 `UserWarning` |
| 单类目标直接调 `compute_woe_iv(..., method='pseudo_count')` | 回退 legacy ε + `UserWarning`（不抛） |
| `drop_empty_bins=True` | 会改 breaks（空箱行被删并重算）；默认 False 不改 |
| 用户 `breaks_list` + `min_bin_count` | 不改用户切分，只 `UserWarning` |

`compute_woe_iv()` 是这条公式的底层公开入口（返回 `WOEResult`）；
`binning_format` / `BinCountTable.woe` 与它共用同一实现。

---

## 2. 验证集感知分箱与稳定性约束（valid / valid_spec）

### 什么时候用

训练集拟合出的分箱，要在**独立验证集**上做一次性确认：验证集的区分度/趋势/PSI
不够好时，按「训练 IV 损失最小」合并相邻箱（**合哪一对不看 valid**），最多
`max_valid_checks` 次；再不行就标 `UNSTABLE`（不悄悄当 OK）。这避免「逐候选看
valid 挑分箱」的选择偏差。

### 怎么开

```python
from syriskmodels.scorecard import ValidSpec, woebin, woebin_valid_report

bins = woebin(
    train_df, y='creditability', x=features, no_cores=1,
    valid=valid_df,                              # DataFrame 或 {window: DataFrame}
    valid_spec=ValidSpec(valid_min_rows=200),    # 或 dict，例如 {'valid_min_rows': 200}
)
report = woebin_valid_report(train_df, valid_df, bins, target='creditability')
print(report[['variable', 'window', 'status', 'iv_ratio', 'psi',
              'n_bins_before', 'n_bins_after', 'valid_checks']])
```

示例脚本：[examples/02_valid_gate.py](examples/02_valid_gate.py)。

- **`valid=None`（默认）** → 整段不启用、与 0.3.1 逐位一致（旧 golden 14 条、
  equivalence 446 条保持）。此时 `valid_spec` 仍做字段校验（`ValidSpec.parse`），
  但不生效。
- **`valid`**：同 schema 的 DataFrame，**必须含与 `y` 同名的目标列**（缺 → `ValueError`）；
  也可以是 `{window: DataFrame}` 的多窗口 dict。
- **`valid_spec`**：`ValidSpec` 或 dict（未知键 → `ValueError`，消息列允许字段）；
  `None` → 默认值。可 `ValidSpec.parse(value)` 规范化。

> ⚠️ 默认 `valid_min_rows=500`：germancredit 的 70/30 切分只有约 300 行 valid，会被
> `SKIPPED`。示例和数据量小的场景必须显式把 `valid_min_rows` 调小（如 200）。

### `ValidSpec` 字段（默认值）

| 字段 | 默认 | 含义 |
| --- | --- | --- |
| `enabled` | `True` | 总开关；`valid=None` 时强制不生效 |
| `gate_criterion` | `'joint_gate'` | `joint_gate`=IV 比+趋势+PSI 联合判据；`min_iv`=试验性只看 IV（会 `UserWarning`，有选择偏差） |
| `psi_mode` | `'post_merge'` | `none` / `post_merge` / `hard` / `soft`（见下） |
| `psi_soft` | `0.10` | 关注阈值（确认阈值） |
| `psi_hard` | `0.25` | 硬上限：超过就 `UNSTABLE` |
| `psi_threshold` | `'fixed'` | `auto`=固定种子 bootstrap 校准 `psi_soft`（只用训练分布+N_valid） |
| `psi_include_special` | `False` | PSI 是否计入特殊值箱 |
| `psi_lambda` | `1.0` | 仅 `psi_mode='soft'` 的惩罚强度 |
| `iv_ratio_min` | `0.5` | `IV_valid / IV_train` 下限 |
| `trend_min` | `0.8` | 训练/验证坏率 Spearman 下限（<3 箱时自动跳过趋势检查） |
| `min_bins` | `2` | 合并地板（不允许降到 1 箱） |
| `max_valid_checks` | `2` | 每变量最多 gate 次数（>2 告警；硬上限 5） |
| `valid_min_rows` | `500` | valid 行数 < 它 → 该窗口 `SKIPPED`（不判） |
| `valid_role` | `'validation'` | 传 `'oot'` → `UserWarning`（与 B-10 同级泄漏） |
| `unstable_policy` | `'flag'` | `flag`=保留降级后的 DataFrame+报告标 `UNSTABLE`；`status`=该变量返回 `'UNSTABLE'`（`str` 子类，带报告） |
| `include_special` | `False` | IV 是否计特殊值箱（特殊值不参与合并） |
| `bootstrap` | `0` | **当前仅保留字段、未实现（no-op）**：#24 最终实现只做 `>=0` 的字段校验，不影响结果 |
| `crossfit` | `0` | **当前仅保留字段、未实现（no-op）**：#24 最终实现只做 `>=0` 的字段校验，不影响结果 |

> ⚠️ `bootstrap` 与 `crossfit` 是方法学计划中预留的字段：**#24 最终实现未实现对应功能**（只校验字段，no-op）。不要按字段名把它当作可用的置信区间 / 交叉拟合能力；`psi_threshold='auto'` 的校准是另一个已实现的路径（内部固定 200 次、固定种子，不使用这两个字段）。

### 判据与流程（`joint_gate`）

`gate_ok` 要求**同时**满足：

```
PSI_decision <= psi_soft_eff
IV_valid / max(IV_train, 1e-6) >= iv_ratio_min
trend >= trend_min    （仅当 箱数<3 时 trend_status='skipped' 跳过；
                       trend_status='not_evaluable' 视为不通过）
```

- 多窗口 `valid` 时：`PSI_decision = max_w PSI_w`（最差窗口），`iv_ratio` 取最小；
  报告**每窗一行 + 一行 `window='overall'`**（只要 `len(windows)>1` 就追加 overall，
  无论窗口可用与否；overall 的数值取最差窗口/全局判定）。
- 不通过且 `valid_checks < max_valid_checks` 且 `n_bins > min_bins`：选
  **训练 IV 损失最小**的相邻对合并（tie-break：badprob gap 小 → 更左），**选对过程
  不看 valid**；然后重新 gate 一次；`valid_checks` 最多 `max_valid_checks`。
- 状态：`OK`（通过且没改切分）/ `COARSENED`（降级合并后通过）/ `UNSTABLE`
  （预算/地板用尽仍不通过）/ `SKIPPED`（valid 太小、列缺失、常量等，不改切分）/
  `NO_VALID`（无可用 valid 窗口）。
- `bins` 的列集合/返回类型不变；诊断不写进列（不改普通 DataFrame），放在
  `bins[var].attrs['valid_report']` / `['valid_spec']`，或者用 `woebin_valid_report`。
  其中 `valid_report` 是 `list[dict]`（每窗一条，pandas attrs 可安全比较），
  `valid_spec` 是原生 dict（可用 `ValidSpec.parse(...)` 读回）；这样多个
  valid-gated bins 一起进入 `sc_bins_to_df` / `woebin_plot` 时不会因 attrs
  比较触发 `ValueError`（#29 热修）。

### `psi_mode` 四种模式

| 模式 | 行为 |
| --- | --- |
| `'none'` | 不做 gate、不合并；只出报告（`status` 只可能是 OK/SKIPPED）。要真正确认就**不能**用 none |
| `'post_merge'`（默认） | 初始 gate 不通过/PSI 高时，先按「最小 max_w PSI → min Σ PSI → tie-break」逐对合并到 ≤psi_soft（或到 `min_bins`）；仍 >psi_hard 强制合并到地板上限；用尽仍不过 → `UNSTABLE` |
| `'hard'` | **候选层约束只在 tree 内核生效**（且 search 期未启用 WOE 平滑、valid 只有单窗口时）：粗分箱搜索候选先要求 `PSI <= psi_hard`。**多窗口时不做候选级约束；chi2 也没有候选级约束**——两种情况都只走 post_merge 兜底 |
| `'soft'` | **候选级软惩罚同样只在 tree 内核生效**（且 search 期未启用 WOE 平滑、单窗口时）：目标函数 `J = IV − λ·max(0, PSI − psi_soft)`；**多窗口时不做候选级约束；chi2 也没有候选级惩罚**——两种情况只走 post_merge 兜底。实验模式；`psi_lambda=0` 等价于 none |

PSI 的数值一律走 `evaluate.psi`（与监控同一口径，不重写公式）；`psi_threshold='auto'`
用训练分布 + 验证样本量的 bootstrap 零分布分位校准 `psi_soft`（不读验证标签）。
它与监控的 `psi_warn/psi_alert` 是**不同参数**（拟合期约束 vs 观测期告警），不要混用。

### 报告 `woebin_valid_report(dt_train, dt_valid, bins, target=None, spec=None)`

返回按 `variable, window` 排序的 DataFrame，列 = `REPORT_COLUMNS`（23 列）：

```
variable, window, status, n_train, n_valid, n_bins_before, n_bins_after, iv_train,
iv_valid, iv_ratio, psi, trend, trend_status, valid_checks, action,
unstable_reason, psi_mode, psi_soft, psi_hard, psi_window, merges, psi_before, psi_after
```

`report.attrs['spec']` 是规范化的 `ValidSpec`；`status ∈ {OK, COARSENED, UNSTABLE,
NO_VALID, SKIPPED}`（`syriskmodels.scorecard.core.VALID_REPORT_STATUSES`）。
bins 带 `attrs['valid_report']` 时直接用它（与内部判定逐行一致）；否则用 `target`
（宽表）按最终 bins 重算单次诊断。宽表 valid 必须给 `target`（缺 → `ValueError`）。

`report.attrs['psi_soft_effective']` 给出按变量的实际生效阈值
`{variable: float}`（`bins[var].attrs['psi_soft_effective']` 同值）。报告
`psi_soft` 列在 `psi_threshold='fixed'` 时等于配置值，在 `'auto'` 时等于
bootstrap 校准后的实际阈值（因此报告不再出现「psi 小于 0.10 却被合并」而
看不出阈值）；`report.attrs['spec'].psi_soft` 仍保存配置值 0.10。

### 失败路径

| 情况 | 结果 |
| --- | --- |
| `valid` 缺目标列 | `ValueError` |
| `valid` 行数 < `valid_min_rows` | 该窗口 `SKIPPED` + `UserWarning`（不改切分） |
| valid 中某变量缺失 | 该窗口 `SKIPPED`，`unstable_reason='missing_in_valid'` |
| valid 中某变量常量/全 NaN | `SKIPPED` (`constant_in_valid`) |
| `valid_role='oot'` | `UserWarning`（不阻止，但报告偏乐观） |
| `max_valid_checks>2` | `UserWarning`（复用变多）；>5 → `ValueError` |
| `gate_criterion='min_iv'` | `UserWarning`（实验模式） |
| `unstable_policy='status'` + 最终 UNSTABLE | 该变量 bins 值变为 `'UNSTABLE'`（`str` 子类；下游 `isinstance(v,str)` 会跳过） |
| `valid_spec` 未知字段 / 非法枚举 | `ValueError`（消息列出字段/允许值） |
| `woebin_valid_report` 宽表 valid 没给 `target` | `ValueError` |



---

## 3. 稳定性监控（stability）

`syriskmodels.stability` 是**只观测、不改分箱、不改模型**的跨时间监控模块：
给已打分数据（含时间列、分数列、目标列）+ 已拟合的 `bins` + `StabilityConfig`，
按时间切期输出 `StabilityReport`。

### 快速用法

```python
from syriskmodels.stability import (
    StabilityConfig, compute_stability, write_monitor_report)

cfg = StabilityConfig(time_col='apply_month', n_periods=4, min_period_size=200)
report = compute_stability(df_scored, bins, cfg)   # df_scored 要有 score / target / time
print(report.summary)                                # 每期 n / bad_rate / auc / ks / psi / level
write_monitor_report(report, out_dir='dist')         # → dist/stability/<run_id>/monitor.json
```

用真实数据的完整例子：[examples/04_stability_monitor.py](examples/04_stability_monitor.py)。

### `StabilityConfig` 参数与默认

| 字段 | 默认 | 说明 |
| --- | --- | --- |
| `time_col` | 必填 | df_scored 中必须存在；数值型或 datetime（可用 `pd.to_datetime` 解析） |
| `periods` | None | 显式 `Period(label, start, end)` 序列，`[start, end)` 半开 |
| `freq` | None | pandas offset alias（如 `'MS'` 按月、`'QS'` 按季） |
| `n_periods` | None | ≥2，按时间等频切 |
| `base` | `'first'` | 基准期：`'first'`（最早一期）、某个 period label、或 `'train'`（需传 `base_df`） |
| `psi_warn` | `0.10` | warn 阈值（`0 < psi_warn < psi_alert`） |
| `psi_alert` | `0.25` | alert 阈值 |
| `min_period_size` | `200` | 该期 n 小于它 → `insufficient_sample`（只看样本量，不判稳定性） |
| `monitor_variables` | `True` | 是否算变量级 PSI（调 `woebin_psi`） |
| `score_col` | `'score'` | 已打分分数列 |
| `target_col` | `'target'` | 目标列；**从 ScorecardConfig 集成时默认继承它的 `target`**（见下） |

`periods` / `freq` / `n_periods` **三选一**：多给/少给 → `StabilityConfigError`。
`base='train'` 时必须传 `base_df`；训练集不在任何时段内会抛 `StabilityConfigError`。

### `compute_stability(df_scored, bins, cfg, *, base_df=None)` 返回

`StabilityReport`：

| 字段 | 列 |
| --- | --- |
| `summary` | `period, n, bad_rate, auc, ks, auc_delta, ks_delta, psi_score, psi_var_max, level` |
| `psi_detail` | `period, variable, psi` |
| `alerts` | `period, metric, value, threshold, level` |
| `config`, `n_dropped_na_time`, `periods`（DataFrame，时段 ↔ 样本量 ↔ 起止时间） |

**等级（`level`）**：

| level | 触发 |
| --- | --- |
| `insufficient_sample` | `n < min_period_size` |
| `alert` | `psi_score >= psi_alert` 或 `psi_var_max >= psi_alert`（另：`psi_score` 非有限 → alert，不能当 ok） |
| `warn` | `psi_warn <= psi_score < psi_alert` |
| `ok` | 其余 |

`auc/ks` 只给数值与相对基准期的 delta，**不单独设阈值**。PSI 复用 `evaluate.psi`
与 `woebin_psi`（同一公式；不在本模块复制公式）；AUC/KS 复用 `evaluate.model_perf`
（全好/全坏 → NaN，不抛）。时间列 NaN 的行不属任何期，`n_dropped_na_time` 记录。

> **AUC 的方向（AUC<0.5 不再翻转）**：`evaluate.model_perf` / `model_eval` 的
> `auc` 是按 `y_pred` 传入方向计算的原始 ROC AUC，与
> `sklearn.metrics.roc_auc_score` 一致；若 `<0.5`，返回原值并发 `UserWarning`
> （提示检查 `y_true` 正类编码或 `y_pred` 方向），**不再**静默翻成 `1-AUC`。
> `ks` 的统计不变；全好/全坏/空输入仍为 NaN。`build_scorecard` 的 `perf` 与
> 稳定性监控的期度 `auc` / `auc_delta` 都复用这个口径，看到 warning 不要忽略。

### 落盘：`write_monitor_report`

```python
write_monitor_report(report, out_dir='dist', run_id=None, formats=('json',))
# → <out_dir>/stability/<run_id>/monitor.json
#   run_id 默认 stability_<YYYYMMDDTHHMMSS>
#   formats 可含 'json' / 'xlsx' / 'csv'（默认只 json）
```

- `dist/` 已在 `.gitignore`（AGENTS §8：生成物放 `dist/`）。
- `StabilityReport.to_json(path=None)`、`to_excel(path)`、`format_text()` 也可直接用。

### 在 `build_scorecard` 管线里用（S15，opt-in）

```python
from syriskmodels.contrib import ScorecardConfig
from syriskmodels.stability import StabilityConfig

cfg = ScorecardConfig(
    features=('f1', 'f2', 'f3'), target='Class',
    train_filter=..., oot_filter=..., 
    output_excel_file=None, cv=2,
    stability=StabilityConfig(time_col='Time', n_periods=2, min_period_size=50),
    monitor_output_dir=str(tmp_path / 'monitor_out'),
)
art = build_scorecard(df, None, None, None, None, None, config=cfg)
art.stability          # StabilityReport
# 落盘: <monitor_output_dir>/stability/<run_id>/monitor.json
```

- `cfg.stability is None`（默认）→ 完全跳过 S15，**不写任何文件**（T-16）。
- 非 None 时：S15 调 `compute_stability(df_scored, bins, stab_cfg, base_df=...)`；
  `artifacts.stability` 是 `StabilityReport`。
- **`target_col` 默认继承**：`StabilityConfig.target_col` 的默认值 `'target'` 视为未
  指定；集成时替换为 `ScorecardConfig.target`（若显式设了其它值则原样用）。
- `base='train'` 时，pipeline 传的是**已打分的训练子集**
  （`scored[_train_test_flag_=='01_train' & target∈[0,1]]`）——不是未打分的 `split.train`。
- `monitor_output_dir` 默认 `'dist'`；测试请传 `tmp_path`，别污染仓库。

按时间的切期（`slice_periods`）会返回副本并加 `_period` 列；`df_scored` 不能被修改。

### 失败路径

| 情况 | 结果 |
| --- | --- |
| `periods`/`freq`/`n_periods` 非三选一 | `StabilityConfigError` |
| 时段切完只有 1 个非空期 | `StabilityError`/`StabilityConfigError`（至少 2 个非空期） |
| 某期 n < min_period_size | `level='insufficient_sample'`（指标照算） |
| 某期坏样本 0 | auc/ks = NaN，不抛 |
| 某期分数全在基准期 breaks 外 | `psi_score=NaN` → `level='alert'`（并记 alerts 行） |
| `base='train'` 但没传 base_df / 不在时段内 | `StabilityConfigError` |
| `target_col` 不在 df_scored | `StabilityConfigError` |

---

## 4. stepwise_lr：auc_paired 与 beam

### 要不要用

默认 `objective='legacy'`（0.3.1 的 `min(train_auc, valid_auc) − |Δ|`）**逐位不变**。
`objective='auc_paired'` 是为修「旧目标在纯噪声特征上也会选入」而做的新目标：
候选 vs 现任的**折级配对 AUC 差** → 单侧 t 检验 → Holm 校正 → `min_delta` 绝对地板。

```python
best_auc, selected = stepwise_lr(
    train_woe, y='Class', x=[f + '_woe' for f in features],
    cv=5, objective='auc_paired', n_repeats=2, alpha=0.05,
    min_delta=0.001,
)
# 新目标下 best_auc 是选中集合的 CV 平均 AUC（Vbar）
```

示例：[examples/03_stepwise_auc_paired.py](examples/03_stepwise_auc_paired.py)。

### 新增参数（全部在 `**lr_kwargs` 前）

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `objective` | `'legacy'` | `'legacy'` 或 `'auc_paired'`；未知值 `ValueError` |
| `n_repeats` | `1` | `auc_paired` 的重复 CV 次数（只对整数 cv 生效）；建议从 K=5,R=2 试起 |
| `alpha` | `0.05` | Holm 校正后的显著性阈值（`0<alpha<1`） |
| `min_delta` | `0.001` | 绝对 AUC 改进地板：`Δbar >= min_delta` 才接受 |
| `search` | `'greedy'` | `'greedy'` 或 `'beam'`（beam 只在 auc_paired 下生效） |
| `beam_width` | `1` | 宽度 1 = 贪心等价（复用贪心轨迹） |
| `max_steps` | `100` | auc_paired 的步数上限（legacy 不设上限） |
| `random_state` | `0` | 重复分层 K 折的种子；`None` 不可复现；不碰全局 RNG |
| `return_trace` | `False` | True 返回三元组 `(best_metrics, selected, trace_df)` |

原参数（`direction`、`max_num_features`、`initial_features`、`cv`、`**lr_kwargs`）的
语义未改；`direction` 仍只控制候选生成集合（forward/backward/bidirectional）。

### auc_paired 的接受规则（一句话版）

对当前集合 S 与候选集合 S'，用同一组重复分层 K 折（`cv=5` 时 `n_repeats=2` →
K×R 个折）算个折 AUC：`Δ_i = AUC_i(S') − AUC_i(S)`。对 `Δ` 做单侧配对 t 检验
（`t = mean(Δ)/(sd/√n)`，`p`），用 Holm 校正得到 `p_adjusted`。**通过条件**：
`p_adjusted < alpha` 且 `Δbar >= min_delta`。每步对全部候选判一次；选
`(Vbar, −|S|, 排序后的名字)` 最优的候选；不通过即停（不回试次优）。

- 空集合的 fold AUC 记 0.5（让第 1 个特征有可比基线）。
- 没有任何候选通过 → 返回 `(0.5, [])`。
- `max_num_features` 仍是硬上限；`max_steps` 是步数上限。
- `search='beam'`：按宽度做逐层搜索；宽度 1 复用贪心（与 greedy 轨迹相同）。
  宽度 3 只建议研究用（显著更慢，见 [性能页](05-performance.md)）。
- 自定义 splitter/generator：只消费一次；`n_repeats>1` 时告警并忽略。整数 cv 每类
  样本数 < cv 会抛可操作的 `ValueError`。

### `return_trace=True` 的 trace 列（16 列，顺序固定）

`step, candidate, action, n_features, mean_auc, se_auc, paired_delta, paired_se,
t_stat, p_value, p_adjusted, alpha, min_delta, accepted, reason, n_fits`

`action ∈ {init, add, remove}`；`reason ∈ {improved, not_significant,
below_min_delta, at_max_features, no_candidates, non_improving}`。legacy 路径的
`mean_auc` 存旧 f 值，其余配对统计列为 NaN。

### 行为变化（默认路径上的小提醒）

即使 `objective='legacy'`，W3 也增加了入口校验（NaN/inf 特征列、目标单类、
整数 cv 每类样本数 < cv 等）：这些以前可能跑到更深处才报错，现在会在入口给出
`ValueError`。这是 W3 计划登记过的**可感知边界变化**；没有任何结果数值变化。

### 失败路径

| 情况 | 结果 |
| --- | --- |
| `objective`/`search` 非法 / `n_repeats<1` / `alpha∉(0,1)` / `min_delta<0` / `beam_width<1` / `max_steps<1` | `ValueError` |
| 特征含 NaN/inf | `ValueError`（消息含列名与行数） |
| 目标单类 | `ValueError` |
| 整数 cv，每个类样本数 < cv | `ValueError`（提示减小 cv / 增大样本） |
| 自定义 splitter + `n_repeats>1` | 只消费一次，`UserWarning` 并忽略 `n_repeats` |
| 纯噪声 → 没特征通过 | 返回 `(0.5, [])`（不抛） |

---

## 5. ScorecardConfig 与 build_scorecard 管线

### 两个入口

**旧调用（兼容）**：`build_scorecard(sample_df, features, target, train_filter,
oot_filter, output_excel_file, ...)` —— 21 个参数顺序/默认值不变，只在末尾多了一个
`config=None`；返回 `ScorecardArtifacts`（旧返回值 None 的调用忽略返回值即可）。

**配置入口**：

```python
from syriskmodels.contrib import ScorecardConfig
from syriskmodels.contrib.build_scorecard import build_scorecard

cfg = ScorecardConfig(
    features=('f1', 'f2', 'f3'), target='Class',
    train_filter=lambda x: x['Time'] <= 140000,
    oot_filter=lambda x: x['Time'] > 140000,
    output_excel_file=str(out_xlsx), cv=2,
    binning_kwargs={'no_cores': 1},
    plot_dir=None,              # 不生成 pic/
    stability=None,             # 不启用 S15
)
art = build_scorecard(df, None, None, None, None, None, config=cfg)
```

**约定**：`config is not None` 时，其余参数必须保持默认值（必填的 5 个传 None），
否则抛 `ScorecardConfigError`。完整示例：[examples/05_scorecard_config.py](examples/05_scorecard_config.py)。

### `ScorecardConfig` 字段

| 组 | 字段（默认） |
| --- | --- |
| 数据契约（必填） | `features=()`（空表示取 target 外全部列）、`target=''`、`train_filter=None`、`oot_filter=None`、`output_excel_file=None` |
| 原有超参（= 旧签名） | `variable_iv_limit=0.02`、`sample_stat_group_fields=None`、`alternative_target=None`、`regression_p_limit=0.05`、`random_test_set=0.2`、`special_values=None`、`binning_methods=('quantile','tree')`、`binning_kwargs={}`、`cv=None`、`base_points=600`、`base_odds=50`、`pdo=20`、`compare_model_fields=None`、`random_state=0`、`risk_consistency_dataset='valid'` |
| W3 新增 | `stepwise_kwargs={}`、`mutate_input=False`、`plot_dir='pic'`、`max_finetune_rounds=None`、`stability=None`、`monitor_output_dir='dist'` |

- frozen dataclass；`__post_init__` 校验非法值 → `ScorecardConfigError`
  （同时是 `AssertionError` 和 `ValueError`）。
- `to_legacy_kwargs()` 还原 20 个旧命名参数（不含 `sample_df`）。
- `features` 是「与 df 列的交集」；缺失的列 `logging.warn` 后忽略，交集为空 →
  `ScorecardConfigError`；`features=()` 取除 target 外的全部列，顺序确定。
- 校验要点：`variable_iv_limit∈[0,1)`、`regression_p_limit∈(0,1)`、
  `random_test_set∈[0,1)`、`binning_methods` 首元素 `quantile|hist` 其余 `tree|chi2`、
  `cv` 为 None/>=2 整数/字符串/带 split 的对象、`risk_consistency_dataset∈{valid,oot}`、
  `plot_dir` None 或非空字符串、`max_finetune_rounds` None 或 >=1。

### 阶段（S1–S16）一览

![S1–S16 管线](assets/pipeline.svg)

（Mermaid 源见 [`assets/pipeline.mmd`](assets/pipeline.mmd)；要点如下。）

| 阶段 | 做什么 | 失败 |
| --- | --- | --- |
| S1 `check_data_contract` | target 必须存在；features 交集（稳定序） | `ScorecardConfigError` |
| S2 `compute_sample_stats` | 分组统计 | — |
| S3 `split_samples` | `01_train` / `02_test` / `03_oot`；一致性数据 valid（默认）| 训练集空 / OOT 空 → `NoSampleError` |
| S4 `fit_binning` | `woebin`（可注入 `binning_fn`） | 透传 woebin 异常 |
| S5 `filter_by_iv` | IV > 阈值 & 单调性 | 空 → `NoVariableSelectedError('initial_filter')` |
| S6 `select_by_trend_consistency` | 趋势一致（可注入 `consistency_fn`） | 空 → `...('trend_consistency')` |
| S7 `run_stepwise` | stepwise_lr（支持 `stepwise_kwargs`） | 空 → `...('stepwise')` |
| S8 `fine_tune_glm` | GLM 精调（`max_finetune_rounds` 硬上限；cap 命中后按最终集 re-fit） | 变量清零 → `...('finetune')` |
| S9 `compute_vif` | VIF | — |
| S10 `build_scorecard_table` | 评分卡 | — |
| S11 `score_samples` | prob / score | — |
| S12 `evaluate_performance` | perf + gains（train/test/oot） | — |
| S13 `evaluate_psi` | PSI（复用 woebin_psi + evaluate.psi） | — |
| S14 `run_swap` | 对比模型；**缺失列 warn + 跳过** | — |
| S15 `evaluate_stability` | stability 非 None 才做 | 不支持非 StabilityConfig → `ScorecardConfigError` |
| S16 报告写出 | `write_excel` / `write_woe_plots` | — |

`run_pipeline(df, cfg, *, consistency_fn=None, binning_fn=None)` 把 S1–S16 串起来；
`consistency_fn` / `binning_fn` 可注入（单测/自定义）。
`ScorecardArtifacts` 的完整字段见 [API 参考](04-api-reference.md#scorecardartifacts)；
至少：`bins / coef / scorecard / scored_sample / perf / gains / psi / swap / stability /
excel_path / plot_paths / selected_variables / steps_selected`。

### W3 的默认行为变化（L2，升级前看）

1. **不再默认写回入参 df**：旧 build_scorecard 会往 `sample_df` 加
   `_train_test_flag_, _rand_, prob, score` 4 列；现在默认不改（`artifacts.scored_sample`
   是副本）。要旧行为：`ScorecardConfig(mutate_input=True)` → 写回 4 列并
   `DeprecationWarning`（0.6.0 移除借口）。
2. **返回 `ScorecardArtifacts`**（旧 None）；旧调用忽略返回值不受影响。
3. **变量全被筛空** → `NoVariableSelectedError(stage, n_before, n_after)`，不再在
   `evaluate.gains_table` 抛 `AttributeError: 'GoodCnt'`。
4. **参数非法** → `ScorecardConfigError`（仍是 `AssertionError` 子类，旧 `except
   AssertionError` 仍生效；也 `isinstance(..., ValueError)`）。
5. **stdout**：保留 3 条 console 摘要（`selected variables`、模型摘要、`psi_df`）；
   其余改成 `logging.info`（默认 level=ERROR，所以平时看不到）。
6. `plot_dir` 默认仍是 `'pic'`（同旧）；`plot_dir=None` 不建 `pic/`。Excel 的 7 个
   sheet 名称/布局与 0.3.1 一致（swap sheet 只在 `compare_model_fields` 非空时出现）。

### 失败路径

| 情况 | 结果 |
| --- | --- |
| `config` 与显式参数混用（非默认） | `ScorecardConfigError`（列出冲突参数） |
| target 不在 df / features 交集为空 | `ScorecardConfigError` |
| 训练集空 / OOT 空 | `NoSampleError` |
| 某一筛选/精调后无变量 | `NoVariableSelectedError(stage=...)`（`n_before/n_after` 可读） |
| `compare_model_fields` 有缺失列 | `logging.warn` 并跳过该列（不抛 KeyError）；无 `Swap分析` sheet |
| `max_finetune_rounds` 到达上限 | `logging.warn`；用最终 selected 重新 fit 后返回（模型/selected 形状一致） |
| `output_excel_file` 父目录不存在 | `ScorecardConfigError`（S0 校验提前） |
| 参数非法（如 `random_test_set=1.5`） | `ScorecardConfigError`（不必等到切分才炸） |

`write_excel(artifacts, path)` / `write_woe_plots(bins, selected_variables, plot_dir)`
可直接调用；`write_woe_plots(..., None)` 返回 `()` 跳过。

### 模型交付闭环：save_artifacts / load_artifacts / score_new

`build_scorecard` 只产出内存里的 `ScorecardArtifacts`；要把模型交给**下个月的另一个进程**，使用下面三个新接口（不自动保存，默认路径不变）：

```python
from syriskmodels.contrib import save_artifacts, load_artifacts, score_new

out_dir = save_artifacts(art, "dist/scorecard_artifact")  # 目录须不存在或为空
artifact = load_artifacts(out_dir)         # ScorecardArtifact（frozen dataclass）
new_scores = score_new(new_df, artifact)   # new_df 只需要原始特征列，不需要 target
```

- `new_scores` 是 `new_df` 的副本，原列与索引保留，末尾追加 `prob`、`score`（float64）；不修改入参。
- `feature_columns` 是 `selected_variables` 去掉末尾 `_woe`，**不是** `art.features`（后者含被筛掉的特征）；`new_df` 的其他列（`customer_id`、target 等）原样保留但不参与计算。
- `score_new` 的 `prob`/`score` 与训练时 `art.scored_sample` 用同一公式和 `np.round`：同批样本实测 `prob`、未舍入 raw score allclose ≤1e-12，舍入后 `score` 精确相等。数值超出训练 breaks 按尾箱走（不报未见类别）；分布漂移另用 stability/PSI 看。
- 完整可运行例子：[06_artifact_roundtrip.py](examples/06_artifact_roundtrip.py)。

**产物与持久化范围（固定 4 件）**

`<dir>/manifest.json`、`manifest.sha256`、`bins.parquet`、`scorecard.json`。

- 只存推理所需的派生状态：`bins`（含已物化 `woe`，含 `woe_spec=pseudo_count` 平滑后的值）、`coef`（不含 `const`）、`intercept`、`feature_columns`/`selected_variables`、`scorecard` 审计表、`base_points`/`base_odds`/`pdo`、版本号。manifest 还记录 `feature_types`（`numeric`/`categorical`）与 `bins_categorical`（恢复 `breaks` 的 CategoricalDtype）等内部元数据。
- **不保存** statsmodels `model_result` / pickle / joblib / `config` / 原始样本 / target / `scored_sample` / `perf/gains/psi/...` 训练报告；`scorecard` 只用于人工审计，不是 `score_new` 的分数来源。
- **加载后 `bins` 没有 `.attrs`**：`valid_report`、`valid_spec`、`woe_spec`、`psi_soft_effective` 等训练期报告/配置不可从 artifact 恢复，不能拿它调用 `woebin_valid_report`；要审计 valid 报告请保留训练时的 `ScorecardArtifacts`。`scorecard` 是 `scorecard.json`（JSON records）；`bins.parquet` 保留训练时物化 WOE，不从 breaks 重算。
- **版本**：`manifest.schema_version` 是硬门，目前仅 1；不支持的版本抛 `ArtifactVersionError`，缺失/非法/校验失败抛 `ArtifactFormatError`。`package_version` 只在 `load_artifacts` 与当前版本不同时发一次 `UserWarning`，不拒绝 load/score；改打分语义必须升 `schema_version`。
- **完整性**：`tables.bins.sha256`、`tables.scorecard.sha256` 与 `manifest.sha256` 会在 load 时校验。它只防误改/截断，不防恶意同时改文件（无签名）；不要加载不可信来源的 artifact。

**错误类型（`score_new` 按输入校验顺序）**

| 情况 | 异常 / 关键属性 |
| --- | --- |
| 目录/文件缺失、manifest 坏 JSON、缺必需字段、sha 不符 | `ArtifactFormatError` |
| `schema_version` 不支持 | `ArtifactVersionError`（`.found`、`.supported`） |
| 缺原始特征列 | `MissingFeatureError`（`.missing_columns`，一次列全） |
| 非缺失原值映射不到训练箱（未见类别） | `UnseenCategoryError`（`.columns`、单列 `.column`、`.n_rows`、`.sample_values`、`.details`） |
| 训练无 missing 箱但新样本缺失、dtype 不符、重复列名、输入已有 `prob`/`score` | `ArtifactScoringError`（含 `.columns`/`.n_rows` 等） |
| `package_version` 与当前包不同 | 仅 `load_artifacts` 时 `UserWarning`，不抛错 |

以上异常均继承 `ScorecardArtifactError`（经它继承 `ScorecardConfigError`，同时是 `ValueError`/`AssertionError`）。`score_new` 校验顺序：重复列（结构）→ 缺列（`MissingFeatureError`，优先于未见）→ 已有输出列 / dtype 冲突 → 映射层（同层聚合所有列；未见优先于缺失无箱）；任何错误都**不返回部分结果**。0 行输入（列齐全）返回带 `prob`/`score` 空列的 DataFrame；单行同样可用。

---

## 6. 规则挖掘后处理（prune_rules）

默认关闭；打开的方式有两种：

```python
from syriskmodels.rule import prune_rules, rule_optimize

# 1) 单独对 rule_optimize 的返回做后处理
res = rule_optimize(df, stat_fn, *rules, prune=True, rule_bits=64.0)

# 2) 用一个已有的 result DataFrame
res2 = prune_rules(result, rule_bits=64.0, min_hit_bad=None, max_rules=None, mdl=True)
```

顺序：**覆盖下限**（`min_hit_bad`，hit_bad < 阈值剔除）→ **条数上限**
（`max_rules`，按选择顺序取前 N 条）→ **MDL 代理剪枝**（`mdl=True`）。返回**同列**、
顺序不变、索引重置的 DataFrame；`None` 透传；空表返回同列空表。
`rule_optimize(..., prune=False, min_hit_bad=None, max_rules=None)` 默认三件事都不做。

`rule_bits=64.0`（RIPPER 的 d=64 bits）。DL = `rule_bits·|S| + 规则覆盖编码成本 +
默认规则编码成本`；删一条规则的收益要超过 `rule_bits` 才删。细节见
`prune_rules` docstring。

Fisher 2×2 检验在 rule 分箱里**默认**走向量化 `vec`（无参数）；与 scipy 同口径
（差分 ≤1e-9）。底层 `rule_cut_search(..., fisher_backend='scipy')` 可用于 A/B 回退；
不要把 `fisher_backend` 当 woebin 的参数（它不接受）。

---

## 7. W3 缺陷修复（B-15 / B-16 / B-17）

- **B-15 确定性变量顺序**：`x_variable` / `woebin` / `woebin_ply` 不再用 `set`
  交集。`x=None` 时按 DataFrame 列序；显式 `x` 按用户给的顺序；全无效 `x` 回退到
  x_all（与旧语义一致）。列名不再随 `PYTHONHASHSEED` 变。
- **B-16 混合类型 object 列**：`np.unique` 排序会抛 `TypeError` 的 object 列
  （如 str + int）→ 转成字符串统一取值并 `logging.warn`（带变量名）；判据是「唯一值
  能否排序」，所以 int+float 这类可排序混合列**不**归一（原样）。
- **B-17 全好数据 lift**：坏样本全为 0 时 `lift` 列返回 NaN，不再发
  `RuntimeWarning: invalid value encountered in scalar divide`；非空正常数据不变。

---

## 8. scorecard_legacy 与弃用

- `syriskmodels.scorecard_legacy` 仍可 import、`woebin` 仍可调用（公开已发布模块路径）。
- W3 只在模块 docstring 加 `.. deprecated:: 0.4.0`，**零逻辑改动**。
- 生产代码不引用它：`test/test_legacy_isolation.py` 的 T-18 扫描 `src/**/*.py`
  （除它自己）不得出现 `scorecard_legacy`。
- **计划 0.6.0 起删除，待 1.0 评估**；新代码请用 `syriskmodels.scorecard`。
- 等价性 oracle 不是它：`test/test_binning_equivalence.py` 用的是内联 `Ref*` 类。

---

## 9. 开发与 worktree 约定

- `pyproject.toml` 的 `[tool.pytest.ini_options] pythonpath = ["src"]`：在 worktree
  里跑 `pytest` 会自动优先导入 **本 worktree** 的 `src/`。自己用 `python -c
  "import syriskmodels"` 时仍可能命主工作树（editable 的 `.pth` 是绝对路径）——
  自检请用 pytest，或 `PYTHONPATH=src`。
- **不要**在 worktree 里 `pip install -e .`：共享 venv（`~/.venvs/jep`）的 `.pth`
  只有一行，会把所有 worktree 指到最后一个安装。
- worktree 第一次进入需补 `test/*.csv.gz` 软链（指向主工作树的 `data/`）。
- 详见根 [`GIT_WORKFLOW.md`](../../GIT_WORKFLOW.md) 与
  [`AGENTS.md`](../../AGENTS.md) §3。

---

## 10. 常见失败路径

| 报错 | 可能原因 | 处理 |
| --- | --- | --- |
| `ScorecardConfigError` | 非法配置（`random_test_set=1.5` 等）/ target 缺失 / features 交集空 | 看报错字段；读 [ScorecardConfig 参数](#5-scorecardconfig-与-build_scorecard-管线) |
| `NoVariableSelectedError` | 初筛/趋势/stepwise/精调后无变量；看 `e.stage` | 放宽 `variable_iv_limit`、换特征、看 `e.n_before/n_after` |
| `NoSampleError` | 训练集或 OOT 为空 | 检查 `train_filter` / `oot_filter` / target 是否在 [0,1] |
| `StabilityConfigError` | periods/freq/n_periods 不唯一；base='train' 无 base_df；列缺失 | 对照 [稳定性监控](#3-稳定性监控stability) |
| `ValueError` from `stepwise_lr` | 非法枚举/NaN/单类/cv 每类样本不足 | 看消息里的字段名 |
| `ValueError` from `woe_spec` | unknown method / cap 与 none 同用 / strength 非法 | 对照 [WOE 平滑参数](#1-woe-平滑woe_spec) |
| 找不到 `ScorecardConfig` | 导入路径错 | `from syriskmodels import ScorecardConfig` 或 `from syriskmodels.contrib import ScorecardConfig` |
| `Hash of mutable type` 等 SQLite pickle 错误 | `ScorecardConfig` 含 `MappingProxyType`，不能直接 pickle（R-8） | 不必序列化 config；或将 `binning_kwargs` 先转 dict |

---

## 11. 规则学习与风险规则挖掘（`syriskmodels.rule_learning`）

本节是**独立的规则学习包**（`syriskmodels.rule_learning`）：`IREPLearner` /
`RIPPERLearner` 学正类合取规则，`RiskRuleMiner` 再把规则按风险 lift、单侧 Fisher
检验、BH-FDR、Wilson 区间、时间窗稳定性和可选的未来验证窗筛成风险规则。它与旧
`syriskmodels.rule` 的 `rule_optimize` / `prune_rules`（规则后处理）是两套 API，
不要混用。

### 11.1 最小用法

```python
from syriskmodels.rule_learning import RiskRuleMiner

m = RiskRuleMiner(
    target='bad', time_col='month', direction='both',  # 1=坏, 0=好
    window='M',                                        # pandas period 频率
    validation_windows=['2025-05'],                    # 可选，必须晚于所有学习窗
).fit(df)                                              # 返回 self
m.rules_               # 通过全部门槛的最终规则（DataFrame）
m.candidate_metrics_   # 两个方向最终 RuleSet 的全部规则 + drop_reason（筛选前）
m.window_metrics_      # 每候选 × 每学习窗（含不合格窗）
m.validation_metrics_  # 仅在指定 validation_windows 时存在，只含最终 rules_
m.get_rule(0)          # 与 rules_ 第 0 行对应的 Rule 对象
```

`direction='high'` 把 `bad=1` 当学习器的正类；`direction='low'` 把标签翻成
`good=1`（`1-y`）再学，但所有指标仍用原始 `bad` 标签计算。`algorithm` 默认
`'ripper'`，可设 `'irep'`；`learner_params` 原样透传（如 `{'random_state': 3}`）。
`target` 只接受 0/1，`feature_cols` 不得含 `target` / `time_col`；未指定时自动排除
这两列。

### 11.2 风险 lift 与基础门槛

对参与学习的行（指定 `validation_windows` 时为排除这些窗后的学习行）：

```text
N = 学习行数；overall_bad_rate = 学习行坏样本数 / N
rules：n = 命中行数；bad = 命中坏样本数；good = n - bad
rule_bad_rate = bad / n；support = n / N
risk_lift = rule_bad_rate / overall_bad_rate     # 不是坏样本占全部坏样本的比例
```

- **差方向 `high`**：`lift >= lift_high`（默认 **2.0**），且 `bad >= min_class_count`。
- **好方向 `low`**：`lift <= lift_low`（默认 **0.5**），且 `good >= min_class_count`。
- lift 阈值**含等号**；整体坏率为 0 或 1 时 risk lift 无定义，`fit` 直接抛 `ValueError`。
- 最小样本 `n >= max(min_rule_count, ceil(min_support * N))`，默认
  `min_rule_count=30`、`min_support=0.005`。
- `p_value` 为单侧 Fisher：high 用 `greater`，low 用 `less`；
  `is_significant = (q_value <= alpha)`（默认 `alpha=0.05`）；
  `ci_low` / `ci_high` 是**坏率**的 Wilson 区间（不是 lift 的区间，默认
  `ci_level=0.95`）。
- `drop_reason` 依次按 `min_sample` → `min_class_count` → `lift` →
  `not_significant` → `not_stable` 取第一个未通过的门槛；`passed` 表示全部通过。
  最终 `rules_` 是 `candidate_metrics_` 中 `passed=True` 的子集（再按方向限额）。

### 11.3 单调约束（非常重要）

一条规则内**每个特征最多出现一个条件**（按特征计，不按 op 计）。数值特征只能
取**单侧阈值** `x <= t` 或 `x > t`，不能在同一条规则中同时使用两个阈值表达
`x > a AND x <= b` 的 `[a, b)` 区间；`isna` 与类别 `== v` 也视为使用了该特征。
候选条件枚举仍给出每个阈值的两侧方向，由生长过程二选一；该约束对 IREP 与 RIPPER
都生效。

### 11.4 BH-FDR 检验族与选择偏差

- 一次 `RiskRuleMiner.fit` 把**两个方向学习器最终 `RuleSet.rules` 的全部规则**合并
  后，做**一次** BH-FDR；检验族包含之后可能因最小样本、lift、显著性、稳定性被筛掉
  的候选，但不包含学习过程中丢弃/被 MDL 回删的草稿规则。每个方向内部单侧 Fisher
  的 `direction` 按该候选的方向取 `high`/`low`。
- 因此 `candidate_metrics_` 里的 `q_value` 不依赖 `min_*` / lift 门槛，也不因
  `max_rules_per_direction` 截断而改变；`candidate_metrics_` 保留筛选前全部候选。
- **选择偏差警告**：规则与 p/q 值使用同一批数据搜索而来。显著只表示「在这批数据上
  值得作为候选」，**不是独立确证**，不能当作效应量或上线依据；`validation_windows`
  也仍只是留出检验的一部分，最终需独立数据 / 后续 OOT 验证（且 `validation_windows`
  不参与规则选择）。

### 11.5 时间窗稳定性

`time_col` 先转 datetime，再按 `window`（pandas period 频率，如 `'M'`、`'Q'`）转
成学习期，窗按时间升序。`window_metrics_` 保留**所有候选规则 × 所有学习窗**的
`n,bad,good,bad_rate,lift,eligible,threshold_pass,reverse_window`。每窗 `lift` 的分母
是**当窗**全样本坏率（不是全局 base）。

- **合格窗 `eligible`**：该窗命中数 `n >= min_window_count`（默认 30）**且**该窗整体
  坏率严格在 `(0, 1)`。窗大盘坏率为 0 或 1 时 `lift` 记 NaN、`eligible=False`，不计入
  后续计数。
- **达标窗**：high `lift_w >= lift_high`；low `lift_w <= lift_low`。
- **反向窗**：high `lift_w <= lift_low`；low `lift_w >= lift_high`（到达反方向阈值）。
- **`is_stable`**：合格窗数 `n_windows >= min_windows`（默认 3），达标比例
  `n_pass_windows / n_windows >= min_window_pass_ratio`（默认 2/3），且
  `n_reverse_windows == 0`。不足时 `is_stable=False`、`stability_note` 说明原因，
  最终门槛 `drop_reason='not_stable'`。所有窗的门槛都包含等号。

### 11.6 未来验证窗 `validation_windows`

- 传入标签（如 `['2025-05']`，`window='M'`）必须**确实出现在数据中**，且**严格晚于
  所有学习窗**（即晚于学习窗的最大 period）；不能留出后没有学习行；空列表非法，
  均抛 `ValueError`。`validation_windows` 为 `None` 时不强制留出，验证指标为 `None`。
- 验证窗的行在**候选生成之前**就被移除：不参与候选规则、学习、support/lift、Fisher
  检验族与稳定性；因此同一学习数据加不加验证行，`candidate_metrics_` /
  `window_metrics_` / `rules_` 必须相同。验证只对**通过全部筛选（含每方向 K 截断）
  的最终 `rules_`** 计算，不用于回选规则。
- `validation_metrics_` 列：`rule_id, val_n, val_bad, val_bad_rate, val_lift,
  val_p_value, val_usable, val_note`。`val_lift = 验证命中坏率 / 验证集大盘坏率`
  （所有指定验证窗合并后的全部验证行）；`val_p_value` 仍为按候选方向的单侧 Fisher。
- 当验证集大盘坏率为 0/1、验证窗无命中、或命中目标类计数 `< min_class_count` 时，
  `val_usable=False`、`val_lift` 记 NaN（该行保留，`val_note` 说明原因），不会把
  不可用的验证数当成有效 lift。验证窗只报告，不改变 `rules_`。

### 11.7 输出与排序

`rules_` 的必需列为 `direction, rule_id, rule, conditions, n, support, bad, good,
bad_rate, lift, p_value, q_value, ci_low, ci_high, is_significant, n_windows,
n_pass_windows, n_reverse_windows, is_stable, stability_note, passed`。
排序：high 按 `lift` 降序，low 按 `lift` 升序；同方向同 lift 按 `q_value`、`rule_id`
升序；`direction='both'` 时先 high 后 low。`max_rules_per_direction=K` 在通过全部门槛
之后的每个方向**各取前 K 条**（不是合计 K），不改变 `candidate_metrics_` 或任何 q。

可运行示例：[07_rule_learning.py](examples/07_rule_learning.py)（IREPLearner /
RIPPERLearner 各一次 + RiskRuleMiner 的 high/low、分窗、p/q、CI、稳定性与
validation_windows）。各函数签名与返回列见 [API 参考](04-api-reference.md)。
