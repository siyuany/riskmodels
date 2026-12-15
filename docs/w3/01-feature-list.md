# W3 功能清单

> **「引入」列**：`W3` = 2026-12 这一批开发线（0.4.0 正式发布）的能力，
> 源码当前 `__version__ == 0.4.1`；`W0–W2` = 更早已有。
> **默认不翻转**：W3 全部新能力都是 **opt-in**，默认路径与 0.3.1 逐位一致；
> 把默认改成新行为的 Phase 5 留待后续，**本轮没做**。

## 1. 分箱（`syriskmodels.scorecard`）

| # | 能力 | 默认 | 入口 / 关键参数 | 引入 | 说明 |
| --- | --- | --- | --- | --- | --- |
| 1 | **WOE 平滑** `woe_spec` | 关（`woe_spec=None` → `method='none'`） | `woebin(..., woe_spec=WOESpec(...) 或 dict)`；字段 `method`（`'none'`/`'pseudo_count'`）、`strength=1.0`、`cap=None`、`in_search=None`（auto）、`min_bin_count=0`、`drop_empty_bins=False` | W3 | `pseudo_count` 时 WOE/IV 按伪计数定义改写，小箱/空箱不再被 ε 规则带偏；默认 none 逐位不变。详见 [使用说明 §WOE 平滑](03-usage-guide.md#1-woe-平滑woe_spec) |
| 2 | **验证集感知分箱 / valid gate** | 关（`valid=None`） | `woebin(..., valid=df 或 dict, valid_spec=ValidSpec(...) 或 dict)`；`ValidSpec` 18 字段默认值见 [API 参考](04-api-reference.md#validspec)；`woebin_valid_report(...)` 出 23 列报告 | W3 | 用验证集做一次性确认（`max_valid_checks=2`，`valid_min_rows=500`，`min_bins=2`）；`gate_criterion='joint_gate'`（`min_iv` 实验）；`psi_mode` 默认 `post_merge`；状态 `OK/COARSENED/UNSTABLE/SKIPPED/NO_VALID`；`valid=None` 逐位不变 |
| 3 | **稳定性约束分箱** | 关（`valid=None` 时整段忽略；给 valid 时 `psi_mode` 默认 `post_merge`） | `valid_spec` 的 `psi_mode`（`none`/`post_merge`/`hard`/`soft`）、`psi_soft=0.10`、`psi_hard=0.25`、`psi_threshold='fixed'/'auto'`、`psi_lambda=1.0` | W3 | 跨期 PSI 约束（复用 `evaluate.psi`）；默认 `post_merge` 只在 PSI > 0.10 时合并；`none` 只出报告；不可满足 → `UNSTABLE`；不改默认分箱 |
| 4 | **规则分箱的 Fisher 2×2 向量化** | 开（内部默认 `fisher_backend='vec'`） | `methods=[..., 'rule']` 的内核自动走向量化；底层 `rule_cut_search(..., fisher_backend='scipy')` 可做 A/B 回退 | W3 | 与 `scipy.stats.fisher_exact` 同一双侧口径（差分测试 ≤1e-9）；不新增公开 API 参数 |
| 5 | **确定性变量顺序**（B-15） | 生效（缺陷修复） | `woebin` / `woebin_ply` / `x_variable` | W3 | 去掉 `set` 的交集序：同一输入在不同 `PYTHONHASHSEED` 下输出列序稳定（`x=None` 用 DataFrame 列序；显式 `x` 用用户顺序） |
| 6 | **混合类型 object 列**（B-16） | 生效（缺陷修复） | `woebin` 的列预处理 | W3 | 只有「唯一值不可排序」的 object 列才转成字符串并 `logging.warn`（带变量名）；`int+float` 这类可排序混合列**不**归一 |
| 7 | **全好数据 lift 守卫**（B-17） | 生效（缺陷修复） | `binning_format` / `sc_bins_to_df` 路径 | W3 | 全好样本（坏样本为 0）时 `lift` 为 NaN，不再发 `RuntimeWarning`；非空正常数据的 lift 不变 |
| 7b | **类别列无切点单箱**（B-18） | 生效（缺陷修复） | `woebin(..., methods=[..., 'rule'])` 的类别列无切点路径 | W3 | `binning_breaks` 输出单箱（观测类别按 `str` 排序后用 `'%,%'` 拼接），不再返回空表；`woebin_ply` / `sc_bins_to_df` 可用；数值分支不变 |

## 2. 建模（`syriskmodels.models`）

| # | 能力 | 默认 | 入口 / 关键参数 | 引入 | 说明 |
| --- | --- | --- | --- | --- | --- |
| 8 | **`stepwise_lr` 的新目标 `auc_paired` + beam search** | 关（`objective='legacy'`, `search='greedy'`, `beam_width=1`） | `stepwise_lr(..., objective='auc_paired', n_repeats=1, alpha=0.05, min_delta=0.001, search='greedy'|'beam', beam_width=1, max_steps=100, random_state=0, return_trace=False)` | W3 | 候选 vs 现任的**折级配对 AUC 差**（重复分层 K 折）、Holm 校正、`min_delta` 地板；beam 宽度默认 1（=贪心）；`return_trace=True` 返回三元组。默认 legacy 路径逐位不变 |

## 3. 跨时间稳定性监控（`syriskmodels.stability`）

| # | 能力 | 默认 | 入口 / 关键参数 | 引入 | 说明 |
| --- | --- | --- | --- | --- | --- |
| 9 | **稳定性监控** | 不启用（`StabilityConfig` 需要显式传入） | `StabilityConfig(time_col=..., periods=\|freq=\|n_periods=...)`、`compute_stability(df_scored, bins, cfg, base_df=None)`、`slice_periods`、`write_monitor_report` | W3 | 按时间切期，输出 `summary/psi_detail/alerts`；告警级别 `ok/warn/alert/insufficient_sample`；默认 `psi_warn=0.10`, `psi_alert=0.25`, `min_period_size=200`, `monitor_variables=True`；不改分箱、不改模型，「只观测」 |
| 10 | **pipeline 里的稳定性（S15）** | 关（`ScorecardConfig.stability=None`） | `ScorecardConfig(..., stability=StabilityConfig(...), monitor_output_dir='dist')` | W3 | stability 非 None 才在 S15 调 `compute_stability`，结果进 `artifacts.stability`，并把 `monitor.json` 写到 `monitor_output_dir/stability/<run_id>/`；`target_col` 默认继承 `ScorecardConfig.target`；默认 None 零文件变化 |

## 4. 评分卡管线（`syriskmodels.contrib`）

| # | 能力 | 默认 | 入口 / 关键参数 | 引入 | 说明 |
| --- | --- | --- | --- | --- | --- |
| 11 | **`ScorecardConfig` + `run_pipeline` 阶段化** | 新入口，可用旧调用；`build_scorecard` 仍可用 | `ScorecardConfig(...)`（frozen）、`run_pipeline(df, cfg, *, consistency_fn=None, binning_fn=None)`、`ScorecardArtifacts`、`SplitResult` | W3 | S1–S16 阶段函数可单测；`build_scorecard` 变成薄适配器，旧 21 参数顺序/默认值不变、末尾追加 `config`，**返回 `ScorecardArtifacts`**（旧为 None） |
| 12 | **不再默认写回入参 df** | `mutate_input=False`（新默认） | `ScorecardConfig(mutate_input=True)` 才恢复旧行为（`DeprecationWarning`） | W3 | 旧行为会把 `_train_test_flag_`/`_rand_`/`prob`/`score` 4 列写进调用方 `sample_df`；现在用 `artifacts.scored_sample`。**这是 W3 的 L2 行为变化** |
| 13 | **可关闭绘图、可选 Excel** | `plot_dir='pic'`（同旧默认） | `ScorecardConfig(plot_dir=None)` 不建 `pic/`；`output_excel_file=None` 不写 Excel | W3 | 旧调用默认仍在 CWD 写 `pic/`；要关就显式给 `plot_dir=None` |
| 14 | **变量被筛空时的明确错误** | 抛 `NoVariableSelectedError`（*ScorecardConfigError* 子类，亦为 `AssertionError`/`ValueError`） | `ScorecardConfigError`、`NoVariableSelectedError(stage, n_before, n_after)`、`NoSampleError` | W3 | 取代旧实现里在 `evaluate.gains_table` 的 `AttributeError: 'GoodCnt'`；`stage ∈ {initial_filter, trend_consistency, stepwise, finetune}` |
| 15 | **报告写出层** | 自动（用配置路径） | `contrib.report.write_excel(artifacts, path)`（7 个 sheet 同名同布局）、`write_woe_plots(bins, selected_variables, plot_dir)` | W3 | sheet：`样本统计`、`WOE分析`、`IV分析`、`模型表达`、`模型评估`、`PSI分析`、`Swap分析`（最后一项仅在 `compare_model_fields` 非空时出现） |
| 16 | **`ScorecardConfig` 校验与异常** | 打开 config 时 | `ScorecardConfigError`（同时是 `AssertionError` 和 `ValueError`）、`__post_init__` 校验、`to_legacy_kwargs()` | W3 | 旧裸 `assert` 在 `python -O` 下失效的问题也一起修了；非法值抛 `ScorecardConfigError` |

## 5. 规则挖掘（`syriskmodels.rule`）

| # | 能力 | 默认 | 入口 / 关键参数 | 引入 | 说明 |
| --- | --- | --- | --- | --- | --- |
| 17 | **规则后处理 `prune_rules`** | 关（`rule_optimize(..., prune=False)`） | `prune_rules(result, *, rule_bits=64.0, min_hit_bad=None, max_rules=None, mdl=True)`；`rule_optimize(..., prune=False, rule_bits=64.0, min_hit_bad=None, max_rules=None)` | W3 | 覆盖下限 → 条数上限 → MDL 代理剪枝；返回同列、保持原顺序；`None` 透传 |

## 6. 兼容与开发工具

| # | 项 | 说明 | 引入 |
| --- | --- | --- | --- |
| 18 | **`scorecard_legacy` 弃用标注** | 只在模块 docstring 加 `.. deprecated:: 0.4.0`；**零逻辑改动**；计划 **0.6.0 起删除，待 1.0 评估**；`test/test_legacy_isolation.py` 钉住「可导入且生产代码零引用」 | W3 |
| 19 | **worktree 里 pytest 优先导入本 worktree 的 src** | `pyproject.toml` 的 `[tool.pytest.ini_options] pythonpath = ["src"]`；`GIT_WORKFLOW.md` §3/§9 补自检与禁止 `pip install -e .`（共享 venv 的 `.pth` 是绝对路径） | W3 |
| 20 | **验收数据生成器** | `tools/gen_w3_data.py`、`test/support/w3_data.py`、`test/w3_data/expected_fingerprints.json`（供测试/验收用，不是公开 API） | W3 |

## 默认行为变化一览（升级前必读）

| 变化 | 旧（0.3.1） | 新 | 怎么恢复旧行为 |
| --- | --- | --- | --- |
| `build_scorecard` 写回入参 df | 一定写回 4 列 | 默认不写回 | `ScorecardConfig(mutate_input=True)`（发 `DeprecationWarning`） |
| `build_scorecard` 返回值 | `None` | `ScorecardArtifacts` | 忽略返回值即可（旧调用不受影响） |
| 变量筛空 | 下游 `AttributeError` | `NoVariableSelectedError`（带 `stage`） | 无法恢复旧异常；改捕获 `NoVariableSelectedError`（也是 `AssertionError`） |
| `build_scorecard` 参数非法 | 裸 `AssertionError` | `ScorecardConfigError`（`AssertionError` + `ValueError` 双继承） | 旧 `except AssertionError` 仍生效 |
| `build_scorecard` 的 stdout | 10 处 `print` | 保留 3 条 console 摘要，其余走 `logging.info`（默认 level=ERROR 不可见） | — |
| 变量顺序（B-15） | 随 `PYTHONHASHSEED` 变 | 稳定（输入顺序） | — |
| `woebin` 混合 object 列 | 可能 `TypeError` | 不可排序的唯一值 → 转 str 并告警 | 可排序混合列（如 int+float）不动 |

**未实现 / 未翻默认（不要按已生效理解）**：

- W3 **Phase 5 默认翻转**（WOE 平滑、auc_paired、valid gate 改成默认）——留待后续独立审批，本批未做。
- `valid gate` / 稳定性约束分箱的细节见 [使用说明](03-usage-guide.md) 与 [API 参考](04-api-reference.md)（以 `woebin` 最终签名与源码为准）。
