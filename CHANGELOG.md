# Changelog

本项目版本号以 `pyproject.toml` 的 `project.version` 与
`src/syriskmodels/__init__.py` 的 `__version__` 为准。本文件从 0.4.0 开始记录。

## [0.4.1] - 2026-12-15

0.4.0 的 P0 热修：修复多变量 valid gate 的 attrs 让下游拼接崩溃的问题，
并让 `psi_threshold='auto'` 的实际生效阈值可读。无新 API、无默认值翻转。

### Fixed

- **多变量 valid gate → `sc_bins_to_df` / `woebin_plot` / `build_scorecard` 抛
  `ValueError`**：`bins[var].attrs['valid_report']` 原先是 DataFrame，
  `pd.concat` 比较 attrs 时报 `The truth value of a DataFrame is ambiguous`
  （单变量不触发；`woebin_ply` / `woebin_psi` / `woebin_valid_report` 正常）。
  现在 `attrs['valid_report']` 是 `list[dict]`、`attrs['valid_spec']` 是原生
  dict（`ValidSpec.parse` 可读回）；`sc_bins_to_df`、`woebin_plot` 与
  `build_scorecard(..., binning_kwargs={'valid': ...})` 的透传路径恢复；
  `woebin_valid_report` 仍正常读取。分箱结果与 23 列报告契约不变。
- **`psi_threshold='auto'` 生效阈值可见**：`woebin_valid_report` 的 `psi_soft`
  列在 auto 时改为实际生效的 bootstrap 阈值（fixed 时等于配置值）；
  `report.attrs['psi_soft_effective']`（`{variable: float}`）与
  `bins[var].attrs['psi_soft_effective']` 提供同值；
  `report.attrs['spec'].psi_soft` 仍是配置值 0.10。
- 示例 `docs/w3/examples/02_valid_gate.py` 补 `sc_bins_to_df` / `woebin_plot`
  下游调用；`test/test_valid_binning.py` 与
  `test/test_build_scorecard_contract.py` 补多变量 valid gate → 下游 / auto
  阈值的回归。

### Validation

- `PYTHONPATH=$PWD/src ~/.venvs/jep/bin/python -m pytest test/ -q` → 835 passed, 4 warnings, exit 0。
- `PYTHONPATH=$PWD/src ~/.venvs/jep/bin/python -m pytest test/test_docs_consistency.py -q` → 10 passed。
- 版本：`pyproject.toml`、`src/syriskmodels/__init__.py` 与 `import syriskmodels`
  均为 0.4.1。

## [0.4.0] - 2026-12-14

W3 发布：新增 WOE 平滑、验证集感知分箱与稳定性约束、stepwise 新目标/beam、
跨时间稳定性监控、评分卡管线配置化与规则挖掘增强。

**兼容性总则**：W3 新能力默认 **opt-in**；默认路径与 0.3.1 的既有输出逐位一致
（旧 golden 14 条、equivalence 446 条、已知 bug 回归等保持通过）。
**Phase 5 的默认翻转（把 WOE 平滑 / `auc_paired` / valid gate 改成默认）留待后续，
本轮未做。** 升级前请先读下面的 L2 行为变化。

### Added

- **WOE 平滑**：`woebin(..., woe_spec=WOESpec(...) 或 dict)`。字段 `method`
  （`'none'`（默认）/`'pseudo_count'`）、`strength=1.0`、`cap=None`、
  `in_search=None`、`min_bin_count=0`、`drop_empty_bins=False`；新增
  `WOESpec`/`WOEResult`/`compute_woe_iv` 公开导出；默认 `woe_spec=None` 等价
  `method='none'`，旧输出不变。
- **验证集感知分箱（valid gate）**：`woebin(..., valid=None, valid_spec=None)`；
  `valid` 支持 DataFrame 或 `{window: DataFrame}`，`valid_spec` 接受 `ValidSpec`
  或 dict。`ValidSpec` 支持 IV（`iv_ratio_min=0.5`）、PSI、trend（Spearman
  `trend_min=0.8`）联合门，`max_valid_checks=2`（上限 5），`min_bins=2`，
  `valid_min_rows=500`，`valid_role='validation'|'oot'`，`unstable_policy=
  'flag'|'status'`。新增 `ValidSpec` 与 `woebin_valid_report(...)`，报告 23 列
  （含 `psi_mode/psi_soft/psi_hard/psi_window/merges/psi_before/psi_after`）、
  `variable/window` 排序与 `.attrs['spec']`；多窗口取最差 PSI。`valid=None`
  （默认）不启用、不读验证集、输出逐位不变。
- **稳定性约束**：`valid_spec` 的 `psi_mode='none'|'post_merge'|'hard'|'soft'`
  （给 valid 后默认 `post_merge`）、`psi_soft=0.10`、`psi_hard=0.25`、
  `psi_threshold='fixed'|'auto'`（固定种子 bootstrap 校准 `psi_soft`）、
  `psi_lambda=1.0`、`psi_include_special=False`。PSI 复用 `evaluate.psi`；
  状态为 `OK/COARSENED/UNSTABLE/SKIPPED/NO_VALID`；不可满足时 `UNSTABLE` 并
  `UserWarning`。`hard/soft` 的候选级约束只对 tree 内核、单窗口且 search 期
  未启用 WOE 平滑时生效；chi2 与多窗口只走 `post_merge` 兜底。`bootstrap`/
  `crossfit` 字段仅保留校验，尚未实现统计计算。
- **stepwise 新目标与 beam**：`stepwise_lr(..., objective='auc_paired'|'legacy',
  n_repeats=1, alpha=0.05, min_delta=0.001, search='greedy'|'beam',
  beam_width=1, max_steps=100, random_state=0, return_trace=False)`。默认
  `legacy`/`greedy`；`beam_width=1` 等价 greedy。
- **跨时间稳定性监控**：新增 `StabilityConfig`、`compute_stability`、
  `slice_periods`、`write_monitor_report`；支持 `time_col` 与
  `periods`/`freq`/`n_periods`，输出 `summary/psi_detail/alerts`，告警级别
  `ok/warn/alert/insufficient_sample`。`ScorecardConfig.stability` 默认 None；
  非 None 时才在 pipeline S15 计算并写 `monitor.json`，结果在
  `artifacts.stability`。
- **评分卡管线配置化**：新增 `ScorecardConfig`（frozen）、`run_pipeline`、
  `ScorecardArtifacts`、`SplitResult`、`ScorecardConfigError`、
  `NoVariableSelectedError`、`NoSampleError`；`build_scorecard` 末尾追加
  `config` 参数并返回 `ScorecardArtifacts`；新增报告层
  `write_excel(artifacts, path)`（7 个 sheet）与
  `write_woe_plots(bins, selected_variables, plot_dir)`；`plot_dir=None` 可关闭
  画图，`output_excel_file=None` 可不写 Excel。
- **规则挖掘**：新增 `prune_rules(result, *, rule_bits=64.0, min_hit_bad=None,
  max_rules=None, mdl=True)`；`rule_optimize(..., prune=False, rule_bits=64.0,
  min_hit_bad=None, max_rules=None)`（默认 `prune=False`）。`rule` 分箱的
  Fisher 2×2 内核默认使用向量化后端（`fisher_backend='vec'`），并在
  `rule_cut_search` 保留 `fisher_backend='scipy'` 回退用于 A/B。
- **验收/测试数据工具**：`tools/gen_w3_data.py`、`test/support/w3_data.py`、
  `test/w3_data/expected_fingerprints.json`（测试与验收用，非公开 API）。
- **文档体系**：`README.md` 的 W3 功能概览；`docs/README.md` 索引与
  `docs/w3/01-feature-list.md` 到 `06-examples.md`，5 个真实数据示例
  （WOE 平滑、valid gate、auc_paired、stability、ScorecardConfig）；图表及生成
  脚本、性能数据副本在 `docs/w3/assets/`、`docs/w3/perf-data/`。

### Changed

- **L2 行为变化 — `build_scorecard` 返回值**：由 `None` 改为返回
  `ScorecardArtifacts`。忽略返回值的老调用仍可运行；需要样本分数请用
  `artifacts.scored_sample`。旧 21 个参数顺序与默认值不变，仅末尾追加
  `config=None`。
- **L2 行为变化 — 不再默认写回入参 df**：`ScorecardConfig.mutate_input`
  默认 `False`，不再把 `_train_test_flag_`、`_rand_`、`prob`、`score` 写进调用方
  `sample_df`；`ScorecardConfig(mutate_input=True)` 可恢复旧行为（发
  `DeprecationWarning`）。
- **L2 行为变化 — 校验与空变量错误**：`build_scorecard` 参数非法抛
  `ScorecardConfigError`（同时继承 `AssertionError` 与 `ValueError`）；变量被
  筛空抛 `NoVariableSelectedError`（带 `stage`），不再在下游出现
  `AttributeError: 'GoodCnt'`。旧 `except AssertionError` 仍可捕获。
- `build_scorecard` 的 stdout 从 10 处 `print` 收敛为 3 条 console 摘要，其余
  走 `logging.info`（默认 level=ERROR 不可见）。
- **B-15 确定性变量顺序**：`woebin` / `woebin_ply` / `x_variable` 去掉 `set`
  的交集序，输出列序不再随 `PYTHONHASHSEED` 变化；`x=None` 用 DataFrame 列序，
  显式 `x` 用用户顺序。
- **B-16 混合类型 object 列**：只对「唯一值不可排序」的 object 列转字符串并
  `logging.warn`（带变量名）；`int+float` 这类可排序混合列不再被归一。
- **B-17 全好数据 lift 守卫**：全好样本（坏样本为 0）的 `lift` 为 NaN，不再发
  `RuntimeWarning`；非空正常数据的 lift 不变。
- **B-18 类别列无切点单箱**：类别列无可分切点时，`binning_breaks` 输出一箱
  （`bin_chr` 为观测类别按 `str` 排序后以 `'%,%'` 拼接的标签），不再返回 0 行
  空表 / 让 `woebin_ply`、`sc_bins_to_df` 报错；数值分支与既有切分语义不变。
- **规则 Fisher 向量化**：默认 `rule` 分箱走 vec 后端；与 scipy 双侧口径差分
  ≤1e-9。`rule_cut_search(..., fisher_backend='scipy')` 可回退。
- `scorecard_legacy` 仅在模块 docstring 加 `.. deprecated:: 0.4.0`，零逻辑改变；
  计划 0.6.0 起删除，待 1.0 评估。
- `pyproject.toml` 的 pytest 配置 `pythonpath = ["src"]`（worktree 里优先导入
  本 worktree 源码）；`GIT_WORKFLOW.md` 补充相应自检。

### Fixed

- B-15 变量顺序不确定、B-16 可排序混合 object 列误判、B-17 全好样本
  `RuntimeWarning`、B-18 类别列无切点空表（详见上方 Changed）。
- `build_scorecard` 空变量场景的下游 `AttributeError` 改为可操作的
  `NoVariableSelectedError`；参数校验不再依赖 `python -O` 下会失效的裸 `assert`。
- `base='train'` 的 S15 稳定性基准期改用已打分训练子集（补回归）。
- 规则分箱 Fisher 2×2 检验在大量候选下的性能问题（向量化，见下）。

### Performance

- 规则 Fisher 向量化：133 张 2×2 表 0.099193 → 0.008775 s（**11.30×**）；最差
  端到端 0.194126 → 0.100568 s（1.93×），默认端到端 0.117732 → 0.097547 s
  （1.21×）。
- `valid`/`valid_spec` 是 opt-in 成本：post_merge 约为 `valid=None` 的
  1.10–1.18×；`valid=None` 默认路径保持与 0.3.1 逐位一致！
- `woe_spec.pseudo_count` 在预注册预算内（3/3 场景），相对关闭平滑有 0~+16%
  额外开销（默认 none 不变）。
- `stepwise_lr(objective='auc_paired')` 是质量改进不是速度改进：`n_repeats=2`
  比 legacy 慢 9–21%（默认 `n_repeats=1` 更快，0.45–0.53×）；`beam_width=3`
  约 3.1–3.7×。
- 完整数字与来源：`docs/w3/05-performance.md` 与 `docs/w3/perf-data/`
  （包括 `bench_recheck_20261214.json`、`w3_rule_fisher_*.json`、
  `w3_stepwise_*.json`、`w3_woe_smoothing_after.json`、`w3_valid_after.json`）。

### Documentation & tests

- 文档入口：`README.md` → `docs/README.md`；功能清单
  `docs/w3/01-feature-list.md`，快速开始 `docs/w3/02-quickstart.md`，
  使用说明 `docs/w3/03-usage-guide.md`，API `docs/w3/04-api-reference.md`，
  性能 `docs/w3/05-performance.md`，示例 `docs/w3/06-examples.md`。
- 版本升级指引：`docs/releases/0.4.0.md`。
- 验证回归：全量 `pytest test/ -q`、`test_binning_equivalence.py` 446 条
  （`-W error::RuntimeWarning`）、`test_golden_binning.py` 14 条；测试数据/
  指纹见 `test/support/w3_data.py` 与 `test/w3_data/expected_fingerprints.json`。
- **未实现 / 未翻默认**：Phase 5 默认翻转留待后续；`ValidSpec.bootstrap` 与
  `crossfit` 仅保留字段校验，未实现统计计算。
