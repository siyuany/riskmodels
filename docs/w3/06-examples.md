# 示例总览

全部示例使用**仓库里真实数据**（内置 `load_germancredit()` / `load_creditcard()`）或
固定生成规则的合成数据，**成功时退出码 0**；失败会抛错（非 0）。不需要下载外部数据。

## 怎么跑

在仓库根目录：

```bash
# 单个
PYTHONPATH=src ~/.venvs/jep/bin/python docs/w3/examples/01_woe_smoothing.py

# 全部（每跑完一个回显 exit 码）
bash docs/w3/scripts/run_examples.sh
```

> 在 worktree 里用 `PYTHONPATH=$PWD/src`；`pytest` 由 `pythonpath=["src"]` 自动处理。
> 不要在没有 `PYTHONPATH` 的情况下直接 `python -c "import syriskmodels"`（editable
> .pth 会指向主工作树）——见 [使用说明 §9](03-usage-guide.md#9-开发与-worktree-约定)。

## 七个示例（对应验收的七个覆盖点）

| 文件 | 覆盖能力 | 数据 | 它演示了什么 |
| --- | --- | --- | --- |
| [01_woe_smoothing.py](examples/01_woe_smoothing.py) | **WOE 平滑** `woe_spec` / `WOESpec` | germancredit 1000×20 | 默认 legacy 与 `pseudo_count` 的 IV / WOE 差异；`bins[var].attrs['search_iv']`；`woe_spec=None` 不变 |
| [02_valid_gate.py](examples/02_valid_gate.py) | **valid gate** `valid` / `valid_spec` | germancredit | 用验证集确认训练分箱（`OK/COARSENED` 等状态）；`woebin_valid_report` 报告；`psi_mode` 约束 |
| [03_stepwise_auc_paired.py](examples/03_stepwise_auc_paired.py) | **stepwise** `auc_paired` / `beam` | germancredit → WOE | `objective='auc_paired'`、`return_trace=True` 的 16 列 trace、`search='beam'` + `beam_width=2` |
| [04_stability_monitor.py](examples/04_stability_monitor.py) | **stability** | germancredit + 合成 `apply_month` | 4 期 `compute_stability` 的 `summary`（auc/psi/level）；`write_monitor_report` 产 `monitor.json` |
| [05_scorecard_config.py](examples/05_scorecard_config.py) | **ScorecardConfig / build_scorecard 管线** | germancredit | `ScorecardConfig` → `build_scorecard(df, None, ..., config=cfg)` → `ScorecardArtifacts`；`plot_dir=None`；7/6 个 sheet；`to_legacy_kwargs()` |
| [06_artifact_roundtrip.py](examples/06_artifact_roundtrip.py) | **模型交付闭环** `save_artifacts` / `load_artifacts` / `score_new` | germancredit | 训练→保存 4 件→`subprocess` 新进程加载→无 target 新样本打分；`prob`/`score` 与 `scored_sample` 对齐；缺列 `MissingFeatureError`；不存 pickle |
| [07_rule_learning.py](examples/07_rule_learning.py) | **IREP/RIPPER 规则学习 + RiskRuleMiner** | 合成（5 个月 × 200 行） | IREPLearner、RIPPERLearner 各学一条规则；RiskRuleMiner 的 `direction='both'`、`window='M'` 分窗、lift、p/q、Wilson CI、时间窗稳定性、`validation_windows` |

另外：旧 `rule.py` 的规则后处理等 `docs/w3/examples/` 未单独示例的能力，在
[使用说明](03-usage-guide.md) 里有最小代码段；不在此重复。新 `rule_learning` 的
口径见 [使用说明 §11](03-usage-guide.md) 与 [API 参考](04-api-reference.md)。

## 每个示例的断言（跑通的口径）

- **01**：`pseudo_count` 对至少一个变量的 WOE 改动 >0.01；不传 `woe_spec` 时
  `attrs` 没有 `woe_spec` 项；开了 `pseudo_count` 时 `attrs['search_iv'] == 'pseudo_count'`。
- **02**：带 `valid` 的 `woebin` 返回 bins 列集合/结构不变；`woebin_valid_report`
  的列为 `REPORT_COLUMNS`（23 列）；报告里 `status` 与 `action` 可读。
- **03**：`trace` 16 列；`selected` 非空（本数据上为 `['duration.in.month_woe']`）；
  `beam_width=2` 也返回 16 列 trace。
- **04**：`report.summary` 4 行、`level ⊆ {ok,warn,alert,insufficient_sample}`；
  `monitor.json` 存在且 `suite == 'stability'`、`len(payload['summary']) == 4`。
- **05**：`artifacts` 是 `ScorecardArtifacts`；`excel_path` 存在；`plot_dir=None` 时
  没有 `pic/`；`perf` 3 行；sheet 名等于 6 个（无 compare_model_fields）；`to_legacy_kwargs()` 20 键。
- **06**：`save_artifacts` 产固定 4 件且无 `.pkl`；`load_artifacts` 后 `coef` 无 `const`；
  新进程 `load_artifacts → score_new` exit 0；输入无 target、额外 `customer_id` 保留；
  `prob`/raw score allclose≤1e-12、舍入后 `score` 精确相等；缺列抛
  `MissingFeatureError(.missing_columns)`；加载后的 `bins.attrs` 没有 `valid_report`。
- **07**：IREPLearner、RIPPERLearner 各学出 1 条规则且训练集预测全对；
  RiskRuleMiner(`direction='both'`) 最终 2 条规则（high 在前、low 在后），high
  `lift >= 2.0`、low `lift <= 0.5`；两条都 `n_windows=4`、`n_pass_windows=3`、
  `n_reverse_windows=0`、`is_stable=True`；`window_metrics_` 为 2 规则 × 4 窗；
  `validation_metrics_` 2 行且 `val_usable` 全 True；p/q、CI、`get_rule` 可读。

## 示例输出样例（实际跑出来的）

```text
# 01 → 只看结尾
OK: woe_spec=None 仍是 legacy；pseudo_count 的 search_iv = pseudo_count

# 02
status counts: {'OK': 9, 'UNSTABLE': 6, 'COARSENED': 5}
OK: valid gate 报告 = {'OK': 9, 'UNSTABLE': 6, 'COARSENED': 5} ；valid=None 与默认逐变量 breaks 一致

# 03
auc_paired (greedy) best Vbar = 0.6309
selected = ['duration.in.month_woe']
...
OK: auc_paired + return_trace + beam_width=2 均跑通（默认仍 legacy）

# 04
   period    n       auc  psi_score level
0      P1  250  0.734106   0.000000    ok
...
OK: compute_stability -> StabilityReport -> monitor.json 跑通

# 05
selected_variables = ('status.of.existing.checking.account_woe', ...)
OK: ScorecardConfig -> build_scorecard -> ScorecardArtifacts 全链路跑通

# 06
loaded: feature_columns = ('duration.in.month', 'purpose') | coef (no const) = ['duration.in.month_woe', 'purpose_woe']
OK: new process load_artifacts -> score_new; prob allclose<=1e-12, rounded score exact, extra columns kept
OK: missing column -> MissingFeatureError: ('duration.in.month',)
OK: ScorecardConfig -> build_scorecard -> save_artifacts -> load_artifacts -> score_new

# 07
IREPLearner : x <= 2.5 | train_acc = 1.00
RIPPERLearner: x <= 4.5 AND cat == "a" | train_acc = 1.00
RiskRuleMiner (direction=both, window=M, validation=2025-05):
...
OK: IREP + RIPPER + RiskRuleMiner（high/low、分窗、lift、p/q、CI、稳定性、validation）
```

（数字随内置数据 / 示例合成数据而定；如果版本升级或示例数据调整，示例的断言可能
随之调整，属于预期。）
