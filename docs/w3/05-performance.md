# W3 性能：基线与对比

> 数据全部来自 `docs/w3/perf-data/` 归档的 bench JSON（原文件 `bench/results/`，
> gitignore 的本机快照）。取数规则与文件来源见
> [`perf-data/README.md`](perf-data/README.md)。下文「秒」均为
> `cases[].timing.median_seconds`（中位数），不是最快值。同机同环境才可比；
> 同机复测噪声 ±5–6%，**不要把 6% 以内的差当结论**。

## 1. 一句话结论

- **最大提升**：规则分箱的 Fisher 2×2 检验向量化——133 张 2×2 表由 0.0992 s 降到
  0.0088 s（**11.30×**，同文件内同轮 scipy vs vec）。端到端也提速：最差用例
  0.1941 → 0.1006 s（1.93×），默认用例 0.1177 → 0.0975 s（1.21×）。
- **有代价的改进**：`stepwise_lr(objective='auc_paired')` 是统计质量的改进，不是速度
  改进——推荐配置 `n_repeats=2` 时比 legacy 慢 9–21%（默认 `n_repeats=1`）；选 `n_repeats=1` 比 legacy 快
  （0.45–0.53×）；`beam_width=3` 是 legacy 的 3.1–3.7 倍耗时（都低于 10× 预算）。
- **WOE 平滑**：在预注册预算内（3/3 场景）；相对「关闭平滑」有 0 到 +16% 的额外成本，
  不是免费午餐；默认 `method='none'` 路径与 0.3.1 逐位一致。
- **默认路径没有回退**：W3 参照线复测的 8 个固定 bench 用例与 W2 `w2_after` 最大偏差
  **5.43%**（同机负载噪声范围内）；W3 的 default 路径没有改分箱内核的数值行为。

## 2. W3 性能参照线（#9）：与 W2 对比

来源：`perf-data/bench_recheck_20261214.json`（`cases[].timing.median_seconds`）与仓库内的
`bench/results/w2_after.json`。同一台机、同一命令、同依赖版本。

| case_id | w2_after（秒） | W3 参照线（秒） | 偏差 |
| --- | ---: | ---: | ---: |
| germancredit_rows1000_vars20_quantile_ib20_lim5 | 0.119539 | 0.123614 | +3.41% |
| germancredit_rows1000_vars20_quantile+tree_ib20_lim5 | 0.136465 | 0.142281 | +4.26% |
| germancredit_rows1000_vars20_quantile+chi2_ib20_lim5 | 0.135065 | 0.142405 | +5.43% |
| creditcard_rows50000_vars7_quantile+tree_ib20_lim5 | 0.094406 | 0.091402 | −3.18% |
| creditcard_rows50000_vars7_quantile+tree_ib100_lim5 | 0.110999 | 0.107531 | −3.12% |
| creditcard_rows50000_vars7_quantile+chi2_ib20_lim5 | 0.094872 | 0.093545 | −1.40% |
| creditcard_rows50000_vars7_quantile+chi2_ib100_lim5 | 0.105013 | 0.105231 | +0.21% |
| creditcard_rows50000_vars12_ply-woe | 0.105123 | 0.104140 | −0.94% |

- 最大绝对偏差 5.43%（`germancredit ... quantile+chi2_ib20_lim5`），全部 8 个 case 都在
  「≤20% 同机可比」的预定判据内（这是**判噪声**，不是性能提升）。
- 门禁：以后改实现，用 `bench/run_all.py --repeats 3 --warmup 1` 重测，逐 case 与
  「W3 参照线」比，上限 = 参照线 ×1.2（+20%）。

## 3. 规则 Fisher 向量化（#15）

来源：`perf-data/w3_rule_fisher_before.json` / `w3_rule_fisher_after.json`，字段
`cases[].timing.median_seconds`。

| case | 改前（scipy，秒） | 改后（vec，秒） | 提速 |
| --- | ---: | ---: | ---: |
| fisher_segment_133tables（133 张 2×2 表） | 0.099193 | 0.008775 | **11.30×** |
| worst_lift0_e2e（50000 行 × 7 变量） | 0.194126 | 0.100568 | 1.93× |
| default_quantile_rule_e2e（50000 行 × 7 变量） | 0.117732 | 0.097547 | 1.21× |
| prune_rules_100（100 条规则） | 0.000116 | 0.000106 | 1.09×（噪声内，不是重点） |

> 口径说明：`fisher_segment_133tables` 同一文件里**同时**有 scipy 与 vec 两行，11.30×
> 取的是同轮 `scipy_row / vec_row`，不是跨轮比。e2e 两行是 `before`（scipy 实现）对
> `after`（vec 实现）的绝对中位对比。
> 向量化实现与 `scipy.stats.fisher_exact(..., alternative='two-sided')` 同一双侧口径，
> 差分测试最大绝对误差 ≤1e-9。

![Fisher 向量化对比](assets/perf-fisher.svg)

## 4. stepwise_lr 的 auc_paired / beam（#17）

来源：`perf-data/w3_stepwise_after.json`（同一轮 `bench_stepwise.py`：
creditcard→WOE，50000 行，12/30 特征，`max_num_features=6`）。取
`cases[].timing.median_seconds` 与 `n_fits`。

| 特征数 | 配置 | 中位（秒） | 相对 legacy | n_fits |
| ---: | --- | ---: | ---: | ---: |
| 12 | legacy（默认） | 3.147 | 1.00× | 249 |
| 12 | auc_paired r2（cv5 × n_repeats2） | 3.803 | 1.21× | 430 |
| 12 | auc_paired r1（cv5 × n_repeats1） | 1.423 | 0.45× | 165 |
| 12 | auc_paired beam3 | 9.673 | 3.07× | 940 |
| 30 | legacy（默认） | 9.577 | 1.00× | 627 |
| 30 | auc_paired r2（cv5 × n_repeats2） | 10.410 | 1.09× | 870 |
| 30 | auc_paired r1（cv5 × n_repeats1） | 5.082 | 0.53× | 435 |
| 30 | auc_paired beam3 | 35.430 | 3.70× | 2780 |

- **是质量改进，不是免费**：`auc_paired` 用重复分层 K 折的配对 AUC 差、Holm 校正、
  `min_delta=0.001` 地板，换来「更像选信号而不是选噪声」；`n_repeats=2` 的推荐配置
  比 legacy 慢 9–21%（默认 `n_repeats=1`；在文档的 ≤3.5× 预算内）。
- `search='beam'` 只在 `objective='auc_paired'` 下生效；`beam_width=1` 与 greedy 等价。
- 预算（来自计划 §6.3）：R2 ≤3.5× legacy、R1 ≤2×、beam3 ≤10× —— 全部通过。
- 不要把 `w3_stepwise_before.json` 的 legacy 绝对数与本表比：基准轮次的机器负载不同
  （before p12 3.064s / p30 8.181s）；比较只用**同一轮** `after` 文件里的 legacy 行。

![stepwise 耗时对比](assets/perf-stepwise.svg)

### 4.1 valid gate / psi_mode 的代价（#24）

来源：`perf-data/w3_valid_after.json` 的 `cases[].timings.*.median_seconds`；
`valid_none` = `valid=None`；`none`/`post_merge`/`hard`/`soft` 为 `psi_mode` 四种模式
（都是传了 valid 的耗时；`valid_source` 备注为耗时负载、允许重叠，不是统计验证）。

| case | valid_none | none | post_merge | hard | soft | post_merge / valid_none |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| creditcard tree ib100（7 变量） | 0.103511 | 0.114965 | 0.114314 | 0.128126 | 0.133154 | 1.104× |
| creditcard chi2 ib100（7 变量） | 0.107900 | 0.119697 | 0.121815 | 0.121943 | 0.118030 | 1.129× |
| germancredit tree ib20（20 变量） | 0.137917 | 0.162806 | 0.162716 | 0.173535 | 0.173957 | 1.180× |

- `budget_checks` 9/9 为 true（valid gate ≤0.30/0.20s；valid_none 不慢于 W2；
  post_merge ≤1.3× W2；hard ≤1.2× W2）。
- 结论：valid gate 是**显式 opt-in 的成本**（post_merge 约 1.10–1.18× valid=None，
  hard/soft 更贵）；valid=None 的默认路径仍与老结果逐位一致。

## 5. WOE 平滑（#22）

来源：`perf-data/w3_woe_smoothing_after.json` 的 `summary` 与 `budgets`。`repeats` 为
3 轮 × 5 次（15 个样本）的中位数，1 warmup。`woe_spec={'method':'pseudo_count'}`。

| 场景 | smoothed（秒） | 预算（秒） | off（秒） | W2 基线（秒） | smoothed/off |
| --- | ---: | ---: | ---: | ---: | ---: |
| germancredit tree ib20 | 0.130519 | 0.143 | 0.131190 | 0.136465 | 0.995× |
| creditcard tree ib100 | 0.112927 | 0.150 | 0.101842 | 0.110999 | 1.109× |
| creditcard chi2 ib100 | 0.115828 | 0.140 | 0.099942 | 0.105013 | 1.159× |

- `within_budget`: 3/3 为 true；3 个场景的 3 轮中位数都在预算内。
- 关闭路径（`woe_spec=None`）对 W2 基线为 −3.87% / −8.25% / −4.83%（**更快方向**），
  没有回退；W2 基线来自 `w2_after.json`，也是同环境的旧数。
- 平滑会强制 NumPy 后端（Numba 与平滑尚未做过逐位等价验证），所以有额外成本；
  「性能提升」这里要如实写：**不是**更快，是在预算内。要看质量收益（空箱/小箱 WOE
  不再凭 ε 乱跳）见 [使用说明 §WOE 平滑](03-usage-guide.md#1-woe-平滑woe_spec)。

![WOE 平滑耗时与预算](assets/perf-woe-smoothing.svg)

## 6. 复算命令

```bash
~/.venvs/jep/bin/python - <<'EOF'
import json
d = json.load(open('docs/w3/perf-data/w3_stepwise_after.json'))
m = {c['case_id']: c['timing']['median_seconds'] for c in d['cases']}
leg = m['creditcard_woe_rows50000_vars12_legacy_cv3_nr1_greedy_bw1_max6']
r2 = m['creditcard_woe_rows50000_vars12_auc_paired_r2_cv5_nr2_greedy_bw1_max6']
print('r2/legacy =', round(r2 / leg, 3))  # → 1.208
EOF
```

图表由 `docs/w3/scripts/make_charts.py` 读取上面的 JSON 生成
（源脚本随仓库入库）；Mermaid 图源见 `docs/w3/assets/*.mmd`。

## 7. 不是性能结论的部分

- `auc_paired` 的「质量提升」有独立测试（n=20000 探针：旧目标仍选噪声特征，新目标
  选对信号），不是本文档的性能数字；见 [使用说明](03-usage-guide.md#4-stepwise_lrauc_paired-与-beam)。
- 本文档不引用本机 `dist/` 的临时结果（除 `bench_recheck` 的已归档副本），也不引用
  任何未归档的手工秒表数字。
