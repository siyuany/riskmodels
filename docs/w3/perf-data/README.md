# 性能数据（bench JSON 副本）

`bench/results/*.json` 在本仓库的 `.gitignore` 里（本机性能快照，随机器/版本变化，不入库）。
为了让 [性能与基线](../05-performance.md) 里的每个数字都能在仓库内核对，这里**原样归档**
本次文档引用的 JSON 副本。原文件路径在每行「来源」列。

> 这些数字都是**同一台机器**上的 wall-clock 中位数：Apple M3 / macOS 27.2.1 arm64 /
> Python 3.12.13 / pandas 3.0.6 / numpy 2.5.3 / scipy 1.18.1 / scikit-learn 1.9.1 /
> statsmodels 0.15.0。换机器或依赖版本需要重测，不要跨机器比较绝对值。

| 文件（本目录） | 来源（原路径） | 用途 | sha256（前 16 位） |
| --- | --- | --- | --- |
| `bench_recheck_20261214.json` | `dist/bench_recheck_20261214.json` | W3 性能参照线（#9，8 个固定 bench 用例） | `db15abbf6232ad3d` |
| `w3_stepwise_before.json` | `bench/results/w3_stepwise_before.json` | stepwise 改前（#17 Phase 0 基线） | `5eb5734f9bbb0885` |
| `w3_stepwise_after.json` | `bench/results/w3_stepwise_after.json` | stepwise legacy / auc_paired / beam 的对比 | `c2e3b9d6b1decca7` |
| `w3_rule_fisher_before.json` | `bench/results/w3_rule_fisher_before.json` | Fisher 向量化改前（scipy 路径） | `b4bc159eb70a4c05` |
| `w3_rule_fisher_after.json` | `bench/results/w3_rule_fisher_after.json` | Fisher 向量化改后（vec 路径） | `1f00ef42cee7eacc` |
| `w3_woe_smoothing_after.json` | `bench/results/w3_woe_smoothing_after.json` | WOE 平滑（smoothed vs off / W2 基线） | `76eae208d806d4f4` |
| `w3_valid_before.json` | `bench/results/w3_valid_before.json` | valid gate 改前（#16 基线） | `8266ebd550bf989a` |
| `w3_valid_after.json` | `bench/results/w3_valid_after.json` | valid gate / psi_mode 各模式耗时（#24） | `517c9936fafb0de8` |

## 取数规则（读数字前先看）

- **中位数**：所有“秒”都是 `cases[].timing.median_seconds`（或 summary 的
  `median_seconds`），不是最快值、不是平均。`repeats` / `warmup` 在各自 JSON 的
  `args` / `protocol` 里。
- **同轮对照优先**：例如 stepwise 的 legacy 与 auc_paired 都在
  `w3_stepwise_after.json` 同一轮里；不要拿 `before` 的 legacy 绝对数跨轮比。
  同一文件里没有的对比（如 Fisher 的 scipy vs vec）在文件内同时有两行，
  可以直接比。
- **噪声带**：`bench_recheck` 报告给出同机复测偏差 ±5.43%（最大），复测 +6.26%。
  判断回归时看「同轮对照 + 中位数」，且不要用 6% 以内的差当结论。
- **W3 参照线**：`bench_recheck_20261214.json` 的 8 个中位数是 W3 后续性能门禁的
  参照线；门禁上限 = 参照线 ×1.2（详见原 `docs/plans/w3-bench-recheck.md`，本地计划
  文档，未入库）。

## 复算示例

在仓库根目录（把 `docs/w3/perf-data` 当作 `bench/results` 的数据来源）：

```bash
~/.venvs/jep/bin/python - <<'EOF'
import json
p = 'docs/w3/perf-data/w3_rule_fisher_before.json'
d = json.load(open(p))
m = {c['case_id']: c['timing']['median_seconds'] for c in d['cases']}
print('vec speedup =', m['fisher_segment_133tables_scipy'] / m['fisher_segment_133tables_vec'])
EOF
# → vec speedup = 11.304045584045584
```

`docs/w3/05-performance.md` 里的每一张表都在表格下方标了「数据来源 / 取数字段」，可照
这个方式复算。
