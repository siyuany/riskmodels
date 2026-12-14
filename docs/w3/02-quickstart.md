# W3 快速开始

本页目标：**5 分钟**在 `germancredit` 上跑通一次分箱 + WOE 替换，并知道下一步该看哪一页。
所有例子都用仓库内置的 `syriskmodels.datasets.load_germancredit()`（1000 行 × 20 变量 + 目标
`creditability`，0/1），无需下载外部数据。

## 1. 环境

项目要求 Python ≥ 3.11，统一使用仓库约定的 `~/.venvs/jep` 虚拟环境（见根
[`AGENTS.md`](../../AGENTS.md) §2）：

```bash
cd /Users/siyuan/Documents/projects/riskmodels
~/.venvs/jep/bin/python -m pip install -e '.[dev]'   # 可编辑安装（开发依赖含 pytest）
~/.venvs/jep/bin/python -m pytest test/ -q            # 全量测试（约 3–4 分钟）
```

> 在 worktree 里开发时，`pyproject.toml` 已设置 `pythonpath = ["src"]`，`pytest` 会优先导入
> 本 worktree 的 `src/`。直接用 `python -c "import syriskmodels"` 仍会走主工作树的
> editable 安装（.pth 是绝对路径），自检请用 pytest 用例或 `PYTHONPATH=src`（见
> [`GIT_WORKFLOW.md`](../../GIT_WORKFLOW.md) §3）。

## 2. 第一个例子：分箱 + WOE 替换

```python
# 在仓库根目录运行
from syriskmodels.datasets import load_germancredit
from syriskmodels.scorecard import woebin, woebin_ply

df = load_germancredit()
features = [
    'duration.in.month', 'credit.amount', 'age.in.years',
    'number.of.existing.credits.at.this.bank',
]
bins = woebin(df, y='creditability', x=features, no_cores=1)
woe = woebin_ply(df[features], bins)
print(woe.head())
```

实际输出（节选）：`bins` 是 `{变量名: 分箱表}`，每张表 13 列（`variable, bin, count,
count_distr, good, bad, badprob, lift, woe, bin_iv, total_iv, breaks, is_special_values`）；
`woe` 是 1000×4，列名形如 `duration.in.month_woe`。

**默认行为**：不传 `woe_spec`（默认 none）、不传 `valid`（默认 None）时，结果与 0.3.1
逐位一致。想开 WOE 平滑 → 看 [示例 01](../w3/examples/01_woe_smoothing.py) 与
[使用说明 §WOE 平滑](03-usage-guide.md#1-woe-平滑woe_spec)。

## 3. 下一步：五个最常用的 W3 入口

| 你想做的事 | 一行入口 | 示例 |
| --- | --- | --- |
| 让小箱 / 空箱的 WOE 更稳 | `woebin(..., woe_spec={'method': 'pseudo_count'})` | [01_woe_smoothing.py](examples/01_woe_smoothing.py) |
| 用验证集确认分箱 / 加 PSI 约束 | `woebin(..., valid=valid, valid_spec={...})` | [02_valid_gate.py](examples/02_valid_gate.py) |
| stepwise 换 `auc_paired` 或 beam | `stepwise_lr(..., objective='auc_paired')` / `search='beam'` | [03_stepwise_auc_paired.py](examples/03_stepwise_auc_paired.py) |
| 看跨期稳定性 / 写监控报告 | `compute_stability(df_scored, bins, StabilityConfig(...))` | [04_stability_monitor.py](examples/04_stability_monitor.py) |
| 用 `ScorecardConfig` 跑完整评分卡 | `build_scorecard(df, None, None, None, None, None, config=cfg)` | [05_scorecard_config.py](examples/05_scorecard_config.py) |

每个示例都能直接运行（在仓库根）：

```bash
PYTHONPATH=src ~/.venvs/jep/bin/python docs/w3/examples/01_woe_smoothing.py
```

运行成功会打印关键结果并以 0 退出；失败会抛错（非 0）。示例的覆盖点与运行方式见
[示例总览](06-examples.md)。

## 4. 约定（先知道能少踩坑）

- **默认不翻转**：W3 的新能力都是显式 opt-in。`woe_spec` 默认 `None`（none）、
  `stepwise_lr` 默认 `objective='legacy'`/`search='greedy'`、`valid=None`、`stability=None`。
  不要把它们当默认已经开。把默认翻转（Phase 5）留待后续，本轮没做。
- **`build_scorecard` 的默认行为有 4 处变化**（详见 [功能清单](01-feature-list.md)）：
  1) 返回 `ScorecardArtifacts`（旧为 `None`）；2) 默认**不写回**入参 df
  （`ScorecardConfig(mutate_input=True)` 才恢复）；3) 变量全被筛空时抛
  `NoVariableSelectedError`；4) 参数非法时抛 `ScorecardConfigError`（仍是
  `AssertionError` 子类）。
- 旧调用方式依然可运行：`build_scorecard(df, features, target, ...)` 的 21 个参数
  顺序/默认值没变，只在末尾追加 `config=None`；旧返回值被忽略也没关系。

## 5. 遇到问题

- 常见失败路径与修复：见 [使用说明 §常见失败路径](03-usage-guide.md#10-常见失败路径)。
- 找不到 API：见 [公开 API 参考](04-api-reference.md)。
- 性能数字的出处：见 [性能与基线](05-performance.md) 与
  [`perf-data/README.md`](perf-data/README.md)。
