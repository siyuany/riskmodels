# riskmodels 文档中心

当前版本 **0.4.1**（与 [`pyproject.toml`](../pyproject.toml) 的 `project.version` 及
[`src/syriskmodels/__init__.py`](../src/syriskmodels/__init__.py) 的 `__version__` 一致）。

本目录是 `syriskmodels` 的正式文档入口。**从这里按需要挑一页读**，不用从头看到尾。

## 按需要阅读

| 你想要 | 读这一页 |
| --- | --- |
| 第一次用 / 5 分钟跑通 | [W3 快速开始](w3/02-quickstart.md) |
| 看 W3 新增了什么、默认有没有变 | [W3 功能清单](w3/01-feature-list.md) |
| 每个功能的参数、默认值、失败路径 | [W3 使用说明](w3/03-usage-guide.md) |
| 查公开 API 的签名和返回值 | [公开 API 参考](w3/04-api-reference.md) |
| 看性能数字与基准来源 | [性能与基线](w3/05-performance.md) · [数据说明](w3/perf-data/README.md) |
| 直接跑代码 | [示例总览](w3/06-examples.md) · [`w3/examples/`](w3/examples/) |
| W1/W2 的历史报告 | [`plans/`](plans/) |
| 本版本改了什么 / 怎么升级 | [0.4.1 发布说明](releases/0.4.1.md) · [0.4.0 发布说明](releases/0.4.0.md) · [CHANGELOG](../CHANGELOG.md) |

## 文档地图

```
docs/
├── README.md                    ← 本页：总索引
├── plans/                       历史计划/基线报告（部分入库；其余本地草稿继续被 gitignore）
└── w3/
    ├── 01-feature-list.md       功能清单：默认开关 / 入口 / 引入阶段 / 兼容性
    ├── 02-quickstart.md         安装、环境、5 分钟起步
    ├── 03-usage-guide.md        详细使用说明（参数、默认值、行为变化、失败路径）
    ├── 04-api-reference.md      公开 API：签名 / 返回 / 示例
    ├── 05-performance.md        W3 性能对比（数据来自 bench JSON）
    ├── 06-examples.md           示例目录与运行方法
    ├── assets/                  图表（SVG）与其源（Mermaid / 生成脚本）
    ├── examples/                可在真实数据上直接运行的示例脚本
    ├── perf-data/               基准 JSON 副本 + 来源说明
    └── scripts/                 图表生成脚本
```

## 最重要的三条约定

1. **W3 默认不翻转**：`woe_spec` 默认 `None`（`method='none'`）；
   `stepwise_lr` 的 `objective='legacy'`、`search='greedy'`、`beam_width=1`；
   `woebin(..., valid=None)` 不启用 valid gate；`ScorecardConfig.stability` 默认
   `None`。新能力都需要显式选择（opt-in），默认路径与 0.3.1 逐位一致。
2. **默认翻转（Phase 5）留待后续**：包括把 WOE 平滑 / `auc_paired` / valid gate
   改成默认。本仓库当前**没有**做这件事，不要按「已经是默认」理解文档。
3. **文档里的数字都有来源**：性能数字引用 `w3/perf-data/` 中归档的 bench JSON
   （原始输出在 `bench/results/`，属 gitignore 的本机快照），并写明取数字的字段。

> 说明：`docs/references/`、`docs/spikes*/`、`docs/superpowers/`、`docs/plans/`
> 多数是本地草稿/参考资料，继续由 `.gitignore` 忽略；只有本索引下的正式文档
> （`docs/README.md` 与 `docs/w3/**`）与 `docs/plans/` 中既有已入库报告进入版本库。

## 本地预览

直接读 Markdown 即可；图表是仓库内的 SVG（`docs/w3/assets/*.svg`），用浏览器
或 GitHub 的 Markdown 预览打开即可看到。所有示例在仓库根执行：

```bash
PYTHONPATH=src ~/.venvs/jep/bin/python docs/w3/examples/01_woe_smoothing.py
```

每个示例都会打印关键结果并断言（失败时非 0 退出），详见
[示例总览](w3/06-examples.md)。
