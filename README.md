# `syriskmodels` - 风险模型工具库

当前版本 **0.4.1**（与 `pyproject.toml` 的 `project.version`、`src/syriskmodels/__init__.py` 的 `__version__` 一致）。版本变化见 [CHANGELOG.md](CHANGELOG.md)，升级指引见 [docs/releases/0.4.1.md](docs/releases/0.4.1.md)（历史版本：[0.4.0](docs/releases/0.4.0.md)）。

`syriskmodels` 意在提供风险模型开发中常用的函数和算法，目前主要覆盖了以下几类功能：

* 数据探索
* 变量分箱
* 逻辑回归建模
* 评分卡转换
* 模型评估

以下对主要功能进行说明，详细说明请参见代码文档。

## W3 功能概览（默认不翻转）

当前版本 **0.4.1**（0.4.0 的 P0 热修，见 [发布说明](docs/releases/0.4.1.md)）。W3 新增能力（2026-12 开发线）默认全部 **opt-in**，不改变既有默认行为：

| 能力 | 入口 | 默认 |
| --- | --- | --- |
| WOE 平滑 | `woebin(..., woe_spec=...)` | `None` → `method='none'` |
| 验证集感知分箱 / 稳定性约束 | `woebin(..., valid=..., valid_spec=...)` | `valid=None` 不启用 |
| stepwise 新目标 / beam | `stepwise_lr(..., objective='auc_paired')` / `search='beam'` | `legacy` / `greedy` / `beam_width=1` |
| 跨时间稳定性监控 | `compute_stability`、`StabilityConfig`、`ScorecardConfig.stability` | `stability=None` 不启用 |
| 评分卡管线配置 | `ScorecardConfig` + `build_scorecard(..., config=cfg)` → `ScorecardArtifacts` | 旧 21 参数调用仍可用 |
| 规则挖掘后处理 | `rule_optimize(..., prune=True)` / `prune_rules` | `prune=False` |

**W3 默认翻转（Phase 5）留待后续，本轮未做**。完整使用说明、API 签名、性能与示例见
[docs/README.md](docs/README.md)：

- [W3 功能清单](docs/w3/01-feature-list.md) — 新增/变更能力、默认开关、引入阶段、兼容性
- [W3 快速开始](docs/w3/02-quickstart.md) — 安装、5 分钟起步
- [W3 使用说明](docs/w3/03-usage-guide.md) — 参数、默认值、行为变化、失败路径
- [公开 API 参考](docs/w3/04-api-reference.md) — 签名、返回值、示例
- [性能与基线](docs/w3/05-performance.md) — bench JSON 来源与对比
- [示例](docs/w3/06-examples.md) — 5 个可运行示例

**W3 的默认行为变化（升级请先读）**：`build_scorecard` 现在返回 `ScorecardArtifacts`；
默认**不写回**入参 df（`ScorecardConfig(mutate_input=True)` 恢复并告警）；变量被筛空
时抛 `NoVariableSelectedError`；参数非法抛 `ScorecardConfigError`（仍是 `AssertionError`
子类）。详见 [功能清单](docs/w3/01-feature-list.md)。

## 数据探索

### 样本分布: `syriskmodels.utils.sample_stats`

该函数作用是统计样本中的总样本数、好坏样本数及坏率，一般会结合 groupby 使用。如下例：

```{python}
# 按照申请月份进行样本统计
df.groupby('apply_month').apply(sample_stats, target='y')

# 按照不同信贷产品进行样本统计
df.groupby('product_id').apply(sample_stats, target='y')
```

### 变量探索: `syriskmodels.detector.detect`

> 注：该函数源自 `toad`

该函数用于变量分布。对于数值型变量，统计其空值率、最大值、最小值、平均值、方差等统计量；对于类别型变量，统计器出现频次最高的类别。

## 变量分箱: `syriskmodels.scorecard` 模块

本模块基于 `scorecardpy` 项目进行重构，主要目的是提供分箱方法的可扩展性。

原项目的分箱步骤为：特殊值处理 → 细分箱：等距分箱 → 粗分箱：ChiMerge/树方法，本次重构进行了如下优化：

* 细分箱增加等频分箱，由于信贷场景的数据偏度极大，等距分箱可能在数据集中部分丢失细节，等频分箱更为合适
* 粗分箱中的树方法，增加了对单调性约束的支持(通过`ensure_monotonic=True`打开，默认为`False`)

### `woebin`函数

```{python}
def woebin(dt,
           y,
           x=None,
           var_skip=None,
           breaks_list=None,
           special_values=None,
           positive=1,
           no_cores=1,
           methods=None,
           max_cate_num=50,
           replace_blank=np.nan,
           parallel_timeout=None,
           woe_spec=None,
           valid=None,
           valid_spec=None,
           **kwargs): ...
```

参数说明（默认值以 `syriskmodels.scorecard.api.woebin` 的 `inspect.signature` 为准）：

* `positive`: 正样本标识值，默认 `1`
* `no_cores`: 进程数，默认 `1`（串行）。`None` 或 `<1` 一律按 1 处理，只有**显式**传 `>1` 才启用多进程
* `max_cate_num`: 类别变量的最大类别数，超过则跳过该变量，默认 `50`
* `replace_blank`: 空字符串替换值，默认 `np.nan`
* `parallel_timeout`: 显式并行时的整体超时秒数，默认 `None`（不限时）；超时抛 `TimeoutError`
* `woe_spec`: WOE 平滑配置（`WOESpec` 或 dict，默认 `None` = legacy）→ [WOE 平滑](docs/w3/03-usage-guide.md#1-woe-平滑woe_spec)
* `valid`, `valid_spec`: 验证集感知分箱 / 稳定性约束（默认 `None` = 不启用）→ [valid gate 说明](docs/w3/03-usage-guide.md#2-验证集感知分箱与稳定性约束valid--valid_spec)

该函数与`sc.woebin`函数接口基本类似，主要变更如下：

* methods: 默认为`['quantile', 'tree']`, 即采用等频分箱→树分箱的分箱方式；该参数默认可支持的分箱方法包括
  * `hist`: 等距分箱，注册类`syriskmodels.scorecard.HistogramInitBin`
  * `quantile`: 等频分箱，注册类`syriskmodels.scorecard.QuantileInitBin`
  * `tree`: 树分箱，注册类`syriskmodels.scorecard.TreeOptimBin`
  * `chi2`/`chimerge`: ChiMerge分箱，注册类`syriskmodels.scorecard.ChiMergeOptimBin`（两个名字等价）
  * `rule`: 规则挖掘分箱，注册类`syriskmodels.scorecard.RuleOptimBin`
  使用该参数有以下**注意事项**：
  * 首个分箱方法必须为（无监督）细分箱方法，此处可选为`hist`和`quantile`两类；把粗分箱放在首位（如`['tree', 'quantile']`）会在初始化阶段抛`AssertionError`；
  * 可以只包含细分箱，如`['quantile']`或`['hist']`，此时为纯无监督分箱；
  * 列表长度可以大于2，例如：`['quantile', 'tree', 'chi2']`，即在树分箱的基础上，再用ChiMerge方法对无显著差异的相邻分箱进行合并；
  * 传入未注册的方法名会抛`KeyError`。
* `**kwargs`: 该参数为各个分箱方法所需要的参数，具体可见分箱方法类的文档，下列最常见参数。
  * 等距分箱和等频分箱
    * `initial_bins`: 细分箱的数量，默认 20
  * 树分箱和ChiMerge分箱
    * `bin_num_limit`: 最终分箱的最大数量（不含特殊值），默认 5
    * `count_distr_limit`: 分箱样本占总样本的最小比例，默认 **0.02**
    * `ensure_monotonic`（仅树分箱支持）: 是否保证单调性（不含特殊值），默认 `False`
    * `engine`: 计算后端（NumPy / Numba），见下节
  * 停止条件（两类粗分箱的参数名不同，不要混用）
    * 树分箱 `min_iv_inc`: IV 值的相对增量阈值，默认 0.05
    * ChiMerge 分箱 `p`: 相邻分箱独立性检验的 P 值阈值，默认 0.05

> **注意（现状）**：`stop_limit`、`ignore_const_cols`、`ignore_datetime_cols`、`check_cate_num` 是上游 `scorecardpy` 的参数，本项目**未实现**。传入它们不会报错，但也不会产生任何效果（会经 `**kwargs` 被静默接收），不要用来调参。树分箱的停止条件用 `min_iv_inc`，ChiMerge 用 `p`。

#### 计算后端 `engine`

`engine` 经 `**kwargs` 传给树分箱 / ChiMerge 分箱，控制搜索内核使用 NumPy 还是 Numba 实现：

* 取值：`'auto'`（默认）｜`'numpy'`｜`'numba'`；其他取值直接抛 `ValueError`。
* 仅 `tree` / `chi2`（含别名 `chimerge`）支持；`rule` 分箱接受该参数但**恒用 NumPy 后端**（其内核依赖 `scipy.fisher_exact`，无法进入 njit）。
* `'auto'` 的三道门槛，**同时满足**才走 Numba，否则走 NumPy：
  1. 初始分箱段数 ≥ 64；
  2. 样本行数 ≥ 5000；
  3. 树分箱另需 `bin_num_limit ≤ 6`。

  小数据因此**不会 import numba**，省掉约 1 秒的包导入与 JIT 固定成本。
* 显式传 `'numba'` 但 numba 不可用、或树分箱 `bin_num_limit > 6` 时，自动降级为 NumPy 并用 `logging.warn` 说明原因（不会静默换后端）。
* 两个后端的输出**逐位一致**（有差分测试保证）；性能收益只覆盖 `tree` / `chi2`。

#### 分箱方法的扩展

（略）

### `woebin_ply`函数

```{python}
def woebin_ply(dt, bins, no_cores=1, replace_blank=False, value='woe',
               parallel_timeout=None):
    ...
```

该函数与`sc.woebin_ply`函数接口基本类似，增加如下参数：

* `no_cores`: 进程数，默认 `1`（串行）；`None` 或 `<1` 一律按 1 处理，仅显式传 `>1` 才并行
* `parallel_timeout`: 显式并行时的整体超时秒数，默认 `None`（不限时）
* value: 可选项为 `['woe', 'index', 'bin']`，默认为 'woe'
  * value='woe'时，将原始值替换为woe值，返回的字段名为 `变量名_woe`，与`sc.woebin_ply`一致；
  * value='index'时，将原始值替换为变量分箱结果数据框中的index，返回的字段名为 `变量名_index`；
  * value='bin' 时，返回结果为分箱区间 [a,b) 【数值型变量】或 a%,%b 【类别型变量】，返回的字段名为 `变量名_bin`。

### `woebin_psi`函数

```{python}
def woebin_psi(df_base, df_cmp, bins):
    ...
```

该函数为新增函数，用于计算变量PSI值，详细使用方式见函数文档。返回包含 `variable`、`bin`、`base_distr`、`cmp_distr`、`psi` 五列的 DataFrame。

**行序**：输出的变量按变量名排序（`sorted`，0.3.1 起）。早期实现按 `set` 交集的哈希顺序输出，同一份数据在不同 `PYTHONHASHSEED` 下行序会变；现固定为字典序，PSI 数值不变。





### 其他函数

其他常用函数列举如下：

* sc_bins_to_df: 整合`woebin`返回值，生成woe表和iv表
* woebin_breaks: 根据`woebin`返回值保存切分点和特殊值点
* woebin_plot: 根据`woebin`返回值生成bivar图像
* BinCountTable: 粗分箱内核的计数表数据结构，导入路径见下

### `BinCountTable` 的导入路径

`BinCountTable` 定义在 `syriskmodels.scorecard.core.counts`，由 `syriskmodels.scorecard` 导出：

```{python}
from syriskmodels.scorecard import BinCountTable          # 正确
from syriskmodels.scorecard.core import BinCountTable    # 也可以
```

**顶层包不导出**：`syriskmodels.BinCountTable` 会抛 `AttributeError`。构造签名为
`BinCountTable(variable, bin_chr, good, bad, is_numeric, epsilon=0.5, categories=None)`。

### 0.3.1 中的行为变化（相对早期版本）

* `woebin_psi` 的输出行序改为 `sorted`（按变量名排序），数值不变（见上）。
* `woebin` / `woebin_ply` 的 `no_cores` 默认值由 `None`（自动开进程池）改为 `1`（串行）。`None` 或 `<1` 一律按 1 处理，只有**显式**传 `>1` 才启用多进程；交互式环境 + spawn 时显式并行会自动回退串行并告警。
* `syriskmodels.scorecard.utils.binning_helpers` 已整体标记 **deprecated**：其中的 6 个公开函数不再被生产分箱路径使用，调用会触发 `DeprecationWarning`。模块仅为向后兼容保留导出，新代码请使用 `woebin` / `woebin_breaks`。
* `engine` 为新增参数，控制树分箱 / ChiMerge 分箱的计算后端（见上文）。


## 逻辑回归建模

## 评分卡转换

### `make_scorecard`函数

```{python}
def make_scorecard(sc_bins, coef, *, base_points=600, base_odds=50, pdo=20):
    ...
```

该函数用于生成评分卡，其中`coef`为各个入模变量的系数字典： `{变量名_woe: 系数}`

## 模型评估
