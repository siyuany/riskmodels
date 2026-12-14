# -*- encoding: utf-8 -*-
"""
WOE 分箱 API 模块

提供分箱主函数 woebin
"""
import time
import itertools
from collections.abc import Mapping
from typing import Dict, List, Union, Optional, Any

import numpy as np
import pandas as pd

import syriskmodels.logging as logging
from syriskmodels.utils import str_to_list, resolve_no_cores, parallel_starmap
from syriskmodels.scorecard.core.factory import WOEBinFactory
from syriskmodels.scorecard.core.valid import WOESpec
from syriskmodels.scorecard.core.valid import ValidSpec
from syriskmodels.scorecard.utils.validation import (
    check_y,
    x_variable,
    check_breaks_list,
    check_special_values
)


def woebin(
    dt: pd.DataFrame,
    y: Union[str, List[str]],
    x: Optional[Union[str, List[str]]] = None,
    var_skip: Optional[Union[str, List[str]]] = None,
    breaks_list: Optional[Dict[str, List]] = None,
    special_values: Optional[Union[List, Dict[str, List]]] = None,
    positive: Union[int, float] = 1,
    no_cores: Optional[int] = 1,
    methods: Optional[List[Union[str, type]]] = None,
    max_cate_num: int = 50,
    replace_blank: Union[float, int] = np.nan,
    parallel_timeout: Optional[float] = None,
    woe_spec: Optional[Union[dict, WOESpec]] = None,
    valid: Optional[Any] = None,
    valid_spec: Optional[Union[dict, ValidSpec]] = None,
    **kwargs
) -> Dict[str, Union[pd.DataFrame, str]]:
    """WOE 分箱主函数

    对数据集中的变量进行 WOE (Weight of Evidence) 分箱，返回每个变量的
    分箱统计结果，包含 WOE 值、IV 值等指标。

    参数:
        dt: 包含目标变量和解释变量的数据框
        y: 目标变量名（0/1 二分类，1 为正样本）
        x: 解释变量名列表，默认为除 y 外的所有列
        var_skip: 需要跳过的变量列表
        breaks_list: 用户自定义切分点字典，格式为 ``{变量名: [切分点列表]}``
        special_values: 特殊值列表或字典。列表形式应用于所有变量，
            字典形式为 ``{变量名: [特殊值列表]}``
        positive: 正样本标识值，默认 1
        no_cores: 多进程数量，默认 1（串行）。W2/B-11：``None`` 或 ``<1``
            一律视为 1；只有**显式**传入 ``>1`` 才启用并行（历史版本会在
            ``None`` 时自动开启进程池：小数据更慢，且 spawn 语义下
            Jupyter/REPL/stdin 环境会永久挂起）。交互式环境 + spawn 时
            显式并行会自动回退串行并发出 ``UserWarning``
        methods: 分箱方法列表，默认 ``['quantile', 'tree']``。
            首元素必须为无监督细分箱方法 (``'quantile'`` 或 ``'hist'``)，
            后续为粗分箱方法 (``'tree'`` 或 ``'chi2'``)。
            常见组合:

            - ``['quantile', 'tree']``: 等频细分箱 + 树粗分箱（默认）
            - ``['quantile', 'chi2']``: 等频细分箱 + ChiMerge 粗分箱
            - ``['quantile', 'tree', 'chi2']``: 等频 → 树 → ChiMerge 三级分箱
            - ``['quantile']``: 仅等频分箱（纯无监督）

        max_cate_num: 类别变量最大允许类别数，超过则跳过，默认 50
        replace_blank: 空字符串替换值，默认 ``np.nan``
        parallel_timeout: 显式并行（``no_cores>1``）时的整体超时秒数，
            默认 None（不限时）。超时终止进程池并抛 ``TimeoutError``；
            worker 内异常会传播回主进程重新抛出（B-11）
        woe_spec: WOE 平滑配置（``WOESpec`` 或 dict，默认 None = legacy）。
            可用键与默认值见 ``WOESpec``：``method``（``'none'`` |
            ``'pseudo_count'``，默认 ``'none'``）、``strength``（κ，默认
            1.0）、``cap``、``in_search``（None=auto：平滑开启时 True）、
            ``min_bin_count``（默认 0，只对自动分箱生效）、
            ``drop_empty_bins``（默认 False）。
            ``method='pseudo_count'`` 时：WOE 改为伪计数平滑
            （``compute_woe_iv``），``bin_iv`` / IV 随之变化；搜索期在同一次
            拟合内用平滑 IV（``in_search=True``，默认），``in_search=False``
            时切分与 legacy 相同并在 ``.attrs`` 标
            ``search_iv='legacy'``；强制 NumPy 内核并记录日志（Numba 与
            平滑尚未验证逐位一致）；已有旧 ``bins`` 的 apply 不变（WOE 已
            物化在表里）。cap 只裁剪输出的 WOE 并重算 ``bin_iv``
            （``in_search=True`` 的搜索目标用未裁剪的 pseudo_count IV）；
            min_bin_count 在自动分箱的最终非特殊值箱上按相邻合并（不重新
            搜索），用户 breaks 不自动改、仅发 ``UserWarning``。
            ``method='none'``（默认）与 0.3.1 逐位一致。
        valid: 验证集 DataFrame（同 schema，必须含与 ``y`` 同名的列）或
            ``{window: DataFrame}`` 多窗口 dict；默认 None 不启用 gate。
            启用后只做一次性确认与降级（§3.1.3）。
        valid_spec: ``ValidSpec`` / dict（字段见 ``ValidSpec``）。``valid=None``
            时只校验不生效；``psi_mode`` 默认 ``'post_merge'``。
        **kwargs: 传递给分箱器的其他参数，常用参数包括:

            - ``initial_bins`` (int): 细分箱的数量，默认 20
            - ``bin_num_limit`` (int): 最终分箱的最大数量（不含特殊值），默认 5
            - ``count_distr_limit`` (float): 分箱样本占总样本最小比例，默认 0.02
            - ``min_iv_inc`` (float): 树分箱的停止条件，IV 值的相对增量阈值，
              默认 0.05
            - ``p`` (float): ChiMerge 分箱的停止条件，相邻分箱独立性检验的
              P 值阈值，默认 0.05（与树分箱的 ``min_iv_inc`` 是两个不同的
              参数名，不能混用）
            - ``ensure_monotonic`` (bool): 是否保证单调性（仅树分箱），默认 False

    返回:
        Dict[str, Union[pd.DataFrame, str]]，key 为变量名，value 为:

        - pd.DataFrame: 分箱结果，包含 variable, bin, count, count_distr,
          good, bad, badprob, lift, woe, bin_iv, total_iv, breaks,
          is_special_values 等列
        - ``'CONST'``: 常量变量（被跳过）
        - ``'TOO_MANY_VALUES'``: 类别过多（被跳过）

    示例:
        >>> from syriskmodels.scorecard import woebin, sc_bins_to_df
        >>> bins = woebin(df, y='target', x=['age', 'income'],
        ...              methods=['quantile', 'tree'],
        ...              bin_num_limit=5, count_distr_limit=0.02)
        >>> woe_df, iv_df = sc_bins_to_df(bins)
    """
    if methods is None:
        methods = ['quantile', 'tree']
    
    # start time
    start_time = time.time()
    
    # arguments
    dt = dt.copy(deep=True)
    y = str_to_list(y)
    x = str_to_list(x)
    if x is not None:
        dt = dt[y + x]
    
    # check y
    dt = check_y(dt, y[0], positive=positive)
    
    # x variable names
    xs = x_variable(dt, y, x, var_skip)
    
    # breaks_list
    breaks_list = check_breaks_list(breaks_list)
    
    # special_values
    special_values = check_special_values(special_values, xs)
    
    # binning for each x variable
    # loop on xs
    # B-11：默认串行；None/<1 视为 1，仅显式 >1 才启用并行
    no_cores = resolve_no_cores(no_cores)
    
    # y list to str
    y = y[0]

    # W3 P1.4：woe_spec 只在 woebin 参数末尾追加；None 不往 kwargs 加任何键。
    if woe_spec is not None:
        woe_spec = WOESpec.parse(woe_spec)
        kwargs['woe_spec'] = woe_spec

    # W3 Phase 3：valid / valid_spec 只在末尾追加；valid_spec 始终 parse。
    valid_spec_obj = ValidSpec.parse(valid_spec)
    valid_windows = None
    if valid is not None and valid_spec_obj.enabled:
        if isinstance(valid, pd.DataFrame):
            valid_windows = {'valid': valid}
        elif isinstance(valid, Mapping):
            valid_windows = dict(valid)
            if not valid_windows:
                raise ValueError('valid 为 dict 时不能为空；至少提供一个窗口')
        else:
            raise ValueError(
                'valid 必须是 DataFrame 或 {window: DataFrame} 的 dict，'
                f'收到 {type(valid).__name__}')
        for wname, vdf in valid_windows.items():
            if not isinstance(vdf, pd.DataFrame):
                raise ValueError(
                    f'valid[{wname!r}] 必须是 DataFrame，收到 {type(vdf).__name__}')
            if y not in vdf.columns:
                raise ValueError(
                    f'valid[{wname!r}] 需要与 y 同名的列 {y!r}（缺少目标列）')
            try:
                valid_windows[wname] = check_y(
                    vdf.copy(), y, positive=positive)
            except KeyError as exc:  # check_y 缺列是 KeyError → 统一 ValueError
                raise ValueError(str(exc)) from exc

    valid_tasks = []
    for x_i in xs:
        if valid_windows is None:
            valid_tasks.append(None)
            continue
        wd = {}
        for wname, vdf in valid_windows.items():
            if x_i in vdf.columns:
                wd[wname] = pd.DataFrame({
                    'y': vdf[y], 'variable': x_i, 'value': vdf[x_i]})
            else:
                wd[wname] = None      # 缺列 → 报告 SKIPPED/missing_in_valid
        valid_tasks.append(wd)

    woe_bin = WOEBinFactory.build(methods, **kwargs)
    
    tasks = [
        (
            # dtm definition
            pd.DataFrame({
                'y': dt[y],
                'variable': x_i,
                'value': dt[x_i]
            }),
            # breaks_list
            breaks_list.get(x_i),
            # special_values
            special_values.get(x_i),
            max_cate_num,
            replace_blank,
            valid_tasks[i],
            valid_spec_obj if valid is not None else None,
        ) for i, x_i in enumerate(xs)
    ]
    
    logging.info(f'开始分箱，特征数 {len(tasks)}，样本数 {len(dt)}')
    
    if no_cores == 1:
        results = list(itertools.starmap(woe_bin, tasks))
    else:
        results = parallel_starmap(woe_bin, tasks, no_cores,
                                   timeout=parallel_timeout)
    bins = dict(zip(xs, results))
    
    # running time
    running_time = time.time() - start_time
    logging.info('分箱完成：Binning on {} rows and {} columns in {}'.format(
        dt.shape[0], len(xs), time.strftime("%H:%M:%S",
                                            time.gmtime(running_time))))
    
    return bins
