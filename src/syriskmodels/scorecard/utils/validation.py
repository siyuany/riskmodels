# -*- encoding: utf-8 -*-
"""
数据验证模块

提供数据检查和验证函数
"""
import ast
from typing import List, Union, Dict, Optional
import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

import syriskmodels.logging as logging
from syriskmodels.scorecard.constants import VariableStatus
from syriskmodels.scorecard.exceptions import (
    DataValidationError,
    ConstantVariableError,
    TooManyCategoriesError
)


def check_uniques(
    s: pd.Series, 
    max_cate_num: int = 50
) -> VariableStatus:
    """检查变量唯一值数量，判断是否适合分箱
    
    检查规则:
    1. 唯一值数 ≤ 1 → CONSTANT (常量变量)
    2. 非数值型且唯一值数 > max_cate_num → TOO_MANY_CATEGORIES
    3. 其他情况 → OK
    
    参数:
        s: 待检查的数据序列
        max_cate_num: 类别变量最大允许类别数，默认 50
    
    返回:
        VariableStatus 枚举值
    
    示例:
        >>> s = pd.Series([1, 2, 3, 4, 5])
        >>> check_uniques(s)
        <VariableStatus.OK: 0>
        
        >>> s = pd.Series([999, 999, 999])
        >>> check_uniques(s)
        <VariableStatus.CONSTANT: 10>
        
        >>> s = pd.Series([f'cat_{i}' for i in range(100)])
        >>> check_uniques(s, max_cate_num=50)
        <VariableStatus.TOO_MANY_CATEGORIES: 20>
    """
    # B-16：只需要计数，不需要排序。用 pd.unique 的哈希去重（O(n)），
    # 不会像 np.unique 那样对混合类型 object 列抛 TypeError。
    n_uniques = len(pd.unique(s[~s.isna()]))
    
    if n_uniques <= 1:
        return VariableStatus.CONSTANT
    elif (not is_numeric_dtype(s)) and n_uniques > max_cate_num:
        return VariableStatus.TOO_MANY_CATEGORIES
    else:
        return VariableStatus.OK


def _values_are_sortable(s: pd.Series) -> bool:
    """唯一值能否安全排序（与下游 ``np.unique`` 的排序路径同构）。

    B-16 的归一判据：对唯一值试排，而不是看 ``infer_dtype`` 标签 ——
    标签与可排序性并不对应（``int+bool`` 也是 ``mixed-integer`` 却能排序）。
    实测 6 种混合形态，只有这个探测与 ``np.unique`` 是否抛 TypeError 6/6 对应。
    """
    uniq = pd.unique(s[~s.isna()])
    try:
        sorted(uniq)
        return True
    except TypeError:
        return False


def replace_blank_string(s: pd.Series) -> pd.Series:
    """将空字符串替换为 NaN
    
    参数:
        s: 输入序列
    
    返回:
        替换后的序列
    
    示例:
        >>> s = pd.Series(['a', '', 'b', ''])
        >>> replace_blank_string(s)
        0       a
        1     NaN
        2       b
        3     NaN
        dtype: object
    """
    return s.replace('', np.nan)


def check_y(
    dat: pd.DataFrame, 
    y: str, 
    *, 
    positive: Union[int, float] = 1
) -> pd.DataFrame:
    """检查并转换目标变量
    
    检查项:
    1. y 列是否存在
    2. y 列是否为数值型
    3. y 列是否包含空值
    4. y 列是否为二值变量 (0, 1)
    
    检查通过后，将等于 positive 的值转换为 1，其余转换为 0
    
    参数:
        dat: 输入 DataFrame
        y: 目标变量名
        positive: 正样本标识值，默认 1
    
    返回:
        处理后的 DataFrame（y 列已转换为 0/1）
    
    异常:
        KeyError: y 列不存在
        TypeError: y 列不是数值型
        ValueError: y 列不是二值变量或 positive 值不存在
    
    示例:
        >>> df = pd.DataFrame({'y': ['good', 'bad', 'good'], 'x': [1, 2, 3]})
        >>> result = check_y(df, 'y', positive='bad')
        >>> result['y'].tolist()
        [0, 1, 0]
    """
    dat = dat.copy()
    
    # 检查列是否存在
    if y not in dat.columns:
        raise KeyError(f"目标变量 '{y}' 不在数据集中")
    
    try:
        # 检查是否为数值型
        if not is_numeric_dtype(dat[y]):
            msg = f'目标变量 {y} 不是数值型，dtype={dat[y].dtypes}'
            logging.error(msg)
            raise TypeError(msg)
        
        # 检查空值
        if dat[y].isna().any():
            logging.warn(f'{y} 列包含空值，已删除对应记录')
            dat = dat.dropna(subset=[y])
        
        # 检查是否为二值变量
        if dat[y].nunique() != 2:
            logging.error(f'目标变量 {y} 不是二值变量')
            raise ValueError(f'目标变量 {y} 不是二值变量')
        
        # 检查 positive 值是否存在
        if np.all(dat[y] != positive):
            logging.error(f'positive 值 ({positive}) 不在目标变量中')
            raise ValueError(f'positive 值 ({positive}) 不在目标变量中')
        
        # 转换为 0/1
        dat[y] = np.where(dat[y] == positive, 1, 0)
        
    except KeyError as err:
        logging.error(f"目标变量 '{y}' 不存在")
        raise KeyError(y) from err
    
    return dat


def x_variable(
    dat: pd.DataFrame, 
    y: Union[str, List[str]], 
    x: Optional[Union[str, List[str]]] = None, 
    var_skip: Optional[Union[str, List[str]]] = None
) -> List[str]:
    """确定解释变量列表
    
    参数:
        dat: 输入 DataFrame
        y: 目标变量名或列表
        x: 解释变量名或列表，为 None 时使用除 y 外的所有列
        var_skip: 需要跳过的变量名或列表
    
    返回:
        解释变量名列表
    
    示例:
        >>> df = pd.DataFrame({'y': [0, 1], 'x1': [1, 2], 'x2': [3, 4], 'skip': [5, 6]})
        >>> x_variable(df, 'y')
        ['x1', 'x2', 'skip']
        >>> x_variable(df, 'y', var_skip='skip')
        ['x1', 'x2']
    """
    from syriskmodels.utils import str_to_list
    
    y = str_to_list(y)
    if var_skip is not None:
        y = y + str_to_list(var_skip)
    
    # B-15：顺序跟随输入（dat.columns / 用户传入 x 的顺序），不再用 set（哈希序）。
    # 去重用 dict.fromkeys：既保序，又维持原来 set 的「元素唯一」语义。
    _y_set = set(y)
    x_all = list(dict.fromkeys(c for c in dat.columns if c not in _y_set))
    x_all_set = set(x_all)
    
    if x is None:
        x = x_all
    else:
        x = list(dict.fromkeys(str_to_list(x)))
        
        if not any(v in x_all_set for v in x):
            x = x_all                       # 全无效 → 回退到全部解释变量（现有语义）
        else:
            x_not_in_x_all = [v for v in x if v not in x_all_set]
            if len(x_not_in_x_all) > 0:
                logging.warn(f"解释变量 {len(x_not_in_x_all)} 不存在，已移除：{', '.join(x_not_in_x_all)}")
                x = [v for v in x if v in x_all_set]
    
    return list(x)


def check_breaks_list(breaks_list) -> Dict:
    """检查并转换 breaks_list 参数

    W2 修复（B-8）：字符串入参不再用 ``eval``（``breaks_list`` 常来自外部
    配置，``eval`` 使配置具备任意代码执行能力），改为 ``ast.literal_eval``
    只接受字面量；非字面量表达式抛 ``ValueError``。"必须是字典"的校验保留。

    参数:
        breaks_list: 用户提供的切分点字典或其字面量字符串

    返回:
        切分点字典

    异常:
        ValueError: 字符串不是合法的 Python 字面量
        Exception: breaks_list 不是字典

    示例:
        >>> check_breaks_list(None)
        {}
        >>> check_breaks_list({'age': [20, 30, 40]})
        {'age': [20, 30, 40]}
        >>> check_breaks_list("{'age': [20, 30]}")
        {'age': [20, 30]}
    """
    if breaks_list is not None:
        # 是字符串则用 ast.literal_eval 安全解析（不执行任意表达式）
        if isinstance(breaks_list, str):
            try:
                breaks_list = ast.literal_eval(breaks_list)
            except (ValueError, SyntaxError, TypeError, MemoryError,
                    RecursionError) as err:
                raise ValueError(
                    'breaks_list 字符串必须是合法的 Python 字面量'
                    f'（ast.literal_eval 可解析的字典）：{err}'
                ) from err
        # 不是字典则抛出异常
        if not isinstance(breaks_list, dict):
            raise Exception("breaks_list 必须是字典类型")
    else:
        breaks_list = {}
    return breaks_list


def check_special_values(special_values, xs: List[str]) -> Dict:
    """检查并转换 special_values 参数
    
    参数:
        special_values: 用户提供的特殊值列表或字典
        xs: 变量名列表
    
    返回:
        特殊值字典
    
    异常:
        Exception: special_values 不是列表或字典
    
    示例:
        >>> check_special_values(None, ['age', 'income'])
        {}
        >>> check_special_values(['missing', -999], ['age'])
        {'age': ['missing', -999]}
        >>> check_special_values({'age': ['missing']}, ['age', 'income'])
        {'age': ['missing']}
    """
    if special_values is not None:
        if isinstance(special_values, list):
            logging.warn("special_values 应该是字典类型。如果传入列表，所有变量将使用相同的特殊值")
            sv_dict = {}
            for i in xs:
                sv_dict[i] = special_values
            special_values = sv_dict
        elif not isinstance(special_values, dict):
            raise Exception("special_values 必须是列表或字典类型")
    else:
        special_values = {}
    return special_values
