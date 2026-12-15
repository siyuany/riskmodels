# -*- encoding: utf-8 -*-
"""W4 模型交付闭环：ScorecardArtifact 的保存、加载与新样本打分。

本模块只持久化**推理需要的派生状态**（bins 的 WOE 结果、系数/截距、
评分刻度、字段顺序），不保存 statsmodels `model_result` 对象、不 pickle。
格式与错误契约见 ``docs/plans/w4-model-delivery-plan.md``。
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import shutil
import tempfile
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.special import expit

from syriskmodels.contrib.config import ScorecardConfigError
from syriskmodels.contrib.pipeline import ScorecardArtifacts

SCHEMA_VERSION = 1
ARTIFACT_FORMAT = 'syriskmodels.scorecard-artifact'

_MANIFEST_NAME = 'manifest.json'
_MANIFEST_SHA_NAME = 'manifest.sha256'
_BINS_NAME = 'bins.parquet'
_SCORECARD_NAME = 'scorecard.json'

_BIN_COLUMNS = (
    'variable', 'bin', 'count', 'count_distr', 'good', 'bad', 'badprob',
    'lift', 'woe', 'bin_iv', 'total_iv', 'breaks', 'is_special_values',
)


class ScorecardArtifactError(ScorecardConfigError):
    """artifact 存取错误基类（ScorecardConfigError 的子类）。"""


class ArtifactFormatError(ScorecardArtifactError):
    """目录/文件缺失、manifest 坏 JSON、缺字段或摘要不符。"""


class ArtifactVersionError(ScorecardArtifactError):
    """不支持的 schema_version（错误信息含 found 与 supported）。"""

    def __init__(self, found: Any, supported: Sequence[int] = (SCHEMA_VERSION,)):
        self.found = found
        self.supported = tuple(supported)
        super().__init__(
            f'不支持的 artifact schema_version={found!r}; '
            f'supported={list(self.supported)}'
        )


class ArtifactScoringError(ScorecardArtifactError):
    """新样本打分输入错误基类。

    属性 ``columns`` 为相关列（tuple），``n_rows`` 为受影响行数（可为 None），
    ``details`` 为按列的明细 dict。
    """

    def __init__(self, message: str, *, columns: Iterable[str] = (),
                 n_rows: int | None = None,
                 details: Mapping[str, Mapping[str, Any]] | None = None):
        self.columns = tuple(columns)
        self.n_rows = n_rows
        self.details = dict(details) if details is not None else {}
        super().__init__(message)


class MissingFeatureError(ArtifactScoringError):
    """缺少必需的原始特征列；``missing_columns`` 列出全部缺失列。"""

    def __init__(self, missing_columns: Iterable[str]):
        missing = tuple(str(c) for c in missing_columns)
        self.missing_columns = missing
        super().__init__(
            '缺少必需特征列: ' + ', '.join(missing), columns=missing)


class UnseenCategoryError(ArtifactScoringError):
    """非缺失原值映射不到训练箱（未见类别/未映射值）。"""

    def __init__(self, columns: Iterable[str], *, n_rows: int,
                 sample_values: Mapping[str, Sequence[Any]],
                 details: Mapping[str, Mapping[str, Any]] | None = None):
        cols = tuple(columns)
        self.sample_values = {k: tuple(v) for k, v in sample_values.items()}
        self.column = cols[0] if len(cols) == 1 else None
        super().__init__(
            f'输入含训练未见类别/未映射值，列: {list(cols)}，'
            f'受影响行数: {n_rows}',
            columns=cols, n_rows=n_rows, details=details,
        )


@dataclass(frozen=True)
class ScorecardArtifact:
    """加载后的推理 artifact（只读数据类）。

    ``coef`` 只含 ``selected_variables`` 的系数，**不含** ``const``；
    ``intercept`` 单独保存。``bins`` 只含被选中原始特征的列值，不包含
    训练期 ``attrs``（valid 报告/woe_spec 等不随 artifact 持久化）。
    """

    bins: dict[str, pd.DataFrame]
    scorecard: pd.DataFrame
    feature_columns: tuple[str, ...]
    selected_variables: tuple[str, ...]
    coef: dict[str, float]
    intercept: float
    base_points: int
    base_odds: int
    pdo: int
    schema_version: int
    package_version: str
    feature_types: dict[str, str]


# --------------------------------------------------------------------------- #
# 校验与序列化辅助
# --------------------------------------------------------------------------- #

def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _check_name_lists(selected_variables: Any) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """校验 selected_variables → feature_columns 的固定规则。"""
    if not isinstance(selected_variables, (tuple, list)) or not selected_variables:
        raise ArtifactFormatError('selected_variables 必须是非空字符串序列')
    selected = tuple(selected_variables)
    if any(not isinstance(v, str) or not v.endswith('_woe') or len(v) <= 4
           for v in selected):
        raise ArtifactFormatError(
            'selected_variables 每项必须是 *_woe 的字符串: '
            f'{selected!r}'
        )
    if len(set(selected)) != len(selected):
        raise ArtifactFormatError(f'selected_variables 有重复项: {selected!r}')
    features = tuple(v[:-4] for v in selected)
    if any(not v for v in features) or len(set(features)) != len(features):
        raise ArtifactFormatError(
            f'feature_columns 由 selected_variables 去 _woe 后不合法: {features!r}'
        )
    return selected, features


def _finite_float(value: Any, name: str) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ArtifactFormatError(f'{name} 必须是数值，收到 {value!r}') from exc
    if not math.isfinite(out):
        raise ArtifactFormatError(f'{name} 必须是有限数值，收到 {value!r}')
    return out


def _int_field(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ArtifactFormatError(f'{name} 必须是整数，收到 {value!r}')
    try:
        as_float = float(value)
    except (TypeError, ValueError) as exc:
        raise ArtifactFormatError(f'{name} 必须是整数，收到 {value!r}') from exc
    if not math.isfinite(as_float) or not as_float.is_integer():
        raise ArtifactFormatError(f'{name} 必须是整数，收到 {value!r}')
    return int(as_float)


def _json_safe_value(value: Any) -> Any:
    """把 scorecard 单元格转成 json.dumps(allow_nan=False) 可接受的值。"""
    if isinstance(value, np.generic):
        value = value.item()
    if value is None:
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, (str, int, float, bool)):
        return value
    raise ArtifactFormatError(
        f'scorecard 的单元格无法转成 JSON 值: {type(value).__name__} {value!r}'
    )


def _scorecard_records(scorecard: pd.DataFrame) -> list[dict[str, Any]]:
    if not isinstance(scorecard, pd.DataFrame):
        raise ArtifactFormatError('artifacts.scorecard 必须是 DataFrame')
    records = scorecard.to_dict(orient='records')
    out = [{str(k): _json_safe_value(v) for k, v in rec.items()}
           for rec in records]
    try:
        json.dumps(out, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ArtifactFormatError(
            f'scorecard JSON records 不可序列化: {exc}'
        ) from exc
    return out


def _categorical_metadata(frame: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """记录 CategoricalDtype（例如 breaks 的顺序类别），parquet 会丢失它。"""
    out: dict[str, dict[str, Any]] = {}
    for col in frame.columns:
        dtype = frame[col].dtype
        if isinstance(dtype, pd.CategoricalDtype):
            out[str(col)] = {
                'categories': [_json_safe_value(x) for x in dtype.categories],
                'ordered': bool(dtype.ordered),
                'categories_name': (None if dtype.categories.name is None
                                    else str(dtype.categories.name)),
            }
    return out


def _feature_types_from_train(artifacts: ScorecardArtifacts,
                              feature_columns: tuple[str, ...]) -> dict[str, str]:
    """按训练数据 dtype 记录 numeric / categorical，用于 score_new 类型检查。"""
    split = getattr(artifacts, 'split', None)
    train = getattr(split, 'train', None)
    if not isinstance(train, pd.DataFrame):
        raise ArtifactFormatError('artifacts.split.train 缺失，无法确定特征类型')
    types: dict[str, str] = {}
    for col in feature_columns:
        if col not in train.columns:
            raise ArtifactFormatError(f'训练数据缺少特征列: {col!r}')
        types[col] = ('numeric'
                      if pd.api.types.is_numeric_dtype(train[col])
                      else 'categorical')
    return types


def _prepare_bins_for_save(artifacts: ScorecardArtifacts,
                           feature_columns: tuple[str, ...]) -> pd.DataFrame:
    bins = getattr(artifacts, 'bins', None)
    if not isinstance(bins, Mapping):
        raise ArtifactFormatError('artifacts.bins 必须是 mapping')
    frames = []
    for col in feature_columns:
        if col not in bins:
            raise ArtifactFormatError(f'bins 缺少选中特征: {col!r}')
        frame = bins[col]
        if not isinstance(frame, pd.DataFrame):
            raise ArtifactFormatError(f'bins[{col!r}] 不是 DataFrame')
        missing_cols = [c for c in _BIN_COLUMNS if c not in frame.columns]
        if missing_cols:
            raise ArtifactFormatError(
                f'bins[{col!r}] 缺少必需列: {missing_cols}'
            )
        part = frame.loc[:, list(_BIN_COLUMNS)].copy().reset_index(drop=True)
        # 保证 variable 列与 key 一致，否则加载时无法按 variable 切回。
        if not (part['variable'].astype(str) == str(col)).all():
            raise ArtifactFormatError(
                f'bins[{col!r}].variable 与特征名不一致'
            )
        frames.append(part)
    if not frames:
        raise ArtifactFormatError('没有可保存的 bins')
    return pd.concat(frames, ignore_index=True)


def _prepare_manifest(artifacts: ScorecardArtifacts,
                      path: Path) -> tuple[dict[str, Any], bytes, bytes, bytes]:
    """不写盘，返回 (manifest dict, bins bytes, scorecard bytes, manifest bytes)。"""
    selected, feature_columns = _check_name_lists(artifacts.selected_variables)
    types = _feature_types_from_train(artifacts, feature_columns)

    # Q1：copy，不原地改 art.coef；const -> intercept。
    c = dict(artifacts.coef)
    expected = set(selected) | {'const'}
    if set(c) != expected:
        raise ArtifactFormatError(
            'artifacts.coef 的键必须正好是 selected_variables + const；'
            f'缺少={sorted(expected - set(c))!r}，多余={sorted(set(c) - expected)!r}'
        )
    intercept = _finite_float(c.pop('const'), 'coef[const]')
    coef = {v: _finite_float(c[v], f'coef[{v!r}]') for v in selected}

    base_points = _int_field(artifacts.config.base_points, 'base_points')
    base_odds = _int_field(artifacts.config.base_odds, 'base_odds')
    pdo = _int_field(artifacts.config.pdo, 'pdo')

    records = _scorecard_records(artifacts.scorecard)
    scorecard_bytes = (json.dumps(records, ensure_ascii=False,
                                  allow_nan=False, separators=(',', ':'))
                       + '\n').encode('utf-8')

    bins_df = _prepare_bins_for_save(artifacts, feature_columns)
    # to_parquet 需要 path；用临时 buffer 取得字节，随后原子写到目录。
    buf = io.BytesIO()
    bins_df.to_parquet(buf, index=False)
    bins_bytes = buf.getvalue()

    bins_categorical = {
        col: _categorical_metadata(artifacts.bins[col]) for col in feature_columns
    }
    manifest: dict[str, Any] = {
        'format': ARTIFACT_FORMAT,
        'schema_version': SCHEMA_VERSION,
        'package_version': _package_version(),
        'created_at': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'feature_columns': list(feature_columns),
        'selected_variables': list(selected),
        'feature_types': types,
        'intercept': intercept,
        'coef': coef,
        'base_points': base_points,
        'base_odds': base_odds,
        'pdo': pdo,
        'bins_categorical': bins_categorical,
        'tables': {
            'bins': {'file': _BINS_NAME, 'sha256': _sha256(bins_bytes)},
            'scorecard': {'file': _SCORECARD_NAME,
                          'sha256': _sha256(scorecard_bytes)},
        },
    }
    manifest_bytes = (json.dumps(manifest, ensure_ascii=False, indent=2,
                                 allow_nan=False) + '\n').encode('utf-8')
    return manifest, bins_bytes, scorecard_bytes, manifest_bytes


def _package_version() -> str:
    from syriskmodels import __version__
    return str(__version__)


# --------------------------------------------------------------------------- #
# 公开 API
# --------------------------------------------------------------------------- #

def save_artifacts(artifacts: ScorecardArtifacts,
                   path: str | os.PathLike[str]) -> Path:
    """把 ``ScorecardArtifacts`` 的推理状态保存到目录。

    产生固定四件：``manifest.json``、``manifest.sha256``、``bins.parquet``、
    ``scorecard.json``。目录必须不存在或为空；写临时目录后 atomic rename。
    不修改传入 ``artifacts.coef``。
    """
    if not isinstance(artifacts, ScorecardArtifacts):
        raise ArtifactFormatError(
            f'save_artifacts 需要 ScorecardArtifacts，收到 {type(artifacts).__name__}'
        )
    out_path = Path(path)
    if out_path.exists():
        if not out_path.is_dir():
            raise ArtifactFormatError(f'目标已存在且不是目录: {out_path}')
        if any(out_path.iterdir()):
            raise ArtifactFormatError(f'目标目录已存在且非空: {out_path}')
    if not out_path.parent.exists():
        out_path.parent.mkdir(parents=True, exist_ok=True)

    manifest, bins_bytes, scorecard_bytes, manifest_bytes = \
        _prepare_manifest(artifacts, out_path)

    tmp_dir = Path(tempfile.mkdtemp(prefix=f'.{out_path.name}.tmp-',
                                    dir=str(out_path.parent)))
    try:
        (tmp_dir / _BINS_NAME).write_bytes(bins_bytes)
        (tmp_dir / _SCORECARD_NAME).write_bytes(scorecard_bytes)
        (tmp_dir / _MANIFEST_NAME).write_bytes(manifest_bytes)
        (tmp_dir / _MANIFEST_SHA_NAME).write_text(
            _sha256(manifest_bytes) + '\n', encoding='ascii')
        if out_path.exists():
            # 已确认为空目录：移除后用 rename 原子替换。
            out_path.rmdir()
        os.replace(tmp_dir, out_path)
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    return out_path


def _need(manifest: Mapping[str, Any], keys: Sequence[str],
          where: str = 'manifest.json') -> None:
    missing = [k for k in keys if k not in manifest]
    if missing:
        raise ArtifactFormatError(f'{where} 缺少必需字段: {missing}')


def _read_bytes(path: Path, what: str) -> bytes:
    try:
        return path.read_bytes()
    except FileNotFoundError as exc:
        raise ArtifactFormatError(f'缺少 {what}: {path}') from exc
    except OSError as exc:
        raise ArtifactFormatError(f'无法读取 {what}: {path}: {exc}') from exc


def _validate_loaded_bins(bins_df: pd.DataFrame, feature_columns: tuple[str, ...],
                          categorical_meta: Mapping[str, Any] | None = None
                          ) -> dict[str, pd.DataFrame]:
    if not isinstance(bins_df, pd.DataFrame):
        raise ArtifactFormatError('bins.parquet 不是 DataFrame')
    missing_cols = [c for c in _BIN_COLUMNS if c not in bins_df.columns]
    if missing_cols:
        raise ArtifactFormatError(f'bins.parquet 缺少列: {missing_cols}')
    if 'variable' not in bins_df.columns:
        raise ArtifactFormatError('bins.parquet 缺少 variable 列')
    got_vars = set(bins_df['variable'].astype(str).unique())
    expected = set(feature_columns)
    if got_vars != expected:
        raise ArtifactFormatError(
            f'bins.parquet 的 variable 与 feature_columns 不一致: '
            f'缺少={sorted(expected - got_vars)!r}，多余={sorted(got_vars - expected)!r}'
        )
    out: dict[str, pd.DataFrame] = {}
    for col in feature_columns:
        part = bins_df.loc[bins_df['variable'].astype(str) == str(col),
                           list(_BIN_COLUMNS)].copy().reset_index(drop=True)
        if part.empty:
            raise ArtifactFormatError(f'bins.parquet 没有变量 {col!r} 的行')
        for cname, meta in (categorical_meta or {}).get(col, {}).items():
            if cname not in part.columns:
                raise ArtifactFormatError(f'bins[{col!r}] 的类别元数据列不存在: {cname}')
            cats = meta.get('categories') if isinstance(meta, dict) else None
            if not isinstance(cats, list):
                raise ArtifactFormatError(f'bins[{col!r}].{cname} 的类别元数据不合法')
            try:
                cats_index = pd.Index(cats, name=meta.get('categories_name'))
                part[cname] = pd.Categorical(part[cname], categories=cats_index,
                                             ordered=bool(meta.get('ordered', False)))
            except (TypeError, ValueError) as exc:
                raise ArtifactFormatError(f'bins[{col!r}].{cname} 的类别元数据不合法: {exc}') from exc
        out[col] = part
    return out


def load_artifacts(path: str | os.PathLike[str]) -> ScorecardArtifact:
    """加载并校验目录形式的 ``ScorecardArtifact``。"""
    root = Path(path)
    if not root.is_dir():
        raise ArtifactFormatError(f'artifact 目录不存在或不是目录: {root}')

    raw_manifest = _read_bytes(root / _MANIFEST_NAME, _MANIFEST_NAME)
    raw_sha_file = _read_bytes(root / _MANIFEST_SHA_NAME, _MANIFEST_SHA_NAME)
    try:
        expected_sha = raw_sha_file.decode('ascii').strip().lower()
    except UnicodeDecodeError as exc:
        raise ArtifactFormatError(f'{_MANIFEST_SHA_NAME} 不是 ASCII') from exc
    if not expected_sha or len(expected_sha) != 64:
        raise ArtifactFormatError(f'{_MANIFEST_SHA_NAME} 格式不合法')
    if _sha256(raw_manifest) != expected_sha:
        raise ArtifactFormatError(
            f'{_MANIFEST_NAME} 的 sha256 与 {_MANIFEST_SHA_NAME} 不符'
        )

    try:
        manifest = json.loads(raw_manifest.decode('utf-8'))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ArtifactFormatError(f'{_MANIFEST_NAME} 不是合法 JSON: {exc}') from exc
    if not isinstance(manifest, dict):
        raise ArtifactFormatError(f'{_MANIFEST_NAME} 顶层必须是对象')

    _need(manifest, ('format', 'schema_version', 'package_version',
                     'feature_columns', 'selected_variables', 'feature_types',
                     'intercept', 'coef', 'base_points', 'base_odds', 'pdo',
                     'tables'))
    if manifest['format'] != ARTIFACT_FORMAT:
        raise ArtifactFormatError(
            f"manifest.format 应为 {ARTIFACT_FORMAT!r}，收到 {manifest['format']!r}"
        )

    sv = manifest['schema_version']
    if isinstance(sv, (bool, np.bool_)) or not isinstance(sv, (int, np.integer)):
        raise ArtifactFormatError(f'schema_version 必须是整数，收到 {sv!r}')
    if int(sv) != SCHEMA_VERSION:
        raise ArtifactVersionError(int(sv), supported=(SCHEMA_VERSION,))

    fc_raw = manifest['feature_columns']
    selected_raw = manifest['selected_variables']
    if not isinstance(fc_raw, list) or not isinstance(selected_raw, list):
        raise ArtifactFormatError('feature_columns/selected_variables 必须是 list')
    selected, feature_columns = _check_name_lists(selected_raw)
    if tuple(fc_raw) != feature_columns:
        raise ArtifactFormatError(
            f'feature_columns 必须等于 tuple(v[:-4] for v in selected_variables): '
            f'{fc_raw!r} != {list(feature_columns)!r}'
        )
    if any(not isinstance(c, str) or not c for c in fc_raw):
        raise ArtifactFormatError('feature_columns 必须是非空字符串')

    ftypes = manifest['feature_types']
    if not isinstance(ftypes, dict) or set(ftypes) != set(feature_columns):
        raise ArtifactFormatError('feature_types 的键必须正好等于 feature_columns')
    if any(ftypes[c] not in ('numeric', 'categorical') for c in feature_columns):
        raise ArtifactFormatError('feature_types 每个值只能是 numeric/categorical')

    coef_raw = manifest['coef']
    if not isinstance(coef_raw, dict):
        raise ArtifactFormatError('manifest.coef 必须是对象')
    if set(coef_raw) != set(selected):
        raise ArtifactFormatError(
            'manifest.coef 的键必须正好等于 selected_variables（不得有 const）: '
            f'缺少={sorted(set(selected) - set(coef_raw))!r}，'
            f'多余={sorted(set(coef_raw) - set(selected))!r}'
        )
    coef = {v: _finite_float(coef_raw[v], f'coef[{v!r}]') for v in selected}
    # 强制按 selected_variables 顺序
    coef = {v: coef[v] for v in selected}
    intercept = _finite_float(manifest['intercept'], 'intercept')

    base_points = _int_field(manifest['base_points'], 'base_points')
    base_odds = _int_field(manifest['base_odds'], 'base_odds')
    pdo = _int_field(manifest['pdo'], 'pdo')

    pkg = manifest['package_version']
    if not isinstance(pkg, str) or not pkg:
        raise ArtifactFormatError('package_version 必须是非空字符串')

    tables = manifest['tables']
    if not isinstance(tables, dict) or set(tables) != {'bins', 'scorecard'}:
        raise ArtifactFormatError("manifest.tables 必须正好有 'bins' 与 'scorecard'")
    expected_files = {'bins': _BINS_NAME, 'scorecard': _SCORECARD_NAME}
    table_bytes: dict[str, bytes] = {}
    for key in ('bins', 'scorecard'):
        info = tables[key]
        if not isinstance(info, dict) or 'file' not in info or 'sha256' not in info:
            raise ArtifactFormatError(f'manifest.tables.{key} 缺少 file/sha256')
        if info['file'] != expected_files[key]:
            raise ArtifactFormatError(
                f"manifest.tables.{key}.file 必须是 {expected_files[key]!r}"
            )
        data = _read_bytes(root / expected_files[key], expected_files[key])
        actual = _sha256(data)
        if str(info['sha256']).lower() != actual:
            raise ArtifactFormatError(
                f'{expected_files[key]} 的 sha256 与 manifest 不符'
            )
        table_bytes[key] = data

    try:
        bins_df = pd.read_parquet(io.BytesIO(table_bytes['bins']))
    except Exception as exc:  # pyarrow / 文件损坏统一转为格式错误
        raise ArtifactFormatError(f'bins.parquet 无法解析: {exc}') from exc
    bins_cat = manifest.get('bins_categorical', {})
    if not isinstance(bins_cat, dict):
        raise ArtifactFormatError('bins_categorical 必须是对象')
    bins = _validate_loaded_bins(bins_df, feature_columns, categorical_meta=bins_cat)

    try:
        records = json.loads(table_bytes['scorecard'].decode('utf-8'))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ArtifactFormatError(f'scorecard.json 不是合法 JSON: {exc}') from exc
    if not isinstance(records, list) or not all(isinstance(r, dict) for r in records):
        raise ArtifactFormatError('scorecard.json 必须是 record 列表')
    try:
        scorecard = pd.DataFrame(records)
    except Exception as exc:
        raise ArtifactFormatError(f'scorecard.json 无法重建 DataFrame: {exc}') from exc
    required_sc = ('variable', 'bin', 'woe', 'score')
    missing_sc = [c for c in required_sc if c not in scorecard.columns]
    if missing_sc:
        raise ArtifactFormatError(f'scorecard.json 缺少列: {missing_sc}')

    current = _package_version()
    if pkg != current:
        warnings.warn(
            f'ScorecardArtifact package_version={pkg!r} 与当前 '
            f'syriskmodels {current!r} 不同；schema_version 相同，继续加载。',
            UserWarning, stacklevel=2,
        )

    return ScorecardArtifact(
        bins=bins,
        scorecard=scorecard,
        feature_columns=feature_columns,
        selected_variables=selected,
        coef=coef,
        intercept=intercept,
        base_points=base_points,
        base_odds=base_odds,
        pdo=pdo,
        schema_version=int(sv),
        package_version=pkg,
        feature_types={c: str(ftypes[c]) for c in feature_columns},
    )


# --------------------------------------------------------------------------- #
# 新样本打分
# --------------------------------------------------------------------------- #

def _duplicated_columns(df: pd.DataFrame) -> list:
    dup_mask = df.columns.duplicated(keep=False)
    dups = df.columns[dup_mask].tolist()
    try:
        return list(dict.fromkeys(dups))
    except TypeError:  # 理论上列名需 hashable；保底
        return dups


def score_new(df: pd.DataFrame, artifact: ScorecardArtifact) -> pd.DataFrame:
    """按已加载的 ``ScorecardArtifact`` 对新样本打分。

    返回 ``df`` 的副本并追加 ``prob``/``score`` 两列；不修改 ``df``。
    校验顺序与异常类型见 w4 设计 §4：结构 → 冲突/类型 → 映射；
    同层错误聚合所有相关列，任何错误都不返回部分结果。
    """
    if not isinstance(df, pd.DataFrame):
        raise ArtifactScoringError(
            f'score_new 需要 DataFrame，收到 {type(df).__name__}'
        )
    if not isinstance(artifact, ScorecardArtifact):
        raise TypeError(
            f'artifact 必须是 ScorecardArtifact，收到 {type(artifact).__name__}'
        )

    # 1) 结构层：重复列名 → 缺列（全部集中报）。
    dups = _duplicated_columns(df)
    if dups:
        names = tuple(str(c) for c in dups)
        raise ArtifactScoringError(
            '输入 DataFrame 列名重复: ' + ', '.join(names), columns=names
        )
    missing = tuple(c for c in artifact.feature_columns if c not in df.columns)
    if missing:
        raise MissingFeatureError(missing)

    # 2) 冲突/类型层。
    conflicts = tuple(c for c in ('prob', 'score') if c in df.columns)
    if conflicts:
        raise ArtifactScoringError(
            '输入 DataFrame 已有输出列: ' + ', '.join(conflicts),
            columns=conflicts,
        )
    bad_types = []
    for col in artifact.feature_columns:
        ftype = artifact.feature_types.get(col, 'categorical')
        series = df[col]
        if ftype == 'numeric':
            if (not pd.api.types.is_numeric_dtype(series.dtype)
                    or pd.api.types.is_bool_dtype(series.dtype)):
                bad_types.append(col)
    if bad_types:
        names = tuple(bad_types)
        raise ArtifactScoringError(
            '输入特征列类型不符（训练为数值列）: ' + ', '.join(names),
            columns=names,
        )

    # 0 行：列齐全且 dtype 合法 → 返回等列空结果（有 prob/score 列）。
    if len(df) == 0:
        out = df.copy()
        out['prob'] = np.array([], dtype=np.float64)
        out['score'] = np.array([], dtype=np.float64)
        return out

    # 3) 映射层：先 woebin_ply（WOE 已是训练时物化值），再作分层检查。
    from syriskmodels.scorecard import woebin_ply

    raw_cols = list(artifact.feature_columns)
    sel = list(artifact.selected_variables)
    X_woe = woebin_ply(df[raw_cols].copy(), artifact.bins,
                       value='woe', no_cores=1)
    missing_woe = tuple(c for c in sel if c not in X_woe.columns)
    if missing_woe:
        raise ArtifactFormatError(
            f'bins 未产出 WOE 列: {list(missing_woe)!r}'
        )
    X_woe = X_woe[sel]

    unseen: dict[str, np.ndarray] = {}
    missing_no_bin: dict[str, np.ndarray] = {}
    details: dict[str, dict[str, Any]] = {}
    for col, wcol in zip(raw_cols, sel):
        raw = df[col]
        woe = X_woe[wcol]
        raw_na = np.asarray(raw.isna().to_numpy(), dtype=bool)
        woe_na = np.asarray(woe.isna().to_numpy(), dtype=bool)
        unseen_mask = (~raw_na) & woe_na
        miss_mask = raw_na & woe_na
        if unseen_mask.any() or miss_mask.any():
            if unseen_mask.any():
                seen_vals = raw.loc[unseen_mask].drop_duplicates().head(5)
                vals = tuple(_json_safe_value(v) for v in seen_vals.tolist())
                unseen[col] = unseen_mask
            else:
                vals = ()
            if miss_mask.any():
                missing_no_bin[col] = miss_mask
            details[col] = {
                'kind': ('both' if unseen_mask.any() and miss_mask.any()
                         else ('unseen' if unseen_mask.any()
                               else 'missing_no_bin')),
                'n_rows': int((unseen_mask | miss_mask).sum()),
                'unseen_n_rows': int(unseen_mask.sum()),
                'missing_no_bin_n_rows': int(miss_mask.sum()),
                'sample_values': vals,
            }

    if unseen:
        union = np.zeros(len(df), dtype=bool)
        for mask in unseen.values():
            union |= mask
        sample_values = {c: details[c]['sample_values'] for c in unseen}
        raise UnseenCategoryError(
            tuple(unseen), n_rows=int(union.sum()),
            sample_values=sample_values, details=details,
        )
    if missing_no_bin:
        union = np.zeros(len(df), dtype=bool)
        for mask in missing_no_bin.values():
            union |= mask
        raise ArtifactScoringError(
            '输入含缺失值但训练无对应 missing 箱，WOE 为空: '
            + ', '.join(missing_no_bin),
            columns=tuple(missing_no_bin), n_rows=int(union.sum()),
            details=details,
        )

    # 4) 输出层：canonical 运算顺序（与 score_samples / GLM predict 对拍）。
    Xc = sm.add_constant(X_woe, has_constant='add')
    beta = np.asarray(
        [artifact.intercept] + [artifact.coef[v] for v in artifact.selected_variables],
        dtype=np.float64,
    )
    eta = np.asarray(Xc, dtype=np.float64) @ beta
    prob = expit(eta)
    A = artifact.pdo / np.log(2)
    B = artifact.base_points - A * np.log(artifact.base_odds)
    score = np.round(A * np.log((1 - prob) / prob) + B)

    out = df.copy()
    out['prob'] = np.asarray(prob, dtype=np.float64)
    out['score'] = np.asarray(score, dtype=np.float64)
    return out


__all__ = [
    'SCHEMA_VERSION', 'ARTIFACT_FORMAT',
    'ScorecardArtifact', 'ScorecardArtifactError', 'ArtifactFormatError',
    'ArtifactVersionError', 'ArtifactScoringError', 'MissingFeatureError',
    'UnseenCategoryError', 'save_artifacts', 'load_artifacts', 'score_new',
]
