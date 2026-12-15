# -*- encoding: utf-8 -*-
"""Candidate literal conditions for IREP/RIPPER rule learning."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .types import Condition

__all__ = ["candidate_conditions"]


def _to_python_scalar(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    return value


def _numeric_thresholds(values: np.ndarray, limit: int | None) -> list[float]:
    """Midpoints between adjacent distinct finite values.

    If ``limit`` is given, pick at most ``limit`` boundaries by frequency:
    cumulative counts are cut at the equal-frequency quantiles k/(limit+1).
    The returned thresholds are strictly increasing.
    """
    uniq, counts = np.unique(values, return_counts=True)
    n_gaps = len(uniq) - 1
    if n_gaps <= 0:
        return []

    if limit is None or limit >= n_gaps:
        gap_indices = list(range(n_gaps))
    else:
        total = counts.sum()
        targets = total * np.arange(1, limit + 1) / (limit + 1)
        cumulative = np.cumsum(counts)
        gap_indices = np.unique(
            np.minimum(np.searchsorted(cumulative, targets, side="left"), n_gaps - 1)
        ).tolist()

    thresholds: list[float] = []
    for idx in gap_indices:
        lo, hi = uniq[idx], uniq[idx + 1]
        mid = lo + (hi - lo) / 2.0
        # A midpoint at/beyond an endpoint cannot separate the two sides
        # (e.g. adjacent huge floats, or an endpoint that was +/-inf).
        if not (np.isfinite(mid) and lo < mid < hi):
            continue
        mid = float(mid)
        if not thresholds or thresholds[-1] != mid:
            thresholds.append(mid)
    return thresholds


def _category_conditions(
    feature: str, s: pd.Series, min_category_count: int
) -> list[Condition]:
    """``== value`` candidates in first-occurrence order, filtered by count."""
    present = s.dropna()
    if present.empty:
        return []
    counts = present.value_counts(dropna=True)
    conditions = []
    for value in pd.unique(present):
        # value_counts is keyed by the same native scalar type; count missing
        # values are excluded above.
        if counts.get(value, 0) >= min_category_count:
            conditions.append(Condition(feature, "==", _to_python_scalar(value)))
    return conditions


def candidate_conditions(
    X: pd.DataFrame,
    *,
    min_category_count: int = 1,
    max_thresholds_per_feature: int | None = None,
) -> list[Condition]:
    """Enumerate deterministic candidate literals for ``X``'s columns.

    Order is: input column order; for numeric columns, ascending thresholds
    (midpoints of adjacent distinct finite values), emitting ``<= t`` then
    ``> t`` for each; for categorical/string/bool columns, ``== v`` in
    first-occurrence order; an ``isna`` condition is appended for a column
    with missing values after its value conditions.  Values like ``NaN`` or
    ``pd.NA`` never produce a comparison literal (missingness is expressed
    only by ``isna``).

    ``max_thresholds_per_feature`` (None = all midpoints) caps numeric
    thresholds using equal-frequency cumulative-count quantiles.  Category
    values whose training frequency is below ``min_category_count`` are
    skipped.  ``X`` is not modified.
    """
    if (
        isinstance(min_category_count, bool)
        or not isinstance(min_category_count, (int, np.integer))
        or int(min_category_count) < 1
    ):
        raise ValueError("min_category_count must be a positive integer")
    if max_thresholds_per_feature is not None:
        if (
            isinstance(max_thresholds_per_feature, bool)
            or not isinstance(max_thresholds_per_feature, (int, np.integer))
            or int(max_thresholds_per_feature) < 0
        ):
            raise ValueError("max_thresholds_per_feature must be None or a non-negative integer")
        max_thresholds_per_feature = int(max_thresholds_per_feature)

    conditions: list[Condition] = []
    for feature in X.columns:
        s = X[feature]
        numeric = pd.api.types.is_numeric_dtype(s.dtype) and not pd.api.types.is_bool_dtype(
            s.dtype
        )
        if numeric:
            arr = s.dropna().to_numpy(dtype=float)
            finite = arr[np.isfinite(arr)]
            for threshold in _numeric_thresholds(finite, max_thresholds_per_feature):
                conditions.append(Condition(feature, "<=", threshold))
                conditions.append(Condition(feature, ">", threshold))
        else:
            conditions.extend(
                _category_conditions(feature, s, int(min_category_count))
            )
        if bool(s.isna().any()):
            conditions.append(Condition(feature, "isna", None))

    return conditions
