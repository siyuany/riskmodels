# -*- encoding: utf-8 -*-
"""Rule representation primitives for IREP/RIPPER.

A :class:`Condition` is a single predicate on one feature, a :class:`Rule` is
an AND-combination of conditions, and a :class:`RuleSet` predicts the positive
class (1) for rows covered by any rule and ``default_label`` otherwise.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any, Literal

import numpy as np


_VALID_OPS = ("<=", ">", "==", "isna")


def _format_value(value: Any) -> str:
    """Format a condition literal readably without numpy repr prefixes."""
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if value is True:
        return "True"
    if value is False:
        return "False"
    return str(value)


@dataclass(frozen=True)
class Condition:
    """A single readable predicate on one feature.

    ``op`` supports ``"<="``, ``">"``, ``"=="`` and ``"isna"``.  Missing
    comparisons (pandas nullable dtypes' ``pd.NA``) are treated as False in
    :meth:`matches`; the ``isna`` operator exposes missingness explicitly.
    """

    feature: str
    op: Literal["<=", ">", "==", "isna"]
    value: Any = None

    def __post_init__(self) -> None:
        if self.op not in _VALID_OPS:
            raise ValueError(
                f"Unsupported Condition.op {self.op!r}; expected one of {_VALID_OPS}"
            )
        if self.op == "isna":
            object.__setattr__(self, "value", None)

    def matches(self, X):
        """Return a positional ``numpy.ndarray[bool]`` for this predicate."""
        s = X[self.feature]
        if self.op == "isna":
            mask = s.isna()
        elif self.op == "<=":
            mask = s <= self.value
        elif self.op == ">":
            mask = s > self.value
        else:  # ==
            mask = s.eq(self.value)
        # Nullable dtypes yield pandas.NA in comparisons.  pd.NA is not True;
        # fill it with False before converting to a plain numpy bool array.
        if hasattr(mask, "fillna"):
            mask = mask.fillna(False)
        return np.asarray(mask, dtype=bool)

    def __str__(self) -> str:
        if self.op == "isna":
            return f"{self.feature} isna"
        return f"{self.feature} {self.op} {_format_value(self.value)}"


@dataclass(frozen=True)
class Rule:
    """An AND-combination of conditions (empty conditions match all rows)."""

    conditions: tuple[Condition, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.conditions, tuple):
            object.__setattr__(self, "conditions", tuple(self.conditions))

    def matches(self, X):
        """Return a positional bool array: all conditions must hold."""
        matched = np.ones(len(X), dtype=bool)
        for condition in self.conditions:
            matched &= condition.matches(X)
        return matched

    def __str__(self) -> str:
        return " AND ".join(str(condition) for condition in self.conditions)


@dataclass(frozen=True)
class RuleSet:
    """An ordered set of rules; any hit predicts 1, otherwise default_label."""

    rules: tuple[Rule, ...]
    default_label: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.rules, tuple):
            object.__setattr__(self, "rules", tuple(self.rules))

    def predict(self, X):
        """Predict 0/1 by position into ``X`` as an int8 numpy array."""
        out = np.full(len(X), self.default_label, dtype=np.int8)
        for rule in self.rules:
            out[rule.matches(X)] = 1
        return out


__all__ = ["Condition", "Rule", "RuleSet"]
