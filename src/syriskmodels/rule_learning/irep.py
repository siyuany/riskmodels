# -*- encoding: utf-8 -*-
"""IREP rule learner (positive-class rule induction) for binary targets.

The learner follows the IREP main loop: split the remaining positive and
negative examples separately into grow/prune sets, grow a rule with FOIL
information gain, prune it with IREP accuracy on the prune set, delete the
examples covered by the accepted rule, and repeat.  Rules are pure
conjunctions: **a feature may appear at most once in a rule**, so a numeric
feature can express a single threshold side (``<= t`` or ``> t``) but never
both sides of an interval ``[a, b)``.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from .candidates import candidate_conditions
from .types import Condition, Rule, RuleSet

__all__ = ["IREPLearner", "foil_gain"]


def foil_gain(p0: float, n0: float, p1: float, n1: float) -> float:
    """FOIL information gain for a candidate condition.

    ``p0, n0`` are positive/negative counts covered before adding the
    candidate; ``p1, n1`` are counts covered after.  The formula is

    ``p1 * (log2(p1/(p1+n1)) - log2(p0/(p0+n0)))``.

    Protections: ``p0 == 0`` (no positive base) or ``p1 == 0`` (a condition
    covering no positive example) returns ``-inf`` so the candidate cannot be
    chosen.  When ``n0 == 0`` the base uses ``n0 + 0.5`` to avoid a degenerate
    zero-denominator ratio (per the IREP/RIPPER plan).
    """
    if p0 <= 0 or p1 <= 0:
        return -math.inf
    if n0 == 0:
        n0 = n0 + 0.5
    p0_ratio = p0 / (p0 + n0)
    p1_ratio = p1 / (p1 + n1)
    return float(p1 * (math.log2(p1_ratio) - math.log2(p0_ratio)))


def _validate_labels(X: pd.DataFrame, y) -> np.ndarray:
    """Return positional 0/1 labels; reject non-binary/string/missing labels."""
    if len(y) != len(X):
        raise ValueError(f"y length {len(y)} != X rows {len(X)}")
    y_series = pd.Series(y).reset_index(drop=True)
    if len(y_series) == 0:
        return np.array([], dtype=np.int8)
    dtype = y_series.dtype
    if not (
        pd.api.types.is_bool_dtype(dtype)
        or pd.api.types.is_integer_dtype(dtype)
        or pd.api.types.is_float_dtype(dtype)
    ):
        raise ValueError(
            "y must contain only binary 0/1 labels (bool or numeric); "
            f"got dtype {dtype}"
        )
    if bool(y_series.isna().any()):
        raise ValueError("y must contain only binary 0/1 labels; missing values found")
    values = y_series.to_numpy()
    if not bool(np.all((values == 0) | (values == 1))):
        raise ValueError("y must contain only binary 0/1 labels")
    return y_series.astype(np.int8).to_numpy()


def _split_class(indices: np.ndarray, grow_ratio: float, rng) -> tuple[np.ndarray, np.ndarray]:
    """Shuffle one class's indices and split into grow/prune by position."""
    n = len(indices)
    if n == 0:
        empty = np.array([], dtype=int)
        return empty, empty
    perm = rng.permutation(indices)
    if n == 1:
        return perm, np.array([], dtype=int)
    n_grow = int(round(n * grow_ratio))
    n_grow = max(1, min(n - 1, n_grow))
    return perm[:n_grow], perm[n_grow:]


def _grow_rule(
    X_grow: pd.DataFrame,
    y_grow: np.ndarray,
    candidates: list[Condition],
    max_rule_length: int | None,
) -> Rule | None:
    """Greedily grow one conjunction on the grow set (FOIL gain)."""
    y_pos = y_grow == 1
    if not bool(y_pos.any()):
        return None
    has_negatives = bool(np.any(y_grow == 0))

    n_rows = len(y_grow)
    current = np.ones(n_rows, dtype=bool)
    chosen: list[Condition] = []
    used_features: set[str] = set()

    # Masks are invariant for a fixed grow set; compute them once per rule.
    candidate_masks = [candidate.matches(X_grow) for candidate in candidates]

    while max_rule_length is None or len(chosen) < max_rule_length:
        p0 = int(np.sum(current & y_pos))
        n0 = int(np.sum(current & (y_grow == 0)))
        if n0 == 0:
            break

        best_gain = -math.inf
        best_idx = -1
        for i, candidate in enumerate(candidates):
            if candidate.feature in used_features:
                continue
            new_mask = current & candidate_masks[i]
            if np.array_equal(new_mask, current):
                continue  # does not narrow the current cover
            p1 = int(np.sum(new_mask & y_pos))
            if p1 == 0:
                continue
            n1 = int(np.sum(new_mask & (y_grow == 0)))
            gain = foil_gain(p0, n0, p1, n1)
            if gain > best_gain:
                best_gain = gain
                best_idx = i

        if best_idx < 0:
            break  # no usable candidate: stop growth with the current body

        candidate = candidates[best_idx]
        chosen.append(candidate)
        used_features.add(candidate.feature)  # at most one condition per feature
        current = current & candidate_masks[best_idx]

    # No usable candidates on a mixed grow set means "stop without learning a
    # rule" (Task 2).  Only an all-positive grow set legitimately yields the
    # empty conjunction (always predict 1).
    if not chosen and has_negatives:
        return None
    return Rule(tuple(chosen))


def _irep_accuracy(rule: Rule, X_prune: pd.DataFrame, y_prune: np.ndarray):
    """Return IREP accuracy v, plus prune-set positive/negative totals."""
    P = int(np.sum(y_prune == 1))
    N = int(np.sum(y_prune == 0))
    total = P + N
    if total == 0:
        return math.nan, P, N
    matched = rule.matches(X_prune)
    p = int(np.sum(matched & (y_prune == 1)))
    n = int(np.sum(matched & (y_prune == 0)))
    return (p + (N - n)) / total, P, N


def _prune_rule(rule: Rule, X_prune: pd.DataFrame, y_prune: np.ndarray):
    """Delete the single best condition repeatedly while IREP accuracy gains."""
    current = rule
    current_v, P, N = _irep_accuracy(current, X_prune, y_prune)
    if P + N == 0:
        return current, current_v, P, N

    while current.conditions:
        best_rule = None
        best_v = current_v
        conditions = current.conditions
        for i in range(len(conditions)):
            candidate = Rule(conditions[:i] + conditions[i + 1:])
            v, _p, _n = _irep_accuracy(candidate, X_prune, y_prune)
            if v > best_v:
                best_v = v
                best_rule = candidate
        if best_rule is None:
            break
        current = best_rule
        current_v = best_v

    return current, current_v, P, N


class IREPLearner:
    """IREP positive-class rule learner for binary 0/1 targets.

    Each round splits the remaining positives and negatives separately into
    grow/prune sets (using a per-fit ``numpy.random.default_rng(random_state)``),
    grows one rule by FOIL gain, prunes it with IREP accuracy
    ``v = (p + (N - n)) / (P + N)`` on the prune set, stops immediately when
    ``v <= N / (P + N)``, and removes all examples covered by an accepted rule.
    ``predict`` uses any-rule-hit → 1, otherwise 0.

    A feature can appear at most once in a rule.  Numeric features therefore
    produce only single-sided threshold rules, never an interval ``[a, b)``.
    """

    def __init__(
        self,
        random_state=0,
        grow_ratio: float = 2 / 3,
        max_rule_length: int | None = None,
        max_rules: int | None = None,
        min_category_count: int = 1,
        max_thresholds_per_feature: int | None = None,
    ):
        if not (0 < grow_ratio < 1):
            raise ValueError("grow_ratio must be strictly between 0 and 1")
        if max_rule_length is not None and (
            isinstance(max_rule_length, bool)
            or not isinstance(max_rule_length, (int, np.integer))
            or int(max_rule_length) < 0
        ):
            raise ValueError("max_rule_length must be None or a non-negative integer")
        if max_rules is not None and (
            isinstance(max_rules, bool)
            or not isinstance(max_rules, (int, np.integer))
            or int(max_rules) < 0
        ):
            raise ValueError("max_rules must be None or a non-negative integer")
        self.random_state = random_state
        self.grow_ratio = grow_ratio
        self.max_rule_length = (
            None if max_rule_length is None else int(max_rule_length)
        )
        self.max_rules = None if max_rules is None else int(max_rules)
        self.min_category_count = min_category_count
        self.max_thresholds_per_feature = max_thresholds_per_feature
        self.rules_: tuple[Rule, ...] = ()
        self.default_label_: int = 0

    def fit(self, X: pd.DataFrame, y) -> "IREPLearner":
        """Learn an ordered tuple of rules on ``X`` from 0/1 labels ``y``."""
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame")
        y_arr = _validate_labels(X, y)
        self.rules_ = ()
        self.default_label_ = 0
        rng = np.random.default_rng(self.random_state)

        remaining = np.arange(len(X), dtype=int)
        learned: list[Rule] = []

        while len(remaining) > 0 and (
            self.max_rules is None or len(learned) < self.max_rules
        ):
            rem_y = y_arr[remaining]
            pos = remaining[rem_y == 1]
            neg = remaining[rem_y == 0]
            if len(pos) == 0:
                break

            pos_grow, pos_prune = _split_class(pos, self.grow_ratio, rng)
            neg_grow, neg_prune = _split_class(neg, self.grow_ratio, rng)
            grow_idx = np.sort(np.concatenate([pos_grow, neg_grow]))
            prune_idx = np.sort(np.concatenate([pos_prune, neg_prune]))

            X_grow = X.iloc[grow_idx]
            y_grow = y_arr[grow_idx]
            candidates = candidate_conditions(
                X_grow,
                min_category_count=self.min_category_count,
                max_thresholds_per_feature=self.max_thresholds_per_feature,
            )
            rule = _grow_rule(
                X_grow, y_grow, candidates, self.max_rule_length
            )
            if rule is None:
                break

            # Tiny data may leave no separate prune examples (one observation
            # for a class under the default split).  In that case evaluate on
            # the grow set as a deterministic fallback; larger data uses the
            # true prune set exclusively.
            eval_idx = prune_idx if len(prune_idx) > 0 else grow_idx
            X_prune = X.iloc[eval_idx]
            y_prune = y_arr[eval_idx]
            pruned, v, P, N = _prune_rule(rule, X_prune, y_prune)
            if P + N == 0:
                break
            # An empty conjunction (always predict 1) is only legitimate for
            # an all-positive training set.  Mixed labels must never accept a
            # prune-to-empty or no-candidate empty rule.
            if not pruned.conditions and bool(np.any(y_arr == 0)):
                break
            if v <= N / (P + N):
                break  # not better than always-negative baseline

            # Accept only if the rule still covers a positive on the remaining
            # data (and advances the reduction), otherwise stop to avoid loops.
            rem_X = X.iloc[remaining]
            rem_y = y_arr[remaining]
            covered = pruned.matches(rem_X)
            if not bool(np.any(covered & (rem_y == 1))):
                break

            learned.append(pruned)
            remaining = remaining[~covered]

        self.rules_ = tuple(learned)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict 1 when any learned rule matches, otherwise 0 (int8)."""
        if len(self.rules_) == 0:
            return np.zeros(len(X), dtype=np.int8)
        return RuleSet(self.rules_).predict(X)
