# -*- encoding: utf-8 -*-
"""RIPPER rule learner (positive-class rule induction) for binary targets.

This is a compact implementation of the RIPPER idea on top of the shared
IREP primitives: grow conditions with FOIL gain, prune by **net purity**
``(p - n) / (p + n)`` on the prune set, stop the rule list with an MDL
surrogate, and (when ``optimizations >= 1``) try replacement/revision of each
rule before supplementing uncovered positives.

A feature can appear at most once in a rule.  Numeric features therefore
produce only one-sided thresholds (``<=`` or ``>``), never an interval
``[a, b)``.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import pandas as pd

from .candidates import candidate_conditions
from .irep import _grow_rule, _split_class, _validate_labels, foil_gain
from .types import Condition, Rule, RuleSet

__all__ = ["RIPPERLearner"]


# --------------------------------------------------------------------------- #
# Net-purity pruning (RIPPER) and MDL surrogate
# --------------------------------------------------------------------------- #

def _net_purity(rule: Rule, X: pd.DataFrame, y: np.ndarray) -> float:
    """Net purity ``(p - n) / (p + n)`` on ``X/y``; no coverage -> -inf.

    This is *not* the IREP accuracy metric.  ``-inf`` makes an empty cover
    unattractive; a rule that stops covering any prune example is never
    preferred over one that covers some.
    """
    y = np.asarray(y)
    matched = rule.matches(X)
    p = int(np.sum(matched & (y == 1)))
    n = int(np.sum(matched & (y == 0)))
    if p + n == 0:
        return -math.inf
    return (p - n) / (p + n)


def _prune_rule_net_purity(rule: Rule, X_prune: pd.DataFrame,
                           y_prune: np.ndarray) -> Rule:
    """Cohen-style suffix pruning by net purity.

    Try dropping the **last** condition.  If net purity does not decrease,
    keep the shorter rule and try again; otherwise stop.  Only a suffix is
    removed (unlike IREP's delete-any-literal accuracy pruning).
    """
    current = rule
    current_score = _net_purity(current, X_prune, y_prune)
    while current.conditions:
        shorter = Rule(current.conditions[:-1])
        score = _net_purity(shorter, X_prune, y_prune)
        if score >= current_score:
            current, current_score = shorter, score
        else:
            break
    return current


def _binary_entropy_bits(errors: int, total: int) -> float:
    """Ideal code length for a binary error pattern: ``N * H2(E/N)`` bits."""
    if total <= 0 or errors <= 0 or errors >= total:
        return 0.0
    p = errors / total
    return -total * (p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))


def _mdl_cost(rules: Sequence[Rule], X: pd.DataFrame, y,
              n_candidates: int | None = None) -> float:
    """Return the RIPPER-style MDL surrogate used for stopping/optimisation.

    This is an explicit, reproducible *variant* of Cohen's MDL criterion,
    not a bit-for-bit reproduction of the paper's integer codes:

    ``cost = error_bits + description_bits``

    * ``error_bits``: let ``E = #(RuleSet(rules).predict(X) != y)`` and
      ``N = len(y)``; use the ideal binary entropy code
      ``N * H2(E / N)`` (0 when E is 0 or N).
    * ``description_bits``: each rule costs
      ``1 + log2(k + 1) + k * log2(max(n_candidates, 2))`` where
      ``k = len(rule.conditions)``; ``n_candidates`` is the number of
      candidate literals enumerated from the training data.

    All constants are fixed here.  Lower is better; when a new rule makes the
    cost exceed the best cost by more than ``mdl_d_bits`` the caller stops
    and backs out rules down to the best prefix.
    """
    rules = tuple(rules)
    y_arr = np.asarray(y)
    n = len(y_arr)
    if n == 0:
        return 0.0
    predictions = RuleSet(rules).predict(X) if rules else np.zeros(n, dtype=np.int8)
    errors = int(np.sum(predictions != y_arr))
    error_bits = _binary_entropy_bits(errors, n)

    if n_candidates is None:
        n_candidates = len(candidate_conditions(X))
    choices = max(float(n_candidates), 2.0)
    description = 0.0
    for rule in rules:
        k = len(rule.conditions)
        description += 1.0 + math.log2(k + 1.0) + k * math.log2(choices)
    return float(error_bits + description)


# --------------------------------------------------------------------------- #
# Growth helpers
# --------------------------------------------------------------------------- #

def _extend_rule(rule: Rule, X_grow: pd.DataFrame, y_grow: np.ndarray,
                 candidates: list[Condition],
                 max_rule_length: int | None) -> Rule:
    """Greedily continue growing an existing rule with FOIL gain.

    Already-used features are blocked, including ``isna`` and all numeric
    threshold directions, so the one-condition-per-feature rule is preserved.
    """
    y_pos = y_grow == 1
    y_neg = ~y_pos
    current = rule.matches(X_grow)
    chosen = list(rule.conditions)
    used_features = {condition.feature for condition in chosen}
    candidate_masks = [candidate.matches(X_grow) for candidate in candidates]

    while max_rule_length is None or len(chosen) < max_rule_length:
        p0 = int(np.sum(current & y_pos))
        n0 = int(np.sum(current & y_neg))
        if p0 == 0 or n0 == 0:
            break
        best_gain = -math.inf
        best_idx = -1
        for i, candidate in enumerate(candidates):
            if candidate.feature in used_features:
                continue
            new_mask = current & candidate_masks[i]
            if np.array_equal(new_mask, current):
                continue
            p1 = int(np.sum(new_mask & y_pos))
            if p1 == 0:
                continue
            n1 = int(np.sum(new_mask & y_neg))
            gain = foil_gain(p0, n0, p1, n1)
            if gain > best_gain:
                best_gain = gain
                best_idx = i
        if best_idx < 0:
            break
        condition = candidates[best_idx]
        chosen.append(condition)
        used_features.add(condition.feature)
        current = current & candidate_masks[best_idx]
    return Rule(tuple(chosen))


def _rule_covers_positive(rule: Rule, X: pd.DataFrame, y: np.ndarray) -> bool:
    matched = rule.matches(X)
    return bool(np.any(matched & (y == 1)))


def _rule_is_valid(rule: Rule | None, X: pd.DataFrame, y: np.ndarray) -> bool:
    """Reject None, mixed-data empty rules, and rules with no training positives."""
    if rule is None:
        return False
    if not rule.conditions and bool(np.any(y == 0)):
        return False
    return _rule_covers_positive(rule, X, y)


# --------------------------------------------------------------------------- #
# Learner
# --------------------------------------------------------------------------- #

class RIPPERLearner:
    """RIPPER positive-class rule learner for binary 0/1 targets.

    Parameters
    ----------
    random_state:
        Seed for ``numpy.random.default_rng``; controls the per-class
        grow/prune splits and therefore is deterministic for a fixed seed.
    grow_ratio:
        Per-class fraction used for growing; the remainder is used for
        prune-set evaluation/POST pruning.
    max_rule_length, max_rules:
        Optional defensive caps (``None`` = unlimited).
    mdl_d_bits:
        Tolerance above the best MDL cost before the rule list stops and
        rolls back to the best prefix (default 64.0).
    optimizations:
        0 = IREP* initial rules only; 1 = one optimisation round (default,
        RIPPER); 2 = two rounds (RIPPER2).  Each round tries the original,
        a replacement grown from an empty rule, and a revision continued
        from the original rule, choosing the one with the lowest whole-rule-
        set MDL on the prune split, then supplements uncovered positives.
    min_category_count, max_thresholds_per_feature:
        Passed to :func:`candidate_conditions` unchanged.

    Attributes
    ----------
    rules_:
        ``tuple[Rule, ...]`` learned in order.
    default_label_:
        Always 0; a row is positive if any rule matches it.
    mdl_bits_:
        MDL surrogate cost of the final rule set on the full training set.
    """

    def __init__(
        self,
        random_state=0,
        grow_ratio: float = 2 / 3,
        max_rule_length: int | None = None,
        max_rules: int | None = None,
        mdl_d_bits: float = 64.0,
        optimizations: int = 1,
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
        if (isinstance(mdl_d_bits, bool)
                or not isinstance(mdl_d_bits, (int, float, np.number))
                or not math.isfinite(float(mdl_d_bits))
                or float(mdl_d_bits) < 0):
            raise ValueError("mdl_d_bits must be a finite non-negative number")
        if (
            isinstance(optimizations, bool)
            or not isinstance(optimizations, (int, np.integer))
            or int(optimizations) < 0
        ):
            raise ValueError("optimizations must be a non-negative integer")

        # Reuse the same argument checks as the IREP learner for candidate
        # settings is delegated to candidate_conditions during fit.
        self.random_state = random_state
        self.grow_ratio = grow_ratio
        self.max_rule_length = (
            None if max_rule_length is None else int(max_rule_length)
        )
        self.max_rules = None if max_rules is None else int(max_rules)
        self.mdl_d_bits = float(mdl_d_bits)
        self.optimizations = int(optimizations)
        self.min_category_count = min_category_count
        self.max_thresholds_per_feature = max_thresholds_per_feature
        self.rules_: tuple[Rule, ...] = ()
        self.default_label_: int = 0
        self.mdl_bits_: float = 0.0

    # -- data helpers ---------------------------------------------------- #

    def _candidate_kwargs(self) -> dict:
        return {
            "min_category_count": self.min_category_count,
            "max_thresholds_per_feature": self.max_thresholds_per_feature,
        }

    def _grow_prune_one(self, X: pd.DataFrame, y: np.ndarray,
                        remaining: np.ndarray, rng) -> Rule | None:
        """Grow and net-purity-prune one rule on the remaining example set."""
        rem_y = y[remaining]
        pos = remaining[rem_y == 1]
        neg = remaining[rem_y == 0]
        if len(pos) == 0:
            return None

        pos_grow, pos_prune = _split_class(pos, self.grow_ratio, rng)
        neg_grow, neg_prune = _split_class(neg, self.grow_ratio, rng)
        grow_idx = np.sort(np.concatenate([pos_grow, neg_grow]))
        prune_idx = np.sort(np.concatenate([pos_prune, neg_prune]))

        X_grow = X.iloc[grow_idx]
        y_grow = y[grow_idx]
        candidates = candidate_conditions(X_grow, **self._candidate_kwargs())
        rule = _grow_rule(X_grow, y_grow, candidates, self.max_rule_length)
        if rule is None:
            return None

        # Tiny input may leave a class no prune examples; same deterministic
        # fallback as IREP: evaluate on grow rather than crashing.
        eval_idx = prune_idx if len(prune_idx) > 0 else grow_idx
        pruned = _prune_rule_net_purity(rule, X.iloc[eval_idx], y[eval_idx])
        if not _rule_is_valid(pruned, X, y):
            return None
        covered = pruned.matches(X.iloc[remaining])
        if not bool(np.any(covered & (rem_y == 1))):
            return None
        return pruned

    def _rules_cover(self, rules: Sequence[Rule], X: pd.DataFrame) -> np.ndarray:
        return RuleSet(tuple(rules)).predict(X).astype(bool)

    def _remaining_after(self, rules: Sequence[Rule], X: pd.DataFrame,
                         y: np.ndarray) -> np.ndarray:
        covered = self._rules_cover(rules, X)
        # Remaining means not covered by any accepted rule; positives only
        # drive further learning, negatives stay relevant as counterexamples.
        return np.flatnonzero(~covered)

    # -- initial IREP* rule list ----------------------------------------- #

    def _fit_initial(self, X: pd.DataFrame, y: np.ndarray, rng,
                     n_candidates: int) -> tuple[Rule, ...]:
        learned: list[Rule] = []
        remaining = np.arange(len(X), dtype=int)
        best_cost = _mdl_cost((), X, y, n_candidates)
        best_len = 0

        while len(remaining) and (
            self.max_rules is None or len(learned) < self.max_rules
        ):
            if not bool(np.any(y[remaining] == 1)):
                break
            rule = self._grow_prune_one(X, y, remaining, rng)
            if rule is None:
                break
            learned.append(rule)
            covered = rule.matches(X.iloc[remaining])
            remaining = remaining[~covered]
            cost = _mdl_cost(learned, X, y, n_candidates)
            self.mdl_bits_ = cost
            if cost < best_cost:
                best_cost, best_len = cost, len(learned)
            if cost > best_cost + self.mdl_d_bits:
                # Back out to the best prefix (not simply the last rule).
                learned = learned[:best_len]
                break
        return tuple(learned)

    # -- optimise: original vs replacement vs revision ------------------- #

    def _optimize_once(self, rules: tuple[Rule, ...], X: pd.DataFrame,
                       y: np.ndarray, rng, n_candidates: int) -> tuple[Rule, ...]:
        if not rules:
            return rules
        pos = np.flatnonzero(y == 1)
        neg = np.flatnonzero(y == 0)
        pos_grow, pos_prune = _split_class(pos, self.grow_ratio, rng)
        neg_grow, neg_prune = _split_class(neg, self.grow_ratio, rng)
        grow_idx = np.sort(np.concatenate([pos_grow, neg_grow]))
        prune_idx = np.sort(np.concatenate([pos_prune, neg_prune]))
        if len(prune_idx) == 0:
            prune_idx = grow_idx
        X_grow = X.iloc[grow_idx]
        y_grow = y[grow_idx]
        X_prune = X.iloc[prune_idx]
        y_prune = y[prune_idx]
        candidates = candidate_conditions(X_grow, **self._candidate_kwargs())

        current = list(rules)
        for i in range(len(current)):
            original = current[i]
            best_rules = list(current)
            best_cost = _mdl_cost(best_rules, X_prune, y_prune, n_candidates)

            # 1) Replacement: grow afresh from the empty conjunction.
            replacement = _grow_rule(
                X_grow, y_grow, candidates, self.max_rule_length
            )
            if replacement is not None:
                replacement = _prune_rule_net_purity(
                    replacement, X_prune, y_prune
                )
                if _rule_is_valid(replacement, X, y):
                    trial = list(current)
                    trial[i] = replacement
                    cost = _mdl_cost(trial, X_prune, y_prune, n_candidates)
                    if cost < best_cost:
                        best_rules, best_cost = trial, cost

            # 2) Revision: continue growing from the original rule, then prune.
            revision = _extend_rule(
                original, X_grow, y_grow, candidates,
                self.max_rule_length,
            )
            revision = _prune_rule_net_purity(revision, X_prune, y_prune)
            if _rule_is_valid(revision, X, y):
                trial = list(current)
                trial[i] = revision
                cost = _mdl_cost(trial, X_prune, y_prune, n_candidates)
                if cost < best_cost:
                    best_rules, best_cost = trial, cost

            current = best_rules
        return tuple(current)

    def _supplement(self, rules: tuple[Rule, ...], X: pd.DataFrame,
                    y: np.ndarray, rng, n_candidates: int) -> tuple[Rule, ...]:
        """IREP* supplement: grow rules for positives left uncovered.

        The same MDL tolerance guards this stage against adding rules whose
        whole-rule-set cost is more than ``mdl_d_bits`` above the best prefix.
        """
        current = list(rules)
        remaining = self._remaining_after(current, X, y)
        best_cost = _mdl_cost(current, X, y, n_candidates)
        best_len = len(current)
        while len(remaining) and (
            self.max_rules is None or len(current) < self.max_rules
        ):
            if not bool(np.any(y[remaining] == 1)):
                break
            rule = self._grow_prune_one(X, y, remaining, rng)
            if rule is None:
                break
            current.append(rule)
            covered = rule.matches(X.iloc[remaining])
            remaining = remaining[~covered]
            cost = _mdl_cost(current, X, y, n_candidates)
            if cost < best_cost:
                best_cost, best_len = cost, len(current)
            if cost > best_cost + self.mdl_d_bits:
                current = current[:best_len]
                break
        return tuple(current)

    # -- public API ------------------------------------------------------ #

    def fit(self, X: pd.DataFrame, y) -> "RIPPERLearner":
        """Fit an ordered RIPPER rule list on ``X`` and 0/1 labels ``y``."""
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame")
        y_arr = _validate_labels(X, y)
        self.rules_ = ()
        self.default_label_ = 0
        self.mdl_bits_ = 0.0
        if len(X) == 0:
            return self

        rng = np.random.default_rng(self.random_state)
        candidates = candidate_conditions(X, **self._candidate_kwargs())
        n_candidates = len(candidates)

        rules = self._fit_initial(X, y_arr, rng, n_candidates)
        self.rules_ = rules

        if self.optimizations > 0 and self.rules_:
            for _ in range(self.optimizations):
                before = self.rules_
                before_cost = _mdl_cost(before, X, y_arr, n_candidates)
                trial = self._optimize_once(
                    before, X, y_arr, rng, n_candidates
                )
                trial = self._supplement(trial, X, y_arr, rng, n_candidates)
                # The alternatives are ranked by prune-split MDL; this
                # whole-training guard keeps an optimisation round from
                # leaving the returned rule set worse than before it.
                if _mdl_cost(trial, X, y_arr, n_candidates) <= before_cost:
                    self.rules_ = trial
                if not self.rules_:
                    break

        self.mdl_bits_ = _mdl_cost(self.rules_, X, y_arr, n_candidates)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict 1 when any learned rule matches, otherwise 0 (int8)."""
        if len(self.rules_) == 0:
            return np.zeros(len(X), dtype=np.int8)
        return RuleSet(self.rules_).predict(X)
