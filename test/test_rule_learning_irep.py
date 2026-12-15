# -*- encoding: utf-8 -*-
"""Task 2: IREPLearner, FOIL gain, determinism, boundaries and monotonic rules."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from syriskmodels.rule_learning import (
    Condition,
    IREPLearner,
    Rule,
    candidate_conditions,
    foil_gain,
)
from syriskmodels.rule_learning.irep import _split_class


def test_foil_gain_plan_formula_and_protections():
    g = foil_gain(10, 10, 8, 2)
    assert g == pytest.approx(8 * (np.log2(8 / 10) - np.log2(10 / 20)))
    assert g == pytest.approx(8 * (math.log2(0.8) - math.log2(0.5)))
    # No positive base / candidate covering no positive cannot be chosen.
    assert foil_gain(0, 10, 5, 0) == -math.inf
    assert foil_gain(10, 10, 0, 0) == -math.inf
    # n0 == 0 protection uses n0 + 0.5 in the base ratio.
    expected = 5 * (math.log2(1.0) - math.log2(10 / 10.5))
    assert foil_gain(10, 0, 5, 0) == pytest.approx(expected)


def test_plan_example_learns_simple_rule_deterministically():
    X = pd.DataFrame({"x": np.arange(10), "noise": [0, 1] * 5})
    y = pd.Series((np.arange(10) <= 2).astype(int))
    m = IREPLearner(random_state=7)
    assert m.fit(X, y) is m
    assert isinstance(m.rules_, tuple)
    assert m.predict(X).tolist() == y.tolist()
    assert "x <= 2.5" in str(m.rules_[0]) or "x <= 2.0" in str(m.rules_[0])
    assert m.default_label_ == 0

    m2 = IREPLearner(random_state=7).fit(X, y)
    assert m2.rules_ == m.rules_

    # The default prediction for a row outside every rule is 0.
    out = pd.DataFrame({"x": [99.0], "noise": [0]})
    assert m.predict(out).tolist() == [0]

    # No positive examples -> empty rule tuple, all-zero prediction.
    m0 = IREPLearner().fit(X, pd.Series([0] * 10))
    assert m0.rules_ == ()
    assert m0.predict(X).tolist() == [0] * 10


def test_all_positive_labels_fit_and_predict():
    X = pd.DataFrame({"x": np.arange(6)})
    m = IREPLearner().fit(X, pd.Series([1] * 6))
    assert m.predict(X).tolist() == [1] * 6


def test_no_candidate_with_mixed_labels_stops_without_empty_rule():
    # Reviewer regression: all x equal => no numeric candidate; 7 positives /
    # 3 negatives must NOT accept the empty conjunction (which would predict 1
    # everywhere).  "No candidate" stops without adding a rule.
    X = pd.DataFrame({"x": [1.0] * 10})
    y = pd.Series([1] * 7 + [0] * 3)
    m = IREPLearner(random_state=0).fit(X, y)
    assert m.rules_ == ()
    assert m.predict(X).tolist() == [0] * 10

    # Category candidates are also all filtered out at min_category_count=2.
    Xc = pd.DataFrame({"cat": ["rare"] * 10})
    mc = IREPLearner(random_state=0, min_category_count=2).fit(Xc, y)
    assert mc.rules_ == ()
    assert mc.predict(Xc).tolist() == [0] * 10


def test_binary_label_validation():
    X = pd.DataFrame({"x": [0.0, 1.0]})
    for bad in (
        [1, 2],
        ["0", "1"],
        [0, np.nan],
        [0, 1.5],
    ):
        with pytest.raises(ValueError):
            IREPLearner().fit(X, pd.Series(bad))
    with pytest.raises(ValueError):
        IREPLearner().fit(X, pd.Series([0, 1, 0]))
    # Booleans are accepted as 0/1 labels and behave like integers.
    Xp = pd.DataFrame({"x": np.arange(10), "noise": [0, 1] * 5})
    yp = pd.Series((np.arange(10) <= 2).astype(bool))
    mb = IREPLearner(random_state=7).fit(Xp, yp)
    mi = IREPLearner(random_state=7).fit(Xp, yp.astype(int))
    assert mb.rules_ == mi.rules_


def test_duplicate_index_is_matched_by_position_everywhere():
    X = pd.DataFrame(
        {"x": np.arange(10), "noise": [0, 1] * 5},
        index=[0, 0, 1, 1, 2, 2, 3, 3, 4, 4],
    )
    y = pd.Series(
        (np.arange(10) <= 2).astype(int),
        index=[0, 0, 1, 1, 2, 2, 3, 3, 4, 4],
    )
    m = IREPLearner(random_state=7).fit(X, y)
    base = IREPLearner(random_state=7).fit(
        pd.DataFrame({"x": np.arange(10), "noise": [0, 1] * 5}),
        pd.Series((np.arange(10) <= 2).astype(int)),
    )
    assert m.rules_ == base.rules_
    assert m.predict(X).tolist() == base.predict(
        pd.DataFrame({"x": np.arange(10), "noise": [0, 1] * 5})
    ).tolist()


def test_missing_value_isna_condition_is_learnable():
    X = pd.DataFrame({
        "cat": pd.Series(["a"] * 6 + [pd.NA] * 6, dtype="string"),
    })
    y = pd.Series([0] * 6 + [1] * 6)
    m = IREPLearner(random_state=0).fit(X, y)
    assert m.predict(X).tolist() == y.tolist()
    assert any(c.op == "isna" for r in m.rules_ for c in r.conditions)
    assert any(isinstance(c, Condition) for r in m.rules_ for c in r.conditions)


def test_max_rule_length_and_two_condition_rule():
    X = pd.DataFrame({"x": np.arange(20), "cat": ["a", "b"] * 10})
    y = pd.Series(np.where((X["x"] <= 5) & (X["cat"] == "a"), 1, 0))
    full = IREPLearner(random_state=0).fit(X, y)
    assert len(full.rules_) == 1
    assert len(full.rules_[0].conditions) == 2
    assert full.predict(X).tolist() == y.tolist()

    short = IREPLearner(random_state=0, max_rule_length=1).fit(X, y)
    assert short.rules_
    assert all(len(r.conditions) <= 1 for r in short.rules_)


def test_max_rules_caps_accepted_rules():
    X = pd.DataFrame({"x": np.arange(20)})
    y = pd.Series(((X["x"] <= 2) | (X["x"] >= 17)).astype(int))
    unlimited = IREPLearner(random_state=7).fit(X, y)
    assert len(unlimited.rules_) == 2
    capped = IREPLearner(random_state=7, max_rules=1).fit(X, y)
    assert len(capped.rules_) == 1
    assert capped.rules_ == unlimited.rules_[:1]


def test_monotonic_constraint_never_learns_same_feature_interval():
    # High bad rate only in the middle [30, 80]; an unconstrained rule could
    # express x > 29.5 AND x <= 80.5, but a rule may use x at most once.
    X = pd.DataFrame({"x": np.arange(100)})
    y = pd.Series(((X["x"] >= 30) & (X["x"] <= 80)).astype(int))
    # Both threshold directions exist as candidates, so the restriction is
    # enforced by learner growth, not by candidate generation.
    cands = candidate_conditions(X)
    assert any(c.feature == "x" and c.op == ">" and c.value == 29.5 for c in cands)
    assert any(c.feature == "x" and c.op == "<=" and c.value == 80.5 for c in cands)

    m = IREPLearner(random_state=0).fit(X, y)
    assert m.rules_  # one-sided threshold rules are still learned
    for rule in m.rules_:
        features = [c.feature for c in rule.conditions]
        assert len(features) == len(set(features))
        # Only single-sided x thresholds are possible.
        assert sum(c.feature == "x" and c.op in ("<=", ">") for c in rule.conditions) <= 1
        assert m.predict(X).tolist() != y.tolist()  # cannot isolate [30, 80]


def test_condition_per_feature_block_on_two_numeric_features():
    X = pd.DataFrame({"x": np.arange(12), "z": np.arange(12) * 2})
    y = pd.Series(np.where((X["x"] >= 4) & (X["z"] <= 10), 1, 0))
    m = IREPLearner(random_state=0).fit(X, y)
    assert m.rules_  # the dataset is learnable with one condition per feature
    for rule in m.rules_:
        features = [c.feature for c in rule.conditions]
        assert len(features) == len(set(features))


def test_per_class_split_is_disjoint_reproducible_and_positional():
    indices = np.array([0, 1, 2, 3, 4])
    g1, p1 = _split_class(indices, 2 / 3, np.random.default_rng(11))
    g2, p2 = _split_class(indices, 2 / 3, np.random.default_rng(11))
    assert np.array_equal(g1, g2) and np.array_equal(p1, p2)
    assert set(g1).isdisjoint(p1)
    assert sorted(np.concatenate([g1, p1]).tolist()) == indices.tolist()
    assert len(g1) == 3 and len(p1) == 2
    # A single example stays in grow; prune is empty rather than crashing.
    g3, p3 = _split_class(np.array([9]), 2 / 3, np.random.default_rng(0))
    assert g3.tolist() == [9] and p3.tolist() == []


def test_fit_does_not_modify_inputs():
    X = pd.DataFrame({"x": np.arange(10), "noise": [0, 1] * 5})
    y = pd.Series((np.arange(10) <= 2).astype(int))
    X_before = X.copy(deep=True)
    y_before = y.copy(deep=True)
    IREPLearner(random_state=7).fit(X, y)
    pd.testing.assert_frame_equal(X, X_before)
    pd.testing.assert_series_equal(y, y_before)
