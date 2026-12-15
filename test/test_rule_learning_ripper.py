# -*- encoding: utf-8 -*-
"""Task 3: RIPPERLearner, net-purity pruning, MDL stop and optimisation."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import syriskmodels.rule_learning as rl
from syriskmodels.rule_learning import (
    Condition,
    IREPLearner,
    RIPPERLearner,
    Rule,
    candidate_conditions,
    foil_gain,
)
from syriskmodels.rule_learning.ripper import (
    _mdl_cost,
    _net_purity,
    _prune_rule_net_purity,
)


def _plan_data():
    X = pd.DataFrame({"x": np.arange(20), "cat": ["a", "b"] * 10})
    y = pd.Series(np.where((X["x"] <= 5) & (X["cat"] == "a"), 1, 0))
    return X, y


def test_plan_example_learns_and_is_deterministic():
    X, y = _plan_data()
    m = RIPPERLearner(random_state=3, optimizations=1)
    assert m.fit(X, y) is m
    assert isinstance(m.rules_, tuple)
    assert m.rules_ and all(isinstance(r, Rule) for r in m.rules_)
    assert m.predict(X).tolist() == y.tolist()
    assert m.predict(X).sum() > 0
    assert hasattr(m, "mdl_bits_") and np.isfinite(m.mdl_bits_)

    m2 = RIPPERLearner(random_state=3, optimizations=1).fit(X, y)
    assert m.rules_ == m2.rules_
    assert m.mdl_bits_ == pytest.approx(m2.mdl_bits_)


def test_exports_include_both_learners_and_foil_gain():
    assert rl.__all__ == [
        "Condition", "Rule", "RuleSet", "candidate_conditions",
        "IREPLearner", "foil_gain", "RIPPERLearner", "RiskRuleMiner",
    ]
    assert rl.RIPPERLearner is RIPPERLearner
    assert rl.IREPLearner is IREPLearner
    assert rl.foil_gain is foil_gain


def test_net_purity_is_not_accuracy_and_suffix_pruning_is_used():
    # a > .5: 2 positives / 1 negative => net purity (2-1)/3 = +1/3
    X1 = pd.DataFrame({"a": [1, 1, 1, 0, 0], "b": [0, 0, 1, 0, 1]})
    y1 = np.array([1, 1, 0, 0, 0])
    rule1 = Rule((Condition("a", ">", 0.5), Condition("b", ">", 0.5)))
    before = _net_purity(rule1, X1, y1)
    assert before == pytest.approx(-1.0)  # covers only one negative
    pruned1 = _prune_rule_net_purity(rule1, X1, y1)
    assert str(pruned1) == "a > 0.5"
    assert _net_purity(pruned1, X1, y1) == pytest.approx(1 / 3)

    # Adding the trailing condition improves purity from .2 to 1.0, so it
    # must NOT be pruned (net purity rises even though IREP accuracy may not).
    X2 = pd.DataFrame({"a": [1, 1, 1, 1, 1], "b": [1, 1, 0, 0, 0]})
    y2 = np.array([1, 1, 0, 0, 1])
    rule2 = Rule((Condition("a", ">", 0.5), Condition("b", "==", 1)))
    assert _net_purity(Rule(rule2.conditions[:1]), X2, y2) == pytest.approx(1 / 5)
    assert _net_purity(rule2, X2, y2) == pytest.approx(1.0)
    assert _prune_rule_net_purity(rule2, X2, y2) == rule2


def test_mdl_stop_rolls_back_to_best_prefix_and_records_bits():
    X = pd.DataFrame({"x": np.arange(20)})
    y = pd.Series(((X["x"] <= 2) | (X["x"] >= 17)).astype(int))
    n_candidates = len(candidate_conditions(X))
    y_arr = y.to_numpy()

    # Cost after the first rule temporarily exceeds the empty-rule baseline.
    # With zero tolerance the list must stop and back out to the best prefix.
    stopped = RIPPERLearner(random_state=7, mdl_d_bits=0.0,
                            optimizations=0).fit(X, y)
    assert stopped.rules_ == ()
    assert stopped.mdl_bits_ == pytest.approx(
        _mdl_cost((), X, y_arr, n_candidates))
    assert stopped.mdl_bits_ > _mdl_cost((), X, y_arr, n_candidates) - 1e-12

    # With room for the temporary increase, both rules are learned and the
    # recorded mdl_bits_ is exactly the final rule-set cost.
    kept = RIPPERLearner(random_state=7, optimizations=0).fit(X, y)
    assert len(kept.rules_) == 2
    assert kept.predict(X).tolist() == y.tolist()
    assert kept.mdl_bits_ == pytest.approx(
        _mdl_cost(kept.rules_, X, y_arr, n_candidates))
    assert kept.mdl_bits_ < stopped.mdl_bits_


def test_optimizations_zero_one_two_run_and_do_not_degrade():
    X, y = _plan_data()
    zero = RIPPERLearner(random_state=3, optimizations=0).fit(X, y)
    one = RIPPERLearner(random_state=3, optimizations=1).fit(X, y)
    two = RIPPERLearner(random_state=3, optimizations=2).fit(X, y)
    for m in (zero, one, two):
        assert isinstance(m.rules_, tuple)
        assert m.predict(X).tolist() == y.tolist()
    assert one.mdl_bits_ <= zero.mdl_bits_ + 1e-12
    assert two.mdl_bits_ <= zero.mdl_bits_ + 1e-12


def test_monotonic_constraint_never_learns_same_feature_interval():
    X = pd.DataFrame({"x": np.arange(100)})
    y = pd.Series(((X["x"] >= 30) & (X["x"] <= 80)).astype(int))
    cands = candidate_conditions(X)
    assert any(c.feature == "x" and c.op == ">" and c.value == 29.5 for c in cands)
    assert any(c.feature == "x" and c.op == "<=" and c.value == 80.5 for c in cands)

    for opt in (0, 1):
        m = RIPPERLearner(random_state=0, optimizations=opt).fit(X, y)
        assert m.rules_  # one-sided rules still exist
        for rule in m.rules_:
            features = [c.feature for c in rule.conditions]
            assert len(features) == len(set(features))
            numeric = [c for c in rule.conditions
                       if c.feature == "x" and c.op in ("<=", ">")]
            assert len(numeric) <= 1
        # A single threshold cannot isolate the mid-range bad group.
        assert not np.array_equal(m.predict(X), y.to_numpy())


def test_pd_na_data_does_not_raise_and_isna_is_learnable():
    n = 20
    X = pd.DataFrame({
        "x": pd.Series([pd.NA] * n + list(range(n)), dtype="Float64"),
        "cat": pd.Series(["a", "b"] * n, dtype="string"),
    })
    y = pd.Series([1] * n + [0] * n, dtype="int64")
    m = RIPPERLearner(random_state=0, optimizations=1).fit(X, y)
    assert m.rules_
    assert any(c.op == "isna" for r in m.rules_ for c in r.conditions)
    assert m.predict(X).tolist() == y.tolist()

    # Nullable integers/strings without an explicit isna signal just must
    # not raise on comparisons (Condition.matches fills pd.NA with False).
    Xna = pd.DataFrame({
        "a": pd.Series([1, 2, pd.NA, 4] * 10, dtype="Int64"),
        "b": pd.Series(["x", pd.NA, "y", "x"] * 10, dtype="string"),
    })
    yna = pd.Series((np.arange(40) % 2).astype(int))
    pred = RIPPERLearner(random_state=0).fit(Xna, yna).predict(Xna)
    assert pred.shape == (40,) and pred.dtype == np.int8


def test_all_negative_and_empty_inputs_degenerate_cleanly():
    X = pd.DataFrame({"x": np.arange(10)})
    m = RIPPERLearner(random_state=0).fit(X, pd.Series([0] * 10))
    assert m.rules_ == ()
    assert m.predict(X).tolist() == [0] * 10
    assert np.isfinite(m.mdl_bits_)

    empty = pd.DataFrame({"x": pd.Series([], dtype=float)})
    me = RIPPERLearner(random_state=0).fit(empty, pd.Series([], dtype=int))
    assert me.rules_ == ()
    assert me.predict(empty).tolist() == []


def test_constant_column_with_mixed_labels_does_not_learn_empty_rule():
    X = pd.DataFrame({"x": [1.0] * 10})
    y = pd.Series([1] * 7 + [0] * 3)
    m = RIPPERLearner(random_state=0).fit(X, y)
    assert m.rules_ == ()
    assert m.predict(X).tolist() == [0] * 10


def test_max_rule_length_and_max_rules_caps():
    X, y = _plan_data()
    short = RIPPERLearner(random_state=3, max_rule_length=1,
                          optimizations=0).fit(X, y)
    assert short.rules_ and all(len(r.conditions) <= 1 for r in short.rules_)

    X2 = pd.DataFrame({"x": np.arange(20)})
    y2 = pd.Series(((X2["x"] <= 2) | (X2["x"] >= 17)).astype(int))
    one = RIPPERLearner(random_state=7, max_rules=1).fit(X2, y2)
    assert len(one.rules_) == 1
    no_rule = RIPPERLearner(random_state=7, max_rules=0).fit(X2, y2)
    assert no_rule.rules_ == ()


def test_binary_label_validation_and_no_input_mutation():
    X = pd.DataFrame({"x": np.arange(10), "noise": [0, 1] * 5})
    y = pd.Series((np.arange(10) <= 2).astype(int))
    for bad in (pd.Series([1, 2] * 5), pd.Series(["0", "1"] * 5)):
        with pytest.raises(ValueError):
            RIPPERLearner(random_state=0).fit(X, bad)
    X_before = X.copy(deep=True)
    y_before = y.copy(deep=True)
    RIPPERLearner(random_state=7).fit(X, y)
    pd.testing.assert_frame_equal(X, X_before)
    pd.testing.assert_series_equal(y, y_before)


def test_duplicate_index_matching_is_positional():
    X = pd.DataFrame({"x": np.arange(20)})
    y = pd.Series(((X["x"] <= 2) | (X["x"] >= 17)).astype(int))
    X.index = [7] * len(X)  # duplicate labels: matching must be positional
    m = RIPPERLearner(random_state=7).fit(X, y)
    assert m.predict(X).shape == (20,)
    assert m.predict(X).tolist() == y.tolist()
