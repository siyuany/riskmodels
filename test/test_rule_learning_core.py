# -*- encoding: utf-8 -*-
"""Task 1: rule representation, positional matching and candidate conditions."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import syriskmodels.rule_learning as rl
from syriskmodels.rule_learning import Condition, Rule, RuleSet, candidate_conditions


def test_rule_matches_and_predict_are_positional_with_duplicate_index():
    X = pd.DataFrame(
        {"age": [20, 30, 40, 30], "purpose": ["car", "car", "home", "car"]},
        index=[7, 7, 8, 9],
    )
    r = Rule((Condition("age", "<=", 30), Condition("purpose", "==", "car")))
    matched = r.matches(X)
    assert matched.tolist() == [True, True, False, True]  # by position, not index
    assert isinstance(matched, np.ndarray) and matched.dtype == bool
    assert RuleSet((r,)).predict(X).tolist() == [1, 1, 0, 1]
    assert RuleSet(()).predict(X).tolist() == [0, 0, 0, 0]
    assert "age <= 30" in str(r)
    assert str(r) == 'age <= 30 AND purpose == "car"'


def test_condition_operators_are_complementary_and_equal_boundary_excluded_from_gt():
    X = pd.DataFrame({"x": [1.0, 2.0, 3.0, np.nan], "cat": ["a", "b", "a", None]})
    le = Condition("x", "<=", 2.0).matches(X)
    gt = Condition("x", ">", 2.0).matches(X)
    assert le.tolist() == [True, True, False, False]
    assert gt.tolist() == [False, False, True, False]
    assert np.array_equal(le | gt, X["x"].notna().to_numpy())
    assert not (le & gt).any()
    assert Condition("x", "isna").matches(X).tolist() == [False, False, False, True]
    assert Condition("cat", "==", "a").matches(X).tolist() == [True, False, True, False]
    # pd.NA - not just NaN - must become False, never raise/propagate NA.
    assert Condition("cat", "==", "a").matches(X).dtype == bool


def test_condition_matches_nullable_dtypes_do_not_raise():
    X = pd.DataFrame(
        {
            "i": pd.Series([1, 2, pd.NA], dtype="Int64"),
            "f": pd.Series([0.5, pd.NA, 2.5], dtype="Float64"),
            "s": pd.Series(["a", pd.NA, "b"], dtype="string"),
            "b": pd.Series([True, False, pd.NA], dtype="boolean"),
        }
    )
    assert Condition("i", "<=", 2).matches(X).tolist() == [True, True, False]
    assert Condition("i", ">", 2).matches(X).tolist() == [False, False, False]
    assert Condition("i", "==", 2).matches(X).tolist() == [False, True, False]
    assert Condition("i", "isna").matches(X).tolist() == [False, False, True]
    assert Condition("f", "<=", 1.0).matches(X).tolist() == [True, False, False]
    assert Condition("s", "==", "a").matches(X).tolist() == [True, False, False]
    assert Condition("s", "isna").matches(X).tolist() == [False, True, False]
    assert Condition("b", "==", True).matches(X).tolist() == [True, False, False]
    assert Condition("b", "isna").matches(X).tolist() == [False, False, True]


def test_rule_is_readable_and_accepts_an_iterable_of_conditions():
    r = Rule([
        Condition("age", "<=", 30.5),
        Condition("purpose", "==", "car"),
        Condition("monthly_income", "isna"),
    ])
    assert isinstance(r.conditions, tuple)
    assert str(r) == 'age <= 30.5 AND purpose == "car" AND monthly_income isna'
    assert str(Condition("purpose", "==", "car")) == 'purpose == "car"'
    assert str(Condition("monthly_income", "isna")) == "monthly_income isna"


def test_empty_rule_matches_all_and_ruleset_default_label():
    X = pd.DataFrame({"x": [1, 2, 3]})
    assert Rule(()).matches(X).tolist() == [True, True, True]
    assert RuleSet((), default_label=0).predict(X).tolist() == [0, 0, 0]
    assert RuleSet((), default_label=0).predict(X).dtype == np.int8
    assert RuleSet((), default_label=1).predict(X).tolist() == [1, 1, 1]
    assert RuleSet((Rule(()),)).predict(X).tolist() == [1, 1, 1]


def test_candidate_conditions_plan_example():
    c = candidate_conditions(pd.DataFrame({
        "x": [1.0, 2.0, 4.0],
        "cat": ["a", "a", "b"],
        "z": [1.0, None, 3.0],
    }))
    assert {str(q) for q in c if q.feature == "x"} == {
        "x <= 1.5", "x > 1.5", "x <= 3.0", "x > 3.0",
    }
    assert any(q.feature == "z" and q.op == "isna" for q in c)
    assert all(q.value is None for q in c if q.op == "isna")
    c2 = candidate_conditions(pd.DataFrame({"cat": ["a", "a", "b"]}), min_category_count=2)
    assert [q.value for q in c2 if q.op == "=="] == ["a"]


def test_candidate_conditions_order_is_deterministic_and_input_is_not_modified():
    X = pd.DataFrame({
        "x": [1.0, 2.0, 4.0],
        "cat": ["a", "a", "b"],
        "z": [1.0, None, 3.0],
    })
    before = X.copy(deep=True)
    first = candidate_conditions(X)
    second = candidate_conditions(X)
    assert first == second
    pd.testing.assert_frame_equal(X, before)
    assert [(q.feature, q.op, q.value) for q in first] == [
        ("x", "<=", 1.5), ("x", ">", 1.5), ("x", "<=", 3.0), ("x", ">", 3.0),
        ("cat", "==", "a"), ("cat", "==", "b"),
        ("z", "<=", 2.0), ("z", ">", 2.0), ("z", "isna", None),
    ]


def test_numeric_thresholds_ignore_ties_and_constant_columns():
    X = pd.DataFrame({
        "x": [1, 1, 2, 2, 4, 4],
        "constant": [5, 5, 5, 5, 5, 5],
    })
    c = candidate_conditions(X)
    assert [str(q) for q in c] == [
        "x <= 1.5", "x > 1.5", "x <= 3.0", "x > 3.0",
    ]  # tied values yield unique values and unique thresholds only
    assert all(q.feature == "x" for q in c)


def test_candidate_thresholds_skip_infinity_and_remain_complementary():
    X = pd.DataFrame({"x": [-np.inf, 1.0, 2.0, np.inf, np.nan]})
    c = candidate_conditions(X)
    thresholds = {q.value for q in c if q.op in ("<=", ">")}
    assert thresholds == {1.5}
    assert all(np.isfinite(v) for v in thresholds)
    le = Condition("x", "<=", 1.5).matches(X)
    gt = Condition("x", ">", 1.5).matches(X)
    assert np.array_equal(le | gt, X["x"].notna().to_numpy())
    assert not (le & gt).any()
    assert c[-1].op == "isna"


def test_candidate_max_thresholds_is_equal_frequency_and_capped():
    X = pd.DataFrame({"x": [0] * 50 + [1] * 30 + [2] * 20})
    capped = candidate_conditions(X, max_thresholds_per_feature=1)
    assert [str(q) for q in capped] == ["x <= 0.5", "x > 0.5"]
    two = candidate_conditions(X, max_thresholds_per_feature=2)
    assert [str(q) for q in two] == [
        "x <= 0.5", "x > 0.5", "x <= 1.5", "x > 1.5",
    ]
    # A cap larger than the number of gaps is equivalent to no cap.
    assert candidate_conditions(X, max_thresholds_per_feature=10) == candidate_conditions(X)


def test_candidate_categories_filter_by_count_and_keep_stable_order():
    X = pd.DataFrame({"cat": ["b", "a", "b", "c", None]})
    assert [q.value for q in candidate_conditions(X) if q.op == "=="] == ["b", "a", "c"]
    assert [str(q) for q in candidate_conditions(X, min_category_count=2)] == [
        "cat == \"b\"", "cat isna",
    ]


def test_candidate_boolean_is_category_and_respects_min_count():
    X = pd.DataFrame({"flag": pd.Series([True, True, False, None], dtype="boolean")})
    assert [str(q) for q in candidate_conditions(X, min_category_count=2)] == [
        "flag == True", "flag isna",
    ]
    assert [str(q) for q in candidate_conditions(X)] == [
        "flag == True", "flag == False", "flag isna",
    ]


def test_candidate_empty_and_all_missing_dataframe():
    X = pd.DataFrame({
        "num": pd.Series([], dtype=float),
        "cat": pd.Series([], dtype="string"),
    })
    assert candidate_conditions(X) == []
    Xna = pd.DataFrame({"x": pd.Series([None, None], dtype="Float64")})
    assert [str(q) for q in candidate_conditions(Xna)] == ["x isna"]
    assert candidate_conditions(pd.DataFrame()) == []


def test_rule_learning_package_exports():
    assert rl.__all__ == [
        "Condition", "Rule", "RuleSet", "candidate_conditions",
        "IREPLearner", "foil_gain", "RIPPERLearner", "RiskRuleMiner",
    ]
    assert rl.Condition is Condition
    assert rl.Rule is Rule
    assert rl.RuleSet is RuleSet
    assert rl.candidate_conditions is candidate_conditions


def test_condition_rejects_unknown_operator():
    with pytest.raises(ValueError, match="Unsupported Condition.op"):
        Condition("x", ">=", 1.0)
