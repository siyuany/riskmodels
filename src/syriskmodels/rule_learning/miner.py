# -*- encoding: utf-8 -*-
"""Risk-rule mining: learn candidate rules and apply validity gates.

Direction-specific rule learning, basic counts/lift, one-sided Fisher tests
with a two-direction pooled BH-FDR family, Wilson intervals, the
sample/class/lift/significance filters, per-window stability and optional
future-window validation metrics are implemented here (Task 5 + Task 6).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .irep import IREPLearner, _validate_labels
from .ripper import RIPPERLearner
from .stats import bh_fdr, fisher_one_sided, wilson_interval
from .types import Rule

__all__ = ["RiskRuleMiner"]


_RULE_COLUMNS = [
    "direction", "rule_id", "rule", "conditions", "n", "support",
    "bad", "good", "bad_rate", "lift", "p_value", "q_value",
    "ci_low", "ci_high", "is_significant",
    "n_windows", "n_pass_windows", "n_reverse_windows", "is_stable",
    "stability_note", "passed",
]
_CANDIDATE_COLUMNS = _RULE_COLUMNS + ["drop_reason"]
_WINDOW_COLUMNS = [
    "rule_id", "direction", "window", "n", "bad", "good", "bad_rate",
    "lift", "eligible", "threshold_pass", "reverse_window",
]

_VALIDATION_COLUMNS = [
    "rule_id", "val_n", "val_bad", "val_bad_rate", "val_lift",
    "val_p_value", "val_usable", "val_note",
]

_DIRECTIONS = ("high", "low")


def _nonneg_int(value, name: str):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return int(value)


class RiskRuleMiner:
    """Mine high-risk / low-risk rules with lift, statistics and basic gates.

    Parameters follow the IREP/RIPPER plan (Task 5).  ``fit(df)`` trains a
    separate learner for the selected direction(s): ``high`` uses bad=1 as the
    positive class and ``low`` uses flipped labels (good=1).  All candidate
    rules from the final learner RuleSets are pooled for BH-FDR; sample, class,
    lift and significance gates are then applied.  ``is_significant`` is
    ``q_value <= alpha`` and lift thresholds are inclusive.

    ``rules_`` is sorted high-lift first for ``direction='high'`` and
    low-lift first for ``direction='low'``; ``direction='both'`` puts all
    high rules before low rules.  ``max_rules_per_direction`` truncates only
    the final ``rules_`` view and never changes candidate q-values.

    Time-window stability uses per-window lift with the window's own base
    rate; ``validation_windows`` must be strictly later than every learning
    window and is scored only after the final ``rules_`` has been selected.
    """

    def __init__(
        self,
        target: str,
        time_col: str,
        *,
        direction: str = "both",
        lift_high: float = 2.0,
        lift_low: float = 0.5,
        algorithm: str = "ripper",
        window: str = "M",
        feature_cols=None,
        validation_windows=None,
        min_support: float = 0.005,
        min_rule_count: int = 30,
        min_class_count: int = 10,
        min_window_count: int = 30,
        min_windows: int = 3,
        min_window_pass_ratio: float = 2 / 3,
        alpha: float = 0.05,
        ci_level: float = 0.95,
        max_rules_per_direction=None,
        learner_params=None,
    ):
        if direction not in ("high", "low", "both"):
            raise ValueError("direction must be 'high', 'low' or 'both'")
        if algorithm not in ("ripper", "irep"):
            raise ValueError("algorithm must be 'ripper' or 'irep'")
        if not (0 < ci_level < 1):
            raise ValueError("ci_level must be strictly between 0 and 1")
        if not (0 < alpha < 1):
            raise ValueError("alpha must be strictly between 0 and 1")
        if min_rule_count < 0 or min_class_count < 0:
            raise ValueError("min_rule_count/min_class_count must be non-negative")

        self.target = target
        self.time_col = time_col
        self.direction = direction
        self.lift_high = lift_high
        self.lift_low = lift_low
        self.algorithm = algorithm
        self.window = window
        self.feature_cols = None if feature_cols is None else tuple(feature_cols)
        if validation_windows is None:
            self.validation_windows = None
        elif isinstance(validation_windows, str):
            self.validation_windows = (validation_windows,)
        else:
            self.validation_windows = tuple(validation_windows)
        self.min_support = min_support
        self.min_rule_count = int(min_rule_count)
        self.min_class_count = int(min_class_count)
        self.min_window_count = int(min_window_count)
        self.min_windows = int(min_windows)
        self.min_window_pass_ratio = min_window_pass_ratio
        self.alpha = alpha
        self.ci_level = ci_level
        self.max_rules_per_direction = (
            None
            if max_rules_per_direction is None
            else _nonneg_int(max_rules_per_direction, "max_rules_per_direction")
        )
        self.learner_params = {} if learner_params is None else dict(learner_params)

        # Attributes populated by fit().
        self.rules_ = pd.DataFrame(columns=_RULE_COLUMNS)
        self.candidate_metrics_ = pd.DataFrame(columns=_CANDIDATE_COLUMNS)
        self.window_metrics_ = pd.DataFrame(columns=_WINDOW_COLUMNS)
        self.validation_metrics_ = None
        self._final_rules: list[Rule] = []

    # ------------------------------------------------------------------ #
    def fit(self, df: pd.DataFrame) -> "RiskRuleMiner":
        """Learn and screen rules on ``df``; returns ``self``.

        The time column is converted to pandas periods using ``window``.
        Rows whose period is in ``validation_windows`` are removed from the
        learning frame *before* candidate generation, counts, lift, BH-FDR
        and stability.  Validation rows are only scored after the final
        ``rules_`` (including the per-direction K cap) has been selected.
        """
        if not isinstance(df, pd.DataFrame):
            raise TypeError("df must be a pandas DataFrame")
        for col in (self.target, self.time_col):
            if col not in df.columns:
                raise ValueError(f"required column missing: {col!r}")
        if len(df) == 0:
            raise ValueError("df has no rows")

        y_all = _validate_labels(df, df[self.target])
        try:
            time_values = pd.to_datetime(df[self.time_col], errors="raise")
        except (ValueError, TypeError) as exc:
            raise ValueError(
                f"time_col {self.time_col!r} cannot be converted to datetime: {exc}"
            ) from exc
        try:
            periods = time_values.dt.to_period(self.window)
        except (ValueError, TypeError) as exc:
            raise ValueError(
                f"window {self.window!r} is not a valid pandas period frequency: {exc}"
            ) from exc
        if bool(periods.isna().any()):
            raise ValueError(
                f"time_col {self.time_col!r} contains missing/invalid timestamps"
            )

        feature_cols = self._resolve_feature_cols(df)
        self.feature_cols_ = tuple(feature_cols)

        n_rows = len(df)
        if self.validation_windows is None:
            learn_mask = np.ones(n_rows, dtype=bool)
            validation_periods: tuple[str, ...] = ()
        else:
            labels = list(self.validation_windows)
            if not labels:
                raise ValueError("validation_windows must not be empty when provided")
            normalized = []
            for label in labels:
                try:
                    normalized.append(pd.Period(label, freq=self.window))
                except (ValueError, TypeError) as exc:
                    raise ValueError(
                        f"validation_windows label {label!r} is not a valid "
                        f"{self.window!r} period: {exc}"
                    ) from exc
            observed = set(periods.astype(str).tolist())
            missing = sorted({str(p) for p in normalized if str(p) not in observed})
            if missing:
                raise ValueError(
                    f"validation_windows labels not found in data: {missing!r}"
                )
            validation_periods = tuple(dict.fromkeys(str(p) for p in normalized))
            validation_mask = periods.astype(str).isin(validation_periods).to_numpy()
            learn_mask = ~validation_mask
            if not bool(learn_mask.any()):
                raise ValueError(
                    "validation_windows leave no learning rows"
                )
            max_learn = periods[learn_mask].max()
            if any(pd.Period(v, freq=self.window) <= max_learn
                   for v in validation_periods):
                raise ValueError(
                    "validation_windows must be strictly later than all "
                    "learning windows"
                )

        df_learn = df.loc[learn_mask].reset_index(drop=True)
        y_arr = y_all[learn_mask]
        N = len(df_learn)
        total_bad = int(np.sum(y_arr == 1))
        total_good = N - total_bad
        if total_bad == 0 or total_good == 0:
            raise ValueError(
                f"overall bad rate is {total_bad / N:.6g}; risk lift is undefined "
                "when all labels are one class"
            )
        overall_bad_rate = total_bad / N

        X = df_learn.loc[:, list(feature_cols)].copy()
        directions = _DIRECTIONS if self.direction == "both" else (self.direction,)
        learner_cls = RIPPERLearner if self.algorithm == "ripper" else IREPLearner

        records = []
        rule_by_id: dict[int, Rule] = {}
        next_rule_id = 0
        for dirn in directions:
            y_learn = y_arr if dirn == "high" else (1 - y_arr)
            learner = learner_cls(**self.learner_params)
            learner.fit(X, y_learn)
            for rule in learner.rules_:
                mask = np.asarray(rule.matches(X), dtype=bool)
                n = int(mask.sum())
                bad = int(np.sum(mask & (y_arr == 1)))
                good = n - bad
                support = n / N
                bad_rate = (bad / n) if n else float("nan")
                lift = (bad_rate / overall_bad_rate) if n else float("nan")
                p_value = fisher_one_sided(
                    bad, good, total_bad - bad, total_good - good, dirn
                )
                ci_low, ci_high = wilson_interval(bad, n, self.ci_level)
                rid = next_rule_id
                next_rule_id += 1
                rule_by_id[rid] = rule
                records.append({
                    "direction": dirn,
                    "rule_id": rid,
                    "rule": str(rule),
                    "conditions": tuple(rule.conditions),
                    "n": n,
                    "support": support,
                    "bad": bad,
                    "good": good,
                    "bad_rate": bad_rate,
                    "lift": lift,
                    "p_value": p_value,
                    "q_value": np.nan,  # filled below, pooled across directions
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                    "is_significant": False,
                    "n_windows": 0,
                    "n_pass_windows": 0,
                    "n_reverse_windows": 0,
                    "is_stable": False,
                    "stability_note": "",
                    "passed": False,
                    "drop_reason": None,
                })

        if records:
            q_values = bh_fdr(np.asarray([r["p_value"] for r in records], dtype=float))
            for rec, q_value in zip(records, q_values):
                rec["q_value"] = float(q_value)

        # ---- per-window stability (learning rows only) ----------------- #
        learn_periods = periods[learn_mask].reset_index(drop=True)
        windows = sorted(learn_periods.unique())
        window_masks = [(learn_periods == w).to_numpy() for w in windows]
        window_names = [str(w) for w in windows]
        window_base_rates = []
        for wm in window_masks:
            wn = int(wm.sum())
            wbad = int(np.sum(wm & (y_arr == 1)))
            window_base_rates.append(wbad / wn if wn else float("nan"))

        window_rows = []
        for rec in records:
            rid = int(rec["rule_id"])
            dirn = rec["direction"]
            rule = rule_by_id[rid]
            hit = np.asarray(rule.matches(X), dtype=bool)
            n_eligible = 0
            n_pass = 0
            n_reverse = 0
            for wi, wm in enumerate(window_masks):
                n = int(np.sum(hit & wm))
                bad = int(np.sum(hit & wm & (y_arr == 1)))
                good = n - bad
                bad_rate = bad / n if n else float("nan")
                base_rate = float(window_base_rates[wi])
                eligible = bool(
                    n >= self.min_window_count and 0.0 < base_rate < 1.0
                )
                lift = (bad_rate / base_rate
                        if n > 0 and 0.0 < base_rate < 1.0 else float("nan"))
                threshold_pass = False
                reverse_window = False
                if eligible:
                    n_eligible += 1
                    if dirn == "high":
                        threshold_pass = bool(lift >= self.lift_high)
                        reverse_window = bool(lift <= self.lift_low)
                    else:
                        threshold_pass = bool(lift <= self.lift_low)
                        reverse_window = bool(lift >= self.lift_high)
                    if threshold_pass:
                        n_pass += 1
                    if reverse_window:
                        n_reverse += 1
                window_rows.append({
                    "rule_id": rid,
                    "direction": dirn,
                    "window": window_names[wi],
                    "n": n,
                    "bad": bad,
                    "good": good,
                    "bad_rate": bad_rate,
                    "lift": lift,
                    "eligible": eligible,
                    "threshold_pass": threshold_pass,
                    "reverse_window": reverse_window,
                })

            rec["n_windows"] = n_eligible
            rec["n_pass_windows"] = n_pass
            rec["n_reverse_windows"] = n_reverse
            pass_ratio = (n_pass / n_eligible) if n_eligible else 0.0
            reasons = []
            if n_eligible == 0:
                reasons.append("no eligible windows")
            elif n_eligible < self.min_windows:
                reasons.append(
                    f"eligible windows {n_eligible} < min_windows {self.min_windows}"
                )
            if n_eligible > 0 and pass_ratio < self.min_window_pass_ratio:
                reasons.append(
                    f"pass ratio {n_pass}/{n_eligible} < "
                    f"min_window_pass_ratio {self.min_window_pass_ratio}"
                )
            if n_reverse > 0:
                reasons.append(f"reverse windows {n_reverse}")
            is_stable = bool(
                n_eligible > 0
                and n_eligible >= self.min_windows
                and pass_ratio >= self.min_window_pass_ratio
                and n_reverse == 0
            )
            rec["is_stable"] = is_stable
            rec["stability_note"] = "" if is_stable else "; ".join(reasons)

        self.window_metrics_ = pd.DataFrame(window_rows, columns=_WINDOW_COLUMNS)

        # ---- gates, candidate table, sorting --------------------------- #
        min_n = max(self.min_rule_count, math.ceil(self.min_support * N))
        for rec in records:
            q_value = rec["q_value"]
            bad = rec["bad"]
            good = rec["good"]
            lift = rec["lift"]
            if rec["n"] < min_n:
                reason = "min_sample"
            elif rec["direction"] == "high" and bad < self.min_class_count:
                reason = "min_class_count"
            elif rec["direction"] == "low" and good < self.min_class_count:
                reason = "min_class_count"
            elif rec["direction"] == "high" and not (lift >= self.lift_high):
                reason = "lift"
            elif rec["direction"] == "low" and not (lift <= self.lift_low):
                reason = "lift"
            elif not (q_value <= self.alpha):
                reason = "not_significant"
            elif not rec["is_stable"]:
                reason = "not_stable"
            else:
                reason = None
            rec["drop_reason"] = reason
            rec["is_significant"] = bool(q_value <= self.alpha)
            rec["passed"] = reason is None

        self.candidate_metrics_ = pd.DataFrame(records, columns=_CANDIDATE_COLUMNS)

        passed = self.candidate_metrics_[
            self.candidate_metrics_["passed"].astype(bool)
        ].copy() if records else self.candidate_metrics_.copy()
        parts = []
        for dirn in _DIRECTIONS:
            part = passed[passed["direction"] == dirn] if len(passed) else passed
            if len(part) == 0:
                continue
            if dirn == "high":
                part = part.sort_values(
                    ["lift", "q_value", "rule_id"],
                    ascending=[False, True, True], kind="mergesort",
                )
            else:
                part = part.sort_values(
                    ["lift", "q_value", "rule_id"],
                    ascending=[True, True, True], kind="mergesort",
                )
            parts.append(part)
        if parts:
            rules = pd.concat(parts, ignore_index=True)
        else:
            rules = pd.DataFrame(columns=_RULE_COLUMNS)

        if self.max_rules_per_direction is not None and len(rules):
            cut_parts = []
            for dirn in _DIRECTIONS:
                p = rules[rules["direction"] == dirn]
                if len(p):
                    cut_parts.append(p.head(self.max_rules_per_direction))
            rules = (
                pd.concat(cut_parts, ignore_index=True)
                if cut_parts else pd.DataFrame(columns=_RULE_COLUMNS)
            )

        if len(rules):
            self.rules_ = rules[_RULE_COLUMNS].reset_index(drop=True)
        else:
            self.rules_ = pd.DataFrame(columns=_RULE_COLUMNS)
        self._final_rules = [
            rule_by_id[int(rid)] for rid in self.rules_["rule_id"].tolist()
        ]

        # ---- validation metrics: final rules only, never used for selection #
        if self.validation_windows is None:
            self.validation_metrics_ = None
        else:
            val_mask = ~learn_mask
            df_val = df.loc[val_mask]
            X_val = df_val.loc[:, list(feature_cols)].copy()
            y_val = y_all[val_mask]
            n_val_total = len(y_val)
            val_bad_total = int(np.sum(y_val == 1))
            val_good_total = n_val_total - val_bad_total
            base_ok = 0 < val_bad_total < n_val_total
            val_rows = []
            for pos, rid in enumerate(self.rules_["rule_id"].tolist()):
                rec = records[[r["rule_id"] for r in records].index(int(rid))]
                dirn = rec["direction"]
                rule = self._final_rules[pos]
                hit = np.asarray(rule.matches(X_val), dtype=bool)
                val_n = int(hit.sum())
                val_bad = int(np.sum(hit & (y_val == 1)))
                val_good = val_n - val_bad
                val_bad_rate = val_bad / val_n if val_n else float("nan")
                try:
                    val_p = fisher_one_sided(
                        val_bad, val_good,
                        val_bad_total - val_bad,
                        val_good_total - val_good, dirn,
                    )
                except Exception:
                    val_p = float("nan")
                class_ok = (
                    val_bad >= self.min_class_count if dirn == "high"
                    else val_good >= self.min_class_count
                )
                usable = bool(base_ok and val_n > 0 and class_ok)
                if not base_ok:
                    note = "degenerate_base"
                elif val_n == 0:
                    note = "no_hits"
                elif not class_ok:
                    note = "min_class_count"
                else:
                    note = "ok"
                val_lift = (
                    val_bad_rate / (val_bad_total / n_val_total) if usable
                    else float("nan")
                )
                val_rows.append({
                    "rule_id": int(rid),
                    "val_n": val_n,
                    "val_bad": val_bad,
                    "val_bad_rate": val_bad_rate,
                    "val_lift": val_lift,
                    "val_p_value": float(val_p),
                    "val_usable": usable,
                    "val_note": note,
                })
            self.validation_metrics_ = pd.DataFrame(val_rows,
                                                    columns=_VALIDATION_COLUMNS)
        return self

    def _resolve_feature_cols(self, df: pd.DataFrame) -> list:
        if self.feature_cols is None:
            cols = [c for c in df.columns if c not in (self.target, self.time_col)]
        else:
            cols = list(self.feature_cols)
            if self.target in cols or self.time_col in cols:
                raise ValueError("feature_cols must not include target or time_col")
            if len(set(cols)) != len(cols):
                raise ValueError("feature_cols must not contain duplicates")
            missing = [c for c in cols if c not in df.columns]
            if missing:
                raise ValueError(f"feature_cols not found in df: {missing!r}")
        if not cols:
            raise ValueError("no feature columns available for rule learning")
        return cols

    def get_rule(self, i: int) -> Rule:
        """Return the Rule object at positional index ``i`` of ``rules_``."""
        return self._final_rules[i]
