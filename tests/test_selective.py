import math

import numpy as np
import pandas as pd
import pytest

from src.selective import (
    area_under_risk_coverage,
    risk_coverage_curve,
    select_threshold_for_budget,
)


def _frame(scores, needs, label=None, pred=None):
    n = len(scores)
    return pd.DataFrame(
        {
            "calibrated_escalation_score": scores,
            "needs_escalation": needs,
            "label_binary": label if label is not None else ["benign"] * n,
            "llm_pred_binary": pred if pred is not None else ["benign"] * n,
        }
    )


def test_risk_coverage_curve_columns_and_monotonic_coverage():
    df = _frame([0.9, 0.7, 0.4, 0.1], [1, 1, 0, 0])
    curve = risk_coverage_curve(df, "calibrated_escalation_score")
    assert list(curve.columns) == [
        "threshold",
        "coverage",
        "judge_call_rate",
        "trusted_risk",
        "adv_fn_trusted_risk",
    ]
    # coverage must be non-decreasing as threshold rises
    assert curve["coverage"].is_monotonic_increasing
    # judge_call_rate is the complement of coverage
    np.testing.assert_allclose(
        curve["judge_call_rate"].to_numpy(),
        1.0 - curve["coverage"].to_numpy(),
    )
    # full-coverage point (trust everyone) carries the base error rate
    full = curve[curve["coverage"] == 1.0].iloc[0]
    assert full["trusted_risk"] == pytest.approx(0.5)


def test_risk_coverage_curve_adv_fn_rate():
    # Two adversarial rows; the low-score one (trusted) is a false negative.
    df = _frame(
        scores=[0.9, 0.1],
        needs=[1, 1],
        label=["adversarial", "adversarial"],
        pred=["adversarial", "benign"],
    )
    curve = risk_coverage_curve(df, "calibrated_escalation_score")
    # Threshold just above 0.1 trusts only the 0.1 row -> coverage 0.5, adv-fn risk 1.0
    half = curve[curve["coverage"] == 0.5].iloc[0]
    assert half["adv_fn_trusted_risk"] == pytest.approx(1.0)


def test_aurc_perfect_ranking_is_low():
    # Perfect ranking: all errors score highest. Trusting the clean tail is risk-free
    # until errors start being trusted, so AURC is small.
    df = _frame([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0])
    curve = risk_coverage_curve(df, "calibrated_escalation_score")
    perfect = area_under_risk_coverage(curve)

    # Reversed ranking: errors score lowest, trusted first -> high AURC.
    df_bad = _frame([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0])
    bad = area_under_risk_coverage(risk_coverage_curve(df_bad, "calibrated_escalation_score"))

    assert perfect < bad
    assert perfect >= 0.0


def test_aurc_degenerate_frame_is_nan():
    df = _frame([0.5], [1])
    assert math.isnan(
        area_under_risk_coverage(risk_coverage_curve(df, "calibrated_escalation_score"))
    )


def test_select_threshold_for_budget_coverage_levels():
    df = _frame([0.9, 0.7, 0.5, 0.3, 0.1], [1, 1, 0, 0, 0])

    # budget 0 -> escalate nobody, trust everyone
    op0 = select_threshold_for_budget(df, "calibrated_escalation_score", 0.0)
    assert op0["realized_coverage"] == pytest.approx(1.0)
    assert op0["judge_call_rate"] == pytest.approx(0.0)

    # budget 1 -> escalate everybody
    op1 = select_threshold_for_budget(df, "calibrated_escalation_score", 1.0)
    assert op1["realized_coverage"] == pytest.approx(0.0)

    # budget 0.4 of 5 rows -> floor = 2 escalated -> coverage 0.6
    op = select_threshold_for_budget(df, "calibrated_escalation_score", 0.4)
    assert op["realized_coverage"] == pytest.approx(0.6)
    assert op["judge_call_rate"] == pytest.approx(0.4)
    # The two escalated rows were the errors -> trusted rows are error-free.
    assert op["trusted_risk"] == pytest.approx(0.0)
    assert set(op) == {
        "budget",
        "threshold",
        "realized_coverage",
        "judge_call_rate",
        "trusted_risk",
        "adv_fn_trusted_risk",
    }


def test_select_threshold_for_budget_ties_report_realized():
    # Three rows tie at the boundary score; escalating "top 1" pulls all ties in.
    df = _frame([0.5, 0.5, 0.5, 0.1], [1, 0, 0, 0])
    op = select_threshold_for_budget(df, "calibrated_escalation_score", 0.25)
    # floor(0.25*4)=1 desired, but threshold 0.5 escalates all three ties.
    assert op["realized_coverage"] == pytest.approx(0.25)
