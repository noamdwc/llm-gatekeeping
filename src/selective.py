"""Selective-prediction utilities for the escalating model.

Pure, deterministic functions over a scored DataFrame. Convention: higher score
=> more likely the cheap path is wrong => escalate. A row is escalated when
score >= threshold and trusted otherwise; coverage is the trusted fraction.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

RISK_COVERAGE_COLS = [
    "threshold",
    "coverage",
    "judge_call_rate",
    "trusted_risk",
    "adv_fn_trusted_risk",
]


def _require_columns(df: pd.DataFrame, cols: list[str], name: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{name} missing required columns: {missing}")


def _adv_fn_indicator(df: pd.DataFrame) -> np.ndarray:
    label = df["label_binary"].astype(str).to_numpy()
    pred = df["llm_pred_binary"].astype(str).to_numpy()
    return ((label == "adversarial") & (pred == "benign")).astype(int)


def risk_coverage_curve(scored_df: pd.DataFrame, score_col: str) -> pd.DataFrame:
    """One row per candidate threshold with coverage and trusted-risk columns."""
    _require_columns(
        scored_df,
        [score_col, "needs_escalation", "label_binary", "llm_pred_binary"],
        "scored_df",
    )
    n = len(scored_df)
    scores = scored_df[score_col].astype(float).to_numpy()
    needs = scored_df["needs_escalation"].astype(int).to_numpy()
    adv_fn = _adv_fn_indicator(scored_df)

    if n == 0:
        return pd.DataFrame(columns=RISK_COVERAGE_COLS)

    uniq = np.unique(scores)
    # Add a threshold strictly above the max so the trust-everyone point (coverage=1)
    # is always present.
    thresholds = np.concatenate([uniq, [np.nextafter(uniq[-1], np.inf)]])

    rows = []
    for threshold in thresholds:
        trusted = scores < threshold
        n_trusted = int(trusted.sum())
        coverage = n_trusted / n
        if n_trusted:
            trusted_risk = float(needs[trusted].mean())
            adv_fn_trusted_risk = float(adv_fn[trusted].mean())
        else:
            trusted_risk = float("nan")
            adv_fn_trusted_risk = float("nan")
        rows.append(
            {
                "threshold": float(threshold),
                "coverage": coverage,
                "judge_call_rate": 1.0 - coverage,
                "trusted_risk": trusted_risk,
                "adv_fn_trusted_risk": adv_fn_trusted_risk,
            }
        )

    return (
        pd.DataFrame(rows, columns=RISK_COVERAGE_COLS)
        .sort_values("coverage", kind="mergesort")
        .reset_index(drop=True)
    )


def area_under_risk_coverage(curve: pd.DataFrame) -> float:
    """Trapezoidal area under the risk-coverage curve (lower is better)."""
    ordered = curve.sort_values("coverage", kind="mergesort")
    coverage = ordered["coverage"].to_numpy(dtype=float)
    risk = ordered["trusted_risk"].to_numpy(dtype=float)
    mask = ~np.isnan(risk)
    if mask.sum() < 2:
        return float("nan")
    return float(np.trapezoid(risk[mask], coverage[mask]))


def select_threshold_for_budget(
    scored_df: pd.DataFrame,
    score_col: str,
    budget: float,
) -> dict:
    """Cost-capped selector: escalate the top floor(budget*N) rows by score.

    Returns the cut threshold plus realized coverage and trusted-risk metrics.
    Ties at the cut score are escalated together (score >= threshold), so the
    realized judge-call rate may slightly exceed the budget; the realized value
    is reported, not assumed.
    """
    _require_columns(
        scored_df,
        [score_col, "needs_escalation", "label_binary", "llm_pred_binary"],
        "scored_df",
    )
    n = len(scored_df)
    if n == 0:
        raise ValueError("scored_df is empty")
    if not 0.0 <= budget <= 1.0:
        raise ValueError(f"budget must be in [0, 1], got {budget}")

    ordered = scored_df.sort_values(score_col, ascending=False, kind="mergesort")
    scores = ordered[score_col].astype(float).to_numpy()
    k = math.floor(budget * n)

    if k <= 0:
        threshold = float(np.nextafter(scores[0], np.inf))  # trust everyone
    elif k >= n:
        threshold = float(scores[-1])  # escalate everyone (score >= min)
    else:
        threshold = float(scores[k - 1])  # k-th largest score is the cut

    needs = scored_df["needs_escalation"].astype(int).to_numpy()
    adv_fn = _adv_fn_indicator(scored_df)
    full_scores = scored_df[score_col].astype(float).to_numpy()
    trusted = full_scores < threshold
    n_trusted = int(trusted.sum())
    realized_coverage = n_trusted / n
    if n_trusted:
        trusted_risk = float(needs[trusted].mean())
        adv_fn_trusted_risk = float(adv_fn[trusted].mean())
    else:
        trusted_risk = float("nan")
        adv_fn_trusted_risk = float("nan")

    return {
        "budget": float(budget),
        "threshold": threshold,
        "realized_coverage": realized_coverage,
        "judge_call_rate": 1.0 - realized_coverage,
        "trusted_risk": trusted_risk,
        "adv_fn_trusted_risk": adv_fn_trusted_risk,
    }
