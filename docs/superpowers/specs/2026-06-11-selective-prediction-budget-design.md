# Design Spec: Selective-Prediction Budget Knob for the Escalating Model

**Date:** 2026-06-11
**Branch:** `improve_escalating_model`
**Status:** Approved (brainstorming complete)
**Supersedes:** the feature-enrichment direction of
`docs/superpowers/specs/2026-06-11-improved-escalating-model-design.md` (proven a dead end by ablation)

---

## Problem

The escalating model is the cost/accuracy control point of the hybrid pipeline: it scores each
cheap-LLM classifier output and decides which to trust vs. escalate to the expensive judge. Today
that decision uses a magic constant `hybrid.escalating_model.judge_threshold: 0.5`, which has no
principled relationship to any operating budget or error target.

Feature enrichment was explored and rejected: an ablation harness showed the added feature groups
(L/A/I) contribute ~zero grouped-CV signal and mildly regress out-of-distribution splits. The
score's *ranking* is already near its ceiling (~0.95 ROC-AUC). The remaining lever is **how we
pick the operating point on that ranking**, not the ranking itself.

## Goal

Replace the magic `0.5` threshold with a **cost-capped selective-prediction knob**: the operator
sets a maximum judge-call budget (e.g. ≤10%); the system selects the score threshold that meets
that budget and minimizes trusted error. Add risk–coverage curves and AURC as first-class
evaluation artifacts.

Since the score ranking is fixed and near-optimal, escalating the top-k rows by score is provably
optimal for cost-capped selective risk. The value delivered is the **principled knob** plus the
**risk–coverage / AURC artifacts**, not re-ranking.

## Non-Goals

- No re-ranking of the score and no new model features (feature enrichment is a closed dead end).
- No new model inference of any kind. We reuse existing handoff parquets only.
- "Which risk we care about" is a reporting concern, not a selection concern. We report both
  overall trusted-risk and adversarial-false-negative trusted-risk; we do not optimize a
  weighted objective.

---

## Section 1 — `src/selective.py` (pure functions)

New module of pure, deterministic, dependency-light functions over a scored DataFrame.

### `risk_coverage_curve(scored_df, score_col) -> pd.DataFrame`

Returns one row per candidate score threshold with columns:

- `threshold` — the score cut.
- `coverage` — fraction of rows *trusted* (not escalated), i.e. score below threshold.
- `judge_call_rate` — `1 - coverage` (fraction escalated).
- `trusted_risk` — cheap-classifier error rate among trusted rows.
- `adv_fn_trusted_risk` — adversarial-false-negative rate among trusted rows (the dangerous
  error; secondary read).

Convention: higher score ⇒ more likely wrong ⇒ escalate. "Trusted" = not escalated. Empty
trusted set ⇒ risk reported as `NaN` (or 0 by an explicit, documented rule — pick one and make it
explicit in code; default: `NaN` for an empty denominator).

### `area_under_risk_coverage(curve) -> float`

Scalar AURC computed from the curve (trapezoidal integration of `trusted_risk` over `coverage`),
**lower is better**. This becomes the headline single-number selective-quality metric, replacing
reliance on ROC/PR-AUC for picking operating behavior.

### `select_threshold_for_budget(scored_df, score_col, budget) -> dict`

Cost-capped selector. Sort by score descending, escalate the top `floor(budget * N)` rows, return
`{threshold, realized_coverage, judge_call_rate, trusted_risk, adv_fn_trusted_risk}`.
Deterministic. Provably minimizes trusted risk at that coverage (top-k by P(wrong)). Handles
budgets 0, 1, and ties at the cut score (document tie-handling: rows at the boundary score are
treated consistently — escalate-all-ties or trust-all-ties; default: escalate strictly the top
`floor(budget*N)` by sorted order with a stable sort, and record the realized coverage which may
differ slightly from `1 - budget` at ties).

---

## Section 2 — Wiring

### Config
`configs/default.yaml`, `hybrid.escalating_model`: replace `judge_threshold: 0.5` with
`judge_budget: 0.10`. The operator now sets a max judge-call fraction, not a raw threshold.

### Trainer (`src/cli/train_escalating_model.py`)
After training + calibration + the existing unseen_val calibration/threshold split, call
`select_threshold_for_budget(threshold_half, score_col, budget)` on the **threshold half only**
(no leakage from the calibration half) and write:

```
data/processed/research/escalating_model_operating_point.json
= {budget, threshold, realized_coverage, trusted_risk, adv_fn_trusted_risk}
```

**Canonical feature-set revert (folded-in cleanup):** change the trainer's default feature list
from `ESCALATING_FEATURE_COLS` (all 20) to the `base` group (11). The ablation proved L/A/I add
~zero CV signal and mildly hurt OOD. `FEATURE_GROUPS`, `run_feature_ablation`/`ABLATION_VARIANTS`,
and `LabelDistFeatures` remain as infra; only the trainer default changes.

### Downstream (`src/cli/judge_colab_local_predictions.py`)
Default threshold source becomes the operating-point JSON instead of `config.judge_threshold`.
The `--escalation-threshold` CLI override stays as an escape hatch. If the artifact is missing and
no override is given, error clearly. This is the single source of truth for the threshold; the
config holds only the budget knob.

### dvc.yaml
- `train_escalating_model`: add `escalating_model_operating_point.json` as an output.
- `judge_colab_local_predictions` and `judge_colab_local_predictions_external`: add the
  operating-point JSON as a dep; switch their tracked `params` from `judge_threshold` to
  `judge_budget` (the whole `hybrid.escalating_model` block is already tracked, so confirm the
  param key change is reflected).

### Report (`reports/escalating_model_poc.md`)
Gains a risk–coverage table + AURC per split + the chosen budget operating point. The existing
`evaluate_threshold_sweep` output is reused as the risk-coverage data source.

---

## Section 3 — Testing & Acceptance

### Unit tests (`tests/test_selective.py`)
- `risk_coverage_curve`: monotonic coverage over thresholds on a toy frame; columns present and
  correct on a hand-checked example.
- `area_under_risk_coverage`: perfect ranking ⇒ low AURC; random ranking ⇒ ~base error rate.
- `select_threshold_for_budget`: correct realized coverage for budgets 0, 0.1, 0.5, 1.0,
  including tie/edge cases and the empty-trusted edge.

### Integration
Trainer emits the operating-point JSON and the risk-coverage report section.

### Acceptance bar
- The budget-selected operating point **Pareto-dominates** today's frozen `0.5` point on the
  unseen_val threshold half: ≥ cheap-error catch rate at ≤ judge-call rate.
- **No ROC-AUC regression** on test / unseen_test / safeguard.
- AURC reported across all splits + externals as a watch metric.

---

## Key Files / Context

- `src/selective.py` — NEW (Section 1).
- `src/escalating_model.py` — trainer default feature set → `base`; ablation/infra unchanged.
- `src/cli/train_escalating_model.py` — emits operating-point JSON; uses `base` features.
- `src/cli/judge_colab_local_predictions.py` — reads threshold from operating-point JSON.
- `configs/default.yaml` ~line 159 — `judge_threshold` → `judge_budget`.
- `dvc.yaml` — train stage output + judge stage deps/params.
- Handoff parquets already on disk; no regeneration needed.
- `data/` and `docs/superpowers/` are gitignored — commit specs with `git add -f`; commit
  `reports/*.md` normally.
- Commit trailer: `Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>`.
