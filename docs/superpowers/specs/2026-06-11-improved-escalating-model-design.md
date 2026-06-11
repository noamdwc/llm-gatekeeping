# Improved Escalating Model — Design

**Date:** 2026-06-11
**Status:** Approved (pending implementation)
**Owner:** Noam Carmon

## Problem

The escalating model decides which cheap-LLM classifier outputs to trust versus
escalate to the expensive judge. It is the cost/accuracy control point of the
hybrid pipeline — the "profit center." Today it is a bare
`LGBMClassifier(random_state=42)` over 11 hand-crafted features, trained on the
`val` split, with a frozen `judge_threshold: 0.5`.

It is strong in-distribution (ROC-AUC 0.94–0.96, safeguard 0.99) but the feature
set is deliberately minimal and the model is untuned. External generalization is
poor — `external_deepset` ROC-AUC 0.64, PR-AUC 0.36.

## Goal

Push the cost/error Pareto frontier outward in **both** directions:

- Same cheap-error catch rate at **fewer** judge calls (cheaper at equal safety).
- **More** errors caught at today's ~13% judge-call rate (safer at equal cost).

This means improving the **ranking quality** of `P(cheap path is wrong)`, then
re-selecting the operating point.

## Constraints

- **No new inference.** All gains come from data already captured in the
  Colab/local handoff parquets and DeBERTa parquets. We may extract richer signal
  from raw outputs already on disk, but run no new model passes.
- Every feature group must be **proven via ablation**, not assumed — `unseen_val`
  has only ~297 cheap-path errors and val-train ~2.5k rows (~330 errors), so a
  fatter feature set on an untuned tree can overfit noise and *look* better.
- Canonical DVC outputs keep their current shape; ablation is a separate,
  optional research artifact.

## Section 1 — Feature Enrichment

Current 11 features stay. We add the following, all from columns already present
in the handoff parquets.

**Rationale note:** the classifier output is JSON whose label value is one of two
words. Decision uncertainty lives at the **label-value token(s)**, not across the
full 51-token sequence — sequence-wide perplexity/mean/min mostly measures JSON
scaffolding and free-text `evidence` fluency, which is noise w.r.t. binary
correctness. So we stay at the label token and use its full distribution.

**Group L — label-token distribution** (extends current top1/top2/diff):

- `clf_label_entropy` — entropy over the top-5 logprobs at the label position.
- `clf_label_opposite_class_logprob` — logprob the model assigns to the *other*
  class token (benign-token logprob when it predicted adversarial, and
  vice-versa). The most direct "how close was it to flipping" signal. Safe
  default when the opposite class is absent from the top-5.

**Group A — cross-model & semantic agreement** (existing scalar columns):

- `clf_llm_label_disagree` — `clf_label` vs `llm_pred_binary` disagreement.
- `evidence_empty` — the NLP-exemption signal (`clf_evidence`/`llm_evidence`).
- `evidence_len` — length of the evidence text.
- `deberta_conf_binary`, `deberta_proba_binary_benign`.

**Group I — input-derived** (most likely to fix external generalization):

- `prompt_len`, `prompt_nonascii_ratio` from `modified_sample`.

**Explicitly excluded:**

- Sequence-wide logprob aggregates (mean/min/low-conf-count) — noise per the
  rationale above.
- Category-token margin — the escalation target is purely binary correctness
  (`llm_pred_binary != label_binary`); the unicode-vs-nlp token is tangential.
- `clf_parse_failed` / `llm_parse_failed` — a parse failure should hard-fail the
  pipeline, not be a soft feature.

Each group is a named constant so the ablation harness can toggle it. Group L/C
extraction extends `extract_margin_features` / `_extract_clf_logprob_features`;
new label-token helpers live in `src/logprob_margin.py`.

## Section 2 — Tuning + Ablation/Cross-fit Harness

**Tuning.** Replace the bare estimator with a small, regularization-first search
suited to ~2.5k rows / ~330 errors:

- `num_leaves` ∈ {15, 31}
- `min_child_samples` ∈ {20, 50, 100}
- `reg_lambda` ∈ {0, 1}
- `n_estimators` with early stopping

Selected by **5-fold cross-fit grouped on `prompt_hash`** (existing grouping
convention) on the val train set, optimizing **PR-AUC** (errors are the minority
class). No external/unseen data is touched during tuning.

**Ablation harness** (sibling CLI `src/cli/ablate_escalating_model.py`, or an
`--ablation` path on the existing trainer). It:

- Trains with feature groups toggled: baseline (current 11) → +L → +A → +I → all.
- Reports, per variant: grouped-CV PR-AUC/ROC-AUC on val plus held-out per-split
  metrics (test, unseen_val, unseen_test, safeguard_test, externals).
- Emits a CSV + `reports/escalating_model_ablation.md`.

**Pipeline wiring.** The canonical `train_escalating_model` stage trains only the
final chosen config (DVC outputs unchanged in shape). The ablation is a separate,
optional research stage and does not gate the canonical model.

## Section 3 — Testing, Selection, Threshold Re-freeze

**Unit tests** (follow existing `tests/` patterns):

- New extractors `clf_label_entropy`, `clf_label_opposite_class_logprob` against
  hand-built payloads: opposite class present/absent in top-5, single- vs
  multi-token label, missing/garbled JSON → safe defaults.
- `EscalatingDataset` builds all new columns with correct types and NaN-safe
  fills; a test asserts the saved model's `feature_cols` match the dataset's `X`
  columns.
- Cross-fit grouping respects `prompt_hash` (no group leaks across folds).
- Ablation harness runs end-to-end on a tiny fixture and emits all variant rows.

**Final selection.** Choose the feature-group set + hyperparameters that win on
**grouped-CV PR-AUC on val**. Unseen/external splits are a confirmation read
only, never selection criteria (avoids fitting the noisy 297-error set). A group
that helps CV but hurts externals is a flag to discuss, not an auto-include.

**Threshold re-freeze.** The frozen `judge_threshold: 0.5` is meaningless once the
score distribution shifts. After the final model is chosen, re-run the existing
`unseen_val` calibration + threshold sweep and re-select the operating point that
matches today's safety (≈0.80 cheap-error catch rate) at the lowest judge-call
rate. Update `configs/default.yaml` and the report's frozen-threshold note.

**Acceptance bar.** Ship only if the final model **Pareto-dominates** the current
one on the `unseen_val` threshold sweep (≥ catch rate at ≤ judge-call rate) and
does not regress ROC-AUC on test/unseen_test/safeguard_test. Externals (esp.
deepset 0.64) are a watch metric — improvement hoped-for, not required to ship.

## Affected Files

- `src/logprob_margin.py` — new label-token feature helpers.
- `src/escalating_model.py` — `ESCALATING_FEATURE_COLS` groups, `EscalatingDataset`
  feature build, tuned `EscalatingModel.train`.
- `src/cli/train_escalating_model.py` — train final config; optional ablation hook.
- `src/cli/ablate_escalating_model.py` — ablation/cross-fit harness (new).
- `configs/default.yaml` — re-frozen `judge_threshold`, any tuning config.
- `dvc.yaml` — optional ablation research stage; updated deps for new code.
- `tests/` — unit tests per Section 3.
- `reports/escalating_model_poc.md`, `reports/escalating_model_ablation.md`.
