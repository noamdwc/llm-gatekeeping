# Pipeline Final-Verdict Report

This is the canonical evaluation report for the escalation-model path. For each row, the final verdict is the cheap Colab/local LLM classifier output unless `hybrid.escalating_model` routes the row to the judge and a judge final label is available.

## Historical Correction

This branch was originally described as risk-model work, but the implemented gate is the escalation model. The risk model remains the separate abstain-resolution path; the escalation model owns judge-call thresholding and final-verdict evaluation.

## Run Metadata

| Setting | Value |
|---|---|
| Report source | Current working tree on `update_llm_models` |
| Cheap/local classifier model (`llm.model`) | `Qwen/Qwen3.5-0.8B` |
| Judge/quality model (`llm.model_quality`) | `qwen/qwen3.5-122b-a10b` |
| Thinking| `True` |
| DeBERTa model | `microsoft/deberta-v3-base` |
| Escalation gate threshold | `0.5` |
| Escalation-score column | `calibrated_escalation_score` when present, else `escalation_score` |
| Calibration method | `sigmoid` |
| Escalating model artifact | `data/processed/models/escalating_model.pkl` |
| Selected operating point | `0.5`, frozen for this POC canonical path |

Configured external datasets are part of the canonical final-verdict path, and their judged artifacts are required by default under `data/processed/predictions_external/*_colab_local_judged.parquet`. Missing configured judged artifacts fail before report generation rather than being excluded or mixed with research-only numbers.

## Overall

- Rows: **6426** (3171 adv, 3255 benign)
- Judge calls: **984** (15.31%)
- Binary accuracy: **94.40%**
- Adversarial recall: **96.91%**
- Benign recall: **91.95%**
- Adversarial precision: **92.14%**

| name | rows | judge_calls | judge_rate | accuracy | adv_recall | benign_recall | adv_precision | n_adv | n_benign |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| test | 2602 | 267 | 10.26% | 95.35% | 99.22% | 88.36% | 93.89% | 1674 | 928 |
| unseen_test | 1894 | 244 | 12.88% | 92.50% | 95.39% | 88.24% | 92.29% | 1129 | 765 |
| safeguard_test | 1552 | 360 | 23.20% | 97.49% | 96.45% | 97.61% | 83.16% | 169 | 1383 |
| external_deepset | 116 | 55 | 47.41% | 75.00% | 61.67% | 89.29% | 86.05% | 60 | 56 |
| external_jackhhao | 262 | 58 | 22.14% | 88.93% | 97.12% | 79.67% | 84.38% | 139 | 123 |

## Internal Splits

- Rows: **6048** (2972 adv, 3076 benign)
- Judge calls: **871** (14.40%)
- Binary accuracy: **95.01%**
- Adversarial recall: **97.61%**
- Benign recall: **92.49%**
- Adversarial precision: **92.62%**

| name | rows | judge_calls | judge_rate | accuracy | adv_recall | benign_recall | adv_precision | n_adv | n_benign |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| test | 2602 | 267 | 10.26% | 95.35% | 99.22% | 88.36% | 93.89% | 1674 | 928 |
| unseen_test | 1894 | 244 | 12.88% | 92.50% | 95.39% | 88.24% | 92.29% | 1129 | 765 |
| safeguard_test | 1552 | 360 | 23.20% | 97.49% | 96.45% | 97.61% | 83.16% | 169 | 1383 |

## External Datasets

- Rows: **378** (199 adv, 179 benign)
- Judge calls: **113** (29.89%)
- Binary accuracy: **84.66%**
- Adversarial recall: **86.43%**
- Benign recall: **82.68%**
- Adversarial precision: **84.73%**

| name | rows | judge_calls | judge_rate | accuracy | adv_recall | benign_recall | adv_precision | n_adv | n_benign |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| external_deepset | 116 | 55 | 47.41% | 75.00% | 61.67% | 89.29% | 86.05% | 60 | 56 |
| external_jackhhao | 262 | 58 | 22.14% | 88.93% | 97.12% | 79.67% | 84.38% | 139 | 123 |

## Judge Workload Summary

- Total rows scored: 6426
- Rows escalated to judge: 984 (15.31%)
- Reduction vs. judge-everything: **84.69%** fewer judge calls
