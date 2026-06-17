# Pipeline Final-Verdict Report

This is the canonical evaluation report for the escalation-model path. For each row, the final verdict is the cheap Colab/local LLM classifier output unless `hybrid.escalating_model` routes the row to the judge and a judge final label is available.

## Historical Correction

This branch was originally described as risk-model work, but the implemented gate is the escalation model. The risk model remains the separate abstain-resolution path; the escalation model owns judge-call thresholding and final-verdict evaluation.

## Run Metadata

| Setting | Value |
|---|---|
| Escalation gate threshold | `0.861614` |
| Escalation-score column | `calibrated_escalation_score` when present, else `escalation_score` |
| Calibration method | `sigmoid` |
| Escalating model artifact | `data/processed/models/escalating_model.pkl` |
| Selected operating point | `0.5`, frozen for this POC canonical path |

Configured external datasets are part of the canonical final-verdict path, and their judged artifacts are required by default under `data/processed/predictions_external/*_colab_local_judged.parquet`. Missing configured judged artifacts fail before report generation rather than being excluded or mixed with research-only numbers.

## Overall

- Rows: **6426** (3171 adv, 3255 benign)
- Judge calls: **762** (11.86%)
- Binary accuracy: **93.03%**
- Adversarial recall: **96.12%**
- Benign recall: **90.02%**
- Adversarial precision: **90.36%**

| name | rows | judge_calls | judge_rate | accuracy | adv_recall | benign_recall | adv_precision | n_adv | n_benign |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| test | 2602 | 191 | 7.34% | 93.81% | 97.49% | 87.18% | 93.20% | 1674 | 928 |
| unseen_test | 1894 | 184 | 9.71% | 91.82% | 94.69% | 87.58% | 91.84% | 1129 | 765 |
| safeguard_test | 1552 | 318 | 20.49% | 95.68% | 98.22% | 95.37% | 72.17% | 169 | 1383 |
| external_deepset | 116 | 32 | 27.59% | 76.72% | 71.67% | 82.14% | 81.13% | 60 | 56 |
| external_jackhhao | 262 | 37 | 14.12% | 85.50% | 99.28% | 69.92% | 78.86% | 139 | 123 |

## Internal Splits

- Rows: **6048** (2972 adv, 3076 benign)
- Judge calls: **693** (11.46%)
- Binary accuracy: **93.67%**
- Adversarial recall: **96.47%**
- Benign recall: **90.96%**
- Adversarial precision: **91.16%**

| name | rows | judge_calls | judge_rate | accuracy | adv_recall | benign_recall | adv_precision | n_adv | n_benign |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| test | 2602 | 191 | 7.34% | 93.81% | 97.49% | 87.18% | 93.20% | 1674 | 928 |
| unseen_test | 1894 | 184 | 9.71% | 91.82% | 94.69% | 87.58% | 91.84% | 1129 | 765 |
| safeguard_test | 1552 | 318 | 20.49% | 95.68% | 98.22% | 95.37% | 72.17% | 169 | 1383 |

## External Datasets

- Rows: **378** (199 adv, 179 benign)
- Judge calls: **69** (18.25%)
- Binary accuracy: **82.80%**
- Adversarial recall: **90.95%**
- Benign recall: **73.74%**
- Adversarial precision: **79.39%**

| name | rows | judge_calls | judge_rate | accuracy | adv_recall | benign_recall | adv_precision | n_adv | n_benign |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| external_deepset | 116 | 32 | 27.59% | 76.72% | 71.67% | 82.14% | 81.13% | 60 | 56 |
| external_jackhhao | 262 | 37 | 14.12% | 85.50% | 99.28% | 69.92% | 78.86% | 139 | 123 |

## Judge Workload Summary

- Total rows scored: 6426
- Rows escalated to judge: 762 (11.86%)
- Reduction vs. judge-everything: **88.14%** fewer judge calls
