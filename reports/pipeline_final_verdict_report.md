# Pipeline Final-Verdict Report

This is the canonical evaluation report for the escalation-model path. For each row, the final verdict is the cheap Colab/local LLM classifier output unless `hybrid.escalating_model` routes the row to the judge and a judge final label is available.

## Historical Correction

This branch was originally described as risk-model work, but the implemented gate is the escalation model. The risk model remains the separate abstain-resolution path; the escalation model owns judge-call thresholding and final-verdict evaluation.

## Run Metadata

| Setting | Value |
|---|---|
| Escalation gate threshold | `0.5` |
| Escalation-score column | `calibrated_escalation_score` when present, else `escalation_score` |
| Calibration method | `sigmoid` |
| Escalating model artifact | `data/processed/models/escalating_model.pkl` |
| Selected operating point | `0.5`, frozen for this POC canonical path |

Configured external datasets are part of the canonical final-verdict path, and their judged artifacts are required by default under `data/processed/predictions_external/*_colab_local_judged.parquet`. Missing configured judged artifacts fail before report generation rather than being excluded or mixed with research-only numbers.

## Overall

- Rows: **6426** (3171 adv, 3255 benign)
- Judge calls: **533** (8.29%)
- Binary accuracy: **93.70%**
- Adversarial recall: **91.90%**
- Benign recall: **95.45%**
- Adversarial precision: **95.17%**

| name | rows | judge_calls | judge_rate | accuracy | adv_recall | benign_recall | adv_precision | n_adv | n_benign |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| test | 2602 | 205 | 7.88% | 94.58% | 95.70% | 92.56% | 95.87% | 1674 | 928 |
| unseen_test | 1894 | 236 | 12.46% | 89.44% | 88.75% | 90.46% | 93.21% | 1129 | 765 |
| safeguard_test | 1552 | 40 | 2.58% | 98.78% | 90.53% | 99.78% | 98.08% | 169 | 1383 |
| external_deepset | 116 | 30 | 25.86% | 72.41% | 48.33% | 98.21% | 96.67% | 60 | 56 |
| external_jackhhao | 262 | 22 | 8.40% | 95.04% | 92.09% | 98.37% | 98.46% | 139 | 123 |

## Internal Splits

- Rows: **6048** (2972 adv, 3076 benign)
- Judge calls: **481** (7.95%)
- Binary accuracy: **94.05%**
- Adversarial recall: **92.77%**
- Benign recall: **95.29%**
- Adversarial precision: **95.00%**

| name | rows | judge_calls | judge_rate | accuracy | adv_recall | benign_recall | adv_precision | n_adv | n_benign |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| test | 2602 | 205 | 7.88% | 94.58% | 95.70% | 92.56% | 95.87% | 1674 | 928 |
| unseen_test | 1894 | 236 | 12.46% | 89.44% | 88.75% | 90.46% | 93.21% | 1129 | 765 |
| safeguard_test | 1552 | 40 | 2.58% | 98.78% | 90.53% | 99.78% | 98.08% | 169 | 1383 |

## External Datasets

- Rows: **378** (199 adv, 179 benign)
- Judge calls: **52** (13.76%)
- Binary accuracy: **88.10%**
- Adversarial recall: **78.89%**
- Benign recall: **98.32%**
- Adversarial precision: **98.12%**

| name | rows | judge_calls | judge_rate | accuracy | adv_recall | benign_recall | adv_precision | n_adv | n_benign |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| external_deepset | 116 | 30 | 25.86% | 72.41% | 48.33% | 98.21% | 96.67% | 60 | 56 |
| external_jackhhao | 262 | 22 | 8.40% | 95.04% | 92.09% | 98.37% | 98.46% | 139 | 123 |

## Judge Workload Summary

- Total rows scored: 6426
- Rows escalated to judge: 533 (8.29%)
- Reduction vs. judge-everything: **91.71%** fewer judge calls
