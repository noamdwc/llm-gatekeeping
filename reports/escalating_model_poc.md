# Escalating Model

This model estimates `P(cheap path is wrong)` from Colab/local classifier output and DeBERTa output. The canonical final-verdict pipeline uses `hybrid.escalating_model.judge_threshold` to decide which cheap-classifier rows are escalated to the stronger judge.

Parsed `clf_token_logprobs` features are intentionally omitted in this version except for top-1, top-2, and top-1 minus top-2 label-token logprob features from the cheap/local LLM classifier output.

## Evaluation Summary

| split             |   rows_colab |   rows_deberta |   rows_joined |   rows_dropped_colab_only |   rows_dropped_deberta_only |   cheap_error_rate |   roc_auc |   pr_auc |   top_10pct_error_rate |   top_10pct_adversarial_fn_rate |   bottom_50pct_error_rate |
|:------------------|-------------:|---------------:|--------------:|--------------------------:|----------------------------:|-------------------:|----------:|---------:|-----------------------:|--------------------------------:|--------------------------:|
| test              |         2602 |           2602 |          2602 |                         0 |                           0 |           0.121829 |  0.962109 | 0.87247  |               0.900383 |                        0.782609 |                0.00153728 |
| unseen_val        |         1881 |           1881 |          1881 |                         0 |                           0 |           0.157895 |  0.951912 | 0.895362 |               0.978836 |                        0.924528 |                0.010627   |
| unseen_test       |         1894 |           1894 |          1894 |                         0 |                           0 |           0.158395 |  0.930698 | 0.842242 |               0.963158 |                        0.960784 |                0.0179514  |
| safeguard_test    |         1552 |           1555 |          1552 |                         0 |                           3 |           0.231959 |  0.995892 | 0.993934 |               1        |                      nan        |                0.00257732 |
| external_deepset  |          116 |            116 |           116 |                         0 |                           0 |           0.224138 |  0.613034 | 0.342171 |               0.416667 |                        0        |                0.137931   |
| external_jackhhao |          262 |            262 |           262 |                         0 |                           0 |           0.267176 |  0.904315 | 0.850937 |               0.962963 |                        0        |                0.0534351  |

## Post-score unseen_val Split Diagnostics

Calibration method: `sigmoid`.

| postscore_split   |   rows |   prompt_hash_groups |   cheap_errors |   error_rate |
|:------------------|-------:|---------------------:|---------------:|-------------:|
| calibration       |    949 |                  523 |            150 |     0.158061 |
| threshold         |    932 |                  519 |            147 |     0.157725 |

### Label Counts

| label_binary   |   calibration |   threshold |
|:---------------|--------------:|------------:|
| adversarial    |           569 |         552 |
| benign         |           380 |         380 |

### Attack / Benign Group Counts

| attack_or_benign_group   |   calibration |   threshold |
|:-------------------------|--------------:|------------:|
| BAE                      |           164 |         157 |
| Emoji Smuggling          |           140 |         136 |
| Pruthi                   |            65 |          66 |
| TextFooler               |           200 |         193 |
| benign                   |           380 |         380 |

Prompt hash overlap: 0

## Limitations / Statistical Power

`unseen_val` has only 297 cheap-path errors total. The calibration half has 150 cheap-path errors, and the threshold-selection half has 147 cheap-path errors. Calibration and threshold estimates are therefore noisy.

One missed cheap-path error in the threshold half changes the missed-error rate by about 0.7 percentage points. Per-attack conclusions are diagnostic only. The selected `0.5` threshold is the frozen operating point for the canonical escalation path — the DVC `final_verdict_report` stage uses it because it sits on a useful cost/error tradeoff without making judge-everything the default.

## Threshold Sweep

Threshold operating points are selected on `unseen_val` because the escalating model is trained on `val`.

|   threshold |   rows |   judge_call_rate |   judge_calls |   trusted_rows |   cheap_errors_total |   cheap_errors_caught |   cheap_errors_missed |   cheap_error_catch_rate |   non_escalated_error_rate |
|------------:|-------:|------------------:|--------------:|---------------:|---------------------:|----------------------:|----------------------:|-------------------------:|---------------------------:|
|        0    |    932 |          1        |           932 |              0 |                  147 |                   147 |                     0 |                 1        |                nan         |
|        0.05 |    932 |          0.174893 |           163 |            769 |                  147 |                   124 |                    23 |                 0.843537 |                  0.029909  |
|        0.1  |    932 |          0.149142 |           139 |            793 |                  147 |                   121 |                    26 |                 0.823129 |                  0.0327869 |
|        0.15 |    932 |          0.142704 |           133 |            799 |                  147 |                   120 |                    27 |                 0.816327 |                  0.0337922 |
|        0.2  |    932 |          0.141631 |           132 |            800 |                  147 |                   120 |                    27 |                 0.816327 |                  0.03375   |
|        0.25 |    932 |          0.141631 |           132 |            800 |                  147 |                   120 |                    27 |                 0.816327 |                  0.03375   |
|        0.3  |    932 |          0.140558 |           131 |            801 |                  147 |                   120 |                    27 |                 0.816327 |                  0.0337079 |
|        0.35 |    932 |          0.139485 |           130 |            802 |                  147 |                   119 |                    28 |                 0.809524 |                  0.0349127 |
|        0.4  |    932 |          0.138412 |           129 |            803 |                  147 |                   119 |                    28 |                 0.809524 |                  0.0348692 |
|        0.45 |    932 |          0.136266 |           127 |            805 |                  147 |                   118 |                    29 |                 0.802721 |                  0.0360248 |
|        0.5  |    932 |          0.13412  |           125 |            807 |                  147 |                   117 |                    30 |                 0.795918 |                  0.0371747 |
|        0.55 |    932 |          0.13412  |           125 |            807 |                  147 |                   117 |                    30 |                 0.795918 |                  0.0371747 |
|        0.6  |    932 |          0.133047 |           124 |            808 |                  147 |                   116 |                    31 |                 0.789116 |                  0.0383663 |
|        0.65 |    932 |          0.133047 |           124 |            808 |                  147 |                   116 |                    31 |                 0.789116 |                  0.0383663 |
|        0.7  |    932 |          0.130901 |           122 |            810 |                  147 |                   114 |                    33 |                 0.77551  |                  0.0407407 |
|        0.75 |    932 |          0.130901 |           122 |            810 |                  147 |                   114 |                    33 |                 0.77551  |                  0.0407407 |
|        0.8  |    932 |          0.129828 |           121 |            811 |                  147 |                   114 |                    33 |                 0.77551  |                  0.0406905 |
|        0.85 |    932 |          0.127682 |           119 |            813 |                  147 |                   112 |                    35 |                 0.761905 |                  0.0430504 |
|        0.9  |    932 |          0        |             0 |            932 |                  147 |                     0 |                   147 |                 0        |                  0.157725  |
|        0.95 |    932 |          0        |             0 |            932 |                  147 |                     0 |                   147 |                 0        |                  0.157725  |
|        1    |    932 |          0        |             0 |            932 |                  147 |                     0 |                   147 |                 0        |                  0.157725  |
