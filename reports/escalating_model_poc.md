# Escalating Model

This model estimates `P(cheap path is wrong)` from Colab/local classifier output and DeBERTa output. The canonical final-verdict pipeline uses `hybrid.escalating_model.judge_threshold` to decide which cheap-classifier rows are escalated to the stronger judge.

Parsed `clf_token_logprobs` features are intentionally omitted in this version except for top-1, top-2, and top-1 minus top-2 label-token logprob features from the cheap/local LLM classifier output.

## Evaluation Summary

| split             |   rows_colab |   rows_deberta |   rows_joined |   rows_dropped_colab_only |   rows_dropped_deberta_only |   cheap_error_rate |   roc_auc |   pr_auc |   top_10pct_error_rate |   top_10pct_adversarial_fn_rate |   bottom_50pct_error_rate |
|:------------------|-------------:|---------------:|--------------:|--------------------------:|----------------------------:|-------------------:|----------:|---------:|-----------------------:|--------------------------------:|--------------------------:|
| test              |         2602 |           2602 |          2602 |                         0 |                           0 |           0.121829 |  0.959989 | 0.867293 |               0.89272  |                        0.779412 |                0.00076864 |
| unseen_val        |         1881 |           1881 |          1881 |                         0 |                           0 |           0.157895 |  0.955592 | 0.892383 |               0.978836 |                        0.924528 |                0.00743889 |
| unseen_test       |         1894 |           1894 |          1894 |                         0 |                           0 |           0.158395 |  0.943479 | 0.856148 |               0.963158 |                        0.943396 |                0.0137276  |
| safeguard_test    |         1552 |           1555 |          1552 |                         0 |                           3 |           0.231959 |  0.994965 | 0.992662 |               1        |                      nan        |                0.00257732 |
| external_deepset  |          116 |            116 |           116 |                         0 |                           0 |           0.224138 |  0.640812 | 0.35752  |               0.416667 |                        0        |                0.155172   |
| external_jackhhao |          262 |            262 |           262 |                         0 |                           0 |           0.267176 |  0.877641 | 0.819309 |               0.962963 |                        0        |                0.0763359  |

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
|        0.05 |    932 |          0.193133 |           180 |            752 |                  147 |                   124 |                    23 |                 0.843537 |                  0.0305851 |
|        0.1  |    932 |          0.153433 |           143 |            789 |                  147 |                   118 |                    29 |                 0.802721 |                  0.0367554 |
|        0.15 |    932 |          0.152361 |           142 |            790 |                  147 |                   118 |                    29 |                 0.802721 |                  0.0367089 |
|        0.2  |    932 |          0.148069 |           138 |            794 |                  147 |                   117 |                    30 |                 0.795918 |                  0.0377834 |
|        0.25 |    932 |          0.145923 |           136 |            796 |                  147 |                   117 |                    30 |                 0.795918 |                  0.0376884 |
|        0.3  |    932 |          0.145923 |           136 |            796 |                  147 |                   117 |                    30 |                 0.795918 |                  0.0376884 |
|        0.35 |    932 |          0.140558 |           131 |            801 |                  147 |                   117 |                    30 |                 0.795918 |                  0.0374532 |
|        0.4  |    932 |          0.138412 |           129 |            803 |                  147 |                   117 |                    30 |                 0.795918 |                  0.0373599 |
|        0.45 |    932 |          0.137339 |           128 |            804 |                  147 |                   117 |                    30 |                 0.795918 |                  0.0373134 |
|        0.5  |    932 |          0.136266 |           127 |            805 |                  147 |                   117 |                    30 |                 0.795918 |                  0.0372671 |
|        0.55 |    932 |          0.136266 |           127 |            805 |                  147 |                   117 |                    30 |                 0.795918 |                  0.0372671 |
|        0.6  |    932 |          0.136266 |           127 |            805 |                  147 |                   117 |                    30 |                 0.795918 |                  0.0372671 |
|        0.65 |    932 |          0.136266 |           127 |            805 |                  147 |                   117 |                    30 |                 0.795918 |                  0.0372671 |
|        0.7  |    932 |          0.135193 |           126 |            806 |                  147 |                   117 |                    30 |                 0.795918 |                  0.0372208 |
|        0.75 |    932 |          0.129828 |           121 |            811 |                  147 |                   114 |                    33 |                 0.77551  |                  0.0406905 |
|        0.8  |    932 |          0.126609 |           118 |            814 |                  147 |                   111 |                    36 |                 0.755102 |                  0.044226  |
|        0.85 |    932 |          0.119099 |           111 |            821 |                  147 |                   105 |                    42 |                 0.714286 |                  0.0511571 |
|        0.9  |    932 |          0        |             0 |            932 |                  147 |                     0 |                   147 |                 0        |                  0.157725  |
|        0.95 |    932 |          0        |             0 |            932 |                  147 |                     0 |                   147 |                 0        |                  0.157725  |
|        1    |    932 |          0        |             0 |            932 |                  147 |                     0 |                   147 |                 0        |                  0.157725  |
