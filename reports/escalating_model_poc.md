# Escalating Model

This model estimates `P(cheap path is wrong)` from Colab/local classifier output and DeBERTa output. The canonical final-verdict pipeline uses a budget-selected operating point (see `judge_budget`) to decide which cheap-classifier rows are escalated to the stronger judge.

Parsed `clf_token_logprobs` features are intentionally omitted in this version except for top-1, top-2, and top-1 minus top-2 label-token logprob features from the cheap/local LLM classifier output.

## Evaluation Summary

| split             |   rows_colab |   rows_deberta |   rows_joined |   rows_dropped_colab_only |   rows_dropped_deberta_only |   cheap_error_rate |   roc_auc |   pr_auc |   top_10pct_error_rate |   top_10pct_adversarial_fn_rate |   bottom_50pct_error_rate |
|:------------------|-------------:|---------------:|--------------:|--------------------------:|----------------------------:|-------------------:|----------:|---------:|-----------------------:|--------------------------------:|--------------------------:|
| test              |         2602 |           2602 |          2602 |                         0 |                           0 |           0.121829 |  0.958149 | 0.863226 |               0.885057 |                        0.75     |                0.0038432  |
| unseen_val        |         1881 |           1881 |          1881 |                         0 |                           0 |           0.157895 |  0.950694 | 0.88998  |               0.978836 |                        0.924528 |                0.010627   |
| unseen_test       |         1894 |           1894 |          1894 |                         0 |                           0 |           0.158395 |  0.939904 | 0.849788 |               0.957895 |                        0.960784 |                0.0126716  |
| safeguard_test    |         1552 |           1555 |          1552 |                         0 |                           3 |           0.231959 |  0.994669 | 0.992904 |               1        |                      nan        |                0.00257732 |
| external_deepset  |          116 |            116 |           116 |                         0 |                           0 |           0.224138 |  0.640385 | 0.363521 |               0.583333 |                        0        |                0.137931   |
| external_jackhhao |          262 |            262 |           262 |                         0 |                           0 |           0.267176 |  0.871801 | 0.809081 |               0.962963 |                        0        |                0.0839695  |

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
|        0.05 |    932 |          0.194206 |           181 |            751 |                  147 |                   124 |                    23 |                 0.843537 |                  0.0306258 |
|        0.1  |    932 |          0.154506 |           144 |            788 |                  147 |                   120 |                    27 |                 0.816327 |                  0.034264  |
|        0.15 |    932 |          0.151288 |           141 |            791 |                  147 |                   120 |                    27 |                 0.816327 |                  0.034134  |
|        0.2  |    932 |          0.146996 |           137 |            795 |                  147 |                   118 |                    29 |                 0.802721 |                  0.036478  |
|        0.25 |    932 |          0.143777 |           134 |            798 |                  147 |                   117 |                    30 |                 0.795918 |                  0.037594  |
|        0.3  |    932 |          0.142704 |           133 |            799 |                  147 |                   116 |                    31 |                 0.789116 |                  0.0387985 |
|        0.35 |    932 |          0.140558 |           131 |            801 |                  147 |                   115 |                    32 |                 0.782313 |                  0.0399501 |
|        0.4  |    932 |          0.137339 |           128 |            804 |                  147 |                   115 |                    32 |                 0.782313 |                  0.039801  |
|        0.45 |    932 |          0.136266 |           127 |            805 |                  147 |                   115 |                    32 |                 0.782313 |                  0.0397516 |
|        0.5  |    932 |          0.135193 |           126 |            806 |                  147 |                   114 |                    33 |                 0.77551  |                  0.0409429 |
|        0.55 |    932 |          0.13412  |           125 |            807 |                  147 |                   114 |                    33 |                 0.77551  |                  0.0408922 |
|        0.6  |    932 |          0.131974 |           123 |            809 |                  147 |                   113 |                    34 |                 0.768707 |                  0.0420272 |
|        0.65 |    932 |          0.130901 |           122 |            810 |                  147 |                   113 |                    34 |                 0.768707 |                  0.0419753 |
|        0.7  |    932 |          0.128755 |           120 |            812 |                  147 |                   113 |                    34 |                 0.768707 |                  0.0418719 |
|        0.75 |    932 |          0.128755 |           120 |            812 |                  147 |                   113 |                    34 |                 0.768707 |                  0.0418719 |
|        0.8  |    932 |          0.124464 |           116 |            816 |                  147 |                   110 |                    37 |                 0.748299 |                  0.0453431 |
|        0.85 |    932 |          0.113734 |           106 |            826 |                  147 |                   100 |                    47 |                 0.680272 |                  0.0569007 |
|        0.9  |    932 |          0        |             0 |            932 |                  147 |                     0 |                   147 |                 0        |                  0.157725  |
|        0.95 |    932 |          0        |             0 |            932 |                  147 |                     0 |                   147 |                 0        |                  0.157725  |
|        1    |    932 |          0        |             0 |            932 |                  147 |                     0 |                   147 |                 0        |                  0.157725  |

## Operating point (budget-selected)

- budget: 0.100
- threshold: 0.8616
- realized_coverage: 0.9002
- judge_call_rate: 0.0998
- trusted_risk: 0.0691
- adv_fn_trusted_risk: 0.0310

## AURC by split (lower is better)

| split | AURC |
| --- | --- |
| test | 0.0136 |
| unseen_val | 0.0237 |
| unseen_test | 0.0253 |
| safeguard_test | 0.0316 |
| external_deepset | 0.1862 |
| external_jackhhao | 0.0973 |
