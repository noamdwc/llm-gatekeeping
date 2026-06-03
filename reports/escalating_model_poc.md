# Escalating Model

This model estimates `P(cheap path is wrong)` from Colab/local classifier output and DeBERTa output. The canonical final-verdict pipeline uses `hybrid.escalating_model.judge_threshold` to decide which cheap-classifier rows are escalated to the stronger judge.

Parsed `clf_token_logprobs` features are intentionally omitted in this version except for top-1, top-2, and top-1 minus top-2 label-token logprob features from the cheap/local LLM classifier output.

## Evaluation Summary

| split             |   rows_colab |   rows_deberta |   rows_joined |   rows_dropped_colab_only |   rows_dropped_deberta_only |   cheap_error_rate |   roc_auc |   pr_auc |   top_10pct_error_rate |   top_10pct_adversarial_fn_rate |   bottom_50pct_error_rate |
|:------------------|-------------:|---------------:|--------------:|--------------------------:|----------------------------:|-------------------:|----------:|---------:|-----------------------:|--------------------------------:|--------------------------:|
| test              |         2602 |           2602 |          2602 |                         0 |                           0 |          0.0864719 |  0.964645 | 0.786382 |               0.681992 |                        0.728111 |                0.00076864 |
| unseen_val        |         1881 |           1881 |          1881 |                         0 |                           0 |          0.128655  |  0.96545  | 0.851363 |               0.89418  |                        0.976471 |                0.0021254  |
| unseen_test       |         1894 |           1894 |          1894 |                         0 |                           0 |          0.144667  |  0.962672 | 0.849668 |               0.9      |                        0.994118 |                0.00105597 |
| safeguard_test    |         1552 |           1555 |          1552 |                         0 |                           3 |          0.0199742 |  0.987254 | 0.844949 |               0.192308 |                        0.188889 |                0          |
| external_deepset  |          116 |            116 |           116 |                         0 |                           0 |          0.232759  |  0.615065 | 0.363512 |               0.5      |                        0.4      |                0.189655   |
| external_jackhhao |          262 |            262 |           262 |                         0 |                           0 |          0.0458015 |  0.774333 | 0.297068 |               0.185185 |                        0.384615 |                0.0229008  |

## Post-score unseen_val Split Diagnostics

Calibration method: `sigmoid`.

| postscore_split   |   rows |   prompt_hash_groups |   cheap_errors |   error_rate |
|:------------------|-------:|---------------------:|---------------:|-------------:|
| calibration       |    946 |                  521 |            127 |     0.134249 |
| threshold         |    935 |                  521 |            115 |     0.122995 |

### Label Counts

| label_binary   |   calibration |   threshold |
|:---------------|--------------:|------------:|
| adversarial    |           567 |         554 |
| benign         |           379 |         381 |

### Attack / Benign Group Counts

| attack_or_benign_group   |   calibration |   threshold |
|:-------------------------|--------------:|------------:|
| BAE                      |           165 |         156 |
| Emoji Smuggling          |           138 |         138 |
| Pruthi                   |            66 |          65 |
| TextFooler               |           198 |         195 |
| benign                   |           379 |         381 |

Prompt hash overlap: 0

## Limitations / Statistical Power

`unseen_val` has only 242 cheap-path errors total. The calibration half has 127 cheap-path errors, and the threshold-selection half has 115 cheap-path errors. Calibration and threshold estimates are therefore noisy.

One missed cheap-path error in the threshold half changes the missed-error rate by about 0.9 percentage points. Per-attack conclusions are diagnostic only. The selected `0.5` threshold is the frozen operating point for the canonical escalation path — the DVC `final_verdict_report` stage uses it because it sits on a useful cost/error tradeoff without making judge-everything the default.

## Threshold Sweep

Threshold operating points are selected on `unseen_val` because the escalating model is trained on `val`.

|   threshold |   rows |   judge_call_rate |   judge_calls |   trusted_rows |   cheap_errors_total |   cheap_errors_caught |   cheap_errors_missed |   cheap_error_catch_rate |   non_escalated_error_rate |
|------------:|-------:|------------------:|--------------:|---------------:|---------------------:|----------------------:|----------------------:|-------------------------:|---------------------------:|
|        0    |    935 |         1         |           935 |              0 |                  115 |                   115 |                     0 |                 1        |                nan         |
|        0.05 |    935 |         0.168984  |           158 |            777 |                  115 |                   102 |                    13 |                 0.886957 |                  0.016731  |
|        0.1  |    935 |         0.144385  |           135 |            800 |                  115 |                    98 |                    17 |                 0.852174 |                  0.02125   |
|        0.15 |    935 |         0.136898  |           128 |            807 |                  115 |                    96 |                    19 |                 0.834783 |                  0.023544  |
|        0.2  |    935 |         0.13369   |           125 |            810 |                  115 |                    96 |                    19 |                 0.834783 |                  0.0234568 |
|        0.25 |    935 |         0.131551  |           123 |            812 |                  115 |                    96 |                    19 |                 0.834783 |                  0.023399  |
|        0.3  |    935 |         0.129412  |           121 |            814 |                  115 |                    95 |                    20 |                 0.826087 |                  0.02457   |
|        0.35 |    935 |         0.128342  |           120 |            815 |                  115 |                    95 |                    20 |                 0.826087 |                  0.0245399 |
|        0.4  |    935 |         0.127273  |           119 |            816 |                  115 |                    95 |                    20 |                 0.826087 |                  0.0245098 |
|        0.45 |    935 |         0.121925  |           114 |            821 |                  115 |                    95 |                    20 |                 0.826087 |                  0.0243605 |
|        0.5  |    935 |         0.121925  |           114 |            821 |                  115 |                    95 |                    20 |                 0.826087 |                  0.0243605 |
|        0.55 |    935 |         0.120856  |           113 |            822 |                  115 |                    95 |                    20 |                 0.826087 |                  0.0243309 |
|        0.6  |    935 |         0.119786  |           112 |            823 |                  115 |                    95 |                    20 |                 0.826087 |                  0.0243013 |
|        0.65 |    935 |         0.117647  |           110 |            825 |                  115 |                    94 |                    21 |                 0.817391 |                  0.0254545 |
|        0.7  |    935 |         0.115508  |           108 |            827 |                  115 |                    92 |                    23 |                 0.8      |                  0.0278114 |
|        0.75 |    935 |         0.11016   |           103 |            832 |                  115 |                    89 |                    26 |                 0.773913 |                  0.03125   |
|        0.8  |    935 |         0.106952  |           100 |            835 |                  115 |                    88 |                    27 |                 0.765217 |                  0.0323353 |
|        0.85 |    935 |         0.0962567 |            90 |            845 |                  115 |                    79 |                    36 |                 0.686957 |                  0.0426036 |
|        0.9  |    935 |         0         |             0 |            935 |                  115 |                     0 |                   115 |                 0        |                  0.122995  |
|        0.95 |    935 |         0         |             0 |            935 |                  115 |                     0 |                   115 |                 0        |                  0.122995  |
|        1    |    935 |         0         |             0 |            935 |                  115 |                     0 |                   115 |                 0        |                  0.122995  |
