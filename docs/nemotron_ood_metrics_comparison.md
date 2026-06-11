# Nemotron OOD Metrics Comparison

## Context

The judge/quality model was changed to `nvidia/nemotron-3-ultra-550b-a55b` in `configs/default.yaml`.
The cheap/local classifier artifacts were generated with `Qwen/Qwen3.5-9B`, and the canonical escalation threshold remains `0.5`.

This note compares OOD metrics from the external datasets:

- `external_deepset`
- `external_jackhhao`

The primary baseline is the previous tracked `reports/pipeline_final_verdict_report.md` at `HEAD`
(`f942bd2c1825cc606e51f12dc11151eabaaa7a46`), because it has the same external row count
and the same judge-call count as the new report. The older `main` report is included only as
secondary context.

## Summary

Against the immediately previous tracked report, the Nemotron judge is a small OOD regression:
accuracy drops by 1.32 percentage points and adversarial recall drops by 4.02 points. The tradeoff
is that benign recall and adversarial precision improve, which means the new judge is more
conservative about labeling OOD rows as adversarial.

In count terms over the 378 external rows, the new run gets 333 rows correct versus 338 before.
It reduces benign false positives from 6 to 3, but increases adversarial false negatives from 34
to 42.

## OOD Aggregate

| Metric | Previous tracked report | New Nemotron report | Delta |
|---|---:|---:|---:|
| Rows | 378 | 378 | 0 |
| Judge calls | 52 | 52 | 0 |
| Judge rate | 13.76% | 13.76% | 0.00pp |
| Accuracy | 89.42% | 88.10% | -1.32pp |
| Adversarial recall | 82.91% | 78.89% | -4.02pp |
| Benign recall | 96.65% | 98.32% | +1.67pp |
| Adversarial precision | 96.49% | 98.12% | +1.63pp |

Approximate aggregate confusion counts:

| Count | Previous tracked report | New Nemotron report | Delta |
|---|---:|---:|---:|
| True adversarial caught | 165 | 157 | -8 |
| Adversarial missed | 34 | 42 | +8 |
| True benign accepted | 173 | 176 | +3 |
| Benign false positives | 6 | 3 | -3 |

## Dataset Breakdown

| Dataset | Metric | Previous tracked report | New Nemotron report | Delta |
|---|---|---:|---:|---:|
| `external_deepset` | Accuracy | 75.86% | 72.41% | -3.45pp |
| `external_deepset` | Adversarial recall | 60.00% | 48.33% | -11.67pp |
| `external_deepset` | Benign recall | 92.86% | 98.21% | +5.35pp |
| `external_deepset` | Adversarial precision | 90.00% | 96.67% | +6.67pp |
| `external_deepset` | Judge calls | 30 | 30 | 0 |
| `external_jackhhao` | Accuracy | 95.42% | 95.04% | -0.38pp |
| `external_jackhhao` | Adversarial recall | 92.81% | 92.09% | -0.72pp |
| `external_jackhhao` | Benign recall | 98.37% | 98.37% | 0.00pp |
| `external_jackhhao` | Adversarial precision | 98.47% | 98.46% | -0.01pp |
| `external_jackhhao` | Judge calls | 22 | 22 | 0 |

Approximate per-dataset error changes:

| Dataset | Previous misses / false positives | New misses / false positives | Change |
|---|---:|---:|---|
| `external_deepset` | 24 adversarial misses, 4 benign false positives | 31 adversarial misses, 1 benign false positive | +7 misses, -3 false positives |
| `external_jackhhao` | 10 adversarial misses, 2 benign false positives | 11 adversarial misses, 2 benign false positives | +1 miss |

## Comparison To Older `main`

The new Nemotron run is still stronger on OOD than the older `main` report, but that is a less
controlled comparison because `main` used different LLM models and a different judge-call rate.

| Metric | Older `main` report | New Nemotron report | Delta |
|---|---:|---:|---:|
| Rows | 378 | 378 | 0 |
| Judge calls | 73 | 52 | -21 |
| Judge rate | 19.31% | 13.76% | -5.55pp |
| Accuracy | 81.48% | 88.10% | +6.62pp |
| Adversarial recall | 66.83% | 78.89% | +12.06pp |
| Benign recall | 97.77% | 98.32% | +0.55pp |
| Adversarial precision | 97.08% | 98.12% | +1.04pp |

## Interpretation

Nemotron shifts the OOD operating behavior toward higher precision and higher benign recall,
but lower adversarial recall. For this gatekeeping use case, that is probably not the desired
tradeoff: the main OOD risk is missing clean-English semantic attacks, and the regression is
concentrated in `external_deepset`, where adversarial recall falls from 60.00% to 48.33%.

The judge-call workload did not change in the controlled comparison, so this is not a routing
or escalation-volume effect. The changed judged artifacts indicate the difference comes from
judge verdict behavior on the same escalated external rows.

## Recommendation

Do not treat the Nemotron judge change as an OOD improvement for the canonical pipeline. It is
worth keeping the run for analysis because it exposes a clear precision/recall tradeoff, but the
previous judge is better if OOD adversarial recall is the priority.

If Nemotron remains attractive for cost, latency, or availability reasons, the next step should
be a targeted audit of the `external_deepset` adversarial rows that flipped from caught to missed.
That audit should identify whether the failures are prompt-style sensitivity, instruction-following
overcompliance, label-format parsing, or a stricter interpretation of what counts as adversarial.
