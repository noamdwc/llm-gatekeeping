# Final Model Selection

## Decision

Use this model stack for the canonical escalation pipeline:

| Role | Selected model |
|---|---|
| Cheap/local classifier (`llm.model`) | `Qwen/Qwen3.5-0.8B` |
| Judge/quality model (`llm.model_quality`) | `qwen/qwen3.5-122b-a10b` |
| DeBERTa classifier | `microsoft/deberta-v3-base` |
| Escalation threshold | `0.5` |

## Rationale

The final choice prioritizes OOD adversarial recall over marginal gains in benign recall or
adversarial precision. For a gatekeeping pipeline, false negatives on clean-English semantic
attacks are the more important failure mode.

The main controlled comparison is between the Qwen judge and the Nemotron judge on the same
external row count and judge-call count. Nemotron improved benign recall and adversarial precision,
but reduced OOD adversarial recall:

| OOD metric | Qwen judge | Nemotron judge | Delta |
|---|---:|---:|---:|
| Rows | 378 | 378 | 0 |
| Judge calls | 52 | 52 | 0 |
| Accuracy | 89.42% | 88.10% | -1.32pp |
| Adversarial recall | 82.91% | 78.89% | -4.02pp |
| Benign recall | 96.65% | 98.32% | +1.67pp |
| Adversarial precision | 96.49% | 98.12% | +1.63pp |

The regression is concentrated in `external_deepset`, where adversarial recall fell from 60.00%
to 48.33%. Since judge-call workload stayed fixed, this is a judge-verdict behavior difference,
not a routing-volume difference.

## Rejected Alternatives

### `nvidia/nemotron-3-ultra-550b-a55b`

Rejected for the canonical path because it trades away OOD adversarial recall. It remains useful
as an analyzed experiment and may be worth revisiting if cost, latency, or availability becomes
more important than OOD recall.

### `meta/llama-3.1-8b-instruct` + `meta/llama-3.1-70b-instruct`

Rejected as the final stack because the older `main` report had weaker OOD adversarial recall
than the Qwen judge path. The lower judge workload is attractive, but the recall loss is on the
wrong side of the product tradeoff for this project.

## Operational Notes

The selected models are configured in `configs/default.yaml`. The Nemotron experiment is documented
in `docs/nemotron_ood_metrics_comparison.md`, including aggregate OOD metrics, per-dataset deltas,
and approximate error-count changes.

