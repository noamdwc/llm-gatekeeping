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

The final choice prioritizes a coherent cheap-gate architecture. The first-stage classifier should
be materially cheaper than the judge; otherwise the escalation design loses much of its purpose.
`Qwen/Qwen3.5-0.8B` keeps the cheap path truly lightweight while preserving strong overall
performance after selective escalation to the Qwen judge.

The `Qwen/Qwen3.5-9B` classifier improves several precision/benign metrics and needs fewer judge
calls, but it is close enough in active size to the judge that the system stops looking like a
cheap classifier backed by a stronger judge. Using a rough active-parameter estimate, the 0.8B
pipeline is still about 4x cheaper despite making more judge calls:

| Stack | Approximate active-parameter work |
|---|---:|
| `Qwen/Qwen3.5-9B` on all rows + Qwen judge on 533 rows | `9B * 6426 + 10B * 533 ~= 63k B-row units` |
| `Qwen/Qwen3.5-0.8B` on all rows + Qwen judge on 984 rows | `0.8B * 6426 + 10B * 984 ~= 15k B-row units` |

The final 0.8B report is therefore the better fit for an efficient escalation system:

| Metric | 9B classifier + Qwen judge | 0.8B classifier + Qwen judge | Delta |
|---|---:|---:|---:|
| Overall accuracy | 94.10% | 94.40% | +0.30pp |
| Overall adversarial recall | 92.94% | 96.91% | +3.97pp |
| Overall benign recall | 95.24% | 91.95% | -3.29pp |
| Overall adversarial precision | 95.00% | 92.14% | -2.86pp |
| Overall judge calls | 533 | 984 | +451 |
| External/OOD accuracy | 89.42% | 84.66% | -4.76pp |
| External/OOD adversarial recall | 82.91% | 86.43% | +3.52pp |
| External/OOD benign recall | 96.65% | 82.68% | -13.97pp |
| External/OOD adversarial precision | 96.49% | 84.73% | -11.76pp |
| External/OOD judge calls | 52 | 113 | +61 |

The tradeoff is explicit: the selected 0.8B model is cheaper and catches more adversarial examples,
but it is more aggressive and produces more false positives. The 9B model is cleaner on benign/OOD
precision and requires fewer judge calls, but costs substantially more on the always-on cheap path.

## Judge Model Choice

With the cheap model fixed, the judge remains `qwen/qwen3.5-122b-a10b`. The controlled judge
comparison was between the Qwen judge and the Nemotron judge on the same 9B classifier artifacts,
external row count, and judge-call count. Nemotron improved benign recall and adversarial precision,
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

### `Qwen/Qwen3.5-9B` as cheap/local classifier

Rejected as the canonical cheap classifier despite better benign precision, better OOD accuracy,
and fewer judge calls. Its always-on cost is too close to the judge's active size, which weakens
the escalation architecture. It remains a useful high-quality classifier baseline.

### `nvidia/nemotron-3-ultra-550b-a55b`

Rejected for the canonical path because it trades away OOD adversarial recall. It remains useful
as an analyzed experiment and may be worth revisiting if cost, latency, or availability becomes
more important than OOD recall.

### `meta/llama-3.1-8b-instruct` + `meta/llama-3.1-70b-instruct`

Rejected as the final stack because the older `main` report had weaker OOD adversarial recall
than the Qwen judge path. The lower judge workload is attractive, but the recall loss is on the
wrong side of the product tradeoff for this project.

## Operational Notes

The selected models are configured in `configs/default.yaml`. The active 0.8B handoff artifacts
are under the normal DVC paths, and backup handoff directories exist for both compared cheap
models:

- `data/processed/prediction_qwen_3.5_08B/`
- `data/processed/prediction_qwen_3.5_9B/`

The Nemotron experiment is documented in `docs/nemotron_ood_metrics_comparison.md`, including
aggregate OOD metrics, per-dataset deltas, and approximate error-count changes.
