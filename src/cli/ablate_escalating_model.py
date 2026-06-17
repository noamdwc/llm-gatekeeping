"""Run the escalating-model feature-group ablation.

Usage:
    python -m src.cli.ablate_escalating_model
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.cli.train_escalating_model import (
    DEFAULT_EVAL_SPLITS,
    _default_colab_path,
    _default_deberta_path,
)
from src.escalating_model import EscalatingDataset, run_feature_ablation
from src.utils import RESEARCH_DIR, ROOT


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Escalating-model feature ablation.")
    parser.add_argument(
        "--csv-output",
        default=str(RESEARCH_DIR / "escalating_model_ablation.csv"),
    )
    parser.add_argument(
        "--report-output",
        default=str(ROOT / "reports" / "escalating_model_ablation.md"),
    )
    args = parser.parse_args(argv)

    train_ds = EscalatingDataset(
        pd.read_parquet(_default_colab_path("val")),
        pd.read_parquet(_default_deberta_path("val")),
    )
    eval_datasets = {}
    for split in DEFAULT_EVAL_SPLITS:
        eval_datasets[split] = EscalatingDataset(
            pd.read_parquet(_default_colab_path(split)),
            pd.read_parquet(_default_deberta_path(split)),
        )

    result = run_feature_ablation(train_ds, eval_datasets)
    Path(args.csv_output).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.csv_output, index=False)

    report = [
        "# Escalating Model Feature Ablation",
        "",
        "Grouped-CV (prompt_hash) PR-AUC/ROC-AUC on `val` per feature-group variant, "
        "plus held-out per-split AUCs. Selection metric is `cv_pr_auc`.",
        "",
        result.to_markdown(index=False),
        "",
    ]
    Path(args.report_output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report_output).write_text("\n".join(report))
    print(f"Wrote {args.csv_output} and {args.report_output}")


if __name__ == "__main__":
    main()
