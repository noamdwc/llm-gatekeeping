"""Train the offline escalating model POC.

Usage:
    python -m src.cli.train_escalating_model
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.escalating_model import (
    EVAL_SUMMARY_COLS,
    FEATURE_GROUPS,
    EscalatingDataset,
    EscalatingModel,
    apply_score_calibrator,
    build_postscore_split_map,
    evaluate_escalating_split,
    evaluate_threshold_sweep,
    fit_score_calibrator,
    select_hyperparameters,
    write_escalating_report,
)
from src.selective import (
    area_under_risk_coverage,
    risk_coverage_curve,
    select_threshold_for_budget,
)
from src.utils import (
    MODELS_DIR,
    PREDICTIONS_DIR,
    PREDICTIONS_EXTERNAL_DIR,
    RESEARCH_DIR,
    ROOT,
    load_config,
)


DEFAULT_EVAL_SPLITS = ["test", "unseen_val", "unseen_test", "safeguard_test"]

# Ablation proved the L/A/I feature groups add ~zero grouped-CV signal and mildly
# regress OOD splits, so the canonical model trains on the base group only.
CANONICAL_FEATURE_COLS = FEATURE_GROUPS["base"]


def _default_colab_path(split: str) -> Path:
    return PREDICTIONS_DIR / f"llm_predictions_{split}_colab_local_classifier.parquet"


def _default_deberta_path(split: str) -> Path:
    return PREDICTIONS_DIR / f"deberta_predictions_{split}.parquet"


def _default_external_colab_path(dataset: str) -> Path:
    return PREDICTIONS_EXTERNAL_DIR / f"llm_predictions_external_{dataset}.parquet"


def _default_external_deberta_path(dataset: str) -> Path:
    return PREDICTIONS_EXTERNAL_DIR / f"deberta_predictions_external_{dataset}.parquet"


def _require_existing_input(path: Path, *, role: str) -> None:
    if path.exists():
        return
    raise FileNotFoundError(
        f"Missing {role}: {path}. "
        "Every train_escalating_model input must be produced by a DVC stage "
        "or declared as a manual Colab handoff artifact with validation."
    )


def _prepare_external_colab(colab_df: pd.DataFrame, deberta_df: pd.DataFrame) -> pd.DataFrame:
    """External LLM predictions lack `label_binary`; merge it from DeBERTa."""
    if "label_binary" in colab_df.columns:
        return colab_df
    if "label_binary" not in deberta_df.columns:
        raise ValueError("DeBERTa predictions parquet must contain label_binary for externals")
    return colab_df.merge(
        deberta_df[["sample_id", "label_binary"]],
        on="sample_id",
        how="left",
        validate="many_to_one",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the offline escalating model POC.")
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument(
        "--train-colab-predictions",
        default=str(_default_colab_path("val")),
    )
    parser.add_argument(
        "--train-deberta-predictions",
        default=str(_default_deberta_path("val")),
    )
    parser.add_argument(
        "--eval-split",
        nargs=3,
        action="append",
        metavar=("SPLIT", "COLAB_PARQUET", "DEBERTA_PARQUET"),
        help=(
            "Evaluation split triple. Repeat for multiple splits. "
            "Defaults to test, unseen_val, unseen_test, and safeguard_test."
        ),
    )
    parser.add_argument(
        "--external-dataset",
        action="append",
        default=None,
        metavar="DATASET",
        help=(
            "External dataset key to score with the trained escalating model. "
            "Repeat for multiple datasets. Defaults to all keys listed under "
            "external_datasets in the config."
        ),
    )
    parser.add_argument(
        "--model-output",
        default=str(MODELS_DIR / "escalating_model.pkl"),
    )
    parser.add_argument(
        "--research-output-dir",
        default=str(RESEARCH_DIR),
    )
    parser.add_argument(
        "--summary-output",
        default=str(RESEARCH_DIR / "escalating_model_summary.csv"),
    )
    parser.add_argument(
        "--threshold-sweep-output",
        default=str(RESEARCH_DIR / "escalating_model_threshold_sweep_unseen_val.csv"),
    )
    parser.add_argument(
        "--operating-point-output",
        default=str(RESEARCH_DIR / "escalating_model_operating_point.json"),
    )
    parser.add_argument(
        "--postscore-split-map-output",
        default=str(RESEARCH_DIR / "escalating_model_unseen_val_postscore_split_map.csv"),
    )
    parser.add_argument(
        "--report-output",
        default=str(ROOT / "reports" / "escalating_model_poc.md"),
    )
    return parser


def _resolve_eval_splits(args: argparse.Namespace) -> list[tuple[str, Path, Path]]:
    if args.eval_split:
        return [
            (split, Path(colab_path), Path(deberta_path))
            for split, colab_path, deberta_path in args.eval_split
        ]
    return [
        (split, _default_colab_path(split), _default_deberta_path(split))
        for split in DEFAULT_EVAL_SPLITS
    ]


def _resolve_external_datasets(
    args: argparse.Namespace,
    cfg: dict,
) -> list[tuple[str, Path, Path]]:
    if args.external_dataset is not None:
        keys = list(args.external_dataset)
    else:
        keys = list(cfg.get("external_datasets", {}).keys())
    return [
        (key, _default_external_colab_path(key), _default_external_deberta_path(key))
        for key in keys
    ]


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    escalating_cfg = cfg.get("hybrid", {}).get("escalating_model", {})
    model_output = Path(
        args.model_output
        or escalating_cfg.get(
            "model_path",
            MODELS_DIR / "escalating_model.pkl",
        )
    )
    research_output_dir = Path(args.research_output_dir)
    summary_output = Path(args.summary_output)
    threshold_sweep_output = Path(args.threshold_sweep_output)
    operating_point_output = Path(args.operating_point_output)
    postscore_split_map_output = Path(args.postscore_split_map_output)
    report_output = Path(args.report_output)
    split_seed = int(cfg.get("splits", {}).get("random_seed", 42))
    calibration_method = escalating_cfg.get("calibration_method", "sigmoid")
    judge_budget = float(escalating_cfg.get("judge_budget", 0.10))

    _require_existing_input(
        Path(args.train_colab_predictions),
        role="manual Colab handoff artifact",
    )
    _require_existing_input(
        Path(args.train_deberta_predictions),
        role="DVC-produced DeBERTa prediction artifact",
    )
    train_colab = pd.read_parquet(args.train_colab_predictions)
    train_deberta = pd.read_parquet(args.train_deberta_predictions)
    train_ds = EscalatingDataset(train_colab, train_deberta)

    print(
        "Training escalating model on "
        f"{train_ds.rows_joined} joined val rows "
        f"({train_ds.rows_dropped_colab_only} Colab-only dropped, "
        f"{train_ds.rows_dropped_deberta_only} DeBERTa-only dropped)"
    )
    X_train = train_ds.X[CANONICAL_FEATURE_COLS]
    best_params = select_hyperparameters(
        X_train,
        train_ds.y,
        train_ds.df["prompt_hash"],
    )
    print(f"Selected escalating hyperparameters: {best_params}")
    model = EscalatingModel.train(
        X_train,
        train_ds.y,
        feature_cols=list(CANONICAL_FEATURE_COLS),
        params=best_params,
    )
    model.save(model_output)
    print(f"Saved escalating model to {model_output}")

    research_output_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    scored_by_split: dict[str, tuple[pd.DataFrame, Path]] = {}
    for split, colab_path, deberta_path in _resolve_eval_splits(args):
        _require_existing_input(colab_path, role="manual Colab handoff artifact")
        _require_existing_input(deberta_path, role="DVC-produced DeBERTa prediction artifact")
        colab_df = pd.read_parquet(colab_path)
        deberta_df = pd.read_parquet(deberta_path)
        ds = EscalatingDataset(colab_df, deberta_df)
        scores = model.predict_escalation_batch(ds.df)
        scored, summary = evaluate_escalating_split(split, ds, scores)
        eval_output = research_output_dir / f"escalating_model_eval_{split}.parquet"
        scored_by_split[split] = (scored, eval_output)
        summaries.append(summary)
        print(f"Scored {split} ({summary['rows_joined']} joined rows) " f"-> {eval_output}")

    summary_df = pd.DataFrame(summaries, columns=EVAL_SUMMARY_COLS)
    summary_output.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(summary_output, index=False)
    threshold_sweep_df = None
    postscore_split_diagnostics = None
    calibrator = None
    operating_point = None
    if "unseen_val" in scored_by_split:
        unseen_val_scored, unseen_val_eval_output = scored_by_split["unseen_val"]
        split_map, postscore_split_diagnostics = build_postscore_split_map(
            unseen_val_scored,
            seed=split_seed,
        )
        postscore_split_map_output.parent.mkdir(parents=True, exist_ok=True)
        split_map.to_csv(postscore_split_map_output, index=False)
        unseen_val_with_split = unseen_val_scored.merge(
            split_map[["prompt_hash", "postscore_split"]],
            on="prompt_hash",
            how="left",
            validate="many_to_one",
        )
        calibration_half = unseen_val_with_split[
            unseen_val_with_split["postscore_split"] == "calibration"
        ]
        calibrator = fit_score_calibrator(calibration_half, method=calibration_method)
        unseen_val_with_split = apply_score_calibrator(unseen_val_with_split, calibrator)
        scored_by_split["unseen_val"] = (unseen_val_with_split, unseen_val_eval_output)
        threshold_half = unseen_val_with_split[
            unseen_val_with_split["postscore_split"] == "threshold"
        ]
        threshold_sweep_df = evaluate_threshold_sweep(
            threshold_half,
            score_col="calibrated_escalation_score",
        )
        threshold_sweep_output.parent.mkdir(parents=True, exist_ok=True)
        threshold_sweep_df.to_csv(threshold_sweep_output, index=False)
        print(f"Wrote unseen_val post-score split map to {postscore_split_map_output}")
        print(f"Wrote unseen_val threshold sweep to {threshold_sweep_output}")
        operating_point = select_threshold_for_budget(
            threshold_half,
            "calibrated_escalation_score",
            judge_budget,
        )
        operating_point_output.parent.mkdir(parents=True, exist_ok=True)
        operating_point_output.write_text(json.dumps(operating_point, indent=2))
        print(
            "Selected operating point "
            f"(budget={judge_budget}, threshold={operating_point['threshold']:.4f}, "
            f"realized_coverage={operating_point['realized_coverage']:.4f}) "
            f"-> {operating_point_output}"
        )

    for dataset, colab_path, deberta_path in _resolve_external_datasets(args, cfg):
        _require_existing_input(colab_path, role="manual Colab handoff artifact")
        _require_existing_input(deberta_path, role="DVC-produced DeBERTa prediction artifact")
        colab_df = pd.read_parquet(colab_path)
        deberta_df = pd.read_parquet(deberta_path)
        colab_df = _prepare_external_colab(colab_df, deberta_df)
        ds = EscalatingDataset(colab_df, deberta_df)
        scores = model.predict_escalation_batch(ds.df)
        scored, summary = evaluate_escalating_split(f"external_{dataset}", ds, scores)
        eval_output = research_output_dir / f"escalating_model_eval_external_{dataset}.parquet"
        scored_by_split[f"external_{dataset}"] = (scored, eval_output)
        summaries.append(summary)
        print(
            f"Scored external {dataset} ({summary['rows_joined']} joined rows) " f"-> {eval_output}"
        )

    summary_df = pd.DataFrame(summaries, columns=EVAL_SUMMARY_COLS)
    summary_df.to_csv(summary_output, index=False)

    aurc_by_split: dict[str, float] = {}
    for split, (scored, eval_output) in scored_by_split.items():
        if calibrator is not None and "calibrated_escalation_score" not in scored.columns:
            scored = apply_score_calibrator(scored, calibrator)
        scored.to_parquet(eval_output, index=False)
        score_col = (
            "calibrated_escalation_score"
            if "calibrated_escalation_score" in scored.columns
            else "escalation_score"
        )
        curve = risk_coverage_curve(scored, score_col)
        aurc_by_split[split] = area_under_risk_coverage(curve)
        print(f"Wrote {split} evaluation to {eval_output}")
    write_escalating_report(
        summary_df,
        report_output,
        threshold_sweep_df,
        postscore_split_diagnostics=postscore_split_diagnostics,
        calibration_method=calibration_method,
        operating_point=operating_point,
        aurc_by_split=aurc_by_split,
    )
    print(f"Wrote summary to {summary_output}")
    print(f"Wrote report to {report_output}")


if __name__ == "__main__":
    main()
