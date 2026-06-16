"""Plot risk-coverage / judge-call-budget curves for the escalating model.

For each evaluation split we sweep the escalation score to trace how the
cheap-classifier risk falls as we spend more of the judge-call budget. The
x-axis is the judge-call rate (the budget knob); the y-axis is the risk left in
the trusted (non-escalated) predictions. Lower curves are better; AURC (area
under the risk-coverage curve) summarizes each split in one number.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pandas as pd

from src.selective import area_under_risk_coverage, risk_coverage_curve
from src.utils import RESEARCH_DIR, REPORTS_DIR, load_config

# Stable split order + display labels so colors are consistent across figures.
SPLIT_LABELS = {
    "test": "test (in-dist)",
    "unseen_val": "unseen_val",
    "unseen_test": "unseen_test",
    "safeguard_test": "safeguard_test",
    "external_deepset": "external: deepset",
    "external_jackhhao": "external: jackhhao",
}
SCORE_COL = "calibrated_escalation_score"
FALLBACK_SCORE_COL = "escalation_score"


def discover_splits(research_dir: Path) -> dict[str, Path]:
    """Map split name -> eval parquet path, preserving SPLIT_LABELS order."""
    found: dict[str, Path] = {}
    for path in glob.glob(str(research_dir / "escalating_model_eval_*.parquet")):
        name = os.path.basename(path).removeprefix("escalating_model_eval_").removesuffix(
            ".parquet"
        )
        found[name] = Path(path)
    ordered = {name: found[name] for name in SPLIT_LABELS if name in found}
    # Include any split not in the label map (keeps the tool robust to new splits).
    for name, path in found.items():
        if name not in ordered:
            ordered[name] = path
    return ordered


def _score_col(df: pd.DataFrame) -> str:
    if SCORE_COL in df.columns:
        return SCORE_COL
    if FALLBACK_SCORE_COL in df.columns:
        return FALLBACK_SCORE_COL
    raise KeyError(f"No escalation-score column in frame; have {list(df.columns)}")


def build_curves(splits: dict[str, Path]) -> dict[str, pd.DataFrame]:
    curves: dict[str, pd.DataFrame] = {}
    for name, path in splits.items():
        df = pd.read_parquet(path)
        curves[name] = risk_coverage_curve(df, _score_col(df))
    return curves


def _label(name: str, aurc: float) -> str:
    base = SPLIT_LABELS.get(name, name)
    return f"{base} (AURC={aurc:.3f})"


def plot_overlay(
    curves: dict[str, pd.DataFrame],
    metric: str,
    title: str,
    ylabel: str,
    budget: float | None,
    out_path: Path,
) -> None:
    """Overlay every split's risk vs judge-call budget on one axis."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, curve in curves.items():
        valid = curve.dropna(subset=[metric])
        aurc = area_under_risk_coverage(curve)
        ax.plot(
            valid["judge_call_rate"],
            valid[metric],
            marker="o",
            markersize=2.5,
            linewidth=1.4,
            label=_label(name, aurc),
        )
    if budget is not None:
        ax.axvline(
            budget,
            color="black",
            linestyle="--",
            linewidth=1.0,
            label=f"budget = {budget:.0%}",
        )
    ax.set_xlabel("judge-call rate (budget spent)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_xlim(0, 1)
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_small_multiples(
    curves: dict[str, pd.DataFrame],
    budget: float | None,
    out_path: Path,
) -> None:
    """One panel per split: trusted risk and adversarial-FN risk vs budget."""
    n = len(curves)
    ncols = 3
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.2 * nrows), squeeze=False)
    items = list(curves.items())
    for idx, ax in enumerate(axes.flat):
        if idx >= n:
            ax.axis("off")
            continue
        name, curve = items[idx]
        risk = curve.dropna(subset=["trusted_risk"])
        advfn = curve.dropna(subset=["adv_fn_trusted_risk"])
        ax.plot(risk["judge_call_rate"], risk["trusted_risk"], linewidth=1.4, label="trusted risk")
        ax.plot(
            advfn["judge_call_rate"],
            advfn["adv_fn_trusted_risk"],
            linewidth=1.4,
            label="adv FN risk",
        )
        if budget is not None:
            ax.axvline(budget, color="black", linestyle="--", linewidth=0.9)
        aurc = area_under_risk_coverage(curve)
        ax.set_title(f"{SPLIT_LABELS.get(name, name)}\nAURC={aurc:.3f}", fontsize=9)
        ax.set_xlim(0, 1)
        ax.set_ylim(bottom=0)
        ax.grid(True, alpha=0.3)
        if idx == 0:
            ax.legend(fontsize=7, loc="upper right")
    fig.supxlabel("judge-call rate (budget spent)")
    fig.supylabel("risk in trusted predictions")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def resolve_budget(cfg: dict) -> float | None:
    escalating = cfg.get("hybrid", {}).get("escalating_model", {})
    budget = escalating.get("judge_budget")
    return float(budget) if budget is not None else None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Plot escalating-model risk-coverage curves.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--research-dir", type=Path, default=RESEARCH_DIR)
    parser.add_argument("--output-dir", type=Path, default=REPORTS_DIR / "figures")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    budget = resolve_budget(cfg)

    splits = discover_splits(args.research_dir)
    if not splits:
        raise FileNotFoundError(f"No eval parquets under {args.research_dir}")
    curves = build_curves(splits)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_overlay(
        curves,
        metric="trusted_risk",
        title="Risk vs judge-call budget (cheap-classifier error in trusted set)",
        ylabel="trusted risk (cheap-classifier error rate)",
        budget=budget,
        out_path=args.output_dir / "risk_coverage_trusted_risk.png",
    )
    plot_overlay(
        curves,
        metric="adv_fn_trusted_risk",
        title="Adversarial false-negatives vs judge-call budget",
        ylabel="adversarial FN rate in trusted set",
        budget=budget,
        out_path=args.output_dir / "risk_coverage_adv_fn.png",
    )
    plot_small_multiples(
        curves,
        budget=budget,
        out_path=args.output_dir / "risk_coverage_by_split.png",
    )

    aurc_summary = {name: area_under_risk_coverage(curve) for name, curve in curves.items()}
    summary_path = args.output_dir / "aurc_summary.json"
    summary_path.write_text(json.dumps(aurc_summary, indent=2))

    print(f"Wrote figures + AURC summary to {args.output_dir}")
    for name, aurc in aurc_summary.items():
        print(f"  {name:18s} AURC={aurc:.4f}")


if __name__ == "__main__":
    main()
