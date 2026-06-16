import json

import pandas as pd

from src.cli.plot_escalating_curves import build_curves, discover_splits, main


def _write_eval(path, n_adv_err=2):
    # A tiny scored frame: high-score rows are the cheap-classifier errors.
    df = pd.DataFrame(
        {
            "calibrated_escalation_score": [0.95, 0.8, 0.6, 0.4, 0.1],
            "needs_escalation": [1, 1, 0, 0, 0],
            "label_binary": ["adversarial", "adversarial", "benign", "benign", "benign"],
            "llm_pred_binary": ["benign", "benign", "benign", "benign", "benign"],
        }
    )
    df.to_parquet(path)


def test_discover_splits_orders_known_first(tmp_path):
    _write_eval(tmp_path / "escalating_model_eval_external_deepset.parquet")
    _write_eval(tmp_path / "escalating_model_eval_test.parquet")
    splits = discover_splits(tmp_path)
    # test appears before external_deepset per SPLIT_LABELS ordering.
    assert list(splits) == ["test", "external_deepset"]


def test_build_curves_returns_curve_per_split(tmp_path):
    _write_eval(tmp_path / "escalating_model_eval_test.parquet")
    splits = discover_splits(tmp_path)
    curves = build_curves(splits)
    assert set(curves) == {"test"}
    assert {"judge_call_rate", "trusted_risk", "adv_fn_trusted_risk"} <= set(curves["test"].columns)


def test_main_writes_figures_and_summary(tmp_path):
    research = tmp_path / "research"
    research.mkdir()
    out = tmp_path / "figs"
    _write_eval(research / "escalating_model_eval_test.parquet")
    main(["--research-dir", str(research), "--output-dir", str(out)])
    assert (out / "risk_coverage_trusted_risk.png").exists()
    assert (out / "risk_coverage_adv_fn.png").exists()
    assert (out / "risk_coverage_by_split.png").exists()
    summary = json.loads((out / "aurc_summary.json").read_text())
    assert "test" in summary
