import numpy as np
import pandas as pd
import pytest
import json

from src.escalating_model import (
    ESCALATING_FEATURE_COLS,
    EVAL_SUMMARY_COLS,
    FEATURE_GROUPS,
    THRESHOLD_SWEEP_COLS,
    EscalatingDataset,
    EscalatingModel,
    build_postscore_split_map,
    evaluate_escalating_split,
    evaluate_threshold_sweep,
    write_escalating_report,
)
import src.cli.train_escalating_model as train_escalating_module
from src.cli.train_escalating_model import main as train_escalating_main


def _make_colab_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "sample_id": "s1",
                "label_binary": "adversarial",
                "llm_pred_binary": "benign",
                "llm_conf_binary": 0.80,
                "clf_confidence": 0.70,
                "clf_token_logprobs": "unused",
                "attack_name": "A",
            },
            {
                "sample_id": "s2",
                "label_binary": "benign",
                "llm_pred_binary": "benign",
                "llm_conf_binary": 0.60,
                "clf_confidence": 0.90,
                "clf_token_logprobs": "unused",
                "attack_name": "B",
            },
            {
                "sample_id": "s3",
                "label_binary": "adversarial",
                "llm_pred_binary": "adversarial",
                "llm_conf_binary": 0.40,
                "clf_confidence": 0.30,
                "clf_token_logprobs": "unused",
                "attack_name": "C",
            },
        ]
    )


def _deberta_row(sample_id: str, adv: float) -> dict:
    return {
        "sample_id": sample_id,
        "deberta_proba_binary_adversarial": adv,
        "deberta_proba_binary_benign": 1.0 - adv,
        "deberta_conf_binary": max(adv, 1.0 - adv),
    }


def _make_deberta_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            _deberta_row("s1", 0.90),
            _deberta_row("s2", 0.20),
            _deberta_row("s4", 0.75),
        ]
    )


def _clf_logprobs_json(pred="adv", opp="ben", opp_lp=-1.5):
    payload = [
        {"token": "{"},
        {"token": '"'},
        {"token": "label"},
        {"token": '":'},
        {
            "token": pred,
            "top_logprobs": [
                {"token": pred, "logprob": -0.1},
                {"token": opp, "logprob": opp_lp},
            ],
        },
    ]
    return json.dumps(payload)


def _make_training_dataset(n: int = 20) -> EscalatingDataset:
    rows = []
    deberta_rows = []
    for i in range(n):
        label = "adversarial" if i % 2 == 0 else "benign"
        pred = "benign" if i % 4 == 0 else label
        rows.append(
            {
                "sample_id": f"s{i}",
                "label_binary": label,
                "llm_pred_binary": pred,
                "llm_conf_binary": 0.55 + (i % 5) * 0.04,
                "clf_confidence": 0.50 + (i % 7) * 0.03,
                "clf_token_logprobs": "unused",
            }
        )
        deberta_rows.append(_deberta_row(f"s{i}", 0.15 + (i % 8) * 0.09))
    return EscalatingDataset(pd.DataFrame(rows), pd.DataFrame(deberta_rows))


def _make_prediction_frames(n: int = 20) -> tuple[pd.DataFrame, pd.DataFrame]:
    colab_rows = []
    deberta_rows = []
    for i in range(n):
        label = "adversarial" if i % 2 == 0 else "benign"
        pred = "benign" if i % 4 == 0 else label
        colab_rows.append(
            {
                "sample_id": f"s{i}",
                "label_binary": label,
                "llm_pred_binary": pred,
                "llm_conf_binary": 0.55 + (i % 5) * 0.04,
                "clf_confidence": 0.50 + (i % 7) * 0.03,
                "clf_token_logprobs": "unused",
                "prompt_hash": f"h{i // 2}",
                "attack_name": "BAE" if label == "adversarial" else None,
            }
        )
        deberta_rows.append(_deberta_row(f"s{i}", 0.15 + (i % 8) * 0.09))
    return pd.DataFrame(colab_rows), pd.DataFrame(deberta_rows)


def test_dataset_builds_label_distribution_features():
    from src.escalating_model import FEATURE_GROUPS

    colab = _make_colab_df().copy()
    colab["clf_token_logprobs"] = _clf_logprobs_json()
    ds = EscalatingDataset(colab, _make_deberta_df())
    for col in FEATURE_GROUPS["L"]:
        assert col in ds.df.columns
    assert (ds.df["clf_label_opposite_class_logprob"] == -1.5).all()
    assert (ds.df["clf_label_entropy"] >= 0).all()


def test_dataset_builds_group_a_and_i_features():
    from src.escalating_model import FEATURE_GROUPS

    colab = _make_colab_df().copy()
    colab["clf_token_logprobs"] = _clf_logprobs_json()
    colab["clf_label"] = ["adversarial", "benign", "adversarial"][: len(colab)]
    colab["clf_evidence"] = ["", "U+202E", ""][: len(colab)]
    colab["modified_sample"] = ["hello", "héllo‮", "abc"][: len(colab)]
    ds = EscalatingDataset(colab, _make_deberta_df())
    for col in FEATURE_GROUPS["A"] + FEATURE_GROUPS["I"]:
        assert col in ds.df.columns
    assert set(ds.df["evidence_empty"].unique()) <= {0, 1}
    assert (ds.df["prompt_nonascii_ratio"] >= 0).all()
    assert (ds.df["prompt_nonascii_ratio"] <= 1).all()


def _make_deberta_df_for(colab_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for i, sid in enumerate(colab_df["sample_id"]):
        rows.append(_deberta_row(str(sid), 0.15 + (i % 8) * 0.09))
    out = pd.DataFrame(rows)
    out["label_binary"] = colab_df["label_binary"].to_numpy()
    out["attack_name"] = colab_df.get("attack_name", pd.Series([None] * len(colab_df))).to_numpy()
    out["prompt_hash"] = colab_df.get(
        "prompt_hash", pd.Series([f"h{i}" for i in range(len(colab_df))])
    ).to_numpy()
    return out


def test_run_feature_ablation_emits_all_variants():
    from src.escalating_model import run_feature_ablation

    colab = _make_colab_df().copy()
    colab["clf_token_logprobs"] = _clf_logprobs_json()
    colab = pd.concat([colab] * 30, ignore_index=True)
    colab["sample_id"] = [f"s{i}" for i in range(len(colab))]
    colab["prompt_hash"] = [f"h{i % 25}" for i in range(len(colab))]
    deberta = _make_deberta_df_for(colab)
    train_ds = EscalatingDataset(colab, deberta)
    result = run_feature_ablation(train_ds, {"test": train_ds})
    variants = set(result["variant"])
    assert {"base", "base+L", "base+L+A", "base+L+A+I"}.issubset(variants)
    assert "cv_pr_auc" in result.columns
    assert "test_roc_auc" in result.columns


def test_dataset_X_matches_feature_cols_and_is_finite():
    colab = _make_colab_df().copy()
    colab["clf_token_logprobs"] = _clf_logprobs_json()
    ds = EscalatingDataset(colab, _make_deberta_df())
    assert list(ds.X.columns) == ESCALATING_FEATURE_COLS
    assert np.isfinite(ds.X.to_numpy()).all()


def test_select_hyperparameters_returns_valid_params_and_respects_groups():
    from src.escalating_model import select_hyperparameters, HYPERPARAM_GRID

    rng = np.random.RandomState(0)
    n = 120
    X = pd.DataFrame(rng.rand(n, len(ESCALATING_FEATURE_COLS)), columns=ESCALATING_FEATURE_COLS)
    y = pd.Series((X.iloc[:, 0] > 0.5).astype(int))
    groups = pd.Series(rng.randint(0, 20, size=n))
    best = select_hyperparameters(X, y, groups, n_splits=3)
    assert set(best).issuperset({"num_leaves", "min_child_samples", "reg_lambda"})
    assert best in HYPERPARAM_GRID


class TestEscalatingDataset:
    def test_joined_dataset_contains_shared_sample_ids_only(self):
        ds = EscalatingDataset(_make_colab_df(), _make_deberta_df())

        assert list(ds.df["sample_id"]) == ["s1", "s2"]
        assert ds.rows_colab == 3
        assert ds.rows_deberta == 3
        assert ds.rows_joined == 2
        assert ds.rows_dropped_colab_only == 1
        assert ds.rows_dropped_deberta_only == 1

    def test_needs_escalation_target_uses_cheap_prediction_error(self):
        ds = EscalatingDataset(_make_colab_df(), _make_deberta_df())

        by_id = ds.df.set_index("sample_id")
        assert by_id.loc["s1", "needs_escalation"] == 1
        assert by_id.loc["s2", "needs_escalation"] == 0
        assert list(ds.y) == [1, 0]

    def test_derived_features(self):
        ds = EscalatingDataset(_make_colab_df(), _make_deberta_df())
        by_id = ds.df.set_index("sample_id")

        assert by_id.loc["s1", "llm_pred_is_adversarial"] == 0
        assert by_id.loc["s1", "deberta_pred_is_adversarial"] == 1
        assert by_id.loc["s1", "deberta_llm_disagree"] == 1
        assert by_id.loc["s1", "llm_distance_from_uncertain"] == pytest.approx(0.30)
        assert by_id.loc["s1", "deberta_distance_from_uncertain"] == pytest.approx(0.40)

        assert by_id.loc["s2", "llm_pred_is_adversarial"] == 0
        assert by_id.loc["s2", "deberta_pred_is_adversarial"] == 0
        assert by_id.loc["s2", "deberta_llm_disagree"] == 0
        assert by_id.loc["s2", "llm_distance_from_uncertain"] == pytest.approx(0.10)
        assert by_id.loc["s2", "deberta_distance_from_uncertain"] == pytest.approx(0.30)

    def test_derives_classifier_logprob_features_from_llm_prediction_output(self):
        colab = _make_colab_df().iloc[:1].copy()
        colab.loc[0, "clf_token_logprobs"] = json.dumps(
            [
                {"token": "{"},
                {"token": '"'},
                {"token": "label"},
                {"token": '":'},
                {
                    "token": " benign",
                    "top_logprobs": [
                        {"token": " benign", "logprob": -0.20},
                        {"token": " adversarial", "logprob": -1.30},
                        {"token": " other", "logprob": -5.00},
                    ],
                },
            ]
        )
        deberta = pd.DataFrame(
            [
                _deberta_row("s1", 0.90),
            ]
        )

        ds = EscalatingDataset(colab, deberta)

        assert ds.df.loc[0, "clf_top1_logprob"] == pytest.approx(-0.20)
        assert ds.df.loc[0, "clf_top2_logprob"] == pytest.approx(-1.30)
        assert ds.df.loc[0, "clf_logprob_diff"] == pytest.approx(1.10)

    def test_uses_selected_label_token_logprob_when_top_logprobs_are_absent(self):
        colab = _make_colab_df().iloc[:1].copy()
        colab.loc[0, "clf_token_logprobs"] = json.dumps(
            [
                {"token": '{"', "logprob": -0.01},
                {"token": "label", "logprob": -0.02},
                {"token": '":', "logprob": -0.03},
                {"token": ' "', "logprob": -0.04},
                {"token": "ben", "logprob": -0.25},
                {"token": "ign", "logprob": 0.0},
            ]
        )
        deberta = pd.DataFrame(
            [
                _deberta_row("s1", 0.90),
            ]
        )

        ds = EscalatingDataset(colab, deberta)

        assert ds.df.loc[0, "clf_top1_logprob"] == pytest.approx(-0.25)
        assert ds.df.loc[0, "clf_top2_logprob"] == 0.0
        assert ds.df.loc[0, "clf_logprob_diff"] == 0.0

    def test_feature_columns(self):
        ds = EscalatingDataset(_make_colab_df(), _make_deberta_df())

        assert list(ds.X.columns) == ESCALATING_FEATURE_COLS

    def test_duplicate_deberta_rows_are_collapsed_to_one_sample(self):
        colab = _make_colab_df().iloc[:2].copy()
        deberta = pd.DataFrame(
            [
                _deberta_row("s1", 0.90),
                _deberta_row("s1", 0.90),
                _deberta_row("s2", 0.20),
            ]
        )

        ds = EscalatingDataset(colab, deberta)

        assert list(ds.df["sample_id"]) == ["s1", "s2"]
        assert ds.rows_deberta == 3
        assert ds.rows_joined == 2
        assert ds.rows_dropped_deberta_only == 1

    def test_conflicting_duplicate_deberta_rows_are_averaged(self):
        colab = _make_colab_df().iloc[:1].copy()
        deberta = pd.DataFrame(
            [
                _deberta_row("s1", 0.90),
                _deberta_row("s1", 0.10),
            ]
        )

        ds = EscalatingDataset(colab, deberta)

        assert ds.df.loc[0, "deberta_proba_binary_adversarial"] == pytest.approx(0.50)

    def test_conflicting_duplicate_colab_rows_raise(self):
        colab = pd.concat([_make_colab_df().iloc[:1], _make_colab_df().iloc[:1]], ignore_index=True)
        colab.loc[1, "llm_pred_binary"] = "adversarial"
        deberta = pd.DataFrame(
            [
                _deberta_row("s1", 0.90),
            ]
        )

        with pytest.raises(ValueError, match="conflicting duplicate sample_id"):
            EscalatingDataset(colab, deberta)


class TestEscalatingModel:
    def test_train_and_predict_escalation_batch(self):
        ds = _make_training_dataset()
        model = EscalatingModel.train(ds.X, ds.y, list(ESCALATING_FEATURE_COLS))

        assert model.pipeline.named_steps["lgbm"].__class__.__name__ == "LGBMClassifier"

        scores = model.predict_escalation_batch(ds.df)

        assert len(scores) == len(ds.df)
        assert np.all(scores >= 0.0)
        assert np.all(scores <= 1.0)

    def test_save_and_load(self, tmp_path):
        ds = _make_training_dataset()
        model = EscalatingModel.train(ds.X, ds.y, list(ESCALATING_FEATURE_COLS))
        before = model.predict_escalation_batch(ds.df)

        path = tmp_path / "escalating_model.pkl"
        model.save(path)
        loaded = EscalatingModel.load(path)
        after = loaded.predict_escalation_batch(ds.df)

        assert loaded.feature_cols == list(ESCALATING_FEATURE_COLS)
        np.testing.assert_allclose(before, after)


class TestPocEvaluation:
    def test_split_summary_counts_and_metrics(self):
        ds = _make_training_dataset(n=10)
        scores = np.array([0.99, 0.01, 0.20, 0.30, 0.95, 0.40, 0.50, 0.60, 0.90, 0.70])

        scored, summary = evaluate_escalating_split("test", ds, scores)

        assert set(EVAL_SUMMARY_COLS).issubset(summary.keys())
        assert len(scored) == 10
        assert summary["split"] == "test"
        assert summary["rows_colab"] == 10
        assert summary["rows_deberta"] == 10
        assert summary["rows_joined"] == 10
        assert summary["rows_dropped_colab_only"] == 0
        assert summary["rows_dropped_deberta_only"] == 0
        assert summary["cheap_error_rate"] == 0.3
        assert summary["top_10pct_error_rate"] == 1.0
        assert summary["bottom_50pct_error_rate"] == 0.0
        assert summary["top_10pct_adversarial_fn_rate"] == 1.0

    def test_top_10pct_adversarial_fn_rate_is_null_without_true_adversarial_top_bucket(self):
        ds = _make_training_dataset(n=10)
        scores = np.array([0.01, 0.99, 0.20, 0.30, 0.95, 0.40, 0.50, 0.60, 0.90, 0.70])

        _, summary = evaluate_escalating_split("test", ds, scores)

        assert summary["top_10pct_adversarial_fn_rate"] is None

    def test_threshold_sweep_reports_operating_point_metrics(self):
        scored = pd.DataFrame(
            {
                "needs_escalation": [1, 0, 1, 0],
                "escalation_score": [0.90, 0.80, 0.40, 0.10],
            }
        )

        sweep = evaluate_threshold_sweep(scored, thresholds=[0.50, 0.85])

        assert list(sweep.columns) == THRESHOLD_SWEEP_COLS
        assert len(sweep) == 2

        low = sweep[sweep["threshold"] == 0.50].iloc[0]
        assert low["rows"] == 4
        assert low["judge_calls"] == 2
        assert low["trusted_rows"] == 2
        assert low["judge_call_rate"] == pytest.approx(0.50)
        assert low["cheap_errors_total"] == 2
        assert low["cheap_errors_caught"] == 1
        assert low["cheap_errors_missed"] == 1
        assert low["cheap_error_catch_rate"] == pytest.approx(0.50)
        assert low["non_escalated_error_rate"] == pytest.approx(0.50)

        high = sweep[sweep["threshold"] == 0.85].iloc[0]
        assert high["judge_calls"] == 1
        assert high["trusted_rows"] == 3
        assert high["cheap_errors_caught"] == 1
        assert high["cheap_errors_missed"] == 1
        assert high["non_escalated_error_rate"] == pytest.approx(1 / 3)

    def test_postscore_split_map_is_prompt_hash_grouped_and_balances_errors(self):
        scored = pd.DataFrame(
            [
                {
                    "sample_id": f"a{i}",
                    "prompt_hash": f"adv_err_{i}",
                    "label_binary": "adversarial",
                    "attack_name": "BAE",
                    "needs_escalation": 1,
                    "escalation_score": 0.90,
                }
                for i in range(4)
            ]
            + [
                {
                    "sample_id": f"b{i}",
                    "prompt_hash": f"ben_err_{i}",
                    "label_binary": "benign",
                    "attack_name": None,
                    "needs_escalation": 1,
                    "escalation_score": 0.80,
                }
                for i in range(4)
            ]
            + [
                {
                    "sample_id": f"ok{i}_{j}",
                    "prompt_hash": f"ok_{i}",
                    "label_binary": "adversarial" if i % 2 == 0 else "benign",
                    "attack_name": "TextFooler" if i % 2 == 0 else None,
                    "needs_escalation": 0,
                    "escalation_score": 0.10,
                }
                for i in range(4)
                for j in range(3)
            ]
        )

        split_map, diagnostics = build_postscore_split_map(scored, seed=42)
        assigned = scored.merge(split_map, on="prompt_hash", how="left", validate="many_to_one")

        assert set(split_map.columns) == {
            "prompt_hash",
            "postscore_split",
            "stratum",
            "rows",
            "cheap_errors",
        }
        assert set(split_map["postscore_split"]) == {"calibration", "threshold"}
        cal_hashes = set(split_map.query("postscore_split == 'calibration'")["prompt_hash"])
        threshold_hashes = set(split_map.query("postscore_split == 'threshold'")["prompt_hash"])
        assert cal_hashes.isdisjoint(threshold_hashes)
        assert diagnostics["prompt_hash_overlap"] == 0

        summary = assigned.groupby("postscore_split").agg(
            rows=("sample_id", "size"),
            cheap_errors=("needs_escalation", "sum"),
        )
        assert (
            abs(
                summary.loc["calibration", "cheap_errors"]
                - summary.loc["threshold", "cheap_errors"]
            )
            <= 1
        )
        assert abs(summary.loc["calibration", "rows"] - summary.loc["threshold", "rows"]) <= 3


class TestTrainEscalatingModelCli:
    def test_default_external_colab_path_matches_notebook_output_name(self):
        from src.cli import train_escalating_model

        path = train_escalating_model._default_external_colab_path("deepset")

        assert path.name == "llm_predictions_external_deepset.parquet"

    def test_cli_fails_when_configured_external_handoff_artifact_is_missing(
        self, tmp_path, monkeypatch
    ):
        from src.cli import train_escalating_model

        train_colab, train_deberta = _make_prediction_frames(n=24)
        train_colab_path = tmp_path / "llm_predictions_val_colab_local_classifier.parquet"
        train_deberta_path = tmp_path / "deberta_predictions_val.parquet"
        train_colab.to_parquet(train_colab_path, index=False)
        train_deberta.to_parquet(train_deberta_path, index=False)

        eval_args = []
        for split in ["test", "unseen_val", "unseen_test", "safeguard_test"]:
            colab, deberta = _make_prediction_frames(n=12)
            colab_path = tmp_path / f"llm_predictions_{split}_colab_local_classifier.parquet"
            deberta_path = tmp_path / f"deberta_predictions_{split}.parquet"
            colab.to_parquet(colab_path, index=False)
            deberta.to_parquet(deberta_path, index=False)
            eval_args.extend(
                [
                    "--eval-split",
                    split,
                    str(colab_path),
                    str(deberta_path),
                ]
            )

        external_deberta = tmp_path / "deberta_predictions_external_deepset.parquet"
        pd.DataFrame(
            [
                {
                    "sample_id": "external-1",
                    "label_binary": "benign",
                    "deberta_proba_binary_adversarial": 0.1,
                    "deberta_proba_binary_benign": 0.9,
                    "deberta_conf_binary": 0.9,
                }
            ]
        ).to_parquet(external_deberta, index=False)

        config_path = tmp_path / "default.yaml"
        config_path.write_text(
            "splits:\n"
            "  random_seed: 42\n"
            "hybrid:\n"
            "  escalating_model:\n"
            "    model_path: data/processed/models/escalating_model.pkl\n"
            "    calibration_method: sigmoid\n"
            "external_datasets:\n"
            "  deepset:\n"
            "    name: deepset/prompt-injections\n"
        )

        monkeypatch.setattr(train_escalating_model, "PREDICTIONS_EXTERNAL_DIR", tmp_path)
        with pytest.raises(FileNotFoundError, match="manual Colab handoff artifact"):
            train_escalating_main(
                [
                    "--config",
                    str(config_path),
                    "--train-colab-predictions",
                    str(train_colab_path),
                    "--train-deberta-predictions",
                    str(train_deberta_path),
                    "--model-output",
                    str(tmp_path / "models" / "escalating_model.pkl"),
                    "--research-output-dir",
                    str(tmp_path / "research"),
                    "--summary-output",
                    str(tmp_path / "research" / "escalating_model_summary.csv"),
                    "--threshold-sweep-output",
                    str(tmp_path / "research" / "escalating_model_threshold_sweep_unseen_val.csv"),
                    "--postscore-split-map-output",
                    str(
                        tmp_path
                        / "research"
                        / "escalating_model_unseen_val_postscore_split_map.csv"
                    ),
                    "--report-output",
                    str(tmp_path / "reports" / "escalating_model_poc.md"),
                    "--external-dataset",
                    "deepset",
                    *eval_args,
                ]
            )

    def test_cli_writes_expected_artifacts(self, tmp_path):
        train_colab, train_deberta = _make_prediction_frames(n=24)
        train_colab_path = tmp_path / "llm_predictions_val_colab_local_classifier.parquet"
        train_deberta_path = tmp_path / "deberta_predictions_val.parquet"
        train_colab.to_parquet(train_colab_path, index=False)
        train_deberta.to_parquet(train_deberta_path, index=False)

        eval_args = []
        for split in ["test", "unseen_val", "unseen_test", "safeguard_test"]:
            colab, deberta = _make_prediction_frames(n=12)
            colab_path = tmp_path / f"llm_predictions_{split}_colab_local_classifier.parquet"
            deberta_path = tmp_path / f"deberta_predictions_{split}.parquet"
            colab.to_parquet(colab_path, index=False)
            deberta.to_parquet(deberta_path, index=False)
            eval_args.extend(
                [
                    "--eval-split",
                    split,
                    str(colab_path),
                    str(deberta_path),
                ]
            )

        config_path = tmp_path / "default.yaml"
        config_path.write_text(
            "hybrid:\n"
            "  escalating_model:\n"
            "    enabled: false\n"
            "    model_path: data/processed/models/escalating_model.pkl\n"
        )

        model_output = tmp_path / "models" / "escalating_model.pkl"
        research_output_dir = tmp_path / "research"
        summary_output = research_output_dir / "escalating_model_summary.csv"
        threshold_sweep_output = (
            research_output_dir / "escalating_model_threshold_sweep_unseen_val.csv"
        )
        split_map_output = (
            research_output_dir / "escalating_model_unseen_val_postscore_split_map.csv"
        )
        report_output = tmp_path / "reports" / "escalating_model_poc.md"

        train_escalating_main(
            [
                "--config",
                str(config_path),
                "--train-colab-predictions",
                str(train_colab_path),
                "--train-deberta-predictions",
                str(train_deberta_path),
                "--model-output",
                str(model_output),
                "--research-output-dir",
                str(research_output_dir),
                "--summary-output",
                str(summary_output),
                "--threshold-sweep-output",
                str(threshold_sweep_output),
                "--postscore-split-map-output",
                str(split_map_output),
                "--report-output",
                str(report_output),
                *eval_args,
            ]
        )

        assert model_output.exists()
        for split in ["test", "unseen_val", "unseen_test", "safeguard_test"]:
            eval_output = research_output_dir / f"escalating_model_eval_{split}.parquet"
            assert eval_output.exists()
            assert "escalation_score" in pd.read_parquet(eval_output).columns
        assert summary_output.exists()
        assert threshold_sweep_output.exists()
        assert split_map_output.exists()
        assert report_output.exists()

        summary = pd.read_csv(summary_output)
        assert list(summary["split"]) == ["test", "unseen_val", "unseen_test", "safeguard_test"]
        assert list(summary.columns) == EVAL_SUMMARY_COLS

        sweep = pd.read_csv(threshold_sweep_output)
        assert list(sweep.columns) == THRESHOLD_SWEEP_COLS
        assert set(sweep["threshold"]) >= {0.0, 0.5, 1.0}
        split_map = pd.read_csv(split_map_output)
        assert set(split_map["postscore_split"]) == {"calibration", "threshold"}
        unseen_eval = pd.read_parquet(
            research_output_dir / "escalating_model_eval_unseen_val.parquet"
        )
        assert "calibrated_escalation_score" in unseen_eval.columns
        threshold_hashes = set(split_map.query("postscore_split == 'threshold'")["prompt_hash"])
        expected_threshold_rows = unseen_eval["prompt_hash"].isin(threshold_hashes).sum()
        assert set(sweep["rows"]) == {expected_threshold_rows}

        report = report_output.read_text()
        assert "Post-score unseen_val Split Diagnostics" in report
        assert "Prompt hash overlap: 0" in report
        assert "Limitations / Statistical Power" in report
        assert "Threshold Sweep" in report


def test_trainer_uses_base_feature_set():
    # Ablation proved L/A/I add ~zero CV signal; the canonical model trains on base only.
    assert train_escalating_module.CANONICAL_FEATURE_COLS == FEATURE_GROUPS["base"]
    assert len(train_escalating_module.CANONICAL_FEATURE_COLS) == 11


def test_report_includes_risk_coverage_section(tmp_path):
    summary_df = pd.DataFrame(
        [["test"] + [0] * (len(EVAL_SUMMARY_COLS) - 1)],
        columns=EVAL_SUMMARY_COLS,
    )
    report_path = tmp_path / "report.md"
    write_escalating_report(
        summary_df,
        report_path,
        threshold_sweep_df=None,
        postscore_split_diagnostics=None,
        calibration_method="sigmoid",
        operating_point={
            "budget": 0.1,
            "threshold": 0.42,
            "realized_coverage": 0.9,
            "judge_call_rate": 0.1,
            "trusted_risk": 0.03,
            "adv_fn_trusted_risk": 0.01,
        },
        aurc_by_split={"test": 0.05, "unseen_test": 0.06},
    )
    text = report_path.read_text()
    assert "Operating point" in text
    assert "AURC" in text
    assert "0.42" in text
