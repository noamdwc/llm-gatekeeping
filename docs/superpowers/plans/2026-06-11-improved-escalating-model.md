# Improved Escalating Model Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Improve the ranking quality of the escalating model's `P(cheap path is wrong)` score using richer features extracted from already-captured handoff data plus light LightGBM tuning, then re-freeze the judge threshold so the cost/error Pareto frontier moves outward.

**Architecture:** Add label-token-distribution features (entropy, opposite-class logprob) in `logprob_margin.py`; add cross-model-agreement and input-derived features in `EscalatingDataset`; group all features so an ablation harness can toggle them; tune LightGBM via `prompt_hash`-grouped cross-fit on the val train split. The canonical DVC trainer trains only the final config; ablation is a separate research artifact.

**Tech Stack:** Python 3.14, pandas, scikit-learn 1.8 (`GroupKFold`, `average_precision_score`), LightGBM, pytest. Python interpreter: `/Users/noamc/miniconda3/envs/llm_gate/bin/python`.

---

## File Structure

- `src/logprob_margin.py` — add `LabelDistFeatures` dataclass + `extract_label_distribution_features()` (label-token entropy and opposite-class logprob). Pure extraction, no model deps.
- `src/escalating_model.py` — feature-group constants, extend `_extract_clf_logprob_features`, build Group A/I columns in `EscalatingDataset`, extend required column lists + DeBERTa merge, tuned `EscalatingModel.train`, add `select_hyperparameters()`.
- `src/cli/ablate_escalating_model.py` — NEW. Cross-fit + per-split ablation harness; writes CSV + markdown.
- `src/cli/train_escalating_model.py` — train the final chosen config (uses tuned `train`).
- `dvc.yaml` — NEW optional `ablate_escalating_model` research stage; update `train_escalating_model` deps.
- `configs/default.yaml` — re-frozen `judge_threshold` + tuning notes.
- `tests/test_logprob_margin.py`, `tests/test_escalating_model.py` — unit tests.

Run all tests with: `/Users/noamc/miniconda3/envs/llm_gate/bin/python -m pytest`

---

## Task 1: Label-token distribution extractor

**Files:**
- Modify: `src/logprob_margin.py`
- Test: `tests/test_logprob_margin.py`

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_logprob_margin.py`:

```python
from src.logprob_margin import extract_label_distribution_features


def _clf_tokens_with_top(top_logprobs):
    return [{"token": "{"}, {"token": '"'}, {"token": "label"}, {"token": '":'},
            {"token": "adv", "top_logprobs": top_logprobs}]


def test_label_distribution_opposite_class_logprob_present():
    tokens = _clf_tokens_with_top([
        {"token": "adv", "logprob": -0.2},
        {"token": "ben", "logprob": -1.6},
    ])
    feats = extract_label_distribution_features(tokens, mode="clf")
    assert feats.opposite_class_logprob == -1.6
    assert feats.entropy is not None and feats.entropy > 0


def test_label_distribution_opposite_class_absent_uses_floor():
    tokens = _clf_tokens_with_top([
        {"token": "adv", "logprob": -0.01},
        {"token": "advers", "logprob": -5.0},
    ])
    feats = extract_label_distribution_features(tokens, mode="clf")
    assert feats.opposite_class_logprob == -20.0


def test_label_distribution_missing_token_strings_returns_none_opposite():
    tokens = _clf_tokens_with_top([
        {"token": "", "logprob": -0.1},
        {"token": "", "logprob": -1.3},
    ])
    feats = extract_label_distribution_features(tokens, mode="clf")
    assert feats.opposite_class_logprob is None
    assert feats.entropy is not None


def test_label_distribution_empty_payload_returns_defaults():
    feats = extract_label_distribution_features(None, mode="clf")
    assert feats.entropy is None
    assert feats.opposite_class_logprob is None
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `/Users/noamc/miniconda3/envs/llm_gate/bin/python -m pytest tests/test_logprob_margin.py -k label_distribution -v`
Expected: FAIL with `ImportError: cannot import name 'extract_label_distribution_features'`

- [ ] **Step 3: Implement the extractor**

In `src/logprob_margin.py`, add near the top (after existing imports; `math` is already imported):

```python
_CLASS_PREFIXES = {"adversarial": "adv", "benign": "ben"}
_OPPOSITE_LOGPROB_FLOOR = -20.0


@dataclass
class LabelDistFeatures:
    """Label-token distribution features for one classifier output."""

    entropy: float | None = None
    opposite_class_logprob: float | None = None


def _normalize_token(tok: Any) -> str:
    if not isinstance(tok, str):
        return ""
    return tok.strip().strip('"').strip().lower()


def _classify_token(tok: Any) -> str | None:
    norm = _normalize_token(tok)
    for cls, prefix in _CLASS_PREFIXES.items():
        if norm.startswith(prefix):
            return cls
    return None


def extract_label_distribution_features(
    token_logprobs: list[dict] | None,
    mode: str = "clf",
) -> LabelDistFeatures:
    """Entropy over the label-token top-k and the opposite-class logprob.

    Only the label-value token carries the binary decision uncertainty, so we
    stay at that position rather than aggregating the whole sequence.
    """
    label_idx = find_label_start_position(token_logprobs, mode=mode)
    if label_idx is None or token_logprobs is None or label_idx >= len(token_logprobs):
        return LabelDistFeatures()
    payload = token_logprobs[label_idx] or {}
    items = payload.get("top_logprobs") or []
    logprobs = [
        float(it["logprob"])
        for it in items
        if isinstance(it, dict) and isinstance(it.get("logprob"), (int, float))
    ]
    if not logprobs:
        return LabelDistFeatures()

    probs = [math.exp(lp) for lp in logprobs]
    total = sum(probs)
    entropy = None
    if total > 0:
        norm = [p / total for p in probs]
        entropy = -sum(p * math.log(p) for p in norm if p > 0)

    predicted_cls = None
    for it in items:
        if isinstance(it, dict):
            predicted_cls = _classify_token(it.get("token"))
            if predicted_cls:
                break

    opposite_logprob = None
    if predicted_cls is not None:
        opposite_cls = "benign" if predicted_cls == "adversarial" else "adversarial"
        for it in items:
            if isinstance(it, dict) and _classify_token(it.get("token")) == opposite_cls:
                lp = it.get("logprob")
                if isinstance(lp, (int, float)):
                    opposite_logprob = float(lp)
                    break
        if opposite_logprob is None:
            opposite_logprob = _OPPOSITE_LOGPROB_FLOOR

    return LabelDistFeatures(entropy=entropy, opposite_class_logprob=opposite_logprob)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `/Users/noamc/miniconda3/envs/llm_gate/bin/python -m pytest tests/test_logprob_margin.py -k label_distribution -v`
Expected: PASS (4 tests)

- [ ] **Step 5: Commit**

```bash
git add src/logprob_margin.py tests/test_logprob_margin.py
git commit -m "feat: add label-token distribution extractor (entropy + opposite-class logprob)"
```

---

## Task 2: Feature-group constants + Group L wiring

**Files:**
- Modify: `src/escalating_model.py`
- Test: `tests/test_escalating_model.py`

- [ ] **Step 1: Write the failing test**

Add to `tests/test_escalating_model.py`. First add a helper that builds a realistic label-token payload (place near the existing `_make_colab_df`):

```python
def _clf_logprobs_json(pred="adv", opp="ben", opp_lp=-1.5):
    payload = [
        {"token": "{"}, {"token": '"'}, {"token": "label"}, {"token": '":'},
        {"token": pred, "top_logprobs": [
            {"token": pred, "logprob": -0.1},
            {"token": opp, "logprob": opp_lp},
        ]},
    ]
    return json.dumps(payload)


def test_dataset_builds_label_distribution_features():
    from src.escalating_model import FEATURE_GROUPS
    colab = _make_colab_df().copy()
    colab["clf_token_logprobs"] = _clf_logprobs_json()
    ds = EscalatingDataset(colab, _make_deberta_df())
    for col in FEATURE_GROUPS["L"]:
        assert col in ds.df.columns
    assert (ds.df["clf_label_opposite_class_logprob"] == -1.5).all()
    assert (ds.df["clf_label_entropy"] >= 0).all()
```

> Note: if `_make_deberta_df` does not yet exist in this test file, add it mirroring `_make_colab_df` with columns `sample_id`, `deberta_proba_binary_adversarial`, `deberta_proba_binary_benign`, `deberta_conf_binary`, `label_binary`, `attack_name`, `prompt_hash` for the same `sample_id`s. (Group A in Task 3 needs the extra DeBERTa columns; add them now to avoid rework.)

- [ ] **Step 2: Run test to verify it fails**

Run: `/Users/noamc/miniconda3/envs/llm_gate/bin/python -m pytest tests/test_escalating_model.py -k label_distribution_features -v`
Expected: FAIL with `ImportError: cannot import name 'FEATURE_GROUPS'`

- [ ] **Step 3: Implement Group L wiring**

In `src/escalating_model.py`:

1. Extend the import from `src.logprob_margin`:

```python
from src.logprob_margin import (
    extract_label_distribution_features,
    extract_margin_features,
    find_label_start_position,
    safe_json_loads,
)
```

2. Replace the `ESCALATING_FEATURE_COLS` definition with grouped constants:

```python
_BASE_FEATURE_COLS = [
    "llm_conf_binary",
    "clf_confidence",
    "deberta_proba_binary_adversarial",
    "llm_pred_is_adversarial",
    "deberta_pred_is_adversarial",
    "deberta_llm_disagree",
    "llm_distance_from_uncertain",
    "deberta_distance_from_uncertain",
    "clf_top1_logprob",
    "clf_top2_logprob",
    "clf_logprob_diff",
]

FEATURE_GROUPS = {
    "base": _BASE_FEATURE_COLS,
    "L": ["clf_label_entropy", "clf_label_opposite_class_logprob"],
    "A": [
        "clf_llm_label_disagree",
        "evidence_empty",
        "evidence_len",
        "deberta_conf_binary",
        "deberta_proba_binary_benign",
    ],
    "I": ["prompt_len", "prompt_nonascii_ratio"],
}

ESCALATING_FEATURE_COLS = (
    FEATURE_GROUPS["base"] + FEATURE_GROUPS["L"] + FEATURE_GROUPS["A"] + FEATURE_GROUPS["I"]
)
```

3. Extend `_extract_clf_logprob_features` to also return the Group L features. Replace its final `return pd.Series({...})` block with:

```python
    token_logprobs = safe_json_loads(value)
    dist = extract_label_distribution_features(token_logprobs, mode="clf")
    return pd.Series(
        {
            "clf_top1_logprob": top1,
            "clf_top2_logprob": top2,
            "clf_logprob_diff": diff,
            "clf_label_entropy": dist.entropy if dist.entropy is not None else 0.0,
            "clf_label_opposite_class_logprob": (
                dist.opposite_class_logprob
                if dist.opposite_class_logprob is not None
                else 0.0
            ),
        }
    )
```

> Note: `token_logprobs = safe_json_loads(value)` is already computed at the top of `_extract_clf_logprob_features`; reuse that variable rather than parsing twice.

- [ ] **Step 4: Run test to verify it passes**

Run: `/Users/noamc/miniconda3/envs/llm_gate/bin/python -m pytest tests/test_escalating_model.py -k label_distribution_features -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/escalating_model.py tests/test_escalating_model.py
git commit -m "feat: group escalating features and wire label-token distribution (Group L)"
```

---

## Task 3: Group A (cross-model agreement) + Group I (input-derived) features

**Files:**
- Modify: `src/escalating_model.py`
- Test: `tests/test_escalating_model.py`

- [ ] **Step 1: Write the failing test**

Add to `tests/test_escalating_model.py`:

```python
def test_dataset_builds_group_a_and_i_features():
    from src.escalating_model import FEATURE_GROUPS
    colab = _make_colab_df().copy()
    colab["clf_token_logprobs"] = _clf_logprobs_json()
    colab["clf_label"] = ["adversarial", "benign", "adversarial", "benign"][: len(colab)]
    colab["clf_evidence"] = ["", "U+202E", "", "x"][: len(colab)]
    colab["modified_sample"] = ["hello", "héllo‮", "abc", "déjà"][: len(colab)]
    ds = EscalatingDataset(colab, _make_deberta_df())
    for col in FEATURE_GROUPS["A"] + FEATURE_GROUPS["I"]:
        assert col in ds.df.columns
    assert set(ds.df["evidence_empty"].unique()) <= {0, 1}
    assert (ds.df["prompt_nonascii_ratio"] >= 0).all()
    assert (ds.df["prompt_nonascii_ratio"] <= 1).all()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `/Users/noamc/miniconda3/envs/llm_gate/bin/python -m pytest tests/test_escalating_model.py -k group_a_and_i -v`
Expected: FAIL with `KeyError`/`AssertionError` (columns missing)

- [ ] **Step 3: Implement Group A and I**

In `src/escalating_model.py`:

1. Extend `REQUIRED_DEBERTA_COLS` so the extra DeBERTa columns are merged:

```python
REQUIRED_DEBERTA_COLS = [
    "sample_id",
    "deberta_proba_binary_adversarial",
    "deberta_proba_binary_benign",
    "deberta_conf_binary",
]
```

2. Add a module-level helper for safe optional columns:

```python
def _col_or_default(df: pd.DataFrame, name: str, default) -> pd.Series:
    if name in df.columns:
        return df[name]
    return pd.Series([default] * len(df), index=df.index)


def _nonascii_ratio(text: object) -> float:
    s = "" if text is None else str(text)
    if not s:
        return 0.0
    non_ascii = sum(1 for ch in s if ord(ch) > 127)
    return non_ascii / len(s)
```

3. In `EscalatingDataset.__init__`, after the existing `logprob_features` concat and before `self._df = joined.reset_index(...)`, add:

```python
        clf_label = _col_or_default(joined, "clf_label", "").astype(str)
        llm_pred = joined["llm_pred_binary"].astype(str)
        joined["clf_llm_label_disagree"] = (clf_label != llm_pred).astype(int)
        # clf_label absent -> treat as agreement (no signal)
        joined.loc[clf_label == "", "clf_llm_label_disagree"] = 0

        evidence = _col_or_default(joined, "clf_evidence", "").fillna("").astype(str)
        joined["evidence_empty"] = (evidence.str.len() == 0).astype(int)
        joined["evidence_len"] = evidence.str.len().astype(float)

        joined["deberta_conf_binary"] = _col_or_default(
            joined, "deberta_conf_binary", 0.0
        ).astype(float)
        joined["deberta_proba_binary_benign"] = _col_or_default(
            joined, "deberta_proba_binary_benign", 0.0
        ).astype(float)

        modified = _col_or_default(joined, "modified_sample", "").fillna("").astype(str)
        joined["prompt_len"] = modified.str.len().astype(float)
        joined["prompt_nonascii_ratio"] = modified.apply(_nonascii_ratio).astype(float)
```

> Note: `deberta_proba_binary_benign` / `deberta_conf_binary` arrive via the DeBERTa merge (now in `REQUIRED_DEBERTA_COLS`); `_col_or_default` is a defensive fallback only.

- [ ] **Step 4: Run test to verify it passes**

Run: `/Users/noamc/miniconda3/envs/llm_gate/bin/python -m pytest tests/test_escalating_model.py -k group_a_and_i -v`
Expected: PASS

- [ ] **Step 5: Run the full escalating test file (catch fixture drift)**

Run: `/Users/noamc/miniconda3/envs/llm_gate/bin/python -m pytest tests/test_escalating_model.py -v`
Expected: PASS. If existing fixtures fail because the DeBERTa fixture lacks the new required columns, add `deberta_proba_binary_benign` and `deberta_conf_binary` to those fixtures (values in [0,1]).

- [ ] **Step 6: Commit**

```bash
git add src/escalating_model.py tests/test_escalating_model.py
git commit -m "feat: add cross-model-agreement (A) and input-derived (I) escalating features"
```

---

## Task 4: Grouped cross-fit hyperparameter tuning

**Files:**
- Modify: `src/escalating_model.py`
- Test: `tests/test_escalating_model.py`

- [ ] **Step 1: Write the failing test**

Add to `tests/test_escalating_model.py`:

```python
def test_select_hyperparameters_returns_valid_params_and_respects_groups():
    from src.escalating_model import select_hyperparameters, HYPERPARAM_GRID
    rng = np.random.RandomState(0)
    n = 120
    X = pd.DataFrame(rng.rand(n, len(ESCALATING_FEATURE_COLS)), columns=ESCALATING_FEATURE_COLS)
    # signal: first column drives the label
    y = pd.Series((X.iloc[:, 0] > 0.5).astype(int))
    groups = pd.Series(rng.randint(0, 20, size=n))  # 20 prompt_hash groups
    best = select_hyperparameters(X, y, groups, n_splits=3)
    assert set(best).issuperset({"num_leaves", "min_child_samples", "reg_lambda"})
    assert best in HYPERPARAM_GRID
```

- [ ] **Step 2: Run test to verify it fails**

Run: `/Users/noamc/miniconda3/envs/llm_gate/bin/python -m pytest tests/test_escalating_model.py -k select_hyperparameters -v`
Expected: FAIL with `ImportError: cannot import name 'select_hyperparameters'`

- [ ] **Step 3: Implement tuning**

In `src/escalating_model.py`, add imports at the top with the other sklearn imports:

```python
from itertools import product

from sklearn.model_selection import GroupKFold
```

Then add the grid, scorer, and selection function (place above `class EscalatingModel`):

```python
def _build_hyperparam_grid() -> list[dict]:
    grid = []
    for num_leaves, min_child_samples, reg_lambda in product(
        [15, 31], [20, 50, 100], [0, 1]
    ):
        grid.append(
            {
                "num_leaves": num_leaves,
                "min_child_samples": min_child_samples,
                "reg_lambda": reg_lambda,
                "n_estimators": 300,
            }
        )
    return grid


HYPERPARAM_GRID = _build_hyperparam_grid()


def _make_lgbm(params: dict) -> LGBMClassifier:
    return LGBMClassifier(random_state=42, verbosity=-1, **params)


def select_hyperparameters(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    n_splits: int = 5,
) -> dict:
    """Pick params by GroupKFold-mean PR-AUC; groups are prompt_hash codes."""
    X = X.astype(float).fillna(0.0)
    y = np.asarray(y).astype(int)
    groups = np.asarray(groups)
    n_groups = len(np.unique(groups))
    splits = min(n_splits, n_groups)
    if splits < 2:
        return HYPERPARAM_GRID[0]
    gkf = GroupKFold(n_splits=splits)
    best_params = HYPERPARAM_GRID[0]
    best_score = -1.0
    for params in HYPERPARAM_GRID:
        scores = []
        for train_idx, val_idx in gkf.split(X, y, groups):
            if len(np.unique(y[train_idx])) < 2 or int(y[val_idx].sum()) == 0:
                continue
            model = _make_lgbm(params)
            model.fit(X.iloc[train_idx], y[train_idx])
            proba = model.predict_proba(X.iloc[val_idx])[:, 1]
            scores.append(average_precision_score(y[val_idx], proba))
        mean_score = float(np.mean(scores)) if scores else -1.0
        if mean_score > best_score:
            best_score = mean_score
            best_params = params
    return best_params
```

Update `EscalatingModel.train` to accept and use params:

```python
    @staticmethod
    def train(
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        feature_cols: list[str] | None = None,
        params: dict | None = None,
    ) -> "EscalatingModel":
        params = params or {}
        pipeline = Pipeline(
            [
                ("lgbm", _make_lgbm(params)),
            ]
        )
        pipeline.fit(X, y)
        return EscalatingModel(pipeline=pipeline, feature_cols=feature_cols)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `/Users/noamc/miniconda3/envs/llm_gate/bin/python -m pytest tests/test_escalating_model.py -k select_hyperparameters -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/escalating_model.py tests/test_escalating_model.py
git commit -m "feat: add prompt_hash-grouped cross-fit hyperparameter selection"
```

---

## Task 5: Wire tuning into the canonical trainer + feature_cols sync test

**Files:**
- Modify: `src/cli/train_escalating_model.py`
- Test: `tests/test_escalating_model.py`

- [ ] **Step 1: Write the failing test**

Add to `tests/test_escalating_model.py` (asserts the saved model's features stay in sync with the dataset and that the new feature columns are all numeric/NaN-safe):

```python
def test_dataset_X_matches_feature_cols_and_is_finite():
    colab = _make_colab_df().copy()
    colab["clf_token_logprobs"] = _clf_logprobs_json()
    ds = EscalatingDataset(colab, _make_deberta_df())
    assert list(ds.X.columns) == ESCALATING_FEATURE_COLS
    assert np.isfinite(ds.X.to_numpy()).all()
```

- [ ] **Step 2: Run test to verify it fails or passes**

Run: `/Users/noamc/miniconda3/envs/llm_gate/bin/python -m pytest tests/test_escalating_model.py -k X_matches_feature_cols -v`
Expected: PASS if Tasks 2–3 are correct. If FAIL, a feature column is missing from the build or not numeric — fix the dataset build before continuing.

- [ ] **Step 3: Use tuned params in the trainer**

In `src/cli/train_escalating_model.py`, import the selector:

```python
from src.escalating_model import (
    ESCALATING_FEATURE_COLS,
    EVAL_SUMMARY_COLS,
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
```

Replace the training block (currently `model = EscalatingModel.train(train_ds.X, train_ds.y, feature_cols=...)`) with:

```python
    best_params = select_hyperparameters(
        train_ds.X,
        train_ds.y,
        train_ds.df["prompt_hash"],
    )
    print(f"Selected escalating hyperparameters: {best_params}")
    model = EscalatingModel.train(
        train_ds.X,
        train_ds.y,
        feature_cols=list(ESCALATING_FEATURE_COLS),
        params=best_params,
    )
```

- [ ] **Step 4: Run the trainer end-to-end on real data**

Run: `/Users/noamc/miniconda3/envs/llm_gate/bin/python -m src.cli.train_escalating_model`
Expected: prints selected hyperparameters, scores each split, writes `reports/escalating_model_poc.md` and `data/processed/research/escalating_model_summary.csv` without error. Sanity-check that `test`/`unseen_test`/`safeguard_test` ROC-AUC did **not** regress versus the values recorded in the spec (0.96 / 0.94 / 0.99).

- [ ] **Step 5: Commit**

```bash
git add src/cli/train_escalating_model.py tests/test_escalating_model.py
git commit -m "feat: train canonical escalating model with tuned hyperparameters"
```

---

## Task 6: Ablation / cross-fit harness CLI

**Files:**
- Create: `src/cli/ablate_escalating_model.py`
- Modify: `src/escalating_model.py` (add a reusable ablation function)
- Test: `tests/test_escalating_model.py`

- [ ] **Step 1: Write the failing test**

Add to `tests/test_escalating_model.py`:

```python
def test_run_feature_ablation_emits_all_variants():
    from src.escalating_model import run_feature_ablation, FEATURE_GROUPS
    colab = _make_colab_df().copy()
    colab["clf_token_logprobs"] = _clf_logprobs_json()
    # enlarge so CV has enough rows/groups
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
```

> Note: add a small `_make_deberta_df_for(colab_df)` helper that returns a DeBERTa frame aligned to `colab_df["sample_id"]` with the four required DeBERTa columns + `label_binary`, `attack_name`, `prompt_hash`.

- [ ] **Step 2: Run test to verify it fails**

Run: `/Users/noamc/miniconda3/envs/llm_gate/bin/python -m pytest tests/test_escalating_model.py -k feature_ablation -v`
Expected: FAIL with `ImportError: cannot import name 'run_feature_ablation'`

- [ ] **Step 3: Implement the ablation function**

In `src/escalating_model.py`, add:

```python
ABLATION_VARIANTS = [
    ("base", ["base"]),
    ("base+L", ["base", "L"]),
    ("base+L+A", ["base", "L", "A"]),
    ("base+L+A+I", ["base", "L", "A", "I"]),
]


def _variant_feature_cols(group_keys: list[str]) -> list[str]:
    cols: list[str] = []
    for key in group_keys:
        cols.extend(FEATURE_GROUPS[key])
    return cols


def run_feature_ablation(
    train_ds: "EscalatingDataset",
    eval_datasets: dict[str, "EscalatingDataset"],
    n_splits: int = 5,
) -> pd.DataFrame:
    """Train each feature-group variant; report grouped-CV + per-split AUCs."""
    groups = train_ds.df["prompt_hash"]
    rows = []
    for variant, group_keys in ABLATION_VARIANTS:
        cols = _variant_feature_cols(group_keys)
        X = train_ds.df[cols].astype(float).fillna(0.0)
        y = train_ds.y
        params = select_hyperparameters(X, y, groups, n_splits=n_splits)

        gkf = GroupKFold(n_splits=min(n_splits, len(np.unique(groups))))
        cv_pr, cv_roc = [], []
        for tr, va in gkf.split(X, y, np.asarray(groups)):
            if len(np.unique(np.asarray(y)[tr])) < 2 or int(np.asarray(y)[va].sum()) == 0:
                continue
            m = _make_lgbm(params)
            m.fit(X.iloc[tr], np.asarray(y)[tr])
            p = m.predict_proba(X.iloc[va])[:, 1]
            cv_pr.append(average_precision_score(np.asarray(y)[va], p))
            cv_roc.append(roc_auc_score(np.asarray(y)[va], p))

        model = EscalatingModel.train(X, y, feature_cols=cols, params=params)
        row = {
            "variant": variant,
            "n_features": len(cols),
            "params": str(params),
            "cv_pr_auc": float(np.mean(cv_pr)) if cv_pr else None,
            "cv_roc_auc": float(np.mean(cv_roc)) if cv_roc else None,
        }
        for split, ds in eval_datasets.items():
            scores = model.pipeline.predict_proba(ds.df[cols].astype(float).fillna(0.0))[:, 1]
            row[f"{split}_roc_auc"] = _safe_auc(ds.y, scores)
            row[f"{split}_pr_auc"] = _safe_pr_auc(ds.y, scores)
        rows.append(row)
    return pd.DataFrame(rows)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `/Users/noamc/miniconda3/envs/llm_gate/bin/python -m pytest tests/test_escalating_model.py -k feature_ablation -v`
Expected: PASS

- [ ] **Step 5: Create the CLI**

Create `src/cli/ablate_escalating_model.py`:

```python
"""Run the escalating-model feature-group ablation.

Usage:
    python -m src.cli.ablate_escalating_model
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.escalating_model import EscalatingDataset, run_feature_ablation
from src.cli.train_escalating_model import (
    DEFAULT_EVAL_SPLITS,
    _default_colab_path,
    _default_deberta_path,
    _prepare_external_colab,
)
from src.utils import PREDICTIONS_DIR, RESEARCH_DIR, ROOT


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Escalating-model feature ablation.")
    parser.add_argument("--csv-output", default=str(RESEARCH_DIR / "escalating_model_ablation.csv"))
    parser.add_argument("--report-output", default=str(ROOT / "reports" / "escalating_model_ablation.md"))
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
```

> Note: confirm `DEFAULT_EVAL_SPLITS`, `_default_colab_path`, `_default_deberta_path`, `_prepare_external_colab` are importable from `src.cli.train_escalating_model` (they are module-level there). If `_prepare_external_colab` is unused here, remove it from the import.

- [ ] **Step 6: Run the ablation on real data**

Run: `/Users/noamc/miniconda3/envs/llm_gate/bin/python -m src.cli.ablate_escalating_model`
Expected: writes `reports/escalating_model_ablation.md` + CSV; inspect that `cv_pr_auc` is non-decreasing-ish as groups are added and note which variant wins.

- [ ] **Step 7: Commit**

```bash
git add src/escalating_model.py src/cli/ablate_escalating_model.py tests/test_escalating_model.py
git commit -m "feat: add escalating-model feature-group ablation harness"
```

---

## Task 7: DVC wiring for the ablation research stage

**Files:**
- Modify: `dvc.yaml`

- [ ] **Step 1: Add the ablation stage**

In `dvc.yaml`, after the `train_escalating_model` stage block, add:

```yaml
  # ── Stage 5c2b: Escalating Model Feature Ablation (research) ─────────────
  ablate_escalating_model:
    cmd: python -m src.cli.ablate_escalating_model
    deps:
    - src/logprob_margin.py
    - src/escalating_model.py
    - src/cli/ablate_escalating_model.py
    - data/processed/predictions/llm_predictions_val_colab_local_classifier.parquet
    - data/processed/predictions/deberta_predictions_val.parquet
    - data/processed/predictions/llm_predictions_test_colab_local_classifier.parquet
    - data/processed/predictions/deberta_predictions_test.parquet
    - data/processed/predictions/llm_predictions_unseen_val_colab_local_classifier.parquet
    - data/processed/predictions/deberta_predictions_unseen_val.parquet
    - data/processed/predictions/llm_predictions_unseen_test_colab_local_classifier.parquet
    - data/processed/predictions/deberta_predictions_unseen_test.parquet
    - data/processed/predictions/llm_predictions_safeguard_test_colab_local_classifier.parquet
    - data/processed/predictions/deberta_predictions_safeguard_test.parquet
    outs:
    - data/processed/research/escalating_model_ablation.csv
    - reports/escalating_model_ablation.md:
        cache: false
```

Also add `src/logprob_margin.py` and `src/escalating_model.py` to the `train_escalating_model` stage `deps` if not already present (they are listed — verify lines 197–198 of `dvc.yaml`).

- [ ] **Step 2: Validate the DVC graph parses**

Run: `/Users/noamc/miniconda3/envs/llm_gate/bin/python -m dvc status ablate_escalating_model`
Expected: DVC recognizes the stage (reports it as changed/new); no YAML parse error.

- [ ] **Step 3: Commit**

```bash
git add dvc.yaml
git commit -m "build: add ablate_escalating_model DVC research stage"
```

---

## Task 8: Threshold re-freeze + config update

**Files:**
- Modify: `configs/default.yaml`
- Reference: `reports/escalating_model_poc.md` (regenerated threshold sweep)

This task realizes the cost/error win. The score distribution shifts with the new
model, so `judge_threshold: 0.5` must be re-selected on `unseen_val`.

- [ ] **Step 1: Regenerate the model + threshold sweep**

Run: `/Users/noamc/miniconda3/envs/llm_gate/bin/python -m src.cli.train_escalating_model`
Then open `data/processed/research/escalating_model_threshold_sweep_unseen_val.csv`.

- [ ] **Step 2: Pick the new operating point**

From the sweep, select the **lowest `threshold`** whose `cheap_error_catch_rate` is
≥ the current frozen baseline of **0.80** (today's 0.5-threshold catch rate on the
threshold half) while `judge_call_rate` ≤ today's ~0.136. If multiple qualify,
pick the one with the lowest `judge_call_rate`. Record the chosen value.

> Acceptance gate (from spec): the new sweep must Pareto-dominate the old one —
> ≥ catch rate at ≤ judge-call rate. If no threshold dominates, STOP and report
> back rather than shipping; the feature/tuning changes did not move the frontier.

- [ ] **Step 3: Update the config**

In `configs/default.yaml`, set `hybrid.escalating_model.judge_threshold` to the
chosen value (replace `0.5` on line 167). Update the comment above it to note the
re-selection date and the catch-rate/judge-rate operating point.

- [ ] **Step 4: Update the report note**

In `src/escalating_model.py`, the `write_escalating_report` "Limitations /
Statistical Power" text hard-codes `The selected 0.5 threshold ...`. Change that
string to reference the new frozen value so the regenerated report is accurate.
Re-run the trainer once more so `reports/escalating_model_poc.md` reflects it.

- [ ] **Step 5: Run the full test suite**

Run: `/Users/noamc/miniconda3/envs/llm_gate/bin/python -m pytest`
Expected: all green.

- [ ] **Step 6: Commit**

```bash
git add configs/default.yaml src/escalating_model.py reports/escalating_model_poc.md data/processed/research
git commit -m "feat: re-freeze escalating judge_threshold on improved model"
```

---

## Final Verification

- [ ] Run `/Users/noamc/miniconda3/envs/llm_gate/bin/python -m pytest` — all pass.
- [ ] `reports/escalating_model_ablation.md` shows which feature groups help (`cv_pr_auc` deltas).
- [ ] `reports/escalating_model_poc.md` threshold sweep Pareto-dominates the pre-change baseline (≥ catch rate at ≤ judge-call rate) and no ROC-AUC regression on test / unseen_test / safeguard_test.
- [ ] `external_deepset` / `external_jackhhao` AUCs recorded as a watch metric (improvement hoped-for, not required).
- [ ] `configs/default.yaml` `judge_threshold` reflects the re-selected operating point.
