# Selective-Prediction Budget Knob Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the magic `judge_threshold: 0.5` escalation cutoff with a principled cost-capped budget knob, and add risk–coverage / AURC artifacts for the escalating model.

**Architecture:** A new pure-function module `src/selective.py` computes risk–coverage curves, AURC, and a cost-capped threshold selector over a scored DataFrame. The trainer selects the operating threshold from a configured judge budget on the unseen_val threshold half and writes an operating-point JSON. The downstream judge stage reads its threshold from that JSON instead of from config. The canonical model reverts to the `base` 11-feature set (ablation proved L/A/I add no signal).

**Tech Stack:** Python 3.14, pandas, numpy, scikit-learn 1.8, LightGBM, pytest, DVC. Interpreter: `/Users/noamc/miniconda3/envs/llm_gate/bin/python`.

**Conventions (apply to every task):**
- Run tests with `/Users/noamc/miniconda3/envs/llm_gate/bin/python -m pytest`.
- All imports go at the top of the file (never inline/mid-file).
- Commit trailer on every commit:
  ```
  Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>
  ```
- `docs/` artifacts are gitignored; only code/tests/config/`reports/*.md` are committed here.

**Scored-frame column contract** (already produced by `evaluate_escalating_split`, present on every `escalating_model_eval_{split}.parquet`):
- `escalation_score` (float), `calibrated_escalation_score` (float, on unseen_val).
- `needs_escalation` (0/1): the cheap classifier was wrong — this is the error target.
- `label_binary` (`"adversarial"`/`"benign"`), `llm_pred_binary` (`"adversarial"`/`"benign"`).
- An **adversarial false negative** = `label_binary == "adversarial"` AND `llm_pred_binary == "benign"`.

**Selective convention:** higher score ⇒ more likely wrong ⇒ escalate. A row is **escalated** when `score >= threshold` (matches downstream `_should_run_judge`), **trusted** otherwise. `coverage` = fraction trusted. Both `trusted_risk` and `adv_fn_trusted_risk` use the trusted-row count as denominator, so they are comparable per-decision rates; an empty trusted set yields `NaN`.

---

### Task 1: `risk_coverage_curve` in `src/selective.py`

**Files:**
- Create: `src/selective.py`
- Test: `tests/test_selective.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_selective.py
import numpy as np
import pandas as pd
import pytest

from src.selective import (
    risk_coverage_curve,
    area_under_risk_coverage,
    select_threshold_for_budget,
)


def _frame(scores, needs, label=None, pred=None):
    n = len(scores)
    return pd.DataFrame(
        {
            "calibrated_escalation_score": scores,
            "needs_escalation": needs,
            "label_binary": label if label is not None else ["benign"] * n,
            "llm_pred_binary": pred if pred is not None else ["benign"] * n,
        }
    )


def test_risk_coverage_curve_columns_and_monotonic_coverage():
    df = _frame([0.9, 0.7, 0.4, 0.1], [1, 1, 0, 0])
    curve = risk_coverage_curve(df, "calibrated_escalation_score")
    assert list(curve.columns) == [
        "threshold",
        "coverage",
        "judge_call_rate",
        "trusted_risk",
        "adv_fn_trusted_risk",
    ]
    # coverage must be non-decreasing as threshold rises
    assert curve["coverage"].is_monotonic_increasing
    # judge_call_rate is the complement of coverage
    np.testing.assert_allclose(
        curve["judge_call_rate"].to_numpy(),
        1.0 - curve["coverage"].to_numpy(),
    )
    # full-coverage point (trust everyone) carries the base error rate
    full = curve[curve["coverage"] == 1.0].iloc[0]
    assert full["trusted_risk"] == pytest.approx(0.5)


def test_risk_coverage_curve_adv_fn_rate():
    # Two adversarial rows; the low-score one (trusted) is a false negative.
    df = _frame(
        scores=[0.9, 0.1],
        needs=[1, 1],
        label=["adversarial", "adversarial"],
        pred=["adversarial", "benign"],
    )
    curve = risk_coverage_curve(df, "calibrated_escalation_score")
    # Threshold just above 0.1 trusts only the 0.1 row -> coverage 0.5, adv-fn risk 1.0
    half = curve[curve["coverage"] == pytest.approx(0.5)].iloc[0]
    assert half["adv_fn_trusted_risk"] == pytest.approx(1.0)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `/Users/noamc/miniconda3/envs/llm_gate/bin/python -m pytest tests/test_selective.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.selective'`.

- [ ] **Step 3: Write minimal implementation**

```python
# src/selective.py
"""Selective-prediction utilities for the escalating model.

Pure, deterministic functions over a scored DataFrame. Convention: higher score
=> more likely the cheap path is wrong => escalate. A row is escalated when
score >= threshold and trusted otherwise; coverage is the trusted fraction.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

RISK_COVERAGE_COLS = [
    "threshold",
    "coverage",
    "judge_call_rate",
    "trusted_risk",
    "adv_fn_trusted_risk",
]


def _require_columns(df: pd.DataFrame, cols: list[str], name: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{name} missing required columns: {missing}")


def _adv_fn_indicator(df: pd.DataFrame) -> np.ndarray:
    label = df["label_binary"].astype(str).to_numpy()
    pred = df["llm_pred_binary"].astype(str).to_numpy()
    return ((label == "adversarial") & (pred == "benign")).astype(int)


def risk_coverage_curve(scored_df: pd.DataFrame, score_col: str) -> pd.DataFrame:
    """One row per candidate threshold with coverage and trusted-risk columns."""
    _require_columns(
        scored_df,
        [score_col, "needs_escalation", "label_binary", "llm_pred_binary"],
        "scored_df",
    )
    n = len(scored_df)
    scores = scored_df[score_col].astype(float).to_numpy()
    needs = scored_df["needs_escalation"].astype(int).to_numpy()
    adv_fn = _adv_fn_indicator(scored_df)

    if n == 0:
        return pd.DataFrame(columns=RISK_COVERAGE_COLS)

    uniq = np.unique(scores)
    # Add a threshold strictly above the max so the trust-everyone point (coverage=1)
    # is always present.
    thresholds = np.concatenate([uniq, [np.nextafter(uniq[-1], np.inf)]])

    rows = []
    for threshold in thresholds:
        trusted = scores < threshold
        n_trusted = int(trusted.sum())
        coverage = n_trusted / n
        if n_trusted:
            trusted_risk = float(needs[trusted].mean())
            adv_fn_trusted_risk = float(adv_fn[trusted].mean())
        else:
            trusted_risk = float("nan")
            adv_fn_trusted_risk = float("nan")
        rows.append(
            {
                "threshold": float(threshold),
                "coverage": coverage,
                "judge_call_rate": 1.0 - coverage,
                "trusted_risk": trusted_risk,
                "adv_fn_trusted_risk": adv_fn_trusted_risk,
            }
        )

    return (
        pd.DataFrame(rows, columns=RISK_COVERAGE_COLS)
        .sort_values("coverage", kind="mergesort")
        .reset_index(drop=True)
    )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `/Users/noamc/miniconda3/envs/llm_gate/bin/python -m pytest tests/test_selective.py -q`
Expected: PASS (2 passed; the AURC/budget tests are added in later tasks).

- [ ] **Step 5: Commit**

```bash
git add src/selective.py tests/test_selective.py
git commit -m "feat: add risk_coverage_curve selective-prediction primitive

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 2: `area_under_risk_coverage` in `src/selective.py`

**Files:**
- Modify: `src/selective.py`
- Test: `tests/test_selective.py`

- [ ] **Step 1: Write the failing test**

```python
# append to tests/test_selective.py
def test_aurc_perfect_ranking_is_low():
    # Perfect ranking: all errors score highest. Trusting the clean tail is risk-free
    # until errors start being trusted, so AURC is small.
    df = _frame([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0])
    curve = risk_coverage_curve(df, "calibrated_escalation_score")
    perfect = area_under_risk_coverage(curve)

    # Reversed ranking: errors score lowest, trusted first -> high AURC.
    df_bad = _frame([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0])
    bad = area_under_risk_coverage(risk_coverage_curve(df_bad, "calibrated_escalation_score"))

    assert perfect < bad
    assert perfect >= 0.0


def test_aurc_degenerate_frame_is_nan():
    df = _frame([0.5], [1])
    assert math.isnan(area_under_risk_coverage(risk_coverage_curve(df, "calibrated_escalation_score")))
```

Add `import math` at the top of the test file if not already present (it is, from Task 1's imports — keep imports at top).

- [ ] **Step 2: Run test to verify it fails**

Run: `/Users/noamc/miniconda3/envs/llm_gate/bin/python -m pytest tests/test_selective.py -q`
Expected: FAIL — `area_under_risk_coverage` raises or returns wrong value (function body not yet added).

- [ ] **Step 3: Write minimal implementation**

```python
# add to src/selective.py
def area_under_risk_coverage(curve: pd.DataFrame) -> float:
    """Trapezoidal area under the risk-coverage curve (lower is better)."""
    ordered = curve.sort_values("coverage", kind="mergesort")
    coverage = ordered["coverage"].to_numpy(dtype=float)
    risk = ordered["trusted_risk"].to_numpy(dtype=float)
    mask = ~np.isnan(risk)
    if mask.sum() < 2:
        return float("nan")
    return float(np.trapz(risk[mask], coverage[mask]))
```

- [ ] **Step 4: Run test to verify it passes**

Run: `/Users/noamc/miniconda3/envs/llm_gate/bin/python -m pytest tests/test_selective.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/selective.py tests/test_selective.py
git commit -m "feat: add AURC metric for risk-coverage curves

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 3: `select_threshold_for_budget` in `src/selective.py`

**Files:**
- Modify: `src/selective.py`
- Test: `tests/test_selective.py`

- [ ] **Step 1: Write the failing test**

```python
# append to tests/test_selective.py
def test_select_threshold_for_budget_coverage_levels():
    df = _frame([0.9, 0.7, 0.5, 0.3, 0.1], [1, 1, 0, 0, 0])

    # budget 0 -> escalate nobody, trust everyone
    op0 = select_threshold_for_budget(df, "calibrated_escalation_score", 0.0)
    assert op0["realized_coverage"] == pytest.approx(1.0)
    assert op0["judge_call_rate"] == pytest.approx(0.0)

    # budget 1 -> escalate everybody
    op1 = select_threshold_for_budget(df, "calibrated_escalation_score", 1.0)
    assert op1["realized_coverage"] == pytest.approx(0.0)

    # budget 0.4 of 5 rows -> floor = 2 escalated -> coverage 0.6
    op = select_threshold_for_budget(df, "calibrated_escalation_score", 0.4)
    assert op["realized_coverage"] == pytest.approx(0.6)
    assert op["judge_call_rate"] == pytest.approx(0.4)
    # The two escalated rows were the errors -> trusted rows are error-free.
    assert op["trusted_risk"] == pytest.approx(0.0)
    assert set(op) == {
        "budget",
        "threshold",
        "realized_coverage",
        "judge_call_rate",
        "trusted_risk",
        "adv_fn_trusted_risk",
    }


def test_select_threshold_for_budget_ties_report_realized():
    # Three rows tie at the boundary score; escalating "top 1" pulls all ties in.
    df = _frame([0.5, 0.5, 0.5, 0.1], [1, 0, 0, 0])
    op = select_threshold_for_budget(df, "calibrated_escalation_score", 0.25)
    # floor(0.25*4)=1 desired, but threshold 0.5 escalates all three ties.
    assert op["realized_coverage"] == pytest.approx(0.25)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `/Users/noamc/miniconda3/envs/llm_gate/bin/python -m pytest tests/test_selective.py -q`
Expected: FAIL — `select_threshold_for_budget` not defined.

- [ ] **Step 3: Write minimal implementation**

```python
# add to src/selective.py
def select_threshold_for_budget(
    scored_df: pd.DataFrame,
    score_col: str,
    budget: float,
) -> dict:
    """Cost-capped selector: escalate the top floor(budget*N) rows by score.

    Returns the cut threshold plus realized coverage and trusted-risk metrics.
    Ties at the cut score are escalated together (score >= threshold), so the
    realized judge-call rate may slightly exceed the budget; the realized value
    is reported, not assumed.
    """
    _require_columns(
        scored_df,
        [score_col, "needs_escalation", "label_binary", "llm_pred_binary"],
        "scored_df",
    )
    n = len(scored_df)
    if n == 0:
        raise ValueError("scored_df is empty")
    if not 0.0 <= budget <= 1.0:
        raise ValueError(f"budget must be in [0, 1], got {budget}")

    ordered = scored_df.sort_values(score_col, ascending=False, kind="mergesort")
    scores = ordered[score_col].astype(float).to_numpy()
    k = math.floor(budget * n)

    if k <= 0:
        threshold = float(np.nextafter(scores[0], np.inf))  # trust everyone
    elif k >= n:
        threshold = float(scores[-1])  # escalate everyone (score >= min)
    else:
        threshold = float(scores[k - 1])  # k-th largest score is the cut

    needs = scored_df["needs_escalation"].astype(int).to_numpy()
    adv_fn = _adv_fn_indicator(scored_df)
    full_scores = scored_df[score_col].astype(float).to_numpy()
    trusted = full_scores < threshold
    n_trusted = int(trusted.sum())
    realized_coverage = n_trusted / n
    if n_trusted:
        trusted_risk = float(needs[trusted].mean())
        adv_fn_trusted_risk = float(adv_fn[trusted].mean())
    else:
        trusted_risk = float("nan")
        adv_fn_trusted_risk = float("nan")

    return {
        "budget": float(budget),
        "threshold": threshold,
        "realized_coverage": realized_coverage,
        "judge_call_rate": 1.0 - realized_coverage,
        "trusted_risk": trusted_risk,
        "adv_fn_trusted_risk": adv_fn_trusted_risk,
    }
```

- [ ] **Step 4: Run test to verify it passes**

Run: `/Users/noamc/miniconda3/envs/llm_gate/bin/python -m pytest tests/test_selective.py -q`
Expected: PASS (all selective tests green).

- [ ] **Step 5: Commit**

```bash
git add src/selective.py tests/test_selective.py
git commit -m "feat: add cost-capped budget threshold selector

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 4: Revert canonical model to the `base` feature set

**Files:**
- Modify: `src/cli/train_escalating_model.py:14-26` (imports), `:204-215` (feature selection)
- Test: `tests/test_escalating_model.py` (add one test) — confirm the trainer default is `base`.

Context: `predict_escalation_batch` selects `df[self.feature_cols]`, but `EscalatingModel.train` fits on whatever `X` it is given. To train on `base` only, the trainer must subset `X` **before** both `select_hyperparameters` and `train`, and pass `feature_cols=base`.

- [ ] **Step 1: Write the failing test**

```python
# append to tests/test_escalating_model.py
from src.escalating_model import FEATURE_GROUPS


def test_trainer_uses_base_feature_set():
    import src.cli.train_escalating_model as trainer

    # The module-level constant the trainer trains on must be the base group.
    assert trainer.CANONICAL_FEATURE_COLS == FEATURE_GROUPS["base"]
    assert len(trainer.CANONICAL_FEATURE_COLS) == 11
```

- [ ] **Step 2: Run test to verify it fails**

Run: `/Users/noamc/miniconda3/envs/llm_gate/bin/python -m pytest tests/test_escalating_model.py::test_trainer_uses_base_feature_set -q`
Expected: FAIL — `AttributeError: module ... has no attribute 'CANONICAL_FEATURE_COLS'`.

- [ ] **Step 3: Write minimal implementation**

In `src/cli/train_escalating_model.py`, change the import block (currently importing `ESCALATING_FEATURE_COLS`) to import `FEATURE_GROUPS` instead:

```python
from src.escalating_model import (
    EVAL_SUMMARY_COLS,
    EscalatingDataset,
    EscalatingModel,
    FEATURE_GROUPS,
    apply_score_calibrator,
    build_postscore_split_map,
    evaluate_escalating_split,
    evaluate_threshold_sweep,
    fit_score_calibrator,
    select_hyperparameters,
    write_escalating_report,
)
```

Add a module-level constant after the imports (near `DEFAULT_EVAL_SPLITS`):

```python
# Ablation proved the L/A/I feature groups add ~zero grouped-CV signal and mildly
# regress OOD splits, so the canonical model trains on the base group only.
CANONICAL_FEATURE_COLS = FEATURE_GROUPS["base"]
```

Replace the training block (currently lines ~204-215, using `train_ds.X` and `ESCALATING_FEATURE_COLS`) with a base-subset version:

```python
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `/Users/noamc/miniconda3/envs/llm_gate/bin/python -m pytest tests/test_escalating_model.py::test_trainer_uses_base_feature_set -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/cli/train_escalating_model.py tests/test_escalating_model.py
git commit -m "feat: revert canonical escalating model to base feature set

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 5: Trainer emits the operating-point JSON from the judge budget

**Files:**
- Modify: `configs/default.yaml` (`hybrid.escalating_model`)
- Modify: `src/cli/train_escalating_model.py` (imports, new arg, selection block)
- Test: `tests/test_train_escalating_model.py` (create if absent; otherwise append)

- [ ] **Step 1: Write the failing test**

```python
# tests/test_train_escalating_model.py
import json

import pandas as pd

from src.selective import select_threshold_for_budget


def test_operating_point_matches_budget_selector(tmp_path):
    # The trainer's operating point must equal select_threshold_for_budget on the
    # threshold half using the calibrated score. This guards the integration glue.
    threshold_half = pd.DataFrame(
        {
            "calibrated_escalation_score": [0.9, 0.7, 0.5, 0.3, 0.1],
            "needs_escalation": [1, 1, 0, 0, 0],
            "label_binary": ["adversarial"] * 2 + ["benign"] * 3,
            "llm_pred_binary": ["adversarial", "adversarial", "benign", "benign", "benign"],
        }
    )
    budget = 0.4
    op = select_threshold_for_budget(threshold_half, "calibrated_escalation_score", budget)

    out = tmp_path / "operating_point.json"
    out.write_text(json.dumps(op))
    loaded = json.loads(out.read_text())

    assert loaded["budget"] == budget
    assert loaded["realized_coverage"] == op["realized_coverage"]
    assert loaded["threshold"] == op["threshold"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `/Users/noamc/miniconda3/envs/llm_gate/bin/python -m pytest tests/test_train_escalating_model.py -q`
Expected: PASS for this isolated glue test only if `src.selective` exists — it does after Tasks 1-3. If `src.selective` is missing it FAILs at import. (This test pins the contract; the trainer wiring below makes the trainer actually produce it.)

> Note: this test validates the selector contract the trainer relies on. The trainer-side behavior is exercised by the integration run in Task 8's verification. Proceed to wire the trainer.

- [ ] **Step 3: Config change**

In `configs/default.yaml`, `hybrid.escalating_model`, replace the `judge_threshold` block:

```yaml
  escalating_model:
    model_path: "data/processed/models/escalating_model.pkl"
    # Post-score calibration for unseen_val threshold selection. Use "isotonic"
    # only for explicit experiments; sigmoid/Platt is the default.
    calibration_method: "sigmoid"
    # Max fraction of cheap-classifier rows the operator allows escalating to the
    # judge. The trainer picks the score threshold meeting this budget on the
    # unseen_val threshold half and writes escalating_model_operating_point.json,
    # which the downstream judge stage reads. Replaces the old magic judge_threshold.
    judge_budget: 0.10
```

- [ ] **Step 4: Wire the trainer to emit the operating point**

In `src/cli/train_escalating_model.py`, add to the top-of-file imports:

```python
import json

from src.selective import select_threshold_for_budget
```

Add a CLI arg in `build_parser()` (next to `--threshold-sweep-output`):

```python
    parser.add_argument(
        "--operating-point-output",
        default=str(RESEARCH_DIR / "escalating_model_operating_point.json"),
    )
```

In `main()`, read the budget alongside `calibration_method`:

```python
    judge_budget = float(escalating_cfg.get("judge_budget", 0.10))
```

and resolve the new path next to the other `Path(...)` assignments:

```python
    operating_point_output = Path(args.operating_point_output)
```

Inside the `if "unseen_val" in scored_by_split:` block, right after `threshold_sweep_df` is written (after the `print(f"Wrote unseen_val threshold sweep ...")` line), add:

```python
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
```

- [ ] **Step 5: Run tests**

Run: `/Users/noamc/miniconda3/envs/llm_gate/bin/python -m pytest tests/test_train_escalating_model.py tests/test_selective.py -q`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add configs/default.yaml src/cli/train_escalating_model.py tests/test_train_escalating_model.py
git commit -m "feat: select escalation threshold from judge budget and emit operating point

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 6: Downstream judge stage reads threshold from the operating-point JSON

**Files:**
- Modify: `src/cli/judge_colab_local_predictions.py` (arg parsing ~lines 80-130, threshold resolution ~lines 304-313)
- Test: `tests/test_colab_local_llm_classifier_notebook.py` is unrelated; add a focused unit test in a new `tests/test_judge_operating_point.py`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_judge_operating_point.py
import json

import pytest

from src.cli.judge_colab_local_predictions import resolve_escalation_threshold


def test_resolve_threshold_prefers_cli_override(tmp_path):
    op = tmp_path / "operating_point.json"
    op.write_text(json.dumps({"threshold": 0.42}))
    assert resolve_escalation_threshold(0.9, op) == 0.9


def test_resolve_threshold_reads_operating_point(tmp_path):
    op = tmp_path / "operating_point.json"
    op.write_text(json.dumps({"threshold": 0.42}))
    assert resolve_escalation_threshold(None, op) == pytest.approx(0.42)


def test_resolve_threshold_missing_artifact_errors(tmp_path):
    missing = tmp_path / "nope.json"
    with pytest.raises(FileNotFoundError):
        resolve_escalation_threshold(None, missing)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `/Users/noamc/miniconda3/envs/llm_gate/bin/python -m pytest tests/test_judge_operating_point.py -q`
Expected: FAIL — `ImportError: cannot import name 'resolve_escalation_threshold'`.

- [ ] **Step 3: Write minimal implementation**

In `src/cli/judge_colab_local_predictions.py`, add to the top-of-file imports:

```python
import json
```

Add the default-path helper and resolver near `default_escalation_scores_path` (~line 69):

```python
def default_operating_point_path() -> Path:
    return RESEARCH_DIR / "escalating_model_operating_point.json"


def resolve_escalation_threshold(cli_threshold: float | None, operating_point_path: Path) -> float:
    """CLI override wins; otherwise read the budget-selected threshold artifact."""
    if cli_threshold is not None:
        return float(cli_threshold)
    if not operating_point_path.exists():
        raise FileNotFoundError(
            f"Operating-point artifact not found: {operating_point_path}. "
            "Run train_escalating_model to produce it, or pass --escalation-threshold."
        )
    payload = json.loads(operating_point_path.read_text())
    return float(payload["threshold"])
```

Add a CLI arg in the argument parser (next to `--escalation-threshold`, ~line 93):

```python
    parser.add_argument(
        "--operating-point",
        type=Path,
        default=None,
        help=(
            "Path to escalating_model_operating_point.json. When "
            "--escalation-threshold is not given, the threshold is read from this "
            "artifact. Defaults to data/processed/research/"
            "escalating_model_operating_point.json."
        ),
    )
```

Replace the threshold-resolution block in `main()` (currently the `if args.escalation_threshold is not None: ... else: ... judge_threshold ...` block, ~lines 305-313) with:

```python
    operating_point_path = args.operating_point or default_operating_point_path()
    escalation_threshold = resolve_escalation_threshold(
        args.escalation_threshold,
        operating_point_path,
    )
```

(Remove the now-dead `escalating_cfg = cfg.get(...)["escalating_model"]` line only if it is no longer referenced elsewhere in `main`; if `escalating_cfg` is unused after this change, delete its assignment.)

- [ ] **Step 4: Run test to verify it passes**

Run: `/Users/noamc/miniconda3/envs/llm_gate/bin/python -m pytest tests/test_judge_operating_point.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/cli/judge_colab_local_predictions.py tests/test_judge_operating_point.py
git commit -m "feat: judge stage reads escalation threshold from operating-point artifact

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 7: DVC wiring — train output + judge deps

**Files:**
- Modify: `dvc.yaml` (`train_escalating_model` outs ~line 220-230; `judge_colab_local_predictions` and `judge_colab_local_predictions_external` deps)

No code/test for this task — it's pipeline plumbing verified by `dvc status`.

- [ ] **Step 1: Add the operating-point output to the train stage**

In `dvc.yaml`, under `train_escalating_model:` `outs:` (alongside `escalating_model_summary.csv` etc.), add:

```yaml
    - data/processed/research/escalating_model_operating_point.json
```

- [ ] **Step 2: Add the operating-point dep to both judge stages**

In `dvc.yaml`, under `judge_colab_local_predictions:` `deps:` (alongside `escalating_model_eval_${item}.parquet` and `src/cli/judge_colab_local_predictions.py`), add:

```yaml
      - data/processed/research/escalating_model_operating_point.json
```

Do the same under `judge_colab_local_predictions_external:` `deps:`.

The `params:` blocks already track the whole `hybrid.escalating_model` block, so the `judge_threshold` → `judge_budget` key change is picked up automatically — no params edit needed.

- [ ] **Step 3: Verify DVC parses the pipeline**

Run: `/Users/noamc/miniconda3/envs/llm_gate/bin/python -m dvc status train_escalating_model`
Expected: DVC parses without YAML/schema errors (it will report the stage as changed/needs-repro, which is fine — we are not running the pipeline here).

- [ ] **Step 4: Commit**

```bash
git add dvc.yaml
git commit -m "feat: wire operating-point artifact through DVC train/judge stages

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 8: Risk-coverage + AURC report section, and end-to-end verification

**Files:**
- Modify: `src/escalating_model.py` (`write_escalating_report`) — add a risk-coverage/AURC section.
- Modify: `src/cli/train_escalating_model.py` — pass the curve + AURC + operating point into the report.
- Test: `tests/test_escalating_model.py` (append a report-content test).

- [ ] **Step 1: Write the failing test**

```python
# append to tests/test_escalating_model.py
def test_report_includes_risk_coverage_section(tmp_path):
    import pandas as pd
    from src.escalating_model import EVAL_SUMMARY_COLS, write_escalating_report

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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `/Users/noamc/miniconda3/envs/llm_gate/bin/python -m pytest tests/test_escalating_model.py::test_report_includes_risk_coverage_section -q`
Expected: FAIL — `write_escalating_report` got unexpected kwargs `operating_point` / `aurc_by_split`.

- [ ] **Step 3: Extend `write_escalating_report`**

In `src/escalating_model.py`, update the `write_escalating_report` signature to accept two new optional kwargs (default `None`) and append a section. Find the current signature (it takes `summary_df, path, threshold_sweep_df, postscore_split_diagnostics, calibration_method`) and add:

```python
def write_escalating_report(
    summary_df,
    path,
    threshold_sweep_df=None,
    postscore_split_diagnostics=None,
    calibration_method="sigmoid",
    operating_point=None,
    aurc_by_split=None,
):
```

The function accumulates markdown into a list named `report` and ends by joining it (e.g. `path.write_text("\n".join(report) + "\n")`). Append the new sections to `report` **before** that final write call:

```python
    if operating_point is not None:
        report.extend(
            [
                "## Operating point (budget-selected)",
                "",
                f"- budget: {operating_point['budget']:.3f}",
                f"- threshold: {operating_point['threshold']:.4f}",
                f"- realized_coverage: {operating_point['realized_coverage']:.4f}",
                f"- judge_call_rate: {operating_point['judge_call_rate']:.4f}",
                f"- trusted_risk: {operating_point['trusted_risk']:.4f}",
                f"- adv_fn_trusted_risk: {operating_point['adv_fn_trusted_risk']:.4f}",
                "",
            ]
        )

    if aurc_by_split:
        report.append("## AURC by split (lower is better)")
        report.append("")
        report.append("| split | AURC |")
        report.append("| --- | --- |")
        for split, aurc in aurc_by_split.items():
            report.append(f"| {split} | {aurc:.4f} |")
        report.append("")
```

Also update the report's intro prose, which still references the removed knob. In the
opening `report = [...]` list, change the sentence
`"... pipeline uses `hybrid.escalating_model.judge_threshold` to decide "` to
`"... pipeline uses a budget-selected operating point (see `judge_budget`) to decide "`.
Keep imports at top.

- [ ] **Step 4: Pass the data from the trainer**

In `src/cli/train_escalating_model.py`, add to imports:

```python
from src.selective import (
    area_under_risk_coverage,
    risk_coverage_curve,
    select_threshold_for_budget,
)
```

(Merge with the Task 5 `select_threshold_for_budget` import — one import statement.)

Build an AURC-per-split map over every scored split, after the loop that finalizes `scored_by_split` (just before `write_escalating_report`). Use `calibrated_escalation_score` when present, else `escalation_score`:

```python
    aurc_by_split = {}
    for split, (scored, _path) in scored_by_split.items():
        score_col = (
            "calibrated_escalation_score"
            if "calibrated_escalation_score" in scored.columns
            else "escalation_score"
        )
        curve = risk_coverage_curve(scored, score_col)
        aurc_by_split[split] = area_under_risk_coverage(curve)
```

Then pass the new kwargs into the existing `write_escalating_report(...)` call:

```python
    write_escalating_report(
        summary_df,
        report_output,
        threshold_sweep_df,
        postscore_split_diagnostics=postscore_split_diagnostics,
        calibration_method=calibration_method,
        operating_point=operating_point if "unseen_val" in scored_by_split else None,
        aurc_by_split=aurc_by_split,
    )
```

Note: `operating_point` is defined inside the `if "unseen_val" in scored_by_split:` block in Task 5. Initialize it to `None` before that block (next to `threshold_sweep_df = None`) so the reference is always bound:

```python
    operating_point = None
```

- [ ] **Step 5: Run tests**

Run: `/Users/noamc/miniconda3/envs/llm_gate/bin/python -m pytest tests/test_escalating_model.py tests/test_selective.py tests/test_train_escalating_model.py tests/test_judge_operating_point.py -q`
Expected: PASS.

- [ ] **Step 6: Full suite + end-to-end trainer run**

Run the whole suite:
`/Users/noamc/miniconda3/envs/llm_gate/bin/python -m pytest -q`
Expected: PASS (no regressions).

Run the trainer end-to-end against the on-disk handoff parquets:
`/Users/noamc/miniconda3/envs/llm_gate/bin/python -m src.cli.train_escalating_model`
Expected: prints the selected operating point; writes
`data/processed/research/escalating_model_operating_point.json`; the report
`reports/escalating_model_poc.md` contains the "Operating point (budget-selected)"
and "AURC by split" sections.

**Acceptance check (manual read of the report + operating point):**
- The budget-selected point Pareto-dominates the old `0.5` point on the unseen_val
  threshold half: cheap-error catch rate no lower at judge-call rate no higher. Compare
  against `escalating_model_threshold_sweep_unseen_val.csv` at threshold 0.5.
- No ROC-AUC regression on test / unseen_test / safeguard_test vs the pre-change
  `escalating_model_summary.csv` (the feature revert is the only model change).
- AURC is reported for every split + external.

- [ ] **Step 7: Commit**

```bash
git add src/escalating_model.py src/cli/train_escalating_model.py tests/test_escalating_model.py reports/escalating_model_poc.md
git commit -m "feat: add risk-coverage and AURC reporting to escalating model

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Final verification

- [ ] Run the full test suite once more: `/Users/noamc/miniconda3/envs/llm_gate/bin/python -m pytest -q` — all green.
- [ ] `git log --oneline` shows the eight task commits on `improve_escalating_model`.
- [ ] `data/processed/research/escalating_model_operating_point.json` exists and matches the budget in `configs/default.yaml`.
- [ ] `reports/escalating_model_poc.md` has the operating-point + AURC sections.
- [ ] Update `docs/superpowers/handoffs/2026-06-11-escalating-model-handoff.md` (or write a new handoff) noting the pivot is implemented.
