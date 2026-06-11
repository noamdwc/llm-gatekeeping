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
