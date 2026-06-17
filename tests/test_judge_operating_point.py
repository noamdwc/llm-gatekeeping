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
