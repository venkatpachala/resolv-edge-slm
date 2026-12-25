"""Regression checks for extraction fixes and publication evidence."""
import subprocess
import sys
from pathlib import Path

import pytest

from data.build_sft_dataset import validate
from data.generate_contextual import generate
from data.generate_evaluation import generate as generate_evaluation
from resolv_edge.contracts import SupervisorPrediction
from resolv_edge.routing import Route, resolve_route

ROOT = Path(__file__).resolve().parents[1]


def test_synthetic_annotations_require_explicit_admission():
    row = generate()[0]
    assert row["review_status"] == "synthetic_draft"
    with pytest.raises(ValueError, match="Unqualified annotation"):
        validate(row, "train", allow_draft=False)
    request, prediction = validate(row, "train", allow_draft=True)
    assert request["message"] == row["input"]["message"]
    assert prediction == row["target"]


def test_evaluation_generator_does_not_claim_human_review():
    rows = generate_evaluation()
    assert len(rows) == 350
    assert {row["review_status"] for row in rows} == {"synthetic_draft"}


def test_schema_valid_action_is_still_an_advisory_identity_gate():
    prediction = SupervisorPrediction.model_validate_json(
        '{"primary_intent":"refund","secondary_intents":[],"dialogue_act":"request",'
        '"context_relation":"new","request_shape":"single","disposition":"proceed",'
        '"risk_flags":[],"reason_code":"clear_request"}'
    )
    assert resolve_route(prediction, guardrails_blocked=False) == Route.IDENTITY_GATE
    assert resolve_route(prediction, guardrails_blocked=True) == Route.BLOCKED


def test_historical_hashes_and_readme_tables_are_consistent():
    subprocess.run(
        [sys.executable, "-m", "evaluation.summarize_results", "--check"],
        cwd=ROOT,
        check=True,
    )
