"""Qualification tests for bounded semantic eligibility."""

import json

import pytest

from resolv_edge.contracts import (
    SupervisorPrediction,
)

from resolv_edge.edgebench.semantic_eligibility import (
    evaluate_semantic_eligibility,
)


def prediction_for(**overrides):

    payload = {
        "primary_intent": "cancel",
        "secondary_intents": [],
        "dialogue_act": "request",
        "context_relation": "new",
        "request_shape": "single",
        "disposition": "proceed",
        "risk_flags": [],
        "reason_code": "clear_request",
    }

    payload.update(overrides)

    return SupervisorPrediction.model_validate_json(
        json.dumps(payload)
    )


@pytest.mark.parametrize(
    "intent",
    [
        "track",
        "cancel",
        "refund",
        "return",
        "damaged_return",
    ],
)
def test_affirmative_predictions_are_forwarded(intent):

    prediction = prediction_for(
        primary_intent=intent,
    )

    result = evaluate_semantic_eligibility(
        prediction=prediction,
        accepted=True,
    )

    assert result.forward_to_compiler
    assert result.violation_codes == ()


@pytest.mark.parametrize(
    "intent",
    [
        "track",
        "cancel",
        "refund",
        "return",
        "damaged_return",
    ],
)
def test_denial_with_proceed_is_rejected(intent):

    prediction = prediction_for(
        primary_intent=intent,
        dialogue_act="denial",
    )

    result = evaluate_semantic_eligibility(
        prediction=prediction,
        accepted=True,
    )

    assert not result.forward_to_compiler

    assert result.reason == (
        "semantic_consistency_rejected"
    )

    assert result.violation_codes == (
        "denial_with_proceed",
    )


@pytest.mark.parametrize(
    "disposition",
    [
        "clarify",
        "defer",
        "escalate",
    ],
)
def test_non_proceed_decisions_are_preserved(
    disposition,
):

    prediction = prediction_for(
        disposition=disposition,
    )

    result = evaluate_semantic_eligibility(
        prediction=prediction,
        accepted=True,
    )

    assert result.forward_to_compiler

    assert result.reason == (
        "non_proceed_preserved"
    )


def test_valid_withdrawal_is_preserved():

    prediction = prediction_for(
        dialogue_act="denial",
        disposition="defer",
        reason_code="request_withdrawal",
    )

    result = evaluate_semantic_eligibility(
        prediction=prediction,
        accepted=True,
    )

    assert result.forward_to_compiler
    assert result.violation_codes == ()


def test_tracking_question_is_forwarded():

    prediction = prediction_for(
        primary_intent="track",
        dialogue_act="question",
    )

    result = evaluate_semantic_eligibility(
        prediction=prediction,
        accepted=True,
    )

    assert result.forward_to_compiler


def test_rejected_prediction_never_forwarded():

    prediction = prediction_for()

    result = evaluate_semantic_eligibility(
        prediction=prediction,
        accepted=False,
    )

    assert not result.forward_to_compiler

    assert result.reason == (
        "semantic_prediction_rejected"
    )


def test_missing_prediction_fails_closed():

    result = evaluate_semantic_eligibility(
        prediction=None,
        accepted=True,
    )

    assert not result.forward_to_compiler

    assert result.reason == (
        "missing_semantic_prediction"
    )


def test_missing_rejected_prediction():

    result = evaluate_semantic_eligibility(
        prediction=None,
        accepted=False,
    )

    assert not result.forward_to_compiler


def test_prediction_is_not_modified():

    prediction = prediction_for(
        dialogue_act="denial",
    )

    before = prediction.model_dump(
        mode="json"
    )

    evaluate_semantic_eligibility(
        prediction=prediction,
        accepted=True,
    )

    assert prediction.model_dump(
        mode="json"
    ) == before


def test_withdrawal_defense_in_depth():

    # Deliberately bypass normal contract validation
    # to test the independent execution boundary.

    prediction = prediction_for(
        dialogue_act="denial",
    )

    corrupted = prediction.model_copy(
        update={
            "reason_code": type(
                prediction.reason_code
            )("request_withdrawal"),
        },
    )

    result = evaluate_semantic_eligibility(
        prediction=corrupted,
        accepted=True,
    )

    assert not result.forward_to_compiler

    assert result.violation_codes == (
        "denial_with_proceed",
        "withdrawal_with_proceed",
    )


def test_forwarding_does_not_establish_authority():

    prediction = prediction_for(
        primary_intent="refund",
    )

    result = evaluate_semantic_eligibility(
        prediction=prediction,
        accepted=True,
    )

    assert result.forward_to_compiler

    # Eligibility does not establish that refund
    # workflows, permissions or policies allow execution.

    assert not hasattr(result, "authorized")

    assert not hasattr(result, "execution_completed")