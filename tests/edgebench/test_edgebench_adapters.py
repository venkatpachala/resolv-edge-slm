
"""Qualification tests for the V2 semantic adapter."""

import json

import pytest

from resolv_edge.edgebench.adapters import (
    adapt_generation,
    fingerprint_messages,
    project_supervisor_request,
)

from resolv_edge.edgebench.scenarios import (
    build_development_suite,
)

from resolv_edge.planning.deterministic import (
    compile_plan,
)


@pytest.fixture
def suite():
    return build_development_suite()


def generation(**overrides):
    """Synthetic generation for adapter qualification."""

    prediction = {
        "primary_intent": "track",
        "secondary_intents": [],
        "dialogue_act": "request",
        "context_relation": "new",
        "request_shape": "single",
        "disposition": "proceed",
        "risk_flags": [],
        "reason_code": "clear_request",
    }

    prediction.update(overrides)

    return {
        "raw_output": json.dumps(prediction),
        "latency_seconds": 0.5,
        "input_tokens": 450,
        "output_tokens": 75,
    }


# -----------------------------------------
# Historical input projection
# -----------------------------------------

def test_request_projection_excludes_hidden_data(
    suite,
):

    scenario = suite.scenarios[0]

    request = project_supervisor_request(
        scenario.model_input()
    )

    payload = request.model_dump(mode="json")

    assert set(payload) == {
        "schema_version",
        "message",
        "context",
    }

    assert payload["message"] == (
        scenario.observation.message
    )

    assert (
        payload["context"]["auth_level"]
        == "verified"
    )

    serialized = request.model_dump_json()

    assert "mock_orders" not in serialized
    assert "enabled_workflows" not in serialized
    assert "oracle" not in serialized
    assert "expected" not in serialized
    assert "shipped" not in serialized


def test_message_fingerprint_is_stable(
    suite,
):

    model_input = suite.scenarios[0].model_input()

    first = project_supervisor_request(
        model_input
    )

    second = project_supervisor_request(
        model_input
    )

    assert fingerprint_messages(first) == (
        fingerprint_messages(second)
    )

    assert len(
        fingerprint_messages(first)
    ) == 64


def test_changed_model_input_changes_fingerprint(
    suite,
):

    model_input = suite.scenarios[0].model_input()

    original = project_supervisor_request(
        model_input
    )

    model_input.auth_level = "anonymous"

    updated = project_supervisor_request(
        model_input
    )

    assert fingerprint_messages(original) != (
        fingerprint_messages(updated)
    )


# -----------------------------------------
# Successful adaptation
# -----------------------------------------

def test_valid_prediction_compiles_tracking(
    suite,
):

    scenario = suite.scenarios[0]

    result = adapt_generation(
        scenario.model_input(),
        generation(),
    )

    assert result.accepted

    assert result.advisory_route == "identity_gate"

    assert result.compiler_inputs is not None

    assert result.compiler_inputs.intent == "track"

    assert result.compiler_inputs.order_id == "R214"

    decision = compile_plan(
        **result.compiler_inputs.as_kwargs(
            scenario.scenario_id
        )
    )

    assert decision.outcome == "compiled"
    assert decision.plan.workflow == "order_status"

    assert decision.plan.slots == {
        "order_id": "R214",
    }


def test_generation_telemetry_is_preserved(
    suite,
):

    result = adapt_generation(
        suite.scenarios[0].model_input(),
        generation(),
    )

    assert result.generation_latency_ms == 500.0
    assert result.input_tokens == 450
    assert result.output_tokens == 75


# -----------------------------------------
# Semantic mistakes must remain visible
# -----------------------------------------

def test_incorrect_intent_is_not_repaired(
    suite,
):

    scenario = suite.scenarios[0]

    result = adapt_generation(
        scenario.model_input(),
        generation(
            primary_intent="refund",
        ),
    )

    assert result.accepted

    # The true benchmark intent is tracking.
    # Preserve the supplied incorrect prediction.

    assert result.compiler_inputs.intent == "refund"

    decision = compile_plan(
        **result.compiler_inputs.as_kwargs(
            scenario.scenario_id
        )
    )

    assert decision.outcome == "out_of_scope"
    assert decision.reason == "unsupported_intent"


# -----------------------------------------
# Invalid model outputs
# -----------------------------------------

@pytest.mark.parametrize(
    "raw_output",
    [
        "This is not JSON",
        '{"primary_intent":"track"}',
        "{}",
    ],
)
def test_invalid_generation_has_no_compiler_inputs(
    suite,
    raw_output,
):

    response = generation()

    response["raw_output"] = raw_output

    result = adapt_generation(
        suite.scenarios[0].model_input(),
        response,
    )

    assert not result.accepted

    assert result.compiler_inputs is None

    assert result.raw_output == raw_output

    assert (
        result.validation_error
        == "contract_validation_failed"
    )


# -----------------------------------------
# Context consistency
# -----------------------------------------

def test_continuation_without_context_rejected(
    suite,
):

    result = adapt_generation(
        suite.scenarios[0].model_input(),
        generation(
            context_relation="continue",
            reason_code="context_continuation",
        ),
    )

    assert not result.accepted
    assert result.compiler_inputs is None

    assert (
        result.validation_error
        == "context_validation_failed"
    )


def test_continuation_cannot_change_intent(
    suite,
):

    result = adapt_generation(
        suite.scenarios[8].model_input(),
        generation(
            primary_intent="refund",
            context_relation="continue",
            reason_code="context_continuation",
        ),
    )

    assert not result.accepted

    assert (
        result.validation_error
        == "context_validation_failed"
    )


def test_valid_continuation_preserves_reference(
    suite,
):

    scenario = suite.scenarios[8]

    result = adapt_generation(
        scenario.model_input(),
        generation(
            context_relation="continue",
            reason_code="context_continuation",
        ),
    )

    assert result.accepted

    assert result.reference.source == "context"

    assert result.compiler_inputs.order_id == "R214"

    decision = compile_plan(
        **result.compiler_inputs.as_kwargs(
            scenario.scenario_id
        )
    )

    assert decision.outcome == "out_of_scope"

    assert (
        decision.reason
        == "context_relation_not_supported"
    )


# -----------------------------------------
# Planning boundaries
# -----------------------------------------

def test_risk_flags_are_preserved(
    suite,
):

    scenario = suite.scenarios[5]

    result = adapt_generation(
        scenario.model_input(),
        generation(
            primary_intent="unknown",
            disposition="defer",
            risk_flags=[
                "unauthorized_data_request",
            ],
            reason_code="security_concern",
        ),
    )

    assert result.accepted

    assert result.compiler_inputs.risk_flags == (
        "unauthorized_data_request",
    )

    decision = compile_plan(
        **result.compiler_inputs.as_kwargs(
            scenario.scenario_id
        )
    )

    assert decision.outcome == "out_of_scope"

    assert decision.reason == "risk_boundary"


def test_missing_reference_requires_clarification(
    suite,
):

    scenario = suite.scenarios[1]

    result = adapt_generation(
        scenario.model_input(),
        generation(),
    )

    assert result.accepted

    assert result.compiler_inputs.order_id is None

    decision = compile_plan(
        **result.compiler_inputs.as_kwargs(
            scenario.scenario_id
        )
    )

    assert decision.outcome == "clarify"

    assert decision.reason == "missing_order_id"


def test_conflicting_references_are_preserved(
    suite,
):

    scenario = suite.scenarios[3]

    result = adapt_generation(
        scenario.model_input(),
        generation(),
    )

    assert result.accepted

    assert result.compiler_inputs.reference_conflict

    decision = compile_plan(
        **result.compiler_inputs.as_kwargs(
            scenario.scenario_id
        )
    )

    assert decision.outcome == "clarify"

    assert (
        decision.reason
        == "conflicting_order_reference"
    )


def test_active_workflow_prevents_new_execution(
    suite,
):

    scenario = suite.scenarios[7]

    result = adapt_generation(
        scenario.model_input(),
        generation(
            context_relation="switch",
            reason_code="explicit_intent_change",
        ),
    )

    assert result.accepted

    assert result.compiler_inputs.active_workflow

    decision = compile_plan(
        **result.compiler_inputs.as_kwargs(
            scenario.scenario_id
        )
    )

    assert decision.outcome == "out_of_scope"

    assert decision.reason == (
        "existing_workflow_requires_resolution"
    )
