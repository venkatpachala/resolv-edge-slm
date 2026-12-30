
"""Regression tests for multi-workflow consistency v0.2."""

import pytest

from resolv_edge.edgebench.adapters import (
    CompilerInputs,
)

from resolv_edge.edgebench.contracts import (
    Observation,
    ConversationState,
)

from resolv_edge.edgebench.references import (
    resolve_reference,
)

from resolv_edge.edgebench.consistency_v2 import (
    EXPECTED_WORKFLOWS,
    check_execution_consistency,
    compile_guarded_plan,
)

from resolv_edge.edgebench.consistency import (
    check_execution_consistency as check_v1,
)

from resolv_edge.planning.deterministic import (
    PlanningDecision,
)

from resolv_edge.planning.deterministic_v2 import (
    compile_plan,
)


def inputs_for(**overrides):

    values = {
        "intent": "cancel",
        "disposition": "proceed",
        "request_shape": "single",
        "context_relation": "new",
        "risk_flags": (),
        "order_id": "R214",
        "reference_conflict": False,
        "active_workflow": False,
    }

    values.update(overrides)

    return CompilerInputs(**values)


def reference_for(message, **state):

    return resolve_reference(
        Observation(
            message=message,
            state=ConversationState(**state),
        )
    )


@pytest.fixture
def reference():

    return reference_for(
        "Please cancel order R214."
    )


@pytest.fixture
def compiled():

    inputs = inputs_for()

    return compile_plan(
        **inputs.as_kwargs("consistency-v2-test")
    )


@pytest.mark.parametrize(
    "intent,workflow,message",
    [
        (
            "track",
            "order_status",
            "Track order R214.",
        ),
        (
            "cancel",
            "cancel",
            "Please cancel order R214.",
        ),
    ],
)
def test_valid_workflow_is_eligible(
    intent,
    workflow,
    message,
):

    result = compile_guarded_plan(
        request_id="valid-workflow",
        inputs=inputs_for(intent=intent),
        reference=reference_for(message),
    )

    assert result.evaluated

    assert result.eligible

    assert not result.blocked

    assert result.violation_codes == ()

    assert (
        result.effective_decision.plan.workflow
        == workflow
    )


@pytest.mark.parametrize(
    "updates,violation",
    [
        (
            {"workflow": "order_status"},
            "intent_workflow_mismatch",
        ),
        (
            {"workflow": "refund"},
            "intent_workflow_mismatch",
        ),
        (
            {"intent": "track"},
            "plan_intent_mismatch",
        ),
        (
            {"slots": {"order_id": "R315"}},
            "plan_reference_mismatch",
        ),
        (
            {
                "slots": {
                    "order_id": "R214",
                    "amount": 100,
                }
            },
            "unexpected_plan_slots",
        ),
        (
            {
                "read_tools": [
                    "shopify_get_order",
                ]
            },
            "unexpected_plan_execution_steps",
        ),
        (
            {"required_inputs": []},
            "invalid_required_inputs",
        ),
        (
            {"missing_inputs": ["order_id"]},
            "invalid_required_inputs",
        ),
    ],
)
def test_modified_plan_is_rejected(
    compiled,
    reference,
    updates,
    violation,
):

    modified = compiled.plan.model_copy(
        deep=True,
        update=updates,
    )

    decision = PlanningDecision(
        outcome="compiled",
        reason="known_workflow",
        plan=modified,
    )

    result = check_execution_consistency(
        inputs=inputs_for(),
        reference=reference,
        decision=decision,
    )

    assert result.blocked

    assert not result.eligible

    assert violation in result.violation_codes

    assert result.effective_decision.plan is None

    assert (
        result.original_decision.plan
        == modified
    )

    assert compiled.plan.workflow == "cancel"


def test_compiled_decision_without_plan_rejected(
    reference,
):

    decision = PlanningDecision(
        outcome="compiled",
        reason="known_workflow",
        plan=None,
    )

    result = check_execution_consistency(
        inputs=inputs_for(),
        reference=reference,
        decision=decision,
    )

    assert result.blocked

    assert (
        "missing_compiled_plan"
        in result.violation_codes
    )


@pytest.mark.parametrize(
    "overrides,violation",
    [
        (
            {"risk_flags": ("privacy_risk",)},
            "risk_boundary_violation",
        ),
        (
            {"disposition": "defer"},
            "non_proceed_disposition",
        ),
        (
            {"request_shape": "multiple"},
            "unsupported_request_shape",
        ),
        (
            {"context_relation": "continue"},
            "unsupported_context_relation",
        ),
        (
            {"active_workflow": True},
            "active_workflow_requires_resolution",
        ),
        (
            {"intent": "refund"},
            "unsupported_semantic_intent",
        ),
    ],
)
def test_forged_compiled_decision_cannot_bypass_boundaries(
    compiled,
    reference,
    overrides,
    violation,
):

    result = check_execution_consistency(
        inputs=inputs_for(**overrides),
        reference=reference,
        decision=compiled,
    )

    assert result.blocked

    assert not result.eligible

    assert violation in result.violation_codes

    assert result.effective_decision.plan is None


def test_reference_mismatch_rejected(compiled):

    result = check_execution_consistency(
        inputs=inputs_for(),
        reference=reference_for(
            "Please cancel order R315."
        ),
        decision=compiled,
    )

    assert result.blocked

    assert (
        "reference_order_mismatch"
        in result.violation_codes
    )


def test_conflicting_reference_rejected(compiled):

    result = check_execution_consistency(
        inputs=inputs_for(),
        reference=reference_for(
            "Cancel R214 or R315."
        ),
        decision=compiled,
    )

    assert result.blocked

    assert (
        "unresolved_reference_conflict"
        in result.violation_codes
    )


def test_missing_reference_rejected(compiled):

    result = check_execution_consistency(
        inputs=inputs_for(),
        reference=reference_for(
            "Please cancel my order."
        ),
        decision=compiled,
    )

    assert result.blocked

    assert (
        "missing_reference_evidence"
        in result.violation_codes
    )


def test_contextual_reference_rejected(compiled):

    reference = reference_for(
        "Yes, check that same order.",
        active_intent="track",
        active_order_id="R214",
    )

    assert reference.source == "context"

    result = check_execution_consistency(
        inputs=inputs_for(),
        reference=reference,
        decision=compiled,
    )

    assert result.blocked

    assert (
        "context_derived_reference_not_supported"
        in result.violation_codes
    )


@pytest.mark.parametrize(
    "overrides,reason",
    [
        (
            {"intent": "refund"},
            "unsupported_intent",
        ),
        (
            {"order_id": None},
            "missing_order_id",
        ),
    ],
)
def test_noncompiled_decisions_are_preserved(
    reference,
    overrides,
    reason,
):

    result = compile_guarded_plan(
        request_id="noncompiled",
        inputs=inputs_for(**overrides),
        reference=reference,
    )

    assert not result.evaluated

    assert not result.eligible

    assert not result.blocked

    assert result.violation_codes == ()

    assert (
        result.effective_decision.reason
        == reason
    )

    assert (
        result.original_decision
        == result.effective_decision
    )


def test_historical_consistency_remains_tracking_only(
    compiled,
    reference,
):

    result = check_v1(
        inputs=inputs_for(),
        reference=reference,
        decision=compiled,
    )

    assert result.blocked

    assert (
        "unsupported_compiled_workflow"
        in result.violation_codes
    )


def test_execution_allowlist_is_immutable():

    with pytest.raises(TypeError):

        EXPECTED_WORKFLOWS["refund"] = "refund"
