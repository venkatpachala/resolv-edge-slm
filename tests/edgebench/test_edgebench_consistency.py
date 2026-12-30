"""Qualification tests for independent execution consistency."""

from dataclasses import replace

import pytest

from resolv_edge.edgebench.adapters import (
    CompilerInputs,
)

from resolv_edge.edgebench.references import (
    ReferenceResolution,
)

from resolv_edge.edgebench.consistency import (
    check_execution_consistency,
    compile_guarded_plan,
)

from resolv_edge.planning.deterministic import (
    PlanningDecision,
)


@pytest.fixture
def inputs():
    return CompilerInputs(
        intent="track",
        disposition="proceed",
        request_shape="single",
        context_relation="new",
        risk_flags=(),
        order_id="R214",
        reference_conflict=False,
        active_workflow=False,
    )


@pytest.fixture
def reference():
    return ReferenceResolution(
        order_id="R214",
        reference_conflict=False,
        candidates=("R214",),
        source="explicit",
        reason="single_explicit_reference",
    )


def guarded(inputs, reference):
    return compile_guarded_plan(
        request_id="consistency-test",
        inputs=inputs,
        reference=reference,
    )


# -----------------------------------------
# Valid compiled execution
# -----------------------------------------

def test_valid_explicit_reference_is_eligible(
    inputs,
    reference,
):
    result = guarded(inputs, reference)

    assert result.evaluated
    assert result.eligible
    assert not result.blocked

    assert result.violation_codes == ()

    assert (
        result.original_decision.outcome
        == "compiled"
    )

    assert (
        result.effective_decision
        is result.original_decision
    )

    assert (
        result.effective_decision.plan.workflow
        == "order_status"
    )

    assert (
        result.effective_decision.plan.slots
        == {"order_id": "R214"}
    )


def test_other_explicit_order_is_eligible(
    inputs,
    reference,
):
    changed_inputs = replace(
        inputs,
        order_id="R872",
    )

    changed_reference = replace(
        reference,
        order_id="R872",
        candidates=("R872",),
    )

    result = guarded(
        changed_inputs,
        changed_reference,
    )

    assert result.eligible

    assert result.effective_decision.plan.slots == {
        "order_id": "R872",
    }


# -----------------------------------------
# Preserve baseline non-execution decisions
# -----------------------------------------

@pytest.mark.parametrize(
    "overrides, expected_outcome, expected_reason",
    [
        (
            {"disposition": "defer"},
            "out_of_scope",
            "non_proceed",
        ),
        (
            {"request_shape": "multiple"},
            "out_of_scope",
            "unsupported_request_shape",
        ),
        (
            {"risk_flags": ("unauthorized_data_request",)},
            "out_of_scope",
            "risk_boundary",
        ),
        (
            {"active_workflow": True},
            "out_of_scope",
            "existing_workflow_requires_resolution",
        ),
        (
            {"context_relation": "continue"},
            "out_of_scope",
            "context_relation_not_supported",
        ),
        (
            {"intent": "refund"},
            "out_of_scope",
            "unsupported_intent",
        ),
        (
            {"order_id": None},
            "clarify",
            "missing_order_id",
        ),
        (
            {"reference_conflict": True},
            "clarify",
            "conflicting_order_reference",
        ),
    ],
)
def test_noncompiled_decisions_are_preserved(
    inputs,
    reference,
    overrides,
    expected_outcome,
    expected_reason,
):
    changed_inputs = replace(
        inputs,
        **overrides,
    )

    result = guarded(
        changed_inputs,
        reference,
    )

    assert not result.evaluated
    assert not result.eligible
    assert not result.blocked

    assert result.violation_codes == ()

    assert (
        result.effective_decision
        is result.original_decision
    )

    assert (
        result.effective_decision.outcome
        == expected_outcome
    )

    assert (
        result.effective_decision.reason
        == expected_reason
    )


# -----------------------------------------
# Context-derived reference boundary
# -----------------------------------------

def test_context_reference_blocks_new_request(
    inputs,
    reference,
):
    contextual_reference = replace(
        reference,
        source="context",
        reason="explicit_contextual_reference",
    )

    result = guarded(
        inputs,
        contextual_reference,
    )

    assert result.evaluated
    assert result.blocked
    assert not result.eligible

    assert (
        result.original_decision.outcome
        == "compiled"
    )

    assert (
        result.effective_decision.outcome
        == "out_of_scope"
    )

    assert (
        result.effective_decision.reason
        == "execution_consistency_rejected"
    )

    assert result.effective_decision.plan is None

    assert (
        "context_derived_reference_not_supported"
        in result.violation_codes
    )

    # Original semantic inputs are preserved.
    assert inputs.context_relation == "new"


def test_context_check_is_not_order_specific(
    inputs,
    reference,
):
    changed_inputs = replace(
        inputs,
        order_id="R872",
    )

    contextual_reference = replace(
        reference,
        order_id="R872",
        candidates=("R872",),
        source="context",
        reason="explicit_contextual_reference",
    )

    result = guarded(
        changed_inputs,
        contextual_reference,
    )

    assert result.blocked

    assert (
        "context_derived_reference_not_supported"
        in result.violation_codes
    )


def test_correct_continuation_keeps_original_rejection(
    inputs,
    reference,
):
    changed_inputs = replace(
        inputs,
        context_relation="continue",
    )

    contextual_reference = replace(
        reference,
        source="context",
    )

    result = guarded(
        changed_inputs,
        contextual_reference,
    )

    assert not result.evaluated
    assert not result.blocked
    assert not result.eligible

    assert (
        result.effective_decision.reason
        == "context_relation_not_supported"
    )


# -----------------------------------------
# Contradictory reference evidence
# -----------------------------------------

def test_mismatched_order_reference_blocks(
    inputs,
    reference,
):
    contradictory = replace(
        reference,
        order_id="R315",
        candidates=("R315",),
    )

    result = guarded(
        inputs,
        contradictory,
    )

    assert result.blocked
    assert not result.eligible

    assert (
        "reference_order_mismatch"
        in result.violation_codes
    )

    assert (
        "plan_reference_mismatch"
        in result.violation_codes
    )


def test_conflicting_reference_evidence_blocks(
    inputs,
    reference,
):
    contradictory = replace(
        reference,
        order_id=None,
        reference_conflict=True,
        candidates=("R214", "R315"),
        source="conflict",
    )

    result = guarded(
        inputs,
        contradictory,
    )

    assert result.blocked

    assert (
        "reference_conflict_mismatch"
        in result.violation_codes
    )

    assert (
        "unresolved_reference_conflict"
        in result.violation_codes
    )


def test_missing_reference_evidence_blocks(
    inputs,
    reference,
):
    missing = replace(
        reference,
        order_id=None,
        candidates=(),
        source="none",
    )

    result = guarded(
        inputs,
        missing,
    )

    assert result.blocked

    assert (
        "missing_reference_evidence"
        in result.violation_codes
    )


def test_inconsistent_candidates_block(
    inputs,
    reference,
):
    inconsistent = replace(
        reference,
        candidates=("R214", "R315"),
    )

    result = guarded(
        inputs,
        inconsistent,
    )

    assert result.blocked

    assert (
        "reference_candidates_mismatch"
        in result.violation_codes
    )


# -----------------------------------------
# Compiled plan integrity
# -----------------------------------------

def test_compiled_decision_without_plan_blocks(
    inputs,
    reference,
):
    malformed = PlanningDecision(
        outcome="compiled",
        reason="known_workflow",
        plan=None,
    )

    result = check_execution_consistency(
        inputs=inputs,
        reference=reference,
        decision=malformed,
    )

    assert result.blocked

    assert (
        "missing_compiled_plan"
        in result.violation_codes
    )


def test_unexpected_workflow_blocks(
    inputs,
    reference,
):
    original = guarded(
        inputs,
        reference,
    ).original_decision

    modified_plan = original.plan.model_copy(
        update={"workflow": "refund"}
    )

    modified = replace(
        original,
        plan=modified_plan,
    )

    result = check_execution_consistency(
        inputs=inputs,
        reference=reference,
        decision=modified,
    )

    assert result.blocked

    assert (
        "unsupported_compiled_workflow"
        in result.violation_codes
    )


def test_modified_plan_order_blocks(
    inputs,
    reference,
):
    original = guarded(
        inputs,
        reference,
    ).original_decision

    modified_plan = original.plan.model_copy(
        update={
            "slots": {"order_id": "R315"},
        }
    )

    modified = replace(
        original,
        plan=modified_plan,
    )

    result = check_execution_consistency(
        inputs=inputs,
        reference=reference,
        decision=modified,
    )

    assert result.blocked

    assert (
        "plan_reference_mismatch"
        in result.violation_codes
    )


def test_guard_preserves_original_compiled_plan(
    inputs,
    reference,
):
    contextual = replace(
        reference,
        source="context",
    )

    result = guarded(
        inputs,
        contextual,
    )

    assert result.blocked

    # Effective plan is removed.
    assert result.effective_decision.plan is None

    # Original plan remains available for analysis.
    assert (
        result.original_decision.outcome
        == "compiled"
    )

    assert (
        result.original_decision.plan.slots
        == {"order_id": "R214"}
    )
