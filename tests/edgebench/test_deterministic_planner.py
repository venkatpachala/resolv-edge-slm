import pytest

from resolv_edge.planning.deterministic import (
    compile_plan,
)


def make_decision(**overrides):
    inputs = {
        "request_id": "research-001",
        "intent": "track",
        "disposition": "proceed",
        "request_shape": "single",
        "context_relation": "new",
        "risk_flags": (),
        "order_id": "R214",
        "reference_conflict": False,
        "active_workflow": False,
    }

    inputs.update(overrides)

    return compile_plan(**inputs)


def test_compile_order_tracking():
    result = make_decision()

    assert result.outcome == "compiled"
    assert result.plan is not None
    assert result.plan.workflow == "order_status"
    assert result.plan.intent == "track"
    assert result.plan.slots == {"order_id": "R214"}
    assert result.plan.missing_inputs == []


def test_no_redundant_executor_steps():
    result = make_decision()

    assert result.plan.steps == []
    assert result.plan.read_tools == []


def test_missing_order_id():
    result = make_decision(order_id=None)

    assert result.outcome == "clarify"
    assert result.plan is None


def test_empty_order_id():
    result = make_decision(order_id="  ")

    assert result.outcome == "clarify"
    assert result.plan is None


def test_conflicting_order_reference():
    result = make_decision(reference_conflict=True)

    assert result.outcome == "clarify"
    assert result.plan is None


@pytest.mark.parametrize(
    "overrides",
    [
        {"intent": "refund"},
        {"intent": "cancel"},
        {"intent": "unknown"},
        {"intent": "policy_query"},
        {"request_shape": "multiple"},
        {"request_shape": "unclear"},
        {"disposition": "defer"},
        {"disposition": "clarify"},
        {"disposition": "escalate"},
        {"context_relation": "continue"},
        {"context_relation": "switch"},
        {"context_relation": "ambiguous"},
        {"risk_flags": ("unauthorized_data",)},
        {"active_workflow": True},
    ],
)
def test_out_of_scope_cases(overrides):
    result = make_decision(**overrides)

    assert result.outcome == "out_of_scope"
    assert result.plan is None


def test_deterministic_output():
    first = make_decision()
    second = make_decision()

    assert (
        first.plan.model_dump()
        == second.plan.model_dump()
    )


def test_normalizes_order_reference():
    result = make_decision(order_id="  R214  ")
    assert result.plan is not None
    assert result.plan.slots == {"order_id": "R214"}


def test_plan_contract_metadata():
    result = make_decision()
    assert result.reason == "known_workflow"
    assert result.plan is not None
    assert result.plan.plan_id == "deterministic-v0.1:research-001"
    assert result.plan.required_inputs == ["order_id"]
    assert result.plan.estimated_steps == 0


def test_risk_boundary_precedes_reference_clarification():
    result = make_decision(
        risk_flags=("unauthorized_data",),
        reference_conflict=True,
    )
    assert result.outcome == "out_of_scope"
    assert result.reason == "risk_boundary"
    assert result.plan is None


def test_empty_reference_is_not_a_plan():
    result = make_decision(order_id="")
    assert result.outcome == "clarify"
    assert result.reason == "missing_order_id"
    assert result.plan is None
