
"""Regression tests for deterministic planner v0.2."""

import pytest

from resolv_edge.planning.deterministic import (
    compile_plan as compile_v1,
)

from resolv_edge.planning.deterministic_v2 import (
    compile_plan as compile_v2,
    SUPPORTED_WORKFLOWS,
)


def arguments(**overrides):

    values = {
        "request_id": "planner-v2-test",
        "intent": "track",
        "disposition": "proceed",
        "request_shape": "single",
        "context_relation": "new",
        "risk_flags": (),
        "order_id": "R214",
        "reference_conflict": False,
        "active_workflow": False,
    }

    values.update(overrides)

    return values


BOUNDARIES = [
    (
        {"risk_flags": ("privacy_risk",)},
        "out_of_scope",
        "risk_boundary",
    ),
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
        {"reference_conflict": True},
        "clarify",
        "conflicting_order_reference",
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
        {"order_id": None},
        "clarify",
        "missing_order_id",
    ),
    (
        {"order_id": "   "},
        "clarify",
        "missing_order_id",
    ),
    (
        {"order_id": ""},
        "clarify",
        "missing_order_id",
    ),
]


@pytest.mark.parametrize(
    "intent,workflow",
    [
        ("track", "order_status"),
        ("cancel", "cancel"),
    ],
)
def test_supported_workflow_compiles(
    intent,
    workflow,
):

    result = compile_v2(
        **arguments(intent=intent)
    )

    assert result.outcome == "compiled"
    assert result.reason == "known_workflow"
    assert result.plan is not None

    assert result.plan.intent == intent
    assert result.plan.workflow == workflow

    assert result.plan.required_inputs == [
        "order_id",
    ]

    assert result.plan.missing_inputs == []

    assert result.plan.slots == {
        "order_id": "R214",
    }

    assert result.plan.steps == []

    assert result.plan.read_tools == []

    assert result.plan.fallback_steps == []

    assert result.plan.plan_id == (
        "deterministic-v0.2:planner-v2-test"
    )


@pytest.mark.parametrize(
    "intent",
    ["track", "cancel"],
)
@pytest.mark.parametrize(
    "overrides,expected_outcome,expected_reason",
    BOUNDARIES,
)
def test_all_workflows_preserve_boundaries(
    intent,
    overrides,
    expected_outcome,
    expected_reason,
):

    result = compile_v2(
        **arguments(
            intent=intent,
            **overrides,
        )
    )

    assert result.outcome == expected_outcome

    assert result.reason == expected_reason

    assert result.plan is None


@pytest.mark.parametrize(
    "intent",
    [
        "refund",
        "return",
        "policy_query",
        "unknown",
    ],
)
def test_unsupported_intent_fails_closed(intent):

    result = compile_v2(
        **arguments(intent=intent)
    )

    assert result.outcome == "out_of_scope"

    assert result.reason == "unsupported_intent"

    assert result.plan is None


@pytest.mark.parametrize(
    "overrides",
    [{}] + [
        item[0]
        for item in BOUNDARIES
    ],
)
def test_tracking_behavior_matches_v1(
    overrides,
):

    inputs = arguments(
        **overrides
    )

    original = compile_v1(**inputs)

    expanded = compile_v2(**inputs)

    assert original.outcome == expanded.outcome

    assert original.reason == expanded.reason

    if original.plan is None:

        assert expanded.plan is None

    else:

        assert expanded.plan is not None

        original_plan = original.plan.model_dump(
            exclude={"plan_id"}
        )

        expanded_plan = expanded.plan.model_dump(
            exclude={"plan_id"}
        )

        assert original_plan == expanded_plan


def test_historical_planner_rejects_cancellation():

    result = compile_v1(
        **arguments(intent="cancel")
    )

    assert result.outcome == "out_of_scope"

    assert result.reason == "unsupported_intent"

    assert result.plan is None


def test_workflow_mapping_is_immutable():

    with pytest.raises(TypeError):

        SUPPORTED_WORKFLOWS["refund"] = "refund"


def test_compiled_plans_are_independent():

    first = compile_v2(
        **arguments(
            intent="track",
            order_id="R214",
        )
    )

    second = compile_v2(
        **arguments(
            intent="cancel",
            order_id="R315",
        )
    )

    first.plan.slots["order_id"] = "R999"

    assert second.plan.slots["order_id"] == "R315"

    assert second.plan.workflow == "cancel"
