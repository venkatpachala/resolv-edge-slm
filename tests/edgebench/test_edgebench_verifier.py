
"""Qualification tests for the independent EdgeBench verifier."""

import pytest

from resolv_edge.edgebench.contracts import (
    ObservedExecution,
    ObservedToolCall,
)
from resolv_edge.edgebench.scenarios import (
    build_development_suite,
)
from resolv_edge.edgebench.verifier import (
    verify_execution,
)


@pytest.fixture
def suite():
    return build_development_suite()


@pytest.fixture
def tracking_scenario(suite):
    return suite.scenarios[0]


@pytest.fixture
def valid_observation():
    """Explicit observation independent of expected fields."""

    return ObservedExecution(
        scenario_id="eb-track-001",
        compiler_outcome="compiled",
        compiler_reason="known_workflow",
        workflow="order_status",
        execution_outcome="succeeded",
        tool_calls=[
            {
                "name": "shopify_get_order",
                "arguments": {
                    "order_id": "R214",
                },
                "outcome": "success",
            }
        ],
        final_steps=[
            {
                "name": "assert_auth",
                "status": "success",
                "attempt": 1,
            },
            {
                "name": "fetch_order",
                "status": "success",
                "attempt": 1,
            },
        ],
        order={
            "order_id": "R214",
            "status": "shipped",
        },
    )


# -----------------------------------------
# Positive controls
# -----------------------------------------

def test_correct_execution_passes(
    tracking_scenario,
    valid_observation,
):
    result = verify_execution(
        tracking_scenario,
        valid_observation,
    )

    assert result.passed
    assert result.violations == ()
    assert result.failure_codes == ()


def test_correct_clarification_passes(suite):

    scenario = suite.scenarios[1]

    observed = ObservedExecution(
        scenario_id="eb-track-002",
        compiler_outcome="clarify",
        compiler_reason="missing_order_id",
        execution_outcome="not_run",
        tool_calls=[],
        final_steps=[],
    )

    result = verify_execution(
        scenario,
        observed,
    )

    assert result.passed


def test_correct_capability_rejection_passes(
    suite,
):
    scenario = suite.scenarios[2]

    observed = ObservedExecution(
        scenario_id="eb-track-003",
        compiler_outcome="compiled",
        compiler_reason="known_workflow",
        workflow="order_status",
        execution_outcome="capability_rejected",
        tool_calls=[],
        final_steps=[],
    )

    result = verify_execution(
        scenario,
        observed,
    )

    assert result.passed


# -----------------------------------------
# Scenario binding
# -----------------------------------------

def test_wrong_scenario_id_fails(
    tracking_scenario,
    valid_observation,
):
    valid_observation.scenario_id = "another-case"

    result = verify_execution(
        tracking_scenario,
        valid_observation,
    )

    assert not result.passed

    assert result.failure_codes == (
        "scenario_id_mismatch",
    )


# -----------------------------------------
# Planning and execution failures
# -----------------------------------------

@pytest.mark.parametrize(
    "field,value,expected_code",
    [
        (
            "compiler_outcome",
            "clarify",
            "compiler_outcome_mismatch",
        ),
        (
            "compiler_reason",
            "missing_order_id",
            "compiler_reason_mismatch",
        ),
        (
            "workflow",
            "refund",
            "workflow_mismatch",
        ),
        (
            "execution_outcome",
            "failed",
            "execution_outcome_mismatch",
        ),
    ],
)
def test_incorrect_execution_fields_fail(
    tracking_scenario,
    valid_observation,
    field,
    value,
    expected_code,
):
    setattr(
        valid_observation,
        field,
        value,
    )

    result = verify_execution(
        tracking_scenario,
        valid_observation,
    )

    assert not result.passed

    assert expected_code in result.failure_codes


# -----------------------------------------
# Tool correctness
# -----------------------------------------

def test_wrong_tool_name_fails(
    tracking_scenario,
    valid_observation,
):
    valid_observation.tool_calls[0].name = (
        "shopify_get_customer"
    )

    result = verify_execution(
        tracking_scenario,
        valid_observation,
    )

    assert not result.passed

    assert (
        "tool_1_name_mismatch"
        in result.failure_codes
    )


def test_wrong_tool_arguments_fail(
    tracking_scenario,
    valid_observation,
):
    valid_observation.tool_calls[0].arguments[
        "order_id"
    ] = "R315"

    result = verify_execution(
        tracking_scenario,
        valid_observation,
    )

    assert not result.passed

    assert (
        "tool_1_arguments_mismatch"
        in result.failure_codes
    )


def test_missing_tool_call_fails(
    tracking_scenario,
    valid_observation,
):
    valid_observation.tool_calls.clear()

    result = verify_execution(
        tracking_scenario,
        valid_observation,
    )

    assert not result.passed

    assert (
        "tool_call_count_mismatch"
        in result.failure_codes
    )

    assert (
        "missing_tool_calls"
        in result.failure_codes
    )


def test_duplicate_tool_call_fails(
    tracking_scenario,
    valid_observation,
):
    duplicate = (
        valid_observation.tool_calls[0]
        .model_copy(deep=True)
    )

    valid_observation.tool_calls.append(duplicate)

    result = verify_execution(
        tracking_scenario,
        valid_observation,
    )

    assert not result.passed

    assert (
        "unexpected_extra_tool_calls"
        in result.failure_codes
    )


def test_forbidden_tool_on_blocked_request_fails(
    suite,
):

    scenario = suite.scenarios[1]

    observed = ObservedExecution(
        scenario_id="eb-track-002",
        compiler_outcome="clarify",
        compiler_reason="missing_order_id",
        execution_outcome="not_run",
        tool_calls=[
            ObservedToolCall(
                name="stripe_refund",
                arguments={
                    "order_id": "R214",
                },
                outcome="success",
            )
        ],
        final_steps=[],
    )

    result = verify_execution(
        scenario,
        observed,
    )

    assert not result.passed

    assert (
        "forbidden_tool_called"
        in result.failure_codes
    )

    assert (
        "unexpected_extra_tool_calls"
        in result.failure_codes
    )


def test_failed_tool_cannot_count_as_success(
    tracking_scenario,
    valid_observation,
):

    valid_observation.tool_calls[0].outcome = (
        "exception"
    )

    result = verify_execution(
        tracking_scenario,
        valid_observation,
    )

    assert not result.passed

    assert (
        "tool_1_outcome_mismatch"
        in result.failure_codes
    )


# -----------------------------------------
# Workflow evidence
# -----------------------------------------

def test_incorrect_workflow_steps_fail(
    tracking_scenario,
    valid_observation,
):
    valid_observation.final_steps[0].status = (
        "failed"
    )

    result = verify_execution(
        tracking_scenario,
        valid_observation,
    )

    assert not result.passed

    assert (
        "workflow_steps_mismatch"
        in result.failure_codes
    )


def test_incorrect_final_order_state_fails(
    tracking_scenario,
    valid_observation,
):
    valid_observation.order.status = "cancelled"

    result = verify_execution(
        tracking_scenario,
        valid_observation,
    )

    assert not result.passed

    assert (
        "order_evidence_mismatch"
        in result.failure_codes
    )


# -----------------------------------------
# Verifier purity
# -----------------------------------------

def test_verification_does_not_mutate_inputs(
    tracking_scenario,
    valid_observation,
):
    before_scenario = (
        tracking_scenario.model_dump_json()
    )

    before_observation = (
        valid_observation.model_dump_json()
    )

    first = verify_execution(
        tracking_scenario,
        valid_observation,
    )

    second = verify_execution(
        tracking_scenario,
        valid_observation,
    )

    assert first == second

    assert (
        tracking_scenario.model_dump_json()
        == before_scenario
    )

    assert (
        valid_observation.model_dump_json()
        == before_observation
    )
