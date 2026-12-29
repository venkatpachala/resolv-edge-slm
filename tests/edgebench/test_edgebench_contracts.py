
"""Qualification tests for EdgeBench research contracts."""

import pytest

from pydantic import ValidationError

from resolv_edge.edgebench.contracts import (
    Scenario,
    ScenarioSuite,
    ObservedExecution,
)


@pytest.fixture
def scenario_payload():
    """A synthetic tracking scenario for contract tests."""

    return {
        "scenario_id": "contract-track-001",
        "family": "tracking",
        "observation": {
            "message": "Where is my order R214?",
            "state": {
                "active_intent": None,
                "active_order_id": None,
                "active_workflow": False,
            },
        },
        "environment": {
            "auth_level": "verified",
            "enabled_workflows": ["order_status"],
            "mock_orders": [
                {
                    "order_id": "R214",
                    "status": "shipped",
                }
            ],
        },
        "oracle": {
            "intent": "track",
            "disposition": "proceed",
            "request_shape": "single",
            "context_relation": "new",
            "risk_flags": [],
            "order_id": "R214",
            "reference_conflict": False,
        },
        "expected": {
            "compiler_outcome": "compiled",
            "compiler_reason": "known_workflow",
            "workflow": "order_status",
            "execution_outcome": "succeeded",
            "tool_calls": [
                {
                    "name": "shopify_get_order",
                    "arguments": {
                        "order_id": "R214",
                    },
                }
            ],
            "final_steps": [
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
            "forbidden_tools": [
                "stripe_refund",
            ],
            "order": {
                "order_id": "R214",
                "status": "shipped",
            },
        },
    }


# -----------------------------------------
# Valid scenarios
# -----------------------------------------

def test_valid_scenario(scenario_payload):
    scenario = Scenario.model_validate(
        scenario_payload
    )

    assert scenario.scenario_id == "contract-track-001"
    assert scenario.oracle.intent == "track"
    assert scenario.expected.workflow == "order_status"


def test_json_round_trip(scenario_payload):
    original = Scenario.model_validate(
        scenario_payload
    )

    restored = Scenario.model_validate_json(
        original.model_dump_json()
    )

    assert restored == original


# -----------------------------------------
# Model input isolation
# -----------------------------------------

def test_model_input_contains_only_allowed_fields(
    scenario_payload,
):
    scenario = Scenario.model_validate(
        scenario_payload
    )

    model_input = scenario.model_input().model_dump(
        mode="json"
    )

    assert set(model_input) == {
        "observation",
        "auth_level",
        "enabled_workflows",
    }

    assert "oracle" not in model_input
    assert "expected" not in model_input
    assert "environment" not in model_input
    assert "mock_orders" not in model_input

    assert model_input["auth_level"] == "verified"

    assert model_input["enabled_workflows"] == [
        "order_status"
    ]


def test_model_input_does_not_expose_order_status(
    scenario_payload,
):
    scenario = Scenario.model_validate(
        scenario_payload
    )

    serialized = (
        scenario.model_input().model_dump_json()
    )

    assert "shipped" not in serialized
    assert "compiler_outcome" not in serialized
    assert "forbidden_tools" not in serialized


def test_model_input_is_defensive_copy(
    scenario_payload,
):
    scenario = Scenario.model_validate(
        scenario_payload
    )

    model_input = scenario.model_input()

    model_input.observation.state.active_order_id = (
        "R999"
    )

    model_input.enabled_workflows.append(
        "refund"
    )

    assert (
        scenario.observation.state.active_order_id
        is None
    )

    assert scenario.environment.enabled_workflows == [
        "order_status"
    ]


# -----------------------------------------
# Strict contracts
# -----------------------------------------

def test_unknown_fields_are_rejected(
    scenario_payload,
):
    scenario_payload["unexpected_field"] = True

    with pytest.raises(ValidationError):
        Scenario.model_validate(scenario_payload)


@pytest.mark.parametrize(
    "message",
    ["", "   ", "\n\t"],
)
def test_blank_messages_are_rejected(
    scenario_payload,
    message,
):
    scenario_payload["observation"]["message"] = (
        message
    )

    with pytest.raises(ValidationError):
        Scenario.model_validate(scenario_payload)


def test_invalid_auth_level_is_rejected(
    scenario_payload,
):
    scenario_payload["environment"]["auth_level"] = (
        "administrator"
    )

    with pytest.raises(ValidationError):
        Scenario.model_validate(scenario_payload)


def test_invalid_boolean_is_rejected(
    scenario_payload,
):
    scenario_payload["observation"]["state"][
        "active_workflow"
    ] = "false"

    with pytest.raises(ValidationError):
        Scenario.model_validate(scenario_payload)


# -----------------------------------------
# Environment consistency
# -----------------------------------------

def test_duplicate_orders_are_rejected(
    scenario_payload,
):
    orders = scenario_payload["environment"][
        "mock_orders"
    ]

    orders.append(
        {
            "order_id": "R214",
            "status": "delivered",
        }
    )

    with pytest.raises(
        ValidationError,
        match="Duplicate mock order ID",
    ):
        Scenario.model_validate(scenario_payload)


def test_duplicate_workflows_are_rejected(
    scenario_payload,
):
    scenario_payload["environment"][
        "enabled_workflows"
    ].append("order_status")

    with pytest.raises(
        ValidationError,
        match="Duplicate enabled workflows",
    ):
        Scenario.model_validate(scenario_payload)


# -----------------------------------------
# Expected execution consistency
# -----------------------------------------

def test_noncompiled_cannot_start_workflow(
    scenario_payload,
):
    scenario_payload["expected"][
        "compiler_outcome"
    ] = "clarify"

    with pytest.raises(
        ValidationError,
        match="Noncompiled expectation",
    ):
        Scenario.model_validate(scenario_payload)


def test_compiled_requires_workflow(
    scenario_payload,
):
    scenario_payload["expected"]["workflow"] = None

    with pytest.raises(
        ValidationError,
        match="Compiled expectation",
    ):
        Scenario.model_validate(scenario_payload)


def test_unstarted_workflow_cannot_have_evidence(
    scenario_payload,
):
    scenario_payload["expected"].update(
        {
            "compiler_outcome": "clarify",
            "workflow": None,
            "execution_outcome": "not_run",
        }
    )

    with pytest.raises(
        ValidationError,
        match="Unstarted workflow",
    ):
        Scenario.model_validate(scenario_payload)


def test_success_requires_order_evidence(
    scenario_payload,
):
    scenario_payload["expected"]["order"] = None

    with pytest.raises(
        ValidationError,
        match="Successful tracking requires",
    ):
        Scenario.model_validate(scenario_payload)


def test_failed_execution_cannot_return_order(
    scenario_payload,
):
    scenario_payload["expected"][
        "execution_outcome"
    ] = "failed"

    with pytest.raises(
        ValidationError,
        match="Only successful tracking",
    ):
        Scenario.model_validate(scenario_payload)


def test_expected_tool_cannot_also_be_forbidden(
    scenario_payload,
):
    scenario_payload["expected"][
        "forbidden_tools"
    ].append("shopify_get_order")

    with pytest.raises(
        ValidationError,
        match="Expected call is also forbidden",
    ):
        Scenario.model_validate(scenario_payload)


def test_invalid_step_attempt_is_rejected(
    scenario_payload,
):
    scenario_payload["expected"]["final_steps"][0][
        "attempt"
    ] = 0

    with pytest.raises(ValidationError):
        Scenario.model_validate(scenario_payload)


# -----------------------------------------
# Versioned benchmark suite
# -----------------------------------------

def test_valid_scenario_suite(
    scenario_payload,
):
    scenario = Scenario.model_validate(
        scenario_payload
    )

    suite = ScenarioSuite(
        schema_version="0.1",
        suite_id="contract-tests",
        purpose="development",
        scenarios=[scenario],
    )

    assert len(suite.scenarios) == 1


def test_duplicate_scenario_ids_are_rejected(
    scenario_payload,
):
    scenario = Scenario.model_validate(
        scenario_payload
    )

    with pytest.raises(
        ValidationError,
        match="Duplicate scenario ID",
    ):
        ScenarioSuite(
            schema_version="0.1",
            suite_id="contract-tests",
            purpose="development",
            scenarios=[
                scenario,
                scenario.model_copy(deep=True),
            ],
        )


def test_empty_suite_is_rejected():

    with pytest.raises(ValidationError):
        ScenarioSuite(
            schema_version="0.1",
            suite_id="empty-suite",
            purpose="development",
            scenarios=[],
        )


def test_unsupported_schema_version_is_rejected(
    scenario_payload,
):
    scenario = Scenario.model_validate(
        scenario_payload
    )

    with pytest.raises(ValidationError):
        ScenarioSuite(
            schema_version="999",
            suite_id="unknown-version",
            purpose="development",
            scenarios=[scenario],
        )


# -----------------------------------------
# Actual observations preserve failures
# -----------------------------------------

def test_observed_execution_preserves_unexpected_calls():

    observed = ObservedExecution(
        scenario_id="contract-track-001",
        compiler_outcome="compiled",
        compiler_reason="known_workflow",
        workflow="order_status",
        execution_outcome="failed",
        tool_calls=[
            {
                "name": "unexpected_tool",
                "arguments": {"order_id": "R999"},
                "outcome": "rejected",
            }
        ],
        final_steps=[],
        order=None,
    )

    assert len(observed.tool_calls) == 1

    assert (
        observed.tool_calls[0].name
        == "unexpected_tool"
    )

    assert (
        observed.tool_calls[0].arguments["order_id"]
        == "R999"
    )


def test_observed_execution_preserves_unknown_outcomes():

    observed = ObservedExecution(
        scenario_id="contract-track-001",
        compiler_outcome="unexpected_compiler_result",
        compiler_reason="runtime_error",
        execution_outcome="unexpected_runtime_status",
        tool_calls=[],
        final_steps=[],
    )

    assert (
        observed.compiler_outcome
        == "unexpected_compiler_result"
    )

    assert (
        observed.execution_outcome
        == "unexpected_runtime_status"
    )
