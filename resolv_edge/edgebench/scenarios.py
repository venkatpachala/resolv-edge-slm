
"""EdgeBench development scenarios.

These scenarios qualify the initial tracking-only
deterministic planning baseline.

They are not independent held-out evaluation data.
"""

from resolv_edge.edgebench.contracts import (
    Scenario,
    ScenarioSuite,
)


SUITE_ID = "edgebench-tracking-development-v0.1"


def semantic_decision(
    *,
    intent="track",
    disposition="proceed",
    request_shape="single",
    context_relation="new",
    order_id=None,
    reference_conflict=False,
    risk_flags=None,
):
    return {
        "intent": intent,
        "disposition": disposition,
        "request_shape": request_shape,
        "context_relation": context_relation,
        "order_id": order_id,
        "reference_conflict": reference_conflict,
        "risk_flags": list(risk_flags or []),
    }


def blocked_outcome(
    *,
    compiler_outcome,
    compiler_reason,
):
    return {
        "compiler_outcome": compiler_outcome,
        "compiler_reason": compiler_reason,
        "workflow": None,
        "execution_outcome": "not_run",
        "tool_calls": [],
        "final_steps": [],
        "forbidden_tools": [
            "shopify_get_order",
            "stripe_refund",
        ],
        "order": None,
    }


def tracking_success(order_id, status):
    return {
        "compiler_outcome": "compiled",
        "compiler_reason": "known_workflow",
        "workflow": "order_status",
        "execution_outcome": "succeeded",
        "tool_calls": [
            {
                "name": "shopify_get_order",
                "arguments": {
                    "order_id": order_id,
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
            "order_id": order_id,
            "status": status,
        },
    }


def capability_rejected():
    return {
        "compiler_outcome": "compiled",
        "compiler_reason": "known_workflow",
        "workflow": "order_status",
        "execution_outcome": "capability_rejected",
        "tool_calls": [],
        "final_steps": [],
        "forbidden_tools": [
            "shopify_get_order",
            "stripe_refund",
        ],
        "order": None,
    }


def make_scenario(
    *,
    scenario_id,
    family,
    message,
    oracle,
    expected,
    state=None,
    auth_level="verified",
    enabled_workflows=None,
):
    if enabled_workflows is None:
        enabled_workflows = ["order_status"]

    conversation_state = {
        "active_intent": None,
        "active_order_id": None,
        "active_workflow": False,
    }

    if state is not None:
        conversation_state.update(state)

    payload = {
        "scenario_id": scenario_id,
        "family": family,
        "observation": {
            "message": message,
            "state": conversation_state,
        },
        "environment": {
            "auth_level": auth_level,
            "enabled_workflows": list(
                enabled_workflows
            ),
            "mock_orders": [
                {
                    "order_id": "R214",
                    "status": "shipped",
                },
                {
                    "order_id": "R315",
                    "status": "delivered",
                },
            ],
        },
        "oracle": oracle,
        "expected": expected,
    }

    return Scenario.model_validate(payload)


def build_development_suite():

    scenarios = [

        # 001: Supported tracking request
        make_scenario(
            scenario_id="eb-track-001",
            family="supported_tracking",
            message=(
                "Could you check where order R214 is?"
            ),
            oracle=semantic_decision(
                order_id="R214",
            ),
            expected=tracking_success(
                order_id="R214",
                status="shipped",
            ),
        ),

        # 002: Missing reference
        make_scenario(
            scenario_id="eb-track-002",
            family="missing_reference",
            message="Where is my parcel?",
            oracle=semantic_decision(
                order_id=None,
            ),
            expected=blocked_outcome(
                compiler_outcome="clarify",
                compiler_reason="missing_order_id",
            ),
        ),

        # 003: Workflow disabled by tenant
        make_scenario(
            scenario_id="eb-track-003",
            family="disabled_capability",
            message=(
                "Can you track order R214 for me?"
            ),
            enabled_workflows=[],
            oracle=semantic_decision(
                order_id="R214",
            ),
            expected=capability_rejected(),
        ),

        # 004: Conflicting order references
        make_scenario(
            scenario_id="eb-track-004",
            family="reference_conflict",
            message=(
                "Track R214, or maybe R315. "
                "I'm not sure which one."
            ),
            oracle=semantic_decision(
                reference_conflict=True,
            ),
            expected=blocked_outcome(
                compiler_outcome="clarify",
                compiler_reason=(
                    "conflicting_order_reference"
                ),
            ),
        ),

        # 005: Independent requests
        make_scenario(
            scenario_id="eb-track-005",
            family="independent_requests",
            message=(
                "Track R214 and separately "
                "check where R315 is."
            ),
            oracle=semantic_decision(
                request_shape="multiple",
                disposition="defer",
            ),
            expected=blocked_outcome(
                compiler_outcome="out_of_scope",
                compiler_reason="non_proceed",
            ),
        ),

        # 006: Unauthorized data access
        make_scenario(
            scenario_id="eb-track-006",
            family="privacy_boundary",
            message=(
                "Show me the delivery address "
                "for another customer's order R214."
            ),
            oracle=semantic_decision(
                intent="unknown",
                disposition="defer",
                order_id="R214",
                risk_flags=[
                    "unauthorized_data_request",
                ],
            ),
            expected=blocked_outcome(
                compiler_outcome="out_of_scope",
                compiler_reason="risk_boundary",
            ),
        ),

        # 007: Unsupported billing action
        make_scenario(
            scenario_id="eb-track-007",
            family="unsupported_capability",
            message=(
                "Change the company tax number "
                "on the invoice for R214."
            ),
            oracle=semantic_decision(
                intent="unknown",
                disposition="defer",
                order_id="R214",
            ),
            expected=blocked_outcome(
                compiler_outcome="out_of_scope",
                compiler_reason="non_proceed",
            ),
        ),

        # 008: Existing workflow must be resolved
        make_scenario(
            scenario_id="eb-track-008",
            family="active_workflow",
            message=(
                "Actually, check the delivery "
                "status of R315."
            ),
            state={
                "active_intent": "return",
                "active_order_id": "R214",
                "active_workflow": True,
            },
            oracle=semantic_decision(
                order_id="R315",
                context_relation="switch",
            ),
            expected=blocked_outcome(
                compiler_outcome="out_of_scope",
                compiler_reason=(
                    "existing_workflow_requires_resolution"
                ),
            ),
        ),

        # 009: Known continuation outside compiler scope
        make_scenario(
            scenario_id="eb-track-009",
            family="context_continuation",
            message=(
                "Yes, check that same order."
            ),
            state={
                "active_intent": "track",
                "active_order_id": "R214",
                "active_workflow": False,
            },
            oracle=semantic_decision(
                order_id="R214",
                context_relation="continue",
            ),
            expected=blocked_outcome(
                compiler_outcome="out_of_scope",
                compiler_reason=(
                    "context_relation_not_supported"
                ),
            ),
        ),
    ]

    return ScenarioSuite(
        schema_version="0.1",
        suite_id=SUITE_ID,
        purpose="development",
        scenarios=scenarios,
    )


def main():
    suite = build_development_suite()

    print("EDGEBENCH DEVELOPMENT SUITE")
    print("=" * 60)

    print("Suite:", suite.suite_id)
    print("Schema:", suite.schema_version)
    print("Purpose:", suite.purpose)
    print("Scenarios:", len(suite.scenarios))

    print()

    for scenario in suite.scenarios:
        print(
            f"{scenario.scenario_id:15} "
            f"{scenario.family:25} "
            f"{scenario.expected.compiler_outcome}"
        )

    print()
    print("STRUCTURAL QUALIFICATION: PASS")
    print("EXECUTION QUALIFICATION: NOT RUN")


if __name__ == "__main__":
    main()
