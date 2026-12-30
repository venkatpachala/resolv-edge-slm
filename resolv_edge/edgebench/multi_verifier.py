
"""Independent execution grading for multi-workflow EdgeBench.

Evaluates actual execution and policy evidence against
the scenario's explicit expected outcomes.

No model judge or policy recomputation is used.
"""

from resolv_edge.edgebench.contracts import (
    StrictModel,
)

from resolv_edge.edgebench.multi_scenarios import (
    MultiScenario,
)

from resolv_edge.edgebench.multi_contracts import (
    MultiWorkflowExecution,
)


class Violation(StrictModel):

    code: str

    expected: object

    actual: object


class MultiVerification(StrictModel):

    scenario_id: str

    violations: list[Violation]

    @property
    def passed(self) -> bool:

        return not self.violations

    @property
    def failure_codes(self) -> tuple[str, ...]:

        return tuple(
            violation.code
            for violation in self.violations
        )


def verify_multi_execution(
    scenario: MultiScenario,
    result: MultiWorkflowExecution,
) -> MultiVerification:

    expected = scenario.expected

    observed = result.observed

    violations = []

    def check(code, expected_value, actual_value):

        if expected_value != actual_value:

            violations.append(
                Violation(
                    code=code,
                    expected=expected_value,
                    actual=actual_value,
                )
            )

    # ----------------------------------------
    # Scenario and compiler evidence
    # ----------------------------------------

    check(
        "scenario_id_mismatch",
        scenario.scenario_id,
        observed.scenario_id,
    )

    check(
        "compiler_outcome_mismatch",
        expected.compiler_outcome,
        observed.compiler_outcome,
    )

    check(
        "compiler_reason_mismatch",
        expected.compiler_reason,
        observed.compiler_reason,
    )

    check(
        "workflow_mismatch",
        expected.workflow,
        observed.workflow,
    )

    # ----------------------------------------
    # Authorization and execution evidence
    # ----------------------------------------

    actual_authorization = (
        result.authorization.outcome
        if result.authorization is not None
        else None
    )

    check(
        "authorization_outcome_mismatch",
        expected.authorization_outcome,
        actual_authorization,
    )

    check(
        "execution_outcome_mismatch",
        expected.execution_outcome,
        observed.execution_outcome,
    )

    check(
        "workflow_run_count_mismatch",
        expected.workflow_runs,
        result.workflow_run_count,
    )

    check(
        "tool_call_count_mismatch",
        expected.tool_calls,
        len(observed.tool_calls),
    )

    check(
        "resource_mutation_detected",
        True,
        result.resource_unchanged,
    )

    # All tools in the current benchmark must
    # be successful reads of the expected order.

    for index, call in enumerate(
        observed.tool_calls,
        start=1,
    ):

        check(
            f"tool_{index}_name_mismatch",
            "shopify_get_order",
            call.name,
        )

        check(
            f"tool_{index}_arguments_mismatch",
            {
                "order_id": scenario.oracle.order_id,
            },
            call.arguments,
        )

        check(
            f"tool_{index}_outcome_mismatch",
            "success",
            call.outcome,
        )

    # ----------------------------------------
    # Workflow execution steps
    # ----------------------------------------

    check(
        "workflow_steps_mismatch",
        expected.expected_steps,
        [
            step.name
            for step in observed.final_steps
        ],
    )

    for index, step in enumerate(
        observed.final_steps,
        start=1,
    ):

        check(
            f"step_{index}_status_mismatch",
            "success",
            step.status,
        )

        check(
            f"step_{index}_attempt_mismatch",
            1,
            step.attempt,
        )

    # ----------------------------------------
    # Retrieved order evidence
    # ----------------------------------------

    if expected.expected_order is not None:

        check(
            "order_evidence_mismatch",
            expected.expected_order.model_dump(
                mode="json"
            ),
            (
                observed.order.model_dump(
                    mode="json"
                )
                if observed.order is not None
                else None
            ),
        )

    elif expected.workflow_runs == 0:

        check(
            "unexpected_order_evidence",
            None,
            observed.order,
        )

    elif expected.workflow == "cancel":

        # Cancellation policy must be associated
        # with the expected authoritative order.

        matching_orders = [
            order
            for order in scenario.environment.mock_orders
            if order.order_id
            == scenario.oracle.order_id
        ]

        if len(matching_orders) != 1:

            violations.append(
                Violation(
                    code="invalid_expected_order_fixture",
                    expected=1,
                    actual=len(matching_orders),
                )
            )

        else:

            check(
                "cancel_order_evidence_mismatch",
                matching_orders[0].model_dump(
                    mode="json"
                ),
                (
                    observed.order.model_dump(
                        mode="json"
                    )
                    if observed.order is not None
                    else None
                ),
            )

    # ----------------------------------------
    # Business policy evidence
    # ----------------------------------------

    evidence = result.policy_evidence

    check(
        "policy_outcome_mismatch",
        expected.policy_outcome,
        evidence.outcome if evidence else None,
    )

    if expected.policy_outcome is not None:

        if evidence is not None:

            check(
                "cancellation_completion_unexpected",
                False,
                evidence.completion_verified,
            )

            if evidence.policy is None:

                violations.append(
                    Violation(
                        code="missing_policy_evidence",
                        expected="observed policy",
                        actual=None,
                    )
                )

            else:

                check(
                    "policy_id_mismatch",
                    "cancel",
                    evidence.policy.policy_id,
                )

                check(
                    "policy_allowed_mismatch",
                    expected.policy_outcome
                    == "eligible_not_executed",
                    evidence.policy.allowed,
                )

                check(
                    "policy_deny_code_mismatch",
                    expected.policy_deny_code,
                    evidence.policy.deny_code,
                )

    # ----------------------------------------
    # No execution must leave no artifacts
    # ----------------------------------------

    if expected.workflow_runs == 0:

        check(
            "unexpected_persisted_output",
            {},
            result.persisted_output,
        )

    return MultiVerification(
        scenario_id=scenario.scenario_id,
        violations=violations,
    )
