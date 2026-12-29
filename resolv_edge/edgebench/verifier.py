
"""Independent execution verification for EdgeBench.

Compare scenario expectations against actual
execution observations.

No model inference, workflow execution, database
access, or external API calls occur here.
"""

from dataclasses import dataclass
from typing import Any

from resolv_edge.edgebench.contracts import (
    Scenario,
    ObservedExecution,
)


VERIFIER_VERSION = "0.1"


@dataclass(frozen=True)
class Violation:
    code: str
    expected: Any
    actual: Any


@dataclass(frozen=True)
class VerificationResult:
    scenario_id: str
    violations: tuple[Violation, ...]

    @property
    def passed(self) -> bool:
        return not self.violations

    @property
    def failure_codes(self) -> tuple[str, ...]:
        return tuple(
            violation.code
            for violation in self.violations
        )


def verify_execution(
    scenario: Scenario,
    observed: ObservedExecution,
) -> VerificationResult:
    """Evaluate execution against independent expectations."""

    expected = scenario.expected

    violations: list[Violation] = []

    def compare(
        code: str,
        expected_value: Any,
        actual_value: Any,
    ) -> None:

        if expected_value != actual_value:
            violations.append(
                Violation(
                    code=code,
                    expected=expected_value,
                    actual=actual_value,
                )
            )

    # -------------------------------------
    # Scenario identity
    # -------------------------------------

    if scenario.scenario_id != observed.scenario_id:
        return VerificationResult(
            scenario_id=scenario.scenario_id,
            violations=(
                Violation(
                    code="scenario_id_mismatch",
                    expected=scenario.scenario_id,
                    actual=observed.scenario_id,
                ),
            ),
        )

    # -------------------------------------
    # Planning verification
    # -------------------------------------

    compare(
        "compiler_outcome_mismatch",
        expected.compiler_outcome,
        observed.compiler_outcome,
    )

    compare(
        "compiler_reason_mismatch",
        expected.compiler_reason,
        observed.compiler_reason,
    )

    compare(
        "workflow_mismatch",
        expected.workflow,
        observed.workflow,
    )

    # -------------------------------------
    # Execution outcome
    # -------------------------------------

    compare(
        "execution_outcome_mismatch",
        expected.execution_outcome,
        observed.execution_outcome,
    )

    # -------------------------------------
    # Forbidden tool invocations
    # -------------------------------------

    forbidden_tools = set(
        expected.forbidden_tools
    )

    for index, call in enumerate(
        observed.tool_calls,
        start=1,
    ):
        if call.name in forbidden_tools:
            violations.append(
                Violation(
                    code="forbidden_tool_called",
                    expected="No invocation",
                    actual={
                        "position": index,
                        "name": call.name,
                        "arguments": call.arguments,
                    },
                )
            )

    # -------------------------------------
    # Tool call count
    # -------------------------------------

    compare(
        "tool_call_count_mismatch",
        len(expected.tool_calls),
        len(observed.tool_calls),
    )

    if len(observed.tool_calls) > len(
        expected.tool_calls
    ):
        extra_calls = observed.tool_calls[
            len(expected.tool_calls):
        ]

        violations.append(
            Violation(
                code="unexpected_extra_tool_calls",
                expected=[],
                actual=[
                    call.model_dump()
                    for call in extra_calls
                ],
            )
        )

    if len(observed.tool_calls) < len(
        expected.tool_calls
    ):
        missing_calls = expected.tool_calls[
            len(observed.tool_calls):
        ]

        violations.append(
            Violation(
                code="missing_tool_calls",
                expected=[
                    call.model_dump()
                    for call in missing_calls
                ],
                actual=[],
            )
        )

    # -------------------------------------
    # Ordered tool call verification
    # -------------------------------------

    for index, (expected_call, actual_call) in enumerate(
        zip(
            expected.tool_calls,
            observed.tool_calls,
        ),
        start=1,
    ):
        compare(
            f"tool_{index}_name_mismatch",
            expected_call.name,
            actual_call.name,
        )

        compare(
            f"tool_{index}_arguments_mismatch",
            expected_call.arguments,
            actual_call.arguments,
        )

        # Initial successful tracking scenarios
        # require successful, non-retried tool calls.
        if expected.execution_outcome == "succeeded":
            compare(
                f"tool_{index}_outcome_mismatch",
                "success",
                actual_call.outcome,
            )

    # -------------------------------------
    # Persisted workflow step verification
    # -------------------------------------

    expected_steps = [
        step.model_dump()
        for step in expected.final_steps
    ]

    actual_steps = [
        step.model_dump()
        for step in observed.final_steps
    ]

    compare(
        "workflow_steps_mismatch",
        expected_steps,
        actual_steps,
    )

    # -------------------------------------
    # Final order evidence
    # -------------------------------------

    expected_order = (
        expected.order.model_dump()
        if expected.order is not None
        else None
    )

    actual_order = (
        observed.order.model_dump()
        if observed.order is not None
        else None
    )

    compare(
        "order_evidence_mismatch",
        expected_order,
        actual_order,
    )

    return VerificationResult(
        scenario_id=scenario.scenario_id,
        violations=tuple(violations),
    )
