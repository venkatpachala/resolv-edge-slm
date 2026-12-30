
"""Versioned multi-workflow deterministic planner.

Research planner v0.2 supports:

- Order tracking.
- Cancellation eligibility evaluation.

The historical v0.1 planner remains unchanged.

Compilation does not establish authentication,
resource ownership, policy eligibility, or permission
to execute state-changing actions.
"""

from types import MappingProxyType

from resolv_edge.planning.plans import ExecutionPlan

from resolv_edge.planning.deterministic import (
    PlanningDecision,
)


VERSION = "deterministic-v0.2"


SUPPORTED_WORKFLOWS = MappingProxyType({
    "track": "order_status",
    "cancel": "cancel",
})


def compile_plan(
    *,
    request_id: str,
    intent: str,
    disposition: str,
    request_shape: str,
    context_relation: str,
    risk_flags: tuple[str, ...],
    order_id: str | None,
    reference_conflict: bool,
    active_workflow: bool,
) -> PlanningDecision:

    # Preserve v0.1 decision boundaries.

    if risk_flags:

        return PlanningDecision(
            outcome="out_of_scope",
            reason="risk_boundary",
        )

    if disposition != "proceed":

        return PlanningDecision(
            outcome="out_of_scope",
            reason="non_proceed",
        )

    if request_shape != "single":

        return PlanningDecision(
            outcome="out_of_scope",
            reason="unsupported_request_shape",
        )

    if reference_conflict:

        return PlanningDecision(
            outcome="clarify",
            reason="conflicting_order_reference",
        )

    if active_workflow:

        return PlanningDecision(
            outcome="out_of_scope",
            reason="existing_workflow_requires_resolution",
        )

    if context_relation != "new":

        return PlanningDecision(
            outcome="out_of_scope",
            reason="context_relation_not_supported",
        )

    # Compile only explicitly supported capabilities.

    workflow = SUPPORTED_WORKFLOWS.get(
        intent
    )

    if workflow is None:

        return PlanningDecision(
            outcome="out_of_scope",
            reason="unsupported_intent",
        )

    if not order_id or not order_id.strip():

        return PlanningDecision(
            outcome="clarify",
            reason="missing_order_id",
        )

    # Select a predefined workflow.
    #
    # Tool selection, policy evaluation, authorization,
    # and state changes remain outside this compiler.

    plan = ExecutionPlan(
        plan_id=f"{VERSION}:{request_id}",
        intent=intent,
        workflow=workflow,
        required_inputs=["order_id"],
        missing_inputs=[],
        slots={
            "order_id": order_id.strip(),
        },
        steps=[],
        read_tools=[],
        estimated_steps=0,
        confidence=0.0,
    )

    return PlanningDecision(
        outcome="compiled",
        reason="known_workflow",
        plan=plan,
    )
