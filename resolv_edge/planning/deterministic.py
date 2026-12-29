"""Research-only deterministic planner baseline."""

from dataclasses import dataclass

from resolv_edge.planning.plans import ExecutionPlan


VERSION = "deterministic-v0.1"


@dataclass(frozen=True)
class PlanningDecision:
    outcome: str
    reason: str
    plan: ExecutionPlan | None = None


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

    # This baseline cannot authorize actions.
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

    # First experiment: tracking only.
    if intent != "track":
        return PlanningDecision(
            outcome="out_of_scope",
            reason="unsupported_intent",
        )

    if not order_id or not order_id.strip():
        return PlanningDecision(
            outcome="clarify",
            reason="missing_order_id",
        )

    plan = ExecutionPlan(
        plan_id=f"{VERSION}:{request_id}",
        intent="track",
        workflow="order_status",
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
