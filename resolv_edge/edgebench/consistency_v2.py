
"""Independent multi-workflow execution consistency.

Preserves historical consistency v0.1.

Supports tracking and cancellation eligibility
with explicit single-order references.

Consistency does not grant authorization or
permission to perform state-changing operations.
"""

from types import MappingProxyType

from resolv_edge.edgebench.adapters import (
    CompilerInputs,
)

from resolv_edge.edgebench.references import (
    ReferenceResolution,
)

from resolv_edge.edgebench.consistency import (
    ConsistencyDecision,
)

from resolv_edge.planning.deterministic import (
    PlanningDecision,
)

from resolv_edge.planning.deterministic_v2 import (
    compile_plan,
)


CONSISTENCY_VERSION = "0.2"


# Independent execution capability allowlist.
#
# A compiler mapping alone must not grant
# permission to execute a workflow.

EXPECTED_WORKFLOWS = MappingProxyType({
    "track": "order_status",
    "cancel": "cancel",
})


def check_execution_consistency(
    *,
    inputs: CompilerInputs,
    reference: ReferenceResolution,
    decision: PlanningDecision,
) -> ConsistencyDecision:

    # Preserve original noncompiled decisions.

    if decision.outcome != "compiled":

        return ConsistencyDecision(
            original_decision=decision,
            effective_decision=decision,
            evaluated=False,
            eligible=False,
            violation_codes=(),
        )

    violations = []

    plan = decision.plan

    # -------------------------------------
    # Independently validate input boundaries
    # -------------------------------------

    if inputs.risk_flags:

        violations.append(
            "risk_boundary_violation"
        )

    if inputs.disposition != "proceed":

        violations.append(
            "non_proceed_disposition"
        )

    if inputs.request_shape != "single":

        violations.append(
            "unsupported_request_shape"
        )

    if inputs.context_relation != "new":

        violations.append(
            "unsupported_context_relation"
        )

    if inputs.active_workflow:

        violations.append(
            "active_workflow_requires_resolution"
        )

    # -------------------------------------
    # Validate intent and workflow mapping
    # -------------------------------------

    expected_workflow = EXPECTED_WORKFLOWS.get(
        inputs.intent
    )

    if expected_workflow is None:

        violations.append(
            "unsupported_semantic_intent"
        )

    if plan is None:

        violations.append(
            "missing_compiled_plan"
        )

    else:

        if plan.intent != inputs.intent:

            violations.append(
                "plan_intent_mismatch"
            )

        if plan.workflow != expected_workflow:

            violations.append(
                "intent_workflow_mismatch"
            )

        if (
            plan.steps
            or plan.read_tools
            or plan.fallback_steps
        ):

            violations.append(
                "unexpected_plan_execution_steps"
            )

        if (
            plan.required_inputs != ["order_id"]
            or plan.missing_inputs
        ):

            violations.append(
                "invalid_required_inputs"
            )

        if set(plan.slots) != {"order_id"}:

            violations.append(
                "unexpected_plan_slots"
            )

    # -------------------------------------
    # Validate independent reference evidence
    # -------------------------------------

    if inputs.order_id != reference.order_id:

        violations.append(
            "reference_order_mismatch"
        )

    if (
        inputs.reference_conflict
        != reference.reference_conflict
    ):

        violations.append(
            "reference_conflict_mismatch"
        )

    if reference.reference_conflict:

        violations.append(
            "unresolved_reference_conflict"
        )

    if (
        reference.order_id is None
        or not reference.order_id.strip()
    ):

        violations.append(
            "missing_reference_evidence"
        )

    if reference.source == "context":

        violations.append(
            "context_derived_reference_not_supported"
        )

    elif reference.source != "explicit":

        violations.append(
            "unsupported_reference_source"
        )

    if (
        reference.order_id is not None
        and reference.candidates
        != (reference.order_id,)
    ):

        violations.append(
            "reference_candidates_mismatch"
        )

    if plan is not None:

        if (
            plan.slots.get("order_id")
            != reference.order_id
        ):

            violations.append(
                "plan_reference_mismatch"
            )

    # -------------------------------------
    # Reject inconsistent compiled plans
    # -------------------------------------

    if violations:

        return ConsistencyDecision(
            original_decision=decision,
            effective_decision=PlanningDecision(
                outcome="out_of_scope",
                reason="execution_consistency_rejected",
                plan=None,
            ),
            evaluated=True,
            eligible=False,
            violation_codes=tuple(violations),
        )

    return ConsistencyDecision(
        original_decision=decision,
        effective_decision=decision,
        evaluated=True,
        eligible=True,
        violation_codes=(),
    )


def compile_guarded_plan(
    *,
    request_id: str,
    inputs: CompilerInputs,
    reference: ReferenceResolution,
) -> ConsistencyDecision:

    original = compile_plan(
        **inputs.as_kwargs(request_id)
    )

    return check_execution_consistency(
        inputs=inputs,
        reference=reference,
        decision=original,
    )
