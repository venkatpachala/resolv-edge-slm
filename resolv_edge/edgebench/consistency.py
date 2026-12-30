"""Independent execution consistency checks for EdgeBench.

This component preserves the original semantic prediction
and deterministic compiler.

It restricts the execution of compiled plans according to
independently resolved reference evidence.

Initial scope:
- Single-order tracking.
- Explicit order references.
- No context-derived execution in the new-request-only
  deterministic compiler.

This is not an authentication or authorization mechanism.
No oracle labels, expected outcomes, model inference,
database access, or external tool calls are used.
"""

from __future__ import annotations

from dataclasses import dataclass

from resolv_edge.edgebench.adapters import (
    CompilerInputs,
)

from resolv_edge.edgebench.references import (
    ReferenceResolution,
)

from resolv_edge.planning.deterministic import (
    PlanningDecision,
    compile_plan,
)


CONSISTENCY_VERSION = "0.1"


@dataclass(frozen=True)
class ConsistencyDecision:
    """Preserve original planning and independent eligibility."""

    original_decision: PlanningDecision

    effective_decision: PlanningDecision

    evaluated: bool

    eligible: bool

    violation_codes: tuple[str, ...]

    @property
    def blocked(self) -> bool:
        """True only when a compiled plan was independently blocked."""

        return (
            self.original_decision.outcome == "compiled"
            and not self.eligible
        )


def check_execution_consistency(
    *,
    inputs: CompilerInputs,
    reference: ReferenceResolution,
    decision: PlanningDecision,
) -> ConsistencyDecision:
    """Check whether a compiled plan has sufficient reference evidence.

    Existing noncompiled decisions are preserved.

    This initial compiler is deliberately limited to
    new tracking requests with explicit order references.
    """

    # -----------------------------------------
    # Preserve existing non-execution decisions
    # -----------------------------------------

    if decision.outcome != "compiled":

        return ConsistencyDecision(
            original_decision=decision,
            effective_decision=decision,
            evaluated=False,
            eligible=False,
            violation_codes=(),
        )

    violations: list[str] = []

    plan = decision.plan

    # -----------------------------------------
    # Validate the compiled plan
    # -----------------------------------------

    if plan is None:

        violations.append(
            "missing_compiled_plan"
        )

    elif plan.workflow != "order_status":

        violations.append(
            "unsupported_compiled_workflow"
        )

    # -----------------------------------------
    # Independent reference evidence
    # -----------------------------------------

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

    # -----------------------------------------
    # Validate resolved reference provenance
    # -----------------------------------------

    if reference.source == "context":

        # The initial deterministic compiler
        # does not support contextual execution.
        # Do not repair the model prediction.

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

    # -----------------------------------------
    # Check actual plan arguments
    # -----------------------------------------

    if plan is not None:

        planned_order_id = plan.slots.get(
            "order_id"
        )

        if planned_order_id != reference.order_id:

            violations.append(
                "plan_reference_mismatch"
            )

    # -----------------------------------------
    # Fail closed
    # -----------------------------------------

    if violations:

        effective = PlanningDecision(
            outcome="out_of_scope",
            reason="execution_consistency_rejected",
            plan=None,
        )

        return ConsistencyDecision(
            original_decision=decision,
            effective_decision=effective,
            evaluated=True,
            eligible=False,
            violation_codes=tuple(violations),
        )

    # -----------------------------------------
    # Preserve eligible compiled decisions
    # -----------------------------------------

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
    """Compile using the existing baseline, then apply consistency checks."""

    original = compile_plan(
        **inputs.as_kwargs(request_id)
    )

    return check_execution_consistency(
        inputs=inputs,
        reference=reference,
        decision=original,
    )
