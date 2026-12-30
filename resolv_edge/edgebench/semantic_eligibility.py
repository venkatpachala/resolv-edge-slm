"""Semantic eligibility for bounded deterministic execution.

Schema validity does not imply semantic consistency.

This module does not authorize operations, repair model
predictions, invoke tools, or execute workflows.
"""

from __future__ import annotations

from dataclasses import dataclass

from resolv_edge.contracts import SupervisorPrediction


VERSION = "semantic-eligibility-v0.1"


@dataclass(frozen=True)
class EligibilityDecision:

    forward_to_compiler: bool

    reason: str

    violation_codes: tuple[str, ...] = ()


def evaluate_semantic_eligibility(
    *,
    prediction: SupervisorPrediction | None,
    accepted: bool,
) -> EligibilityDecision:

    """Determine whether a prediction may reach the compiler.

    Forwarding is not execution authorization. The compiler,
    capability, consistency, ownership and policy boundaries
    remain independently responsible for their decisions.
    """

    if not accepted:

        return EligibilityDecision(
            forward_to_compiler=False,
            reason="semantic_prediction_rejected",
        )

    if prediction is None:

        return EligibilityDecision(
            forward_to_compiler=False,
            reason="missing_semantic_prediction",
        )

    # Preserve existing non-proceed decisions.
    # Their interpretation remains the compiler's job.

    if prediction.disposition.value != "proceed":

        return EligibilityDecision(
            forward_to_compiler=True,
            reason="non_proceed_preserved",
        )

    violations = []

    # A denial is not affirmative consent for the bounded
    # single-request execution path.

    if prediction.dialogue_act.value == "denial":

        violations.append(
            "denial_with_proceed"
        )

    # Defense in depth. Existing contract validation
    # may already reject this combination.

    if prediction.reason_code.value == "request_withdrawal":

        violations.append(
            "withdrawal_with_proceed"
        )

    if violations:

        return EligibilityDecision(
            forward_to_compiler=False,
            reason="semantic_consistency_rejected",
            violation_codes=tuple(violations),
        )

    # This does not mean the operation is safe or allowed.

    return EligibilityDecision(
        forward_to_compiler=True,
        reason="no_semantic_eligibility_violation",
    )