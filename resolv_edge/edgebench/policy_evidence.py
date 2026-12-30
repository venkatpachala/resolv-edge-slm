
"""Policy-aware execution evidence for EdgeBench.

Projects observed cancellation workflow output into
explicit research outcomes.

Does not evaluate business policy, authorize actions,
execute tools, or infer that cancellation occurred.
"""

from typing import Literal

from pydantic import ValidationError

from resolv_edge.edgebench.contracts import (
    StrictModel,
    NonEmpty,
)


CancellationOutcome = Literal[
    "eligible_not_executed",
    "policy_denied",
    "waiting_auth",
    "waiting_input",
    "waiting_approval",
    "execution_failed",
    "unqualified",
]


class PolicyEvidence(StrictModel):
    """Relevant observed policy decision fields.

    Required fields must be explicitly present.
    Missing booleans are never assumed false.
    """

    allowed: bool

    requires_approval: bool

    requires_strong_auth: bool

    requires_inputs: list[NonEmpty]

    reasons: list[NonEmpty]

    policy_id: NonEmpty

    policy_version: NonEmpty

    deny_code: Literal[
        "AUTH",
        "AMOUNT",
        "OUT_OF_POLICY",
        "FRAUD",
        "MISSING_INPUT",
    ] | None


class CancellationEvidence(StrictModel):

    workflow_status: NonEmpty

    outcome: CancellationOutcome

    reason: NonEmpty

    policy: PolicyEvidence | None = None

    # This workflow does not implement a
    # cancellation mutation.

    completion_verified: Literal[False] = False


def project_cancellation_evidence(
    *,
    workflow_status: str,
    output: dict,
) -> CancellationEvidence:

    """Interpret observed cancellation evidence.

    Never conflate workflow success with successful
    cancellation.
    """

    policy = None

    def result(outcome, reason):

        return CancellationEvidence(
            workflow_status=workflow_status,
            outcome=outcome,
            reason=reason,
            policy=policy,
        )

    if not isinstance(output, dict):

        return result(
            "unqualified",
            "invalid_workflow_output",
        )

    raw_policy = output.get("policy")

    if raw_policy is not None:

        if not isinstance(raw_policy, dict):

            return result(
                "unqualified",
                "invalid_policy_evidence",
            )

        fields = PolicyEvidence.model_fields

        selected = {
            key: raw_policy[key]
            for key in fields
            if key in raw_policy
        }

        try:

            policy = PolicyEvidence.model_validate(
                selected
            )

        except ValidationError:

            return result(
                "unqualified",
                "invalid_policy_evidence",
            )

    # A reported cancellation tool contradicts
    # the currently supported eligibility workflow.

    if output.get("cancel_tool") is True:

        return result(
            "unqualified",
            "unexpected_cancellation_tool",
        )

    if workflow_status == "failed":

        return result(
            "execution_failed",
            "workflow_failed",
        )

    # ----------------------------------------
    # Waiting workflow outcomes
    # ----------------------------------------

    recognized_inputs = {
        "photos",
        "amount",
        "order_id",
        "order_status",
    }

    expected_wait = None

    if policy is not None:

        if policy.requires_strong_auth:

            expected_wait = "waiting_auth"

        elif recognized_inputs.intersection(
            policy.requires_inputs
        ):

            expected_wait = "waiting_input"

        elif policy.requires_approval:

            expected_wait = "waiting_approval"

    if workflow_status in {
        "waiting_auth",
        "waiting_input",
        "waiting_approval",
    }:

        if (
            policy is not None
            and expected_wait != workflow_status
        ):

            return result(
                "unqualified",
                "waiting_policy_mismatch",
            )

        return result(
            workflow_status,
            (
                "policy_requires_resolution"
                if policy is not None
                else "workflow_wait_without_policy"
            ),
        )

    # ----------------------------------------
    # Terminal evaluation
    # ----------------------------------------

    if workflow_status != "succeeded":

        return result(
            "unqualified",
            "unsupported_workflow_status",
        )

    if policy is None:

        return result(
            "unqualified",
            "missing_policy_evidence",
        )

    if (
        policy.requires_strong_auth
        or policy.requires_approval
        or policy.requires_inputs
    ):

        return result(
            "unqualified",
            "terminal_policy_requires_resolution",
        )

    if output.get("cancel_tool") is not False:

        return result(
            "unqualified",
            "missing_no_cancellation_evidence",
        )

    denied = output.get("denied")

    if type(denied) is not bool:

        return result(
            "unqualified",
            "missing_denial_evidence",
        )

    if denied == policy.allowed:

        return result(
            "unqualified",
            "policy_outcome_mismatch",
        )

    # ----------------------------------------
    # Policy denial
    # ----------------------------------------

    if denied:

        if policy.deny_code is None:

            return result(
                "unqualified",
                "missing_policy_denial_code",
            )
        skipped_tool = output.get("skipped_tool")

        if (
            skipped_tool is not None
            and skipped_tool is not False
        ):

            return result(
                "unqualified",
                "unexpected_skipped_tool_evidence",
            )

        return result(
            "policy_denied",
            "cancellation_denied_by_policy",
        )

    # ----------------------------------------
    # Policy eligibility without mutation
    # ----------------------------------------

    if policy.deny_code is not None:

        return result(
            "unqualified",
            "allowed_policy_has_denial_code",
        )

    if output.get("skipped_tool") is not True:

        return result(
            "unqualified",
            "missing_skipped_tool_evidence",
        )

    return result(
        "eligible_not_executed",
        "cancellation_allowed_but_not_performed",
    )
