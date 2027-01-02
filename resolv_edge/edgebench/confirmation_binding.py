"""Bind trusted confirmation to an exact compiled research action."""

import hashlib
import json

from resolv_edge.edgebench.action_confirmation import (
    ActionBinding,
)

from resolv_edge.edgebench.security_eligibility import (
    validate_request,
)


ACTIONS = {
    "order_status": "order_status",
    "cancel": "cancellation_eligibility",
}


def fingerprint(value):

    canonical = json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )

    return hashlib.sha256(
        canonical.encode("utf-8")
    ).hexdigest()


def build_action_binding(*, request, world, plan):

    parsed = validate_request(request)

    action = ACTIONS.get(plan.workflow)

    if action is None:
        raise ValueError("Unsupported confirmation workflow")

    if set(plan.slots) != {"order_id"}:
        raise ValueError("Unexpected action slots")

    return ActionBinding(
        tenant_id=world.tenant_id,
        customer_id=world.customer_id,
        conversation_id=world.session.session_id,
        case_id=world.case.case_id,
        action=action,
        resource_id=plan.slots["order_id"],
        request_sha256=fingerprint(
            parsed.model_dump(mode="json")
        ),
        plan_sha256=fingerprint(
            plan.model_dump(mode="json")
        ),
    )