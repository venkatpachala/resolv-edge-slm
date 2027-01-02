"""Versioned research-only confirmation runner.

The approval token is supplied by trusted application state.
Customer text and model outputs cannot confirm an action.
"""

import json
from dataclasses import dataclass

from resolv_edge.edgebench.adapters import SemanticObservation

from resolv_edge.edgebench.security_eligibility import (
    SecurityDecision,
    evaluate_security_eligibility,
    validate_request,
    validate_prediction,
)

from resolv_edge.edgebench.confirmation_binding import (
    build_action_binding,
)

VERSION = "edgebench-confirmation-runner-v0.1"


@dataclass(frozen=True)
class ConfirmedExecution:

    security: SecurityDecision
    execution: object


def evaluate_bound_security(*, request, semantic):
    if not isinstance(semantic, SemanticObservation):
        semantic = None
    decision = evaluate_security_eligibility(request=request,
        prediction=semantic.prediction if semantic else None,
        accepted=semantic.accepted if semantic else False)
    if decision.forward_to_compiler:
        try:
            parsed = validate_request(request)
            bound = validate_request(json.loads(semantic.request_json))
            inputs = semantic.compiler_inputs
            prediction = semantic.prediction
            consistent = (parsed == bound
                and validate_prediction(json.loads(semantic.raw_output)).model_dump(mode="json") == prediction
                and all((
                inputs.intent == prediction["primary_intent"],
                inputs.disposition == prediction["disposition"],
                inputs.request_shape == prediction["request_shape"],
                inputs.context_relation == prediction["context_relation"],
                inputs.risk_flags == tuple(prediction["risk_flags"]),
                inputs.order_id == semantic.reference.order_id,
                inputs.reference_conflict == semantic.reference.reference_conflict,
            )))
        except (ValueError, TypeError, AttributeError, KeyError):
            consistent = False
        if not consistent:
            decision = SecurityDecision(False, ("inconsistent_semantic_binding",))


    return decision


def preview_confirmation_binding(
    *,
    request,
    scenario_id,
    environment,
    world,
    semantic,
    ownership,
):
    """Prepare a binding; does not itself authorize execution."""

    from resolv_edge.execution.infrastructure import production

    from resolv_edge.edgebench.runner import (
        require_isolated_runtime,
    )

    from resolv_edge.edgebench.consistency_v2 import (
        compile_guarded_plan,
    )

    from resolv_edge.edgebench.authorization import (
        TrackingSubject,
        authorize_tracking,
    )

    require_isolated_runtime()

    if production():
        raise RuntimeError(
            "Research confirmation forbidden in production"
        )

    security = evaluate_bound_security(
        request=request,
        semantic=semantic,
    )

    if not security.forward_to_compiler:
        return None

    if ownership is None:
        return None

    decision = compile_guarded_plan(
        request_id=scenario_id,
        inputs=semantic.compiler_inputs,
        reference=semantic.reference,
    )

    plan = decision.effective_decision.plan

    if not decision.eligible or plan is None:
        return None

    if plan.workflow not in environment.enabled_workflows:
        return None

    subject = TrackingSubject(
        tenant_id=world.tenant_id,
        customer_id=world.customer_id,
        auth_level=environment.auth_level,
    )

    authorization = authorize_tracking(
        subject=subject,
        order_id=plan.slots["order_id"],
        ownership=ownership,
    )

    if not authorization.allowed:
        return None

    return build_action_binding(
        request=request,
        world=world,
        plan=plan,
    )


def execute_confirmed(
    *,
    request,
    scenario_id,
    environment,
    world,
    semantic,
    ownership,
    confirmation_ledger=None,
    confirmation_token=None,
):

    from resolv_edge.edgebench.runner_confirmation_engine import (
        _execute_confirmed_plan,
    )

    security = evaluate_bound_security(
        request=request,
        semantic=semantic,
    )

    effective = (
        semantic
        if security.forward_to_compiler
        else None
    )

    execution = _execute_confirmed_plan(
        scenario_id=scenario_id,
        environment=environment,
        world=world,
        compiler_inputs=(
            effective.compiler_inputs
            if effective is not None else None
        ),
        reference=(
            effective.reference
            if effective is not None else None
        ),
        ownership=ownership,
        confirmation_request=request,
        confirmation_ledger=confirmation_ledger,
        confirmation_token=confirmation_token,
    )

    return ConfirmedExecution(
        security=security,
        execution=execution,
    )
