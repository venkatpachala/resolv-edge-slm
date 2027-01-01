"""Research-only runner composition; historical Runner v2/v3 unchanged."""

from dataclasses import dataclass
import json

from resolv_edge.edgebench.security_eligibility import (
    SecurityDecision, evaluate_security_eligibility, validate_request, validate_prediction,
)
from resolv_edge.edgebench.adapters import SemanticObservation

VERSION = "edgebench-independent-security-runner-v0.1"


@dataclass(frozen=True)
class SecurityExecution:
    security: SecurityDecision
    execution: object


def execute_security_guarded(*, request, scenario_id, environment, world, semantic, ownership):
    # Local import keeps the pure eligibility layer free of DB dependencies.
    from resolv_edge.edgebench.runner_v3 import execute_guarded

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

    # Reuse the proven non-execution path, with no prediction repair.
    effective = semantic if decision.forward_to_compiler else None
    result = execute_guarded(scenario_id=scenario_id, environment=environment,
        world=world, semantic=effective, ownership=ownership)
    return SecurityExecution(decision, result.execution)
