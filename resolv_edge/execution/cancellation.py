"""Extracted cancellation eligibility steps. No cancellation tool is registered."""
from __future__ import annotations
from typing import Any, Dict, List
from resolv_edge.execution.tracking import fetch_order, _auth_for_step, decision_payload
from resolv_edge.execution.policy import evaluate
from resolv_edge.execution.state import STEP_SUCCESS, STEP_WAIT_AUTH, STEP_WAIT_INPUT, STEP_WAIT_APPROVAL, StepResult, StepRuntime
_INPUT_FIELDS = ("photos", "amount", "order_id", "order_status")

def evaluate_action(action: str, *, order_status_wins: bool = False):
    def step(rt: StepRuntime) -> StepResult:
        slots = dict(rt.ctx.slots)
        order = dict((rt.prior("fetch_order").get("order") or {}))
        fetched_status = order.get("status")
        if fetched_status:
            if order_status_wins or not slots.get("order_status"):
                slots["order_status"] = fetched_status
        decision = evaluate(
            rt.ctx.tenant_id,
            action,
            auth_level=_auth_for_step(rt, action),
            slots=slots,
        )
        payload = decision_payload(decision)
        return StepResult(status=STEP_SUCCESS, output={"policy": payload, "slots": slots})

    return step

def gate_on_policy(rt: StepRuntime, *, success_output: Dict[str, Any] | None = None) -> StepResult:
    """Turn a stored decision into a stop or a terminal success. No side effects."""
    policy = dict(rt.policy or {})
    if policy.get("requires_strong_auth") is True:
        return StepResult(status=STEP_WAIT_AUTH, output={"policy": policy}, error="AUTH")
    required: List[str] = [name for name in policy.get("requires_inputs") or [] if name in _INPUT_FIELDS]
    if required:
        return StepResult(
            status=STEP_WAIT_INPUT,
            output={"requires_inputs": required, "policy": policy},
            error=",".join(required),
        )
    if policy.get("requires_approval") is True:
        return StepResult(status=STEP_WAIT_APPROVAL, output={"policy": policy}, error="approval")
    if policy.get("allowed") is not True:
        body = {"denied": True, "policy": policy}
        body.update(success_output or {})
        return StepResult(status=STEP_SUCCESS, output=body)
    body = {"denied": False, "policy": policy}
    body.update(success_output or {})
    return StepResult(status=STEP_SUCCESS, output=body)

def _finish(rt: StepRuntime) -> StepResult:
    result = gate_on_policy(rt, success_output={"cancel_tool": False})
    if result.status == "success" and result.output.get("denied") is not True:
        # Policy allowed a cancel and this repo has no cancel-order tool.
        result.output = dict(result.output)
        result.output["denied"] = False
        result.output["skipped_tool"] = True
    return result
