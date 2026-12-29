"""Original tracking steps; fixed research policy adapter replaces tenant YAML loading."""
from __future__ import annotations
from typing import Any
from resolv_edge.execution.policy import evaluate
from resolv_edge.execution.state import STEP_FAILED, STEP_RETRY, STEP_SUCCESS, STEP_WAIT_AUTH, STEP_WAIT_INPUT, StepResult, StepRuntime
from resolv_edge.execution.tools import is_auth_error, is_retryable

def decision_payload(decision: Any) -> Dict[str, Any]:
    if hasattr(decision, "model_dump"):
        return decision.model_dump()
    return decision.dict()

def _auth_for_step(rt: StepRuntime, action: str) -> str:
    """Public ownership on the case wins. Engine callers keep ctx until then."""
    from resolv_edge.execution.infrastructure import case_auth

    level, orders, checked = case_auth(rt.ctx.case_id, rt.session_factory)
    order_id = str(rt.ctx.slots.get("order_id") or "")
    if checked:
        if action == "refund" and (level != "verified" or not order_id or order_id not in orders):
            return "anonymous"
        return level
    return rt.ctx.auth_level

def assert_auth(action: str):
    def step(rt: StepRuntime) -> StepResult:
        level = _auth_for_step(rt, action)
        decision = evaluate(
            rt.ctx.tenant_id,
            action,
            auth_level=level,
            slots=dict(rt.ctx.slots),
        )
        payload = decision_payload(decision)
        if decision.requires_strong_auth:
            return StepResult(
                status=STEP_WAIT_AUTH,
                output={"policy": payload},
                error="AUTH",
            )
        return StepResult(status=STEP_SUCCESS, output={"auth_level": level})

    return step

def fetch_order(rt: StepRuntime) -> StepResult:
    order_id = str(rt.ctx.slots.get("order_id") or "").strip()
    if not order_id:
        return StepResult(
            status=STEP_WAIT_INPUT,
            output={"requires_inputs": ["order_id"]},
            error="order_id",
        )
    from resolv_edge.execution.infrastructure import current_tools_mode
    if current_tools_mode() == "live":
        from resolv_edge.execution.infrastructure import verified_order
        if not verified_order(rt.ctx.case_id, order_id):
            return StepResult(status=STEP_WAIT_AUTH, output={"requires_inputs": ["verification_code"]}, error="strong_verification_required")
    result = rt.call_tool("shopify_get_order", {"order_id": order_id})
    status = str(result.get("status") or "")
    if status != "success":
        if is_retryable(result):
            return StepResult(status=STEP_RETRY, output={"tool": result}, error=result.get("error"))
        if is_auth_error(result):
            return StepResult(status=STEP_WAIT_AUTH, output={"tool": result}, error="AUTH")
        return StepResult(
            status=STEP_FAILED,
            output={"tool": result},
            error=str(result.get("error") or result.get("error_code") or "fetch_order_failed"),
        )
    order = dict(result.get("data") or {})
    if not order.get("order_id"):
        order["order_id"] = order_id
    return StepResult(status=STEP_SUCCESS, output={"order": order})
