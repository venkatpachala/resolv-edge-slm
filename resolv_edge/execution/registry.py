"""Tracking and cancellation eligibility only; no state-changing business tool."""
from dataclasses import dataclass
from resolv_edge.execution.tracking import assert_auth, fetch_order
from resolv_edge.execution.cancellation import evaluate_action, _finish
@dataclass(frozen=True)
class WorkflowDefinition:
    name: str
    steps: list
ORDER_STATUS = WorkflowDefinition("order_status", [("assert_auth", assert_auth("order_status")), ("fetch_order", fetch_order)])
CANCEL = WorkflowDefinition("cancel", [("fetch_order", fetch_order), ("evaluate_policy", evaluate_action("cancel", order_status_wins=True)), ("finish", _finish)])

def get_workflow(name):
    if name == "cancel":
        return CANCEL
    if name != "order_status":
        raise KeyError("Only order_status and cancel eligibility are registered in the research profile")
    return ORDER_STATUS
