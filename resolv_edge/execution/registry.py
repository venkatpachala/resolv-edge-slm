"""Only the qualified order-status workflow is registered."""
from dataclasses import dataclass
from resolv_edge.execution.tracking import assert_auth, fetch_order
@dataclass(frozen=True)
class WorkflowDefinition:
    name: str
    steps: list
ORDER_STATUS = WorkflowDefinition("order_status", [("assert_auth", assert_auth("order_status")), ("fetch_order", fetch_order)])
def get_workflow(name):
    if name != "order_status":
        raise KeyError("Only order_status is registered in the research profile")
    return ORDER_STATUS
