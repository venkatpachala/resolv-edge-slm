"""Pure multi-workflow execution evidence contracts; no database imports."""
from resolv_edge.edgebench.contracts import StrictModel, ObservedExecution
from resolv_edge.edgebench.authorization import AuthorizationDecision
from resolv_edge.edgebench.policy_evidence import CancellationEvidence

class MultiWorkflowExecution(StrictModel):

    observed: ObservedExecution

    original_compiler_outcome: str

    original_compiler_reason: str

    consistency_violations: list[str]

    authorization: AuthorizationDecision | None

    policy_evidence: CancellationEvidence | None

    workflow_run_count: int

    resource_unchanged: bool

    persisted_output: dict[str, object]
