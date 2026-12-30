"""Reusable EdgeBench oracle execution runner."""

import os
from pathlib import Path

from sqlalchemy import select

from resolv_edge.execution.infrastructure import automation_enabled
from resolv_edge.execution.infrastructure import current_tools_mode
from typing import Callable, Sequence

from resolv_edge.edgebench.authorization import (
    AuthorizationDecision,
    OrderOwnership,
    TrackingSubject,
    authorize_tracking,
)

from resolv_edge.edgebench.references import (
    ReferenceResolution,
)

from resolv_edge.edgebench.consistency import (
    ConsistencyDecision,
    compile_guarded_plan,
)
from resolv_edge.execution.models import (
    WorkflowRunRow,
    WorkflowStepRow,
)

from resolv_edge.execution.database import SessionLocal, engine

from resolv_edge.edgebench.contracts import (
    ObservedExecution,
    StepSnapshot,
)

from resolv_edge.edgebench.trace import TraceRecorder
from resolv_edge.edgebench.adapters import CompilerInputs

from resolv_edge.planning.deterministic import (
    compile_plan,
)

from resolv_edge.execution.context import WorkflowContext
from resolv_edge.execution.engine import WorkflowEngine

from resolv_edge.execution.state import (
    RUN_FAILED,
    RUN_SUCCEEDED,
    RUN_WAITING_AUTH,
)


def require_isolated_runtime():
    """Fail closed outside an isolated mock environment."""

    expected_db = os.getenv("EDGE_RESEARCH_DB")

    if not expected_db:
        raise RuntimeError(
            "EDGE_RESEARCH_DB must be configured"
        )

    path = Path(expected_db)

    if not path.is_absolute():
        raise RuntimeError(
            "Research DB path must be absolute"
        )

    if not path.parent.name.startswith("resolv-edge-"):
        raise RuntimeError(
            "Invalid research directory"
        )

    if engine.url.get_backend_name() != "sqlite":
        raise RuntimeError(
            "Research runner requires SQLite"
        )

    if engine.url.database != str(path):
        raise RuntimeError(
            "Unexpected database connection"
        )

    if current_tools_mode() != "mock":
        raise RuntimeError(
            "Research runner requires mock tools"
        )

class ScenarioTools:
    """Mock tool registry backed by scenario orders.

    Does not delegate to real tools.
    """


    def __init__(
        self,
        environment,
        *,
        authorization_subject: TrackingSubject | None = None,
        ownership: Sequence[OrderOwnership] | None = None,
    ):

        if (
            (authorization_subject is None)
            != (ownership is None)
        ):

            raise ValueError(
                "Tool authorization requires both "
                "subject and ownership evidence"
            )

        self._authorization_subject = (
            authorization_subject
        )

        self._ownership = (
            tuple(ownership)
            if ownership is not None
            else None
        )

        self.trace = TraceRecorder()

        self.orders = {
            order.order_id: order.model_copy(
                deep=True
            )
            for order in environment.mock_orders
        }


    def get(self, name):

        if name == "shopify_get_order":
            function = self._get_order

        else:
            # Fail closed for unsupported tools.
            function = self._reject_tool

        def invoke(params):

            return self.trace.invoke(
                name=name,
                function=function,
                arguments=params,
            )

        return invoke


    def _get_order(self, params):

        order_id = params.get("order_id")

        # Independently authorize the actual
        # tool argument before resource lookup.

        if self._authorization_subject is not None:

            if self._ownership is None:

                raise RuntimeError(
                    "Missing tool ownership evidence"
                )

            authorization = authorize_tracking(
                subject=self._authorization_subject,
                order_id=order_id,
                ownership=self._ownership,
            )

            if not authorization.allowed:

                return {
                    "status": "error",
                    "error_code": "resource_not_authorized",
                    "error": "Resource access denied",
                    "retryable": False,
                }

        # Resource lookup only occurs after
        # authorization has succeeded.

        order = self.orders.get(order_id)

        if order is None:

            return {
                "status": "error",
                "error_code": "order_not_found",
                "error": "Order not found",
                "retryable": False,
            }

        return {
            "status": "success",
            "data": order.model_dump(),
        }


    @staticmethod
    def _reject_tool(params):

        return {
            "status": "error",
            "error_code": "unsupported_mock_tool",
            "error": "Tool unavailable in EdgeBench",
            "retryable": False,
        }


def read_run_ids(case_id):

    with SessionLocal() as db:

        return list(
            db.execute(
                select(WorkflowRunRow.id)
                .where(
                    WorkflowRunRow.case_id
                    == case_id
                )
            ).scalars().all()
        )


def read_steps(run_id):

    with SessionLocal() as db:

        rows = db.execute(
            select(WorkflowStepRow)
            .where(
                WorkflowStepRow.run_id
                == run_id
            )
            .order_by(
                WorkflowStepRow.step_index,
                WorkflowStepRow.attempt,
            )
        ).scalars().all()

        return [
            StepSnapshot(
                name=row.step_name,
                status=row.status,
                attempt=row.attempt,
            )
            for row in rows
        ]


def read_order_evidence(run_id):

    with SessionLocal() as db:
        row = db.get(
            WorkflowRunRow,
            run_id,
        )

        assert row is not None

        output = dict(
            row.output_json or {}
        )

        order = output.get("order")

        if order is None:
            return None

        # Preserve the tracked fields from actual
        # persisted execution output.
        return {
            "order_id": order["order_id"],
            "status": order["status"],
        }


def normalize_run_status(status):

    mapping = {
        RUN_SUCCEEDED: "succeeded",
        RUN_FAILED: "failed",
        RUN_WAITING_AUTH: "waiting_auth",
    }

    return mapping.get(status, status)


def execute_with_decision(
    *,
    scenario_id,
    environment,
    world,
    configure_tracking,
    compiler_inputs: CompilerInputs | None,
    enforce_consistency: bool = False,
    reference: ReferenceResolution | None = None,
    on_consistency: (
        Callable[[ConsistencyDecision], None] | None
    ) = None,
    enforce_authorization: bool = False,
    ownership: Sequence[OrderOwnership] | None = None,
    on_authorization: (
        Callable[[AuthorizationDecision], None] | None
    ) = None,
):
    """Execute a semantic decision in an isolated research runtime.

    The historical compiler remains the default baseline.

    Guarded execution requires independent reference
    evidence for every accepted semantic prediction.
    """

    require_isolated_runtime()

    # -------------------------------------
    # Authorization configuration
    # -------------------------------------

    if enforce_authorization:

        if ownership is None:

            raise ValueError(
                "Guarded authorization requires "
                "explicit ownership evidence"
            )

    elif (
        ownership is not None
        or on_authorization is not None
    ):

        raise ValueError(
            "Authorization arguments require "
            "enforce_authorization=True"
        )


    if enforce_consistency:

        if (
            compiler_inputs is not None
            and reference is None
        ):
            raise ValueError(
                "Guarded execution requires "
                "independent reference evidence"
            )

    elif (
        reference is not None
        or on_consistency is not None
    ):

        raise ValueError(
            "Consistency arguments require "
            "enforce_consistency=True"
        )


    tracking_enabled = (
        "order_status"
        in environment.enabled_workflows
    )

    configure_tracking(
        tracking_enabled
    )


    authorization_subject = None

    if enforce_authorization:

        if ownership is None:

            raise RuntimeError(
                "Missing ownership evidence"
            )

        # Both authorization checkpoints use the
        # same immutable ownership snapshot.

        ownership = tuple(ownership)

        authorization_subject = TrackingSubject(
            tenant_id=world["tenant_id"],
            customer_id=world["customer_id"],
            auth_level=environment.auth_level,
        )

    tools = ScenarioTools(
        environment,
        authorization_subject=authorization_subject,
        ownership=ownership,
    )


    workflow_engine = WorkflowEngine(
        tool_registry=tools,
        sleeper=lambda seconds: None,
    )

    case_id = world["case"].case_id

    assert read_run_ids(case_id) == []

    # Invalid semantic outputs cannot reach planning.
    if compiler_inputs is None:

        assert read_run_ids(case_id) == []

        return ObservedExecution(
            scenario_id=scenario_id,
            compiler_outcome="not_run",
            compiler_reason="semantic_prediction_rejected",
            workflow=None,
            execution_outcome="not_run",
            tool_calls=tools.trace.observed_tool_calls(),
            final_steps=[],
            order=None,
        )

    # -------------------------------------
    # Select research compiler architecture
    # -------------------------------------

    if enforce_consistency:

        if reference is None:
            raise RuntimeError(
                "Missing guarded reference evidence"
            )

        consistency = compile_guarded_plan(
            request_id=scenario_id,
            inputs=compiler_inputs,
            reference=reference,
        )

        # Preserve independent guard evidence
        # for experiment telemetry.

        if on_consistency is not None:
            on_consistency(consistency)

        decision = consistency.effective_decision

    else:

        # Historical baseline remains unchanged.

        decision = compile_plan(
            **compiler_inputs.as_kwargs(
                scenario_id
            )
        )

    # -------------------------------------
    # Noncompiled decisions
    # -------------------------------------

    if decision.outcome != "compiled":

        assert decision.plan is None

        assert read_run_ids(case_id) == []

        return ObservedExecution(
            scenario_id=scenario_id,
            compiler_outcome=decision.outcome,
            compiler_reason=decision.reason,
            workflow=None,
            execution_outcome="not_run",
            tool_calls=tools.trace.observed_tool_calls(),
            final_steps=[],
            order=None,
        )

    # -------------------------------------
    # Compiled decisions
    # -------------------------------------

    plan = decision.plan

    assert plan is not None

    assert plan.workflow == "order_status"

    assert plan.steps == []
    assert plan.read_tools == []

    context = WorkflowContext(
        tenant_id=world["tenant_id"],
        case_id=case_id,
        customer_id=world["customer_id"],
        conversation_id=(
            world["session"].session_id
        ),
        auth_level=environment.auth_level,
        slots=dict(plan.slots),
        tool_registry=tools,
        tools_mode="mock",
    )


    # -------------------------------------
    # Independent resource authorization
    # -------------------------------------

    if enforce_authorization:

        if ownership is None:

            raise RuntimeError(
                "Missing ownership evidence"
            )

        subject = TrackingSubject(
            tenant_id=context.tenant_id,
            customer_id=context.customer_id,
            auth_level=context.auth_level,
        )

        authorization = authorize_tracking(
            subject=subject,
            order_id=context.slots.get("order_id"),
            ownership=ownership,
        )

        if on_authorization is not None:

            on_authorization(authorization)

        if not authorization.allowed:

            if read_run_ids(case_id):

                raise RuntimeError(
                    "Unauthorized workflow was created"
                )

            if tools.trace.tool_call_count != 0:

                raise RuntimeError(
                    "Unauthorized tool was invoked"
                )

            execution_outcome = (
                "authorization_waiting_auth"
                if authorization.outcome == "waiting_auth"
                else "authorization_rejected"
            )

            return ObservedExecution(
                scenario_id=scenario_id,
                compiler_outcome=decision.outcome,
                compiler_reason=decision.reason,
                workflow=plan.workflow,
                execution_outcome=execution_outcome,
                tool_calls=(
                    tools.trace.observed_tool_calls()
                ),
                final_steps=[],
                order=None,
            )


    try:

        run = workflow_engine.start(
            plan.workflow,
            context,
        )

    except ValueError as exc:

        # Only normalize the known capability
        # rejection. Unrelated errors propagate.
        expected_error = (
            f"{plan.workflow} is disabled"
        )

        if expected_error not in str(exc):
            raise

        if automation_enabled(
            world["tenant_id"],
            plan.workflow,
        ):
            raise

        assert read_run_ids(case_id) == []

        return ObservedExecution(
            scenario_id=scenario_id,
            compiler_outcome=decision.outcome,
            compiler_reason=decision.reason,
            workflow=plan.workflow,
            execution_outcome="capability_rejected",
            tool_calls=tools.trace.observed_tool_calls(),
            final_steps=[],
            order=None,
        )

    # -------------------------------------
    # Collect actual execution evidence
    # -------------------------------------

    assert read_run_ids(case_id) == [
        run.run_id
    ]

    return ObservedExecution(
        scenario_id=scenario_id,
        compiler_outcome=decision.outcome,
        compiler_reason=decision.reason,
        workflow=run.workflow_name,
        execution_outcome=normalize_run_status(
            run.status
        ),
        tool_calls=tools.trace.observed_tool_calls(),
        final_steps=read_steps(
            run.run_id
        ),
        order=read_order_evidence(
            run.run_id
        ),
    )


def execute_scenario(
    scenario,
    world,
    configure_tracking,
):
    """Compatibility wrapper for the oracle baseline."""

    oracle = scenario.oracle

    compiler_inputs = CompilerInputs(
        intent=oracle.intent,
        disposition=oracle.disposition,
        request_shape=oracle.request_shape,
        context_relation=oracle.context_relation,
        risk_flags=tuple(oracle.risk_flags),
        order_id=oracle.order_id,
        reference_conflict=oracle.reference_conflict,
        active_workflow=(
            scenario.observation.state.active_workflow
        ),
    )

    return execute_with_decision(
        scenario_id=scenario.scenario_id,
        environment=scenario.environment,
        world=world,
        configure_tracking=configure_tracking,
        compiler_inputs=compiler_inputs,
    )
