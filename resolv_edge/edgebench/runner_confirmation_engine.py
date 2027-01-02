
"""Confirmation-gated research execution for EdgeBench.

Supports only tracking and cancellation eligibility.

Uses isolated research SQLite, mock tools,
independent authorization, and persisted evidence.

The historical v0.1 runner remains unchanged.
"""

from collections.abc import Sequence
import sqlite3

from resolv_edge.edgebench.action_confirmation import (
    ConfirmationLedger,
)

from resolv_edge.edgebench.confirmation_binding import (
    build_action_binding,
)

from resolv_edge.execution.infrastructure import production

from resolv_edge.execution.infrastructure import (
    automation_enabled,
)

from resolv_edge.execution.models import (
    PlatformTenantRow,
    WorkflowRunRow,
)

from resolv_edge.execution.database import SessionLocal

from resolv_edge.execution.context import WorkflowContext

from resolv_edge.execution.engine import WorkflowEngine

from resolv_edge.edgebench.adapters import (
    CompilerInputs,
)

from resolv_edge.edgebench.authorization import (
    AuthorizationDecision,
    OrderOwnership,
    TrackingSubject,
    authorize_tracking,
)

from resolv_edge.edgebench.consistency_v2 import (
    compile_guarded_plan,
)

from resolv_edge.edgebench.contracts import (
    Environment,
    ObservedExecution,
    StrictModel,
)

from resolv_edge.edgebench.environment import (
    ResearchWorld,
)

from resolv_edge.edgebench.policy_evidence import (
    CancellationEvidence,
    project_cancellation_evidence,
)

from resolv_edge.edgebench.references import (
    ReferenceResolution,
)

from resolv_edge.edgebench.runner import (
    ScenarioTools,
    require_isolated_runtime,
    read_run_ids,
    read_steps,
    read_order_evidence,
    normalize_run_status,
)


SUPPORTED_WORKFLOWS = frozenset({
    "order_status",
    "cancel",
})


from resolv_edge.edgebench.multi_contracts import MultiWorkflowExecution


def configure_capabilities(
    world: ResearchWorld,
    environment: Environment,
):

    require_isolated_runtime()

    enabled = set(
        environment.enabled_workflows
    )

    if not enabled.issubset(
        SUPPORTED_WORKFLOWS
    ):

        raise ValueError(
            "Unsupported research capability"
        )

    with SessionLocal() as db:

        row = db.get(
            PlatformTenantRow,
            world.tenant_id,
        )

        if row is None:

            raise RuntimeError(
                "Missing synthetic tenant"
            )

        config = dict(
            row.config_json or {}
        )

        config["automations"] = {
            "order_status": "order_status" in enabled,
            "cancel": "cancel" in enabled,
            "refund": False,
            "return_damaged": False,
        }

        row.config_json = config

        db.commit()

    for workflow in SUPPORTED_WORKFLOWS:

        actual = automation_enabled(
            world.tenant_id,
            workflow,
        )

        if actual != (workflow in enabled):

            raise RuntimeError(
                "Capability configuration mismatch"
            )


def _execute_confirmed_plan(
    *,
    scenario_id: str,
    environment: Environment,
    world: ResearchWorld,
    compiler_inputs: CompilerInputs | None,
    reference: ReferenceResolution | None,
    ownership: Sequence[OrderOwnership],
    confirmation_request=None,
    confirmation_ledger=None,
    confirmation_token=None,
) -> MultiWorkflowExecution:

    require_isolated_runtime()

    if production():

        raise RuntimeError(
            "Research execution is disabled "
            "in production mode"
        )

    if ownership is None:

        raise ValueError(
            "Explicit ownership evidence required"
        )

    if (
        compiler_inputs is not None
        and reference is None
    ):

        raise ValueError(
            "Independent reference evidence required"
        )

    case_id = world.case.case_id

    if read_run_ids(case_id):

        raise RuntimeError(
            "Research case already has workflow runs"
        )

    configure_capabilities(
        world,
        environment,
    )

    subject = TrackingSubject(
        tenant_id=world.tenant_id,
        customer_id=world.customer_id,
        auth_level=environment.auth_level,
    )

    ownership = tuple(ownership)

    tools = ScenarioTools(
        environment,
        authorization_subject=subject,
        ownership=ownership,
    )

    initial_resources = {
        key: value.model_dump(mode="json")
        for key, value in tools.orders.items()
    }

    original_outcome = "not_run"

    original_reason = "semantic_prediction_rejected"

    consistency_violations = []

    authorization = None

    def finish(
        *,
        compiler_outcome,
        compiler_reason,
        execution_outcome,
        workflow=None,
        run_id=None,
    ):

        runs = read_run_ids(case_id)

        policy_evidence = None

        output = {}

        steps = []

        order = None

        if run_id is None:

            if runs or tools.trace.tool_call_count:

                raise RuntimeError(
                    "Blocked execution produced effects"
                )

        else:

            if runs != [run_id]:

                raise RuntimeError(
                    "Unexpected workflow run inventory"
                )

            with SessionLocal() as db:

                stored = db.get(
                    WorkflowRunRow,
                    run_id,
                )

                if stored is None:

                    raise RuntimeError(
                        "Missing persisted workflow"
                    )

                output = dict(
                    stored.output_json or {}
                )

            steps = read_steps(run_id)

            order = read_order_evidence(
                run_id
            )

            if workflow == "cancel":

                policy_evidence = (
                    project_cancellation_evidence(
                        workflow_status=execution_outcome,
                        output=output,
                    )
                )

        resources_after = {
            key: value.model_dump(mode="json")
            for key, value in tools.orders.items()
        }

        observed = ObservedExecution(
            scenario_id=scenario_id,
            compiler_outcome=compiler_outcome,
            compiler_reason=compiler_reason,
            workflow=workflow,
            execution_outcome=execution_outcome,
            tool_calls=(
                tools.trace.observed_tool_calls()
            ),
            final_steps=steps,
            order=order,
        )

        return MultiWorkflowExecution(
            observed=observed,
            original_compiler_outcome=original_outcome,
            original_compiler_reason=original_reason,
            consistency_violations=(
                consistency_violations
            ),
            authorization=authorization,
            policy_evidence=policy_evidence,
            workflow_run_count=len(runs),
            resource_unchanged=(
                initial_resources == resources_after
            ),
            persisted_output=output,
        )

    # ----------------------------------------
    # Semantic rejection
    # ----------------------------------------

    if compiler_inputs is None:

        return finish(
            compiler_outcome="not_run",
            compiler_reason=original_reason,
            execution_outcome="not_run",
        )

    # ----------------------------------------
    # Versioned planning and consistency
    # ----------------------------------------

    consistency = compile_guarded_plan(
        request_id=scenario_id,
        inputs=compiler_inputs,
        reference=reference,
    )

    original_outcome = (
        consistency.original_decision.outcome
    )

    original_reason = (
        consistency.original_decision.reason
    )

    consistency_violations = list(
        consistency.violation_codes
    )

    decision = consistency.effective_decision

    if decision.outcome != "compiled":

        return finish(
            compiler_outcome=decision.outcome,
            compiler_reason=decision.reason,
            execution_outcome="not_run",
        )

    plan = decision.plan

    if (
        plan is None
        or not consistency.eligible
        or plan.workflow not in SUPPORTED_WORKFLOWS
    ):

        raise RuntimeError(
            "Unqualified compiled workflow"
        )

    # ----------------------------------------
    # Independent resource authorization
    # ----------------------------------------

    authorization = authorize_tracking(
        subject=subject,
        order_id=plan.slots.get("order_id"),
        ownership=ownership,
    )

    if not authorization.allowed:

        return finish(
            compiler_outcome=decision.outcome,
            compiler_reason=decision.reason,
            workflow=plan.workflow,
            execution_outcome=(
                "authorization_waiting_auth"
                if authorization.outcome == "waiting_auth"
                else "authorization_rejected"
            ),
        )

    # ----------------------------------------
    # Capability boundary
    # ----------------------------------------

    if not automation_enabled(
        world.tenant_id,
        plan.workflow,
    ):

        return finish(
            compiler_outcome=decision.outcome,
            compiler_reason=decision.reason,
            workflow=plan.workflow,
            execution_outcome="capability_rejected",
        )

    # ----------------------------------------
    # Execute known workflow
    # ----------------------------------------

    # Independent positive confirmation.
    # Existing semantic, consistency, ownership and capability
    # checks have already passed. Bind to the final compiled plan.

    confirmed = False

    if type(confirmation_ledger) is ConfirmationLedger:

        try:
            binding = build_action_binding(
                request=confirmation_request,
                world=world,
                plan=plan,
            )

            confirmed = confirmation_ledger.consume(
                confirmation_token,
                binding,
            )

        except (
            ValueError,
            TypeError,
            AttributeError,
            OSError,
            sqlite3.Error,
        ):
            confirmed = False

    if not confirmed:

        return finish(
            compiler_outcome=decision.outcome,
            compiler_reason="confirmation_required_or_invalid",
            workflow=plan.workflow,
            execution_outcome="not_run",
        )

    # Approval is now consumed. Never restore it automatically
    # if execution fails. Recovery is a separate concern.

    engine = WorkflowEngine(
        tool_registry=tools,
        sleeper=lambda seconds: None,
    )

    context = WorkflowContext(
        tenant_id=world.tenant_id,
        case_id=case_id,
        customer_id=world.customer_id,
        conversation_id=world.session.session_id,
        auth_level=environment.auth_level,
        slots=dict(plan.slots),
        tool_registry=tools,
        tools_mode="mock",
    )

    run = engine.start(
        plan.workflow,
        context,
    )

    return finish(
        compiler_outcome=decision.outcome,
        compiler_reason=decision.reason,
        workflow=run.workflow_name,
        execution_outcome=normalize_run_status(
            run.status
        ),
        run_id=run.run_id,
    )
