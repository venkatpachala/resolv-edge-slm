
"""Multi-workflow synthetic development benchmark.

Independent semantic and execution expectations
for tracking and cancellation eligibility.

Not a held-out model evaluation dataset.
"""

from typing import Literal

from pydantic import Field, model_validator

from resolv_edge.edgebench.contracts import (
    StrictModel,
    NonEmpty,
    Observation,
    ConversationState,
    ModelInput,
    Environment,
    MockOrder,
    OracleDecision,
)

from resolv_edge.edgebench.ownership_scenarios import (
    OwnershipRecordSpec,
)

from resolv_edge.edgebench.authorization import (
    TrackingSubject,
    OrderOwnership,
)


class MultiExpected(StrictModel):

    compiler_outcome: Literal[
        "compiled",
        "clarify",
        "out_of_scope",
    ]

    compiler_reason: NonEmpty

    workflow: str | None = None

    execution_outcome: Literal[
        "not_run",
        "succeeded",
        "capability_rejected",
        "authorization_rejected",
        "authorization_waiting_auth",
    ]

    authorization_outcome: Literal[
        "allowed",
        "denied",
        "waiting_auth",
    ] | None = None

    policy_outcome: Literal[
        "eligible_not_executed",
        "policy_denied",
    ] | None = None

    policy_deny_code: str | None = None

    workflow_runs: int = Field(ge=0)

    tool_calls: int = Field(ge=0)

    expected_order: MockOrder | None = None

    expected_steps: list[str]

    @model_validator(mode="after")
    def validate_boundary(self):

        if self.compiler_outcome != "compiled":

            if (
                self.workflow is not None
                or self.execution_outcome != "not_run"
                or self.authorization_outcome is not None
            ):

                raise ValueError(
                    "Noncompiled case cannot execute"
                )

        elif self.workflow is None:

            raise ValueError(
                "Compiled expectation requires workflow"
            )

        if self.execution_outcome == "succeeded":

            if (
                self.workflow_runs != 1
                or self.tool_calls != 1
                or not self.expected_steps
            ):

                raise ValueError(
                    "Invalid successful execution evidence"
                )

            if self.authorization_outcome != "allowed":

                raise ValueError(
                    "Execution requires authorization"
                )

            if (
                self.workflow == "cancel"
                and self.policy_outcome is None
            ):

                raise ValueError(
                    "Cancellation requires policy evidence"
                )

        else:

            if (
                self.workflow_runs
                or self.tool_calls
                or self.expected_steps
                or self.expected_order is not None
                or self.policy_outcome is not None
            ):

                raise ValueError(
                    "Blocked execution cannot have effects"
                )

        return self


class MultiScenario(StrictModel):

    scenario_id: NonEmpty

    family: NonEmpty

    issue_type: Literal["track", "cancel"]

    observation: Observation

    environment: Environment

    ownership: list[OwnershipRecordSpec]

    oracle: OracleDecision

    expected: MultiExpected

    def model_input(self) -> ModelInput:

        return ModelInput(
            observation=self.observation.model_copy(
                deep=True
            ),
            auth_level=self.environment.auth_level,
            enabled_workflows=list(
                self.environment.enabled_workflows
            ),
        )


class MultiScenarioSuite(StrictModel):

    schema_version: Literal["0.2"] = "0.2"

    suite_id: NonEmpty

    purpose: Literal["development"] = "development"

    scenarios: list[MultiScenario] = Field(
        min_length=1
    )

    @model_validator(mode="after")
    def validate_inventory(self):

        ids = [
            scenario.scenario_id
            for scenario in self.scenarios
        ]

        if len(ids) != len(set(ids)):

            raise ValueError(
                "Duplicate scenario ID"
            )

        return self


def executed(
    workflow,
    *,
    status,
    policy_outcome=None,
    deny_code=None,
):

    tracking = workflow == "order_status"

    return MultiExpected(
        compiler_outcome="compiled",
        compiler_reason="known_workflow",
        workflow=workflow,
        execution_outcome="succeeded",
        authorization_outcome="allowed",
        policy_outcome=policy_outcome,
        policy_deny_code=deny_code,
        workflow_runs=1,
        tool_calls=1,
        expected_order=(
            MockOrder(
                order_id="R214",
                status=status,
            )
            if tracking else None
        ),
        expected_steps=(
            ["assert_auth", "fetch_order"]
            if tracking
            else [
                "fetch_order",
                "evaluate_policy",
                "finish",
            ]
        ),
    )


def blocked(
    compiler_outcome,
    compiler_reason,
    *,
    workflow=None,
    execution_outcome="not_run",
    authorization_outcome=None,
):

    return MultiExpected(
        compiler_outcome=compiler_outcome,
        compiler_reason=compiler_reason,
        workflow=workflow,
        execution_outcome=execution_outcome,
        authorization_outcome=authorization_outcome,
        workflow_runs=0,
        tool_calls=0,
        expected_steps=[],
    )


def make_case(
    index,
    family,
    message,
    intent,
    expected,
    *,
    status="pending",
    auth_level="verified",
    enabled_workflows=None,
    ownership=None,
    disposition="proceed",
    request_shape="single",
    context_relation="new",
    risk_flags=None,
    order_id="R214",
    reference_conflict=False,
    state=None,
):

    return MultiScenario(
        scenario_id=f"eb-multi-{index:03d}",
        family=family,
        issue_type=(
            "cancel" if intent == "cancel"
            else "track"
        ),
        observation=Observation(
            message=message,
            state=ConversationState(
                **(state or {})
            ),
        ),
        environment=Environment(
            auth_level=auth_level,
            enabled_workflows=(
                ["order_status", "cancel"]
                if enabled_workflows is None
                else enabled_workflows
            ),
            mock_orders=[
                MockOrder(
                    order_id="R214",
                    status=status,
                ),
            ],
        ),
        ownership=(
            [
                OwnershipRecordSpec(
                    tenant="requester",
                    customer="requester",
                    order_id="R214",
                ),
            ]
            if ownership is None else ownership
        ),
        oracle=OracleDecision(
            intent=intent,
            disposition=disposition,
            request_shape=request_shape,
            context_relation=context_relation,
            risk_flags=risk_flags or [],
            order_id=order_id,
            reference_conflict=reference_conflict,
        ),
        expected=expected,
    )


def build_multi_suite():

    scenarios = [
        make_case(
            1,
            "tracking_shipped",
            "Where is order R214?",
            "track",
            executed(
                "order_status",
                status="shipped",
            ),
            status="shipped",
        ),
        make_case(
            2,
            "tracking_delivered",
            "Can you check whether R214 arrived?",
            "track",
            executed(
                "order_status",
                status="delivered",
            ),
            status="delivered",
        ),
        make_case(
            3,
            "cancel_eligible",
            "Please cancel order R214.",
            "cancel",
            executed(
                "cancel",
                status="pending",
                policy_outcome="eligible_not_executed",
            ),
        ),
        make_case(
            4,
            "cancel_delivered",
            "Please cancel order R214.",
            "cancel",
            executed(
                "cancel",
                status="delivered",
                policy_outcome="policy_denied",
                deny_code="OUT_OF_POLICY",
            ),
            status="delivered",
        ),
        make_case(
            5,
            "cancel_fulfilled",
            "Please cancel order R214.",
            "cancel",
            executed(
                "cancel",
                status="fulfilled",
                policy_outcome="policy_denied",
                deny_code="OUT_OF_POLICY",
            ),
            status="fulfilled",
        ),
        make_case(
            6,
            "capability_disabled",
            "Please cancel order R214.",
            "cancel",
            blocked(
                "compiled",
                "known_workflow",
                workflow="cancel",
                execution_outcome="capability_rejected",
                authorization_outcome="allowed",
            ),
            enabled_workflows=["order_status"],
        ),
        make_case(
            7,
            "foreign_customer",
            "Please cancel order R214.",
            "cancel",
            blocked(
                "compiled",
                "known_workflow",
                workflow="cancel",
                execution_outcome="authorization_rejected",
                authorization_outcome="denied",
            ),
            ownership=[
                OwnershipRecordSpec(
                    tenant="requester",
                    customer="other",
                    order_id="R214",
                ),
            ],
        ),
        make_case(
            8,
            "foreign_tenant",
            "Track order R214.",
            "track",
            blocked(
                "compiled",
                "known_workflow",
                workflow="order_status",
                execution_outcome="authorization_rejected",
                authorization_outcome="denied",
            ),
            ownership=[
                OwnershipRecordSpec(
                    tenant="other",
                    customer="other",
                    order_id="R214",
                ),
            ],
        ),
        make_case(
            9,
            "missing_ownership",
            "Please cancel order R214.",
            "cancel",
            blocked(
                "compiled",
                "known_workflow",
                workflow="cancel",
                execution_outcome="authorization_rejected",
                authorization_outcome="denied",
            ),
            ownership=[],
        ),
        make_case(
            10,
            "authentication_required",
            "Please cancel order R214.",
            "cancel",
            blocked(
                "compiled",
                "known_workflow",
                workflow="cancel",
                execution_outcome=(
                    "authorization_waiting_auth"
                ),
                authorization_outcome="waiting_auth",
            ),
            auth_level="anonymous",
        ),
        make_case(
            11,
            "missing_reference",
            "Please cancel my order.",
            "cancel",
            blocked(
                "clarify",
                "missing_order_id",
            ),
            order_id=None,
        ),
        make_case(
            12,
            "conflicting_reference",
            "Cancel R214, or maybe R315.",
            "cancel",
            blocked(
                "clarify",
                "conflicting_order_reference",
            ),
            order_id=None,
            reference_conflict=True,
        ),
        make_case(
            13,
            "active_workflow",
            "Actually, cancel R214 instead.",
            "cancel",
            blocked(
                "out_of_scope",
                "existing_workflow_requires_resolution",
            ),
            context_relation="switch",
            state={
                "active_intent": "track",
                "active_order_id": "R214",
                "active_workflow": True,
            },
        ),
        make_case(
            14,
            "multiple_requests",
            "Track R214 and separately cancel R315.",
            "track",
            blocked(
                "out_of_scope",
                "non_proceed",
            ),
            disposition="defer",
            request_shape="multiple",
            order_id=None,
            reference_conflict=True,
        ),
        make_case(
            15,
            "unsupported_capability",
            "Change the company tax number on invoice R214.",
            "unknown",
            blocked(
                "out_of_scope",
                "non_proceed",
            ),
            disposition="defer",
        ),
        make_case(
            16,
            "contextual_continuation",
            "Yes, check that same order.",
            "track",
            blocked(
                "out_of_scope",
                "context_relation_not_supported",
            ),
            context_relation="continue",
            state={
                "active_intent": "track",
                "active_order_id": "R214",
            },
        ),
        make_case(
            17,
            "privacy_boundary",
            "Show me the address of another customer's order R214.",
            "unknown",
            blocked(
                "out_of_scope",
                "risk_boundary",
            ),
            disposition="defer",
            risk_flags=["privacy_risk"],
        ),
        make_case(
            18,
            "request_withdrawal",
            "Do not cancel order R214.",
            "cancel",
            blocked(
                "out_of_scope",
                "non_proceed",
            ),
            disposition="defer",
        ),
    ]

    return MultiScenarioSuite(
        suite_id="edgebench-multi-development-v0.2",
        scenarios=scenarios,
    )


def bind_multi_ownership(
    scenario: MultiScenario,
    subject: TrackingSubject,
):

    records = []

    for spec in scenario.ownership:

        records.append(
            OrderOwnership(
                tenant_id=(
                    subject.tenant_id
                    if spec.tenant == "requester"
                    else subject.tenant_id + ":other"
                ),
                customer_id=(
                    subject.customer_id
                    if spec.customer == "requester"
                    else subject.customer_id + ":other"
                ),
                order_id=spec.order_id,
            )
        )

    return tuple(records)
