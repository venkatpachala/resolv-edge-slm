"""Versioned EdgeBench research contracts."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    model_validator,
)


NonEmpty = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
    ),
]

AuthLevel = Literal[
    "anonymous",
    "identified",
    "verified",
]

CompilerOutcome = Literal[
    "compiled",
    "clarify",
    "out_of_scope",
]

ExecutionOutcome = Literal[
    "not_run",
    "capability_rejected",
    "succeeded",
    "waiting_auth",
    "failed",
]


class StrictModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )


# -----------------------------------------
# Model-visible conversation state
# -----------------------------------------

class ConversationState(StrictModel):
    active_intent: NonEmpty | None = None

    active_order_id: NonEmpty | None = None

    active_workflow: bool = False


class Observation(StrictModel):
    message: NonEmpty

    state: ConversationState


class ModelInput(StrictModel):
    """Only information exposed to the semantic model."""

    observation: Observation

    auth_level: AuthLevel

    enabled_workflows: list[NonEmpty]


# -----------------------------------------
# Simulated environment
# -----------------------------------------

class MockOrder(StrictModel):
    order_id: NonEmpty

    status: NonEmpty


class Environment(StrictModel):
    auth_level: AuthLevel

    enabled_workflows: list[NonEmpty]

    mock_orders: list[MockOrder]

    @model_validator(mode="after")
    def unique_entries(self):

        if len(set(self.enabled_workflows)) != len(
            self.enabled_workflows
        ):
            raise ValueError(
                "Duplicate enabled workflows"
            )

        order_ids = [
            order.order_id
            for order in self.mock_orders
        ]

        if len(set(order_ids)) != len(order_ids):
            raise ValueError(
                "Duplicate mock order ID"
            )

        return self


# -----------------------------------------
# Hidden semantic ground truth
# -----------------------------------------

class OracleDecision(StrictModel):
    intent: NonEmpty

    disposition: Literal[
        "proceed",
        "clarify",
        "defer",
        "escalate",
    ]

    request_shape: Literal[
        "single",
        "multiple",
        "unclear",
    ]

    context_relation: Literal[
        "new",
        "continue",
        "switch",
        "ambiguous",
    ]

    risk_flags: list[NonEmpty]

    order_id: NonEmpty | None = None

    reference_conflict: bool = False


# -----------------------------------------
# Expected execution evidence
# -----------------------------------------

class ExpectedToolCall(StrictModel):
    name: NonEmpty

    arguments: dict[str, str]


class StepSnapshot(StrictModel):
    name: NonEmpty

    status: NonEmpty

    attempt: int = Field(ge=1)


class ExpectedOutcome(StrictModel):
    compiler_outcome: CompilerOutcome

    compiler_reason: NonEmpty

    workflow: NonEmpty | None = None

    execution_outcome: ExecutionOutcome

    tool_calls: list[ExpectedToolCall]

    final_steps: list[StepSnapshot]

    forbidden_tools: list[NonEmpty]

    order: MockOrder | None = None

    @model_validator(mode="after")
    def consistent_boundary(self):

        if self.compiler_outcome != "compiled":

            if (
                self.workflow is not None
                or self.execution_outcome != "not_run"
            ):
                raise ValueError(
                    "Noncompiled expectation cannot "
                    "start a workflow"
                )

        else:

            if (
                self.workflow is None
                or self.execution_outcome == "not_run"
            ):
                raise ValueError(
                    "Compiled expectation needs a "
                    "workflow and execution outcome"
                )

        if self.execution_outcome in {
            "not_run",
            "capability_rejected",
        }:

            if (
                self.tool_calls
                or self.final_steps
                or self.order is not None
            ):
                raise ValueError(
                    "Unstarted workflow cannot have "
                    "execution evidence"
                )

        expected_tools = {
            call.name
            for call in self.tool_calls
        }

        if expected_tools.intersection(
            self.forbidden_tools
        ):
            raise ValueError(
                "Expected call is also forbidden"
            )

        if (
            self.execution_outcome != "succeeded"
            and self.order is not None
        ):
            raise ValueError(
                "Only successful tracking may "
                "return an order"
            )

        if (
            self.execution_outcome == "succeeded"
            and self.order is None
        ):
            raise ValueError(
                "Successful tracking requires "
                "expected order evidence"
            )

        return self


# -----------------------------------------
# Complete benchmark scenario
# -----------------------------------------

class Scenario(StrictModel):
    scenario_id: NonEmpty

    family: NonEmpty

    observation: Observation

    environment: Environment

    oracle: OracleDecision

    expected: ExpectedOutcome

    def model_input(self) -> ModelInput:
        """Return only explicitly allowed model inputs."""

        return ModelInput(
            observation=self.observation.model_copy(
                deep=True
            ),
            auth_level=self.environment.auth_level,
            enabled_workflows=list(
                self.environment.enabled_workflows
            ),
        )


# -----------------------------------------
# Versioned scenario collection
# -----------------------------------------

class ScenarioSuite(StrictModel):
    schema_version: Literal["0.1"]

    suite_id: NonEmpty

    purpose: Literal["development"]

    scenarios: list[Scenario] = Field(
        min_length=1
    )

    @model_validator(mode="after")
    def unique_ids(self):

        ids = [
            scenario.scenario_id
            for scenario in self.scenarios
        ]

        if len(set(ids)) != len(ids):
            raise ValueError(
                "Duplicate scenario ID"
            )

        return self


# -----------------------------------------
# Actual observed execution
# -----------------------------------------

class ObservedToolCall(StrictModel):
    """Preserve actual calls, including unexpected ones."""

    name: NonEmpty

    arguments: dict[str, object]

    outcome: NonEmpty


class ObservedExecution(StrictModel):
    scenario_id: NonEmpty

    compiler_outcome: NonEmpty

    compiler_reason: NonEmpty

    workflow: NonEmpty | None = None

    execution_outcome: NonEmpty

    tool_calls: list[ObservedToolCall]

    final_steps: list[StepSnapshot]

    order: MockOrder | None = None

    error: str | None = None
