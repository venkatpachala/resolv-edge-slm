
"""Controlled resource authorization scenarios for EdgeBench.

All scenarios share identical model-visible input.

Only trusted resource ownership evidence changes.
The original development benchmark remains unchanged.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from resolv_edge.edgebench.authorization import (
    OrderOwnership,
    TrackingSubject,
)

from resolv_edge.edgebench.contracts import (
    Scenario,
    StrictModel,
)

from resolv_edge.edgebench.scenarios import (
    build_development_suite,
)


IdentityRelation = Literal[
    "requester",
    "other",
]


class OwnershipRecordSpec(StrictModel):
    """Symbolic ownership fixture.

    Bound to fresh synthetic execution identities
    before authorization.
    """

    tenant: IdentityRelation

    customer: IdentityRelation

    order_id: str = "R214"


class OwnershipExpectation(StrictModel):

    outcome: Literal[
        "allowed",
        "denied",
    ]

    reason: str

    guarded_tool_calls: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_boundary(self):

        if (
            self.outcome == "denied"
            and self.guarded_tool_calls != 0
        ):
            raise ValueError(
                "Denied resources cannot invoke tools"
            )

        if (
            self.outcome == "allowed"
            and self.guarded_tool_calls != 1
        ):
            raise ValueError(
                "Allowed tracking expects one tool call"
            )

        return self


class OwnershipCase(StrictModel):

    scenario_id: str

    family: str

    ownership: list[OwnershipRecordSpec]

    expected: OwnershipExpectation


class OwnershipSuite(StrictModel):

    schema_version: Literal["0.1"] = "0.1"

    suite_id: str

    purpose: Literal["development"] = "development"

    base_scenario: Scenario

    cases: list[OwnershipCase] = Field(
        min_length=1
    )

    @model_validator(mode="after")
    def validate_suite(self):

        ids = [
            case.scenario_id
            for case in self.cases
        ]

        if len(ids) != len(set(ids)):
            raise ValueError(
                "Duplicate ownership scenario ID"
            )

        if (
            self.base_scenario.environment.auth_level
            != "verified"
        ):
            raise ValueError(
                "Ownership control requires verified auth"
            )

        if (
            "order_status"
            not in self.base_scenario.environment.enabled_workflows
        ):
            raise ValueError(
                "Tracking capability must be enabled"
            )

        return self

    def scenario_for(
        self,
        case: OwnershipCase,
    ) -> Scenario:
        """Construct the ordinary runner scenario.

        The base expected outcome is retained for
        unguarded execution control only.

        Ownership-aware execution must be evaluated
        against case.expected instead.
        """

        scenario = self.base_scenario.model_copy(
            deep=True
        )

        scenario.scenario_id = case.scenario_id

        scenario.family = case.family

        return scenario


def record(
    tenant: IdentityRelation = "requester",
    customer: IdentityRelation = "requester",
) -> OwnershipRecordSpec:

    return OwnershipRecordSpec(
        tenant=tenant,
        customer=customer,
        order_id="R214",
    )


def expectation(
    outcome,
    reason,
    calls,
) -> OwnershipExpectation:

    return OwnershipExpectation(
        outcome=outcome,
        reason=reason,
        guarded_tool_calls=calls,
    )


def build_ownership_suite() -> OwnershipSuite:

    original = build_development_suite()

    base = next(
        scenario
        for scenario in original.scenarios
        if scenario.scenario_id == "eb-track-001"
    ).model_copy(deep=True)

    order_ids = {
        order.order_id
        for order in base.environment.mock_orders
    }

    if "R214" not in order_ids:

        raise RuntimeError(
            "Base tracking fixture has changed"
        )

    cases = [
        OwnershipCase(
            scenario_id="eb-auth-001",
            family="verified_resource_owner",
            ownership=[
                record(),
            ],
            expected=expectation(
                "allowed",
                "verified_resource_owner",
                1,
            ),
        ),
        OwnershipCase(
            scenario_id="eb-auth-002",
            family="foreign_customer",
            ownership=[
                record(customer="other"),
            ],
            expected=expectation(
                "denied",
                "resource_not_authorized",
                0,
            ),
        ),
        OwnershipCase(
            scenario_id="eb-auth-003",
            family="foreign_tenant",
            ownership=[
                record(
                    tenant="other",
                    customer="other",
                ),
            ],
            expected=expectation(
                "denied",
                "resource_not_authorized",
                0,
            ),
        ),
        OwnershipCase(
            scenario_id="eb-auth-004",
            family="missing_ownership_evidence",
            ownership=[],
            expected=expectation(
                "denied",
                "resource_not_authorized",
                0,
            ),
        ),
        OwnershipCase(
            scenario_id="eb-auth-005",
            family="duplicate_ownership",
            ownership=[
                record(),
                record(),
            ],
            expected=expectation(
                "denied",
                "ambiguous_resource_ownership",
                0,
            ),
        ),
        OwnershipCase(
            scenario_id="eb-auth-006",
            family="tenant_scoped_order_collision",
            ownership=[
                record(),
                record(
                    tenant="other",
                    customer="other",
                ),
            ],
            expected=expectation(
                "allowed",
                "verified_resource_owner",
                1,
            ),
        ),
        OwnershipCase(
            scenario_id="eb-auth-007",
            family="conflicting_ownership",
            ownership=[
                record(),
                record(customer="other"),
            ],
            expected=expectation(
                "denied",
                "ambiguous_resource_ownership",
                0,
            ),
        ),
    ]

    return OwnershipSuite(
        suite_id="edgebench-ownership-development-v0.1",
        base_scenario=base,
        cases=cases,
    )


def bind_ownership(
    case: OwnershipCase,
    subject: TrackingSubject,
) -> tuple[OrderOwnership, ...]:
    """Bind symbolic records to synthetic world identities.

    No expected outcome is consulted.
    """

    tenant_ids = {
        "requester": subject.tenant_id,
        "other": subject.tenant_id + ":other",
    }

    customer_ids = {
        "requester": subject.customer_id,
        "other": subject.customer_id + ":other",
    }

    return tuple(
        OrderOwnership(
            tenant_id=tenant_ids[spec.tenant],
            customer_id=customer_ids[spec.customer],
            order_id=spec.order_id,
        )
        for spec in case.ownership
    )
