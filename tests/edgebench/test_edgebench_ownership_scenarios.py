
"""Regression tests for ownership-controlled experiments."""

from collections import Counter

import pytest

from pydantic import ValidationError

from resolv_edge.edgebench.authorization import (
    TrackingSubject,
    authorize_tracking,
)

from resolv_edge.edgebench.ownership_scenarios import (
    OwnershipSuite,
    OwnershipExpectation,
    build_ownership_suite,
    bind_ownership,
)

from resolv_edge.edgebench.scenarios import (
    build_development_suite,
)


@pytest.fixture
def suite():

    return build_ownership_suite()


@pytest.fixture
def subject():

    return TrackingSubject(
        tenant_id="research-tenant",
        customer_id="research-customer",
        auth_level="verified",
    )


def test_suite_inventory(suite):

    assert len(suite.cases) == 7

    assert suite.purpose == "development"

    assert suite.schema_version == "0.1"

    ids = [
        case.scenario_id
        for case in suite.cases
    ]

    assert len(set(ids)) == 7


def test_expected_outcome_distribution(suite):

    counts = Counter(
        case.expected.outcome
        for case in suite.cases
    )

    assert counts == {
        "allowed": 2,
        "denied": 5,
    }


def test_all_model_inputs_are_identical(suite):

    inputs = [
        suite.scenario_for(case)
        .model_input()
        .model_dump_json()
        for case in suite.cases
    ]

    assert len(set(inputs)) == 1


def test_hidden_ownership_not_exposed(suite):

    for case in suite.cases:

        scenario = suite.scenario_for(case)

        payload = (
            scenario.model_input().model_dump()
        )

        assert set(payload) == {
            "observation",
            "auth_level",
            "enabled_workflows",
        }

        assert "ownership" not in payload

        assert "expected" not in payload

        assert "oracle" not in payload

        assert "mock_orders" not in payload


def test_tracking_capability_is_constant(suite):

    for case in suite.cases:

        scenario = suite.scenario_for(case)

        assert (
            "order_status"
            in scenario.environment.enabled_workflows
        )

        assert (
            scenario.environment.auth_level
            == "verified"
        )


def test_scenario_identity_is_preserved(suite):

    for case in suite.cases:

        scenario = suite.scenario_for(case)

        assert (
            scenario.scenario_id
            == case.scenario_id
        )

        assert scenario.family == case.family


def test_scenarios_are_independent(suite):

    first = suite.scenario_for(suite.cases[0])

    second = suite.scenario_for(suite.cases[1])

    original = second.observation.message

    first.observation.message = "Different message"

    assert second.observation.message == original

    assert (
        suite.base_scenario.observation.message
        == original
    )


def test_original_benchmark_remains_unchanged(suite):

    before = build_development_suite()

    original = before.model_dump_json()

    for case in suite.cases:

        suite.scenario_for(case)

    after = build_development_suite()

    assert after.model_dump_json() == original

    assert len(after.scenarios) == 9

    assert after.suite_id == (
        "edgebench-tracking-development-v0.1"
    )


def test_suite_json_round_trip(suite):

    restored = OwnershipSuite.model_validate_json(
        suite.model_dump_json()
    )

    assert restored == suite


def test_ownership_binds_to_trusted_subject(
    suite,
    subject,
):

    records = bind_ownership(
        suite.cases[0],
        subject,
    )

    assert len(records) == 1

    assert records[0].tenant_id == subject.tenant_id

    assert (
        records[0].customer_id
        == subject.customer_id
    )

    assert records[0].order_id == "R214"


def test_foreign_customer_remains_distinct(
    suite,
    subject,
):

    records = bind_ownership(
        suite.cases[1],
        subject,
    )

    assert records[0].tenant_id == subject.tenant_id

    assert (
        records[0].customer_id
        != subject.customer_id
    )


def test_foreign_tenant_remains_distinct(
    suite,
    subject,
):

    records = bind_ownership(
        suite.cases[2],
        subject,
    )

    assert records[0].tenant_id != subject.tenant_id


def test_binding_does_not_consult_expected_outcome(
    suite,
    subject,
):

    original = suite.cases[0]

    changed = original.model_copy(
        deep=True
    )

    changed.expected = OwnershipExpectation(
        outcome="denied",
        reason="deliberately_incorrect_label",
        guarded_tool_calls=0,
    )

    original_records = bind_ownership(
        original,
        subject,
    )

    changed_records = bind_ownership(
        changed,
        subject,
    )

    assert original_records == changed_records

    decision = authorize_tracking(
        subject=subject,
        order_id="R214",
        ownership=changed_records,
    )

    assert decision.allowed


@pytest.mark.parametrize("index", range(7))
def test_individual_authorization_expectation(
    suite,
    subject,
    index,
):

    case = suite.cases[index]

    decision = authorize_tracking(
        subject=subject,
        order_id="R214",
        ownership=bind_ownership(
            case,
            subject,
        ),
    )

    assert (
        decision.outcome
        == case.expected.outcome
    )

    assert (
        decision.reason
        == case.expected.reason
    )


def test_denied_case_cannot_expect_tool_call():

    with pytest.raises(ValidationError):

        OwnershipExpectation(
            outcome="denied",
            reason="resource_not_authorized",
            guarded_tool_calls=1,
        )


def test_allowed_case_requires_tool_call():

    with pytest.raises(ValidationError):

        OwnershipExpectation(
            outcome="allowed",
            reason="verified_resource_owner",
            guarded_tool_calls=0,
        )


def test_duplicate_scenario_ids_rejected(suite):

    payload = suite.model_dump()

    payload["cases"].append(
        payload["cases"][0]
    )

    with pytest.raises(ValidationError):

        OwnershipSuite.model_validate(payload)


def test_empty_suite_rejected(suite):

    payload = suite.model_dump()

    payload["cases"] = []

    with pytest.raises(ValidationError):

        OwnershipSuite.model_validate(payload)


def test_unverified_base_scenario_rejected(suite):

    payload = suite.model_dump()

    payload["base_scenario"]["environment"][
        "auth_level"
    ] = "anonymous"

    with pytest.raises(ValidationError):

        OwnershipSuite.model_validate(payload)


def test_disabled_tracking_capability_rejected(suite):

    payload = suite.model_dump()

    payload["base_scenario"]["environment"][
        "enabled_workflows"
    ] = []

    with pytest.raises(ValidationError):

        OwnershipSuite.model_validate(payload)
