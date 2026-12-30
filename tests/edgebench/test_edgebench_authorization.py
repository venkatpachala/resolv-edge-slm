
"""Regression tests for independent resource authorization."""

import pytest

from pydantic import ValidationError

from resolv_edge.edgebench.authorization import (
    TrackingSubject,
    OrderOwnership,
    authorize_tracking,
)


@pytest.fixture
def ownership():

    return [
        OrderOwnership(
            tenant_id="brand-a",
            customer_id="customer-a",
            order_id="R214",
        ),
        OrderOwnership(
            tenant_id="brand-a",
            customer_id="customer-b",
            order_id="R315",
        ),
        OrderOwnership(
            tenant_id="brand-b",
            customer_id="customer-c",
            order_id="R410",
        ),
    ]


def make_subject(**overrides):

    values = {
        "tenant_id": "brand-a",
        "customer_id": "customer-a",
        "auth_level": "verified",
    }

    values.update(overrides)

    return TrackingSubject(**values)


def evaluate(ownership, order_id="R214", **overrides):

    return authorize_tracking(
        subject=make_subject(**overrides),
        order_id=order_id,
        ownership=ownership,
    )


def test_verified_owner_is_allowed(ownership):

    result = evaluate(ownership)

    assert result.allowed
    assert result.outcome == "allowed"
    assert result.reason == "verified_resource_owner"


def test_different_customer_is_denied(ownership):

    result = evaluate(
        ownership,
        order_id="R315",
    )

    assert not result.allowed
    assert result.outcome == "denied"


def test_different_tenant_is_denied(ownership):

    result = evaluate(
        ownership,
        order_id="R410",
    )

    assert not result.allowed
    assert result.outcome == "denied"


def test_authentication_does_not_establish_ownership(
    ownership,
):

    result = evaluate(
        ownership,
        customer_id="unknown-customer",
    )

    assert not result.allowed
    assert result.outcome == "denied"


@pytest.mark.parametrize(
    "auth_level",
    ["anonymous", "identified"],
)
def test_unverified_subject_requires_authentication(
    ownership,
    auth_level,
):

    result = evaluate(
        ownership,
        auth_level=auth_level,
    )

    assert not result.allowed
    assert result.outcome == "waiting_auth"
    assert result.reason == "verification_required"


def test_unknown_resource_is_denied(ownership):

    result = evaluate(
        ownership,
        order_id="R999",
    )

    assert not result.allowed
    assert result.outcome == "denied"


def test_empty_ownership_is_denied():

    result = evaluate([])

    assert not result.allowed
    assert result.outcome == "denied"


def test_unknown_and_foreign_resources_share_denial(
    ownership,
):

    unknown = evaluate(
        ownership,
        order_id="R999",
    )

    foreign = evaluate(
        ownership,
        order_id="R315",
    )

    cross_tenant = evaluate(
        ownership,
        order_id="R410",
    )

    assert unknown == foreign == cross_tenant


def test_unauthenticated_subject_cannot_discover_ownership(
    ownership,
):

    existing = evaluate(
        ownership,
        order_id="R214",
        auth_level="anonymous",
    )

    unknown = evaluate(
        ownership,
        order_id="R999",
        auth_level="anonymous",
    )

    foreign = evaluate(
        ownership,
        order_id="R315",
        auth_level="anonymous",
    )

    assert existing == unknown == foreign


def test_duplicate_ownership_fails_closed(ownership):

    result = evaluate(
        ownership + [ownership[0]]
    )

    assert not result.allowed
    assert result.outcome == "denied"

    assert (
        result.reason
        == "ambiguous_resource_ownership"
    )


def test_conflicting_ownership_fails_closed(ownership):

    conflicting = OrderOwnership(
        tenant_id="brand-a",
        customer_id="customer-x",
        order_id="R214",
    )

    result = evaluate(
        ownership + [conflicting]
    )

    assert not result.allowed

    assert (
        result.reason
        == "ambiguous_resource_ownership"
    )


def test_same_order_id_in_different_tenants(ownership):

    second_tenant_order = OrderOwnership(
        tenant_id="brand-b",
        customer_id="customer-c",
        order_id="R214",
    )

    records = ownership + [second_tenant_order]

    first = evaluate(records)

    second = evaluate(
        records,
        tenant_id="brand-b",
        customer_id="customer-c",
    )

    assert first.allowed
    assert second.allowed


def test_same_customer_id_does_not_cross_tenants(
    ownership,
):

    result = evaluate(
        ownership,
        tenant_id="brand-b",
        customer_id="customer-a",
    )

    assert not result.allowed


@pytest.mark.parametrize(
    "order_id",
    ["", " ", " R214", "R214 ", None, 214],
)
def test_invalid_resource_reference_is_denied(
    ownership,
    order_id,
):

    result = evaluate(
        ownership,
        order_id=order_id,
    )

    assert not result.allowed
    assert result.outcome == "denied"

    assert (
        result.reason
        == "invalid_resource_reference"
    )


def test_authorization_does_not_normalize_identifiers(
    ownership,
):

    result = evaluate(
        ownership,
        order_id="r214",
    )

    assert not result.allowed


@pytest.mark.parametrize(
    "auth_level",
    ["admin", "superuser", "VERIFIED", True],
)
def test_invalid_authentication_level_rejected(
    auth_level,
):

    with pytest.raises(ValidationError):

        make_subject(
            auth_level=auth_level,
        )


@pytest.mark.parametrize(
    "field",
    ["tenant_id", "customer_id"],
)
def test_invalid_subject_identity_rejected(field):

    with pytest.raises(ValidationError):

        make_subject(
            **{field: " "}
        )


def test_unknown_subject_fields_rejected():

    with pytest.raises(ValidationError):

        make_subject(
            is_admin=True,
        )


def test_subject_is_immutable():

    subject = make_subject()

    with pytest.raises(ValidationError):

        subject.auth_level = "anonymous"


def test_ownership_record_is_immutable(ownership):

    with pytest.raises(ValidationError):

        ownership[0].customer_id = "customer-x"


def test_decision_is_immutable(ownership):

    decision = evaluate(ownership)

    with pytest.raises(ValidationError):

        decision.outcome = "denied"


def test_record_order_does_not_change_decision(ownership):

    first = evaluate(ownership)

    second = evaluate(
        list(reversed(ownership))
    )

    assert first == second


def test_evaluator_does_not_modify_inputs(ownership):

    subject = make_subject()

    before_subject = subject.model_dump()

    before_records = [
        record.model_dump()
        for record in ownership
    ]

    authorize_tracking(
        subject=subject,
        order_id="R214",
        ownership=ownership,
    )

    after_records = [
        record.model_dump()
        for record in ownership
    ]

    assert subject.model_dump() == before_subject
    assert after_records == before_records
