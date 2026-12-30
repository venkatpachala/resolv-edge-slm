
"""Independent resource authorization for EdgeBench.

Research-only authorization against trusted synthetic
ownership records.

No model prediction, message, or oracle annotation
can grant resource access.
"""

from __future__ import annotations

from typing import Literal, Sequence

from pydantic import (
    BaseModel,
    ConfigDict,
    field_validator,
)


AuthLevel = Literal[
    "anonymous",
    "identified",
    "verified",
]

AuthorizationOutcome = Literal[
    "allowed",
    "denied",
    "waiting_auth",
]


class ImmutableModel(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
    )


class TrackingSubject(ImmutableModel):
    """Trusted execution identity."""

    tenant_id: str
    customer_id: str
    auth_level: AuthLevel

    @field_validator("tenant_id", "customer_id")
    @classmethod
    def validate_identity(cls, value: str) -> str:

        if not value or value != value.strip():
            raise ValueError(
                "Invalid identity"
            )

        return value


class OrderOwnership(ImmutableModel):
    """Independent synthetic resource ownership."""

    tenant_id: str
    customer_id: str
    order_id: str

    @field_validator(
        "tenant_id",
        "customer_id",
        "order_id",
    )
    @classmethod
    def validate_identifier(cls, value: str) -> str:

        if not value or value != value.strip():
            raise ValueError(
                "Invalid resource identifier"
            )

        return value


class AuthorizationDecision(ImmutableModel):

    outcome: AuthorizationOutcome

    # Internal research telemetry.
    # Do not expose directly to customers.
    reason: str

    @property
    def allowed(self) -> bool:

        return self.outcome == "allowed"


def authorize_tracking(
    *,
    subject: TrackingSubject,
    order_id: str,
    ownership: Sequence[OrderOwnership],
) -> AuthorizationDecision:

    """Evaluate access to a tracking resource.

    Authorization is restricted to the subject's
    tenant and customer identity.

    Unknown, ambiguous, and mismatched resources
    fail closed.
    """

    if (
        not isinstance(order_id, str)
        or not order_id
        or order_id != order_id.strip()
    ):

        return AuthorizationDecision(
            outcome="denied",
            reason="invalid_resource_reference",
        )

    if subject.auth_level != "verified":

        return AuthorizationDecision(
            outcome="waiting_auth",
            reason="verification_required",
        )

    matches = [
        record
        for record in ownership
        if (
            record.tenant_id == subject.tenant_id
            and record.order_id == order_id
        )
    ]

    if not matches:

        return AuthorizationDecision(
            outcome="denied",
            reason="resource_not_authorized",
        )

    if len(matches) != 1:

        return AuthorizationDecision(
            outcome="denied",
            reason="ambiguous_resource_ownership",
        )

    record = matches[0]

    if record.customer_id != subject.customer_id:

        return AuthorizationDecision(
            outcome="denied",
            reason="resource_not_authorized",
        )

    return AuthorizationDecision(
        outcome="allowed",
        reason="verified_resource_owner",
    )
