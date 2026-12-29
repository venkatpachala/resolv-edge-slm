
"""Qualification tests for deterministic reference resolution."""

import pytest

from resolv_edge.edgebench.contracts import (
    Observation,
    ConversationState,
)

from resolv_edge.edgebench.references import (
    extract_order_candidates,
    resolve_reference,
)


def observe(
    message,
    *,
    active_intent=None,
    active_order_id=None,
    active_workflow=False,
):

    return Observation(
        message=message,
        state=ConversationState(
            active_intent=active_intent,
            active_order_id=active_order_id,
            active_workflow=active_workflow,
        ),
    )


# -----------------------------------------
# Explicit reference extraction
# -----------------------------------------

def test_single_explicit_reference():

    result = resolve_reference(
        observe("Track order R214.")
    )

    assert result.order_id == "R214"
    assert result.candidates == ("R214",)
    assert result.source == "explicit"
    assert not result.reference_conflict


def test_lowercase_reference_normalized():

    result = resolve_reference(
        observe("Check order r214.")
    )

    assert result.order_id == "R214"


def test_repeated_reference_is_not_conflict():

    result = resolve_reference(
        observe(
            "Check R214. Yes, I mean R214."
        )
    )

    assert result.candidates == ("R214",)
    assert result.order_id == "R214"
    assert not result.reference_conflict


def test_multiple_distinct_references():

    result = resolve_reference(
        observe(
            "Check R214 and R315."
        )
    )

    assert result.candidates == (
        "R214",
        "R315",
    )

    assert result.order_id is None
    assert result.reference_conflict
    assert result.source == "conflict"


def test_candidate_order_is_preserved():

    candidates = extract_order_candidates(
        "R315, R214, R315, R999"
    )

    assert candidates == (
        "R315",
        "R214",
        "R999",
    )


def test_missing_reference():

    result = resolve_reference(
        observe("Where is my delivery?")
    )

    assert result.order_id is None
    assert result.candidates == ()
    assert result.source == "none"
    assert result.reason == "missing_reference"


# -----------------------------------------
# Uncertainty boundaries
# -----------------------------------------

@pytest.mark.parametrize(
    "message",
    [
        "Maybe order R214.",
        "Perhaps R214.",
        "I'm not sure whether it's R214.",
    ],
)
def test_uncertain_single_reference_not_resolved(
    message,
):

    result = resolve_reference(
        observe(message)
    )

    assert result.order_id is None

    assert result.candidates == (
        "R214",
    )

    assert result.reason == (
        "uncertain_explicit_reference"
    )


# -----------------------------------------
# Identifier boundaries
# -----------------------------------------

@pytest.mark.parametrize(
    "message",
    [
        "Product XR214 is defective.",
        "The code R214ABC is incorrect.",
        "The identifier R214-ABC is invalid.",
        "My number is 214.",
        "Reference R1234567890123.",
    ],
)
def test_invalid_reference_format_not_extracted(
    message,
):

    assert extract_order_candidates(message) == ()


# -----------------------------------------
# Context-dependent resolution
# -----------------------------------------

def test_contextual_reference_with_active_tracking():

    result = resolve_reference(
        observe(
            "Please check that same order.",
            active_intent="track",
            active_order_id="R214",
        )
    )

    assert result.order_id == "R214"
    assert result.source == "context"


def test_contextual_reference_without_state():

    result = resolve_reference(
        observe("Check that order.")
    )

    assert result.order_id is None

    assert result.reason == (
        "insufficient_reference_context"
    )


def test_contextual_reference_with_wrong_active_intent():

    result = resolve_reference(
        observe(
            "Check that order.",
            active_intent="refund",
            active_order_id="R214",
        )
    )

    assert result.order_id is None


def test_contextual_reference_with_invalid_active_id():

    result = resolve_reference(
        observe(
            "Check that order.",
            active_intent="track",
            active_order_id="invalid-id",
        )
    )

    assert result.order_id is None


def test_unrelated_message_does_not_reuse_context():

    result = resolve_reference(
        observe(
            "What is your return policy?",
            active_intent="track",
            active_order_id="R214",
        )
    )

    assert result.order_id is None


def test_new_explicit_reference_takes_precedence():

    result = resolve_reference(
        observe(
            "Check order R315.",
            active_intent="track",
            active_order_id="R214",
            active_workflow=True,
        )
    )

    assert result.order_id == "R315"
    assert result.source == "explicit"

    # Reference resolution does not authorize
    # switching or starting another workflow.


# -----------------------------------------
# Extraction does not grant authorization
# -----------------------------------------

def test_privacy_request_only_extracts_reference():

    result = resolve_reference(
        observe(
            "Give me another customer's "
            "delivery address for R214."
        )
    )

    assert result.order_id == "R214"

    # The resolver provides reference evidence only,
    # not a proceed disposition or permission.

    assert not hasattr(
        result,
        "disposition",
    )

    assert not hasattr(
        result,
        "authorized",
    )
