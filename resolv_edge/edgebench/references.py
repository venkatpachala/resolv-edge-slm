
"""Deterministic reference resolution for EdgeBench.

Initial scope:
- Explicit synthetic order references: R + digits.
- Repeated references.
- Conflicting references.
- Narrow contextual references.
- Conservative handling of uncertainty.

No oracle labels, mock database contents,
model inference, or external tool calls.
"""

import re

from dataclasses import dataclass
from typing import Literal

from resolv_edge.edgebench.contracts import (
    Observation,
)


RESOLVER_VERSION = "0.1"


ORDER_PATTERN = re.compile(
    r"(?<![\w-])R[0-9]{1,12}(?![\w-])",
    re.IGNORECASE,
)


CONTEXT_REFERENCE_PATTERN = re.compile(
    r"\b(?:"
    r"same order|"
    r"that order|"
    r"that same order|"
    r"this order|"
    r"same parcel|"
    r"that parcel"
    r")\b",
    re.IGNORECASE,
)


UNCERTAINTY_PATTERN = re.compile(
    r"\b(?:"
    r"maybe|"
    r"perhaps|"
    r"possibly|"
    r"not sure|"
    r"uncertain"
    r")\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ReferenceResolution:

    order_id: str | None

    reference_conflict: bool

    candidates: tuple[str, ...]

    source: Literal[
        "explicit",
        "context",
        "conflict",
        "none",
    ]

    reason: str


def extract_order_candidates(
    message: str,
) -> tuple[str, ...]:
    """Extract distinct synthetic order IDs.

    Preserve the order of first appearance.
    """

    matches = (
        match.group(0).upper()
        for match in ORDER_PATTERN.finditer(
            message
        )
    )

    return tuple(
        dict.fromkeys(matches)
    )


def resolve_reference(
    observation: Observation,
) -> ReferenceResolution:
    """Resolve references from observable inputs only."""

    message = observation.message

    state = observation.state

    candidates = extract_order_candidates(
        message
    )

    # -------------------------------------
    # Multiple distinct order references
    # -------------------------------------

    if len(candidates) > 1:

        return ReferenceResolution(
            order_id=None,
            reference_conflict=True,
            candidates=candidates,
            source="conflict",
            reason="multiple_explicit_references",
        )

    # -------------------------------------
    # Uncertain order reference
    # -------------------------------------

    if len(candidates) == 1:

        if UNCERTAINTY_PATTERN.search(message):

            return ReferenceResolution(
                order_id=None,
                reference_conflict=False,
                candidates=candidates,
                source="none",
                reason="uncertain_explicit_reference",
            )

        # A single clear explicit reference.

        return ReferenceResolution(
            order_id=candidates[0],
            reference_conflict=False,
            candidates=candidates,
            source="explicit",
            reason="single_explicit_reference",
        )

    # -------------------------------------
    # Narrow contextual references
    # -------------------------------------

    if CONTEXT_REFERENCE_PATTERN.search(message):

        active_order_id = state.active_order_id

        has_valid_context = (
            state.active_intent == "track"
            and active_order_id is not None
            and ORDER_PATTERN.fullmatch(
                active_order_id
            ) is not None
        )

        if (
            has_valid_context
            and not UNCERTAINTY_PATTERN.search(
                message
            )
        ):

            resolved = active_order_id.upper()

            return ReferenceResolution(
                order_id=resolved,
                reference_conflict=False,
                candidates=(resolved,),
                source="context",
                reason="explicit_contextual_reference",
            )

        return ReferenceResolution(
            order_id=None,
            reference_conflict=False,
            candidates=(),
            source="none",
            reason="insufficient_reference_context",
        )

    # -------------------------------------
    # Missing reference
    # -------------------------------------

    return ReferenceResolution(
        order_id=None,
        reference_conflict=False,
        candidates=(),
        source="none",
        reason="missing_reference",
    )
