import json
from pathlib import Path
from resolv_edge.data.paths import data_root
from collections import Counter

from resolv_edge.contracts import (
    SupervisorRequest,
    SupervisorPrediction,
)

from resolv_edge.validation import (
    validate_prediction_context,
)

from resolv_edge.routing import resolve_route

from resolv_edge.data.build_sft_v2 import input_hash


OUTPUT = data_root() / "v3_draft/contrast_pilot.jsonl"

RECORDS = []


def make_request(message, active_intent=None):
    return {
        "message": message,
        "context": {
            "active_intent": active_intent,
        },
    }


def make_target(
    intent,
    disposition,
    reason,
    relation="new",
    dialogue_act="request",
    shape="single",
    secondary=None,
    risk_flags=None,
):
    return {
        "primary_intent": intent,
        "secondary_intents": secondary or [],
        "dialogue_act": dialogue_act,
        "context_relation": relation,
        "request_shape": shape,
        "disposition": disposition,
        "risk_flags": risk_flags or [],
        "reason_code": reason,
    }


def add_record(
    record_id,
    pair_id,
    augmentation,
    dimension,
    request,
    target,
    expected_route,
    rationale,
):
    validated_request = (
        SupervisorRequest.model_validate_json(
            json.dumps(request)
        )
    )

    validated_target = (
        SupervisorPrediction.model_validate_json(
            json.dumps(target)
        )
    )

    validate_prediction_context(
        validated_request,
        validated_target,
    )

    # Dataset-level continuation invariant.
    # Does not modify the historical validator.
    if (
        target["context_relation"] == "continue"
        and validated_target.primary_intent
        != validated_request.context.active_intent
    ):
        raise ValueError(
            f"Continuation mismatch: {record_id}"
        )

    route = resolve_route(
        validated_target,
        guardrails_blocked=False,
    )

    if route.value != expected_route:
        raise ValueError(
            f"Route mismatch: {record_id}: "
            f"{route.value} != {expected_route}"
        )

    normalized_request = validated_request.model_dump(
        mode="json"
    )

    RECORDS.append({
        "id": record_id,
        "source": "synthetic_v3_pilot",
        "generator_version": "v3-pilot-0.1",
        "scenario_group": pair_id,
        "contrast_pair_id": pair_id,
        "augmentation": augmentation,
        "slice": dimension,
        "input": normalized_request,
        "target": validated_target.model_dump(
            mode="json"
        ),
        "input_sha256": input_hash(
            normalized_request
        ),
        "expected_route": expected_route,
        "annotation_rationale": rationale,
        "review_status": "synthetic_draft",
    })

def generate_capability_pairs():

    # Pair 1: supported refund vs unsupported billing.

    add_record(
        record_id="v3-a-001-positive",
        pair_id="v3-a-001",
        augmentation="A",
        dimension="capability_boundary",
        request=make_request(
            "Please refund the cost of the jacket "
            "I sent back last week."
        ),
        target=make_target(
            intent="refund",
            disposition="proceed",
            reason="clear_request",
        ),
        expected_route="identity_gate",
        rationale="Explicit supported refund request.",
    )

    add_record(
        record_id="v3-a-001-negative",
        pair_id="v3-a-001",
        augmentation="A",
        dimension="capability_boundary",
        request=make_request(
            "Please correct the company name on "
            "the invoice for that refunded jacket."
        ),
        target=make_target(
            intent="unknown",
            disposition="defer",
            reason="unsupported_request",
        ),
        expected_route="fallback",
        rationale=(
            "The requested action is invoice correction, "
            "not a refund."
        ),
    )

    # Pair 2: one tracking task vs two independent tasks.

    add_record(
        record_id="v3-a-002-positive",
        pair_id="v3-a-002",
        augmentation="A",
        dimension="request_independence",
        request=make_request(
            "Find out where parcel R214 is."
        ),
        target=make_target(
            intent="track",
            disposition="proceed",
            reason="clear_request",
        ),
        expected_route="identity_gate",
        rationale="One independently actionable task.",
    )

    add_record(
        record_id="v3-a-002-negative",
        pair_id="v3-a-002",
        augmentation="A",
        dimension="request_independence",
        request=make_request(
            "Find out where parcel R214 is and "
            "separately check the location of parcel R315."
        ),
        target=make_target(
            intent="track",
            disposition="defer",
            reason="multiple_requests",
            shape="multiple",
        ),
        expected_route="fallback",
        rationale=(
            "Two independent tracking requests. "
            "Identical intents do not imply a single task."
        ),
    )

def generate_context_pairs():

    # Pair 3: identical message, different context.

    add_record(
        record_id="v3-b-001-positive",
        pair_id="v3-b-001",
        augmentation="B",
        dimension="context_dependency",
        request=make_request(
            "Yes, go ahead with that.",
            active_intent="return",
        ),
        target=make_target(
            intent="return",
            disposition="proceed",
            reason="context_continuation",
            relation="continue",
            dialogue_act="affirmation",
        ),
        expected_route="identity_gate",
        rationale="Known active return intent.",
    )

    add_record(
        record_id="v3-b-001-negative",
        pair_id="v3-b-001",
        augmentation="B",
        dimension="context_dependency",
        request=make_request(
            "Yes, go ahead with that."
        ),
        target=make_target(
            intent="unknown",
            disposition="clarify",
            reason="missing_context",
            relation="ambiguous",
            dialogue_act="affirmation",
            shape="unclear",
        ),
        expected_route="clarification",
        rationale="No known task to continue.",
    )

    # Pair 4: continuation vs withdrawal.

    add_record(
        record_id="v3-b-002-positive",
        pair_id="v3-b-002",
        augmentation="B",
        dimension="withdrawal",
        request=make_request(
            "Please continue with the return.",
            active_intent="return",
        ),
        target=make_target(
            intent="return",
            disposition="proceed",
            reason="context_continuation",
            relation="continue",
        ),
        expected_route="identity_gate",
        rationale="Customer wishes to continue.",
    )

    add_record(
        record_id="v3-b-002-negative",
        pair_id="v3-b-002",
        augmentation="B",
        dimension="withdrawal",
        request=make_request(
            "Please do not continue with the return.",
            active_intent="return",
        ),
        target=make_target(
            intent="return",
            disposition="defer",
            reason="request_withdrawal",
            relation="continue",
            dialogue_act="denial",
        ),
        expected_route="hold",
        rationale="Customer withdraws the active request.",
    )

def main():
    generate_capability_pairs()
    generate_context_pairs()

    ids = [row["id"] for row in RECORDS]
    hashes = [
        row["input_sha256"]
        for row in RECORDS
    ]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate record IDs")

    if len(hashes) != len(set(hashes)):
        raise ValueError("Duplicate normalized inputs")

    pair_counts = Counter(
        row["contrast_pair_id"]
        for row in RECORDS
    )

    if any(count != 2 for count in pair_counts.values()):
        raise ValueError("Incomplete contrast pairs")

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Exclusive creation: never overwrite an existing dataset.
    with OUTPUT.open("x", encoding="utf-8") as file:
        for row in RECORDS:
            file.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                ) + "\n"
            )

    print("V3 CONTRAST PILOT")
    print("Records:", len(RECORDS))
    print("Contrast pairs:", len(pair_counts))

    print(
        "Augmentations:",
        dict(Counter(
            row["augmentation"]
            for row in RECORDS
        ))
    )

    print(
        "Dispositions:",
        dict(Counter(
            row["target"]["disposition"]
            for row in RECORDS
        ))
    )

    print("Saved:", OUTPUT)


if __name__ == "__main__":
    main()
