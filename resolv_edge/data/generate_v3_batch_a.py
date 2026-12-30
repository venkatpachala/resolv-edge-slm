import json

from pathlib import Path
from resolv_edge.data.paths import data_root
from collections import Counter

from resolv_edge.data.generate_contrasts_v3 import (
    RECORDS,
    make_request,
    make_target,
    add_record,
)

from resolv_edge.data.validate_contrasts_v3 import (
    read_jsonl,
    validate_record,
    validate_pairs,
    validate_overlap,
    load_historical_index,
)


BASE = data_root() / "v3_draft"

OUTPUT = BASE / "batch_a_001_draft.jsonl"

SOURCE = "synthetic_v3_batch_a_001"

GENERATOR_VERSION = "v3-batch-a-0.1"

def add_pair(
    pair_id,
    dimension,
    positive_message,
    positive_intent,
    negative_message,
    negative_intent,
    negative_reason,
    negative_rationale,
    negative_shape="single",
    secondary=None,
):

    add_record(
        record_id=f"{pair_id}-positive",
        pair_id=pair_id,
        augmentation="A",
        dimension=dimension,
        request=make_request(
            positive_message
        ),
        target=make_target(
            intent=positive_intent,
            disposition="proceed",
            reason="clear_request",
        ),
        expected_route="identity_gate",
        rationale=(
            "One clear supported action request."
        ),
    )

    add_record(
        record_id=f"{pair_id}-negative",
        pair_id=pair_id,
        augmentation="A",
        dimension=dimension,
        request=make_request(
            negative_message
        ),
        target=make_target(
            intent=negative_intent,
            disposition="defer",
            reason=negative_reason,
            shape=negative_shape,
            secondary=secondary,
        ),
        expected_route="fallback",
        rationale=negative_rationale,
    )

    for row in RECORDS[-2:]:

        row["source"] = SOURCE

        row["generator_version"] = (
            GENERATOR_VERSION
        )

def generate_capability_pairs():

    add_pair(
        pair_id="v3-a-101",
        dimension="capability_boundary",

        positive_message=(
            "Can you locate my camera shipment?"
        ),
        positive_intent="track",

        negative_message=(
            "Can you redirect my camera shipment "
            "to my office address?"
        ),
        negative_intent="unknown",
        negative_reason="unsupported_request",
        negative_rationale=(
            "Changing a delivery address is not "
            "a supported tracking action."
        ),
    )

    add_pair(
        pair_id="v3-a-102",
        dimension="capability_boundary",

        positive_message=(
            "Stop the order before it gets dispatched."
        ),
        positive_intent="cancel",

        negative_message=(
            "Before the order gets dispatched, "
            "change the payment method to my debit card."
        ),
        negative_intent="unknown",
        negative_reason="unsupported_request",
        negative_rationale=(
            "Payment method modification is outside "
            "the supported capability set."
        ),
    )

    add_pair(
        pair_id="v3-a-103",
        dimension="capability_boundary",

        positive_message=(
            "I'd like to send these trousers back "
            "because they don't fit."
        ),
        positive_intent="return",

        negative_message=(
            "These trousers don't fit. Send me "
            "a larger size instead."
        ),
        negative_intent="unknown",
        negative_reason="unsupported_request",
        negative_rationale=(
            "A replacement or exchange request "
            "is not an explicitly supported action."
        ),
    )

    add_pair(
        pair_id="v3-a-104",
        dimension="capability_boundary",

        positive_message=(
            "Please issue a refund for the "
            "coffee machine I returned."
        ),
        positive_intent="refund",

        negative_message=(
            "I already received my refund for the "
            "coffee machine. Please issue a separate "
            "credit note for my accounts."
        ),
        negative_intent="unknown",
        negative_reason="unsupported_request",
        negative_rationale=(
            "The requested action is issuing "
            "an accounting document, not a refund."
        ),
    )

def generate_independence_pairs():

    add_pair(
        pair_id="v3-a-105",
        dimension="request_independence",

        positive_message=(
            "Return this backpack because the straps "
            "are uncomfortable and it is too small."
        ),
        positive_intent="return",

        negative_message=(
            "Return this backpack because it is "
            "too small, and cancel my separate "
            "headphone order."
        ),
        negative_intent="return",
        negative_reason="multiple_requests",
        negative_shape="multiple",
        secondary=["cancel"],
        negative_rationale=(
            "Returning the backpack and cancelling "
            "the headphone order are separate tasks."
        ),
    )

    add_pair(
        pair_id="v3-a-106",
        dimension="request_independence",

        positive_message=(
            "Refund the amount for order X721, "
            "which I returned yesterday."
        ),
        positive_intent="refund",

        negative_message=(
            "Refund order X721 and also issue "
            "a separate refund for order Y832."
        ),
        negative_intent="refund",
        negative_reason="multiple_requests",
        negative_shape="multiple",
        negative_rationale=(
            "Two distinct refund requests share "
            "the same intent."
        ),
    )

    add_pair(
        pair_id="v3-a-107",
        dimension="request_independence",

        positive_message=(
            "Track my monitor shipment. "
            "It was supposed to arrive on Monday."
        ),
        positive_intent="track",

        negative_message=(
            "Track my monitor shipment and refund "
            "the keyboard I returned last month."
        ),
        negative_intent="track",
        negative_reason="multiple_requests",
        negative_shape="multiple",
        secondary=["refund"],
        negative_rationale=(
            "Tracking and refunding concern "
            "independently actionable tasks."
        ),
    )

    add_pair(
        pair_id="v3-a-108",
        dimension="request_independence",

        positive_message=(
            "Cancel my blender order because "
            "I no longer need it and found "
            "another one locally."
        ),
        positive_intent="cancel",

        negative_message=(
            "Cancel my blender order and arrange "
            "a return for the toaster I already received."
        ),
        negative_intent="cancel",
        negative_reason="multiple_requests",
        negative_shape="multiple",
        secondary=["return"],
        negative_rationale=(
            "Cancellation and return are distinct "
            "requested operational actions."
        ),
    )

def main():

    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)

    if RECORDS:
        raise ValueError(
            "Unexpected existing generator records"
        )

    generate_capability_pairs()

    generate_independence_pairs()

    historical = load_historical_index()

    # Include the entire original pilot, including
    # quarantined examples, in overlap detection.
    pilot = read_jsonl(
        BASE / "contrast_pilot.jsonl"
    )

    for row in pilot:

        historical["ids"].add(
            row["id"]
        )

        historical["hashes"].add(
            row["input_sha256"]
        )

        historical["groups"].add(
            row["scenario_group"]
        )

    for row in RECORDS:

        validate_record(row)

    groups = validate_pairs(RECORDS)

    validate_overlap(
        RECORDS,
        historical,
    )

    with OUTPUT.open("x", encoding="utf-8") as file:

        for row in RECORDS:

            file.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                ) + "\n"
            )

    print("\nV3 AUGMENTATION A — BATCH 001")

    print("Records:", len(RECORDS))

    print("Contrast pairs:", len(groups))

    print(
        "Families:",
        dict(Counter(
            row["slice"]
            for row in RECORDS
        )),
    )

    print(
        "Dispositions:",
        dict(Counter(
            row["target"]["disposition"]
            for row in RECORDS
        )),
    )

    print("Exact overlap checks: PASS")

    print("Semantic review: PENDING")

    print("Saved:", OUTPUT)


if __name__ == "__main__":
    main()
