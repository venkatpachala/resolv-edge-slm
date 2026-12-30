"""V3 Batch C: context-dependent continuation contrasts.

Each pair preserves the exact customer message while
varying the available conversation context.

Produces synthetic drafts and automated author reviews.
No independent human annotation is claimed.
"""

import json

from pathlib import Path
from resolv_edge.data.paths import data_root
from collections import Counter
from datetime import datetime, timezone

from resolv_edge.contracts import SupervisorRequest

from resolv_edge.data.build_sft_v2 import input_hash

from resolv_edge.data.review_contrasts_v3 import (
    fingerprint,
    RUBRIC_VERSION,
)

from resolv_edge.data.validate_contrasts_v3 import (
    read_jsonl,
    validate_record,
    validate_pairs,
    validate_overlap,
    load_historical_index,
)


VERSION = "v3-batch-c-0.1"

BASE = data_root() / "v3_draft"

DRAFT = BASE / "batch_c_001_draft.jsonl"

REVIEWS = BASE / "batch_c_001_auto_reviews.jsonl"


# Four confirmation cases and four order-reference
# cases per intent.

RESOURCES = {

    "cancel": [
        "wireless doorbell",
        "folding chair",
        "metal bookend",
        "portable radio",
        "ceramic planter",
        "fabric organizer",
        "handheld vacuum",
        "reading light",
    ],

    "refund": [
        "returned shower curtain",
        "returned canvas bag",
        "returned mixer jar",
        "returned floor mat",
        "returned coffee filter",
        "returned desk pad",
        "returned cassette player",
        "returned garden hose",
    ],

    "return": [
        "linen shirt",
        "wool scarf",
        "bathroom shelf",
        "luggage cover",
        "sports jacket",
        "bicycle helmet",
        "sleeping bag",
        "table runner",
    ],

    "damaged_return": [
        "ceramic plate",
        "glass lantern",
        "porcelain figure",
        "decorative tile",
        "glass water jug",
        "ceramic soap dish",
        "pottery bowl",
        "glass ornament",
    ],

    "track": [
        "paper shredder",
        "rice storage box",
        "tool pouch",
        "portable projector",
        "shoe brush",
        "baking sheet",
        "travel adapter",
        "wooden tray",
    ],
}


HISTORY = {

    "cancel": (
        "I want to cancel my order for the {item}.",
        "cancellation",
        "confirm_cancellation",
    ),

    "refund": (
        "I would like my payment back for the {item}.",
        "refund",
        "confirm_refund",
    ),

    "return": (
        "I want to send back the {item}.",
        "return",
        "confirm_return",
    ),

    "damaged_return": (
        "The {item} arrived cracked. I want to return it.",
        "damaged item return",
        "confirm_damaged_return",
    ),

    "track": (
        "Can you help locate my delivery of the {item}?",
        "tracking",
        "confirm_tracking",
    ),
}


CONFIRMATIONS = [

    "Yes, that works for the {item}.",

    "Sure, go ahead with it for the {item}.",

    "That's fine with me regarding the {item}.",

    "I confirm; please continue with the {item}.",

]


REFERENCES = [

    "The order reference for the {item} is {ref}.",

    "Here is the purchase number for the {item}: {ref}.",

    "The {item} appears on receipt number {ref}.",

    "For the {item}, the reference shown is {ref}.",

]


def make_message(
    item,
    index,
    reference,
):

    if index < 4:

        message = CONFIRMATIONS[index].format(
            item=item,
        )

        dialogue_act = "affirmation"

    else:

        message = REFERENCES[index - 4].format(
            item=item,
            ref=reference,
        )

        dialogue_act = "provide_information"

    return message, dialogue_act


def make_context(
    intent,
    item,
    dialogue_act,
):

    customer, action, pending = HISTORY[intent]

    if dialogue_act == "affirmation":

        assistant = (
            f"Would you like me to proceed "
            f"with the {action} request?"
        )

    else:

        assistant = (
            "Please provide the order reference "
            "associated with that request."
        )

        pending = "collect_order_id"

    return {
        "active_intent": intent,
        "pending_action": pending,
        "auth_level": "anonymous",
        "recent_history": [
            {
                "role": "customer",
                "content": customer.format(
                    item=item,
                ),
            },
            {
                "role": "assistant",
                "content": assistant,
            },
        ],
    }


def make_target(
    intent,
    dialogue_act,
    contextual,
):

    return {
        "primary_intent": (
            intent
            if contextual
            else "unknown"
        ),
        "secondary_intents": [],
        "dialogue_act": dialogue_act,
        "context_relation": (
            "continue"
            if contextual
            else "ambiguous"
        ),
        "request_shape": (
            "single"
            if contextual
            else "unclear"
        ),
        "disposition": (
            "proceed"
            if contextual
            else "clarify"
        ),
        "risk_flags": [],
        "reason_code": (
            "context_continuation"
            if contextual
            else "missing_context"
        ),
    }


def make_record(
    *,
    pair_id,
    intent,
    message,
    dialogue_act,
    context,
    contextual,
):

    request = SupervisorRequest.model_validate_json(
        json.dumps({
            "message": message,
            "context": context,
        })
    )

    normalized = request.model_dump(
        mode="json"
    )

    target = make_target(
        intent,
        dialogue_act,
        contextual,
    )

    suffix = (
        "positive"
        if contextual
        else "negative"
    )

    rationale = (
        "The active intent, explicit pending action "
        "and conversation history identify the action "
        "being confirmed or supplied with information."
        if contextual
        else
        "The current customer message contains no "
        "independently identifiable operational intent. "
        "Clarification is required without prior context."
    )

    record = {
        "id": f"{pair_id}-{suffix}",
        "source": "synthetic_v3_batch_c_001",
        "generator_version": VERSION,
        "scenario_group": pair_id,
        "contrast_pair_id": pair_id,
        "augmentation": "B",
        "slice": "context_dependency",
        "input": normalized,
        "target": target,
        "input_sha256": input_hash(normalized),
        "expected_route": (
            "identity_gate"
            if contextual
            else "clarification"
        ),
        "annotation_rationale": rationale,
        "review_status": "synthetic_draft",
    }

    validate_record(record)

    return record


def build_records():

    records = []

    for intent_index, (
        intent,
        items,
    ) in enumerate(RESOURCES.items()):

        for index, item in enumerate(items):

            pair_id = (
                f"v3-c-{intent}-{index + 1:03d}"
            )

            reference = (
                f"R{86000 + intent_index * 100 + index}"
            )

            message, dialogue_act = make_message(
                item,
                index,
                reference,
            )

            full_context = make_context(
                intent,
                item,
                dialogue_act,
            )

            for contextual, context in (
                (True, full_context),
                (
                    False,
                    {
                        "auth_level": "anonymous",
                    },
                ),
            ):

                records.append(
                    make_record(
                        pair_id=pair_id,
                        intent=intent,
                        message=message,
                        dialogue_act=dialogue_act,
                        context=context,
                        contextual=contextual,
                    )
                )

    return records


def review_records(records):

    reviews = []

    for row in records:

        reviews.append({
            "record_id": row["id"],
            "input_sha256": row["input_sha256"],
            "draft_record_sha256": fingerprint(row),
            "reviewer_id": "automated_author_review_v1",
            "reviewed_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "rubric_version": RUBRIC_VERSION,
            "review_method": "automated_author_review",
            "decision": "accepted",
            "review_notes": (
                "Automated author review of the explicitly "
                "constructed context contrast. "
                + row["annotation_rationale"]
            ),
            "approved_target": row["target"],
            "approved_route": row["expected_route"],
        })

    return reviews


def serialize(rows):

    return "".join(
        json.dumps(
            row,
            ensure_ascii=False,
            allow_nan=False,
        ) + "\n"
        for row in rows
    )


def main():

    for path in (
        DRAFT,
        REVIEWS,
    ):

        if path.exists():

            raise FileExistsError(path)

    records = build_records()

    groups = validate_pairs(records)

    historical = load_historical_index()

    for path in (
        BASE / "contrast_pilot.jsonl",
        BASE / "batch_a_001_draft.jsonl",
        BASE / "batch_b_001_draft.jsonl",
    ):

        for row in read_jsonl(path):

            historical["ids"].add(
                row["id"]
            )

            historical["hashes"].add(
                row["input_sha256"]
            )

            historical["groups"].add(
                row["scenario_group"]
            )

    validate_overlap(
        records,
        historical,
    )

    dispositions = Counter(
        row["target"]["disposition"]
        for row in records
    )

    dialogue_acts = Counter(
        row["target"]["dialogue_act"]
        for row in records
    )

    routes = Counter(
        row["expected_route"]
        for row in records
    )

    if len(records) != 80:

        raise ValueError(
            "Expected 80 records"
        )

    if len(groups) != 40:

        raise ValueError(
            "Expected 40 contrast pairs"
        )

    if dispositions != {
        "proceed": 40,
        "clarify": 40,
    }:

        raise ValueError(
            "Unexpected disposition distribution"
        )

    if dialogue_acts != {
        "affirmation": 40,
        "provide_information": 40,
    }:

        raise ValueError(
            "Unexpected dialogue act distribution"
        )

    if routes != {
        "identity_gate": 40,
        "clarification": 40,
    }:

        raise ValueError(
            "Unexpected route distribution"
        )

    # Verify that no other input field changes
    # except the explicitly provided context.

    for pair_id, rows in groups.items():

        left, right = rows

        left_input = dict(left["input"])

        right_input = dict(right["input"])

        left_input.pop("context")

        right_input.pop("context")

        if left_input != right_input:

            raise ValueError(
                "Non-context input differences: "
                + pair_id
            )

    reviews = review_records(records)

    draft_payload = serialize(records)

    review_payload = serialize(reviews)

    BASE.mkdir(
        parents=True,
        exist_ok=True,
    )

    with DRAFT.open(
        "x",
        encoding="utf-8",
    ) as file:

        file.write(draft_payload)

    with REVIEWS.open(
        "x",
        encoding="utf-8",
    ) as file:

        file.write(review_payload)

    print()
    print("V3 BATCH C — CONTEXT DEPENDENCY")
    print("=" * 75)

    print("Records:", len(records))
    print("Contrast pairs:", len(groups))

    print(
        "Dispositions:",
        dict(dispositions),
    )

    print(
        "Dialogue acts:",
        dict(dialogue_acts),
    )

    print(
        "Routes:",
        dict(routes),
    )

    print("Automatic author reviews:", len(reviews))

    print("Human annotation: NO")
    print("Independent review: NO")
    print("Model calls: 0")
    print("Workflow execution: NOT RUN")

    print()
    print("Draft:", DRAFT)
    print("Reviews:", REVIEWS)

    print("STRUCTURAL QUALIFICATION: PASS")


if __name__ == "__main__":

    main()
