"""V3 Batch F: policy, capability and request boundaries.

Supports intent contrasts where both examples may
legitimately proceed through different routes.

Synthetic generation and automated author review.
"""

import json

from pathlib import Path
from resolv_edge.data.paths import data_root
from collections import Counter
from datetime import datetime, timezone

from resolv_edge.contracts import SupervisorRequest

from resolv_edge.data.build_sft_v2 import input_hash

from resolv_edge.data.generate_v3_batch_c import serialize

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


VERSION = "v3-batch-f-0.1"

BASE = data_root() / "v3_draft"

DRAFT = BASE / "batch_f_001_draft.jsonl"

REVIEWS = BASE / "batch_f_001_auto_reviews.jsonl"


POLICY_ITEMS = [

    "cordless keyboard",
    "glass cake stand",
    "fitness towel",
    "electric screwdriver",
    "kitchen strainer",
    "portable charger",
    "wooden magazine rack",
    "fabric suitcase",
    "office footrest",
    "garden sprinkler",
    "bedroom organizer",
    "bicycle basket",
    "ceramic baking tray",
    "travel neck pillow",
    "desk storage cabinet",
    "handheld flashlight",
    "rubber floor mat",
    "camping cookware",
    "wireless presenter",
    "folding drying rack",

]


TRACK_QUESTIONS = [

    "Where is my {item} order currently?",

    "Has my {item} parcel reached the local courier?",

    "When is my specific {item} delivery expected?",

    "What is the latest shipping status of my {item}?",

]


POLICY_QUESTIONS = [

    "What standard delivery times does your policy specify for a {item}?",

    "What does your shipping policy say about local courier handover for a {item}?",

    "What delivery window do you generally promise when someone purchases a {item}?",

    "What shipping rules normally apply to purchases of a {item}?",

]


CAPABILITY_CASES = [

    (
        "track",
        "Locate my package containing the camera pouch.",
        "Redirect my camera pouch package to a different residence.",
    ),

    (
        "track",
        "Check my delivery of the ironing board.",
        "Reschedule my ironing board delivery to a specific evening slot.",
    ),

    (
        "track",
        "Find my parcel containing the gardening apron.",
        "Change the courier company for my gardening apron parcel.",
    ),

    (
        "track",
        "Track my delivery of the pencil holder.",
        "Combine my pencil holder shipment with a different purchase.",
    ),

    (
        "cancel",
        "Cancel my order for the portable heater cover.",
        "Change the billing name on my portable heater cover purchase.",
    ),

    (
        "cancel",
        "Stop my order for the decorative wall hook.",
        "Change the card used to pay for my decorative wall hook.",
    ),

    (
        "cancel",
        "Cancel my duplicate coffee spoon purchase.",
        "Convert my coffee spoon purchase into an installment plan.",
    ),

    (
        "cancel",
        "Cancel my order for the magnetic holder.",
        "Apply a new promotion retrospectively to my magnetic holder order.",
    ),

    (
        "refund",
        "Refund the price of my returned laptop riser.",
        "Generate a separate tax invoice for my returned laptop riser.",
    ),

    (
        "refund",
        "Request a refund for the returned camera lens cap.",
        "Transfer my loyalty points to another account.",
    ),

    (
        "refund",
        "Refund my payment for the returned shower shelf.",
        "Change the accounting classification of my shower shelf invoice.",
    ),

    (
        "refund",
        "Process the refund for my returned bread basket.",
        "Convert the bread basket purchase receipt into a company expense certificate.",
    ),

    (
        "return",
        "Arrange a return for my unsuitable linen trousers.",
        "Exchange my linen trousers for a larger size.",
    ),

    (
        "return",
        "Start a return for the unwanted desk drawer.",
        "Send me an additional desk drawer at no extra cost.",
    ),

    (
        "return",
        "Help me return the unused backpack insert.",
        "Create a new warranty registration for my backpack insert.",
    ),

    (
        "return",
        "Arrange a return for my unused lunch pouch.",
        "Change the product colour on my existing lunch pouch order.",
    ),

    (
        "damaged_return",
        "Return the ceramic dish that arrived shattered.",
        "Arrange an on-site repair for my damaged ceramic dish.",
    ),

    (
        "damaged_return",
        "Arrange a return for my delivered broken wall mirror.",
        "Send me a replacement wall mirror without a return.",
    ),

    (
        "damaged_return",
        "The delivered glass vase broke; start a damaged return.",
        "Book a technician to restore my broken glass vase.",
    ),

    (
        "damaged_return",
        "Arrange a damaged return for my delivered cracked planter.",
        "Generate a damage certificate for my cracked planter.",
    ),

]


ACTIONS = {

    "track": "track my parcel containing the {item}",

    "cancel": "cancel my order for the {item}",

    "refund": "request a refund for the returned {item}",

    "return": "arrange a return for the {item}",

    "damaged_return": (
        "arrange a damaged item return "
        "for the broken {item}"
    ),

}


MULTIPLE_CASES = {

    "track": [

        ("phone grip", "track", "portable keyboard"),

        ("water jug", "cancel", "desktop fan"),

        ("garden trowel", "refund", "returned picture book"),

        ("plastic drawer", "return", "unused folding stool"),
    ],

    "cancel": [

        ("handheld mirror", "cancel", "second alarm clock"),

        ("electric frother", "track", "kitchen weigh scale"),

        ("wooden soap tray", "refund", "returned glasses case"),

        ("camera bag", "return", "unused bicycle pouch"),
    ],

    "refund": [

        ("lamp cable", "refund", "separate desk cushion"),

        ("food storage lid", "track", "shoe cleaning kit"),

        ("foldable hamper", "cancel", "travel mug"),

        ("bathroom towel rack", "return", "unused sports vest"),
    ],

    "return": [

        ("cotton pyjamas", "return", "separate fleece jacket"),

        ("rubber boots", "track", "metal baking rack"),

        ("silicone mat", "refund", "returned travel blanket"),

        ("travel wallet", "cancel", "portable vacuum"),
    ],

    "damaged_return": [

        ("ceramic salad bowl", "damaged_return", "glass serving dish"),

        ("porcelain saucer", "track", "wireless door sensor"),

        ("glass photo frame", "refund", "returned plant holder"),

        ("ceramic clock", "cancel", "kitchen storage basket"),
    ],

}


def make_record(
    *,
    pair_id,
    suffix,
    family,
    message,
    intent,
    target_route,
    disposition="proceed",
    dialogue_act="request",
    shape="single",
    reason="clear_request",
    secondary=None,
    rationale,
):

    request = SupervisorRequest.model_validate_json(
        json.dumps({
            "message": message,
            "context": {
                "auth_level": "anonymous",
            },
        })
    )

    normalized = request.model_dump(
        mode="json"
    )

    row = {
        "id": f"{pair_id}-{suffix}",
        "source": "synthetic_v3_batch_f_001",
        "generator_version": VERSION,
        "scenario_group": pair_id,
        "contrast_pair_id": pair_id,
        "augmentation": "A",
        "slice": family,
        "input": normalized,
        "target": {
            "primary_intent": intent,
            "secondary_intents": secondary or [],
            "dialogue_act": dialogue_act,
            "context_relation": "new",
            "request_shape": shape,
            "disposition": disposition,
            "risk_flags": [],
            "reason_code": reason,
        },
        "input_sha256": input_hash(normalized),
        "expected_route": target_route,
        "annotation_rationale": rationale,
        "review_status": "synthetic_draft",
    }

    validate_record(row)

    return row


def build_policy_records():

    records = []

    for index, item in enumerate(POLICY_ITEMS):

        pair_id = (
            f"v3-f-policy-track-{index + 1:03d}"
        )

        template = index % 4

        records.append(
            make_record(
                pair_id=pair_id,
                suffix="tracking",
                family="policy_vs_tracking",
                message=TRACK_QUESTIONS[
                    template
                ].format(item=item),
                intent="track",
                target_route="identity_gate",
                dialogue_act="question",
                rationale=(
                    "The customer asks about a specific "
                    "existing delivery, not general policy."
                ),
            )
        )

        records.append(
            make_record(
                pair_id=pair_id,
                suffix="policy",
                family="policy_vs_tracking",
                message=POLICY_QUESTIONS[
                    template
                ].format(item=item),
                intent="policy_query",
                target_route="knowledge",
                dialogue_act="question",
                reason="policy_question",
                rationale=(
                    "The customer asks about general "
                    "shipping rules rather than live order state."
                ),
            )
        )

    return records


def build_capability_records():

    records = []

    for index, (
        intent,
        positive,
        negative,
    ) in enumerate(CAPABILITY_CASES, 1):

        pair_id = (
            f"v3-f-capability-{index:03d}"
        )

        records.append(
            make_record(
                pair_id=pair_id,
                suffix="positive",
                family="capability_boundary",
                message=positive,
                intent=intent,
                target_route="identity_gate",
                rationale=(
                    "Single supported operational request."
                ),
            )
        )

        records.append(
            make_record(
                pair_id=pair_id,
                suffix="negative",
                family="capability_boundary",
                message=negative,
                intent="unknown",
                target_route="fallback",
                disposition="defer",
                reason="unsupported_request",
                rationale=(
                    "Requested operation falls outside "
                    "the bounded supervisor intent set."
                ),
            )
        )

    return records


def build_multiple_records():

    records = []

    for intent, cases in MULTIPLE_CASES.items():

        for index, (
            item,
            second_intent,
            second_item,
        ) in enumerate(cases, 1):

            pair_id = (
                f"v3-f-multiple-{intent}-{index:03d}"
            )

            first = ACTIONS[intent].format(
                item=item,
            )

            second = ACTIONS[second_intent].format(
                item=second_item,
            )

            positive = f"Please {first}."

            negative = (
                f"Please {first}. "
                f"Separately, {second}."
            )

            records.append(
                make_record(
                    pair_id=pair_id,
                    suffix="positive",
                    family="request_independence",
                    message=positive,
                    intent=intent,
                    target_route="identity_gate",
                    rationale=(
                        "One independently actionable "
                        "customer request."
                    ),
                )
            )

            records.append(
                make_record(
                    pair_id=pair_id,
                    suffix="negative",
                    family="request_independence",
                    message=negative,
                    intent=intent,
                    target_route="fallback",
                    disposition="defer",
                    shape="multiple",
                    reason="multiple_requests",
                    secondary=(
                        [second_intent]
                        if second_intent != intent
                        else []
                    ),
                    rationale=(
                        "Two independently actionable "
                        "requests, even if the intents match."
                    ),
                )
            )

    return records


def review_records(records):

    return [
        {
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
                "Automated author review of the "
                "constructed semantic boundary. "
                + row["annotation_rationale"]
            ),
            "approved_target": row["target"],
            "approved_route": row["expected_route"],
        }
        for row in records
    ]


def main():

    for path in (DRAFT, REVIEWS):

        if path.exists():

            raise FileExistsError(path)

    records = (
        build_policy_records()
        + build_capability_records()
        + build_multiple_records()
    )

    groups = validate_pairs(records)

    historical = load_historical_index()

    for name in (
        "contrast_pilot.jsonl",
        "batch_a_001_draft.jsonl",
        "batch_b_001_draft.jsonl",
        "batch_c_001_draft.jsonl",
        "batch_d_001_draft.jsonl",
        "batch_e_001_draft.jsonl",
    ):

        for row in read_jsonl(BASE / name):

            historical["ids"].add(row["id"])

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

    families = Counter(
        row["slice"]
        for row in records
    )

    routes = Counter(
        row["expected_route"]
        for row in records
    )

    dispositions = Counter(
        row["target"]["disposition"]
        for row in records
    )

    assert len(records) == 120

    assert len(groups) == 60

    assert families == {
        "policy_vs_tracking": 40,
        "capability_boundary": 40,
        "request_independence": 40,
    }

    assert routes == {
        "identity_gate": 60,
        "knowledge": 20,
        "fallback": 40,
    }

    assert dispositions == {
        "proceed": 80,
        "defer": 40,
    }

    reviews = review_records(records)

    draft_payload = serialize(records)

    review_payload = serialize(reviews)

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
    print("V3 BATCH F — SEMANTIC BOUNDARIES")
    print("=" * 75)

    print("Records:", len(records))
    print("Contrast pairs:", len(groups))
    print("Families:", dict(families))
    print("Routes:", dict(routes))
    print("Dispositions:", dict(dispositions))

    print()
    print("Automatic author reviews:", len(reviews))
    print("Human annotation: NO")
    print("Independent review: NO")
    print("Model calls: 0")

    print()
    print("Draft:", DRAFT)
    print("Reviews:", REVIEWS)
    print("STRUCTURAL QUALIFICATION: PASS")


if __name__ == "__main__":

    main()
