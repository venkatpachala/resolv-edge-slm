"""V3 Batch D: explicit intent switch vs withdrawal.

Each contrast pair shares the same active conversation.
The customer either withdraws the existing request or
withdraws it and explicitly requests a different action.

Synthetic generation and automated author review.
"""

import json

from pathlib import Path
from resolv_edge.data.paths import data_root
from collections import Counter
from datetime import datetime, timezone

from resolv_edge.contracts import SupervisorRequest

from resolv_edge.data.build_sft_v2 import input_hash

from resolv_edge.data.generate_v3_batch_c import (
    make_context,
    serialize,
)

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


VERSION = "v3-batch-d-0.1"

BASE = data_root() / "v3_draft"

DRAFT = BASE / "batch_d_001_draft.jsonl"

REVIEWS = BASE / "batch_d_001_auto_reviews.jsonl"


ACTION_NAMES = {
    "cancel": "cancellation",
    "refund": "refund",
    "return": "return",
    "damaged_return": "damaged item return",
    "track": "tracking",
}


NEW_REQUESTS = {
    "cancel": "cancel my order for the {item}",
    "refund": "request a refund for the returned {item}",
    "return": "arrange a return for the {item}",
    "damaged_return": (
        "arrange a damaged item return "
        "for the cracked {item}"
    ),
    "track": "check the delivery status of the {item}",
}


# Each tuple:
# (
#     current resource,
#     replacement intent,
#     replacement resource,
# )
#
# All directed transitions between distinct supported
# action intents are represented.

CASES = {

    "cancel": [

        ("wireless mouse", "track", "travel clock"),

        ("desk lamp shade", "refund", "seat cushion"),

        ("shoe polish kit", "return", "cotton gloves"),

        ("folding ladder", "damaged_return", "glass bowl"),

        ("camera strap", "track", "camping lantern"),

        ("electric grill", "refund", "phone holder"),
    ],

    "refund": [

        ("returned measuring cup", "cancel", "power strip"),

        ("returned fabric belt", "track", "garden rake"),

        ("returned beach umbrella", "return", "winter boots"),

        (
            "returned notebook cover",
            "damaged_return",
            "ceramic teapot",
        ),

        ("returned wall clock", "cancel", "water dispenser"),

        ("returned car mat", "track", "portable speaker"),
    ],

    "return": [

        ("wool cardigan", "refund", "picture hanger"),

        ("travel umbrella", "cancel", "kitchen timer"),

        ("formal trousers", "track", "laptop dock"),

        ("small backpack", "damaged_return", "glass plate"),

        ("sports sandals", "refund", "bath mat"),

        ("leather wallet", "cancel", "digital scale"),
    ],

    "damaged_return": [

        ("ceramic mixing bowl", "refund", "floor cushion"),

        ("glass bottle", "track", "printer cable"),

        ("porcelain cup", "cancel", "desk fan"),

        ("decorative vase", "return", "linen curtains"),

        ("pottery jar", "refund", "travel cushion"),

        ("glass candle holder", "track", "bookcase"),
    ],

    "track": [

        ("car cleaning kit", "cancel", "table lamp"),

        ("wooden coat rack", "refund", "garden shears"),

        ("desk drawer insert", "return", "wool sweater"),

        ("camping blanket", "damaged_return", "ceramic bowl"),

        ("wireless headset", "cancel", "USB hub"),

        ("pack of notebooks", "return", "travel coat"),
    ],
}


# Shared clauses across each pair make the distinction
# depend on the presence of an explicit replacement
# action rather than on withdrawal vocabulary alone.

WITHDRAWALS = [

    "Set aside the {action} request.",

    "I have reconsidered the {action} request.",

    "Don't carry on with the {action} request.",

    "Put the {action} request on hold.",

    "I no longer want to pursue the {action} request.",

    "Please abandon the earlier {action} request.",

]


SWITCH_SUFFIXES = [

    " Instead, please {new_action}.",

    " What I want now is for you to {new_action}.",

    " Please {new_action} instead.",

    " My new request is to {new_action}.",

    " I'd rather have you {new_action}.",

    " Change the request: {new_action}.",

]


WITHDRAWAL_SUFFIXES = [

    " I don't want anything else done.",

    " Leave that request closed.",

    " No further action is needed.",

    " Please don't proceed with it.",

    " Nothing further is required.",

    " That's all for now.",

]


def make_target(
    old_intent,
    new_intent,
    switch,
):

    return {
        "primary_intent": (
            new_intent
            if switch
            else old_intent
        ),
        "secondary_intents": [],
        "dialogue_act": (
            "correction"
            if switch
            else "denial"
        ),
        "context_relation": (
            "switch"
            if switch
            else "continue"
        ),
        "request_shape": "single",
        "disposition": (
            "proceed"
            if switch
            else "defer"
        ),
        "risk_flags": [],
        "reason_code": (
            "explicit_intent_change"
            if switch
            else "request_withdrawal"
        ),
    }


def make_record(
    *,
    pair_id,
    old_intent,
    new_intent,
    context,
    message,
    switch,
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

    if switch:

        rationale = (
            "The customer explicitly abandons the active "
            "request and introduces one distinct replacement "
            "action. This is an intent switch, not an "
            "independent multiple-request scenario."
        )

    else:

        rationale = (
            "The customer abandons the active request "
            "without requesting a replacement action."
        )

    record = {
        "id": (
            f"{pair_id}-positive"
            if switch
            else f"{pair_id}-negative"
        ),
        "source": "synthetic_v3_batch_d_001",
        "generator_version": VERSION,
        "scenario_group": pair_id,
        "contrast_pair_id": pair_id,
        "augmentation": "B",
        "slice": "intent_switch_vs_withdrawal",
        "input": normalized,
        "target": make_target(
            old_intent,
            new_intent,
            switch,
        ),
        "input_sha256": input_hash(normalized),
        "expected_route": (
            "identity_gate"
            if switch
            else "hold"
        ),
        "annotation_rationale": rationale,
        "review_status": "synthetic_draft",
    }

    validate_record(record)

    return record


def build_records():

    records = []

    for old_intent, cases in CASES.items():

        for index, (
            old_item,
            new_intent,
            new_item,
        ) in enumerate(cases):

            if old_intent == new_intent:

                raise ValueError(
                    "Switch must change intent"
                )

            pair_id = (
                f"v3-d-{old_intent}-{index + 1:03d}"
            )

            context = make_context(
                old_intent,
                old_item,
                "affirmation",
            )

            opening = WITHDRAWALS[index].format(
                action=ACTION_NAMES[old_intent],
            )

            new_action = NEW_REQUESTS[
                new_intent
            ].format(
                item=new_item,
            )

            positive = (
                opening
                + SWITCH_SUFFIXES[index].format(
                    new_action=new_action,
                )
            )

            negative = (
                opening
                + WITHDRAWAL_SUFFIXES[index]
            )

            for message, switch in (
                (positive, True),
                (negative, False),
            ):

                records.append(
                    make_record(
                        pair_id=pair_id,
                        old_intent=old_intent,
                        new_intent=new_intent,
                        context=context,
                        message=message,
                        switch=switch,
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
                "Automated author review of the explicit "
                "switch-versus-withdrawal contrast. "
                + row["annotation_rationale"]
            ),
            "approved_target": row["target"],
            "approved_route": row["expected_route"],
        }
        for row in records
    ]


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
        BASE / "batch_c_001_draft.jsonl",
    ):

        for row in read_jsonl(path):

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

    transitions = Counter()

    for pair_id, rows in groups.items():

        if (
            rows[0]["input"]["context"]
            != rows[1]["input"]["context"]
        ):

            raise ValueError(
                "Pair context mismatch: " + pair_id
            )

        for row in rows:

            if (
                row["target"]["context_relation"]
                == "switch"
            ):

                old_intent = row[
                    "input"
                ]["context"]["active_intent"]

                new_intent = row[
                    "target"
                ]["primary_intent"]

                transitions[
                    (old_intent, new_intent)
                ] += 1

    dispositions = Counter(
        row["target"]["disposition"]
        for row in records
    )

    relations = Counter(
        row["target"]["context_relation"]
        for row in records
    )

    if len(records) != 60:

        raise ValueError(
            "Expected 60 records"
        )

    if len(groups) != 30:

        raise ValueError(
            "Expected 30 pairs"
        )

    if len(transitions) != 20:

        raise ValueError(
            "Incomplete directed intent coverage"
        )

    if dispositions != {
        "proceed": 30,
        "defer": 30,
    }:

        raise ValueError(
            "Unexpected dispositions"
        )

    if relations != {
        "switch": 30,
        "continue": 30,
    }:

        raise ValueError(
            "Unexpected context relations"
        )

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
    print("V3 BATCH D — INTENT SWITCHING")
    print("=" * 75)

    print("Records:", len(records))
    print("Contrast pairs:", len(groups))
    print("Dispositions:", dict(dispositions))
    print("Context relations:", dict(relations))

    print(
        "Unique directed intent transitions:",
        len(transitions),
    )

    for (old, new), count in sorted(
        transitions.items()
    ):

        print(f"{old} -> {new}: {count}")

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
