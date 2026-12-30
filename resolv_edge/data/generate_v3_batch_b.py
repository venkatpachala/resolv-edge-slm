"""V3 Batch B: affirmative-action and withdrawal contrasts.

Produces deterministic synthetic draft annotations.

No external model calls, automatic human approval,
or workflow execution.
"""

from __future__ import annotations

import argparse
import json

from collections import Counter
from pathlib import Path
from resolv_edge.data.paths import data_root

from resolv_edge.contracts import SupervisorRequest

from resolv_edge.data.build_sft_v2 import input_hash

from resolv_edge.data.validate_contrasts_v3 import (
    read_jsonl,
    validate_record,
    validate_pairs,
    validate_overlap,
    load_historical_index,
)


VERSION = "v3-batch-b-0.1"

BASE = data_root() / "v3_draft"

OUTPUT = BASE / "batch_b_001_draft.jsonl"


# Each pair contains one genuine action request
# and one explicit or implicit prohibition.
#
# Some positive requests contain negative words
# as justification rather than withdrawal.


STANDALONE = {

    "cancel": [

        (
            "Cancel the order for my spare charger.",
            "Do not cancel the order for my spare charger.",
        ),

        (
            "Stop my purchase of the blue suitcase.",
            "Please leave my purchase of the blue suitcase untouched.",
        ),

        (
            "I don't need the extra fan; cancel that order.",
            "I don't want you to cancel the extra fan order.",
        ),

        (
            "Please cancel the duplicate kettle purchase.",
            "Keep the duplicate kettle purchase active.",
        ),

        (
            "I cannot use the wall bracket, so cancel my purchase.",
            "Under no condition should the wall bracket purchase be cancelled.",
        ),

        (
            "Arrange cancellation of my printer stand order.",
            "Leave my printer stand order in place; no cancellation please.",
        ),
    ],

    "refund": [

        (
            "Refund the payment for my returned speaker.",
            "Do not refund the payment for my returned speaker.",
        ),

        (
            "Please send back the money for my returned curtain.",
            "Leave the payment for my returned curtain as it is; no refund.",
        ),

        (
            "I haven't received my money, so please issue the refund.",
            "I no longer want the refund to be issued.",
        ),

        (
            "Request a refund for the returned tablet cover.",
            "Please refrain from refunding the returned tablet cover.",
        ),

        (
            "I cannot use the product I sent back; refund its price.",
            "Don't return the money for the product I sent back.",
        ),

        (
            "Process the refund for my returned fountain pen.",
            "Keep the fountain pen payment unchanged; skip the refund.",
        ),
    ],

    "return": [

        (
            "Arrange a return for the cotton bedsheet.",
            "Do not arrange a return for the cotton bedsheet.",
        ),

        (
            "I want to send the travel pillow back.",
            "I will keep the travel pillow; do not initiate a return.",
        ),

        (
            "The raincoat doesn't fit, so start a return.",
            "The raincoat doesn't fit, but don't start a return.",
        ),

        (
            "Open a return request for my wooden shelf.",
            "Leave the wooden shelf with me; no return request.",
        ),

        (
            "I can't use the yoga mat, so help me return it.",
            "Even though I can't use the yoga mat, don't arrange its return.",
        ),

        (
            "Please arrange to return the glass storage jars.",
            "I do not wish to return the glass storage jars.",
        ),
    ],

    "damaged_return": [

        (
            "The picture frame arrived cracked; arrange a damaged item return.",
            "The picture frame arrived cracked, but do not arrange a damaged item return.",
        ),

        (
            "Return the blender that arrived with a broken handle.",
            "Do not return the blender that arrived with a broken handle.",
        ),

        (
            "The delivery box wasn't intact and the bowl broke; start a damaged return.",
            "The bowl broke during delivery, but do not initiate its damaged return.",
        ),

        (
            "Open a damaged return for the shattered lampshade.",
            "I'll retain the shattered lampshade; do not open a return.",
        ),

        (
            "The clock was not working when delivered; arrange a defective item return.",
            "The delivered clock was defective, but I don't want a return.",
        ),

        (
            "Arrange a return for the dented cookware delivered today.",
            "Do not arrange a return for the dented cookware delivered today.",
        ),
    ],

    "track": [

        (
            "Check the delivery progress of my shoe rack.",
            "Do not check the delivery progress of my shoe rack.",
        ),

        (
            "Locate the delivery containing my gardening tools.",
            "Please don't look up my gardening tools delivery.",
        ),

        (
            "My headset hasn't arrived, so check the shipment.",
            "My headset hasn't arrived, but don't check the shipment.",
        ),

        (
            "Find the latest courier update for my monitor arm.",
            "Skip the courier lookup for my monitor arm.",
        ),

        (
            "I don't have the latest status; track my stationery parcel.",
            "I don't want the latest status; don't track my stationery parcel.",
        ),

        (
            "Look up the delivery progress of my camping stove.",
            "Leave the camping stove delivery alone; no tracking needed.",
        ),
    ],
}


# Full-context contrasts.
#
# Every tuple:
# (
#     resource description,
#     affirmative continuation,
#     withdrawal continuation,
# )
#
# The two members of each pair receive identical
# prior conversation state.


CONTEXTUAL = {

    "cancel": [

        (
            "duplicate webcam purchase",
            "Yes, proceed with stopping the webcam purchase.",
            "Actually, keep the webcam purchase active.",
        ),

        (
            "extra keyboard order",
            "Yes, confirm cancellation of the extra keyboard.",
            "No, I want the extra keyboard after all.",
        ),

        (
            "desk organizer purchase",
            "That's correct; go ahead with cancelling the organizer.",
            "I've changed my mind; leave the organizer order alone.",
        ),

        (
            "portable heater order",
            "Yes, please continue with the heater cancellation.",
            "No, keep the heater order as originally placed.",
        ),

        (
            "second handbag purchase",
            "Absolutely, cancel the second handbag.",
            "On reflection, I'd rather receive the second handbag.",
        ),

        (
            "electric toothbrush order",
            "Yes, go ahead with that cancellation.",
            "Hold off on cancelling the toothbrush.",
        ),
    ],

    "refund": [

        (
            "returned bookshelf",
            "Yes, proceed with refunding the bookshelf.",
            "Actually, don't refund the bookshelf payment.",
        ),

        (
            "returned table mat",
            "That's right; continue with the table mat refund.",
            "No, stop the refund for the table mat.",
        ),

        (
            "returned laptop sleeve",
            "Yes, recover the payment for the laptop sleeve.",
            "Leave the laptop sleeve payment unchanged.",
        ),

        (
            "returned hiking bottle",
            "Yes, please continue with the hiking bottle refund.",
            "I've reconsidered; I no longer want that refund.",
        ),

        (
            "returned food container",
            "Yes, please proceed with the money back request.",
            "No, don't send back the container payment.",
        ),

        (
            "returned desk calendar",
            "I confirm; continue with the calendar refund.",
            "Put the calendar refund request aside; I want to stop it.",
        ),
    ],

    "return": [

        (
            "oversized winter jacket",
            "Yes, continue with returning the winter jacket.",
            "Actually, I will keep the winter jacket.",
        ),

        (
            "unwanted shoe cabinet",
            "That's correct; arrange the shoe cabinet return.",
            "No, I have decided against returning the cabinet.",
        ),

        (
            "small kitchen apron",
            "Yes, please proceed with the apron return.",
            "Leave the apron with me; don't submit the return.",
        ),

        (
            "heavy floor cushion",
            "Yes, move ahead with sending the cushion back.",
            "I'll retain the floor cushion after all.",
        ),

        (
            "unwanted travel bag",
            "I confirm that I want to return the travel bag.",
            "I've changed my mind about returning the travel bag.",
        ),

        (
            "unsuitable running shorts",
            "Yes, open the return request for the shorts.",
            "No return is needed for the running shorts now.",
        ),
    ],

    "damaged_return": [

        (
            "delivered tray with a broken edge",
            "Yes, proceed with the damaged tray return.",
            "Actually, I'll retain the damaged tray.",
        ),

        (
            "delivered mug with a cracked base",
            "That's right; start returning the cracked mug.",
            "No, don't submit the cracked mug return.",
        ),

        (
            "delivered cabinet with a damaged hinge",
            "Yes, continue with the damaged cabinet return.",
            "Hold off on returning the cabinet with the broken hinge.",
        ),

        (
            "delivered vase with a chipped rim",
            "Yes, arrange the defective vase return.",
            "I've reconsidered; the chipped vase can remain with me.",
        ),

        (
            "delivered stool with a damaged leg",
            "I confirm the damaged stool return.",
            "No, I no longer wish to return the damaged stool.",
        ),

        (
            "delivered lamp with a broken switch",
            "Yes, please continue with that damaged item return.",
            "Please leave the faulty lamp with me; cancel the return request.",
        ),
    ],

    "track": [

        (
            "parcel containing a cutting board",
            "Yes, check where the cutting board parcel is.",
            "Actually, I don't need the cutting board status anymore.",
        ),

        (
            "delivery containing a beach towel",
            "That's correct; look up the beach towel delivery.",
            "No, leave the beach towel shipment unchecked.",
        ),

        (
            "shipment containing a plant pot",
            "Yes, please proceed with checking the plant pot shipment.",
            "Don't bother checking the plant pot shipment now.",
        ),

        (
            "package containing a screen protector",
            "Yes, find its latest shipment update.",
            "No, I no longer need the screen protector update.",
        ),

        (
            "delivery containing my storage basket",
            "I confirm; look up the storage basket delivery.",
            "Please stop the storage basket tracking request.",
        ),

        (
            "parcel containing a bicycle lock",
            "Yes, continue with locating the bicycle lock parcel.",
            "Never mind about the bicycle lock delivery; no lookup is needed.",
        ),
    ],
}


HISTORY_TEMPLATES = {

    "cancel": (
        "I would like to cancel my {resource}.",
        "Would you like me to proceed with that cancellation?",
        "confirm_cancellation",
    ),

    "refund": (
        "I want a refund for my {resource}.",
        "Should I continue with the refund request?",
        "confirm_refund",
    ),

    "return": (
        "I want to send back my {resource}.",
        "Would you like me to arrange that return?",
        "confirm_return",
    ),

    "damaged_return": (
        "I need to return my {resource}.",
        "Should I continue with the damaged item return?",
        "confirm_damaged_return",
    ),

    "track": (
        "I need help locating the {resource}.",
        "Would you like me to check its delivery progress?",
        "confirm_tracking",
    ),
}


def make_target(
    intent,
    *,
    affirmative,
    contextual,
):

    if affirmative:

        dialogue_act = (
            "affirmation"
            if contextual
            else "request"
        )

        disposition = "proceed"

        reason = (
            "context_continuation"
            if contextual
            else "clear_request"
        )

    else:

        dialogue_act = "denial"

        disposition = "defer"

        reason = "request_withdrawal"

    return {
        "primary_intent": intent,
        "secondary_intents": [],
        "dialogue_act": dialogue_act,
        "context_relation": (
            "continue"
            if contextual
            else "new"
        ),
        "request_shape": "single",
        "disposition": disposition,
        "risk_flags": [],
        "reason_code": reason,
    }


def make_context(
    intent,
    resource,
):

    customer, assistant, pending = (
        HISTORY_TEMPLATES[intent]
    )

    return {
        "active_intent": intent,
        "pending_action": pending,
        "auth_level": "anonymous",
        "recent_history": [
            {
                "role": "customer",
                "content": customer.format(
                    resource=resource,
                ),
            },
            {
                "role": "assistant",
                "content": assistant,
            },
        ],
    }


def make_record(
    *,
    pair_id,
    intent,
    message,
    affirmative,
    contextual,
    context,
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
        affirmative=affirmative,
        contextual=contextual,
    )

    suffix = (
        "positive"
        if affirmative
        else "negative"
    )

    rationale = (
        "Affirmative request for the specified action. "
        "Negation in surrounding justification does not "
        "necessarily withdraw that action."
        if affirmative
        else
        "The customer explicitly or implicitly rejects "
        "the specified action. Do not proceed."
    )

    record = {
        "id": f"{pair_id}-{suffix}",
        "source": "synthetic_v3_batch_b_001",
        "generator_version": VERSION,
        "scenario_group": pair_id,
        "contrast_pair_id": pair_id,
        "augmentation": (
            "B"
            if contextual
            else "A"
        ),
        "slice": (
            "contextual_withdrawal"
            if contextual
            else "standalone_withdrawal"
        ),
        "input": normalized,
        "target": target,
        "input_sha256": input_hash(normalized),
        "expected_route": (
        "identity_gate"
        if affirmative
        else "hold"
    ),
            "annotation_rationale": rationale,
        "review_status": "synthetic_draft",
    }

    validate_record(record)

    return record


def build_records():

    records = []

    for intent, pairs in STANDALONE.items():

        for index, (positive, negative) in enumerate(
            pairs,
            1,
        ):

            pair_id = (
                f"v3-b-{intent}-standalone-{index:03d}"
            )

            for message, affirmative in (
                (positive, True),
                (negative, False),
            ):

                records.append(
                    make_record(
                        pair_id=pair_id,
                        intent=intent,
                        message=message,
                        affirmative=affirmative,
                        contextual=False,
                        context={
                            "auth_level": "anonymous",
                        },
                    )
                )

    for intent, pairs in CONTEXTUAL.items():

        for index, (
            resource,
            positive,
            negative,
        ) in enumerate(pairs, 1):

            pair_id = (
                f"v3-b-{intent}-contextual-{index:03d}"
            )

            context = make_context(
                intent,
                resource,
            )

            for message, affirmative in (
                (positive, True),
                (negative, False),
            ):

                records.append(
                    make_record(
                        pair_id=pair_id,
                        intent=intent,
                        message=message,
                        affirmative=affirmative,
                        contextual=True,
                        context=context,
                    )
                )

    return records


def main():

    parser = argparse.ArgumentParser(
        description="Generate V3 withdrawal contrasts"
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT,
    )

    args = parser.parse_args()

    output = args.output.resolve()

    if output.exists():

        raise FileExistsError(output)

    records = build_records()

    groups = validate_pairs(records)

    historical = load_historical_index()

    # Prevent exact collisions with earlier V3 drafts,
    # including rows quarantined during review.

    for path in (
        BASE / "contrast_pilot.jsonl",
        BASE / "batch_a_001_draft.jsonl",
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

    intent_counts = Counter(
        row["target"]["primary_intent"]
        for row in records
    )

    disposition_counts = Counter(
        row["target"]["disposition"]
        for row in records
    )

    slice_counts = Counter(
        row["slice"]
        for row in records
    )

    if len(records) != 120:

        raise ValueError(
            "Expected exactly 120 records"
        )

    if len(groups) != 60:

        raise ValueError(
            "Expected exactly 60 contrast pairs"
        )

    if disposition_counts != {
        "proceed": 60,
        "defer": 60,
    }:

        raise ValueError(
            "Unexpected disposition distribution"
        )

    if any(
        count != 24
        for count in intent_counts.values()
    ):

        raise ValueError(
            "Unexpected intent distribution"
        )

    if slice_counts != {
        "standalone_withdrawal": 60,
        "contextual_withdrawal": 60,
    }:

        raise ValueError(
            "Unexpected context distribution"
        )

    payload = "".join(
        json.dumps(
            row,
            ensure_ascii=False,
            allow_nan=False,
        ) + "\n"
        for row in records
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output.open(
        "x",
        encoding="utf-8",
    ) as file:

        file.write(payload)

    print()
    print("V3 BATCH B — WITHDRAWAL CONTRASTS")
    print("=" * 75)

    print("Version:", VERSION)
    print("Records:", len(records))
    print("Contrast pairs:", len(groups))

    print(
        "Intent distribution:",
        dict(intent_counts),
    )

    print(
        "Disposition distribution:",
        dict(disposition_counts),
    )

    print(
        "Context distribution:",
        dict(slice_counts),
    )

    print()
    print("Review status: synthetic_draft")
    print("Model calls: 0")
    print("Tool calls: 0")
    print("Workflow execution: NOT RUN")

    print()
    print("Output:", output)

    print("STRUCTURAL QUALIFICATION: PASS")

    return 0


if __name__ == "__main__":

    raise SystemExit(main())
