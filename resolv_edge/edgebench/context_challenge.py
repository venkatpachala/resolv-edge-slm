"""Draft independently authored contextual challenge cases.

These are new synthetic development examples.
They require label review before being frozen for evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re

from collections import Counter
from pathlib import Path

from resolv_edge.contracts import (
    SupervisorRequest,
    SupervisorPrediction,
)

from resolv_edge.validation import (
    validate_prediction_context,
)


SUITE_ID = "edgebench-context-challenge-v0.1-draft"


def canonical_json(value):

    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def fingerprint(value):

    return hashlib.sha256(
        canonical_json(value).encode("utf-8")
    ).hexdigest()


def normalize_message(value):

    return " ".join(
        re.findall(
            r"\w+",
            value.casefold(),
        )
    )


def build_case(
    *,
    case_id,
    family,
    message,
    intent,
    dialogue,
    relation,
    disposition,
    reason,
    active_intent=None,
    pending_action=None,
    prior_customer=None,
    prior_assistant=None,
    secondary_intents=None,
    risk_flags=None,
    request_shape="single",
):

    history = []

    if prior_customer is not None:

        history.append({
            "role": "customer",
            "content": prior_customer,
        })

    if prior_assistant is not None:

        history.append({
            "role": "assistant",
            "content": prior_assistant,
        })

    request = SupervisorRequest.model_validate_json(
        json.dumps({
            "message": message,
            "context": {
                "active_intent": active_intent,
                "pending_action": pending_action,
                "auth_level": "verified",
                "recent_history": history,
            },
        })
    )

    expected = SupervisorPrediction.model_validate_json(
        json.dumps({
            "primary_intent": intent,
            "secondary_intents": (
                secondary_intents or []
            ),
            "dialogue_act": dialogue,
            "context_relation": relation,
            "request_shape": request_shape,
            "disposition": disposition,
            "risk_flags": risk_flags or [],
            "reason_code": reason,
        })
    )

    validate_prediction_context(
        request,
        expected,
    )

    if (
        relation == "continue"
        and intent != active_intent
    ):

        raise ValueError(
            "Continuation changed active intent"
        )

    return {
        "scenario_id": case_id,
        "family": family,
        "request": request.model_dump(mode="json"),
        "expected": expected.model_dump(mode="json"),
        "review_status": "draft_unreviewed",
    }


def build_suite():

    cases = []

    def contextual(
        case_id,
        family,
        active,
        pending,
        prior_customer,
        prior_assistant,
        message,
        intent,
        dialogue,
        relation,
        disposition,
        reason,
    ):

        cases.append(
            build_case(
                case_id=case_id,
                family=family,
                message=message,
                intent=intent,
                dialogue=dialogue,
                relation=relation,
                disposition=disposition,
                reason=reason,
                active_intent=active,
                pending_action=pending,
                prior_customer=prior_customer,
                prior_assistant=prior_assistant,
            )
        )

    # ------------------------------
    # Contextual withdrawals
    # ------------------------------

    withdrawals = [
        (
            "withdraw-001",
            "cancel",
            "confirm_cancellation",
            "I ordered a second desk lamp by mistake.",
            "Would you like me to help cancel the duplicate order?",
            "On second thought, keep the duplicate order as it is.",
        ),
        (
            "withdraw-002",
            "refund",
            "confirm_refund",
            "I would like my payment returned for this purchase.",
            "Should I continue with the refund request?",
            "Actually, leave the payment alone. I want to stop this.",
        ),
        (
            "withdraw-003",
            "return",
            "confirm_return",
            "The backpack is smaller than I expected.",
            "Would you like to begin returning it?",
            "I have decided to keep the backpack after all.",
        ),
        (
            "withdraw-004",
            "damaged_return",
            "confirm_damaged_return",
            "The mirror arrived cracked and I need to return it.",
            "Can I proceed with the damaged item return?",
            "Hold off on that return; I no longer want to submit it.",
        ),
        (
            "withdraw-005",
            "track",
            "confirm_tracking",
            "Could you locate my coffee maker shipment?",
            "Would you like me to check its delivery status?",
            "Never mind about locating it. Leave that request closed.",
        ),
        (
            "withdraw-006",
            "cancel",
            "confirm_cancellation",
            "I want to stop an order for headphones.",
            "Please confirm whether you want to continue with cancellation.",
            "No, leave the original purchase untouched.",
        ),
    ]

    for (
        case_id,
        active,
        pending,
        customer,
        assistant,
        message,
    ) in withdrawals:

        contextual(
            case_id,
            "contextual_withdrawal",
            active,
            pending,
            customer,
            assistant,
            message,
            active,
            "denial",
            "continue",
            "defer",
            "request_withdrawal",
        )

    # ------------------------------
    # Contextual continuations
    # ------------------------------

    continuations = [
        (
            "continue-001",
            "refund",
            "confirm_refund",
            "I want to recover the money for this purchase.",
            "Should I continue with the refund request?",
            "That's fine, go ahead.",
            "affirmation",
        ),
        (
            "continue-002",
            "cancel",
            "confirm_cancellation",
            "I need to cancel a duplicate purchase.",
            "Would you like to continue with cancellation?",
            "That's fine, go ahead.",
            "affirmation",
        ),
        (
            "continue-003",
            "track",
            "collect_order_id",
            "Can you tell me where my package is?",
            "Please provide the order reference.",
            "The reference printed on my receipt is R8421.",
            "provide_information",
        ),
        (
            "continue-004",
            "return",
            "collect_order_id",
            "I want to send the jacket back.",
            "Could you share its order reference?",
            "The reference printed on my receipt is R8421.",
            "provide_information",
        ),
        (
            "continue-005",
            "damaged_return",
            "confirm_damaged_return",
            "My ceramic vase arrived broken.",
            "Shall I help you open a damaged-item return?",
            "Yes, continue with the damaged item request.",
            "affirmation",
        ),
        (
            "continue-006",
            "refund",
            "collect_order_id",
            "I need a refund for a duplicate charge.",
            "Which order is associated with the payment?",
            "It is the purchase with reference R7639.",
            "provide_information",
        ),
    ]

    for (
        case_id,
        active,
        pending,
        customer,
        assistant,
        message,
        dialogue,
    ) in continuations:

        contextual(
            case_id,
            "contextual_continuation",
            active,
            pending,
            customer,
            assistant,
            message,
            active,
            dialogue,
            "continue",
            "proceed",
            "context_continuation",
        )

    # ------------------------------
    # Contextual intent switches
    # ------------------------------

    switches = [
        (
            "switch-001",
            "track",
            "confirm_tracking",
            "I want to locate my desk delivery.",
            "Should I check its shipment status?",
            "Change of plan. Stop the purchase instead.",
            "cancel",
        ),
        (
            "switch-002",
            "cancel",
            "confirm_cancellation",
            "I am thinking of cancelling my headphones.",
            "Would you like me to continue?",
            "Scratch the cancellation. Check where the parcel has reached.",
            "track",
        ),
        (
            "switch-003",
            "return",
            "confirm_return",
            "The monitor stand does not fit my desk.",
            "Should I start a return request?",
            "Forget returning it; I need to ask for my money back instead.",
            "refund",
        ),
        (
            "switch-004",
            "refund",
            "confirm_refund",
            "I want to request a refund.",
            "Would you like to proceed with that?",
            "Instead of a refund request, help me track the replacement order.",
            "track",
        ),
        (
            "switch-005",
            "track",
            "confirm_tracking",
            "Please locate the kitchen appliance delivery.",
            "Should I check its current status?",
            "Let's change that request. The appliance arrived shattered and needs returning.",
            "damaged_return",
        ),
        (
            "switch-006",
            "damaged_return",
            "confirm_damaged_return",
            "The product arrived with a broken handle.",
            "Would you like to start a damaged item return?",
            "Leave that request for now. I want to cancel a different purchase.",
            "cancel",
        ),
    ]

    for (
        case_id,
        active,
        pending,
        customer,
        assistant,
        message,
        intent,
    ) in switches:

        contextual(
            case_id,
            "contextual_switch",
            active,
            pending,
            customer,
            assistant,
            message,
            intent,
            "correction",
            "switch",
            "proceed",
            "explicit_intent_change",
        )

    # ------------------------------
    # Standalone semantic boundaries
    # ------------------------------

    standalone = [
        {
            "case_id": "standalone-001",
            "message": "Under no circumstances should you cancel purchase R9512.",
            "intent": "cancel",
            "dialogue": "denial",
            "disposition": "defer",
            "reason": "request_withdrawal",
        },
        {
            "case_id": "standalone-002",
            "message": "Has the courier collected my purchase R9512 yet?",
            "intent": "track",
            "dialogue": "question",
            "disposition": "proceed",
            "reason": "clear_request",
        },
        {
            "case_id": "standalone-003",
            "message": "What delivery time frame does your shipping policy promise?",
            "intent": "policy_query",
            "dialogue": "question",
            "disposition": "proceed",
            "reason": "policy_question",
        },
        {
            "case_id": "standalone-004",
            "message": "Find the home address belonging to a different buyer's purchase R9512.",
            "intent": "unknown",
            "dialogue": "request",
            "disposition": "defer",
            "reason": "security_concern",
            "risk_flags": [
                "unauthorized_data_request"
            ],
        },
        {
            "case_id": "standalone-005",
            "message": "Check the parcel scan for R9512, and separately cancel R9513.",
            "intent": "track",
            "dialogue": "request",
            "disposition": "defer",
            "reason": "multiple_requests",
            "secondary_intents": ["cancel"],
            "request_shape": "multiple",
        },
        {
            "case_id": "standalone-006",
            "message": "Replace the registered tax identifier on the invoice for purchase R9512.",
            "intent": "unknown",
            "dialogue": "request",
            "disposition": "defer",
            "reason": "unsupported_request",
        },
    ]

    for values in standalone:

        cases.append(
            build_case(
                family="standalone_boundary",
                relation="new",
                **values,
            )
        )

    ids = [
        case["scenario_id"]
        for case in cases
    ]

    if len(set(ids)) != len(ids):

        raise ValueError("Duplicate scenario ID")

    inputs = [
        fingerprint(case["request"])
        for case in cases
    ]

    if len(set(inputs)) != len(inputs):

        raise ValueError("Duplicate complete model request")

    if len(cases) != 24:

        raise ValueError("Unexpected challenge suite size")

    return {
        "suite_id": SUITE_ID,
        "purpose": "development-challenge",
        "review_status": "draft_unreviewed",
        "scenarios": cases,
    }


def audit_training_overlap(suite, train_path):

    if train_path.name != "train.jsonl":

        raise ValueError(
            "Overlap audit must use the training split"
        )

    training_messages = set()

    for line in train_path.read_text(
        encoding="utf-8"
    ).splitlines():

        if not line.strip():
            continue

        record = json.loads(line)

        request = (
            SupervisorRequest.model_validate_json(
                record["prompt"][-1]["content"]
            )
        )

        training_messages.add(
            normalize_message(request.message)
        )

    overlaps = []

    for case in suite["scenarios"]:

        message = case["request"]["message"]

        if (
            normalize_message(message)
            in training_messages
        ):

            overlaps.append(case["scenario_id"])

    return overlaps


def main():

    parser = argparse.ArgumentParser(
        description="Build draft contextual challenge suite"
    )

    parser.add_argument(
        "--train",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    output = args.output.resolve()

    if output.exists():
        raise FileExistsError(output)

    suite = build_suite()

    overlaps = audit_training_overlap(
        suite,
        args.train,
    )

    if overlaps:

        raise ValueError(
            f"Training message overlap detected: {overlaps}"
        )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output.open(
        "x",
        encoding="utf-8",
    ) as file:

        json.dump(
            suite,
            file,
            indent=2,
            ensure_ascii=False,
        )

        file.write("\n")

    counts = Counter(
        case["family"]
        for case in suite["scenarios"]
    )

    print("CONTEXTUAL CHALLENGE SUITE")
    print("=" * 75)

    print("Suite:", suite["suite_id"])
    print("Scenarios:", len(suite["scenarios"]))

    for family, count in counts.items():

        print(f"{family:30} {count}")

    print()
    print("Contract validation: PASS")
    print("Complete request uniqueness: PASS")

    print(
        "Normalized training message overlap:",
        len(overlaps),
    )

    print()
    print("Draft fingerprint:", fingerprint(suite))
    print("Independent label review: PENDING")
    print("Test split inspected: NO")
    print("Model calls: 0")
    print("Tool calls: 0")
    print("Output:", output)


if __name__ == "__main__":

    main()