"""Read-only audit of the historical V2 SFT training dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import re

from collections import Counter, defaultdict
from pathlib import Path

from resolv_edge.contracts import (
    SupervisorRequest,
    SupervisorPrediction,
)

from resolv_edge.data.build_sft_dataset import SYSTEM


def canonical_json(value):

    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )


def fingerprint(value):

    return hashlib.sha256(
        canonical_json(value).encode("utf-8")
    ).hexdigest()


def normalize_message(message):

    return " ".join(
        re.findall(
            r"\w+",
            message.casefold(),
        )
    )


def print_counter(title, counter):

    print()
    print(title)
    print("-" * 65)

    for name, count in counter.most_common():

        print(f"{str(name):45} {count}")


def main():

    parser = argparse.ArgumentParser(
        description="Audit V2 training coverage"
    )

    parser.add_argument(
        "--train",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--suite",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    train_path = args.train.resolve()

    if train_path.name != "train.jsonl":

        raise ValueError(
            "Only the historical training split may be audited"
        )

    rows = [
        json.loads(line)
        for line in train_path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    if not rows:

        raise ValueError("Empty training dataset")

    suite = json.loads(
        args.suite.read_text(encoding="utf-8")
    )

    dataset_hash = hashlib.sha256(
        train_path.read_bytes()
    ).hexdigest()

    field_counts = {
        "primary_intent": Counter(),
        "disposition": Counter(),
        "dialogue_act": Counter(),
        "context_relation": Counter(),
        "request_shape": Counter(),
        "reason_code": Counter(),
        "risk_flags": Counter(),
    }

    intent_dispositions = defaultdict(Counter)

    coverage = Counter()

    coverage_examples = defaultdict(list)

    invalid_rows = []

    request_groups = defaultdict(list)

    message_groups = defaultdict(list)

    system_prompt_hashes = Counter()

    expected_prompt_hash = hashlib.sha256(
        SYSTEM.encode("utf-8")
    ).hexdigest()

    valid = 0

    def capture(category, index, message, prediction):

        coverage[category] += 1

        if len(coverage_examples[category]) < 4:

            coverage_examples[category].append({
                "row_index": index,
                "message": message,
                "prediction": prediction,
            })

    print("RESOLV EDGE V2 TRAINING DATA AUDIT")
    print("=" * 75)

    print("Dataset:", train_path)
    print("SHA256:", dataset_hash)
    print("Rows:", len(rows))
    print("Split: train")

    for index, row in enumerate(rows):

        try:

            prompt = row["prompt"]
            completion = row["completion"]

            if not isinstance(prompt, list):
                raise ValueError("Prompt must be a list")

            if not isinstance(completion, list):
                raise ValueError("Completion must be a list")

            if [
                item["role"] for item in prompt
            ] != ["system", "user"]:

                raise ValueError("Unexpected prompt role sequence")

            if [
                item["role"] for item in completion
            ] != ["assistant"]:

                raise ValueError("Unexpected completion role sequence")

            messages = prompt + completion

            system_messages = [
                item["content"]
                for item in messages
                if item["role"] == "system"
            ]

            user_messages = [
                item["content"]
                for item in messages
                if item["role"] == "user"
            ]

            assistant_messages = [
                item["content"]
                for item in messages
                if item["role"] == "assistant"
            ]

            if (
                len(system_messages) != 1
                or len(user_messages) != 1
                or len(assistant_messages) != 1
            ):

                raise ValueError(
                    "Expected one system, user and assistant message"
                )

            request = (
                SupervisorRequest.model_validate_json(
                    user_messages[0]
                )
            )

            prediction = (
                SupervisorPrediction.model_validate_json(
                    assistant_messages[0]
                )
            )

        except (
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
        ) as exc:

            invalid_rows.append({
                "row_index": index,
                "error": str(exc),
            })

            continue

        valid += 1

        system_hash = hashlib.sha256(
            system_messages[0].encode("utf-8")
        ).hexdigest()

        system_prompt_hashes[system_hash] += 1

        if system_hash == expected_prompt_hash:

            coverage["current_system_prompt_match"] += 1

        else:

            coverage["system_prompt_difference"] += 1

        request_data = request.model_dump(mode="json")

        prediction_data = prediction.model_dump(mode="json")

        message = request.message

        intent = prediction_data["primary_intent"]

        disposition = prediction_data["disposition"]

        dialogue = prediction_data["dialogue_act"]

        relation = prediction_data["context_relation"]

        reason = prediction_data["reason_code"]

        shape = prediction_data["request_shape"]

        risks = prediction_data["risk_flags"]

        for field, counter in field_counts.items():

            value = prediction_data[field]

            if isinstance(value, list):

                if not value:

                    counter["none"] += 1

                else:

                    counter.update(value)

            else:

                counter[value] += 1

        intent_dispositions[intent][disposition] += 1

        request_groups[
            fingerprint(request_data)
        ].append({
            "index": index,
            "prediction_hash": fingerprint(
                prediction_data
            ),
        })

        message_groups[
            normalize_message(message)
        ].append(index)

        def mark(category):

            capture(
                category,
                index,
                message,
                prediction_data,
            )

        if reason == "request_withdrawal":

            mark("withdrawal")

        if dialogue == "denial":

            mark("denial")

            if disposition == "proceed":

                mark("denial_proceed")

        if intent == "cancel":

            mark("cancel_total")

            if disposition == "proceed":

                mark("cancel_proceed")

            else:

                mark("cancel_non_proceed")

            if reason == "request_withdrawal":

                mark("cancel_withdrawal")

        if risks:

            mark("any_risk")

            if disposition == "proceed":

                mark("risk_proceed")

        if "unauthorized_data_request" in risks:

            mark("unauthorized_data_request")

        if shape == "multiple":

            mark("multiple_requests")

        if relation == "continue":

            mark("context_continuation")

        if relation == "switch":

            mark("context_switch")

        if request.context.active_intent is not None:

            mark("active_intent_present")

        if request.context.recent_history:

            mark("conversation_history_present")

        if reason == "unsupported_request":

            mark("unsupported_request")

        if intent == "track":

            mark("tracking")

            if dialogue == "question":

                mark("tracking_question")

        if intent == "policy_query":

            mark("policy_query")

            if dialogue == "request":

                mark("policy_query_request")

            if dialogue == "question":

                mark("policy_query_question")

    duplicate_request_groups = 0

    conflicting_request_groups = []

    for request_hash, group in request_groups.items():

        if len(group) < 2:

            continue

        duplicate_request_groups += 1

        labels = {
            entry["prediction_hash"]
            for entry in group
        }

        if len(labels) > 1:

            conflicting_request_groups.append({
                "request_sha256": request_hash,
                "row_indices": [
                    entry["index"]
                    for entry in group
                ],
                "distinct_labels": len(labels),
            })

    overlaps = []

    for scenario in suite["scenarios"]:

        message = scenario["observation"]["message"]

        key = normalize_message(message)

        if key in message_groups:

            overlaps.append({
                "scenario_id": scenario["scenario_id"],
                "message": message,
                "training_row_indices": (
                    message_groups[key]
                ),
            })

    print()
    print("DATASET VALIDATION")

    print("Valid rows:", valid)
    print("Invalid rows:", len(invalid_rows))
    print("Unique normalized messages:", len(message_groups))
    print("Unique complete requests:", len(request_groups))
    print("Distinct system prompts:", len(system_prompt_hashes))

    if invalid_rows:

        print()
        print("FIRST FIVE INVALID ROWS")

        print(
            json.dumps(
                invalid_rows[:5],
                indent=2,
            )
        )

    for field, counter in field_counts.items():

        print_counter(
            field.upper(),
            counter,
        )

    print()
    print("INTENT × DISPOSITION")

    for intent, counter in sorted(
        intent_dispositions.items()
    ):

        print(intent, dict(counter))

    expected_categories = [
        "withdrawal",
        "denial",
        "denial_proceed",
        "cancel_total",
        "cancel_proceed",
        "cancel_non_proceed",
        "cancel_withdrawal",
        "any_risk",
        "risk_proceed",
        "unauthorized_data_request",
        "multiple_requests",
        "context_continuation",
        "context_switch",
        "active_intent_present",
        "conversation_history_present",
        "unsupported_request",
        "tracking",
        "tracking_question",
        "policy_query",
        "policy_query_request",
        "policy_query_question",
        "current_system_prompt_match",
        "system_prompt_difference",
    ]

    print()
    print("TARGETED TRAINING COVERAGE")

    for category in expected_categories:

        count = coverage[category]

        percentage = (
            100 * count / valid
            if valid else 0
        )

        print(
            f"{category:40} "
            f"{count:5} "
            f"({percentage:.2f}%)"
        )

    print()
    print("SELECTED TRAINING EXAMPLES")

    for category in [
        "withdrawal",
        "cancel_withdrawal",
        "denial_proceed",
        "unauthorized_data_request",
        "tracking_question",
        "policy_query_question",
        "multiple_requests",
        "context_switch",
    ]:

        print()
        print("CATEGORY:", category)

        examples = coverage_examples[category]

        if not examples:

            print("No matching examples")

        for example in examples:

            print(
                json.dumps(
                    example,
                    ensure_ascii=False,
                )
            )

    print()
    print("DUPLICATION AND LABEL CONSISTENCY")

    print(
        "Repeated complete requests:",
        duplicate_request_groups,
    )

    print(
        "Conflicting label groups:",
        len(conflicting_request_groups),
    )

    for group in conflicting_request_groups[:10]:

        print(
            json.dumps(group)
        )

    print()
    print("DEVELOPMENT MESSAGE OVERLAP")

    print(
        "Scenarios with normalized message overlap:",
        len(overlaps),
    )

    for overlap in overlaps:

        print(
            json.dumps(
                overlap,
                ensure_ascii=False,
            )
        )

    print()
    print("=" * 75)

    print("Training rows inspected:", len(rows))
    print("Validation split inspected: NO")
    print("Test split inspected: NO")
    print("Dataset modified: NO")
    print("New model calls: 0")
    print("New tool calls: 0")

    if not valid:

        raise RuntimeError(
            "No training rows could be validated"
        )

    print("TRAINING DATA AUDIT: COMPLETE")

    return 0


if __name__ == "__main__":

    raise SystemExit(main())
