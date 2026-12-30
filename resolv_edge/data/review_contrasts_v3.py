import argparse
import hashlib
import json

from pathlib import Path
from resolv_edge.data.paths import data_root
from datetime import datetime, timezone
from collections import Counter

from resolv_edge.contracts import SupervisorPrediction
from resolv_edge.routing import resolve_route

from resolv_edge.data.validate_contrasts_v3 import (
    read_jsonl,
    validate_record,
    validate_pairs,
    validate_overlap,
    load_historical_index,
)


BASE = data_root() / "v3_draft"

DRAFT = BASE / "contrast_pilot.jsonl"

OUTPUT = BASE / "contrast_pilot_reviews.jsonl"

RUBRIC_VERSION = "v3-annotation-rubric-0.1"


def fingerprint(value):

    canonical = json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )

    return hashlib.sha256(
        canonical.encode("utf-8")
    ).hexdigest()


def display_json(value):

    print(
        json.dumps(
            value,
            indent=2,
            ensure_ascii=False,
        )
    )

def validate_correction(row, target):

    prediction = (
        SupervisorPrediction.model_validate_json(
            json.dumps(target)
        )
    )

    route = resolve_route(
        prediction,
        guardrails_blocked=False,
    ).value

    candidate = {
        **row,
        "target": prediction.model_dump(mode="json"),
        "expected_route": route,
    }

    validate_record(candidate)

    return candidate["target"], route

def review_record(row, reviewer):

    print("\n" + "=" * 70)

    print("RECORD:", row["id"])
    print("FAMILY:", row["slice"])
    print("PAIR:", row["contrast_pair_id"])

    print("\nINPUT:")
    display_json(row["input"])

    print("\nPROPOSED ANNOTATION:")
    display_json(row["target"])

    print("\nPROPOSED ROUTE:", row["expected_route"])

    print(
        "\nDRAFT RATIONALE:",
        row["annotation_rationale"],
    )

    print("\nREVIEW DECISIONS")
    print("[a] Accept")
    print("[c] Correct")
    print("[u] Uncertain")
    print("[r] Reject")

    decisions = {
        "a": "accepted",
        "c": "corrected",
        "u": "uncertain",
        "r": "rejected",
    }

    while True:

        choice = input("Decision: ").strip().lower()

        if choice in decisions:
            break

        print("Enter a, c, u or r.")

    approved_target = None
    approved_route = None

    if choice == "a":

        approved_target = row["target"]
        approved_route = row["expected_route"]

    elif choice == "c":

        while True:

            try:
                print(
                    "Enter the complete corrected "
                    "target JSON on one line:"
                )

                corrected = json.loads(input())

                if corrected == row["target"]:
                    print(
                        "Correction must change the target."
                    )
                    continue

                approved_target, approved_route = (
                    validate_correction(
                        row,
                        corrected,
                    )
                )

                print("\nCORRECTED TARGET:")
                display_json(approved_target)

                print(
                    "CORRECTED ROUTE:",
                    approved_route,
                )

                confirm = input(
                    "Confirm correction? [y/n]: "
                ).strip().lower()

                if confirm == "y":
                    break

            except (ValueError, TypeError) as error:

                print(
                    "Invalid correction:",
                    error,
                )

    while True:

        notes = input(
            "Explain your review decision: "
        ).strip()

        if notes:
            break

        print("Review reasoning is required.")

    return {
        "record_id": row["id"],
        "input_sha256": row["input_sha256"],
        "draft_record_sha256": fingerprint(row),
        "reviewer_id": reviewer,
        "reviewed_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "rubric_version": RUBRIC_VERSION,
        "review_method": "owner_assisted_review",
        "decision": decisions[choice],
        "review_notes": notes,
        "approved_target": approved_target,
        "approved_route": approved_route,
    }

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--reviewer",
        required=True,
    )

    args = parser.parse_args()

    reviewer = args.reviewer.strip()

    if not reviewer:
        raise ValueError("Reviewer ID required")

    if OUTPUT.exists():
        raise FileExistsError(
            f"Review evidence already exists: {OUTPUT}"
        )

    records = read_jsonl(DRAFT)

    historical = load_historical_index()

    for row in records:
        validate_record(row)

    validate_pairs(records)

    validate_overlap(records, historical)

    print("\nRESOLV EDGE V3 ANNOTATION REVIEW")
    print("Reviewer:", reviewer)
    print("Records:", len(records))

    reviews = []

    for index, row in enumerate(records, start=1):

        print(f"\nProgress: {index}/{len(records)}")

        review = review_record(
            row,
            reviewer,
        )

        reviews.append(review)

    print("\nREVIEW SUMMARY")

    counts = Counter(
        row["decision"]
        for row in reviews
    )

    print(dict(counts))

    confirm = input(
        "Save review evidence? [y/n]: "
    ).strip().lower()

    if confirm != "y":
        print("Review not saved.")
        return

    with OUTPUT.open("x", encoding="utf-8") as file:

        for review in reviews:

            file.write(
                json.dumps(
                    review,
                    ensure_ascii=False,
                ) + "\n"
            )

    print("\nReview evidence saved:", OUTPUT)

    if counts["uncertain"] or counts["rejected"]:

        print(
            "Some records require further "
            "resolution before dataset construction."
        )

    print(
        "Original synthetic drafts remain unchanged."
    )


if __name__ == "__main__":
    main()
