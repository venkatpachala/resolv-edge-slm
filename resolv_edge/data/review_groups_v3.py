"""Owner-assisted group review for V3 contrast batches.

Displays every annotation before collecting explicit
group-level approval.

Group approval is not independent annotation review.
"""

from __future__ import annotations

import argparse
import json

from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from resolv_edge.data.review_contrasts_v3 import (
    fingerprint,
    review_record,
    RUBRIC_VERSION,
)

from resolv_edge.data.validate_contrasts_v3 import (
    read_jsonl,
    validate_record,
    validate_pairs,
)


def make_group_review(
    row,
    reviewer,
    note,
    decision,
):

    accepted = decision == "accepted"

    return {
        "record_id": row["id"],
        "input_sha256": row["input_sha256"],
        "draft_record_sha256": fingerprint(row),
        "reviewer_id": reviewer,
        "reviewed_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "rubric_version": RUBRIC_VERSION,
        "review_method": "owner_assisted_group_review",
        "decision": decision,
        "review_notes": (
            "Group-level reviewer note: " + note
        ),
        "approved_target": (
            row["target"]
            if accepted
            else None
        ),
        "approved_route": (
            row["expected_route"]
            if accepted
            else None
        ),
    }


def display_group(records):

    for index, row in enumerate(records, 1):

        context = row["input"]["context"]

        target = row["target"]

        print()
        print("-" * 75)
        print(f"Record {index}/{len(records)}")
        print("ID:", row["id"])

        if context["active_intent"]:

            print(
                "Active intent:",
                context["active_intent"],
            )

        if context["pending_action"]:

            print(
                "Pending action:",
                context["pending_action"],
            )

        for turn in context["recent_history"]:

            print(
                f"{turn['role']}: "
                f"{turn['content']}"
            )

        print(
            "CUSTOMER:",
            row["input"]["message"],
        )

        print(
            "TARGET:",
            json.dumps(
                target,
                ensure_ascii=False,
            ),
        )

        print("ROUTE:", row["expected_route"])


def main():

    parser = argparse.ArgumentParser(
        description="Grouped V3 annotation review"
    )

    parser.add_argument(
        "--draft",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--reviewer",
        required=True,
    )

    args = parser.parse_args()

    draft = args.draft.resolve()

    output = args.output.resolve()

    reviewer = args.reviewer.strip()

    if not reviewer:

        raise ValueError(
            "Reviewer identity required"
        )

    if output.exists():

        raise FileExistsError(output)

    records = read_jsonl(draft)

    if not records:

        raise ValueError(
            "Empty draft"
        )

    ids = [
        row["id"]
        for row in records
    ]

    if len(ids) != len(set(ids)):

        raise ValueError(
            "Duplicate record IDs"
        )

    for row in records:

        validate_record(row)

    pairs = validate_pairs(records)

    groups = defaultdict(list)

    # Keep both members of every contrast pair
    # inside the same review group.

    for pair_id, rows in pairs.items():

        keys = {
            (
                row["target"]["primary_intent"],
                row["slice"],
            )
            for row in rows
        }

        if len(keys) != 1:

            raise ValueError(
                "Pair has conflicting review groups: "
                + pair_id
            )

        key = next(iter(keys))

        groups[key].extend(rows)

    reviews = []

    print("V3 GROUPED ANNOTATION REVIEW")
    print("=" * 75)

    print("Records:", len(records))
    print("Contrast pairs:", len(pairs))
    print("Review groups:", len(groups))
    print("Reviewer:", reviewer)

    for index, (
        key,
        rows,
    ) in enumerate(groups.items(), 1):

        intent, family = key

        print()
        print("=" * 75)

        print(
            f"GROUP {index}/{len(groups)}"
        )

        print("Intent:", intent)
        print("Family:", family)
        print("Records:", len(rows))

        display_group(rows)

        print()
        print("=" * 75)

        print("[a] Accept all displayed records")
        print("[i] Review records individually")
        print("[u] Mark all displayed records uncertain")

        while True:

            decision = input(
                "Group decision: "
            ).strip().lower()

            if decision in {"a", "i", "u"}:

                break

            print("Invalid decision")

        if decision == "i":

            for row in rows:

                review = review_record(
                    row,
                    reviewer,
                )

                if (
                    not isinstance(review, dict)
                    or review.get("record_id")
                    != row["id"]
                ):

                    raise ValueError(
                        "Invalid individual review"
                    )

                reviews.append(review)

            continue

        if decision == "a":

            confirmation = input(
                f"Type ACCEPT {len(rows)} "
                "to confirm that you reviewed "
                "all displayed records: "
            ).strip()

            if confirmation != f"ACCEPT {len(rows)}":

                raise RuntimeError(
                    "Group approval not confirmed"
                )

        note = input(
            "Explain your group review decision: "
        ).strip()

        if not note:

            raise ValueError(
                "Review reasoning is required"
            )

        final_decision = (
            "accepted"
            if decision == "a"
            else "uncertain"
        )

        for row in rows:

            reviews.append(
                make_group_review(
                    row,
                    reviewer,
                    note,
                    final_decision,
                )
            )

    reviewed_ids = [
        row["record_id"]
        for row in reviews
    ]

    if (
        len(reviewed_ids) != len(ids)
        or set(reviewed_ids) != set(ids)
    ):

        raise RuntimeError(
            "Incomplete review inventory"
        )

    payload = "".join(
        json.dumps(
            row,
            ensure_ascii=False,
            allow_nan=False,
        ) + "\n"
        for row in reviews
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
    print("=" * 75)
    print("GROUP REVIEW SUMMARY")

    print("Groups:", len(groups))
    print("Reviewed records:", len(reviews))

    print(
        "Decisions:",
        dict(Counter(
            row["decision"]
            for row in reviews
        )),
    )

    print(
        "Review methods:",
        dict(Counter(
            row["review_method"]
            for row in reviews
        )),
    )

    print("Output:", output)

    print("GROUP REVIEW: COMPLETE")

    return 0


if __name__ == "__main__":

    raise SystemExit(main())
