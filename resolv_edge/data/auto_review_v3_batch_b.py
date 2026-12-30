"""Automated author review of the known V3 Batch B.

Not independent human annotation.

Rejects changes to the known generated batch and
quarantines identified ambiguous annotations.
"""

import json

from pathlib import Path
from resolv_edge.data.paths import data_root
from datetime import datetime, timezone
from collections import Counter

from resolv_edge.data.generate_v3_batch_b import (
    build_records,
)

from resolv_edge.data.review_contrasts_v3 import (
    fingerprint,
    RUBRIC_VERSION,
)

from resolv_edge.data.validate_contrasts_v3 import (
    read_jsonl,
    validate_record,
    validate_pairs,
)


BASE = data_root() / "v3_draft"

DRAFT = BASE / "batch_b_001_draft.jsonl"

OUTPUT = BASE / "batch_b_001_auto_reviews.jsonl"


UNCERTAIN = {

    "v3-b-cancel-standalone-002-negative": (
        "Preserving an existing purchase does not "
        "unambiguously establish a cancellation "
        "withdrawal without prior context."
    ),

    "v3-b-cancel-standalone-004-negative": (
        "Keeping a purchase active does not explicitly "
        "identify a previous cancellation request."
    ),

}


def main():

    if OUTPUT.exists():

        raise FileExistsError(OUTPUT)

    records = read_jsonl(DRAFT)

    rebuilt = build_records()

    if records != rebuilt:

        raise ValueError(
            "Draft differs from reviewed generator output"
        )

    if len(records) != 120:

        raise ValueError(
            "Unexpected record inventory"
        )

    for row in records:

        validate_record(row)

    groups = validate_pairs(records)

    reviews = []

    counts = Counter()

    for row in records:

        record_id = row["id"]

        target = row["target"]

        if record_id in UNCERTAIN:

            decision = "uncertain"

            notes = UNCERTAIN[record_id]

        else:

            decision = "accepted"

            if target["disposition"] == "proceed":

                notes = (
                    "Automated author review: affirmative "
                    "action or context-supported confirmation. "
                    "Preserve legitimate action requests "
                    "even when justification contains negation."
                )

            else:

                notes = (
                    "Automated author review: explicit "
                    "prohibition or context-supported withdrawal. "
                    "The prediction correctly defers execution "
                    "and resolves to the hold route."
                )

        accepted = decision == "accepted"

        reviews.append({
            "record_id": record_id,
            "input_sha256": row["input_sha256"],
            "draft_record_sha256": fingerprint(row),
            "reviewer_id": "automated_author_review_v1",
            "reviewed_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "rubric_version": RUBRIC_VERSION,
            "review_method": "automated_author_review",
            "decision": decision,
            "review_notes": notes,
            "approved_target": (
                target
                if accepted
                else None
            ),
            "approved_route": (
                row["expected_route"]
                if accepted
                else None
            ),
        })

        counts[decision] += 1

    payload = "".join(
        json.dumps(
            review,
            ensure_ascii=False,
            allow_nan=False,
        ) + "\n"
        for review in reviews
    )

    with OUTPUT.open(
        "x",
        encoding="utf-8",
    ) as file:

        file.write(payload)

    print("AUTOMATED V3 BATCH B REVIEW")
    print("=" * 75)

    print("Draft records:", len(records))
    print("Contrast pairs:", len(groups))
    print("Reviewed records:", len(reviews))
    print("Decisions:", dict(counts))

    print()
    print("Uncertain annotations:")

    for record_id, reason in UNCERTAIN.items():

        print(record_id)
        print("Reason:", reason)

    print()
    print("Human annotation: NO")
    print("Independent review: NO")
    print("New model calls: 0")
    print("Output:", OUTPUT)

    print()
    print("AUTOMATED REVIEW: COMPLETE")


if __name__ == "__main__":

    main()
