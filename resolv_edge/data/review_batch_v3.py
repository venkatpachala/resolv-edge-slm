"""Interactive review of V3 training-data batches.

Reuses the existing annotation reviewer and preserves
record-level review provenance.

No generated annotation is automatically approved.
"""

from __future__ import annotations

import argparse
import json

from collections import Counter
from pathlib import Path

from resolv_edge.data.review_contrasts_v3 import (
    review_record,
)

from resolv_edge.data.validate_contrasts_v3 import (
    read_jsonl,
)


VERSION = "v3-batch-review-0.1"


def main():

    parser = argparse.ArgumentParser(
        description="Review V3 training-data batches"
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
            "Reviewer identity is required"
        )

    if output.exists():

        raise FileExistsError(output)

    if not draft.is_file():

        raise FileNotFoundError(draft)

    records = list(
        read_jsonl(draft)
    )

    if not records:

        raise ValueError(
            "Empty draft batch"
        )

    ids = [
        record["id"]
        for record in records
    ]

    if len(set(ids)) != len(ids):

        raise ValueError(
            "Duplicate draft record IDs"
        )

    print("V3 BATCH ANNOTATION REVIEW")
    print("=" * 75)

    print("Version:", VERSION)
    print("Draft:", draft)
    print("Records:", len(records))
    print("Reviewer:", reviewer)

    print()
    print(
        "Inspect each annotation before "
        "recording a decision."
    )

    reviews = []

    for index, record in enumerate(records, 1):

        print()
        print("=" * 75)

        print(
            f"Record {index}/{len(records)}"
        )

        print("ID:", record["id"])

        review = review_record(
            record,
            reviewer,
        )

        if not isinstance(review, dict):

            raise RuntimeError(
                "Reviewer returned no valid decision"
            )

        if review.get("record_id") != record["id"]:

            raise RuntimeError(
                "Review record ID mismatch"
            )

        if (
            review.get("input_sha256")
            != record["input_sha256"]
        ):

            raise RuntimeError(
                "Review input fingerprint mismatch"
            )

        reviews.append(review)

    if len(reviews) != len(records):

        raise RuntimeError(
            "Incomplete batch review"
        )

    counts = Counter(
        review["decision"]
        for review in reviews
    )

    payload = "".join(
        json.dumps(
            review,
            ensure_ascii=False,
            allow_nan=False,
        ) + "\n"
        for review in reviews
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
    print("BATCH REVIEW SUMMARY")

    print("Draft records:", len(records))
    print("Reviewed records:", len(reviews))

    for decision, count in sorted(counts.items()):

        print(f"{decision}: {count}")

    print("Output:", output)

    print()
    print(
        "Review collection complete."
    )

    print(
        "Training-data qualification requires "
        "the existing review importer."
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
