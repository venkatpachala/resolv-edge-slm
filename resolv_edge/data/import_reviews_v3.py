import json
import argparse

from pathlib import Path
from resolv_edge.data.paths import data_root
from datetime import datetime
from collections import Counter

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


BASE = data_root() / "v3_draft"

DRAFT = BASE / "contrast_pilot.jsonl"

REVIEWS = BASE / "contrast_pilot_reviews.jsonl"

OUTPUT = BASE / "qualified_pilot.jsonl"

QUARANTINE = BASE / "quarantined_pilot.jsonl"

APPROVED_DECISIONS = {
    "accepted",
    "corrected",
}

def validate_review(row, review):

    record_id = row["id"]

    if review.get("review_method") not in {
        "owner_assisted_review",
        "owner_assisted_group_review",
        "automated_author_review",
    }:
        raise ValueError(f"{record_id}: unrecognized review method")

    if review["record_id"] != record_id:
        raise ValueError("Record ID mismatch")

    if (
        review["input_sha256"]
        != row["input_sha256"]
    ):
        raise ValueError(
            f"{record_id}: input fingerprint mismatch"
        )

    if (
        review["draft_record_sha256"]
        != fingerprint(row)
    ):
        raise ValueError(
            f"{record_id}: draft changed after review"
        )

    if not review["reviewer_id"].strip():
        raise ValueError(
            f"{record_id}: missing reviewer"
        )

    reviewed_at = datetime.fromisoformat(
        review["reviewed_at"]
    )

    if reviewed_at.utcoffset() is None:
        raise ValueError(
            f"{record_id}: missing timestamp timezone"
        )

    if review["rubric_version"] != RUBRIC_VERSION:
        raise ValueError(
            f"{record_id}: rubric version mismatch"
        )

    if not review["review_notes"].strip():
        raise ValueError(
            f"{record_id}: missing review reasoning"
        )

    decision = review["decision"]

    if decision not in {
        "accepted",
        "corrected",
        "uncertain",
        "rejected",
    }:
        raise ValueError(
            f"{record_id}: invalid review decision"
        )

    if decision in APPROVED_DECISIONS:

        if review["approved_target"] is None:
            raise ValueError(
                f"{record_id}: missing approved target"
            )

        if not review["approved_route"]:
            raise ValueError(
                f"{record_id}: missing approved route"
            )

    else:

        if (
            review["approved_target"] is not None
            or review["approved_route"] is not None
        ):
            raise ValueError(
                f"{record_id}: unresolved review "
                "cannot approve a target"
            )

    if decision == "accepted":

        if review["approved_target"] != row["target"]:
            raise ValueError(
                f"{record_id}: accepted target changed"
            )

        if review["approved_route"] != row["expected_route"]:
            raise ValueError(
                f"{record_id}: accepted route changed"
            )

    if decision == "corrected":

        if review["approved_target"] == row["target"]:
            raise ValueError(
                f"{record_id}: correction did not "
                "change target"
            )

        candidate = {
            **row,
            "target": review["approved_target"],
            "expected_route": review["approved_route"],
        }

        validate_record(candidate)

def make_qualified_record(row, review):

    candidate = {
        **row,
        "target": review["approved_target"],
        "expected_route": review["approved_route"],
    }

    # Validate while preserving the original
    # pilot's expected draft schema.
    validate_record(candidate)

    return {
        **candidate,
        "review_status": (
            "automated_reviewed"
            if review.get("review_method")
            == "automated_author_review"
            else "owner_assisted_reviewed"
        ),
        "review_provenance": review,
        "original_target": row["target"],
        "annotation_changed": (
            candidate["target"] != row["target"]
        ),
    }

def import_pairs(groups, review_index):

    qualified = []
    quarantined = []

    for pair_id, rows in groups.items():

        pair_reviews = [
            review_index[row["id"]]
            for row in rows
        ]

        if not all(
            review["decision"] in APPROVED_DECISIONS
            for review in pair_reviews
        ):

            for row in rows:

                quarantined.append({
                    "record": row,
                    "review": review_index[row["id"]],
                    "quarantine_reason": (
                        "contrast_pair_not_fully_approved"
                    ),
                })

            continue

        candidates = [
            make_qualified_record(
                row,
                review_index[row["id"]],
            )
            for row in rows
        ]

        # A correction could invalidate the contrast,
        # even if both individual labels are valid.
        validate_pairs(candidates)

        qualified.extend(candidates)

    return qualified, quarantined

def write_jsonl(path, rows):

    with path.open("x", encoding="utf-8") as file:

        for row in rows:

            file.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                ) + "\n"
            )


def main(argv=None):

    parser = argparse.ArgumentParser(
        description="Import reviewed V3 contrast batches"
    )

    parser.add_argument(
        "--draft",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--reviews",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--quarantine",
        type=Path,
        required=True,
    )

    args = parser.parse_args(argv)

    draft_path = args.draft.resolve()

    review_path = args.reviews.resolve()

    output_path = args.output.resolve()

    quarantine_path = args.quarantine.resolve()

    paths = (
        draft_path,
        review_path,
        output_path,
        quarantine_path,
    )

    if len(set(paths)) != len(paths):

        raise ValueError(
            "Input and output paths must be distinct"
        )

    for path in (
        draft_path,
        review_path,
    ):

        if not path.is_file():

            raise FileNotFoundError(path)

    for path in (
        output_path,
        quarantine_path,
    ):

        if path.exists():

            raise FileExistsError(path)

    drafts = read_jsonl(draft_path)

    reviews = read_jsonl(review_path)

    if not drafts:

        raise ValueError(
            "Empty draft dataset"
        )

    draft_ids = {
        row["id"]
        for row in drafts
    }

    if len(draft_ids) != len(drafts):

        raise ValueError(
            "Duplicate draft record IDs"
        )

    historical = load_historical_index()

    for row in drafts:

        validate_record(row)

    validate_overlap(
        drafts,
        historical,
    )

    groups = validate_pairs(drafts)

    review_index = {}

    for review in reviews:

        record_id = review["record_id"]

        if record_id in review_index:

            raise ValueError(
                f"Duplicate review: {record_id}"
            )

        review_index[record_id] = review

    if draft_ids != set(review_index):

        raise ValueError(
            "Draft and review records do not match"
        )

    for row in drafts:

        validate_review(
            row,
            review_index[row["id"]],
        )

    qualified, quarantined = import_pairs(
        groups,
        review_index,
    )

    validate_overlap(
        qualified,
        historical,
    )

    if (
        len(qualified) + len(quarantined)
        != len(drafts)
    ):

        raise RuntimeError(
            "Review import record accounting mismatch"
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    quarantine_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    write_jsonl(
        output_path,
        qualified,
    )

    write_jsonl(
        quarantine_path,
        quarantined,
    )

    print()
    print("V3 REVIEW IMPORT RESULTS")
    print("=" * 75)

    print("Draft:", draft_path)

    print("Reviews:", review_path)

    print("Draft records:", len(drafts))

    print("Review records:", len(reviews))

    print(
        "Review decisions:",
        dict(Counter(
            review["decision"]
            for review in reviews
        )),
    )

    print(
        "Qualified records:",
        len(qualified),
    )

    print(
        "Qualified pairs:",
        len({
            row["contrast_pair_id"]
            for row in qualified
        }),
    )

    print(
        "Quarantined records:",
        len(quarantined),
    )

    print(
        "Annotation corrections:",
        sum(
            row["annotation_changed"]
            for row in qualified
        ),
    )

    print()
    print("Qualified:", output_path)

    print("Quarantine:", quarantine_path)

    print()
    print("REVIEW IMPORT: PASS")

    return 0


if __name__ == "__main__":

    raise SystemExit(main())
