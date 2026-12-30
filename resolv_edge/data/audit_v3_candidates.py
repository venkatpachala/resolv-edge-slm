"""Combined V3 candidate dataset qualification.

Preserves complete contrast pairs and historical datasets.

Lexical similarity is a screening mechanism, not proof
of semantic independence or absence of contamination.
"""

from __future__ import annotations

import argparse
import json
import re

from collections import Counter
from itertools import combinations
from pathlib import Path
from resolv_edge.data.paths import data_root, benchmark_root

from resolv_edge.contracts import SupervisorRequest

from resolv_edge.data.validate_contrasts_v3 import (
    read_jsonl,
    sha256_file,
    validate_record,
    validate_pairs,
    validate_overlap,
    load_historical_index,
)

from resolv_edge.data.import_reviews_v3 import (
    validate_review,
    import_pairs,
)


BASE = data_root() / "v3_draft"

HISTORICAL = data_root() / "sft_v2"

RESULTS = benchmark_root()


BATCHES = [

    (
        "contrast_pilot.jsonl",
        "contrast_pilot_reviews.jsonl",
        "qualified_pilot.jsonl",
        "quarantined_pilot.jsonl",
        6,
    ),

    (
        "batch_a_001_draft.jsonl",
        "batch_a_001_reviews.jsonl",
        "batch_a_001_qualified.jsonl",
        "batch_a_001_quarantined.jsonl",
        16,
    ),

    *[
        (
            f"batch_{name}_001_draft.jsonl",
            f"batch_{name}_001_auto_reviews.jsonl",
            f"batch_{name}_001_auto_qualified.jsonl",
            f"batch_{name}_001_auto_quarantined.jsonl",
            count,
        )
        for name, count in (
            ("b", 116),
            ("c", 80),
            ("d", 60),
            ("e", 80),
            ("f", 120),
        )
    ],

]


DEVELOPMENT_SUITES = {

    "tracking_development": (
        RESULTS / "v2-q8-001/suite.json"
    ),

    "multi_development": (
        RESULTS / "multi-v2-q8-002/suite.json"
    ),

    "context_challenge": (
        RESULTS
        / "suites/context-challenge-v0.1-draft.json"
    ),

}


def normalize(message):

    return " ".join(
        re.findall(
            r"\w+",
            message.casefold(),
        )
    )


def signature(message):

    normalized = normalize(message)

    return (
        normalized,
        frozenset(normalized.split()),
    )


def similarity(left, right):

    left_text, left_words = left

    right_text, right_words = right

    if left_text == right_text:

        return 1.0

    # Short messages often share generic wording.
    # Only exact matches are considered for them.

    if min(
        len(left_words),
        len(right_words),
    ) < 6:

        return 0.0

    union = left_words | right_words

    if not union:

        return 0.0

    return len(
        left_words & right_words
    ) / len(union)


def load_qualified_batches():

    combined = []

    artifact_hashes = {}

    batch_counts = {}

    for (
        draft_name,
        review_name,
        qualified_name,
        quarantine_name,
        expected_count,
    ) in BATCHES:

        draft_path = BASE / draft_name
        review_path = BASE / review_name
        qualified_path = BASE / qualified_name
        quarantine_path = BASE / quarantine_name

        drafts = read_jsonl(draft_path)

        reviews = read_jsonl(review_path)

        qualified = read_jsonl(qualified_path)

        quarantined = read_jsonl(quarantine_path)

        review_index = {
            row["record_id"]: row
            for row in reviews
        }

        draft_ids = {
            row["id"]
            for row in drafts
        }

        if (
            len(review_index) != len(reviews)
            or len(draft_ids) != len(drafts)
            or set(review_index) != draft_ids
        ):

            raise ValueError(
                "Review inventory mismatch: "
                + draft_name
            )

        for row in drafts:

            validate_record(row)

            validate_review(
                row,
                review_index[row["id"]],
            )

        groups = validate_pairs(drafts)

        regenerated, rejected = import_pairs(
            groups,
            review_index,
        )

        if regenerated != qualified:

            raise ValueError(
                "Qualified artifact provenance mismatch: "
                + qualified_name
            )

        if rejected != quarantined:

            raise ValueError(
                "Quarantine provenance mismatch: "
                + quarantine_name
            )

        if len(qualified) != expected_count:

            raise ValueError(
                "Unexpected qualified count: "
                + qualified_name
            )

        for path in (
            draft_path,
            review_path,
            qualified_path,
            quarantine_path,
        ):

            artifact_hashes[path.name] = (
                sha256_file(path)
            )

        batch_counts[qualified_name] = len(qualified)

        combined.extend(qualified)

        print(
            "PASS:",
            qualified_name,
            "records:",
            len(qualified),
        )

    return (
        combined,
        artifact_hashes,
        batch_counts,
    )


def load_historical_messages(split):

    path = HISTORICAL / f"{split}.jsonl"

    messages = []

    for row in read_jsonl(path):

        # Read model input only. Evaluation target
        # labels are not used by this overlap audit.

        request = SupervisorRequest.model_validate_json(
            row["prompt"][-1]["content"]
        )

        messages.append(
            signature(request.message)
        )

    return messages


def load_development_messages(path):

    suite = json.loads(
        path.read_text(encoding="utf-8")
    )

    messages = []

    for scenario in suite["scenarios"]:

        if "request" in scenario:

            message = scenario["request"]["message"]

        else:

            message = scenario[
                "observation"
            ]["message"]

        messages.append(
            signature(message)
        )

    return messages


def audit_overlap(records, reference_sets):

    excluded = defaultdict_counter()

    findings = []

    for row in records:

        candidate = signature(
            row["input"]["message"]
        )

        pair_id = row["contrast_pair_id"]

        for source, references in reference_sets.items():

            score = max(
                (
                    similarity(
                        candidate,
                        reference,
                    )
                    for reference in references
                ),
                default=0.0,
            )

            if score >= 0.85:

                findings.append({
                    "record_id": row["id"],
                    "pair_id": pair_id,
                    "source": source,
                    "similarity": round(score, 6),
                    "exact_normalized_message": (
                        score == 1.0
                        and any(
                            candidate[0] == reference[0]
                            for reference in references
                        )
                    ),
                })

                excluded[pair_id].add(source)

    return excluded, findings


def defaultdict_counter():

    from collections import defaultdict

    return defaultdict(set)


def internal_similarity(records):

    findings = []

    candidates = [
        (
            row,
            signature(row["input"]["message"]),
        )
        for row in records
    ]

    for (left, left_sig), (
        right,
        right_sig,
    ) in combinations(candidates, 2):

        # Deliberately shared wording within a contrast
        # pair is not considered a cross-pair duplicate.

        if (
            left["contrast_pair_id"]
            == right["contrast_pair_id"]
        ):

            continue

        score = similarity(
            left_sig,
            right_sig,
        )

        if score >= 0.85:

            findings.append({
                "left_id": left["id"],
                "right_id": right["id"],
                "similarity": round(score, 6),
            })

    return findings


def main():

    parser = argparse.ArgumentParser(
        description="Audit combined V3 candidates"
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--eligible",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--quarantine",
        type=Path,
        required=True,
    )

    parser.add_argument("--tracking-suite", type=Path, default=DEVELOPMENT_SUITES["tracking_development"])
    parser.add_argument("--multi-suite", type=Path, default=DEVELOPMENT_SUITES["multi_development"])
    parser.add_argument("--context-suite", type=Path, default=DEVELOPMENT_SUITES["context_challenge"])
    args = parser.parse_args()
    DEVELOPMENT_SUITES.update(tracking_development=args.tracking_suite,
                             multi_development=args.multi_suite,
                             context_challenge=args.context_suite)

    outputs = [
        args.output.resolve(),
        args.eligible.resolve(),
        args.quarantine.resolve(),
    ]

    if len(set(outputs)) != len(outputs):

        raise ValueError(
            "Output paths must be distinct"
        )

    for path in outputs:

        if path.exists():

            raise FileExistsError(path)

    print("COMBINED V3 CANDIDATE AUDIT")
    print("=" * 75)

    historical = load_historical_index()

    (
        records,
        source_hashes,
        batch_counts,
    ) = load_qualified_batches()

    if len(records) != 478:

        raise ValueError(
            "Unexpected combined candidate inventory"
        )

    validate_pairs(records)

    validate_overlap(
        records,
        historical,
    )

    print()
    print("Cross-batch structural validation: PASS")
    print("Combined candidates:", len(records))

    reference_sets = {}

    for split in (
        "validation",
        "test",
    ):

        reference_sets[
            "historical_" + split
        ] = load_historical_messages(split)

    for name, path in DEVELOPMENT_SUITES.items():

        reference_sets[name] = (
            load_development_messages(path)
        )

        source_hashes[
            "development/" + name
        ] = sha256_file(path)

    print()
    print("Evaluation input inventories:")

    for name, messages in reference_sets.items():

        print(name, len(messages))

    print()
    print("Checking evaluation-message overlap...")

    excluded, external_findings = audit_overlap(
        records,
        reference_sets,
    )

    eligible = []

    quarantined = []

    for row in records:

        pair_id = row["contrast_pair_id"]

        if pair_id in excluded:

            quarantined.append({
                "record": row,
                "quarantine_reason": (
                    "evaluation_message_similarity"
                ),
                "reference_sources": sorted(
                    excluded[pair_id]
                ),
            })

        else:

            eligible.append(row)

    if not eligible:

        raise RuntimeError(
            "No eligible training candidates remain"
        )

    validate_pairs(eligible)

    validate_overlap(
        eligible,
        historical,
    )

    print("Checking training-message similarity...")

    training_messages = load_historical_messages(
        "train"
    )

    _, training_findings = audit_overlap(
        eligible,
        {
            "historical_train": training_messages,
        },
    )

    print("Checking internal cross-pair similarity...")

    internal_findings = internal_similarity(
        eligible
    )

    report = {
        "audit_version": "v3-candidate-audit-0.1",
        "similarity_method": (
            "normalized exact message or token-set "
            "Jaccard similarity"
        ),
        "similarity_threshold": 0.85,
        "batch_counts": batch_counts,
        "source_sha256": source_hashes,
        "combined_candidates": len(records),
        "eligible_candidates": len(eligible),
        "quarantined_candidates": len(quarantined),
        "quarantined_pairs": len(excluded),
        "review_status": dict(Counter(
            row["review_status"]
            for row in eligible
        )),
        "intent_distribution": dict(Counter(
            row["target"]["primary_intent"]
            for row in eligible
        )),
        "disposition_distribution": dict(Counter(
            row["target"]["disposition"]
            for row in eligible
        )),
        "route_distribution": dict(Counter(
            row["expected_route"]
            for row in eligible
        )),
        "evaluation_overlap_findings": len(
            external_findings
        ),
        "historical_train_similarity_findings": len(
            training_findings
        ),
        "internal_similarity_findings": len(
            internal_findings
        ),
        "external_findings": external_findings,
        "training_findings": training_findings,
        "internal_findings": internal_findings,
    }

    if (
        len(eligible) + len(quarantined)
        != len(records)
    ):

        raise RuntimeError(
            "Candidate accounting mismatch"
        )

    report_payload = json.dumps(
        report,
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    ) + "\n"

    eligible_payload = "".join(
        json.dumps(
            row,
            ensure_ascii=False,
            allow_nan=False,
        ) + "\n"
        for row in eligible
    )

    quarantine_payload = "".join(
        json.dumps(
            row,
            ensure_ascii=False,
            allow_nan=False,
        ) + "\n"
        for row in quarantined
    )

    for path, payload in zip(
        outputs,
        (
            report_payload,
            eligible_payload,
            quarantine_payload,
        ),
    ):

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with path.open(
            "x",
            encoding="utf-8",
        ) as file:

            file.write(payload)

    print()
    print("=" * 75)
    print("COMBINED AUDIT RESULTS")

    summary = {
        key: value
        for key, value in report.items()
        if key not in {
            "source_sha256",
            "external_findings",
            "training_findings",
            "internal_findings",
        }
    }

    print(
        json.dumps(
            summary,
            indent=2,
        )
    )

    print()
    print("Audit:", args.output)
    print("Eligible:", args.eligible)
    print("Quarantine:", args.quarantine)

    print()
    print("Historical datasets modified: NO")
    print("Model calls: 0")
    print("Token length qualification: PENDING")
    print("COMBINED CANDIDATE AUDIT: COMPLETE")


if __name__ == "__main__":

    main()
