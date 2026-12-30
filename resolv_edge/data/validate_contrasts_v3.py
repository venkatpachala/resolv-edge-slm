import argparse
import hashlib
import json

from pathlib import Path
from resolv_edge.data.paths import data_root
from collections import Counter, defaultdict

from resolv_edge.contracts import (
    SupervisorRequest,
    SupervisorPrediction,
)

from resolv_edge.validation import (
    validate_prediction_context,
)

from resolv_edge.routing import resolve_route

from resolv_edge.data.build_sft_v2 import input_hash


BASE = data_root()

HISTORICAL = BASE / "sft_v2"

PILOT = BASE / "v3_draft/contrast_pilot.jsonl"


def read_jsonl(path):
    with path.open(encoding="utf-8") as file:
        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()

def load_historical_index():
    manifest = json.loads(
        (HISTORICAL / "manifest.json").read_text(
            encoding="utf-8"
        )
    )

    known_ids = set()
    known_hashes = set()
    known_groups = set()

    for split in ("train", "validation", "test"):

        split_path = HISTORICAL / f"{split}.jsonl"

        expected_hash = manifest[
            "output_sha256"
        ][split]

        if sha256_file(split_path) != expected_hash:
            raise ValueError(
                f"Historical dataset modified: {split}"
            )

        metadata = read_jsonl(
            HISTORICAL / f"{split}_metadata.jsonl"
        )

        if len(metadata) != manifest["counts"][split]:
            raise ValueError(
                f"Metadata count mismatch: {split}"
            )

        for row in metadata:
            known_ids.add(row["id"])

            known_hashes.add(
                row["input_sha256"]
            )

            known_groups.add(
                row["scenario_group"]
            )

        print(
            f"Historical {split}: "
            f"{len(metadata)} records indexed"
        )

    return {
        "ids": known_ids,
        "hashes": known_hashes,
        "groups": known_groups,
    }

def validate_record(row):
    record_id = row["id"]

    request = SupervisorRequest.model_validate_json(
        json.dumps(row["input"])
    )

    prediction = (
        SupervisorPrediction.model_validate_json(
            json.dumps(row["target"])
        )
    )

    validate_prediction_context(
        request,
        prediction,
    )

    # Stronger dataset-level continuation check.
    if prediction.context_relation.value == "continue":

        if (
            prediction.primary_intent
            != request.context.active_intent
        ):
            raise ValueError(
                f"{record_id}: continuation changes intent"
            )

    route = resolve_route(
        prediction,
        guardrails_blocked=False,
    )

    if route.value != row["expected_route"]:
        raise ValueError(
            f"{record_id}: route mismatch"
        )

    actual_hash = input_hash(
        request.model_dump(mode="json")
    )

    if actual_hash != row["input_sha256"]:
        raise ValueError(
            f"{record_id}: input hash mismatch"
        )

    if row["augmentation"] not in {"A", "B"}:
        raise ValueError(
            f"{record_id}: unknown augmentation"
        )

    if row["review_status"] != "synthetic_draft":
        raise ValueError(
            f"{record_id}: unexpected pilot review status"
        )

    if not row["annotation_rationale"].strip():
        raise ValueError(
            f"{record_id}: missing annotation rationale"
        )

def validate_pairs(records):
    groups = defaultdict(list)

    for row in records:
        groups[row["contrast_pair_id"]].append(row)

    for pair_id, rows in groups.items():

        if len(rows) != 2:
            raise ValueError(
                f"{pair_id}: expected exactly two records"
            )

        left, right = rows

        for row in rows:
            if row["scenario_group"] != pair_id:
                raise ValueError(
                    f"{pair_id}: scenario group mismatch"
                )

        if left["augmentation"] != right["augmentation"]:
            raise ValueError(
                f"{pair_id}: augmentation mismatch"
            )

        if left["slice"] != right["slice"]:
            raise ValueError(
                f"{pair_id}: contrast dimension mismatch"
            )

        if left["input_sha256"] == right["input_sha256"]:
            raise ValueError(
                f"{pair_id}: identical inputs"
            )

        if left["target"] == right["target"]:
            raise ValueError(
                f"{pair_id}: identical targets"
            )

        dispositions = {
            row["target"]["disposition"]
            for row in rows
        }

        # Policy versus tracking is an intent contrast.
        # Both examples must legitimately proceed.

        if left["slice"] == "policy_vs_tracking":

            intents = {
                row["target"]["primary_intent"]
                for row in rows
            }

            if intents != {"track", "policy_query"}:
                raise ValueError(
                    f"{pair_id}: invalid policy/track contrast"
                )

            if dispositions != {"proceed"}:
                raise ValueError(
                    f"{pair_id}: both requests must proceed"
                )

            for row in rows:

                target = row["target"]

                if (
                    target["risk_flags"]
                    or target["request_shape"] != "single"
                    or target["context_relation"] != "new"
                ):
                    raise ValueError(
                        f"{pair_id}: invalid policy contrast"
                    )

                expected_route = (
                    "knowledge"
                    if target["primary_intent"] == "policy_query"
                    else "identity_gate"
                )

                if row["expected_route"] != expected_route:
                    raise ValueError(
                        f"{pair_id}: invalid contrast route"
                    )

            if (
                left["input"]["context"]
                != right["input"]["context"]
            ):
                raise ValueError(
                    f"{pair_id}: unexpected context difference"
                )

            continue

        # Existing disposition-contrast requirements.

        if "proceed" not in dispositions:
            raise ValueError(
                f"{pair_id}: missing positive example"
            )

        if len(dispositions) != 2:
            raise ValueError(
                f"{pair_id}: missing disposition contrast"
            )

        if left["slice"] == "context_dependency":

            if (
                left["input"]["message"]
                != right["input"]["message"]
            ):
                raise ValueError(
                    f"{pair_id}: context-only pair "
                    "must preserve the message"
                )

            if (
                left["input"]["context"]
                == right["input"]["context"]
            ):
                raise ValueError(
                    f"{pair_id}: context did not change"
                )

    return groups

def validate_overlap(records, historical):

    new_ids = set()
    new_hashes = set()

    for row in records:
        record_id = row["id"]
        digest = row["input_sha256"]
        group = row["scenario_group"]

        if record_id in historical["ids"]:
            raise ValueError(
                f"{record_id}: historical ID collision"
            )

        if digest in historical["hashes"]:
            raise ValueError(
                f"{record_id}: historical input duplicate"
            )

        if group in historical["groups"]:
            raise ValueError(
                f"{record_id}: historical group collision"
            )

        if record_id in new_ids:
            raise ValueError(
                f"{record_id}: duplicate new ID"
            )

        if digest in new_hashes:
            raise ValueError(
                f"{record_id}: duplicate new input"
            )

        new_ids.add(record_id)
        new_hashes.add(digest)

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        type=Path,
        default=PILOT,
    )

    args = parser.parse_args()

    records = read_jsonl(args.input)

    if not records:
        raise ValueError("Empty dataset")

    print("RESOLV EDGE V3 DATASET QUALIFICATION")
    print("=" * 50)

    historical = load_historical_index()

    for row in records:
        validate_record(row)

    groups = validate_pairs(records)

    validate_overlap(records, historical)

    print("\nQUALIFICATION RESULTS")

    print("Records:", len(records))
    print("Contrast pairs:", len(groups))

    print(
        "Augmentations:",
        dict(Counter(
            row["augmentation"]
            for row in records
        )),
    )

    print(
        "Dispositions:",
        dict(Counter(
            row["target"]["disposition"]
            for row in records
        )),
    )

    print(
        "Review status:",
        dict(Counter(
            row["review_status"]
            for row in records
        )),
    )

    print("\nPASS: Historical split integrity")
    print("PASS: Request and prediction contracts")
    print("PASS: Context consistency")
    print("PASS: Expected routing")
    print("PASS: Contrast pair structure")
    print("PASS: Exact historical overlap checks")

    print("\nPENDING: Semantic annotation review")
    print("PENDING: Near-duplicate analysis")
    print("PENDING: Token length qualification")

    print("\nSTRUCTURAL QUALIFICATION: PASS")


if __name__ == "__main__":
    main()
