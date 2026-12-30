
"""Build and qualify the Resolv Edge V3 SFT dataset."""

import argparse
import hashlib
import json
import shutil
import tempfile

from collections import Counter
from pathlib import Path
from resolv_edge.data.paths import data_root, benchmark_root
from statistics import median, mean


from resolv_edge.data.build_sft_dataset import SYSTEM

from resolv_edge.data.build_sft_v2 import input_hash

from resolv_edge.data.validate_contrasts_v3 import (
    validate_record,
    validate_pairs,
    validate_overlap,
    load_historical_index,
)



BASE = data_root()

V2 = BASE / "sft_v2"
DRAFT = BASE / "v3_draft"

SPLITS = ("train", "validation", "test")

BATCHES = {
    "qualified_pilot.jsonl": 6,
    "batch_a_001_qualified.jsonl": 16,
    "batch_b_001_auto_qualified.jsonl": 116,
    "batch_c_001_auto_qualified.jsonl": 80,
    "batch_d_001_auto_qualified.jsonl": 60,
    "batch_e_001_auto_qualified.jsonl": 80,
    "batch_f_001_auto_qualified.jsonl": 120,
}

EXPECTED_V2_HASHES = {
    "train": "ade9b3d9c6f4bd6682f0e652cda5f5c450d7f8c9488f76588dfc7ebf5dcb2ea2",
    "validation": "c1696acbe7145995869ff6cb4cfbd4fa3f9888ca214ed3e05450e4a23482ee1d",
    "test": "352c0dce55826bca2d7ba681fb09dd19ace8d169096ec3e665cf5b716c7bbe67",
}


def compact(value):
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def read_jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]


def append_jsonl(destination, original, rows):

    data = original.read_bytes()

    with destination.open("xb") as file:

        file.write(data)

        if data and not data.endswith(b"\n"):
            file.write(b"\n")

        for row in rows:
            file.write(
                (compact(row) + "\n").encode("utf-8")
            )


def verify_parent():

    manifest = json.loads(
        (V2 / "manifest.json").read_text()
    )

    assert manifest["dataset_version"] == "sft_v2"

    assert manifest["counts"] == {
        "train": 1400,
        "validation": 150,
        "test": 200,
    }

    for split in SPLITS:

        path = V2 / f"{split}.jsonl"

        digest = sha256(path)

        assert digest == EXPECTED_V2_HASHES[split]
        assert digest == manifest["output_sha256"][split]

        print(f"PASS: Historical {split} integrity")

    return manifest


def qualified_candidates(path, audit_path):

    candidates = read_jsonl(path)

    assert len(candidates) == 478

    original = {}

    for filename, expected_count in BATCHES.items():

        rows = read_jsonl(DRAFT / filename)

        assert len(rows) == expected_count

        for row in rows:

            if row["id"] in original:
                raise ValueError("Duplicate batch ID")

            original[row["id"]] = row

    candidate_index = {
        row["id"]: row
        for row in candidates
    }

    assert len(candidate_index) == len(candidates)

    assert candidate_index == original

    for row in candidates:

        if row["review_status"] not in {
            "owner_assisted_reviewed",
            "automated_reviewed",
        }:
            raise ValueError(
                f"Unqualified record: {row['id']}"
            )

        # The historical validator expects draft schema.
        # Validate a temporary projection without altering
        # the actual qualified annotation or provenance.

        validation_record = {
            **row,
            "review_status": "synthetic_draft",
        }

        validate_record(validation_record)

    groups = validate_pairs(candidates)

    assert len(groups) == 239

    validate_overlap(
        candidates,
        load_historical_index(),
    )

    review_counts = Counter(
        row["review_status"]
        for row in candidates
    )

    assert review_counts == {
        "owner_assisted_reviewed": 22,
        "automated_reviewed": 456,
    }

    audit = json.loads(audit_path.read_text())

    findings = audit["internal_findings"]

    assert len(findings) == 17

    for finding in findings:

        left = candidate_index[finding["left_id"]]
        right = candidate_index[finding["right_id"]]

        assert left["id"].startswith("v3-d-")
        assert right["id"].startswith("v3-d-")

        assert left["input"] != right["input"]

    print("PASS: Qualified batch inventory")
    print("PASS: Contrast pair integrity")
    print("PASS: Annotation provenance")
    print("PASS: Internal similarity inventory")

    return candidates, review_counts


def historical_indexes():

    metadata = {}

    input_hashes = set()
    record_ids = set()

    groups = {}

    for split in SPLITS:

        rows = read_jsonl(
            V2 / f"{split}_metadata.jsonl"
        )

        metadata[split] = rows

        assert len(rows) == {
            "train": 1400,
            "validation": 150,
            "test": 200,
        }[split]

        for row in rows:

            digest = row["input_sha256"]
            record_id = row["id"]
            group = row["scenario_group"]

            assert digest not in input_hashes
            assert record_id not in record_ids

            if group in groups:
                assert groups[group] == split

            input_hashes.add(digest)
            record_ids.add(record_id)

            groups[group] = split

    train = read_jsonl(V2 / "train.jsonl")

    for row, meta in zip(
        train,
        metadata["train"],
        strict=True,
    ):

        request = json.loads(
            row["prompt"][-1]["content"]
        )

        assert input_hash(request) == meta["input_sha256"]

        assert row["prompt"][0]["content"] == SYSTEM

    return metadata, input_hashes, record_ids, groups


def convert_candidates(candidates):

    metadata, hashes, ids, groups = historical_indexes()

    train_rows = []
    metadata_rows = []

    for row in candidates:

        record_id = row["id"]
        digest = input_hash(row["input"])
        group = row["scenario_group"]

        assert digest == row["input_sha256"]
        assert digest not in hashes
        assert record_id not in ids

        if group in groups:
            assert groups[group] == "train"

        hashes.add(digest)
        ids.add(record_id)

        groups[group] = "train"

        train_rows.append({
            "prompt": [
                {
                    "role": "system",
                    "content": SYSTEM,
                },
                {
                    "role": "user",
                    "content": compact(row["input"]),
                },
            ],
            "completion": [
                {
                    "role": "assistant",
                    "content": compact(row["target"]),
                },
            ],
        })

        metadata_rows.append({
            "id": record_id,
            "source": row["source"],
            "scenario_group": group,
            "slice": row["slice"],
            "input_sha256": digest,
            "contrast_pair_id": row["contrast_pair_id"],
            "review_status": row["review_status"],
            "review_provenance": row["review_provenance"],
            "annotation_changed": row["annotation_changed"],
        })

    return train_rows, metadata_rows, metadata


def token_statistics(samples):

    lengths = []
    supervised = []

    for sample in samples:

        ids = sample["input_ids"]
        labels = sample["labels"]

        assert len(ids) == len(labels)

        count = sum(
            label != -100
            for label in labels
        )

        assert 0 < count < len(labels)

        prefix_length = len(labels) - count

        assert labels[:prefix_length] == (
            [-100] * prefix_length
        )

        assert labels[prefix_length:] == ids[prefix_length:]

        lengths.append(len(ids))
        supervised.append(count)

    return {
        "samples": len(samples),
        "min_sequence_tokens": min(lengths),
        "max_sequence_tokens": max(lengths),
        "median_sequence_tokens": median(lengths),
        "mean_sequence_tokens": round(mean(lengths), 2),
        "mean_supervised_tokens": round(mean(supervised), 2),
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--tokenizer",
        required=True,
    )

    parser.add_argument(
        "--max-length",
        type=int,
        default=512,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=BASE / "sft_v3",
    )

    parser.add_argument(
        "--eligible",
        type=Path,
        default=DRAFT / "combined_eligible_001.jsonl",
    )

    parser.add_argument(
        "--audit",
        type=Path,
        default=benchmark_root() / "analysis/v3-candidate-audit-001.json",
    )

    args = parser.parse_args()

    from transformers import AutoTokenizer
    from resolv_edge.training.dataset import SupervisorSFTDataset

    output = args.output.resolve()

    if output.exists():
        raise FileExistsError(output)

    print("RESOLV EDGE SFT V3 BUILD")
    print("=" * 75)

    parent = verify_parent()

    candidates, review_counts = qualified_candidates(
        args.eligible,
        args.audit,
    )

    rows, new_meta, old_meta = convert_candidates(
        candidates
    )

    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer,
        local_files_only=True,
    )

    print("PASS: Local tokenizer loaded")

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with tempfile.TemporaryDirectory(
        prefix=".sft-v3-build-",
        dir=output.parent,
    ) as temporary:

        stage = Path(temporary) / "dataset"
        stage.mkdir()

        append_jsonl(
            stage / "train.jsonl",
            V2 / "train.jsonl",
            rows,
        )

        append_jsonl(
            stage / "train_metadata.jsonl",
            V2 / "train_metadata.jsonl",
            new_meta,
        )

        for split in ("validation", "test"):

            for suffix in (".jsonl", "_metadata.jsonl"):

                filename = split + suffix

                shutil.copyfile(
                    V2 / filename,
                    stage / filename,
                )

                assert sha256(stage / filename) == sha256(
                    V2 / filename
                )

        assert (stage / "train.jsonl").read_bytes().startswith(
            (V2 / "train.jsonl").read_bytes()
        )

        assert len(
            read_jsonl(stage / "train.jsonl")
        ) == 1878

        print()
        print("Qualifying training tokens...")

        train_dataset = SupervisorSFTDataset(
            stage / "train.jsonl",
            tokenizer,
            max_length=args.max_length,
        )

        validation_dataset = SupervisorSFTDataset(
            stage / "validation.jsonl",
            tokenizer,
            max_length=args.max_length,
        )

        assert len(train_dataset) == 1878
        assert len(validation_dataset) == 150

        stats = {
            "historical_train": token_statistics(
                train_dataset.samples[:1400]
            ),
            "v3_additions": token_statistics(
                train_dataset.samples[1400:]
            ),
            "combined_train": token_statistics(
                train_dataset.samples
            ),
            "validation": token_statistics(
                validation_dataset.samples
            ),
        }

        manifest = {
            "dataset_version": "sft_v3",
            "prompt_version": parent["prompt_version"],
            "parent_dataset": "sft_v2",
            "parent_manifest_sha256": sha256(
                V2 / "manifest.json"
            ),
            "parent_train_sha256": EXPECTED_V2_HASHES["train"],
            "counts": {
                "train": 1878,
                "validation": 150,
                "test": 200,
            },
            "added_records": 478,
            "added_contrast_pairs": 239,
            "added_review_status": dict(review_counts),
            "review_status": {
                "train": dict(Counter(
                    row["review_status"]
                    for row in old_meta["train"] + new_meta
                )),
                "validation": dict(Counter(
                    row["review_status"]
                    for row in old_meta["validation"]
                )),
                "test": dict(Counter(
                    row["review_status"]
                    for row in old_meta["test"]
                )),
            },
            "source_sha256": {
                "eligible": sha256(args.eligible),
                "candidate_audit": sha256(args.audit),
                "qualified_batches": {
                    name: sha256(DRAFT / name)
                    for name in BATCHES
                },
            },
            "output_sha256": {
                split: sha256(
                    stage / f"{split}.jsonl"
                )
                for split in SPLITS
            },
            "metadata_sha256": {
                split: sha256(
                    stage / f"{split}_metadata.jsonl"
                )
                for split in SPLITS
            },
            "validation_unchanged": True,
            "test_unchanged": True,
            "test_tokenization_performed": False,
            "tokenizer": {
                "source": args.tokenizer,
                "max_length": args.max_length,
                "eos_token_id": tokenizer.eos_token_id,
                "chat_template_sha256": hashlib.sha256(
                    tokenizer.chat_template.encode("utf-8")
                ).hexdigest(),
                "silent_truncation": False,
            },
            "token_statistics": stats,
            "internal_similarity_review": {
                "findings": 17,
                "decision": "retain_controlled_variations",
                "limitation": "Template similarity remains within Batch D.",
            },
            "independent_semantic_review": False,
        }

        (stage / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n",
            encoding="utf-8",
        )

        verify_parent()

        if output.exists():
            raise FileExistsError(output)

        stage.rename(output)

    print()
    print("=" * 75)

    print(json.dumps(stats, indent=2))

    print()
    print("Historical training records: 1400")
    print("New training records: 478")
    print("Total training records: 1878")
    print("Validation records: 150")
    print("Test records: 200")

    print("Historical datasets modified: NO")
    print("Silent truncation: NO")
    print("New model inference calls: 0")

    print("Output:", output)

    print()
    print("SFT V3 DATASET QUALIFICATION: PASS")


if __name__ == "__main__":
    main()
