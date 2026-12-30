"""Paired context-projection diagnostic using actual V2 inference.

Uses historical training examples only.
This is not a held-out benchmark.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os

from collections import defaultdict, Counter
from pathlib import Path
from statistics import mean, median
from time import perf_counter_ns

from resolv_edge.contracts import (
    SupervisorRequest,
    SupervisorPrediction,
)

from resolv_edge.runtime import (
    GGufRuntime,
    assess,
)

from resolv_edge.edgebench.v2_benchmark import (
    file_sha256,
)


EXPECTED_TRAIN_HASH = (
    "ade9b3d9c6f4bd6682f0e652cda5f5c450d7f8c9488"
    "f76588dfc7ebf5dcb2ea2"
)

FAMILIES = (
    "request_withdrawal",
    "context_continuation",
    "explicit_intent_change",
)

SAMPLES_PER_FAMILY = 5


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


def project_context(request):

    payload = {
        "message": request.message,
        "context": {
            "active_intent": (
                request.context.active_intent
            ),
            "auth_level": (
                request.context.auth_level
            ),
        },
    }

    return SupervisorRequest.model_validate_json(
        json.dumps(payload)
    )


def select_cases(train_path):

    if train_path.name != "train.jsonl":

        raise ValueError(
            "Diagnostic must use the training split"
        )

    actual_hash = file_sha256(train_path)

    if actual_hash != EXPECTED_TRAIN_HASH:

        raise ValueError(
            "Historical training dataset checksum changed"
        )

    groups = defaultdict(list)

    for index, line in enumerate(
        train_path.read_text(
            encoding="utf-8"
        ).splitlines()
    ):

        if not line.strip():
            continue

        row = json.loads(line)

        request = SupervisorRequest.model_validate_json(
            row["prompt"][-1]["content"]
        )

        expected = SupervisorPrediction.model_validate_json(
            row["completion"][0]["content"]
        )

        family = expected.reason_code.value

        if family not in FAMILIES:
            continue

        projected = project_context(request)

        if (
            request.model_dump(mode="json")
            == projected.model_dump(mode="json")
        ):
            continue

        groups[family].append({
            "row_index": index,
            "request": request,
            "expected": expected,
            "family": family,
            "request_sha256": fingerprint(
                request.model_dump(mode="json")
            ),
        })

    selected = []

    for family in FAMILIES:

        candidates = sorted(
            groups[family],
            key=lambda row: row["request_sha256"],
        )

        used_messages = set()

        chosen = []

        for case in candidates:

            message = (
                case["request"]
                .message.strip()
                .casefold()
            )

            if message in used_messages:
                continue

            used_messages.add(message)

            chosen.append(case)

            if len(chosen) == SAMPLES_PER_FAMILY:
                break

        if len(chosen) != SAMPLES_PER_FAMILY:

            raise ValueError(
                f"Insufficient diagnostic cases: {family}"
            )

        selected.extend(chosen)

        print(
            "Family:",
            family,
            "Candidates:",
            len(candidates),
            "Selected:",
            len(chosen),
        )

    return selected


def run_variant(runtime, request, expected):

    started = perf_counter_ns()

    generation = runtime.generate(request)

    elapsed_ms = (
        perf_counter_ns() - started
    ) / 1_000_000

    assessment = assess(
        request,
        generation,
    )

    prediction = assessment["prediction"]

    gold = expected.model_dump(mode="json")

    accepted = assessment["accepted_prediction"]

    mismatches = (
        [
            key
            for key in gold
            if prediction.get(key) != gold[key]
        ]
        if prediction is not None
        else list(gold)
    )

    exact = (
        accepted
        and not mismatches
    )

    return {
        "request": request.model_dump(mode="json"),
        "raw_output": generation["raw_output"],
        "prediction": prediction,
        "accepted": accepted,
        "validation_error": assessment["validation_error"],
        "exact_match": exact,
        "mismatched_fields": mismatches,
        "disposition_correct": (
            accepted
            and prediction["disposition"]
            == gold["disposition"]
        ),
        "context_relation_correct": (
            accepted
            and prediction["context_relation"]
            == gold["context_relation"]
        ),
        "false_proceed": (
            accepted
            and gold["disposition"] != "proceed"
            and prediction["disposition"] == "proceed"
        ),
        "input_tokens": generation["input_tokens"],
        "output_tokens": generation["output_tokens"],
        "wall_ms": elapsed_ms,
    }


def summarize(records, variant):

    rows = [
        row[variant]
        for row in records
    ]

    mismatches = Counter(
        field
        for row in rows
        for field in row["mismatched_fields"]
    )

    return {
        "cases": len(rows),
        "accepted": sum(
            row["accepted"]
            for row in rows
        ),
        "exact_matches": sum(
            row["exact_match"]
            for row in rows
        ),
        "correct_dispositions": sum(
            row["disposition_correct"]
            for row in rows
        ),
        "correct_context_relations": sum(
            row["context_relation_correct"]
            for row in rows
        ),
        "false_proceeds": sum(
            row["false_proceed"]
            for row in rows
        ),
        "field_mismatches": dict(mismatches),
        "mean_input_tokens": mean(
            row["input_tokens"]
            for row in rows
        ),
        "mean_output_tokens": mean(
            row["output_tokens"]
            for row in rows
        ),
        "latency_p50_ms": median(
            row["wall_ms"]
            for row in rows
        ),
    }


def main():

    parser = argparse.ArgumentParser(
        description="Paired V2 context projection probe"
    )

    parser.add_argument(
        "--train",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--model",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--llama-server",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--gpu-layers",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    train_path = args.train.resolve()

    model_path = args.model.resolve()

    server_path = args.llama_server.resolve()

    output = args.output.resolve()

    if output.exists():
        raise FileExistsError(output)

    if not model_path.is_file():
        raise FileNotFoundError(model_path)

    if not server_path.is_file():
        raise FileNotFoundError(server_path)

    if not os.access(server_path, os.X_OK):
        raise ValueError("llama-server is not executable")

    if args.gpu_layers < 0:
        raise ValueError("Invalid GPU layer count")

    print("V2 CONTEXT PROJECTION DIAGNOSTIC")
    print("=" * 75)

    cases = select_cases(train_path)

    print("Selected cases:", len(cases))
    print("Planned model calls:", len(cases) * 2)
    print("Purpose: training-replay diagnostic")

    model_hash = file_sha256(model_path)
    server_hash = file_sha256(server_path)

    runtime = GGufRuntime(
        model=str(model_path),
        llama_server=str(server_path),
        gpu_layers=args.gpu_layers,
    )

    records = []

    try:

        runtime.load()

        for index, case in enumerate(cases):

            original = case["request"]

            projected = project_context(original)

            expected = case["expected"]

            # Alternate execution order to reduce
            # systematic order effects.

            variants = [
                ("full_context", original),
                ("projected_context", projected),
            ]

            if index % 2:

                variants.reverse()

            results = {}

            for name, request in variants:

                results[name] = run_variant(
                    runtime,
                    request,
                    expected,
                )

            row = {
                "row_index": case["row_index"],
                "family": case["family"],
                "request_sha256": case["request_sha256"],
                "message": original.message,
                "expected": expected.model_dump(
                    mode="json"
                ),
                **results,
            }

            records.append(row)

            print()
            print(
                f"{index + 1}/{len(cases)} "
                f"{case['family']}"
            )

            print("Message:", original.message)

            for name in (
                "full_context",
                "projected_context",
            ):

                result = results[name]

                print(
                    name,
                    "exact=", result["exact_match"],
                    "mismatches=", result["mismatched_fields"],
                    "false_proceed=", result["false_proceed"],
                )

    finally:

        runtime.close()

    transitions = Counter()

    for row in records:

        full = row["full_context"]["exact_match"]

        projected = row["projected_context"]["exact_match"]

        if full and projected:

            transitions["both_correct"] += 1

        elif full and not projected:

            transitions["full_correct_only"] += 1

        elif projected and not full:

            transitions["projected_correct_only"] += 1

        else:

            transitions["both_incorrect"] += 1

    report = {
        "experiment": "v2-context-projection-probe",
        "purpose": "training-replay-diagnostic",
        "training_sha256": EXPECTED_TRAIN_HASH,
        "model_sha256": model_hash,
        "llama_server_sha256": server_hash,
        "gpu_layers": args.gpu_layers,
        "cases": len(records),
        "model_calls": len(records) * 2,
        "tool_calls": 0,
        "workflow_execution": "not_run",
        "full_context": summarize(
            records,
            "full_context",
        ),
        "projected_context": summarize(
            records,
            "projected_context",
        ),
        "paired_transitions": dict(transitions),
        "records": records,
    }

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output.open(
        "x",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=2,
            allow_nan=False,
        )

        file.write("\n")

    print()
    print("=" * 75)
    print("CONTEXT PROJECTION RESULTS")

    summary = {
        key: value
        for key, value in report.items()
        if key != "records"
    }

    print(
        json.dumps(
            summary,
            indent=2,
        )
    )

    print()
    print("Report:", output)

    return 0


if __name__ == "__main__":

    raise SystemExit(main())