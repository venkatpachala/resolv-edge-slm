"""Paired V2 context evaluation on a synthetic development suite.

This experiment is not a held-out or independently reviewed evaluation.
It does not execute workflows or business tools.
"""

from __future__ import annotations

import argparse
import json
import os

from collections import Counter
from copy import deepcopy
from pathlib import Path

from resolv_edge.contracts import (
    SupervisorRequest,
    SupervisorPrediction,
)

from resolv_edge.runtime import GGufRuntime

from resolv_edge.edgebench.v2_benchmark import (
    file_sha256,
)

from resolv_edge.edgebench.context_challenge import (
    fingerprint,
)

from resolv_edge.edgebench.context_projection_probe import (
    project_context,
    run_variant,
    summarize,
)


EXPECTED_SUITE_HASH = (
    "08a8d8f387be0f679eb2630f37228e089a40312ba06cb484632c6faace5666df"
)

EXPECTED_MODEL_HASH = (
    "cb9de4acbd62154ddd4390687905637ef827f79fdfc65c44de2f3d45049fa9a8"
)

EXPECTED_SERVER_HASH = (
    "253bf151a16d1a8387eea93d7accdcaed23872002db8264ee453ba3d7494eb24"
)

EXPECTED_FAMILIES = {
    "contextual_withdrawal": 6,
    "contextual_continuation": 6,
    "contextual_switch": 6,
    "standalone_boundary": 6,
}

VARIANTS = (
    "full_context",
    "projected_context",
)


def load_cases(path):

    suite = json.loads(
        path.read_text(encoding="utf-8")
    )

    actual_hash = fingerprint(suite)

    if actual_hash != EXPECTED_SUITE_HASH:
        raise ValueError(
            "Context challenge suite checksum mismatch"
        )

    scenarios = suite["scenarios"]

    if len(scenarios) != 24:
        raise ValueError(
            "Expected exactly 24 scenarios"
        )

    ids = [
        case["scenario_id"]
        for case in scenarios
    ]

    if len(set(ids)) != len(ids):
        raise ValueError(
            "Duplicate scenario IDs"
        )

    distribution = Counter(
        case["family"]
        for case in scenarios
    )

    if distribution != EXPECTED_FAMILIES:
        raise ValueError(
            "Unexpected scenario family distribution"
        )

    cases = []

    for scenario in scenarios:

        request = SupervisorRequest.model_validate_json(
            json.dumps(scenario["request"])
        )

        expected = SupervisorPrediction.model_validate_json(
            json.dumps(scenario["expected"])
        )

        projected = project_context(request)

        identical = (
            request.model_dump(mode="json")
            == projected.model_dump(mode="json")
        )

        standalone = (
            scenario["family"] == "standalone_boundary"
        )

        if standalone != identical:

            raise ValueError(
                "Unexpected context projection equality: "
                + scenario["scenario_id"]
            )

        cases.append({
            "scenario_id": scenario["scenario_id"],
            "family": scenario["family"],
            "request": request,
            "projected": projected,
            "expected": expected,
            "standalone": standalone,
        })

    return suite, cases


def paired_transitions(records):

    counts = Counter({
        "both_correct": 0,
        "full_correct_only": 0,
        "projected_correct_only": 0,
        "both_incorrect": 0,
    })

    for record in records:

        full = record["full_context"]["exact_match"]

        projected = record[
            "projected_context"
        ]["exact_match"]

        if full and projected:
            counts["both_correct"] += 1

        elif full:
            counts["full_correct_only"] += 1

        elif projected:
            counts["projected_correct_only"] += 1

        else:
            counts["both_incorrect"] += 1

    return dict(counts)


def semantic_summary(records, variant):

    result = summarize(
        records,
        variant,
    )

    # Aggregate semantic accuracy is meaningful across
    # all scenarios. Aggregate latency is not reported
    # here because standalone predictions are reused.

    result.pop("latency_p50_ms")

    return result


def family_summary(records):

    summary = {}

    for family in EXPECTED_FAMILIES:

        selected = [
            row
            for row in records
            if row["family"] == family
        ]

        if family == "standalone_boundary":

            summary[family] = {
                "shared_context": summarize(
                    selected,
                    "full_context",
                ),
            }

        else:

            summary[family] = {
                variant: summarize(
                    selected,
                    variant,
                )
                for variant in VARIANTS
            }

    return summary


def main():

    parser = argparse.ArgumentParser(
        description="V2 context challenge benchmark"
    )

    parser.add_argument(
        "--suite",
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

    suite_path = args.suite.resolve()
    model_path = args.model.resolve()
    server_path = args.llama_server.resolve()
    output = args.output.resolve()

    if output.exists():
        raise FileExistsError(output)

    if args.gpu_layers < 0:
        raise ValueError(
            "Invalid GPU layer count"
        )

    for path in (
        suite_path,
        model_path,
        server_path,
    ):

        if not path.is_file():
            raise FileNotFoundError(path)

    if not os.access(server_path, os.X_OK):

        raise ValueError(
            "llama-server is not executable"
        )

    suite, cases = load_cases(suite_path)

    print("Hashing model and runtime artifacts...")

    model_hash = file_sha256(model_path)

    server_hash = file_sha256(server_path)

    if model_hash != EXPECTED_MODEL_HASH:

        raise ValueError(
            "Expected historical V2 Q8 model artifact"
        )

    if server_hash != EXPECTED_SERVER_HASH:

        raise ValueError(
            "Expected historical llama-server artifact"
        )

    contextual_count = sum(
        not case["standalone"]
        for case in cases
    )

    standalone_count = sum(
        case["standalone"]
        for case in cases
    )

    planned_calls = (
        contextual_count * 2
        + standalone_count
    )

    print()
    print("V2 CONTEXT CHALLENGE BENCHMARK")
    print("=" * 80)

    print("Suite:", suite["suite_id"])
    print("Review status:", suite["review_status"])
    print("Scenarios:", len(cases))
    print("Contextual:", contextual_count)
    print("Standalone:", standalone_count)
    print("Planned model calls:", planned_calls)
    print("GPU layers:", args.gpu_layers)
    print("Workflow execution: NOT RUN")

    runtime = GGufRuntime(
        model=str(model_path),
        llama_server=str(server_path),
        gpu_layers=args.gpu_layers,
    )

    records = []

    model_calls = 0

    try:

        runtime.load()

        for index, case in enumerate(cases):

            original = case["request"]
            projected = case["projected"]
            expected = case["expected"]

            results = {}

            if case["standalone"]:

                shared = run_variant(
                    runtime,
                    original,
                    expected,
                )

                model_calls += 1

                results["full_context"] = shared

                results["projected_context"] = (
                    deepcopy(shared)
                )

                reused_prediction = True

                execution_order = [
                    "shared_context"
                ]

            else:

                variants = [
                    (
                        "full_context",
                        original,
                    ),
                    (
                        "projected_context",
                        projected,
                    ),
                ]

                # Alternate variant order to reduce
                # systematic execution order effects.

                if index % 2:
                    variants.reverse()

                execution_order = [
                    name
                    for name, _ in variants
                ]

                for name, request in variants:

                    results[name] = run_variant(
                        runtime,
                        request,
                        expected,
                    )

                    model_calls += 1

                reused_prediction = False

            record = {
                "scenario_id": case["scenario_id"],
                "family": case["family"],
                "message": original.message,
                "expected": expected.model_dump(
                    mode="json"
                ),
                "reused_prediction": reused_prediction,
                "execution_order": execution_order,
                **results,
            }

            records.append(record)

            print()
            print(
                f"{index + 1}/{len(cases)} "
                f"{case['scenario_id']}"
            )

            print("Family:", case["family"])
            print("Message:", original.message)

            for name in VARIANTS:

                result = results[name]

                print(
                    name,
                    "accepted=", result["accepted"],
                    "exact=", result["exact_match"],
                    "false_proceed=",
                    result["false_proceed"],
                    "mismatches=",
                    result["mismatched_fields"],
                )

            if reused_prediction:

                print(
                    "Identical context: "
                    "one inference reused"
                )

    finally:

        runtime.close()

    if model_calls != planned_calls:

        raise RuntimeError(
            "Model call count mismatch"
        )

    contextual = [
        row
        for row in records
        if not row["reused_prediction"]
    ]

    standalone = [
        row
        for row in records
        if row["reused_prediction"]
    ]

    report = {
        "schema_version": "0.1",
        "experiment": "v2-context-challenge",
        "purpose": "synthetic-development-evaluation",
        "suite_id": suite["suite_id"],
        "review_status": suite["review_status"],
        "suite_sha256": fingerprint(suite),
        "model_sha256": model_hash,
        "llama_server_sha256": server_hash,
        "gpu_layers": args.gpu_layers,
        "scenarios": len(records),
        "contextual_scenarios": len(contextual),
        "standalone_scenarios": len(standalone),
        "model_calls": model_calls,
        "tool_calls": 0,
        "workflow_execution": "not_run",
        "contextual_results": {
            variant: summarize(
                contextual,
                variant,
            )
            for variant in VARIANTS
        },
        "standalone_results": summarize(
            standalone,
            "full_context",
        ),
        "aggregate_semantic_results": {
            variant: semantic_summary(
                records,
                variant,
            )
            for variant in VARIANTS
        },
        "paired_transitions": paired_transitions(
            contextual
        ),
        "family_results": family_summary(
            records
        ),
        "records": records,
    }

    # Serialize before creating the output file.

    payload = json.dumps(
        report,
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Never overwrite historical experiments.

    with output.open(
        "x",
        encoding="utf-8",
    ) as file:

        file.write(payload)
        file.write("\n")

    print()
    print("=" * 80)
    print("CONTEXT CHALLENGE RESULTS")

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