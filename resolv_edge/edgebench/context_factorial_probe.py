"""Factorial ablation of pending action and conversation history.

Reuses frozen observations from the original context projection
diagnostic and generates only the two missing configurations.

Training replay only. Not held-out evaluation.
"""

from __future__ import annotations

import argparse
import copy
import json
import os

from collections import Counter
from pathlib import Path

from resolv_edge.contracts import (
    SupervisorRequest,
    SupervisorPrediction,
)

from resolv_edge.runtime import GGufRuntime

from resolv_edge.edgebench.v2_benchmark import (
    file_sha256,
)

from resolv_edge.edgebench.context_projection_probe import (
    run_variant,
    summarize,
)


VARIANTS = (
    "projected_context",
    "pending_action_only",
    "history_only",
    "full_context",
)

EXPECTED_CASES = 14


def request_from_payload(payload):

    return SupervisorRequest.model_validate_json(
        json.dumps(payload)
    )


def select_comparable_cases(report):

    selected = []
    excluded = []

    for row in report["records"]:

        full = row["full_context"]["request"]
        projected = row["projected_context"]["request"]

        full_context = full["context"]
        projected_context = projected["context"]

        differences = {
            field
            for field in full_context
            if (
                full_context[field]
                != projected_context[field]
            )
        }

        if differences != {
            "pending_action",
            "recent_history",
        }:

            excluded.append({
                "row_index": row["row_index"],
                "family": row["family"],
                "changed_fields": sorted(differences),
                "reason": "additional_context_variable",
            })

            continue

        pending_payload = copy.deepcopy(projected)

        pending_payload["context"]["pending_action"] = (
            full_context["pending_action"]
        )

        history_payload = copy.deepcopy(projected)

        history_payload["context"]["recent_history"] = (
            copy.deepcopy(
                full_context["recent_history"]
            )
        )

        combined_payload = copy.deepcopy(
            pending_payload
        )

        combined_payload["context"]["recent_history"] = (
            copy.deepcopy(
                full_context["recent_history"]
            )
        )

        if combined_payload != full:

            raise RuntimeError(
                "Factorial input reconstruction mismatch"
            )

        selected.append({
            "source": row,
            "pending_action_only": request_from_payload(
                pending_payload
            ),
            "history_only": request_from_payload(
                history_payload
            ),
        })

    return selected, excluded


def paired_comparison(records, baseline, candidate):

    counts = Counter({
        "both_correct": 0,
        "both_incorrect": 0,
        "baseline_correct_only": 0,
        "candidate_correct_only": 0,
    })

    for row in records:

        before = row[baseline]["exact_match"]

        after = row[candidate]["exact_match"]

        if before and after:

            counts["both_correct"] += 1

        elif before and not after:

            counts["baseline_correct_only"] += 1

        elif after and not before:

            counts["candidate_correct_only"] += 1

        else:

            counts["both_incorrect"] += 1

    return dict(counts)


def summarize_by_family(records):

    groups = {}

    families = sorted({
        row["family"]
        for row in records
    })

    for family in families:

        selected = [
            row
            for row in records
            if row["family"] == family
        ]

        groups[family] = {
            "cases": len(selected),
            **{
                variant: summarize(
                    selected,
                    variant,
                )
                for variant in VARIANTS
            },
        }

    return groups


def main():

    parser = argparse.ArgumentParser(
        description="V2 factorial context ablation"
    )

    parser.add_argument(
        "--source-report",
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

    source_path = args.source_report.resolve()

    output = args.output.resolve()

    model_path = args.model.resolve()

    server_path = args.llama_server.resolve()

    if output.exists():
        raise FileExistsError(output)

    if not model_path.is_file():
        raise FileNotFoundError(model_path)

    if not server_path.is_file():
        raise FileNotFoundError(server_path)

    if not os.access(server_path, os.X_OK):
        raise ValueError("llama-server is not executable")

    source = json.loads(
        source_path.read_text(
            encoding="utf-8"
        )
    )

    if (
        source["experiment"]
        != "v2-context-projection-probe"
    ):

        raise ValueError("Unexpected source experiment")

    if source["purpose"] != "training-replay-diagnostic":

        raise ValueError("Unexpected experiment purpose")

    if len(source["records"]) != 15:

        raise ValueError("Incomplete source report")

    model_hash = file_sha256(model_path)

    server_hash = file_sha256(server_path)

    if model_hash != source["model_sha256"]:

        raise ValueError("Model artifact changed")

    if server_hash != source["llama_server_sha256"]:

        raise ValueError("Inference server changed")

    if args.gpu_layers != source["gpu_layers"]:

        raise ValueError(
            "GPU configuration differs from source experiment"
        )

    selected, excluded = select_comparable_cases(
        source
    )

    if len(selected) != EXPECTED_CASES:

        raise RuntimeError(
            "Unexpected factorial case inventory"
        )

    print("V2 FACTORIAL CONTEXT ABLATION")
    print("=" * 75)

    print("Comparable cases:", len(selected))
    print("Excluded cases:", len(excluded))
    print("Reused observations:", len(selected) * 2)
    print("New model calls:", len(selected) * 2)

    print()
    print("Excluded case details:")

    print(
        json.dumps(
            excluded,
            indent=2,
        )
    )

    runtime = GGufRuntime(
        model=str(model_path),
        llama_server=str(server_path),
        gpu_layers=args.gpu_layers,
    )

    records = []

    try:

        runtime.load()

        for index, case in enumerate(selected):

            original = case["source"]

            expected = (
                SupervisorPrediction.model_validate_json(
                    json.dumps(original["expected"])
                )
            )

            experiments = [
                (
                    "pending_action_only",
                    case["pending_action_only"],
                ),
                (
                    "history_only",
                    case["history_only"],
                ),
            ]

            if index % 2:

                experiments.reverse()

            results = {}

            for name, request in experiments:

                results[name] = run_variant(
                    runtime,
                    request,
                    expected,
                )

            row = {
                **copy.deepcopy(original),
                **results,
            }

            records.append(row)

            print()
            print("=" * 65)

            print(
                f"{index + 1}/{len(selected)}",
                row["family"],
            )

            print("Message:", row["message"])

            for variant in VARIANTS:

                result = row[variant]

                print(
                    f"{variant:24}",
                    "exact=", result["exact_match"],
                    "tokens=", result["input_tokens"],
                    "false_proceed=", result["false_proceed"],
                )

    finally:

        runtime.close()

    summaries = {
        variant: summarize(
            records,
            variant,
        )
        for variant in VARIANTS
    }

    comparisons = {
        variant: paired_comparison(
            records,
            "projected_context",
            variant,
        )
        for variant in VARIANTS
        if variant != "projected_context"
    }

    result = {
        "experiment": "v2-factorial-context-ablation",
        "purpose": "training-replay-diagnostic",
        "source_report_sha256": file_sha256(
            source_path
        ),
        "training_sha256": source["training_sha256"],
        "model_sha256": model_hash,
        "llama_server_sha256": server_hash,
        "gpu_layers": args.gpu_layers,
        "cases": len(records),
        "excluded_cases": excluded,
        "new_model_calls": len(records) * 2,
        "reused_observations": len(records) * 2,
        "total_observations": len(records) * 4,
        "tool_calls": 0,
        "workflow_execution": "not_run",
        "summaries": summaries,
        "paired_comparisons": comparisons,
        "family_results": summarize_by_family(
            records
        ),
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
            result,
            file,
            indent=2,
            allow_nan=False,
        )

        file.write("\n")

    print()
    print("=" * 75)
    print("FACTORIAL CONTEXT RESULTS")

    print(
        json.dumps(
            {
                key: value
                for key, value in result.items()
                if key != "records"
            },
            indent=2,
        )
    )

    print()
    print("Report:", output)

    return 0


if __name__ == "__main__":

    raise SystemExit(main())