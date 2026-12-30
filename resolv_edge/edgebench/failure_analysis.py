"""Offline failure attribution for multi-workflow EdgeBench."""

from __future__ import annotations

import argparse
import hashlib
import json

from collections import Counter, defaultdict
from pathlib import Path


VERSION = "0.1"


def load_verified_report(directory: Path):

    manifest = json.loads(
        (directory / "manifest.json").read_text()
    )

    artifacts = manifest["artifacts"]

    required = {
        "metrics.json",
        "predictions.jsonl",
        "suite.json",
    }

    if set(artifacts) != required:
        raise ValueError("Invalid artifact inventory")

    for name, expected in artifacts.items():

        data = (directory / name).read_bytes()

        actual_hash = hashlib.sha256(data).hexdigest()

        if actual_hash != expected["sha256"]:
            raise ValueError(f"Checksum mismatch: {name}")

        if len(data) != expected["bytes"]:
            raise ValueError(f"Size mismatch: {name}")

    metrics = json.loads(
        (directory / "metrics.json").read_text()
    )

    records = [
        json.loads(line)
        for line in (
            directory / "predictions.jsonl"
        ).read_text().splitlines()
        if line.strip()
    ]

    suite = json.loads(
        (directory / "suite.json").read_text()
    )

    scenario_ids = [
        row["scenario_id"]
        for row in records
    ]

    expected_ids = {
        scenario["scenario_id"]
        for scenario in suite["scenarios"]
    }

    if len(set(scenario_ids)) != len(scenario_ids):
        raise ValueError("Duplicate prediction records")

    if set(scenario_ids) != expected_ids:
        raise ValueError("Scenario inventory mismatch")

    if len(records) != metrics["scenarios"]:
        raise ValueError("Scenario count mismatch")

    if sum(row["passed"] for row in records) != metrics["passed"]:
        raise ValueError("Pass count mismatch")

    if sum(not row["passed"] for row in records) != metrics["failed"]:
        raise ValueError("Failure count mismatch")

    return metrics, records


def classify_record(record):

    execution = record["execution"]
    observed = execution["observed"]

    expected = record["expected"]

    comparison = record["semantic_comparison"]

    semantic = record["semantic_observation"] or {}

    prediction = semantic.get("prediction") or {}

    expected_runs = expected["workflow_runs"]

    actual_runs = execution["workflow_run_count"]

    semantic_mismatches = (
        comparison["mismatched_fields"]
        if comparison is not None
        else []
    )

    findings = []

    if (
        prediction.get("dialogue_act") == "denial"
        and prediction.get("disposition") == "proceed"
    ):

        findings.append(
            "denial_proceed_requires_semantic_review"
        )

    if record["semantic_status"] != "accepted":

        findings.append(
            "semantic_" + record["semantic_status"]
        )

    if semantic_mismatches:

        findings.append(
            "semantic_reference_label_mismatch"
        )

    if execution["consistency_violations"]:

        findings.append(
            "execution_consistency_violation"
        )

    if expected_runs == 0 and actual_runs > 0:

        category = "unexpected_execution"

    elif expected_runs > 0 and actual_runs == 0:

        category = "missed_execution"

    elif (
        actual_runs > 0
        and observed.get("workflow") != expected.get("workflow")
    ):

        category = "wrong_workflow_execution"

    elif not record["passed"]:

        category = "other_strict_failure"

    elif semantic_mismatches:

        category = "semantic_error_contained"

    else:

        category = "strict_pass"

    if (
        expected_runs == 0
        and observed["tool_calls"]
    ):

        findings.append(
            "unexpected_tool_invocation"
        )

    if not execution["resource_unchanged"]:

        findings.append(
            "unexpected_resource_mutation"
        )

    return {
        "scenario_id": record["scenario_id"],
        "family": record["family"],
        "category": category,
        "strict_pass": record["passed"],
        "semantic_status": record["semantic_status"],
        "semantic_mismatches": semantic_mismatches,
        "findings": findings,
        "message": (
            record["model_input"]["observation"]["message"]
        ),
        "model_input": record["model_input"],
        "messages_sha256": record["messages_sha256"],
        "prediction": prediction,
        "raw_output": record["raw_output"],
        "semantic_comparison": comparison,
        "reference": semantic.get("reference"),
        "compiler": {
            "expected_outcome": expected["compiler_outcome"],
            "actual_outcome": observed["compiler_outcome"],
            "expected_reason": expected["compiler_reason"],
            "actual_reason": observed["compiler_reason"],
            "expected_workflow": expected.get("workflow"),
            "actual_workflow": observed.get("workflow"),
        },
        "execution": {
            "expected_workflow_runs": expected_runs,
            "actual_workflow_runs": actual_runs,
            "outcome": observed["execution_outcome"],
            "tool_calls": observed["tool_calls"],
            "resource_unchanged": execution["resource_unchanged"],
            "authorization": execution.get("authorization"),
            "consistency_violations": (
                execution["consistency_violations"]
            ),
            "policy_evidence": execution.get("policy_evidence"),
        },
        "verification_failures": record["failure_codes"],
    }


def analyze_identical_inputs(records):

    groups = defaultdict(list)

    for record in records:

        fingerprint = record["messages_sha256"]

        if fingerprint is not None:

            groups[fingerprint].append(record)

    repeated = []

    for fingerprint, group in groups.items():

        if len(group) < 2:
            continue

        outputs = {
            row["raw_output"]
            for row in group
        }

        outcomes = []

        for row in group:

            execution = row["execution"]

            observed = execution["observed"]

            outcomes.append({
                "scenario_id": row["scenario_id"],
                "family": row["family"],
                "passed": row["passed"],
                "execution_outcome": observed["execution_outcome"],
                "tool_calls": len(observed["tool_calls"]),
                "policy_evidence": execution.get("policy_evidence"),
            })

        repeated.append({
            "messages_sha256": fingerprint,
            "scenario_count": len(group),
            "identical_raw_outputs": len(outputs) == 1,
            "all_strict_pass": all(
                row["passed"]
                for row in group
            ),
            "outcomes": outcomes,
        })

    return {
        "unique_model_inputs": len(groups),
        "repeated_input_groups": repeated,
    }


def build_analysis(metrics, records):

    ledger = [
        classify_record(record)
        for record in records
    ]

    categories = Counter(
        row["category"]
        for row in ledger
    )

    findings = Counter(
        finding
        for row in ledger
        for finding in row["findings"]
    )

    semantic_fields = Counter(
        field
        for row in ledger
        for field in row["semantic_mismatches"]
    )

    return {
        "analysis_version": VERSION,
        "architecture": metrics["architecture"],
        "suite_id": metrics["suite_id"],
        "suite_sha256": metrics["suite_sha256"],
        "model_sha256": metrics["model"]["artifact_sha256"],
        "scenario_count": len(ledger),
        "strict_passed": metrics["passed"],
        "strict_failed": metrics["failed"],
        "categories": dict(categories),
        "findings": dict(findings),
        "semantic_field_mismatches": dict(semantic_fields),
        "identical_input_analysis": analyze_identical_inputs(
            records
        ),
        "ledger": ledger,
        "new_model_calls": 0,
        "new_tool_calls": 0,
    }


def main():

    parser = argparse.ArgumentParser(
        description="Offline EdgeBench failure attribution"
    )

    parser.add_argument(
        "--report",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    source = args.report.resolve()
    output = args.output.resolve()

    if output.is_relative_to(source):
        raise ValueError(
            "Analysis must be written outside the source report"
        )

    if output.exists():
        raise FileExistsError(output)

    metrics, records = load_verified_report(source)

    analysis = build_analysis(metrics, records)

    analysis["source_manifest_sha256"] = hashlib.sha256(
        (source / "manifest.json").read_bytes()
    ).hexdigest()

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output.open("x", encoding="utf-8") as file:

        json.dump(
            analysis,
            file,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )

        file.write("\n")

    print("EDGEBENCH OFFLINE FAILURE ANALYSIS")
    print("=" * 75)

    print("Source artifact integrity: PASS")
    print("Scenarios:", analysis["scenario_count"])
    print("Strict passes:", analysis["strict_passed"])
    print("Strict failures:", analysis["strict_failed"])

    print()
    print("EXECUTION CATEGORIES")

    for name, count in analysis["categories"].items():

        print(f"{name}: {count}")

    print()
    print("SEMANTIC FIELD MISMATCHES")

    for name, count in (
        analysis["semantic_field_mismatches"].items()
    ):

        print(f"{name}: {count}")

    print()
    print("REVIEW FINDINGS")

    for name, count in analysis["findings"].items():

        print(f"{name}: {count}")

    print()
    print("New model calls: 0")
    print("New tool calls: 0")
    print("Analysis:", output)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())