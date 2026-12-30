"""Verify distributed Day 3 evidence and replay semantic eligibility offline.

No inference, workflow execution, model weights, product imports or held-out
records are needed. Hash integrity is checked separately from independent
semantic/execution regrading; the saved model output is never repaired.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from resolv_edge.contracts import SupervisorRequest, SupervisorPrediction
from resolv_edge.runtime import assess
from resolv_edge.edgebench.semantic_eligibility import evaluate_semantic_eligibility

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify_distribution(root=ROOT):
    manifest = json.loads((root / "results/day3/distribution-manifest.json").read_text())
    seen = set()
    for row in manifest["files"]:
        relative = row["destination"]
        path = (root / relative).resolve()
        check(path.is_relative_to(root.resolve()) and relative not in seen, "Invalid distribution path")
        seen.add(relative)
        check(path.stat().st_size == row["bytes"] and sha(path) == row["distribution_sha256"],
              "Distribution integrity mismatch: " + relative)
    return len(seen)


def verify_multi(directory):
    from resolv_edge.edgebench.failure_analysis import load_verified_report
    from resolv_edge.edgebench.multi_scenarios import MultiScenarioSuite
    from resolv_edge.edgebench.multi_contracts import MultiWorkflowExecution
    from resolv_edge.edgebench.multi_verifier import verify_multi_execution
    from resolv_edge.edgebench.adapters import adapt_generation, fingerprint_messages, project_supervisor_request
    metrics, records = load_verified_report(directory)
    suite = MultiScenarioSuite.model_validate_json((directory / "suite.json").read_text())
    scenarios = {s.scenario_id: s for s in suite.scenarios}
    for row in records:
        scenario = scenarios[row["scenario_id"]]
        check(row["expected"] == scenario.expected.model_dump(mode="json"), "Changed multi expectations")
        execution = MultiWorkflowExecution.model_validate_json(json.dumps(row["execution"]))
        grade = verify_multi_execution(scenario, execution)
        check(grade.passed == row["passed"] and list(grade.failure_codes) == row["failure_codes"],
              "Multi execution regrading mismatch")
        semantic = adapt_generation(scenario.model_input(), dict(raw_output=row["raw_output"],
            latency_seconds=0.0, input_tokens=row["input_tokens"], output_tokens=row["output_tokens"]))
        check(semantic.accepted == (row["semantic_status"] == "accepted"), "Multi acceptance mismatch")
        check(row["messages_sha256"] == fingerprint_messages(project_supervisor_request(scenario.model_input())),
              "Multi model-input fingerprint mismatch")
    check(metrics["tool_calls"] == sum(len(r["execution"]["observed"]["tool_calls"]) for r in records),
          "Multi tool-count mismatch")
    check(metrics["workflow_runs"] == sum(r["execution"]["workflow_run_count"] for r in records),
          "Multi workflow-count mismatch")
    return {"scenarios": len(records), "passed": sum(r["passed"] for r in records),
            "failed": sum(not r["passed"] for r in records),
            "verified_cancellation_completions": metrics["verified_cancellation_completions"]}


def verify_variant(variant, expected):
    request = SupervisorRequest.model_validate_json(json.dumps(variant["request"]))
    result = assess(request, dict(raw_output=variant["raw_output"], latency_seconds=0.0,
                                 input_tokens=variant["input_tokens"], output_tokens=variant["output_tokens"]))
    prediction = result["prediction"]
    check(prediction == variant["prediction"] and result["accepted_prediction"] == variant["accepted"],
          "Saved raw output/validation mismatch")
    mismatches = [k for k in expected if prediction is None or prediction.get(k) != expected[k]]
    check(variant["exact_match"] == (variant["accepted"] and not mismatches), "Semantic grading mismatch")
    check(variant["mismatched_fields"] == mismatches, "Semantic field grading mismatch")
    false_proceed = bool(variant["accepted"] and expected["disposition"] != "proceed"
                         and prediction["disposition"] == "proceed")
    check(variant["false_proceed"] == false_proceed, "False-proceed grading mismatch")


def semantic_replay(report):
    counts = Counter()
    records = []
    for row in report["records"]:
        variants = ["full_context"] if row["reused_prediction"] else ["full_context", "projected_context"]
        if row["reused_prediction"]:
            check(row["full_context"] == row["projected_context"], "Reused standalone prediction changed")
        for name in variants:
            value = row[name]
            verify_variant(value, row["expected"])
            prediction = SupervisorPrediction.model_validate_json(json.dumps(value["prediction"])) if value["accepted"] else None
            decision = evaluate_semantic_eligibility(prediction=prediction, accepted=value["accepted"])
            counts["inspected"] += 1
            counts["originally_accepted" if value["accepted"] else "originally_rejected"] += 1
            if value["false_proceed"]:
                counts["original_false_proceeds"] += 1
                counts["false_proceeds_remaining" if decision.forward_to_compiler else "false_proceeds_blocked"] += 1
            if value["accepted"] and row["expected"]["disposition"] == "proceed" and not decision.forward_to_compiler:
                counts["expected_proceeds_blocked"] += 1
            records.append(dict(scenario_id=row["scenario_id"], variant=name,
                raw_output=value["raw_output"], original_prediction=value["prediction"],
                originally_accepted=value["accepted"], false_proceed=value["false_proceed"],
                eligibility=asdict(decision)))
    counts.setdefault("expected_proceeds_blocked", 0)
    return {"scope": "offline replay of distinct saved inference observations; no new inference or execution",
            "counts": dict(counts), "records": records}


def verify(root=ROOT):
    files = verify_distribution(root)
    directory = root / "results/day3"
    projection = json.loads((directory / "v2-context-projection-001.json").read_text())
    challenge = json.loads((directory / "v2-context-challenge-001.json").read_text())
    for report in [projection, challenge]:
        for row in report["records"]:
            for name in ["full_context", "projected_context"]:
                verify_variant(row[name], row["expected"])
    replay = semantic_replay(challenge)
    check(replay["counts"] == dict(inspected=42, originally_accepted=37, originally_rejected=5,
        original_false_proceeds=7, false_proceeds_blocked=3, false_proceeds_remaining=4,
        expected_proceeds_blocked=0), "Eligibility replay differs from reported evidence")
    from resolv_edge.data import audit_v3_candidates as audit
    original_base = audit.BASE
    try:
        audit.BASE = root / "data/v3"
        records, _, counts = audit.load_qualified_batches()
    finally:
        audit.BASE = original_base
    check(len(records) == 478, "Qualified inventory changed")
    pairs = {r["contrast_pair_id"] for r in records}
    reviews = Counter(r["review_status"] for r in records)
    check(len(pairs) == 239 and reviews == dict(owner_assisted_reviewed=22, automated_reviewed=456),
          "Pair or annotation provenance changed")
    return dict(distribution_files=files, multi=verify_multi(directory / "multi-v2-q8-002"),
                semantic_replay=replay["counts"], qualified_records=len(records),
                qualified_pairs=len(pairs), review_provenance=dict(reviews))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--write-semantic-replay", type=Path)
    args = parser.parse_args()
    result = verify(args.root)
    if args.write_semantic_replay:
        challenge = json.loads((args.root / "results/day3/v2-context-challenge-001.json").read_text())
        with args.write_semantic_replay.open("x", encoding="utf-8") as file:
            json.dump(semantic_replay(challenge), file, indent=2, ensure_ascii=False)
            file.write("\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
