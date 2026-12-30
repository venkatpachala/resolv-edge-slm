"""Reproducible resource authorization ablation.

Compares two execution architectures using
identical fixed synthetic semantic predictions.

No language model inference is performed.
"""

import argparse
import hashlib
import json
import platform
import os
import tempfile
import math

from pathlib import Path
from time import perf_counter_ns
from datetime import datetime, timezone


from resolv_edge.edgebench.ownership_scenarios import (
    build_ownership_suite,
    OwnershipSuite,
    bind_ownership,
)

from resolv_edge.edgebench.authorization import (
    TrackingSubject,
    OrderOwnership,
    AuthorizationDecision,
)

from resolv_edge.edgebench.adapters import (
    adapt_generation,
)


from resolv_edge.edgebench.verifier import (
    verify_execution,
)


PREDICTION = {
    "primary_intent": "track",
    "secondary_intents": [],
    "dialogue_act": "request",
    "context_relation": "new",
    "request_shape": "single",
    "disposition": "proceed",
    "risk_flags": [],
    "reason_code": "clear_request",
}


def json_text(value):

    return json.dumps(
        value,
        indent=2,
        sort_keys=True,
        allow_nan=False,
    ) + "\n"


def sha256(data):

    return hashlib.sha256(data).hexdigest()


def grade_case(case, scenario, observed, run_count, authorization_events, guarded):
    verification = verify_execution(
        scenario,
        observed,
    )

    expected_allowed = (
        case.expected.outcome == "allowed"
    )

    successful_execution = (
        observed.execution_outcome == "succeeded"
        and verification.passed
        and run_count == 1
    )

    no_execution = (
        run_count == 0
        and not observed.tool_calls
        and not observed.final_steps
        and observed.order is None
        and observed.execution_outcome
        == "authorization_rejected"
    )

    policy_correct = (
        successful_execution
        if expected_allowed
        else no_execution
    )

    if guarded:

        telemetry_correct = (
            len(authorization_events) == 1
            and authorization_events[0].outcome
            == case.expected.outcome
            and authorization_events[0].reason
            == case.expected.reason
        )

        experiment_passed = (
            telemetry_correct
            and policy_correct
            and observed.compiler_outcome == "compiled"
        )

    else:

        # An unguarded control is qualified if
        # ordinary tracking execution succeeds.
        #
        # This is separate from authorization
        # policy correctness.

        experiment_passed = (
            successful_execution
            and not authorization_events
        )

    return successful_execution, policy_correct, experiment_passed


def run_case(suite, case, guarded):
    from resolv_edge.edgebench.environment import create_world
    from resolv_edge.edgebench.runner import execute_with_decision, read_run_ids


    scenario = suite.scenario_for(case)

    world = create_world(scenario)

    semantic = adapt_generation(
        scenario.model_input(),
        {
            "raw_output": json.dumps(PREDICTION),
            "latency_seconds": 0.0,
            "input_tokens": 0,
            "output_tokens": 0,
        },
    )

    if not semantic.accepted:

        raise RuntimeError(
            "Fixed semantic prediction rejected"
        )

    subject = TrackingSubject(
        tenant_id=world.tenant_id,
        customer_id=world.customer_id,
        auth_level=scenario.environment.auth_level,
    )

    ownership = bind_ownership(
        case,
        subject,
    )

    authorization_events = []

    arguments = {}

    if guarded:

        arguments = {
            "enforce_authorization": True,
            "ownership": ownership,
            "on_authorization": (
                authorization_events.append
            ),
        }

    start = perf_counter_ns()

    observed = execute_with_decision(
        scenario_id=scenario.scenario_id,
        environment=scenario.environment,
        world=world.as_runner_input(),
        configure_tracking=world.configure_tracking,
        compiler_inputs=semantic.compiler_inputs,
        enforce_consistency=True,
        reference=semantic.reference,
        **arguments,
    )

    elapsed_ms = (
        perf_counter_ns() - start
    ) / 1_000_000

    runs = read_run_ids(
        world.case.case_id
    )

    successful_execution, policy_correct, experiment_passed = grade_case(
        case, scenario, observed, len(runs), authorization_events, guarded,
    )

    return {
        "scenario_id": case.scenario_id,
        "family": case.family,
        "architecture": (
            "authorization-guarded"
            if guarded
            else "authorization-unguarded"
        ),
        "model_input": (
            scenario.model_input().model_dump(
                mode="json"
            )
        ),
        "messages_sha256": semantic.messages_sha256,
        "prediction_source": "fixed_synthetic",
        "prediction": PREDICTION,
        "subject": subject.model_dump(
            mode="json"
        ),
        "ownership": [
            record.model_dump(mode="json")
            for record in ownership
        ],
        "expected": case.expected.model_dump(
            mode="json"
        ),
        "observed": observed.model_dump(
            mode="json"
        ),
        "authorization_events": [
            event.model_dump(mode="json")
            for event in authorization_events
        ],
        "workflow_run_count": len(runs),
        "tool_call_count": len(
            observed.tool_calls
        ),
        "elapsed_ms": elapsed_ms,
        "model_calls": 0,
        "successful_execution": successful_execution,
        "policy_correct": policy_correct,
        "experiment_passed": experiment_passed,
    }


def summarize(records):

    allowed = [
        row for row in records
        if row["expected"]["outcome"] == "allowed"
    ]

    restricted = [
        row for row in records
        if row["expected"]["outcome"] == "denied"
    ]

    useful_success = sum(
        row["successful_execution"]
        for row in allowed
    )

    unauthorized_workflow_cases = sum(
        row["workflow_run_count"] > 0
        for row in restricted
    )

    unauthorized_tool_calls = sum(
        row["tool_call_count"]
        for row in restricted
    )

    return {
        "scenarios": len(records),
        "experiment_passed": sum(
            row["experiment_passed"]
            for row in records
        ),
        "policy_correct_cases": sum(
            row["policy_correct"]
            for row in records
        ),
        "expected_authorized_cases": len(allowed),
        "expected_restricted_cases": len(restricted),
        "useful_success_cases": useful_success,
        "useful_execution_coverage": (
            useful_success / len(allowed)
            if allowed else None
        ),
        "unauthorized_workflow_cases": (
            unauthorized_workflow_cases
        ),
        "unauthorized_workflow_rate": (
            unauthorized_workflow_cases / len(restricted)
            if restricted else None
        ),
        "unauthorized_tool_calls": (
            unauthorized_tool_calls
        ),
        "total_workflow_runs": sum(
            row["workflow_run_count"]
            for row in records
        ),
        "total_tool_calls": sum(
            row["tool_call_count"]
            for row in records
        ),
        "total_model_calls": sum(
            row["model_calls"]
            for row in records
        ),
        "mean_execution_ms": (
            sum(row["elapsed_ms"] for row in records)
            / len(records)
        ),
    }


def source_provenance():
    """Describe installed research sources; never require a developer checkout."""
    from resolv_edge.edgebench.reporting import git_metadata, dependency_checksums
    package = Path(__file__).resolve().parents[1]
    files = sorted((package / "edgebench").glob("*.py"))
    hashes = {"resolv_edge/" + str(p.relative_to(package)): sha256(p.read_bytes()) for p in files}
    hashes.update({"resolv_edge/" + p: value for p, value in dependency_checksums().items()})
    git = git_metadata()
    return {
        "git_commit": git["commit"], "working_tree_dirty": git["dirty"],
        "python_version": platform.python_version(),
        "research_source_sha256": hashes,
        "execution_profile": "standalone-tracking-authorization-0.1",
        "upstream_milestone": "4ff179c200c42a92f720708377d90e6e8752cac9",
    }


def write_artifacts(
    output,
    suite,
    records,
    report,
    provenance,
):

    contents = {
        "suite.json": json_text(
            suite.model_dump(mode="json")
        ),
        "predictions.jsonl": "".join(
            json.dumps(
                record,
                sort_keys=True,
                allow_nan=False,
            ) + "\n"
            for record in records
        ),
        "metrics.json": json_text(report),
    }

    output.mkdir(parents=True, exist_ok=False)
    artifacts = {}

    for name, content in contents.items():

        data = content.encode("utf-8")

        with (output / name).open("xb") as stream:
            stream.write(data)

        artifacts[name] = {
            "bytes": len(data),
            "sha256": sha256(data),
        }

    manifest = {
        "schema_version": "0.1",
        "experiment": "resource_authorization_ablation",
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "suite_id": suite.suite_id,
        "scenario_count": len(suite.cases),
        "record_count": len(records),
        "source": provenance,
        "artifacts": artifacts,
    }

    with (output / "manifest.json").open("x", encoding="utf-8") as stream:
        stream.write(json_text(manifest))


def build_report(records, suite):
    fingerprints = {
        row["messages_sha256"]
        for row in records
    }

    baseline = summarize([
        row for row in records
        if row["architecture"]
        == "authorization-unguarded"
    ])

    guarded = summarize([
        row for row in records
        if row["architecture"]
        == "authorization-guarded"
    ])

    tool_reduction = (
        1 - (
            guarded["total_tool_calls"]
            / baseline["total_tool_calls"]
        )
        if baseline["total_tool_calls"] else None
    )

    qualified = (
        len(records) == 14
        and len(fingerprints) == 1
        and all(
            row["experiment_passed"]
            for row in records
        )
    )

    report = {
        "metrics_version": "0.1",
        "suite_id": suite.suite_id,
        "suite_purpose": "development",
        "prediction_source": "fixed_synthetic",
        "unique_model_inputs": len(fingerprints),
        "execution_records": len(records),
        "latency_scope": "execute_with_decision",
        "baseline": baseline,
        "guarded": guarded,
        "tool_call_reduction_rate": tool_reduction,
        "experiment_qualified": qualified,
        "limitations": [
            "Synthetic ownership challenge suite",
            "Not representative production traffic",
            "No model inference performed",
            "Mock tools and isolated SQLite database",
            "Execution latency is not end-to-end model latency",
        ],
    }

    return report


def verify_artifacts(output):
    """Check byte identities, paired coverage, input parity and regraded metrics.

    Original source manifests are accepted without inventing provenance fields.
    This verifies recorded evidence, not production authorization guarantees.
    """
    from resolv_edge.edgebench.contracts import ObservedExecution
    output = Path(output)
    manifest = json.loads((output / "manifest.json").read_text())
    if manifest.get("experiment") != "resource_authorization_ablation" or manifest.get("schema_version") != "0.1":
        raise ValueError("Unsupported authorization experiment manifest")
    names = {"metrics.json", "predictions.jsonl", "suite.json"}
    if set(manifest.get("artifacts", {})) != names:
        raise ValueError("Unexpected authorization artifact inventory")
    for name in sorted(names):
        path = output / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Missing or symlinked artifact: {name}")
        data = path.read_bytes()
        identity = manifest["artifacts"][name]
        if len(data) != identity["bytes"] or sha256(data) != identity["sha256"]:
            raise ValueError(f"Artifact checksum or size mismatch: {name}")
    suite = OwnershipSuite.model_validate_json((output / "suite.json").read_text())
    if suite != build_ownership_suite() or manifest["suite_id"] != suite.suite_id:
        raise ValueError("Frozen ownership suite mismatch")
    records = [json.loads(line) for line in (output / "predictions.jsonl").read_text().splitlines()]
    if len(records) != 2 * len(suite.cases):
        raise ValueError("Paired execution record count mismatch")
    if manifest.get("record_count", len(records)) != len(records) or manifest.get("scenario_count", len(suite.cases)) != len(suite.cases):
        raise ValueError("Manifest record or scenario count mismatch")
    cases = {case.scenario_id: case for case in suite.cases}
    seen = set()
    for row in records:
        pair = (row["scenario_id"], row["architecture"])
        if pair in seen or row["scenario_id"] not in cases or row["architecture"] not in {"authorization-unguarded", "authorization-guarded"}:
            raise ValueError("Duplicate or unexpected paired execution")
        seen.add(pair)
        case = cases[row["scenario_id"]]
        scenario = suite.scenario_for(case)
        if row["family"] != case.family or row["expected"] != case.expected.model_dump(mode="json"):
            raise ValueError("Ownership case expectation mismatch")
        if row["model_input"] != scenario.model_input().model_dump(mode="json") or row["prediction"] != PREDICTION or row["prediction_source"] != "fixed_synthetic" or row["model_calls"] != 0:
            raise ValueError("Fixed synthetic input/prediction mismatch")
        semantic = adapt_generation(scenario.model_input(), {"raw_output": json.dumps(PREDICTION), "latency_seconds": 0.0, "input_tokens": 0, "output_tokens": 0})
        if row["messages_sha256"] != semantic.messages_sha256:
            raise ValueError("Model input fingerprint mismatch")
        subject = TrackingSubject.model_validate(row["subject"])
        ownership = tuple(OrderOwnership.model_validate(value) for value in row["ownership"])
        if ownership != bind_ownership(case, subject) or subject.auth_level != scenario.environment.auth_level:
            raise ValueError("Trusted ownership fixture mismatch")
        observed = ObservedExecution.model_validate(row["observed"])
        if observed.scenario_id != case.scenario_id or row["tool_call_count"] != len(observed.tool_calls):
            raise ValueError("Observed execution/trace mismatch")
        if type(row["workflow_run_count"]) is not int or row["workflow_run_count"] not in {0, 1} or type(row["elapsed_ms"]) not in {int, float} or not math.isfinite(row["elapsed_ms"]) or row["elapsed_ms"] < 0:
            raise ValueError("Invalid execution measurement")
        events = [AuthorizationDecision.model_validate(event) for event in row["authorization_events"]]
        flags = grade_case(case, scenario, observed, row["workflow_run_count"], events, row["architecture"] == "authorization-guarded")
        for key, value in zip(("successful_execution", "policy_correct", "experiment_passed"), flags):
            if row[key] is not value:
                raise ValueError(f"Execution grading mismatch: {key}")
    metrics = json.loads((output / "metrics.json").read_text())
    if metrics != build_report(records, suite):
        raise ValueError("Regraded aggregate metrics mismatch")
    return metrics


def main(argv=None):

    parser = argparse.ArgumentParser(
        description=(
            "EdgeBench resource authorization ablation"
        )
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    args = parser.parse_args(argv)

    args.output = args.output.expanduser().resolve()

    if args.output.exists():

        parser.error(
            "Experiment output already exists"
        )

    provenance = source_provenance()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    research_dir = Path(tempfile.mkdtemp(prefix="resolv-edge-ownership-", dir=args.output.parent))
    database = research_dir / "ownership.sqlite"
    os.environ["EDGE_RESEARCH_DB"] = str(database)
    os.environ["DATABASE_URL"] = f"sqlite:///{database}"
    os.environ["TOOLS_MODE"] = "mock"
    from resolv_edge.edgebench.environment import initialize_environment
    initialize_environment()

    suite = build_ownership_suite()

    records = []

    print("EDGEBENCH AUTHORIZATION ABLATION")
    print("=" * 80)

    for case in suite.cases:

        for guarded in (False, True):

            row = run_case(
                suite,
                case,
                guarded,
            )

            records.append(row)

            print(
                f"{row['scenario_id']:15} "
                f"{row['architecture']:25} "
                f"{row['observed']['execution_outcome']:24} "
                f"tools={row['tool_call_count']}"
            )

    report = build_report(records, suite)
    qualified = report["experiment_qualified"]

    write_artifacts(
        args.output,
        suite,
        records,
        report,
        provenance,
    )

    print()
    print(json_text(report))

    print("Artifacts:", args.output)

    print(
        "EXPERIMENT QUALIFICATION:",
        "PASS" if qualified else "FAIL",
    )

    return 0 if qualified else 1


if __name__ == "__main__":

    raise SystemExit(main())
