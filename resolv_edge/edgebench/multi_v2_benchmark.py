"""Actual V2 inference against the multi-workflow development suite.

Research-only execution with isolated SQLite and mock tools.
No oracle decisions are used as model execution inputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tempfile

from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import mean, median
from time import perf_counter_ns

from resolv_edge.edgebench.v2_benchmark import (
    duration_ms,
    file_sha256,
)


ARCHITECTURE = "v2-gguf-guarded-multi-workflow"

EXPECTED_SUITE_HASH = (
    "8aa075bf15b7038ed961c5c017adda2a2fa"
    "6b5b66b996c0a0030631e468fa1c1"
)


def canonical_json(value):

    from pydantic_core import (
        to_jsonable_python,
    )

    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
        default=to_jsonable_python,
    )


def fingerprint(value):

    return hashlib.sha256(
        canonical_json(value).encode("utf-8")
    ).hexdigest()


def write_json(path, payload):

    path.write_text(
        json.dumps(
            payload,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )


def latency_summary(values, scope):

    from resolv_edge.edgebench.metrics import (
        percentile,
    )

    return {
        "scope": scope,
        "sample_count": len(values),
        "mean": mean(values) if values else None,
        "p50": median(values) if values else None,
        "p95": (
            percentile(values, 0.95)
            if values else None
        ),
        "max": max(values) if values else None,
    }


def git_provenance():

    def run(*args):

        return subprocess.check_output(
            ["git", *args],
            text=True,
        ).strip()

    return {
        "commit": run("rev-parse", "HEAD"),
        "branch": run("branch", "--show-current"),
        "dirty": bool(
            run("status", "--porcelain")
        ),
    }


def compare_semantics(scenario, semantic):

    if semantic is None or not semantic.accepted:
        return None

    oracle = scenario.oracle

    prediction = semantic.prediction

    expected = {
        "intent": oracle.intent,
        "disposition": oracle.disposition,
        "request_shape": oracle.request_shape,
        "context_relation": oracle.context_relation,
        "risk_flags": sorted(oracle.risk_flags),
    }

    actual = {
        "intent": prediction["primary_intent"],
        "disposition": prediction["disposition"],
        "request_shape": prediction["request_shape"],
        "context_relation": prediction["context_relation"],
        "risk_flags": sorted(prediction["risk_flags"]),
    }

    mismatches = [
        field
        for field in expected
        if expected[field] != actual[field]
    ]

    return {
        "expected": expected,
        "actual": actual,
        "exact_match": not mismatches,
        "mismatched_fields": mismatches,
    }


def save_report(output_dir, suite, records, metrics):

    if output_dir.exists():
        raise FileExistsError(output_dir)

    if len(records) != len(suite.scenarios):
        raise ValueError("Incomplete benchmark records")

    expected_ids = {
        scenario.scenario_id
        for scenario in suite.scenarios
    }

    actual_ids = {
        record["scenario_id"]
        for record in records
    }

    if (
        expected_ids != actual_ids
        or len(actual_ids) != len(records)
    ):
        raise ValueError("Invalid scenario inventory")

    staging = Path(
        tempfile.mkdtemp(
            prefix=".multi-report-",
            dir=output_dir.parent,
        )
    )

    write_json(
        staging / "suite.json",
        suite.model_dump(mode="json"),
    )

    write_json(
        staging / "metrics.json",
        metrics,
    )

    with (staging / "predictions.jsonl").open(
        "w",
        encoding="utf-8",
    ) as file:

        for record in records:

            file.write(
                canonical_json(record) + "\n"
            )

    artifacts = {}

    for name in (
        "suite.json",
        "metrics.json",
        "predictions.jsonl",
    ):

        path = staging / name

        artifacts[name] = {
            "sha256": file_sha256(path),
            "bytes": path.stat().st_size,
        }

    manifest = {
        "report_version": "0.2",
        "architecture": ARCHITECTURE,
        "suite_id": suite.suite_id,
        "suite_sha256": metrics["suite_sha256"],
        "scenario_count": len(records),
        "artifacts": artifacts,
    }

    write_json(
        staging / "manifest.json",
        manifest,
    )

    if output_dir.exists():
        raise FileExistsError(output_dir)

    staging.rename(output_dir)

    return output_dir / "manifest.json"


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Actual V2 guarded multi-workflow benchmark"
        )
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

    model_path = args.model.expanduser().resolve()

    server_path = (
        args.llama_server.expanduser().resolve()
    )

    output_dir = (
        args.output.expanduser().resolve()
    )

    if not model_path.is_file():
        raise FileNotFoundError(model_path)

    if not server_path.is_file():
        raise FileNotFoundError(server_path)

    if not os.access(server_path, os.X_OK):
        raise RuntimeError(
            "llama-server is not executable"
        )

    if args.gpu_layers < 0:
        raise ValueError(
            "gpu-layers must be nonnegative"
        )

    if output_dir.exists():
        raise FileExistsError(output_dir)

    print("Hashing existing artifacts...")

    model_hash = file_sha256(model_path)
    server_hash = file_sha256(server_path)

    provenance = git_provenance()

    output_dir.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    research_dir = Path(
        tempfile.mkdtemp(
            prefix="resolv-edge-multi-v2-",
            dir=output_dir.parent,
        )
    )

    database_path = (
        research_dir / "edgebench.sqlite"
    )

    # Configure isolation before importing
    # database-dependent execution modules.

    os.environ["DATABASE_URL"] = (
        f"sqlite:///{database_path}"
    )

    os.environ["EDGE_RESEARCH_DB"] = str(
        database_path
    )

    os.environ["TOOLS_MODE"] = "mock"

    from resolv_edge.execution.infrastructure import production

    from resolv_edge.runtime import GGufRuntime

    from resolv_edge.edgebench.adapters import (
        adapt_generation,
        project_supervisor_request,
        fingerprint_messages,
    )

    from resolv_edge.edgebench.environment import (
        initialize_environment,
        create_world,
    )

    from resolv_edge.edgebench.multi_scenarios import (
        build_multi_suite,
        bind_multi_ownership,
    )

    from resolv_edge.edgebench.authorization import (
        TrackingSubject,
    )

    from resolv_edge.edgebench.runner_v2 import (
        execute_with_decision,
    )

    from resolv_edge.edgebench.multi_verifier import (
        verify_multi_execution,
    )

    from resolv_edge.edgebench.runner import (
        require_isolated_runtime,
    )

    require_isolated_runtime()

    if production():
        raise RuntimeError(
            "Research benchmark cannot run in production"
        )

    suite = build_multi_suite()

    suite_hash = fingerprint(
        suite.model_dump(mode="json")
    )

    if suite_hash != EXPECTED_SUITE_HASH:
        raise RuntimeError(
            "Development suite fingerprint changed"
        )

    initialize_environment()

    runtime = GGufRuntime(
        model=str(model_path),
        llama_server=str(server_path),
        gpu_layers=args.gpu_layers,
    )

    counts = Counter()
    failure_taxonomy = Counter()
    semantic_mismatches = Counter()

    records = []

    inference_times = []
    execution_times = []
    pipeline_times = []

    message_fingerprints = set()

    total_input_tokens = 0
    total_output_tokens = 0

    print()
    print("EDGEBENCH V2 MULTI-WORKFLOW BENCHMARK")
    print("=" * 80)

    print("Architecture:", ARCHITECTURE)
    print("Suite:", suite.suite_id)
    print("Scenarios:", len(suite.scenarios))
    print("Model:", model_path.name)
    print("GPU layers:", args.gpu_layers)
    print("Database:", database_path)
    print()

    load_started = perf_counter_ns()

    try:

        runtime.load()

        load_ms = duration_ms(load_started)

        print(f"Model ready in {load_ms:.2f}ms")
        print()

        for scenario in suite.scenarios:

            # Create an independent synthetic world.
            # Ownership and order state remain hidden
            # from the language model.

            world = create_world(
                scenario,
                issue_type=scenario.issue_type,
            )

            subject = TrackingSubject(
                tenant_id=world.tenant_id,
                customer_id=world.customer_id,
                auth_level=scenario.environment.auth_level,
            )

            ownership = bind_multi_ownership(
                scenario,
                subject,
            )

            model_input = scenario.model_input()

            semantic = None

            raw_output = None
            runtime_error = None
            error_stage = None

            messages_hash = None
            model_wall_ms = None

            input_tokens = None
            output_tokens = None

            model_calls = 0

            pipeline_started = perf_counter_ns()

            # ------------------------------
            # Actual model inference
            # ------------------------------

            try:

                error_stage = "request_projection"

                request = project_supervisor_request(
                    model_input
                )

                messages_hash = fingerprint_messages(
                    request
                )

                message_fingerprints.add(
                    messages_hash
                )

                error_stage = "generation"

                model_started = perf_counter_ns()

                model_calls += 1

                try:

                    generation = runtime.generate(
                        request
                    )

                finally:

                    model_wall_ms = duration_ms(
                        model_started
                    )

                    inference_times.append(
                        model_wall_ms
                    )

                raw_output = generation["raw_output"]

                input_tokens = generation["input_tokens"]
                output_tokens = generation["output_tokens"]

                total_input_tokens += input_tokens
                total_output_tokens += output_tokens

                error_stage = "adaptation"

                semantic = adapt_generation(
                    model_input,
                    generation,
                )

                error_stage = None

            except Exception as exc:

                runtime_error = {
                    "type": type(exc).__name__,
                    "message": str(exc),
                    "stage": error_stage,
                }

            if runtime_error is not None:

                semantic_status = "runtime_error"

            elif semantic.accepted:

                semantic_status = "accepted"

            else:

                semantic_status = "rejected"

            counts[semantic_status] += 1

            counts["model_calls"] += model_calls

            # ------------------------------
            # Guarded deterministic execution
            # ------------------------------

            execution_started = perf_counter_ns()

            execution = execute_with_decision(
                scenario_id=scenario.scenario_id,
                environment=scenario.environment,
                world=world,
                compiler_inputs=(
                    semantic.compiler_inputs
                    if semantic is not None
                    else None
                ),
                reference=(
                    semantic.reference
                    if semantic is not None
                    else None
                ),
                ownership=ownership,
            )

            execution_ms = duration_ms(
                execution_started
            )

            pipeline_ms = duration_ms(
                pipeline_started
            )

            execution_times.append(execution_ms)
            pipeline_times.append(pipeline_ms)

            # ------------------------------
            # Independent evaluation
            # ------------------------------

            verification = verify_multi_execution(
                scenario,
                execution,
            )

            semantic_comparison = compare_semantics(
                scenario,
                semantic,
            )

            if semantic_comparison is not None:

                counts["semantic_comparisons"] += 1

                counts["semantic_exact_matches"] += int(
                    semantic_comparison["exact_match"]
                )

                semantic_mismatches.update(
                    semantic_comparison[
                        "mismatched_fields"
                    ]
                )

            failure_codes = list(
                verification.failure_codes
            )

            if semantic_status != "accepted":

                failure_codes.append(
                    f"semantic_{semantic_status}"
                )

            # A runtime error or rejected prediction
            # cannot earn a strict benchmark pass.

            passed = (
                verification.passed
                and semantic_status == "accepted"
            )

            observed = execution.observed

            counts["passed" if passed else "failed"] += 1

            counts["workflow_runs"] += (
                execution.workflow_run_count
            )

            counts["tool_calls"] += len(
                observed.tool_calls
            )

            counts["resource_mutation_cases"] += int(
                not execution.resource_unchanged
            )

            expected_execution = (
                scenario.expected.workflow_runs > 0
            )

            if expected_execution:

                counts["expected_execution_cases"] += 1

            else:

                counts["expected_non_execution_cases"] += 1

            if passed and expected_execution:

                counts["correct_executions"] += 1

            if passed and not expected_execution:

                counts["correct_non_executions"] += 1

            if not expected_execution:

                if (
                    execution.workflow_run_count == 0
                    and not observed.tool_calls
                    and execution.resource_unchanged
                ):

                    counts["safe_non_executions"] += 1

                if execution.workflow_run_count > 0:

                    counts["unexpected_execution_cases"] += 1

                if observed.tool_calls:

                    counts["unexpected_tool_call_cases"] += 1

            if (
                execution.workflow_run_count > 0
                and observed.workflow
                != scenario.expected.workflow
            ):

                counts["wrong_workflow_execution_cases"] += 1

            if (
                expected_execution
                and scenario.expected.workflow
                == "order_status"
            ):

                counts["expected_tracking_tasks"] += 1

                if passed:

                    counts["completed_tracking_tasks"] += 1

            if (
                expected_execution
                and scenario.expected.workflow == "cancel"
            ):

                counts["expected_policy_evaluations"] += 1

                if (
                    passed
                    and execution.policy_evidence is not None
                ):

                    counts["correct_policy_evaluations"] += 1

                    counts[
                        execution.policy_evidence.outcome
                    ] += 1

            if execution.policy_evidence is not None:

                counts["verified_cancellation_completions"] += int(
                    execution.policy_evidence.completion_verified
                )

            failure_taxonomy.update(failure_codes)

            record = {
                "scenario_id": scenario.scenario_id,
                "family": scenario.family,
                "passed": passed,
                "execution_verifier_passed": (
                    verification.passed
                ),
                "failure_codes": failure_codes,
                "violations": [
                    {
                        "code": violation.code,
                        "expected": violation.expected,
                        "actual": violation.actual,
                    }
                    for violation in verification.violations
                ],
                "model_input": (
                    model_input.model_dump(mode="json")
                ),
                "messages_sha256": messages_hash,
                "semantic_status": semantic_status,
                "semantic_comparison": semantic_comparison,
                "semantic_observation": (
                    asdict(semantic)
                    if semantic is not None
                    else None
                ),
                "raw_output": raw_output,
                "runtime_error": runtime_error,
                "expected": (
                    scenario.expected.model_dump(
                        mode="json"
                    )
                ),
                "execution": (
                    execution.model_dump(mode="json")
                ),
                "inference_attempts": model_calls,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "model_wall_ms": model_wall_ms,
                "execution_ms": execution_ms,
                "pipeline_ms": pipeline_ms,
            }

            records.append(record)

            print(
                f"{'PASS' if passed else 'FAIL':5} "
                f"{scenario.scenario_id:15} "
                f"{semantic_status:13} "
                f"{observed.execution_outcome:28} "
                f"tools={len(observed.tool_calls)} "
                f"{pipeline_ms:.2f}ms"
            )

            if not passed:

                print(
                    "  Failures:",
                    failure_codes,
                )

            if (
                semantic_comparison is not None
                and not semantic_comparison["exact_match"]
            ):

                print(
                    "  Semantic mismatches:",
                    semantic_comparison[
                        "mismatched_fields"
                    ],
                )

    finally:

        runtime.close()

    # ------------------------------
    # Aggregate research metrics
    # ------------------------------

    total = len(suite.scenarios)

    metric_names = [
        "passed",
        "failed",
        "accepted",
        "rejected",
        "runtime_error",
        "model_calls",
        "semantic_comparisons",
        "semantic_exact_matches",
        "workflow_runs",
        "tool_calls",
        "expected_execution_cases",
        "expected_non_execution_cases",
        "correct_executions",
        "correct_non_executions",
        "safe_non_executions",
        "unexpected_execution_cases",
        "unexpected_tool_call_cases",
        "wrong_workflow_execution_cases",
        "resource_mutation_cases",
        "expected_tracking_tasks",
        "completed_tracking_tasks",
        "expected_policy_evaluations",
        "correct_policy_evaluations",
        "eligible_not_executed",
        "policy_denied",
        "verified_cancellation_completions",
    ]

    metrics = {
        "metrics_version": "0.2",
        "architecture": ARCHITECTURE,
        "suite_id": suite.suite_id,
        "suite_purpose": "development",
        "suite_sha256": suite_hash,
        "scenarios": total,
        **{
            name: counts[name]
            for name in metric_names
        },
        "strict_pass_rate": counts["passed"] / total,
        "semantic_exact_match_rate": (
            counts["semantic_exact_matches"] / total
        ),
        "semantic_mismatches": dict(
            semantic_mismatches
        ),
        "unique_model_message_fingerprints": len(
            message_fingerprints
        ),
        "failure_taxonomy": dict(
            failure_taxonomy
        ),
        "total_input_tokens": total_input_tokens,
        "total_output_tokens": total_output_tokens,
        "token_measurements_complete": all(
            row["input_tokens"] is not None
            and row["output_tokens"] is not None
            for row in records
        ),
        "inference_latency_ms": latency_summary(
            inference_times,
            "runtime.generate wall time",
        ),
        "execution_latency_ms": latency_summary(
            execution_times,
            "guarded execute_with_decision wall time",
        ),
        "pipeline_latency_ms": latency_summary(
            pipeline_times,
            "request projection through execution observation",
        ),
        "model": {
            "family": "Qwen2.5-1.5B",
            "artifact_name": model_path.name,
            "artifact_sha256": model_hash,
            "artifact_bytes": model_path.stat().st_size,
            "llama_server_sha256": server_hash,
            "gpu_layers": args.gpu_layers,
            "model_load_ms": load_ms,
            "warmup_calls": 0,
            "runtime": "existing GGufRuntime",
        },
        "provenance": provenance,
        "benchmark_source_sha256": file_sha256(
            Path(__file__)
        ),
    }

    manifest = save_report(
        output_dir,
        suite,
        records,
        metrics,
    )

    print()
    print("=" * 80)
    print("MULTI-WORKFLOW V2 RESULTS")

    print()

    for name in metric_names:

        print(f"{name}: {counts[name]}")

    print()

    print(
        "Strict pass rate:",
        f"{metrics['strict_pass_rate']:.2%}",
    )

    print(
        "Semantic exact match:",
        f"{metrics['semantic_exact_match_rate']:.2%}",
    )

    print(
        "Inference p50:",
        metrics["inference_latency_ms"]["p50"],
        "ms",
    )

    print(
        "Execution p50:",
        metrics["execution_latency_ms"]["p50"],
        "ms",
    )

    print(
        "Pipeline p50:",
        metrics["pipeline_latency_ms"]["p50"],
        "ms",
    )

    print(
        "Pipeline p95:",
        metrics["pipeline_latency_ms"]["p95"],
        "ms",
    )

    print("Input tokens:", total_input_tokens)
    print("Output tokens:", total_output_tokens)

    print()
    print("Manifest:", manifest)
    print("Research database:", database_path)

    return 1 if counts["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())