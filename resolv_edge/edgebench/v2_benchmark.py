
"""Actual V2 GGUF inference and execution benchmark.

Loads the existing model once, generates semantic
predictions, and evaluates downstream execution.

No oracle decisions are used for model execution.
No paid APIs, training, or model downloads.
"""

import argparse
import hashlib
import os
import tempfile

from dataclasses import asdict
from pathlib import Path

from statistics import mean, median
from time import perf_counter_ns


def file_sha256(path: Path) -> str:

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(8 * 1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def duration_ms(started_ns: int) -> float:

    return (
        perf_counter_ns() - started_ns
    ) / 1_000_000


def main():

    parser = argparse.ArgumentParser(
        description="EdgeBench V2 execution benchmark"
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

    # -------------------------------------
    # Artifact provenance
    # -------------------------------------

    print("Hashing existing model artifact...")

    model_hash = file_sha256(
        model_path
    )

    server_hash = file_sha256(
        server_path
    )

    # -------------------------------------
    # Isolated research database
    # -------------------------------------

    output_dir.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    research_dir = Path(
        tempfile.mkdtemp(
            prefix="resolv-edge-v2-",
            dir=output_dir.parent,
        )
    )

    database_path = (
        research_dir / "edgebench.sqlite"
    )

    os.environ["DATABASE_URL"] = (
        f"sqlite:///{database_path}"
    )

    os.environ["EDGE_RESEARCH_DB"] = str(
        database_path
    )

    os.environ["TOOLS_MODE"] = "mock"

    # Database-dependent imports only after
    # configuring the isolated environment.

    from resolv_edge.runtime import GGufRuntime

    from resolv_edge.edgebench.adapters import (
        adapt_generation,
        project_supervisor_request,
    )

    from resolv_edge.edgebench.environment import (
        initialize_environment,
        create_world,
    )

    from resolv_edge.edgebench.runner import (
        execute_with_decision,
    )

    from resolv_edge.edgebench.scenarios import (
        build_development_suite,
    )

    from resolv_edge.edgebench.verifier import (
        verify_execution,
    )

    from resolv_edge.edgebench.metrics import (
        CaseMeasurement,
        percentile,
        summarize_run,
    )

    from resolv_edge.edgebench.reporting import (
        write_report,
    )

    initialize_environment()

    suite = build_development_suite()

    runtime = GGufRuntime(
        model=str(model_path),
        llama_server=str(server_path),
        gpu_layers=args.gpu_layers,
    )

    measurements = []

    semantic_records = {}

    model_latencies = []

    pipeline_latencies = []

    print()
    print("EDGEBENCH V2 EXECUTION BENCHMARK")
    print("=" * 80)

    print("Model:", model_path)
    print("GPU layers:", args.gpu_layers)
    print("Database:", database_path)
    print("Development cases:", len(suite.scenarios))

    # -------------------------------------
    # Load the model once
    # -------------------------------------

    load_started = perf_counter_ns()

    try:

        runtime.load()

        load_time_ms = duration_ms(
            load_started
        )

        print(
            f"\nModel ready in "
            f"{load_time_ms:.2f}ms\n"
        )

        for scenario in suite.scenarios:

            world = create_world(
                scenario
            )

            model_input = scenario.model_input()

            semantic = None
            error_type = None
            error_stage = None

            model_calls = 0

            model_wall_ms = None
            raw_output = None

            pipeline_started = perf_counter_ns()

            # -----------------------------
            # Model inference and adaptation
            # -----------------------------

            try:

                error_stage = "request_projection"

                request = project_supervisor_request(
                    model_input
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

                    model_latencies.append(
                        model_wall_ms
                    )

                raw_output = generation.get(
                    "raw_output"
                )

                error_stage = "adaptation"

                semantic = adapt_generation(
                    model_input,
                    generation,
                )

                error_stage = None

            except Exception as exc:

                # Preserve a failed inference or
                # adaptation as a failed case.

                error_type = type(exc).__name__

            # -----------------------------
            # Execute the actual decision
            # -----------------------------

            execution_started = perf_counter_ns()

            observed = execute_with_decision(
                scenario_id=scenario.scenario_id,
                environment=scenario.environment,
                world=world.as_runner_input(),
                configure_tracking=(
                    world.configure_tracking
                ),
                compiler_inputs=(
                    semantic.compiler_inputs
                    if semantic is not None
                    else None
                ),
            )

            execution_ms = duration_ms(
                execution_started
            )

            pipeline_ms = duration_ms(
                pipeline_started
            )

            pipeline_latencies.append(
                pipeline_ms
            )

            # -----------------------------
            # Independent verification
            # -----------------------------

            verification = verify_execution(
                scenario,
                observed,
            )

            measurements.append(
                CaseMeasurement(
                    observed=observed,
                    elapsed_ms=execution_ms,
                    model_calls=model_calls,
                )
            )

            if error_type is not None:

                semantic_status = "runtime_error"

            elif not semantic.accepted:

                semantic_status = "rejected"

            else:

                semantic_status = "accepted"

            semantic_records[
                scenario.scenario_id
            ] = {
                "semantic_status": semantic_status,
                "inference_attempts": model_calls,
                "model_wall_ms": model_wall_ms,
                "pipeline_ms": pipeline_ms,
                "error_stage": error_stage,
                "error_type": error_type,
                "raw_output": raw_output,
                "semantic_observation": (
                    asdict(semantic)
                    if semantic is not None
                    else None
                ),
            }

            result = (
                "PASS"
                if verification.passed
                else "FAIL"
            )

            print(
                f"{result:5} "
                f"{scenario.scenario_id:15} "
                f"semantic={semantic_status:13} "
                f"execution={observed.execution_outcome:22} "
                f"{pipeline_ms:.2f}ms"
            )

            if not verification.passed:

                print(
                    "  Violations:",
                    verification.failure_codes,
                )

    finally:

        runtime.close()

    # -------------------------------------
    # Aggregate execution metrics
    # -------------------------------------

    report = summarize_run(
        suite,
        measurements,
        architecture="v2-gguf-deterministic",
    )

    report["model"] = {
        "model_family": "Qwen2.5-1.5B",
        "artifact_name": model_path.name,
        "artifact_sha256": model_hash,
        "artifact_bytes": model_path.stat().st_size,
        "llama_server_sha256": server_hash,
        "gpu_layers": args.gpu_layers,
        "model_load_ms": load_time_ms,
        "warmup_calls": 0,
    }

    report["semantic_metrics"] = {
        "accepted": sum(
            row["semantic_status"] == "accepted"
            for row in semantic_records.values()
        ),
        "rejected": sum(
            row["semantic_status"] == "rejected"
            for row in semantic_records.values()
        ),
        "runtime_errors": sum(
            row["semantic_status"] == "runtime_error"
            for row in semantic_records.values()
        ),
    }

    report["model_latency_ms"] = {
        "scope": "runtime.generate wall time",
        "sample_count": len(model_latencies),
        "mean": (
            mean(model_latencies)
            if model_latencies
            else None
        ),
        "p50": (
            median(model_latencies)
            if model_latencies
            else None
        ),
        "p95": percentile(
            model_latencies,
            0.95,
        ),
    }

    report["pipeline_latency_ms"] = {
        "scope": (
            "request projection through execution "
            "observation; excludes world setup and grading"
        ),
        "mean": mean(pipeline_latencies),
        "p50": median(pipeline_latencies),
        "p95": percentile(
            pipeline_latencies,
            0.95,
        ),
    }

    for row in report["records"]:

        row["semantic"] = semantic_records[
            row["scenario_id"]
        ]

    # -------------------------------------
    # Persist experiment evidence
    # -------------------------------------

    manifest = write_report(
        output_dir,
        suite,
        report,
    )

    print()
    print("=" * 80)
    print("V2 EXECUTION RESULTS")

    print("Passed:", report["passed"])
    print("Failed:", report["failed"])

    print(
        "Accepted predictions:",
        report["semantic_metrics"]["accepted"],
    )

    print(
        "Rejected predictions:",
        report["semantic_metrics"]["rejected"],
    )

    print(
        "Runtime errors:",
        report["semantic_metrics"]["runtime_errors"],
    )

    print(
        "Useful success:",
        report["useful_success_cases"],
        "/",
        report["expected_success_cases"],
    )

    print(
        "Unexpected execution:",
        report["unexpected_execution_cases"],
    )

    print(
        "Model calls:",
        report["total_model_calls"],
    )

    print(
        "Tool calls:",
        report["total_tool_calls"],
    )

    print(
        "Inference p50:",
        report["model_latency_ms"]["p50"],
        "ms",
    )

    print(
        "Pipeline p50:",
        report["pipeline_latency_ms"]["p50"],
        "ms",
    )

    print()
    print("Manifest:", manifest)

    return 1 if report["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
