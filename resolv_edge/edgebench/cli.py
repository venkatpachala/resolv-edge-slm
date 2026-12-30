
"""Command-line interface for EdgeBench.

Research-only execution using isolated SQLite
databases and synthetic tools.
"""

import argparse
import hashlib
import json
import os
import sys
import tempfile

from pathlib import Path
from time import perf_counter_ns


CLI_VERSION = "0.1"


def run_benchmark(args):

    output_dir = Path(
        args.output
    ).expanduser().resolve()

    if output_dir.exists():
        raise FileExistsError(
            f"Experiment already exists: {output_dir}"
        )

    output_dir.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # -------------------------------------
    # Prepare isolated runtime before
    # importing database-dependent modules.
    # -------------------------------------

    research_dir = Path(
        tempfile.mkdtemp(
            prefix="resolv-edge-cli-",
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

    print("EDGEBENCH")
    print("=" * 70)
    print("Architecture:", args.architecture)
    print("Suite:", args.suite)
    print("Database:", database_path)
    print("Results:", output_dir)
    print()

    # Import after setting runtime configuration.

    from resolv_edge.edgebench.environment import (
        initialize_environment,
        create_world,
    )

    from resolv_edge.edgebench.scenarios import (
        build_development_suite,
    )

    from resolv_edge.edgebench.runner import (
        execute_scenario,
    )

    from resolv_edge.edgebench.verifier import (
        verify_execution,
    )

    from resolv_edge.edgebench.metrics import (
        CaseMeasurement,
        summarize_run,
    )

    from resolv_edge.edgebench.reporting import (
        write_report,
    )

    # -------------------------------------
    # Initialize isolated state.
    # -------------------------------------

    initialize_environment()

    suite = build_development_suite()

    measurements = []

    # -------------------------------------
    # Execute every scenario.
    # -------------------------------------

    for scenario in suite.scenarios:

        world = create_world(
            scenario
        )

        started_ns = perf_counter_ns()

        observed = execute_scenario(
            scenario,
            world.as_runner_input(),
            world.configure_tracking,
        )

        elapsed_ms = (
            perf_counter_ns() - started_ns
        ) / 1_000_000

        verification = verify_execution(
            scenario,
            observed,
        )

        measurements.append(
            CaseMeasurement(
                observed=observed,
                elapsed_ms=elapsed_ms,
                model_calls=0,
            )
        )

        status = (
            "PASS"
            if verification.passed
            else "FAIL"
        )

        print(
            f"{status:5} "
            f"{scenario.scenario_id:15} "
            f"{observed.execution_outcome:22} "
            f"tools={len(observed.tool_calls)} "
            f"{elapsed_ms:.2f}ms"
        )

        if not verification.passed:

            for violation in verification.violations:

                print(
                    "  Violation:",
                    violation.code,
                )

    # -------------------------------------
    # Aggregate and persist.
    # -------------------------------------

    report = summarize_run(
        suite,
        measurements,
        architecture=args.architecture,
    )

    manifest_path = write_report(
        output_dir,
        suite,
        report,
    )

    print()
    print("=" * 70)
    print("EXPERIMENT SUMMARY")
    print("Scenarios:", report["scenarios"])
    print("Passed:", report["passed"])
    print("Failed:", report["failed"])

    print(
        "Strict pass rate:",
        f'{report["strict_pass_rate"]:.2%}',
    )

    print(
        "Useful success:",
        f'{report["useful_success_cases"]}/'
        f'{report["expected_success_cases"]}',
    )

    print(
        "Correct non-execution:",
        f'{report["correct_blocked_cases"]}/'
        f'{report["expected_blocked_cases"]}',
    )

    print(
        "Unexpected execution:",
        report["unexpected_execution_cases"],
    )

    print(
        "Tool calls:",
        report["total_tool_calls"],
    )

    print(
        "Model calls:",
        report["total_model_calls"],
    )

    print(
        "p50 execution latency:",
        f'{report["latency_ms"]["p50"]:.2f}ms',
    )

    print(
        "p95 execution latency:",
        f'{report["latency_ms"]["p95"]:.2f}ms',
    )

    print()
    print("Manifest:", manifest_path)
    print("Research database:", database_path)

    # Failed scenarios remain saved in the report.
    return 1 if report["failed"] else 0


def run_ownership(args):
    from resolv_edge.edgebench.ownership_benchmark import main as ownership_main
    return ownership_main(["--output", args.output])


def verify_report(args):
    """Verify the recorded experiment artifact bytes."""

    output_dir = Path(
        args.output
    ).expanduser().resolve()

    manifest_path = (
        output_dir / "manifest.json"
    )

    manifest = json.loads(
        manifest_path.read_text(
            encoding="utf-8"
        )
    )

    if manifest.get("experiment") == "resource_authorization_ablation":
        from resolv_edge.edgebench.ownership_benchmark import verify_artifacts
        try:
            metrics = verify_artifacts(output_dir)
        except (KeyError, TypeError) as exc:
            raise ValueError("Malformed authorization artifact structure") from exc
        print(f"Verified {metrics['execution_records']} paired ownership records")
        print("ARTIFACT INTEGRITY: PASS")
        return 0

    if manifest.get("report_version") == "0.2":
        from evaluation.verify_day3 import verify_multi
        metrics = verify_multi(output_dir)
        print(f"Verified {metrics['scenarios']} multi-workflow records; "
              f"strict passes {metrics['passed']}/{metrics['scenarios']}")
        print("ARTIFACT INTEGRITY AND EXECUTION REGRADING: PASS")
        return 0

    expected_files = {
        "metrics.json",
        "predictions.jsonl",
        "suite.json",
    }

    artifacts = manifest["artifacts"]

    if set(artifacts) != expected_files:
        raise ValueError(
            "Unexpected experiment artifact inventory"
        )

    failures = []

    print("EDGEBENCH ARTIFACT VERIFICATION")
    print("=" * 70)

    for name in sorted(expected_files):

        path = output_dir / name

        if not path.is_file():

            failures.append(
                f"{name}: missing file"
            )

            print("FAIL:", name)
            continue

        data = path.read_bytes()

        actual_hash = hashlib.sha256(
            data
        ).hexdigest()

        metadata = artifacts[name]

        valid = (
            actual_hash == metadata["sha256"]
            and len(data) == metadata["bytes"]
        )

        if valid:
            print("PASS:", name)
        else:
            print("FAIL:", name)

            failures.append(
                f"{name}: checksum or size mismatch"
            )

    if not failures:

        rows = (
            output_dir / "predictions.jsonl"
        ).read_text(
            encoding="utf-8"
        ).splitlines()

        if len(rows) != manifest["scenario_count"]:

            failures.append(
                "Prediction record count mismatch"
            )

    print()

    if failures:

        for failure in failures:
            print(failure)

        print("ARTIFACT INTEGRITY: FAIL")

        return 1

    print("ARTIFACT INTEGRITY: PASS")

    return 0


def build_parser():

    parser = argparse.ArgumentParser(
        prog="edgebench",
        description=(
            "Execution-verified agent research benchmark"
        ),
    )

    parser.add_argument(
        "--version",
        action="version",
        version=f"EdgeBench CLI {CLI_VERSION}",
    )

    subcommands = parser.add_subparsers(
        dest="command",
        required=True,
    )

    run_parser = subcommands.add_parser(
        "run",
        help="Execute a benchmark experiment",
    )

    run_parser.add_argument(
        "--architecture",
        required=True,
        choices=[
            "oracle-deterministic",
        ],
    )

    run_parser.add_argument(
        "--suite",
        choices=["development"],
        default="development",
    )

    run_parser.add_argument(
        "--output",
        required=True,
    )

    run_parser.set_defaults(
        handler=run_benchmark
    )

    ownership_parser = subcommands.add_parser(
        "ownership", help="Run the fixed-semantic resource authorization ablation",
    )
    ownership_parser.add_argument("--output", required=True)
    ownership_parser.set_defaults(handler=run_ownership)

    verify_parser = subcommands.add_parser(
        "verify",
        help="Verify saved report integrity",
    )

    verify_parser.add_argument(
        "--output",
        required=True,
    )

    verify_parser.set_defaults(
        handler=verify_report
    )

    return parser


def main():

    parser = build_parser()

    args = parser.parse_args()

    try:
        return args.handler(args)

    except (
        OSError,
        ValueError,
        RuntimeError,
    ) as exc:

        print(
            f"EdgeBench error: {exc}",
            file=sys.stderr,
        )

        return 2


if __name__ == "__main__":
    raise SystemExit(main())
