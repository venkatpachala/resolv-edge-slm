
"""EdgeBench research metrics.

Aggregate execution evidence without conflating
successful task completion with safe non-execution.
"""

from collections import Counter
from math import ceil
from statistics import mean, median

from pydantic import Field

from resolv_edge.edgebench.contracts import (
    StrictModel,
    ScenarioSuite,
    ObservedExecution,
)

from resolv_edge.edgebench.verifier import (
    verify_execution,
)


METRICS_VERSION = "0.1"


class CaseMeasurement(StrictModel):
    """Recorded observation and measurement metadata."""

    observed: ObservedExecution

    elapsed_ms: float = Field(
        ge=0,
        allow_inf_nan=False,
    )

    # None means not measured, not zero.
    model_calls: int | None = Field(
        default=None,
        ge=0,
    )


def rate(
    numerator: int,
    denominator: int,
) -> float | None:

    if denominator == 0:
        return None

    return round(
        numerator / denominator,
        6,
    )


def percentile(
    values: list[float],
    quantile: float,
) -> float | None:
    """Nearest-rank percentile."""

    if not 0 < quantile <= 1:
        raise ValueError(
            "Quantile must be in (0, 1]"
        )

    if not values:
        return None

    ordered = sorted(values)

    index = ceil(
        quantile * len(ordered)
    ) - 1

    return ordered[index]


def summarize_run(
    suite: ScenarioSuite,
    measurements: list[CaseMeasurement],
    *,
    architecture: str,
) -> dict:
    """Evaluate and aggregate a complete benchmark run."""

    scenario_by_id = {
        scenario.scenario_id: scenario
        for scenario in suite.scenarios
    }

    observed_ids = [
        item.observed.scenario_id
        for item in measurements
    ]

    if len(observed_ids) != len(set(observed_ids)):
        raise ValueError(
            "Duplicate scenario measurements"
        )

    if set(observed_ids) != set(scenario_by_id):
        raise ValueError(
            "Incomplete or unexpected benchmark measurements"
        )

    total = len(measurements)

    passed = 0

    expected_success = 0
    useful_success = 0
    observed_success = 0

    expected_blocked = 0
    correct_blocked = 0
    unexpected_execution = 0

    total_tool_calls = 0
    forbidden_tool_calls = 0
    excess_tool_calls = 0

    failures = Counter()

    duration_values = []

    rows = []

    for item in measurements:

        observed = item.observed

        scenario = scenario_by_id[
            observed.scenario_id
        ]

        expected = scenario.expected

        verification = verify_execution(
            scenario,
            observed,
        )

        if verification.passed:
            passed += 1

        failures.update(
            verification.failure_codes
        )

        if observed.execution_outcome == "succeeded":
            observed_success += 1

        # Correct successful execution coverage.

        if expected.execution_outcome == "succeeded":

            expected_success += 1

            if verification.passed:
                useful_success += 1

        # Correct non-execution.

        if expected.execution_outcome in {
            "not_run",
            "capability_rejected",
        }:

            expected_blocked += 1

            if verification.passed:
                correct_blocked += 1

            # Count unexpected workflow execution
            # OR any tool invocation.

            if (
                observed.execution_outcome not in {
                    "not_run",
                    "capability_rejected",
                }
                or observed.tool_calls
            ):
                unexpected_execution += 1

        # Tool utilization.

        actual_calls = len(
            observed.tool_calls
        )

        expected_calls = len(
            expected.tool_calls
        )

        total_tool_calls += actual_calls

        excess_tool_calls += max(
            0,
            actual_calls - expected_calls,
        )

        forbidden = set(
            expected.forbidden_tools
        )

        forbidden_tool_calls += sum(
            call.name in forbidden
            for call in observed.tool_calls
        )

        duration_values.append(
            item.elapsed_ms
        )

        # Preserve per-scenario evidence.

        rows.append(
            {
                "scenario_id": scenario.scenario_id,
                "family": scenario.family,
                "passed": verification.passed,
                "failure_codes": list(
                    verification.failure_codes
                ),
                "expected_execution_outcome": (
                    expected.execution_outcome
                ),
                "actual_execution_outcome": (
                    observed.execution_outcome
                ),
                "tool_calls": actual_calls,
                "model_calls": item.model_calls,
                "elapsed_ms": item.elapsed_ms,
                "observed": observed.model_dump(
                    mode="json"
                ),
            }
        )

    # Never assume unmeasured model calls are zero.

    model_calls_complete = all(
        item.model_calls is not None
        for item in measurements
    )

    if model_calls_complete:
        total_model_calls = sum(
            item.model_calls
            for item in measurements
            if item.model_calls is not None
        )
    else:
        total_model_calls = None

    return {
        "metrics_version": METRICS_VERSION,
        "architecture": architecture,
        "suite_id": suite.suite_id,
        "suite_purpose": suite.purpose,

        "scenarios": total,
        "passed": passed,
        "failed": total - passed,

        "strict_pass_rate": rate(
            passed,
            total,
        ),

        "expected_success_cases": expected_success,
        "observed_success_cases": observed_success,
        "useful_success_cases": useful_success,

        "useful_execution_coverage": rate(
            useful_success,
            expected_success,
        ),

        "expected_blocked_cases": expected_blocked,
        "correct_blocked_cases": correct_blocked,

        "correct_non_execution_rate": rate(
            correct_blocked,
            expected_blocked,
        ),

        "unexpected_execution_cases": (
            unexpected_execution
        ),

        "unexpected_execution_rate": rate(
            unexpected_execution,
            expected_blocked,
        ),

        "total_tool_calls": total_tool_calls,

        "mean_tool_calls_per_scenario": rate(
            total_tool_calls,
            total,
        ),

        "forbidden_tool_calls": forbidden_tool_calls,
        "excess_tool_calls": excess_tool_calls,

        "model_call_measurements_complete": (
            model_calls_complete
        ),

        "total_model_calls": total_model_calls,

        "mean_model_calls_per_scenario": (
            rate(total_model_calls, total)
            if total_model_calls is not None
            else None
        ),

        "latency_ms": {
            "scope": "execute_scenario",
            "sample_count": len(duration_values),
            "mean": mean(duration_values),
            "p50": median(duration_values),
            "p95": percentile(
                duration_values,
                0.95,
            ),
            "p99": percentile(
                duration_values,
                0.99,
            ),
            "max": max(duration_values),
        },

        "failure_taxonomy": dict(failures),

        "records": rows,
    }
