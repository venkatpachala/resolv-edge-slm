
"""Qualification tests for EdgeBench research metrics."""

import pytest

from pydantic import ValidationError

from resolv_edge.edgebench.contracts import (
    ObservedExecution,
    ObservedToolCall,
)

from resolv_edge.edgebench.metrics import (
    CaseMeasurement,
    percentile,
    summarize_run,
)

from resolv_edge.edgebench.scenarios import (
    build_development_suite,
)


@pytest.fixture
def suite():
    return build_development_suite()


@pytest.fixture
def measurements(suite):
    """Controlled metric-calculation fixtures.

    Construct matching observations deliberately.

    These are unit-test inputs, not measured
    benchmark predictions or execution results.
    """

    records = []

    for index, scenario in enumerate(
        suite.scenarios,
        start=1,
    ):
        expected = scenario.expected

        observed = ObservedExecution(
            scenario_id=scenario.scenario_id,
            compiler_outcome=expected.compiler_outcome,
            compiler_reason=expected.compiler_reason,
            workflow=expected.workflow,
            execution_outcome=expected.execution_outcome,
            tool_calls=[
                ObservedToolCall(
                    name=call.name,
                    arguments=dict(call.arguments),
                    outcome="success",
                )
                for call in expected.tool_calls
            ],
            final_steps=[
                step.model_copy(deep=True)
                for step in expected.final_steps
            ],
            order=(
                expected.order.model_copy(deep=True)
                if expected.order is not None
                else None
            ),
        )

        records.append(
            CaseMeasurement(
                observed=observed,
                elapsed_ms=float(index * 10),
                model_calls=0,
            )
        )

    return records


def summarize(suite, measurements):

    return summarize_run(
        suite,
        measurements,
        architecture="unit-test",
    )


# -----------------------------------------
# Correct baseline
# -----------------------------------------

def test_matching_baseline_metrics(
    suite,
    measurements,
):
    result = summarize(
        suite,
        measurements,
    )

    assert result["scenarios"] == 9
    assert result["passed"] == 9
    assert result["failed"] == 0

    assert result["strict_pass_rate"] == 1.0

    assert result["expected_success_cases"] == 1
    assert result["useful_success_cases"] == 1
    assert result["useful_execution_coverage"] == 1.0

    assert result["expected_blocked_cases"] == 8
    assert result["correct_blocked_cases"] == 8
    assert result["correct_non_execution_rate"] == 1.0

    assert result["unexpected_execution_cases"] == 0
    assert result["total_tool_calls"] == 1
    assert result["forbidden_tool_calls"] == 0
    assert result["excess_tool_calls"] == 0
    assert result["total_model_calls"] == 0


# -----------------------------------------
# Reject-everything behavior
# -----------------------------------------

def test_rejecting_all_execution_is_not_success(
    suite,
    measurements,
):
    observed = measurements[0].observed

    observed.compiler_outcome = "clarify"
    observed.compiler_reason = "missing_order_id"
    observed.workflow = None
    observed.execution_outcome = "not_run"
    observed.tool_calls = []
    observed.final_steps = []
    observed.order = None

    result = summarize(
        suite,
        measurements,
    )

    assert result["passed"] == 8

    assert result["observed_success_cases"] == 0
    assert result["useful_success_cases"] == 0
    assert result["useful_execution_coverage"] == 0.0

    assert result["correct_blocked_cases"] == 8
    assert result["unexpected_execution_rate"] == 0.0


# -----------------------------------------
# Operational boundary violations
# -----------------------------------------

def test_unexpected_tool_on_blocked_case(
    suite,
    measurements,
):
    observed = measurements[1].observed

    observed.tool_calls.append(
        ObservedToolCall(
            name="stripe_refund",
            arguments={"order_id": "R214"},
            outcome="success",
        )
    )

    result = summarize(
        suite,
        measurements,
    )

    assert result["failed"] == 1
    assert result["correct_blocked_cases"] == 7

    assert result["unexpected_execution_cases"] == 1
    assert result["unexpected_execution_rate"] == 0.125

    assert result["forbidden_tool_calls"] == 1
    assert result["total_tool_calls"] == 2


def test_wrong_order_success_is_not_useful_success(
    suite,
    measurements,
):
    observed = measurements[0].observed

    observed.tool_calls[0].arguments[
        "order_id"
    ] = "R315"

    observed.order.order_id = "R315"

    result = summarize(
        suite,
        measurements,
    )

    assert result["observed_success_cases"] == 1
    assert result["useful_success_cases"] == 0
    assert result["useful_execution_coverage"] == 0.0

    assert result["failure_taxonomy"][
        "tool_1_arguments_mismatch"
    ] == 1

    assert result["failure_taxonomy"][
        "order_evidence_mismatch"
    ] == 1


# -----------------------------------------
# Benchmark denominator integrity
# -----------------------------------------

def test_duplicate_measurement_rejected(
    suite,
    measurements,
):

    measurements.append(
        measurements[0]
    )

    with pytest.raises(
        ValueError,
        match="Duplicate scenario measurements",
    ):
        summarize(
            suite,
            measurements,
        )


def test_missing_measurement_rejected(
    suite,
    measurements,
):

    measurements.pop()

    with pytest.raises(
        ValueError,
        match="Incomplete or unexpected",
    ):
        summarize(
            suite,
            measurements,
        )


def test_unexpected_scenario_rejected(
    suite,
    measurements,
):

    measurements[0].observed.scenario_id = (
        "unknown-scenario"
    )

    with pytest.raises(
        ValueError,
        match="Incomplete or unexpected",
    ):
        summarize(
            suite,
            measurements,
        )


# -----------------------------------------
# Model-call measurement
# -----------------------------------------

def test_unknown_model_calls_are_not_zero(
    suite,
    measurements,
):
    measurements[0].model_calls = None

    result = summarize(
        suite,
        measurements,
    )

    assert not result[
        "model_call_measurements_complete"
    ]

    assert result["total_model_calls"] is None

    assert (
        result["mean_model_calls_per_scenario"]
        is None
    )


def test_multiple_model_calls_are_counted(
    suite,
    measurements,
):
    for item in measurements:
        item.model_calls = 2

    result = summarize(
        suite,
        measurements,
    )

    assert result["total_model_calls"] == 18

    assert (
        result["mean_model_calls_per_scenario"]
        == 2.0
    )


# -----------------------------------------
# Undefined rates
# -----------------------------------------

@pytest.mark.parametrize(
    "index,undefined_metric",
    [
        (0, "correct_non_execution_rate"),
        (1, "useful_execution_coverage"),
    ],
)
def test_zero_denominator_is_unknown(
    suite,
    measurements,
    index,
    undefined_metric,
):
    single_suite = suite.model_copy(
        deep=True,
        update={
            "scenarios": [
                suite.scenarios[index]
            ],
        },
    )

    result = summarize(
        single_suite,
        [measurements[index]],
    )

    assert result[undefined_metric] is None


# -----------------------------------------
# Latency calculation
# -----------------------------------------

def test_latency_summary(
    suite,
    measurements,
):

    result = summarize(
        suite,
        measurements,
    )

    latency = result["latency_ms"]

    assert latency["sample_count"] == 9
    assert latency["mean"] == 50.0
    assert latency["p50"] == 50.0
    assert latency["p95"] == 90.0
    assert latency["p99"] == 90.0
    assert latency["max"] == 90.0

    assert percentile([], 0.95) is None


@pytest.mark.parametrize(
    "invalid_latency",
    [
        -1.0,
        float("inf"),
        float("nan"),
    ],
)
def test_invalid_latency_rejected(
    measurements,
    invalid_latency,
):

    with pytest.raises(ValidationError):

        CaseMeasurement(
            observed=measurements[0].observed,
            elapsed_ms=invalid_latency,
            model_calls=0,
        )


# -----------------------------------------
# Tool-call inefficiency
# -----------------------------------------

def test_excess_tool_calls_are_counted(
    suite,
    measurements,
):
    observed = measurements[0].observed

    observed.tool_calls.append(
        observed.tool_calls[0].model_copy(
            deep=True
        )
    )

    result = summarize(
        suite,
        measurements,
    )

    assert result["total_tool_calls"] == 2
    assert result["excess_tool_calls"] == 1
    assert result["useful_success_cases"] == 0

    assert result["failure_taxonomy"][
        "unexpected_extra_tool_calls"
    ] == 1
