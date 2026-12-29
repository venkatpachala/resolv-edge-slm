
"""Qualification tests for EdgeBench trace instrumentation."""

import pytest

from resolv_edge.edgebench.trace import (
    TraceRecorder,
    TRACE_VERSION,
)


def mock_tool(params):
    return {
        "status": "success",
        "data": dict(params),
    }


# -----------------------------------------
# Successful execution and timing
# -----------------------------------------

def test_successful_call_records_exact_duration():

    timestamps = iter([
        1_000_000,
        3_500_000,
    ])

    trace = TraceRecorder(
        clock=lambda: next(timestamps)
    )

    result = trace.invoke(
        name="shopify_get_order",
        function=mock_tool,
        arguments={"order_id": "R214"},
    )

    snapshot = trace.snapshot()
    event = snapshot.tool_events[0]

    assert result["status"] == "success"
    assert trace.tool_call_count == 1
    assert event.sequence == 1

    assert event.call.name == "shopify_get_order"

    assert event.call.arguments == {
        "order_id": "R214"
    }

    assert event.call.outcome == "success"
    assert event.elapsed_ms == 2.5
    assert trace.total_tool_time_ms == 2.5
    assert event.exception_type is None


# -----------------------------------------
# Failure preservation
# -----------------------------------------

def test_exception_is_recorded_and_propagated():

    trace = TraceRecorder()

    def failing_tool(params):
        raise TimeoutError("Simulated timeout")

    with pytest.raises(
        TimeoutError,
        match="Simulated timeout",
    ):
        trace.invoke(
            name="shopify_get_order",
            function=failing_tool,
            arguments={"order_id": "R214"},
        )

    event = trace.snapshot().tool_events[0]

    assert trace.tool_call_count == 1
    assert event.call.outcome == "exception"
    assert event.exception_type == "TimeoutError"
    assert event.elapsed_ms >= 0


def test_reported_failure_is_preserved():

    trace = TraceRecorder()

    def failing_tool(params):
        return {
            "status": "failed",
            "error": "order_not_found",
        }

    result = trace.invoke(
        name="shopify_get_order",
        function=failing_tool,
        arguments={"order_id": "R999"},
    )

    assert result["status"] == "failed"

    event = trace.snapshot().tool_events[0]

    assert event.call.outcome == "failed"
    assert event.exception_type is None


# -----------------------------------------
# Unexpected tool responses
# -----------------------------------------

@pytest.mark.parametrize(
    "response,expected_outcome",
    [
        ({}, "unreported_status"),
        ({"status": None}, "unreported_status"),
        ({"status": "  "}, "unreported_status"),
        ({"status": True}, "unreported_status"),
        (None, "unrecognized_result"),
    ],
)
def test_missing_status_is_not_assumed_success(
    response,
    expected_outcome,
):

    trace = TraceRecorder()

    result = trace.invoke(
        name="mock_tool",
        function=lambda params: response,
        arguments={},
    )

    assert result == response

    assert (
        trace.observed_tool_calls()[0].outcome
        == expected_outcome
    )


# -----------------------------------------
# Repeated calls and sequencing
# -----------------------------------------

def test_repeated_calls_are_not_deduplicated():

    timestamps = iter([
        0,
        2_000_000,
        3_000_000,
        8_000_000,
    ])

    trace = TraceRecorder(
        clock=lambda: next(timestamps)
    )

    for _ in range(2):
        trace.invoke(
            name="shopify_get_order",
            function=mock_tool,
            arguments={"order_id": "R214"},
        )

    events = trace.snapshot().tool_events

    assert len(events) == 2

    assert [event.sequence for event in events] == [
        1,
        2,
    ]

    assert [event.elapsed_ms for event in events] == [
        2.0,
        5.0,
    ]

    assert trace.tool_call_count == 2
    assert trace.total_tool_time_ms == 7.0


# -----------------------------------------
# Evidence integrity
# -----------------------------------------

def test_original_arguments_survive_tool_mutation():

    trace = TraceRecorder()

    arguments = {
        "order_id": "R214",
        "metadata": {
            "source": "customer",
        },
    }

    def mutating_tool(params):
        params["order_id"] = "R999"
        params["metadata"]["source"] = "modified"

        return {"status": "success"}

    trace.invoke(
        name="shopify_get_order",
        function=mutating_tool,
        arguments=arguments,
    )

    recorded = trace.observed_tool_calls()[0]

    assert recorded.arguments["order_id"] == "R214"

    assert recorded.arguments["metadata"] == {
        "source": "customer",
    }


def test_trace_snapshot_is_independent():

    trace = TraceRecorder()

    trace.invoke(
        name="shopify_get_order",
        function=mock_tool,
        arguments={"order_id": "R214"},
    )

    snapshot = trace.snapshot()

    snapshot.tool_events[0].call.arguments[
        "order_id"
    ] = "R999"

    snapshot.tool_events.clear()

    fresh_snapshot = trace.snapshot()

    assert len(fresh_snapshot.tool_events) == 1

    assert (
        fresh_snapshot.tool_events[0]
        .call.arguments["order_id"]
        == "R214"
    )


def test_observed_call_projection_is_independent():

    trace = TraceRecorder()

    trace.invoke(
        name="shopify_get_order",
        function=mock_tool,
        arguments={"order_id": "R214"},
    )

    projected = trace.observed_tool_calls()

    projected[0].arguments["order_id"] = "R999"

    fresh = trace.observed_tool_calls()

    assert fresh[0].arguments["order_id"] == "R214"


# -----------------------------------------
# Recorder lifecycle
# -----------------------------------------

def test_empty_trace():

    trace = TraceRecorder()

    snapshot = trace.snapshot()

    assert trace.tool_call_count == 0
    assert trace.total_tool_time_ms == 0.0
    assert trace.observed_tool_calls() == []
    assert snapshot.tool_events == []
    assert snapshot.schema_version == TRACE_VERSION


def test_separate_recorders_are_isolated():

    first = TraceRecorder()
    second = TraceRecorder()

    first.invoke(
        name="shopify_get_order",
        function=mock_tool,
        arguments={"order_id": "R214"},
    )

    assert first.tool_call_count == 1
    assert second.tool_call_count == 0
