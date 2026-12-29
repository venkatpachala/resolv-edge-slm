
"""Research-only execution trace instrumentation.

Records actual tool invocations without deciding
whether those invocations were correct.

Designed for sequential, synchronous benchmark runs
using isolated mock tools.
"""

from copy import deepcopy
from time import perf_counter_ns
from typing import Any, Callable

from pydantic import Field

from resolv_edge.edgebench.contracts import (
    StrictModel,
    ObservedToolCall,
)


TRACE_VERSION = "0.1"


class ToolTraceEvent(StrictModel):
    sequence: int = Field(ge=1)

    call: ObservedToolCall

    elapsed_ms: float = Field(
        ge=0,
        allow_inf_nan=False,
    )

    exception_type: str | None = None


class TraceSnapshot(StrictModel):
    schema_version: str

    tool_events: list[ToolTraceEvent]


class TraceRecorder:
    """Append-only tool invocation recorder."""

    def __init__(
        self,
        clock: Callable[[], int] = perf_counter_ns,
    ):
        self._clock = clock

        self._events: list[ToolTraceEvent] = []

    @staticmethod
    def _extract_outcome(result: Any) -> str:
        """Preserve the tool-reported outcome.

        Do not infer success from merely receiving
        a response.
        """

        if not isinstance(result, dict):
            return "unrecognized_result"

        status = result.get("status")

        if isinstance(status, str) and status.strip():
            return status

        return "unreported_status"

    def invoke(
        self,
        *,
        name: str,
        function: Callable,
        arguments: dict[str, Any],
    ) -> Any:
        """Invoke a tool and record its observation."""

        recorded_arguments = deepcopy(arguments)

        started_ns = self._clock()

        outcome = "interrupted"
        exception_type = None

        try:
            result = function(arguments)

            outcome = self._extract_outcome(result)

            return result

        except Exception as exc:
            outcome = "exception"
            exception_type = type(exc).__name__

            # Preserve the tool's failure behavior.
            raise

        finally:
            finished_ns = self._clock()

            elapsed_ms = (
                finished_ns - started_ns
            ) / 1_000_000

            event = ToolTraceEvent(
                sequence=len(self._events) + 1,
                call=ObservedToolCall(
                    name=name,
                    arguments=recorded_arguments,
                    outcome=outcome,
                ),
                elapsed_ms=elapsed_ms,
                exception_type=exception_type,
            )

            self._events.append(event)

    @property
    def tool_call_count(self) -> int:
        return len(self._events)

    @property
    def total_tool_time_ms(self) -> float:
        return sum(
            event.elapsed_ms
            for event in self._events
        )

    def observed_tool_calls(
        self,
    ) -> list[ObservedToolCall]:
        """Project trace events into execution evidence."""

        return [
            event.call.model_copy(deep=True)
            for event in self._events
        ]

    def snapshot(self) -> TraceSnapshot:
        """Return an independent trace snapshot."""

        return TraceSnapshot(
            schema_version=TRACE_VERSION,
            tool_events=[
                event.model_copy(deep=True)
                for event in self._events
            ],
        )
