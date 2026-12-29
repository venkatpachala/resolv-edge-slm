
"""Semantic adapters for EdgeBench.

Project benchmark observations into the frozen
V2 supervisor contract and convert accepted
predictions into deterministic compiler inputs.

No oracle labels or expected outcomes are used.
"""

import hashlib
import json

from dataclasses import dataclass, asdict
from typing import Any

from resolv_edge.contracts import (
    SupervisorRequest,
)

from resolv_edge.runtime import (
    assess,
    messages,
)

from resolv_edge.edgebench.contracts import (
    ModelInput,
)

from resolv_edge.edgebench.references import (
    ReferenceResolution,
    resolve_reference,
)


ADAPTER_VERSION = "0.1"


# -----------------------------------------
# Model-independent compiler inputs
# -----------------------------------------

@dataclass(frozen=True)
class CompilerInputs:

    intent: str

    disposition: str

    request_shape: str

    context_relation: str

    risk_flags: tuple[str, ...]

    order_id: str | None

    reference_conflict: bool

    active_workflow: bool

    def as_kwargs(
        self,
        request_id: str,
    ) -> dict[str, Any]:

        return {
            "request_id": request_id,
            **asdict(self),
        }


# -----------------------------------------
# Structured semantic observation
# -----------------------------------------

@dataclass(frozen=True)
class SemanticObservation:

    compiler_inputs: CompilerInputs | None

    reference: ReferenceResolution

    prediction: dict[str, Any] | None

    advisory_route: str | None

    validation_error: str | None

    raw_output: str

    request_json: str

    messages_sha256: str

    generation_latency_ms: float

    input_tokens: int

    output_tokens: int

    @property
    def accepted(self) -> bool:

        return self.compiler_inputs is not None


# -----------------------------------------
# Historical V2 request projection
# -----------------------------------------

def project_supervisor_request(
    model_input: ModelInput,
) -> SupervisorRequest:
    """Project only supported historical input fields."""

    observation = model_input.observation

    state = observation.state

    payload = {
        "message": observation.message,
        "context": {
            "active_intent": state.active_intent,
            "auth_level": model_input.auth_level,
        },
    }

    return SupervisorRequest.model_validate_json(
        json.dumps(payload)
    )


def fingerprint_messages(
    request: SupervisorRequest,
) -> str:
    """Fingerprint logical model messages.

    This does not claim to hash tokenized input
    or the complete HTTP request bytes.
    """

    serialized = json.dumps(
        messages(request),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")

    return hashlib.sha256(
        serialized
    ).hexdigest()


# -----------------------------------------
# Prediction adaptation
# -----------------------------------------

def adapt_generation(
    model_input: ModelInput,
    generation: dict[str, Any],
) -> SemanticObservation:
    """Validate and adapt an actual runtime generation."""

    request = project_supervisor_request(
        model_input
    )

    reference = resolve_reference(
        model_input.observation
    )

    # Reuse the existing frozen V2 contract,
    # context validator, and advisory routing.

    assessment = assess(
        request,
        generation,
    )

    prediction = assessment["prediction"]

    compiler_inputs = None

    if assessment["accepted_prediction"]:

        if prediction is None:
            raise RuntimeError(
                "Accepted prediction is missing"
            )

        compiler_inputs = CompilerInputs(
            intent=prediction["primary_intent"],
            disposition=prediction["disposition"],
            request_shape=prediction["request_shape"],
            context_relation=prediction[
                "context_relation"
            ],
            risk_flags=tuple(
                prediction["risk_flags"]
            ),
            order_id=reference.order_id,
            reference_conflict=(
                reference.reference_conflict
            ),
            active_workflow=(
                model_input.observation.state
                .active_workflow
            ),
        )

    return SemanticObservation(
        compiler_inputs=compiler_inputs,
        reference=reference,
        prediction=prediction,
        advisory_route=assessment["advisory_route"],
        validation_error=assessment["validation_error"],
        raw_output=generation["raw_output"],
        request_json=request.model_dump_json(),
        messages_sha256=fingerprint_messages(
            request
        ),
        generation_latency_ms=assessment[
            "generation_latency_ms"
        ],
        input_tokens=assessment["input_tokens"],
        output_tokens=assessment["output_tokens"],
    )
