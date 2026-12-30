"""Research execution with semantic eligibility enforcement.

Preserves the historical V2 execution runner while adding
a pre-compilation semantic eligibility boundary.

This is a runner version, not a new model checkpoint.
"""

from __future__ import annotations

import json

from dataclasses import dataclass

from resolv_edge.contracts import (
    SupervisorPrediction,
)

from resolv_edge.edgebench.runner_v2 import (
    MultiWorkflowExecution,
    execute_with_decision as execute_v2,
)

from resolv_edge.edgebench.semantic_eligibility import (
    EligibilityDecision,
    evaluate_semantic_eligibility,
)


VERSION = "edgebench-runner-v0.3"


@dataclass(frozen=True)
class GuardedExecution:

    eligibility: EligibilityDecision

    execution: MultiWorkflowExecution


def execute_guarded(
    *,
    scenario_id,
    environment,
    world,
    semantic,
    ownership,
) -> GuardedExecution:

    """Execute through the semantic eligibility boundary.

    The semantic observation must originate from the
    existing validated generation adapter.
    """

    prediction = None

    accepted = (
        semantic is not None
        and semantic.accepted is True
    )

    if accepted and semantic.prediction is not None:

        try:

            prediction = (
                SupervisorPrediction.model_validate_json(
                    json.dumps(semantic.prediction)
                )
            )

        except (ValueError, TypeError):

            accepted = False

    eligibility = evaluate_semantic_eligibility(
        prediction=prediction,
        accepted=accepted,
    )

    if (
        eligibility.forward_to_compiler
        and semantic.compiler_inputs is None
    ):

        eligibility = EligibilityDecision(
            forward_to_compiler=False,
            reason="missing_compiler_inputs",
        )

    if eligibility.forward_to_compiler:

        compiler_inputs = semantic.compiler_inputs

        reference = semantic.reference

    else:

        # Reuse the existing runner's qualified
        # non-execution path.

        compiler_inputs = None

        reference = None

    execution = execute_v2(
        scenario_id=scenario_id,
        environment=environment,
        world=world,
        compiler_inputs=compiler_inputs,
        reference=reference,
        ownership=ownership,
    )

    # Defense in depth: blocked semantic predictions
    # must not create execution effects.

    if not eligibility.forward_to_compiler:

        if execution.workflow_run_count != 0:

            raise RuntimeError(
                "Semantic rejection created a workflow"
            )

        if execution.observed.tool_calls:

            raise RuntimeError(
                "Semantic rejection invoked a tool"
            )

        if execution.observed.final_steps:

            raise RuntimeError(
                "Semantic rejection executed workflow steps"
            )

        if execution.observed.order is not None:

            raise RuntimeError(
                "Semantic rejection returned order evidence"
            )

        if not execution.resource_unchanged:

            raise RuntimeError(
                "Semantic rejection mutated resources"
            )

    return GuardedExecution(
        eligibility=eligibility,
        execution=execution,
    )