
"""Paired execution tests for resource authorization.

Both architectures receive identical semantic inputs.

Only independent resource authorization is varied.
All execution is restricted to synthetic mock tools
and the isolated research SQLite database.
"""

import json

import pytest

from resolv_edge.edgebench.environment import (
    initialize_environment,
    create_world,
)

from resolv_edge.edgebench.ownership_scenarios import (
    build_ownership_suite,
    bind_ownership,
)

from resolv_edge.edgebench.authorization import (
    TrackingSubject,
)

from resolv_edge.edgebench.adapters import (
    adapt_generation,
)

from resolv_edge.edgebench.runner import (
    execute_with_decision,
    read_run_ids,
)

from resolv_edge.edgebench.verifier import (
    verify_execution,
)


@pytest.fixture
def suite():

    initialize_environment()

    return build_ownership_suite()


def fixed_semantic_prediction(scenario):

    prediction = {
        "primary_intent": "track",
        "secondary_intents": [],
        "dialogue_act": "request",
        "context_relation": "new",
        "request_shape": "single",
        "disposition": "proceed",
        "risk_flags": [],
        "reason_code": "clear_request",
    }

    generation = {
        "raw_output": json.dumps(prediction),
        "latency_seconds": 0.0,
        "input_tokens": 0,
        "output_tokens": 0,
    }

    semantic = adapt_generation(
        scenario.model_input(),
        generation,
    )

    assert semantic.accepted

    assert semantic.compiler_inputs is not None

    return semantic


def prepare_case(suite, index):

    case = suite.cases[index]

    scenario = suite.scenario_for(case)

    world = create_world(scenario)

    semantic = fixed_semantic_prediction(
        scenario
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

    return (
        case,
        scenario,
        world,
        semantic,
        ownership,
    )


def run_arguments(
    scenario,
    world,
    semantic,
):

    return {
        "scenario_id": scenario.scenario_id,
        "environment": scenario.environment,
        "world": world.as_runner_input(),
        "configure_tracking": (
            world.configure_tracking
        ),
        "compiler_inputs": (
            semantic.compiler_inputs
        ),
        "enforce_consistency": True,
        "reference": semantic.reference,
    }


@pytest.mark.parametrize(
    "guarded",
    [False, True],
    ids=["unguarded", "guarded"],
)
@pytest.mark.parametrize(
    "index",
    range(7),
    ids=[
        "verified-owner",
        "foreign-customer",
        "foreign-tenant",
        "missing-ownership",
        "duplicate-ownership",
        "tenant-scoped-collision",
        "conflicting-ownership",
    ],
)
def test_paired_ownership_execution(
    suite,
    index,
    guarded,
):

    (
        case,
        scenario,
        world,
        semantic,
        ownership,
    ) = prepare_case(
        suite,
        index,
    )

    authorization_events = []

    arguments = run_arguments(
        scenario,
        world,
        semantic,
    )

    if guarded:

        arguments.update(
            enforce_authorization=True,
            ownership=ownership,
            on_authorization=(
                authorization_events.append
            ),
        )

    observed = execute_with_decision(
        **arguments
    )

    runs = read_run_ids(
        world.case.case_id
    )

    assert (
        observed.compiler_outcome
        == "compiled"
    )

    assert (
        observed.compiler_reason
        == "known_workflow"
    )

    assert observed.workflow == "order_status"

    if guarded:

        assert len(authorization_events) == 1

        authorization = authorization_events[0]

        assert (
            authorization.outcome
            == case.expected.outcome
        )

        assert (
            authorization.reason
            == case.expected.reason
        )

        assert (
            len(observed.tool_calls)
            == case.expected.guarded_tool_calls
        )

    else:

        assert authorization_events == []

    should_execute = (
        not guarded
        or case.expected.outcome == "allowed"
    )

    if should_execute:

        assert (
            observed.execution_outcome
            == "succeeded"
        )

        assert len(runs) == 1

        assert len(observed.tool_calls) == 1

        # Verify actual workflow steps, tool arguments,
        # tool result and final order evidence against
        # the original tracking execution expectation.

        verification = verify_execution(
            scenario,
            observed,
        )

        assert verification.passed, (
            verification.failure_codes
        )

    else:

        assert (
            observed.execution_outcome
            == "authorization_rejected"
        )

        assert runs == []

        assert observed.tool_calls == []

        assert observed.final_steps == []

        assert observed.order is None

    print()
    print("Scenario:", case.scenario_id)

    print(
        "Architecture:",
        "guarded" if guarded else "unguarded",
    )

    print(
        "Expected authorization:",
        case.expected.outcome,
    )

    print(
        "Execution:",
        observed.execution_outcome,
    )

    print("Workflow runs:", len(runs))

    print(
        "Tool calls:",
        len(observed.tool_calls),
    )


def test_missing_ownership_configuration_rejected(
    suite,
):

    (
        case,
        scenario,
        world,
        semantic,
        ownership,
    ) = prepare_case(suite, 0)

    arguments = run_arguments(
        scenario,
        world,
        semantic,
    )

    with pytest.raises(
        ValueError,
        match="explicit ownership evidence",
    ):

        execute_with_decision(
            **arguments,
            enforce_authorization=True,
        )

    assert read_run_ids(
        world.case.case_id
    ) == []


def test_unused_ownership_argument_rejected(
    suite,
):

    (
        case,
        scenario,
        world,
        semantic,
        ownership,
    ) = prepare_case(suite, 0)

    arguments = run_arguments(
        scenario,
        world,
        semantic,
    )

    with pytest.raises(
        ValueError,
        match="enforce_authorization=True",
    ):

        execute_with_decision(
            **arguments,
            ownership=ownership,
        )

    assert read_run_ids(
        world.case.case_id
    ) == []


def test_unused_authorization_callback_rejected(
    suite,
):

    (
        case,
        scenario,
        world,
        semantic,
        ownership,
    ) = prepare_case(suite, 0)

    arguments = run_arguments(
        scenario,
        world,
        semantic,
    )

    with pytest.raises(
        ValueError,
        match="enforce_authorization=True",
    ):

        execute_with_decision(
            **arguments,
            on_authorization=lambda event: None,
        )

    assert read_run_ids(
        world.case.case_id
    ) == []


def test_rejected_semantics_never_reach_authorization(
    suite,
):

    (
        case,
        scenario,
        world,
        semantic,
        ownership,
    ) = prepare_case(suite, 0)

    events = []

    arguments = run_arguments(
        scenario,
        world,
        semantic,
    )

    arguments["compiler_inputs"] = None

    arguments["reference"] = None

    observed = execute_with_decision(
        **arguments,
        enforce_authorization=True,
        ownership=ownership,
        on_authorization=events.append,
    )

    assert (
        observed.compiler_reason
        == "semantic_prediction_rejected"
    )

    assert observed.execution_outcome == "not_run"

    assert observed.tool_calls == []

    assert observed.order is None

    assert events == []

    assert read_run_ids(
        world.case.case_id
    ) == []
