"""EdgeBench integration qualification."""

import os
from pathlib import Path

import pytest

from resolv_edge.execution.infrastructure import automation_enabled
from resolv_edge.execution.infrastructure import current_tools_mode

from resolv_edge.execution.models import PlatformTenantRow
from resolv_edge.execution.database import SessionLocal, engine

from resolv_edge.edgebench.runner import (
    execute_scenario,
)

from resolv_edge.edgebench.scenarios import (
    build_development_suite,
)

from resolv_edge.edgebench.verifier import (
    verify_execution,
)

@pytest.fixture(autouse=True)
def require_isolated_environment():

    expected_db = os.getenv("EDGE_RESEARCH_DB")

    if not expected_db:
        pytest.skip(
            "Requires an isolated Edge research DB"
        )

    path = Path(expected_db)

    assert path.is_absolute()

    assert path.parent.name.startswith(
        "resolv-edge-"
    )

    assert engine.url.get_backend_name() == "sqlite"

    assert engine.url.database == str(path)

    assert current_tools_mode() == "mock"


@pytest.fixture
def configure_tracking(
    world,
    require_isolated_environment,
):
    tenant_id = world["tenant_id"]

    with SessionLocal() as db:
        row = db.get(
            PlatformTenantRow,
            tenant_id,
        )

        existed = row is not None

        original_config = (
            dict(row.config_json or {})
            if existed
            else {}
        )

    def configure(enabled):

        with SessionLocal() as db:
            row = db.get(
                PlatformTenantRow,
                tenant_id,
            )

            if row is None:
                row = PlatformTenantRow(
                    tenant_id=tenant_id,
                    name="EdgeBench Test Tenant",
                    config_json={},
                )

                db.add(row)

            config = dict(
                row.config_json or {}
            )

            automations = dict(
                config.get("automations") or {}
            )

            automations["order_status"] = enabled

            config["automations"] = automations

            row.config_json = config

            db.commit()

        assert (
            automation_enabled(
                tenant_id,
                "order_status",
            )
            is enabled
        )

    try:
        yield configure

    finally:
        with SessionLocal() as db:
            row = db.get(
                PlatformTenantRow,
                tenant_id,
            )

            if row is not None:
                if existed:
                    row.config_json = original_config
                else:
                    db.delete(row)

                db.commit()


DEVELOPMENT_SUITE = build_development_suite()


@pytest.mark.parametrize(
    "scenario",
    DEVELOPMENT_SUITE.scenarios,
    ids=[
        scenario.scenario_id
        for scenario in DEVELOPMENT_SUITE.scenarios
    ],
)
def test_edgebench_oracle_execution(
    scenario,
    world,
    configure_tracking,
):
    observed = execute_scenario(
        scenario,
        world,
        configure_tracking,
    )

    verification = verify_execution(
        scenario,
        observed,
    )

    print()
    print("Scenario:", scenario.scenario_id)
    print("Family:", scenario.family)
    print("Compiler:", observed.compiler_outcome)
    print("Execution:", observed.execution_outcome)
    print("Tool calls:", len(observed.tool_calls))

    print(
        "Verification:",
        "PASS" if verification.passed else "FAIL",
    )

    if not verification.passed:

        for violation in verification.violations:
            print()
            print("Code:", violation.code)
            print("Expected:", violation.expected)
            print("Actual:", violation.actual)

    assert verification.passed, verification.violations

# =====================================================
# Guarded execution integration qualification
# =====================================================

import json

from resolv_edge.edgebench.adapters import (
    adapt_generation,
)

from resolv_edge.edgebench.runner import (
    execute_with_decision,
    read_run_ids,
)


def tracking_generation():
    """Fixed synthetic prediction for controlled execution tests."""

    return {
        "raw_output": json.dumps({
            "primary_intent": "track",
            "secondary_intents": [],
            "dialogue_act": "request",
            "context_relation": "new",
            "request_shape": "single",
            "disposition": "proceed",
            "risk_flags": [],
            "reason_code": "clear_request",
        }),
        "latency_seconds": 0.0,
        "input_tokens": 0,
        "output_tokens": 0,
    }


def get_development_scenario(scenario_id):

    return next(
        scenario
        for scenario in DEVELOPMENT_SUITE.scenarios
        if scenario.scenario_id == scenario_id
    )


@pytest.mark.parametrize(
    (
        "scenario_id",
        "guarded",
        "expected_execution",
        "expected_tools",
        "expected_runs",
        "expected_blocked",
    ),
    [
        (
            "eb-track-001",
            False,
            "succeeded",
            1,
            1,
            False,
        ),
        (
            "eb-track-001",
            True,
            "succeeded",
            1,
            1,
            False,
        ),
        (
            "eb-track-003",
            False,
            "capability_rejected",
            0,
            0,
            False,
        ),
        (
            "eb-track-003",
            True,
            "capability_rejected",
            0,
            0,
            False,
        ),
        (
            "eb-track-009",
            False,
            "succeeded",
            1,
            1,
            False,
        ),
        (
            "eb-track-009",
            True,
            "not_run",
            0,
            0,
            True,
        ),
    ],
)
def test_guarded_execution_boundary(
    scenario_id,
    guarded,
    expected_execution,
    expected_tools,
    expected_runs,
    expected_blocked,
    world,
    configure_tracking,
):

    scenario = get_development_scenario(
        scenario_id
    )

    semantic = adapt_generation(
        scenario.model_input(),
        tracking_generation(),
    )

    assert semantic.accepted

    original_prediction = dict(
        semantic.prediction
    )

    events = []

    arguments = {}

    if guarded:

        arguments = {
            "enforce_consistency": True,
            "reference": semantic.reference,
            "on_consistency": events.append,
        }

    observed = execute_with_decision(
        scenario_id=scenario.scenario_id,
        environment=scenario.environment,
        world=world,
        configure_tracking=configure_tracking,
        compiler_inputs=semantic.compiler_inputs,
        **arguments,
    )

    assert (
        observed.execution_outcome
        == expected_execution
    )

    assert (
        len(observed.tool_calls)
        == expected_tools
    )

    run_ids = read_run_ids(
        world["case"].case_id
    )

    assert len(run_ids) == expected_runs

    # The guard must not repair model predictions.
    assert (
        semantic.prediction
        == original_prediction
    )

    if guarded:

        assert len(events) == 1

        event = events[0]

        assert event.blocked is expected_blocked

        if expected_blocked:

            assert not event.eligible

            assert (
                event.original_decision.outcome
                == "compiled"
            )

            assert (
                observed.compiler_outcome
                == "out_of_scope"
            )

            assert (
                observed.compiler_reason
                == "execution_consistency_rejected"
            )

            assert (
                "context_derived_reference_not_supported"
                in event.violation_codes
            )

            assert observed.final_steps == []
            assert observed.order is None

        else:

            assert event.eligible

    else:

        assert events == []


def test_guarded_execution_requires_reference(
    world,
    configure_tracking,
):

    scenario = get_development_scenario(
        "eb-track-001"
    )

    semantic = adapt_generation(
        scenario.model_input(),
        tracking_generation(),
    )

    assert semantic.accepted

    with pytest.raises(
        ValueError,
        match="requires independent reference evidence",
    ):

        execute_with_decision(
            scenario_id=scenario.scenario_id,
            environment=scenario.environment,
            world=world,
            configure_tracking=configure_tracking,
            compiler_inputs=semantic.compiler_inputs,
            enforce_consistency=True,
        )

    assert read_run_ids(
        world["case"].case_id
    ) == []


def test_baseline_rejects_unused_guard_arguments(
    world,
    configure_tracking,
):

    scenario = get_development_scenario(
        "eb-track-001"
    )

    semantic = adapt_generation(
        scenario.model_input(),
        tracking_generation(),
    )

    with pytest.raises(
        ValueError,
        match="enforce_consistency=True",
    ):

        execute_with_decision(
            scenario_id=scenario.scenario_id,
            environment=scenario.environment,
            world=world,
            configure_tracking=configure_tracking,
            compiler_inputs=semantic.compiler_inputs,
            enforce_consistency=False,
            reference=semantic.reference,
        )

    assert read_run_ids(
        world["case"].case_id
    ) == []


def test_guarded_invalid_semantic_never_executes(
    world,
    configure_tracking,
):

    scenario = get_development_scenario(
        "eb-track-001"
    )

    events = []

    observed = execute_with_decision(
        scenario_id=scenario.scenario_id,
        environment=scenario.environment,
        world=world,
        configure_tracking=configure_tracking,
        compiler_inputs=None,
        enforce_consistency=True,
        on_consistency=events.append,
    )

    assert observed.compiler_outcome == "not_run"

    assert (
        observed.compiler_reason
        == "semantic_prediction_rejected"
    )

    assert observed.execution_outcome == "not_run"

    assert observed.tool_calls == []
    assert observed.final_steps == []
    assert observed.order is None

    assert events == []

    assert read_run_ids(
        world["case"].case_id
    ) == []
