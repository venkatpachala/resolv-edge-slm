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
