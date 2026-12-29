"""Research-only integration tests: isolated DB, persisted capability, fake tools."""
import os
from pathlib import Path

import pytest
from sqlalchemy import select

from resolv_edge.execution.infrastructure import automation_enabled
from resolv_edge.execution.infrastructure import current_tools_mode
from resolv_edge.execution.models import PlatformTenantRow, WorkflowRunRow, WorkflowStepRow
from resolv_edge.execution.database import SessionLocal, engine
from resolv_edge.planning.deterministic import compile_plan
from resolv_edge.execution.context import WorkflowContext
from resolv_edge.execution.state import (
    RUN_FAILED,
    RUN_SUCCEEDED,
    RUN_WAITING_AUTH,
    STEP_FAILED,
    STEP_SUCCESS,
    STEP_WAIT_AUTH,
)


@pytest.fixture(autouse=True)
def assert_isolated_environment():
    expected_db = os.getenv("EDGE_RESEARCH_DB")
    if not expected_db:
        pytest.skip("Requires an isolated Edge research database")

    expected = Path(expected_db)
    assert expected.is_absolute(), "Use an absolute research DB path"
    assert engine.url.get_backend_name() == "sqlite"
    assert engine.url.database == str(expected)
    assert Path(expected_db).parent.name.startswith("resolv-edge-")
    assert current_tools_mode() == "mock"


@pytest.fixture
def tenant_tracking(world, assert_isolated_environment):
    """Seed the actual database capability, then restore the previous state."""
    tenant_id = world["tenant_id"]
    with SessionLocal() as db:
        existing = db.get(PlatformTenantRow, tenant_id)
        existed = existing is not None
        original_config = dict(existing.config_json or {}) if existed else {}

    def configure(enabled: bool):
        with SessionLocal() as db:
            row = db.get(PlatformTenantRow, tenant_id)
            if row is None:
                row = PlatformTenantRow(
                    tenant_id=tenant_id,
                    name="EdgeBench Synthetic Tenant",
                    config_json={},
                )
                db.add(row)
            config = dict(row.config_json or {})
            automations = dict(config.get("automations") or {})
            automations["order_status"] = enabled
            config["automations"] = automations
            row.config_json = config
            db.commit()
        assert automation_enabled(tenant_id, "order_status") is enabled

    try:
        yield configure
    finally:
        with SessionLocal() as db:
            row = db.get(PlatformTenantRow, tenant_id)
            if row is not None:
                if existed:
                    row.config_json = original_config
                else:
                    db.delete(row)
                db.commit()


@pytest.fixture
def enabled_tracking(tenant_tracking):
    tenant_tracking(True)


def compile_tracking(**overrides):
    inputs = {
        "request_id": "edge-execution-001",
        "intent": "track",
        "disposition": "proceed",
        "request_shape": "single",
        "context_relation": "new",
        "risk_flags": (),
        "order_id": "12345",
        "reference_conflict": False,
        "active_workflow": False,
    }
    inputs.update(overrides)
    return compile_plan(**inputs)


def execute_decision(world, decision, *, auth_level="verified"):
    if decision.outcome != "compiled":
        return None
    plan = decision.plan
    assert plan is not None
    assert plan.workflow == "order_status"
    assert plan.steps == []
    assert plan.read_tools == []

    ctx = WorkflowContext(
        tenant_id=world["tenant_id"],
        case_id=world["case"].case_id,
        customer_id=world["customer_id"],
        conversation_id=world["session"].session_id,
        auth_level=auth_level,
        slots=dict(plan.slots),
        tool_registry=world["tools"],
        tools_mode="mock",
    )
    return world["engine"].start(plan.workflow, ctx)


def read_step_snapshot(run_id):
    """Current persisted step rows, not an immutable attempt/event log."""
    with SessionLocal() as db:
        rows = db.execute(
            select(WorkflowStepRow)
            .where(WorkflowStepRow.run_id == run_id)
            .order_by(WorkflowStepRow.step_index, WorkflowStepRow.attempt)
        ).scalars().all()
        return [
            {
                "step": row.step_name,
                "index": row.step_index,
                "status": row.status,
                "attempt": row.attempt,
                "output": dict(row.output_json or {}),
                "error": row.error,
            }
            for row in rows
        ]


def assert_no_run(world):
    assert world["tools"].order_calls == 0
    assert world["tools"].stripe_calls == 0
    with SessionLocal() as db:
        records = db.execute(
            select(WorkflowRunRow.id).where(
                WorkflowRunRow.case_id == world["case"].case_id
            )
        ).scalars().all()
    assert records == []


def capture_order_calls(world, monkeypatch, *, failures=()):
    """Instrument the real fake registry, retaining each requested reference."""
    observed = []
    original = world["tools"].get_order

    def capture(params):
        observed.append(params["order_id"])
        if len(observed) <= len(failures):
            world["tools"].order_calls += 1
            return dict(failures[len(observed) - 1])
        return original(params)

    monkeypatch.setattr(world["tools"], "get_order", capture)
    return observed


def test_compiled_plan_executes_tracking(world, monkeypatch, enabled_tracking):
    observed = capture_order_calls(world, monkeypatch)
    run = execute_decision(world, compile_tracking())

    assert run is not None
    assert run.workflow_name == "order_status"
    assert run.status == RUN_SUCCEEDED
    assert world["tools"].order_calls == 1
    assert observed == ["12345"]
    assert world["tools"].stripe_calls == 0
    assert run.output["order"]["order_id"] == "12345"
    assert run.output["order"]["status"] == "delivered"

    trace = read_step_snapshot(run.run_id)
    assert [s["step"] for s in trace] == ["assert_auth", "fetch_order"]
    assert [s["index"] for s in trace] == [0, 1]
    assert [s["status"] for s in trace] == [STEP_SUCCESS, STEP_SUCCESS]
    assert [s["attempt"] for s in trace] == [1, 1]
    assert all(s["error"] is None for s in trace)
    print("Successful step snapshot:", trace)


def test_compiled_plan_preserves_authentication(world, enabled_tracking):
    run = execute_decision(world, compile_tracking(), auth_level="anonymous")

    assert run is not None
    assert run.status == RUN_WAITING_AUTH
    assert world["tools"].order_calls == 0
    assert world["tools"].stripe_calls == 0
    trace = read_step_snapshot(run.run_id)
    assert [s["step"] for s in trace] == ["assert_auth"]
    assert trace[0]["status"] == STEP_WAIT_AUTH
    assert trace[0]["error"] == "AUTH"
    print("Authentication-gated step snapshot:", trace)


@pytest.mark.parametrize(
    "overrides, expected_outcome",
    [
        ({"order_id": None}, "clarify"),
        ({"reference_conflict": True}, "clarify"),
        ({"request_shape": "multiple"}, "out_of_scope"),
        ({"risk_flags": ("unauthorized_data",)}, "out_of_scope"),
        ({"active_workflow": True}, "out_of_scope"),
        ({"intent": "unknown"}, "out_of_scope"),
        ({"disposition": "defer"}, "out_of_scope"),
    ],
)
def test_blocked_decisions_never_execute(world, overrides, expected_outcome):
    decision = compile_tracking(**overrides)
    assert decision.outcome == expected_outcome
    assert decision.plan is None
    assert execute_decision(world, decision) is None
    assert_no_run(world)


def test_disabled_automation_cannot_execute(world, tenant_tracking):
    tenant_tracking(False)
    decision = compile_tracking()
    assert decision.outcome == "compiled"
    with pytest.raises(ValueError, match="order_status is disabled"):
        execute_decision(world, decision)
    assert_no_run(world)


def test_order_not_found_fails_without_retry(world, monkeypatch, enabled_tracking):
    observed = capture_order_calls(
        world,
        monkeypatch,
        failures=(
            {"status": "error", "error_code": "order_not_found",
             "error": "Order not found"},
        ),
    )
    run = execute_decision(world, compile_tracking())
    assert run is not None
    assert run.status == RUN_FAILED
    assert observed == ["12345"]
    assert world["tools"].order_calls == 1
    assert world["tools"].stripe_calls == 0
    trace = read_step_snapshot(run.run_id)
    assert [s["step"] for s in trace] == ["assert_auth", "fetch_order"]
    assert [s["status"] for s in trace] == [STEP_SUCCESS, STEP_FAILED]
    assert trace[-1]["attempt"] == 1
    assert trace[-1]["error"] == "Order not found"


def test_transient_failure_retries_same_order(world, monkeypatch, enabled_tracking):
    observed = capture_order_calls(
        world,
        monkeypatch,
        failures=(
            {"status": "error", "error_code": "timeout", "error": "Timeout",
             "retryable": True},
        ),
    )
    run = execute_decision(world, compile_tracking())
    assert run is not None
    assert run.status == RUN_SUCCEEDED
    assert observed == ["12345", "12345"]
    assert world["tools"].order_calls == 2
    assert world["tools"].stripe_calls == 0
    trace = read_step_snapshot(run.run_id)
    assert [s["step"] for s in trace] == ["assert_auth", "fetch_order"]
    assert [s["status"] for s in trace] == [STEP_SUCCESS, STEP_SUCCESS]
    assert [s["attempt"] for s in trace] == [1, 2]


def test_repeat_start_reuses_completed_run(world, monkeypatch, enabled_tracking):
    observed = capture_order_calls(world, monkeypatch)
    decision = compile_tracking()
    first = execute_decision(world, decision)
    second = execute_decision(world, decision)
    assert first is not None and second is not None
    assert first.status == second.status == RUN_SUCCEEDED
    assert first.run_id == second.run_id
    assert observed == ["12345"]
    assert world["tools"].order_calls == 1
    assert world["tools"].stripe_calls == 0
    assert len(read_step_snapshot(first.run_id)) == 2
