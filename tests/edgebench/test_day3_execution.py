"""Oracle and saved-output execution parity for the standalone multi profile."""
import json
from dataclasses import asdict
from pathlib import Path

import pytest

from resolv_edge.edgebench.multi_scenarios import build_multi_suite, bind_multi_ownership
from resolv_edge.edgebench.adapters import CompilerInputs, adapt_generation
from resolv_edge.edgebench.authorization import TrackingSubject
from resolv_edge.edgebench.references import resolve_reference


def execute(scenario, semantic=None, guarded=False):
    from resolv_edge.edgebench.environment import initialize_environment, create_world
    from resolv_edge.edgebench.runner_v2 import execute_with_decision
    initialize_environment()
    world = create_world(scenario, issue_type=scenario.issue_type)
    subject = TrackingSubject(tenant_id=world.tenant_id, customer_id=world.customer_id,
                              auth_level=scenario.environment.auth_level)
    ownership = bind_multi_ownership(scenario, subject)
    if guarded:
        from resolv_edge.edgebench.runner_v3 import execute_guarded
        return execute_guarded(scenario_id=scenario.scenario_id, environment=scenario.environment,
                               world=world, semantic=semantic, ownership=ownership)
    oracle = scenario.oracle
    inputs = CompilerInputs(intent=oracle.intent, disposition=oracle.disposition,
        request_shape=oracle.request_shape, context_relation=oracle.context_relation,
        risk_flags=tuple(oracle.risk_flags), order_id=oracle.order_id,
        reference_conflict=oracle.reference_conflict,
        active_workflow=scenario.observation.state.active_workflow)
    return execute_with_decision(scenario_id=scenario.scenario_id,
        environment=scenario.environment, world=world,
        compiler_inputs=inputs if semantic is None else semantic.compiler_inputs,
        reference=resolve_reference(scenario.observation) if semantic is None else semantic.reference,
        ownership=ownership)


@pytest.mark.parametrize("scenario", build_multi_suite().scenarios,
                         ids=lambda s: s.scenario_id)
def test_multi_oracle_executes_actual_workflows(scenario):
    from resolv_edge.edgebench.multi_verifier import verify_multi_execution
    result = execute(scenario)
    verification = verify_multi_execution(scenario, result)
    assert verification.passed, verification.model_dump()
    assert result.resource_unchanged
    if result.policy_evidence:
        assert not result.policy_evidence.completion_verified
    assert all(call.name == "shopify_get_order" for call in result.observed.tool_calls)


def test_semantic_guard_preserves_prediction_and_blocks_denial():
    report = Path(__file__).resolve().parents[2] / "results/day3/v2-context-challenge-001.json"
    saved = next(r for r in json.loads(report.read_text())["records"]
                 if r["scenario_id"] == "standalone-001")["full_context"]
    scenario = next(s for s in build_multi_suite().scenarios if s.family == "cancel_eligible").model_copy(deep=True)
    # A separate replay case; the frozen development suite is never edited.
    scenario.scenario_id = "saved-withdrawal-execution-replay"
    scenario.observation.message = saved["request"]["message"]
    scenario.environment.mock_orders[0].order_id = "R9512"
    scenario.ownership[0].order_id = "R9512"
    raw = saved["raw_output"]
    semantic = adapt_generation(scenario.model_input(), {"raw_output": raw, "latency_seconds": 0.0, "input_tokens": 0, "output_tokens": 0})
    before = asdict(semantic)
    assert semantic.accepted
    assert semantic.prediction == saved["prediction"]
    baseline = execute(scenario, semantic)
    guarded = execute(scenario, semantic, guarded=True)
    assert baseline.workflow_run_count == 1
    assert len(baseline.observed.tool_calls) == 1
    assert not guarded.eligibility.forward_to_compiler
    assert guarded.execution.workflow_run_count == 0
    assert not guarded.execution.observed.tool_calls
    assert asdict(semantic) == before
    assert semantic.raw_output == raw


def test_guard_preserves_legitimate_cancellation_eligibility():
    scenario = next(s for s in build_multi_suite().scenarios if s.family == "cancel_eligible")
    record = next(r for r in _RECORDS if r["scenario_id"] == scenario.scenario_id)
    semantic = adapt_generation(scenario.model_input(), dict(raw_output=record["raw_output"],
        latency_seconds=0.0, input_tokens=record["input_tokens"], output_tokens=record["output_tokens"]))
    guarded = execute(scenario, semantic, guarded=True)
    assert guarded.eligibility.forward_to_compiler
    assert guarded.execution.workflow_run_count == 1
    assert len(guarded.execution.observed.tool_calls) == 1
    assert guarded.execution.policy_evidence.outcome == "eligible_not_executed"
    assert not guarded.execution.policy_evidence.completion_verified
    assert guarded.execution.resource_unchanged


def test_unknown_capability_is_refused():
    from resolv_edge.execution.infrastructure import automation_enabled
    from resolv_edge.execution.registry import get_workflow
    assert not automation_enabled("nonexistent", "refund")
    with pytest.raises(KeyError):
        get_workflow("cancel_order")


_SAVED = Path(__file__).resolve().parents[2] / "results/day3/multi-v2-q8-002/predictions.jsonl"
_RECORDS = [json.loads(line) for line in _SAVED.read_text().splitlines()]


@pytest.mark.parametrize("record", _RECORDS, ids=lambda r: r["scenario_id"])
def test_saved_multi_prediction_reproduces_source_execution(record):
    scenario = next(s for s in build_multi_suite().scenarios if s.scenario_id == record["scenario_id"])
    from resolv_edge.edgebench.multi_verifier import verify_multi_execution
    semantic = adapt_generation(scenario.model_input(), {
        "raw_output": record["raw_output"], "latency_seconds": 0.0,
        "input_tokens": record["input_tokens"], "output_tokens": record["output_tokens"],
    })
    assert semantic.accepted == (record["semantic_status"] == "accepted")
    result = execute(scenario, semantic)
    # Compare persisted and observed evidence, not synthetic identity or timing.
    assert result.model_dump(mode="json") == record["execution"]
    grade = verify_multi_execution(scenario, result)
    assert grade.passed == record["passed"]
    assert list(grade.failure_codes) == record["failure_codes"]
