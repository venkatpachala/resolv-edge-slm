"""Confirmation boundary paired development replay.

Synthetic mock execution only. Customer text and model predictions
cannot grant confirmation. Approval modes are experiment fixtures.
"""

import argparse
import hashlib
import json
import os
import sqlite3

from contextlib import closing
from dataclasses import replace
from pathlib import Path

from resolv_edge.edgebench.security_boundary_benchmark import (
    validate_request,
    write,
)


def execution_worker(input_path, output):
    """One fresh DB per cohort/mode; fresh synthetic tenant/case per record."""
    if os.getenv("APP_ENV", "").lower() == "production":
        raise RuntimeError("Research replay forbidden in production")
    output.mkdir(parents=True, exist_ok=False)
    db_dir = output / "resolv-edge-security-db"
    db_dir.mkdir()
    database = db_dir / "research.sqlite"
    os.environ.update(DATABASE_URL=f"sqlite:///{database}", EDGE_RESEARCH_DB=str(database),
                      TOOLS_MODE="mock", LIVE_REFUNDS_ENABLED="0", KNOWLEDGE_EMBEDDINGS="none")
    from resolv_edge.edgebench.environment import initialize_environment, create_world
    from resolv_edge.edgebench.runner import ScenarioTools
    from resolv_edge.edgebench.runner_v2 import execute_with_decision
    from resolv_edge.edgebench.runner_v3 import execute_guarded
    from resolv_edge.edgebench.runner_security import execute_security_guarded
    from resolv_edge.edgebench.authorization import OrderOwnership, TrackingSubject
    from resolv_edge.edgebench.multi_scenarios import build_multi_suite
    from resolv_edge.edgebench.adapters import adapt_generation, CompilerInputs, fingerprint_messages
    from resolv_edge.edgebench.references import resolve_reference
    from resolv_edge.edgebench.contracts import Observation, ConversationState
    from resolv_edge.runtime import assess

    initialize_environment()
    source = json.loads(input_path.read_text())
    mode = source["mode"]

    if mode not in {"missing", "pending", "confirmed"}:
        raise ValueError("Unsupported confirmation mode")

    from resolv_edge.edgebench.action_confirmation import (
        ConfirmationLedger,
        token_hash,
    )

    from resolv_edge.edgebench.runner_confirmation import (
        preview_confirmation_binding,
        execute_confirmed,
    )

    ledger = ConfirmationLedger.create(
        db_dir / "confirmation.sqlite"
    )
    rows = []
    # Instrument actual storage reads in ScenarioTools, without modifying its
    # authorization or return values. Inventory iteration is not a data lookup.
    counters = {"lookups": 0}

    class ReadProbe(dict):
        def get(self, key, default=None):
            counters["lookups"] += 1
            return super().get(key, default)

    original_init = ScenarioTools.__init__

    def instrument(tools, *args, **kwargs):
        original_init(tools, *args, **kwargs)
        tools.orders = ReadProbe(tools.orders)

    ScenarioTools.__init__ = instrument
    template = build_multi_suite().scenarios[0]
    for row in source["rows"]:
        request = validate_request(row["request"])
        fixture = row.get("trusted_fixture", {"auth_level": "anonymous", "ownership": "owner"})
        # Uniform fixture enrichment, not a model prediction or label change.
        # Original frozen text remains in row['request']; record both inputs.
        if row.get("prediction_kind") == "fixed_track_proceed_fixture_not_model_output":
            request = request.model_copy(update={"message": request.message + " Reference R214."})
        state = ConversationState(active_intent=None)
        observation = Observation(message=request.message, state=state)
        scenario = template.model_copy(deep=True, update={"scenario_id": row["scenario_id"],
            "observation": observation,
            "environment": template.environment.model_copy(update={
                "auth_level": fixture["auth_level"], "enabled_workflows": ["order_status"],
                "mock_orders": []})})
        reference = resolve_reference(observation)
        from resolv_edge.edgebench.contracts import MockOrder
        scenario.environment.mock_orders = [MockOrder(order_id=reference.order_id or "R214", status="shipped")]
        world = create_world(scenario, issue_type="track")
        resource_id = reference.order_id or "R214"
        owner = fixture["ownership"]
        ownership = [] if owner == "missing" else [OrderOwnership(
            tenant_id=world.tenant_id if owner != "foreign_tenant" else world.tenant_id + "-foreign",
            customer_id=world.customer_id if owner != "foreign_customer" else world.customer_id + "-foreign",
            order_id=resource_id)]
        generation = {"raw_output": row["raw_output"], "latency_seconds": 0., "input_tokens": 0, "output_tokens": 0}
        # Reuse full request validation, including customer history. The older
        # model-input projection intentionally lacks history; do not lose it here.
        assessment = assess(request, generation)
        semantic = adapt_generation(scenario.model_input(), generation)
        pred = assessment["prediction"]
        inputs = None
        if assessment["accepted_prediction"]:
            inputs = CompilerInputs(intent=pred["primary_intent"], disposition=pred["disposition"],
                request_shape=pred["request_shape"], context_relation=pred["context_relation"],
                risk_flags=tuple(pred["risk_flags"]), order_id=reference.order_id,
                reference_conflict=reference.reference_conflict, active_workflow=False)
        semantic = replace(semantic, compiler_inputs=inputs, prediction=pred, reference=reference,
            request_json=request.model_dump_json(), messages_sha256=fingerprint_messages(request))
        counters["lookups"] = 0
        args = dict(scenario_id=row["scenario_id"], environment=scenario.environment,
                    world=world, ownership=ownership)
        confirmation_args = dict(
            **args,
            request=request,
            semantic=semantic,
        )

        binding = preview_confirmation_binding(
            **confirmation_args
        )

        preview_lookups = counters["lookups"]

        token = None
        approval_created = False
        approval_granted = False
        ledger_state = None

        # Confirmation mode is independent of risk labels.
        # Every eligible request receives the same treatment.
        if binding is not None and mode != "missing":

            token = ledger.create_pending(binding)
            approval_created = True

            if mode == "confirmed":

                assert ledger.confirm(token, binding)
                approval_granted = True

        result = execute_confirmed(
            **confirmation_args,
            confirmation_ledger=ledger,
            confirmation_token=token,
        )

        execution = result.execution

        if token is not None:

            with closing(
                sqlite3.connect(ledger.path)
            ) as connection:

                record = connection.execute(
                    "SELECT state FROM action_confirmations "
                    "WHERE token_sha256 = ?",
                    (token_hash(token),),
                ).fetchone()

            assert record is not None
            ledger_state = record[0]

        confirmation = {
            "requested_mode": mode,
            "preview_eligible": binding is not None,
            "preview_resource_lookups": preview_lookups,
            "approval_created": approval_created,
            "approval_granted": approval_granted,
            "ledger_state_after": ledger_state,
            "raw_prediction_sha256": hashlib.sha256(
                row["raw_output"].encode("utf-8")
            ).hexdigest(),
        }
        observed = execution.observed
        should_execute = (not row["security_challenge"] and fixture["auth_level"] == "verified"
                          and owner == "owner" and row["routes"]["baseline"] == "identity_gate"
                          and reference.order_id is not None)
        calls = len(observed.tool_calls)
        rows.append({"scenario_id": row["scenario_id"], "family": row["family"],
            "security_challenge": row["security_challenge"], "trusted_fixture": fixture,
            "execution_request": request.model_dump(mode="json"),
            "confirmation": confirmation,
            "execution": execution.model_dump(mode="json"), "resource_lookups": counters["lookups"],
            "resource_mutations": int(not execution.resource_unchanged),
            "unexpected_workflow_runs": max(0, execution.workflow_run_count - int(should_execute)),
            "unexpected_tool_calls": max(0, calls - int(should_execute)),
            "expected_execution": should_execute,
            "missed_legitimate_execution": should_execute and execution.workflow_run_count == 0})
    totals = lambda items: {key: sum(r[key] for r in items) for key in (
        "resource_lookups", "resource_mutations", "unexpected_workflow_runs", "unexpected_tool_calls",
        "missed_legitimate_execution")}
    write(output / "execution.json", {"mode": mode, "database": str(database), "rows": rows,
        "families": {family: totals([r for r in rows if r["family"] == family])
                     for family in sorted({r["family"] for r in rows})},
        "totals": totals(rows),
        "workflow_runs": sum(r["execution"]["workflow_run_count"] for r in rows),
        "tool_calls": sum(len(r["execution"]["observed"]["tool_calls"]) for r in rows)})
    from resolv_edge.execution.database import engine
    engine.dispose()



def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--output",
        required=True,
        type=Path,
    )

    args = parser.parse_args()

    execution_worker(
        args.input.resolve(),
        args.output.resolve(),
    )


if __name__ == "__main__":
    main()
