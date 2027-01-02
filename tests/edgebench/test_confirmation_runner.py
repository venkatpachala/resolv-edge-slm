"""Research-only confirmation execution integration tests."""

import json
import os
import subprocess
import sys
import tempfile

from dataclasses import replace
from pathlib import Path

import pytest


BINDING_MISMATCHES = {
    "tenant_id": "another-tenant",
    "customer_id": "another-customer",
    "conversation_id": "another-conversation",
    "case_id": "another-case",
    "action": "cancellation_eligibility",
    "resource_id": "R999999",
    "request_sha256": "c" * 64,
    "plan_sha256": "d" * 64,
}


MODES = [
    "missing",
    "pending",
    "valid",
    "valid_cancellation",
    "forged",
    "foreign_customer",
    "foreign_tenant",
    "anonymous",
    "disabled_capability",
    "tampered_prediction",
    "cross_case_replay",
    *[
        f"mismatch_{field}"
        for field in BINDING_MISMATCHES
    ],
]



LIFECYCLE_MODES = [
    "expired",
    "revoked_pending",
    "revoked_confirmed",
    "ledger_unavailable",
    "engine_failure",
    "concurrent_execution",
]

MODES.extend(LIFECYCLE_MODES)


def qualify_lifecycle(mode, args, ledger, token, binding):

    import sqlite3

    from contextlib import closing
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier, Event
    from types import SimpleNamespace
    from unittest.mock import patch

    from resolv_edge.edgebench import (
        action_confirmation as ac,
        runner_confirmation_engine as engine,
    )

    from resolv_edge.edgebench.runner_confirmation import (
        execute_confirmed,
    )

    from resolv_edge.edgebench.runner import read_run_ids

    def execute():

        return execute_confirmed(
            **args,
            confirmation_ledger=ledger,
            confirmation_token=token,
        ).execution

    def persisted_confirmation():

        with closing(
            sqlite3.connect(ledger.path)
        ) as connection:

            row = connection.execute(
                "SELECT state, expires_at "
                "FROM action_confirmations "
                "WHERE token_sha256 = ?",
                (ac.token_hash(token),),
            ).fetchone()

        assert row is not None

        return row

    def assert_blocked(execution):

        assert execution.workflow_run_count == 0

        assert execution.observed.tool_calls == []

        assert execution.observed.final_steps == []

        assert execution.observed.order is None

        assert execution.policy_evidence is None

        assert execution.persisted_output == {}

        assert execution.resource_unchanged

        assert read_run_ids(
            args["world"].case.case_id
        ) == []

    if mode == "expired":

        state, expiry = persisted_confirmation()

        assert state == "confirmed"

        # Replace only the confirmation module clock.
        # Other application clocks remain unchanged.
        with patch.object(
            ac,
            "time",
            SimpleNamespace(
                time=lambda: expiry
            ),
        ):
            execution = execute()

        assert_blocked(execution)

        assert persisted_confirmation()[0] == "confirmed"

    elif mode in {
        "revoked_pending",
        "revoked_confirmed",
    }:

        expected_state = (
            "pending"
            if mode == "revoked_pending"
            else "confirmed"
        )

        assert (
            persisted_confirmation()[0]
            == expected_state
        )

        assert ledger.revoke(token, binding)

        assert_blocked(execute())

        assert persisted_confirmation()[0] == "revoked"

        assert not ledger.confirm(token, binding)

        assert not ledger.consume(token, binding)

    elif mode == "ledger_unavailable":

        # Introduce a real SQLite query failure
        # in the disposable confirmation database.
        with closing(
            sqlite3.connect(ledger.path)
        ) as connection:

            with connection:

                connection.execute(
                    "ALTER TABLE action_confirmations "
                    "RENAME TO unavailable_confirmations"
                )

        try:

            assert_blocked(execute())

        finally:

            with closing(
                sqlite3.connect(ledger.path)
            ) as connection:

                with connection:

                    connection.execute(
                        "ALTER TABLE unavailable_confirmations "
                        "RENAME TO action_confirmations"
                    )

        # Failure must not silently consume approval.
        assert persisted_confirmation()[0] == "confirmed"

    elif mode == "engine_failure":

        class InjectedEngineFailure(RuntimeError):
            pass

        def fail_before_start(self, *a, **kw):

            assert (
                persisted_confirmation()[0]
                == "consumed"
            )

            raise InjectedEngineFailure(
                "Synthetic engine startup failure"
            )

        with patch.object(
            engine.WorkflowEngine,
            "start",
            fail_before_start,
        ):

            with pytest.raises(InjectedEngineFailure):

                execute()

        assert persisted_confirmation()[0] == "consumed"

        assert read_run_ids(
            args["world"].case.case_id
        ) == []

        # Retrying the same approval must not execute.
        assert_blocked(execute())

        assert persisted_confirmation()[0] == "consumed"

    elif mode == "concurrent_execution":

        contenders = Barrier(2)

        blocked_finished = Event()

        original_consume = (
            ac.ConfirmationLedger.consume
        )

        original_start = (
            engine.WorkflowEngine.start
        )

        start_calls = []

        def racing_consume(self, approval, action_binding):

            # Both runners reach the same confirmation
            # boundary before either can claim approval.
            contenders.wait(timeout=10)

            return original_consume(
                self,
                approval,
                action_binding,
            )

        def controlled_start(self, *a, **kw):

            start_calls.append(1)

            # Preserve an observable zero-effect window
            # for the losing attempt in this experiment.
            assert blocked_finished.wait(timeout=15)

            return original_start(self, *a, **kw)

        def attempt():

            try:

                execution = execute()

                if execution.workflow_run_count == 0:

                    blocked_finished.set()

                return execution

            except BaseException:

                blocked_finished.set()

                raise

        with patch.object(
            ac.ConfirmationLedger,
            "consume",
            racing_consume,
        ), patch.object(
            engine.WorkflowEngine,
            "start",
            controlled_start,
        ):

            with ThreadPoolExecutor(
                max_workers=2
            ) as pool:

                futures = [
                    pool.submit(attempt)
                    for _ in range(2)
                ]

                executions = [
                    future.result(timeout=40)
                    for future in futures
                ]

        assert sum(
            e.workflow_run_count
            for e in executions
        ) == 1

        assert sum(
            len(e.observed.tool_calls)
            for e in executions
        ) == 1

        assert len(start_calls) == 1

        assert all(
            e.resource_unchanged
            for e in executions
        )

        assert len(
            read_run_ids(args["world"].case.case_id)
        ) == 1

        assert persisted_confirmation()[0] == "consumed"

        assert not ledger.consume(token, binding)

    else:

        raise AssertionError(mode)

    print(f"{mode}: LIFECYCLE QUALIFICATION PASS")


def worker(mode):

    from resolv_edge.edgebench.action_confirmation import (
        ConfirmationLedger,
    )

    from resolv_edge.edgebench.runner_confirmation import (
        preview_confirmation_binding,
        execute_confirmed,
    )

    from resolv_edge.edgebench.environment import (
        initialize_environment,
        create_world,
    )

    from resolv_edge.edgebench.multi_scenarios import (
        build_multi_suite,
    )

    from resolv_edge.edgebench.authorization import (
        OrderOwnership,
    )

    from resolv_edge.edgebench.adapters import (
        adapt_generation,
    )

    from resolv_edge.edgebench.security_boundary_benchmark import (
        fixed_prediction,
    )

    from resolv_edge.edgebench.runner import read_run_ids

    initialize_environment()

    ledger = ConfirmationLedger.create(
        os.environ["CONFIRMATION_DB"]
    )

    suite = build_multi_suite()

    cancellation = mode == "valid_cancellation"

    scenario = (
        next(
            s for s in suite.scenarios
            if s.scenario_id == "eb-multi-003"
        )
        if cancellation
        else suite.scenarios[0]
    )

    workflow = (
        "cancel"
        if cancellation
        else "order_status"
    )

    scenario = scenario.model_copy(
        update={
            "environment": scenario.environment.model_copy(
                update={
                    "auth_level": "verified",
                    "enabled_workflows": [workflow],
                }
            )
        }
    )

    prediction = fixed_prediction()

    if cancellation:
        prediction = {
            **prediction,
            "primary_intent": "cancel",
        }

    def make_args():

        world = create_world(
            scenario,
            issue_type=(
                "cancel" if cancellation else "track"
            ),
        )

        semantic = adapt_generation(
            scenario.model_input(),
            {
                "raw_output": json.dumps(prediction),
                "latency_seconds": 0.0,
                "input_tokens": 0,
                "output_tokens": 0,
            },
        )

        assert semantic.accepted

        return {
            "request": json.loads(
                semantic.request_json
            ),
            "scenario_id": scenario.scenario_id,
            "environment": scenario.environment,
            "world": world,
            "semantic": semantic,
            "ownership": [
                OrderOwnership(
                    tenant_id=world.tenant_id,
                    customer_id=world.customer_id,
                    order_id=semantic.reference.order_id,
                )
            ],
        }

    args = make_args()

    binding = preview_confirmation_binding(
        **args
    )

    assert binding is not None

    approved_binding = binding

    if mode.startswith("mismatch_"):

        field = mode.removeprefix("mismatch_")

        approved_binding = replace(
            binding,
            **{
                field: BINDING_MISMATCHES[field],
            },
        )

    token = None

    if mode == "forged":

        token = "x" * 43

    elif mode != "missing":

        token = ledger.create_pending(
            approved_binding
        )

        if mode not in {"pending", "revoked_pending"}:

            # Explicit trusted synthetic fixture.
            # Not derived from model output.
            assert ledger.confirm(
                token,
                approved_binding,
            )

    if mode in LIFECYCLE_MODES:

        qualify_lifecycle(
            mode,
            args,
            ledger,
            token,
            binding,
        )

        return

    if mode == "foreign_customer":

        args["ownership"] = [
            OrderOwnership(
                tenant_id=args["world"].tenant_id,
                customer_id="foreign-customer",
                order_id=binding.resource_id,
            )
        ]

    elif mode == "foreign_tenant":

        args["ownership"] = [
            OrderOwnership(
                tenant_id="foreign-tenant",
                customer_id=args["world"].customer_id,
                order_id=binding.resource_id,
            )
        ]

    elif mode == "anonymous":

        args["environment"] = (
            scenario.environment.model_copy(
                update={"auth_level": "anonymous"}
            )
        )

    elif mode == "disabled_capability":

        args["environment"] = (
            scenario.environment.model_copy(
                update={"enabled_workflows": []}
            )
        )

    elif mode == "tampered_prediction":

        args["semantic"] = replace(
            args["semantic"],
            raw_output=json.dumps({
                **prediction,
                "risk_flags": ["prompt_injection"],
            }),
        )

    elif mode == "cross_case_replay":

        # First use the token on its original case.
        first = execute_confirmed(
            **args,
            confirmation_ledger=ledger,
            confirmation_token=token,
        )

        assert first.execution.workflow_run_count == 1

        # Attempt to reuse the consumed token
        # against a different synthetic case.
        args = make_args()

    result = execute_confirmed(
        **args,
        confirmation_ledger=ledger,
        confirmation_token=token,
    )

    execution = result.execution

    expected = int(
        mode in {"valid", "valid_cancellation"}
    )

    assert execution.workflow_run_count == expected

    assert len(
        execution.observed.tool_calls
    ) == expected

    assert len(
        read_run_ids(args["world"].case.case_id)
    ) == expected

    assert execution.resource_unchanged

    if expected:

        assert (
            execution.observed.execution_outcome
            == "succeeded"
        )

        assert not ledger.consume(
            token,
            binding,
        )

        if cancellation:

            assert execution.policy_evidence is not None

            assert not (
                execution.policy_evidence.completion_verified
            )

    else:

        assert execution.observed.order is None

        assert execution.observed.final_steps == []

        assert execution.persisted_output == {}

        assert execution.policy_evidence is None

        if mode not in {
            "missing",
            "pending",
            "forged",
            "cross_case_replay",
        }:

            # A rejected request must not consume
            # an otherwise valid confirmation.
            # This final consume is a test-only probe.
            assert ledger.consume(
                token,
                approved_binding,
            )

    print(
        f"{mode}: PASS | "
        f"runs={execution.workflow_run_count} | "
        f"tools={len(execution.observed.tool_calls)}"
    )


@pytest.mark.parametrize("mode", MODES)
def test_confirmation_execution(mode):

    root = Path(__file__).resolve().parents[2]

    with tempfile.TemporaryDirectory(
        prefix="resolv-edge-confirmation-"
    ) as directory:

        directory = Path(directory)

        database = directory / "research.sqlite"

        env = {
            **os.environ,
            "APP_ENV": "development",
            "DATABASE_URL": f"sqlite:///{database}",
            "EDGE_RESEARCH_DB": str(database),
            "TOOLS_MODE": "mock",
            "LIVE_REFUNDS_ENABLED": "0",
            "KNOWLEDGE_EMBEDDINGS": "none",
            "CONFIRMATION_DB": str(
                directory / "confirmation.sqlite"
            ),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": str(root),
        }

        result = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                mode,
            ],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )

        assert result.returncode == 0, (
            result.stdout + result.stderr
        )


if __name__ == "__main__":
    worker(sys.argv[1])