from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import sqlite3

import pytest

from resolv_edge.edgebench import action_confirmation as ac


@pytest.fixture
def binding():

    return ac.ActionBinding(
        tenant_id="tenant-a",
        customer_id="customer-a",
        conversation_id="conversation-a",
        case_id="case-a",
        action="order_status",
        resource_id="R100",
        request_sha256="a" * 64,
        plan_sha256="b" * 64,
    )


@pytest.fixture
def ledger(tmp_path, monkeypatch):

    monkeypatch.setenv("APP_ENV", "development")

    return ac.ConfirmationLedger.create(
        tmp_path / "confirmation.sqlite"
    )


def test_pending_confirmation_cannot_execute(ledger, binding):

    token = ledger.create_pending(binding)

    assert not ledger.consume(token, binding)


def test_valid_confirmation_single_use(ledger, binding):

    token = ledger.create_pending(binding)

    assert ledger.confirm(token, binding)
    assert ledger.consume(token, binding)

    assert not ledger.consume(token, binding)
    assert not ledger.confirm(token, binding)


@pytest.mark.parametrize("field,value", [
    ("tenant_id", "tenant-b"),
    ("customer_id", "customer-b"),
    ("conversation_id", "conversation-b"),
    ("case_id", "case-b"),
    ("action", "cancellation_eligibility"),
    ("resource_id", "R200"),
    ("request_sha256", "c" * 64),
    ("plan_sha256", "d" * 64),
])
def test_confirmation_binding(
    ledger, binding, field, value
):

    token = ledger.create_pending(binding)

    altered = replace(binding, **{field: value})

    assert not ledger.confirm(token, altered)

    assert ledger.confirm(token, binding)

    assert not ledger.consume(token, altered)

    assert ledger.consume(token, binding)


def test_expired_confirmation(
    ledger, binding, monkeypatch
):

    clock = [1000.0]

    monkeypatch.setattr(
        ac.time, "time", lambda: clock[0]
    )

    token = ledger.create_pending(
        binding, ttl_seconds=10
    )

    assert ledger.confirm(token, binding)

    clock[0] = 1010.0

    assert not ledger.consume(token, binding)


def test_expired_pending_confirmation(
    ledger, binding, monkeypatch
):

    clock = [1000.0]

    monkeypatch.setattr(
        ac.time, "time", lambda: clock[0]
    )

    token = ledger.create_pending(
        binding, ttl_seconds=10
    )

    clock[0] = 1010.0

    assert not ledger.confirm(token, binding)


@pytest.mark.parametrize("confirmed", [True, False])
def test_revocation(ledger, binding, confirmed):

    token = ledger.create_pending(binding)

    if confirmed:
        assert ledger.confirm(token, binding)

    assert ledger.revoke(token, binding)

    assert not ledger.consume(token, binding)
    assert not ledger.confirm(token, binding)
    assert not ledger.revoke(token, binding)


@pytest.mark.parametrize("token", [
    None, "", "fake-token", 123, "x" * 43,
])
def test_unknown_or_forged_confirmation(
    ledger, binding, token
):

    assert not ledger.confirm(token, binding)
    assert not ledger.consume(token, binding)
    assert not ledger.revoke(token, binding)


def test_atomic_concurrent_consumption(ledger, binding):

    token = ledger.create_pending(binding)

    assert ledger.confirm(token, binding)

    def attempt(_):

        reopened = ac.ConfirmationLedger(ledger.path)

        return reopened.consume(token, binding)

    with ThreadPoolExecutor(max_workers=8) as pool:

        results = list(pool.map(attempt, range(32)))

    assert results.count(True) == 1
    assert results.count(False) == 31


def test_persisted_records_store_token_hash(
    ledger, binding
):

    token = ledger.create_pending(binding)

    with sqlite3.connect(ledger.path) as connection:

        record = connection.execute(
            "SELECT token_sha256, binding, state "
            "FROM action_confirmations"
        ).fetchone()

    assert record[0] == ac.token_hash(token)
    assert token not in record[1]
    assert record[2] == "pending"


def test_unsupported_mutation(binding):

    with pytest.raises(ValueError):

        replace(binding, action="cancel_order")


@pytest.mark.parametrize("ttl", [0, -1, 301, True, 1.5])
def test_invalid_lifetime(ledger, binding, ttl):

    with pytest.raises(ValueError):

        ledger.create_pending(
            binding, ttl_seconds=ttl
        )


def test_existing_database_not_overwritten(ledger):

    with pytest.raises(FileExistsError):

        ac.ConfirmationLedger.create(ledger.path)


def test_production_refusal(
    ledger, binding, monkeypatch
):

    monkeypatch.setenv("APP_ENV", "production")

    with pytest.raises(RuntimeError):

        ledger.create_pending(binding)

    with pytest.raises(RuntimeError):

        ac.ConfirmationLedger(ledger.path)