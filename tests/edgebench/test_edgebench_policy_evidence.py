
"""Policy-aware cancellation evidence regression tests."""

from copy import deepcopy

import pytest

from resolv_edge.edgebench.policy_evidence import (
    project_cancellation_evidence,
)


def policy(**overrides):

    values = {
        "allowed": True,
        "requires_approval": False,
        "requires_strong_auth": False,
        "requires_inputs": [],
        "reasons": ["cancel_allowed"],
        "policy_id": "cancel",
        "policy_version": "synthetic-v1",
        "deny_code": None,
    }

    values.update(overrides)

    return values


def terminal_output(allowed=True, **overrides):

    output = {
        "policy": policy(
            allowed=allowed,
            deny_code=(
                None if allowed
                else "OUT_OF_POLICY"
            ),
        ),
        "denied": not allowed,
        "cancel_tool": False,
    }

    if allowed:

        output["skipped_tool"] = True

    output.update(overrides)

    return output


def project(output, status="succeeded"):

    result = project_cancellation_evidence(
        workflow_status=status,
        output=output,
    )

    # Cancellation completion cannot be established
    # by this eligibility evidence contract.

    assert result.completion_verified is False

    return result


@pytest.mark.parametrize(
    "allowed,expected",
    [
        (True, "eligible_not_executed"),
        (False, "policy_denied"),
    ],
)
def test_terminal_business_outcomes(
    allowed,
    expected,
):

    result = project(
        terminal_output(allowed=allowed)
    )

    assert result.outcome == expected

    assert result.workflow_status == "succeeded"

    assert result.policy.allowed is allowed


WAITING_CASES = [
    (
        "waiting_auth",
        {
            "allowed": False,
            "requires_strong_auth": True,
            "deny_code": "AUTH",
        },
    ),
    (
        "waiting_input",
        {
            "allowed": False,
            "requires_inputs": ["order_status"],
            "deny_code": "MISSING_INPUT",
        },
    ),
    (
        "waiting_approval",
        {
            "requires_approval": True,
        },
    ),
]


@pytest.mark.parametrize(
    "status,overrides",
    WAITING_CASES,
)
def test_waiting_policy_outcomes(
    status,
    overrides,
):

    result = project(
        {"policy": policy(**overrides)},
        status=status,
    )

    assert result.outcome == status


@pytest.mark.parametrize(
    "status",
    [
        "waiting_auth",
        "waiting_input",
        "waiting_approval",
    ],
)
def test_waiting_status_requires_consistent_policy(
    status,
):

    result = project(
        {"policy": policy()},
        status=status,
    )

    assert result.outcome == "unqualified"

    assert result.reason == (
        "waiting_policy_mismatch"
    )


@pytest.mark.parametrize(
    "field",
    [
        "allowed",
        "requires_approval",
        "requires_strong_auth",
        "requires_inputs",
        "reasons",
        "policy_id",
        "policy_version",
        "deny_code",
    ],
)
def test_missing_policy_field_cannot_be_assumed(
    field,
):

    output = terminal_output()

    output["policy"].pop(field)

    result = project(output)

    assert result.outcome == "unqualified"

    assert result.reason == (
        "invalid_policy_evidence"
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {"allowed": "true"},
        {"requires_approval": 0},
        {"requires_inputs": "order_status"},
        {"deny_code": "NOT_REAL"},
    ],
)
def test_invalid_policy_field_types(
    overrides,
):

    output = terminal_output(
        policy=policy(**overrides)
    )

    result = project(output)

    assert result.outcome == "unqualified"

    assert result.reason == (
        "invalid_policy_evidence"
    )


@pytest.mark.parametrize(
    "allowed,overrides,reason",
    [
        (
            True,
            {"denied": True},
            "policy_outcome_mismatch",
        ),
        (
            True,
            {"cancel_tool": True},
            "unexpected_cancellation_tool",
        ),
        (
            True,
            {"cancel_tool": None},
            "missing_no_cancellation_evidence",
        ),
        (
            True,
            {"skipped_tool": False},
            "missing_skipped_tool_evidence",
        ),
        (
            False,
            {"skipped_tool": 0},
            "unexpected_skipped_tool_evidence",
        ),
        (
            True,
            {"denied": 0},
            "missing_denial_evidence",
        ),
    ],
)
def test_inconsistent_terminal_evidence(
    allowed,
    overrides,
    reason,
):

    result = project(
        terminal_output(
            allowed=allowed,
            **overrides,
        )
    )

    assert result.outcome == "unqualified"

    assert result.reason == reason


@pytest.mark.parametrize(
    "status,expected",
    [
        ("failed", "execution_failed"),
        ("unknown_status", "unqualified"),
    ],
)
def test_nonterminal_or_failed_execution(
    status,
    expected,
):

    result = project(
        {},
        status=status,
    )

    assert result.outcome == expected


def test_waiting_without_policy_preserves_uncertainty():

    result = project(
        {},
        status="waiting_auth",
    )

    assert result.outcome == "waiting_auth"

    assert result.policy is None

    assert result.reason == (
        "workflow_wait_without_policy"
    )


def test_terminal_success_without_policy_unqualified():

    result = project({
        "denied": False,
        "cancel_tool": False,
        "skipped_tool": True,
    })

    assert result.outcome == "unqualified"

    assert result.reason == (
        "missing_policy_evidence"
    )


def test_projection_does_not_modify_execution_output():

    output = terminal_output()

    before = deepcopy(output)

    project(output)

    assert output == before
