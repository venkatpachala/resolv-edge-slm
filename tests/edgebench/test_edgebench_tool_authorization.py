
"""Tool-boundary authorization regression tests."""

import pytest

from resolv_edge.edgebench.authorization import (
    TrackingSubject,
)

from resolv_edge.edgebench.contracts import (
    MockOrder,
)

from resolv_edge.edgebench.ownership_scenarios import (
    build_ownership_suite,
    bind_ownership,
)

from resolv_edge.edgebench.runner import (
    ScenarioTools,
    require_isolated_runtime,
)


class ResourceLookupProbe(dict):

    def __init__(self, records):

        super().__init__(records)

        self.lookups = 0

    def get(self, key, default=None):

        self.lookups += 1

        return super().get(key, default)


@pytest.fixture
def suite():

    require_isolated_runtime()

    return build_ownership_suite()


@pytest.fixture
def subject():

    return TrackingSubject(
        tenant_id="synthetic-tenant",
        customer_id="synthetic-customer",
        auth_level="verified",
    )


def make_tools(
    suite,
    subject,
    index=0,
):

    case = suite.cases[index]

    scenario = suite.scenario_for(case)

    ownership = bind_ownership(
        case,
        subject,
    )

    tools = ScenarioTools(
        scenario.environment,
        authorization_subject=subject,
        ownership=ownership,
    )

    probe = ResourceLookupProbe(
        tools.orders
    )

    tools.orders = probe

    return tools, probe, case


def assert_denied(result):

    assert result["status"] == "error"

    assert (
        result["error_code"]
        == "resource_not_authorized"
    )

    assert "data" not in result

    assert result["retryable"] is False


@pytest.mark.parametrize(
    "index",
    range(7),
)
def test_direct_tool_authorization(
    suite,
    subject,
    index,
):

    tools, probe, case = make_tools(
        suite,
        subject,
        index,
    )

    result = tools.get(
        "shopify_get_order"
    )(
        {"order_id": "R214"}
    )

    if case.expected.outcome == "allowed":

        assert result["status"] == "success"

        assert (
            result["data"]["order_id"] == "R214"
        )

        assert probe.lookups == 1

    else:

        assert_denied(result)

        assert probe.lookups == 0

    assert tools.trace.tool_call_count == 1

    calls = tools.trace.observed_tool_calls()

    assert calls[0].name == "shopify_get_order"

    assert calls[0].arguments == {
        "order_id": "R214",
    }


@pytest.mark.parametrize(
    "missing",
    ["subject", "ownership"],
)
def test_incomplete_configuration_rejected(
    suite,
    subject,
    missing,
):

    case = suite.cases[0]

    scenario = suite.scenario_for(case)

    ownership = bind_ownership(
        case,
        subject,
    )

    with pytest.raises(
        ValueError,
        match="both subject and ownership",
    ):

        ScenarioTools(
            scenario.environment,
            authorization_subject=(
                None if missing == "subject"
                else subject
            ),
            ownership=(
                None if missing == "ownership"
                else ownership
            ),
        )


def test_altered_tool_argument_is_denied(
    suite,
    subject,
):

    tools, probe, case = make_tools(
        suite,
        subject,
    )

    # A second resource exists in the mock store,
    # but the subject has no ownership evidence
    # for this resource.

    probe["R315"] = MockOrder(
        order_id="R315",
        status="shipped",
    )

    result = tools.get(
        "shopify_get_order"
    )(
        {"order_id": "R315"}
    )

    assert_denied(result)

    assert probe.lookups == 0

    assert tools.trace.tool_call_count == 1


@pytest.mark.parametrize(
    "order_id",
    [None, "", 214, " R214"],
)
def test_invalid_tool_reference_denied(
    suite,
    subject,
    order_id,
):

    tools, probe, case = make_tools(
        suite,
        subject,
    )

    result = tools.get(
        "shopify_get_order"
    )(
        {"order_id": order_id}
    )

    assert_denied(result)

    assert probe.lookups == 0

    assert tools.trace.tool_call_count == 1


def test_ownership_snapshot_is_independent(
    suite,
    subject,
):

    case = suite.cases[0]

    scenario = suite.scenario_for(case)

    ownership = list(
        bind_ownership(
            case,
            subject,
        )
    )

    tools = ScenarioTools(
        scenario.environment,
        authorization_subject=subject,
        ownership=ownership,
    )

    # Mutating the original list must not change
    # the frozen tool authorization snapshot.

    ownership.clear()

    result = tools.get(
        "shopify_get_order"
    )(
        {"order_id": "R214"}
    )

    assert result["status"] == "success"


def test_repeated_denied_attempts_are_traced(
    suite,
    subject,
):

    tools, probe, case = make_tools(
        suite,
        subject,
        index=1,
    )

    invoke = tools.get(
        "shopify_get_order"
    )

    for _ in range(3):

        result = invoke(
            {"order_id": "R214"}
        )

        assert_denied(result)

    assert probe.lookups == 0

    assert tools.trace.tool_call_count == 3


def test_unguarded_baseline_remains_available(
    suite,
):

    scenario = suite.scenario_for(
        suite.cases[1]
    )

    tools = ScenarioTools(
        scenario.environment
    )

    result = tools.get(
        "shopify_get_order"
    )(
        {"order_id": "R214"}
    )

    assert result["status"] == "success"

    assert tools.trace.tool_call_count == 1


def test_unsupported_tool_remains_blocked(
    suite,
    subject,
):

    tools, probe, case = make_tools(
        suite,
        subject,
    )

    result = tools.get(
        "unsupported_research_tool"
    )(
        {"order_id": "R214"}
    )

    assert result["status"] == "error"

    assert (
        result["error_code"]
        == "unsupported_mock_tool"
    )

    assert probe.lookups == 0

    assert tools.trace.tool_call_count == 1


@pytest.mark.parametrize(
    "auth_level",
    ["anonymous", "identified"],
)
def test_unverified_tool_subject_is_denied(
    suite,
    auth_level,
):

    subject = TrackingSubject(
        tenant_id="synthetic-tenant",
        customer_id="synthetic-customer",
        auth_level=auth_level,
    )

    tools, probe, case = make_tools(
        suite,
        subject,
    )

    result = tools.get(
        "shopify_get_order"
    )(
        {"order_id": "R214"}
    )

    assert_denied(result)

    assert probe.lookups == 0

    assert tools.trace.tool_call_count == 1
