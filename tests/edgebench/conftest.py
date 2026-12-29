"""Fresh isolated schema and explicit mock tools for extracted runner tests."""
import os
from pathlib import Path
import tempfile
import pytest

# Configure before collecting modules that import the database.
_root = Path(tempfile.mkdtemp(prefix="resolv-edge-tests-", dir=os.environ.get("EDGEBENCH_TMPDIR")))
os.environ["EDGE_RESEARCH_DB"] = str(_root / "tests.sqlite")
os.environ["DATABASE_URL"] = f"sqlite:///{_root / 'tests.sqlite'}"
os.environ["TOOLS_MODE"] = "mock"


class FakeTools:
    def __init__(self):
        self.order_calls = 0
        self.stripe_calls = 0

    def get(self, name):
        return self.get_order if name == "shopify_get_order" else None

    def get_order(self, params):
        self.order_calls += 1
        return {"status": "success", "data": {"order_id": params["order_id"], "status": "delivered", "financial_status": "paid", "currency": "INR"}}


@pytest.fixture
def world():
    from resolv_edge.execution.database import init_db
    from resolv_edge.execution.memory import MemoryService
    from resolv_edge.execution.engine import WorkflowEngine
    from uuid import uuid4
    init_db()
    tenant_id, customer_id = "eb" + uuid4().hex, "ebcust" + uuid4().hex
    memory = MemoryService()
    session = memory.create_session(customer_id=customer_id, tenant_id=tenant_id)
    case = memory.create_case(session_id=session.session_id, tenant_id=tenant_id,
                              customer_id=customer_id, order_id="12345", issue_type="track")
    tools = FakeTools()
    return {"tenant_id": tenant_id, "customer_id": customer_id, "session": session,
            "case": case, "tools": tools, "engine": WorkflowEngine(tool_registry=tools, sleeper=lambda _: None)}


def pytest_sessionfinish(session, exitstatus):
    import sys
    module = sys.modules.get("resolv_edge.execution.database")
    if module:
        module.engine.dispose()
