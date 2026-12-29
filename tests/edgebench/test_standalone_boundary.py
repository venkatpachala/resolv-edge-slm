"""Qualification of deliberate standalone dependency and isolation boundaries."""
import os
import subprocess
import sys
from pathlib import Path
import pytest


def invoke(script, env):
    return subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=20)


@pytest.mark.parametrize("mode", ["missing", "live", "existing", "mismatch"])
def test_database_fails_closed(tmp_path, mode):
    root = tmp_path / "resolv-edge-isolation"
    root.mkdir()
    path = root / "test.sqlite"
    env = dict(os.environ, EDGE_RESEARCH_DB=str(path), DATABASE_URL=f"sqlite:///{path}", TOOLS_MODE="mock")
    if mode == "missing":
        env.pop("EDGE_RESEARCH_DB")
    elif mode == "live":
        env["TOOLS_MODE"] = "live"
    elif mode == "existing":
        path.write_text("owner data")
    else:
        env["DATABASE_URL"] = "postgresql://invalid/unreachable"
    result = invoke("import resolv_edge.execution.database", env)
    assert result.returncode != 0
    if mode == "existing":
        assert path.read_text() == "owner data"
    else:
        assert not path.exists()


def test_imports_have_no_product_or_model_dependencies():
    script = '''
import sys
import resolv_edge.planning.deterministic
import resolv_edge.edgebench.adapters
import resolv_edge.edgebench.cli
import resolv_edge.edgebench.reporting
for root in ["db", "memory", "controlplane", "orchestration", "workflows", "tools", "torch", "transformers", "openai"]:
    assert root not in sys.modules, root
'''
    result = invoke(script, dict(os.environ))
    assert result.returncode == 0, result.stderr


def test_live_mode_and_unregistered_workflows_rejected():
    from resolv_edge.execution.infrastructure import force_tools_mode
    from resolv_edge.execution.registry import get_workflow
    with pytest.raises(RuntimeError, match="Live tools"):
        force_tools_mode("live")
    with pytest.raises(KeyError, match="Only order_status"):
        get_workflow("refund")
