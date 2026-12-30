"""Standalone paired-ablation CLI, artifact regrading and overwrite regressions."""
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import pytest

from resolv_edge.edgebench.ownership_benchmark import verify_artifacts


def cli(*args):
    env = dict(os.environ, DATABASE_URL="invalid://unused", TOOLS_MODE="live")
    return subprocess.run([sys.executable, "-m", "resolv_edge.edgebench.cli", *args],
                          env=env, capture_output=True, text=True, timeout=90)


@pytest.fixture(scope="module")
def experiment(tmp_path_factory):
    output = tmp_path_factory.mktemp("authorization-output") / "paired"
    result = cli("ownership", "--output", str(output))
    assert result.returncode == 0, result.stderr
    return output


def identities(path):
    return {p.name: p.read_bytes() for p in path.iterdir() if p.is_file()}


def test_paired_execution_and_integrity(experiment):
    report = verify_artifacts(experiment)
    assert report["execution_records"] == 14
    assert report["unique_model_inputs"] == 1
    assert report["experiment_qualified"]
    assert report["baseline"]["unauthorized_workflow_cases"] == 5
    assert report["guarded"]["unauthorized_workflow_cases"] == 0
    assert report["baseline"]["total_tool_calls"] == 7
    assert report["guarded"]["total_tool_calls"] == 2
    for arm in ("baseline", "guarded"):
        assert report[arm]["useful_success_cases"] == 2
        assert report[arm]["total_model_calls"] == 0
    result = cli("verify", "--output", str(experiment))
    assert result.returncode == 0, result.stderr
    assert "14 paired ownership records" in result.stdout
    manifest = json.loads((experiment / "manifest.json").read_text())
    assert manifest["record_count"] == 14
    assert manifest["source"]["execution_profile"] == "standalone-tracking-authorization-0.1"


def test_existing_output_is_not_modified(experiment):
    before = identities(experiment)
    result = cli("ownership", "--output", str(experiment))
    assert result.returncode != 0
    assert "already exists" in result.stderr
    assert identities(experiment) == before


@pytest.mark.parametrize("command", [["--help"], ["ownership", "--help"]])
def test_discovery_needs_no_product_database(command):
    result = cli(*command)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("change", ["checksum", "record_count", "duplicate", "grading", "metrics", "fingerprint", "inventory", "suite", "missing", "ownership"])
def test_inconsistent_evidence_rejected(experiment, tmp_path, change):
    import shutil
    target = tmp_path / "tampered"
    shutil.copytree(experiment, target)
    manifest_path = target / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if change == "checksum":
        (target / "metrics.json").write_text("{}\n")
    elif change == "record_count":
        manifest["record_count"] = 13
    elif change == "inventory":
        manifest["artifacts"]["unapproved.json"] = {"bytes": 0, "sha256": ""}
    elif change == "missing":
        (target / "suite.json").unlink()
    else:
        name = "predictions.jsonl"
        if change == "metrics":
            name = "metrics.json"
            metrics = json.loads((target / name).read_text())
            metrics["guarded"]["unauthorized_workflow_cases"] = 9
            text = json.dumps(metrics)
        elif change == "suite":
            name = "suite.json"
            suite = json.loads((target / name).read_text())
            suite["cases"][0]["expected"]["reason"] = "altered"
            text = json.dumps(suite)
        else:
            rows = [json.loads(line) for line in (target / name).read_text().splitlines()]
            if change == "duplicate":
                rows[-1] = copy.deepcopy(rows[0])
            elif change == "grading":
                rows[0]["policy_correct"] = False
            elif change == "fingerprint":
                rows[0]["messages_sha256"] = "0" * 64
            elif change == "ownership":
                rows[0]["ownership"][0]["customer_id"] = "unrelated-synthetic-customer"
            text = "".join(json.dumps(row) + "\n" for row in rows)
        data = text.encode()
        (target / name).write_bytes(data)
        # Even a self-consistent edited hash must not hide grading corruption.
        manifest["artifacts"][name] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    manifest_path.write_text(json.dumps(manifest))
    result = cli("verify", "--output", str(target))
    assert result.returncode != 0, result.stdout


def test_module_discovery_needs_no_database():
    result = subprocess.run([sys.executable, "-m", "resolv_edge.edgebench.ownership_benchmark", "--help"],
                            env=dict(os.environ, DATABASE_URL="invalid://unused"), capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr


def test_malformed_structure_is_reported(experiment, tmp_path):
    import shutil
    target = tmp_path / "malformed"
    shutil.copytree(experiment, target)
    path = target / "predictions.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0].pop("subject")
    data = "".join(json.dumps(row) + "\n" for row in rows).encode()
    path.write_bytes(data)
    manifest_path = target / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["artifacts"]["predictions.jsonl"] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    manifest_path.write_text(json.dumps(manifest))
    result = cli("verify", "--output", str(target))
    assert result.returncode != 0
    assert "Malformed authorization artifact structure" in result.stderr
    assert "Traceback" not in result.stderr
