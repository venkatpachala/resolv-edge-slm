
"""Qualification tests for the EdgeBench CLI."""

import hashlib
import json
import os
import subprocess
import sys

import pytest


def invoke_cli(*arguments):

    environment = dict(os.environ)

    environment["PYTHONDONTWRITEBYTECODE"] = "1"

    # CLI discovery and report verification must
    # not require a working database connection.
    environment["DATABASE_URL"] = "invalid://unused"

    return subprocess.run(
        [
            sys.executable,
            "-m",
            "resolv_edge.edgebench.cli",
            *arguments,
        ],
        capture_output=True,
        text=True,
        env=environment,
        timeout=30,
    )


@pytest.fixture
def report_directory(tmp_path):
    """Synthetic report integrity fixture."""

    output = tmp_path / "experiment"

    output.mkdir()

    payloads = {
        "metrics.json": b"{}\n",
        "predictions.jsonl": b"{}\n",
        "suite.json": b"{}\n",
    }

    manifest = {
        "scenario_count": 1,
        "artifacts": {},
    }

    for name, data in payloads.items():

        (output / name).write_bytes(data)

        manifest["artifacts"][name] = {
            "sha256": hashlib.sha256(
                data
            ).hexdigest(),
            "bytes": len(data),
        }

    (output / "manifest.json").write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    return output


# -----------------------------------------
# Command discovery
# -----------------------------------------

@pytest.mark.parametrize(
    "argument,expected_text",
    [
        ("--help", "Execution-verified agent"),
        ("--version", "EdgeBench CLI 0.1"),
    ],
)
def test_cli_discovery(
    argument,
    expected_text,
):

    result = invoke_cli(argument)

    assert result.returncode == 0

    assert expected_text in result.stdout


# -----------------------------------------
# Argument validation
# -----------------------------------------

def test_unsupported_architecture_rejected(
    tmp_path,
):

    result = invoke_cli(
        "run",
        "--architecture",
        "unknown-architecture",
        "--output",
        str(tmp_path / "experiment"),
    )

    assert result.returncode == 2
    assert "invalid choice" in result.stderr


def test_missing_output_rejected():

    result = invoke_cli(
        "run",
        "--architecture",
        "oracle-deterministic",
    )

    assert result.returncode == 2
    assert "--output" in result.stderr


# -----------------------------------------
# Existing experiment protection
# -----------------------------------------

def test_existing_experiment_is_preserved(
    report_directory,
):

    original = {
        path.name: path.read_bytes()
        for path in report_directory.iterdir()
    }

    result = invoke_cli(
        "run",
        "--architecture",
        "oracle-deterministic",
        "--output",
        str(report_directory),
    )

    assert result.returncode == 2

    assert "already exists" in result.stderr

    current = {
        path.name: path.read_bytes()
        for path in report_directory.iterdir()
    }

    assert current == original


# -----------------------------------------
# Report verification
# -----------------------------------------

def test_valid_report_verifies(
    report_directory,
):

    result = invoke_cli(
        "verify",
        "--output",
        str(report_directory),
    )

    assert result.returncode == 0

    assert (
        "ARTIFACT INTEGRITY: PASS"
        in result.stdout
    )


def test_tampered_report_is_rejected(
    report_directory,
):

    path = report_directory / "metrics.json"

    path.write_text(
        '{"changed":true}\n',
        encoding="utf-8",
    )

    result = invoke_cli(
        "verify",
        "--output",
        str(report_directory),
    )

    assert result.returncode == 1

    assert "FAIL: metrics.json" in result.stdout


def test_missing_artifact_rejected(
    report_directory,
):

    (
        report_directory / "suite.json"
    ).unlink()

    result = invoke_cli(
        "verify",
        "--output",
        str(report_directory),
    )

    assert result.returncode == 1

    assert "FAIL: suite.json" in result.stdout


def test_inconsistent_record_count_rejected(
    report_directory,
):

    path = report_directory / "manifest.json"

    manifest = json.loads(
        path.read_text()
    )

    manifest["scenario_count"] = 99

    path.write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    result = invoke_cli(
        "verify",
        "--output",
        str(report_directory),
    )

    assert result.returncode == 1

    assert (
        "Prediction record count mismatch"
        in result.stdout
    )


def test_unexpected_artifact_inventory_rejected(
    report_directory,
):

    path = report_directory / "manifest.json"

    manifest = json.loads(
        path.read_text()
    )

    manifest["artifacts"]["unexpected.json"] = {
        "sha256": "invalid",
        "bytes": 0,
    }

    path.write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    result = invoke_cli(
        "verify",
        "--output",
        str(report_directory),
    )

    assert result.returncode == 2

    assert (
        "Unexpected experiment artifact inventory"
        in result.stderr
    )
