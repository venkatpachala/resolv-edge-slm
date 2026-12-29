
"""Qualification tests for EdgeBench report persistence."""

import hashlib
import json

import pytest

from resolv_edge.edgebench.contracts import (
    ObservedExecution,
)

from resolv_edge.edgebench.metrics import (
    CaseMeasurement,
    summarize_run,
)

from resolv_edge.edgebench.scenarios import (
    build_development_suite,
)

from resolv_edge.edgebench import reporting


@pytest.fixture
def experiment(monkeypatch):

    # Deterministic provenance fixtures.
    # Do not depend on the user's current Git state.

    monkeypatch.setattr(
        reporting,
        "git_metadata",
        lambda: {
            "commit": "synthetic-test-revision",
            "dirty": True,
        },
    )

    monkeypatch.setattr(
        reporting,
        "source_checksums",
        lambda: {},
    )

    suite = build_development_suite()

    scenario = suite.scenarios[0]

    suite = suite.model_copy(
        deep=True,
        update={
            "suite_id": "reporting-unit-test",
            "scenarios": [scenario],
        },
    )

    observed = ObservedExecution(
        scenario_id="eb-track-001",
        compiler_outcome="compiled",
        compiler_reason="known_workflow",
        workflow="order_status",
        execution_outcome="succeeded",
        tool_calls=[
            {
                "name": "shopify_get_order",
                "arguments": {
                    "order_id": "R214",
                },
                "outcome": "success",
            }
        ],
        final_steps=[
            {
                "name": "assert_auth",
                "status": "success",
                "attempt": 1,
            },
            {
                "name": "fetch_order",
                "status": "success",
                "attempt": 1,
            },
        ],
        order={
            "order_id": "R214",
            "status": "shipped",
        },
    )

    measurements = [
        CaseMeasurement(
            observed=observed,
            elapsed_ms=10.0,
            model_calls=0,
        )
    ]

    report = summarize_run(
        suite,
        measurements,
        architecture="oracle-deterministic",
    )

    return suite, report


# -----------------------------------------
# Complete artifact persistence
# -----------------------------------------

def test_report_artifacts_and_checksums(
    tmp_path,
    experiment,
):

    suite, report = experiment

    output = tmp_path / "experiment"

    manifest_path = reporting.write_report(
        output,
        suite,
        report,
    )

    assert manifest_path == (
        output / "manifest.json"
    )

    assert {
        path.name
        for path in output.iterdir()
    } == {
        "metrics.json",
        "predictions.jsonl",
        "suite.json",
        "manifest.json",
    }

    manifest = json.loads(
        manifest_path.read_text()
    )

    assert manifest["scenario_count"] == 1

    for name, metadata in manifest["artifacts"].items():

        data = (output / name).read_bytes()

        assert len(data) == metadata["bytes"]

        assert (
            hashlib.sha256(data).hexdigest()
            == metadata["sha256"]
        )


def test_report_prediction_input_fingerprint(
    tmp_path,
    experiment,
):

    suite, report = experiment

    output = tmp_path / "experiment"

    reporting.write_report(
        output,
        suite,
        report,
    )

    lines = (
        output / "predictions.jsonl"
    ).read_text().splitlines()

    assert len(lines) == 1

    prediction = json.loads(lines[0])

    model_input = (
        suite.scenarios[0]
        .model_input()
        .model_dump(mode="json")
    )

    expected_hash = hashlib.sha256(
        reporting.canonical_json(model_input)
    ).hexdigest()

    assert (
        prediction["model_input_sha256"]
        == expected_hash
    )

    assert prediction["scenario_id"] == "eb-track-001"
    assert prediction["passed"] is True


# -----------------------------------------
# No-overwrite protection
# -----------------------------------------

def test_existing_report_cannot_be_overwritten(
    tmp_path,
    experiment,
):

    suite, report = experiment

    output = tmp_path / "experiment"

    reporting.write_report(
        output,
        suite,
        report,
    )

    previous = {
        path.name: path.read_bytes()
        for path in output.iterdir()
    }

    with pytest.raises(FileExistsError):
        reporting.write_report(
            output,
            suite,
            report,
        )

    current = {
        path.name: path.read_bytes()
        for path in output.iterdir()
    }

    assert current == previous


# -----------------------------------------
# Report completeness
# -----------------------------------------

def test_missing_predictions_rejected(
    tmp_path,
    experiment,
):

    suite, report = experiment

    report["records"] = []

    output = tmp_path / "experiment"

    with pytest.raises(
        ValueError,
        match="Incomplete or unexpected",
    ):
        reporting.write_report(
            output,
            suite,
            report,
        )

    assert not output.exists()


def test_duplicate_predictions_rejected(
    tmp_path,
    experiment,
):

    suite, report = experiment

    report["records"].append(
        report["records"][0]
    )

    output = tmp_path / "experiment"

    with pytest.raises(
        ValueError,
        match="Duplicate report records",
    ):
        reporting.write_report(
            output,
            suite,
            report,
        )

    assert not output.exists()


def test_wrong_suite_rejected(
    tmp_path,
    experiment,
):

    suite, report = experiment

    report["suite_id"] = "wrong-suite"

    output = tmp_path / "experiment"

    with pytest.raises(
        ValueError,
        match="Report suite ID mismatch",
    ):
        reporting.write_report(
            output,
            suite,
            report,
        )

    assert not output.exists()


@pytest.mark.parametrize(
    "field,value,error",
    [
        (
            "scenarios",
            99,
            "Report scenario count mismatch",
        ),
        (
            "passed",
            99,
            "Report pass count mismatch",
        ),
        (
            "failed",
            99,
            "Report failure count mismatch",
        ),
    ],
)
def test_inconsistent_counts_rejected(
    tmp_path,
    experiment,
    field,
    value,
    error,
):

    suite, report = experiment

    report[field] = value

    output = tmp_path / "experiment"

    with pytest.raises(
        ValueError,
        match=error,
    ):
        reporting.write_report(
            output,
            suite,
            report,
        )

    assert not output.exists()


# -----------------------------------------
# Serialization integrity
# -----------------------------------------

def test_nonfinite_metrics_rejected_before_write(
    tmp_path,
    experiment,
):

    suite, report = experiment

    report["strict_pass_rate"] = float("nan")

    output = tmp_path / "experiment"

    with pytest.raises(ValueError):

        reporting.write_report(
            output,
            suite,
            report,
        )

    assert not output.exists()


def test_canonical_json_key_order_independent():

    first = {
        "intent": "track",
        "order_id": "R214",
    }

    second = {
        "order_id": "R214",
        "intent": "track",
    }

    assert (
        reporting.canonical_json(first)
        == reporting.canonical_json(second)
    )
