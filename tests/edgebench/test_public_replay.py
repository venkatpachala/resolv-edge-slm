"""Regrade released evidence and compare extracted execution with original observations."""
import hashlib
import json
from pathlib import Path
import pytest
from resolv_edge.edgebench.contracts import ScenarioSuite
from resolv_edge.edgebench.metrics import CaseMeasurement, summarize_run
from resolv_edge.edgebench.reporting import canonical_json
from resolv_edge.edgebench.scenarios import build_development_suite

RESULTS = Path(__file__).resolve().parents[2] / "results" / "edgebench"


@pytest.mark.parametrize("experiment", ["oracle-001", "v2-q8-001"])
def test_published_evidence_integrity_and_regrading(experiment):
    root = RESULTS / experiment
    manifest = json.loads((root / "manifest.json").read_text())
    distribution = json.loads((root / "distribution.json").read_text())
    for name, identity in distribution["artifacts"].items():
        data = (root / name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == identity["sha256"]
        assert len(data) == identity["bytes"]
    for name, identity in manifest["artifacts"].items():
        data = (root / name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == identity["sha256"]
        assert len(data) == identity["bytes"]
    suite = ScenarioSuite.model_validate_json((root / "suite.json").read_text())
    assert suite == build_development_suite()
    records = [json.loads(line) for line in (root / "predictions.jsonl").read_text().splitlines()]
    measurements = [CaseMeasurement(observed=row["observed"], elapsed_ms=row["elapsed_ms"], model_calls=row["model_calls"]) for row in records]
    report = summarize_run(suite, measurements, architecture=manifest["architecture"])
    metrics = json.loads((root / "metrics.json").read_text())
    for key, value in report.items():
        if key != "records":
            assert metrics[key] == value, key
    by_id = {row["scenario_id"]: row for row in records}
    for scenario in suite.scenarios:
        assert by_id[scenario.scenario_id]["model_input_sha256"] == hashlib.sha256(canonical_json(scenario.model_input().model_dump(mode="json"))).hexdigest()
    for derived in report["records"]:
        original = by_id[derived["scenario_id"]]
        for key, value in derived.items():
            assert original[key] == value, key


@pytest.mark.parametrize("experiment", ["oracle-001", "v2-q8-001"])
@pytest.mark.parametrize("index", range(9))
def test_extracted_runtime_matches_original_execution(experiment, index):
    from resolv_edge.edgebench.environment import initialize_environment, create_world
    from resolv_edge.edgebench.runner import execute_scenario, execute_with_decision
    from resolv_edge.edgebench.adapters import adapt_generation
    initialize_environment()
    scenario = build_development_suite().scenarios[index]
    rows = [json.loads(line) for line in (RESULTS / experiment / "predictions.jsonl").read_text().splitlines()]
    record = rows[index]
    world = create_world(scenario)
    if experiment == "oracle-001":
        observed = execute_scenario(scenario, world.as_runner_input(), world.configure_tracking)
    else:
        semantic = record["semantic"]["semantic_observation"]
        # Replay actual saved V2 outputs through validation/reference adaptation;
        # no expected labels enter the model path and no new inference is claimed.
        prediction = adapt_generation(scenario.model_input(), {
            "raw_output": record["semantic"]["raw_output"],
            "latency_seconds": semantic["generation_latency_ms"] / 1000,
            "input_tokens": semantic["input_tokens"], "output_tokens": semantic["output_tokens"],
        })
        observed = execute_with_decision(scenario_id=scenario.scenario_id, environment=scenario.environment,
                                         world=world.as_runner_input(), configure_tracking=world.configure_tracking,
                                         compiler_inputs=prediction.compiler_inputs)
    assert observed.model_dump(mode="json") == record["observed"]
