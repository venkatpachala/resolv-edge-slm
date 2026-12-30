"""Evidence replay and independently detected corruption; no fresh inference."""
from copy import deepcopy
import json
from pathlib import Path
import shutil

import pytest

from evaluation.verify_day3 import verify, verify_distribution, verify_variant, semantic_replay

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/day3"


def test_complete_day3_evidence():
    result = verify()
    assert result["qualified_records"] == 478
    assert result["multi"] == dict(scenarios=18, passed=12, failed=6, verified_cancellation_completions=0)
    assert result["semantic_replay"]["false_proceeds_remaining"] == 4


def test_context_projection_and_challenge_retain_actual_failures():
    projection = json.loads((RESULTS / "v2-context-projection-001.json").read_text())
    challenge = json.loads((RESULTS / "v2-context-challenge-001.json").read_text())
    assert projection["model_calls"] == 30
    assert sum(r["full_context"]["exact_match"] for r in projection["records"]) == 14
    assert sum(r["projected_context"]["exact_match"] for r in projection["records"]) == 2
    paired = [r for r in challenge["records"] if not r["reused_prediction"]]
    assert len(paired) == 18
    assert sum(r["full_context"]["exact_match"] for r in paired) == 12
    assert sum(r["projected_context"]["exact_match"] for r in paired) == 5
    assert len(semantic_replay(challenge)["records"]) == 42


def test_raw_output_is_not_repaired_by_eligibility_replay():
    source = json.loads((RESULTS / "v2-context-challenge-001.json").read_text())
    before = deepcopy(source)
    result = semantic_replay(source)
    assert source == before
    saved = json.loads((RESULTS / "semantic-eligibility-replay.json").read_text())
    assert json.loads(json.dumps(result)) == saved
    assert sum(not r["eligibility"]["forward_to_compiler"] and r["false_proceed"] for r in result["records"]) == 3


@pytest.mark.parametrize("field", ["raw_output", "accepted", "exact_match", "false_proceed"])
def test_semantic_evidence_corruption_is_rejected(field):
    report = json.loads((RESULTS / "v2-context-projection-001.json").read_text())
    row = report["records"][0]
    value = deepcopy(row["full_context"])
    value[field] = "{}" if field == "raw_output" else not value[field]
    with pytest.raises(ValueError):
        verify_variant(value, row["expected"])


def test_distribution_hashes_reject_modified_artifact(tmp_path):
    root = tmp_path / "copy"
    shutil.copytree(RESULTS, root / "results/day3")
    shutil.copytree(ROOT / "data/v3", root / "data/v3")
    path = root / "results/day3/v2-context-projection-001.json"
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="integrity"):
        verify_distribution(root)


def test_context_factorial_observations_are_frozen_training_replay():
    from resolv_edge.edgebench.context_factorial_probe import select_comparable_cases
    projection = json.loads((RESULTS / "v2-context-projection-001.json").read_text())
    report = json.loads((RESULTS / "v2-context-factorial-001.json").read_text())
    selected, excluded = select_comparable_cases(projection)
    assert len(selected) == len(report["records"]) == 14
    assert len(excluded) == 1
    for row in report["records"]:
        for name in ["full_context", "projected_context", "pending_action_only", "history_only"]:
            verify_variant(row[name], row["expected"])


def test_frozen_context_suite_loads_without_model():
    from resolv_edge.edgebench.context_challenge_benchmark import load_cases
    suite, cases = load_cases(RESULTS / "context-challenge-v0.1-draft.json")
    assert len(cases) == 24
    assert suite["review_status"] == "draft_unreviewed"


def test_multi_report_overwrite_is_refused(tmp_path):
    from resolv_edge.edgebench.multi_v2_benchmark import save_report
    from resolv_edge.edgebench.multi_scenarios import build_multi_suite
    output = tmp_path / "existing"
    output.mkdir()
    marker = output / "owner.txt"
    marker.write_text("preserve")
    with pytest.raises(FileExistsError):
        save_report(output, build_multi_suite(), [], {})
    assert marker.read_text() == "preserve"


def test_rehashed_forged_multi_grade_is_independently_rejected(tmp_path):
    import hashlib
    from evaluation.verify_day3 import verify_multi
    output = tmp_path / "forged"
    shutil.copytree(RESULTS / "multi-v2-q8-002", output)
    records = [json.loads(line) for line in (output / "predictions.jsonl").read_text().splitlines()]
    record = next(r for r in records if r["passed"])
    record["passed"] = False
    (output / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    metrics = json.loads((output / "metrics.json").read_text())
    metrics["passed"] -= 1
    metrics["failed"] += 1
    (output / "metrics.json").write_text(json.dumps(metrics))
    manifest = json.loads((output / "manifest.json").read_text())
    for name, metadata in manifest["artifacts"].items():
        data = (output / name).read_bytes()
        metadata.update(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))
    (output / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="regrading"):
        verify_multi(output)
