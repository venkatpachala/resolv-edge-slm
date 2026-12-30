"""Synthetic V3 provenance, generator parity and rejection boundaries."""
from collections import Counter
from copy import deepcopy
import importlib
import json
from pathlib import Path

import pytest

from resolv_edge.data import audit_v3_candidates as audit
from resolv_edge.data.validate_contrasts_v3 import read_jsonl, validate_record, validate_pairs
from resolv_edge.data.import_reviews_v3 import validate_review

DATA = Path(__file__).resolve().parents[1] / "data/v3"


def test_all_qualified_records_rebuild_from_original_reviews(monkeypatch):
    monkeypatch.setattr(audit, "BASE", DATA)
    records, hashes, counts = audit.load_qualified_batches()
    assert list(counts.values()) == [6, 16, 116, 80, 60, 80, 120]
    assert len(records) == 478
    assert len(validate_pairs(records)) == 239
    assert Counter(r["review_status"] for r in records) == {
        "owner_assisted_reviewed": 22, "automated_reviewed": 456}
    assert records == read_jsonl(DATA / "combined_eligible_001.jsonl")
    assert len({r["id"] for r in records}) == 478
    assert len({r["input_sha256"] for r in records}) == 478


@pytest.mark.parametrize("name", ["b", "c", "d", "e", "f"])
def test_deterministic_generators_reproduce_published_drafts(name):
    module = importlib.import_module("resolv_edge.data.generate_v3_batch_" + name)
    if name == "e":
        generated = module.build_privacy_records() + module.build_security_records()
    elif name == "f":
        generated = module.build_policy_records() + module.build_capability_records() + module.build_multiple_records()
    else:
        generated = module.build_records()
    assert generated == read_jsonl(DATA / f"batch_{name}_001_draft.jsonl")
    validate_pairs(generated)
    for row in generated:
        validate_record(row)


@pytest.mark.parametrize("name", ["pilot", "a"])
def test_initial_generators_reproduce_author_reviewed_inputs(name, monkeypatch):
    module = importlib.import_module("resolv_edge.data." + (
        "generate_contrasts_v3" if name == "pilot" else "generate_v3_batch_a"))
    records = []
    monkeypatch.setattr(module, "RECORDS", records)
    pilot = importlib.import_module("resolv_edge.data.generate_contrasts_v3")
    monkeypatch.setattr(pilot, "RECORDS", records)
    module.generate_capability_pairs()
    if name == "pilot":
        module.generate_context_pairs()
    else:
        module.generate_independence_pairs()
    expected = DATA / ("contrast_pilot.jsonl" if name == "pilot" else "batch_a_001_draft.jsonl")
    assert module.RECORDS == read_jsonl(expected)


@pytest.mark.parametrize("mutation", ["input", "route", "augmentation", "rationale", "review_status"])
def test_record_tampering_fails(mutation):
    row = deepcopy(read_jsonl(DATA / "contrast_pilot.jsonl")[0])
    if mutation == "input":
        row["input"]["message"] += " altered"
    elif mutation == "route":
        row["expected_route"] = "invalid_route"
    elif mutation == "augmentation":
        row["augmentation"] = "Z"
    elif mutation == "rationale":
        row["annotation_rationale"] = " "
    else:
        row["review_status"] = "independently_reviewed"
    with pytest.raises(ValueError):
        validate_record(row)


def test_changed_draft_cannot_reuse_author_review():
    row = deepcopy(read_jsonl(DATA / "contrast_pilot.jsonl")[0])
    review = read_jsonl(DATA / "contrast_pilot_reviews.jsonl")[0]
    row["annotation_rationale"] += " changed"
    with pytest.raises(ValueError, match="draft changed"):
        validate_review(row, review)


@pytest.mark.parametrize("method", [None, "", "independent_human_review"])
def test_ambiguous_review_provenance_is_rejected(method):
    row = read_jsonl(DATA / "contrast_pilot.jsonl")[0]
    review = deepcopy(read_jsonl(DATA / "contrast_pilot_reviews.jsonl")[0])
    review["review_method"] = method
    with pytest.raises(ValueError, match="review method"):
        validate_review(row, review)


def test_incomplete_pairs_are_rejected():
    row = read_jsonl(DATA / "contrast_pilot.jsonl")[0]
    with pytest.raises(ValueError, match="exactly two"):
        validate_pairs([row])


def test_overlap_audit_does_not_claim_independent_annotation():
    report = json.loads((DATA.parents[1] / "results/day3/v3-candidate-audit-001.json").read_text())
    assert report["evaluation_overlap_findings"] == 0
    assert report["historical_train_similarity_findings"] == 0
    assert report["internal_similarity_findings"] == len(report["internal_findings"]) == 17
    assert report["review_status"]["automated_reviewed"] == 456
