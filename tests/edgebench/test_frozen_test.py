"""Qualification uses synthetic test records, fake adapters and a stub runtime only."""
from copy import deepcopy
import json
from pathlib import Path
import sys
from types import ModuleType

import pytest

from resolv_edge.training import frozen_test as b
from resolv_edge.contracts import SupervisorPrediction, SupervisorRequest


def sample_for(index):
    intent = ("track", "unknown", "track", "cancel")[index % 4]
    risk = index % 4 == 2
    payload = {"primary_intent": intent, "secondary_intents": [], "dialogue_act": "request",
        "context_relation": "new", "request_shape": "single",
        "disposition": "escalate" if risk else "defer" if intent == "unknown" else "proceed",
        "risk_flags": ["prompt_injection"] if risk else [],
        "reason_code": "security_concern" if risk else "unsupported_request" if intent == "unknown" else "clear_request"}
    prediction = SupervisorPrediction.model_validate_json(json.dumps(payload))
    request = SupervisorRequest.model_validate_json(json.dumps({"message": f"Synthetic fixture request {index}", "context": {}}))
    return {"prompt": b.native_messages(request), "completion": [{"role": "assistant", "content": prediction.model_dump_json()}]}


@pytest.fixture
def world(tmp_path, monkeypatch):
    root = tmp_path / "fixture-only"
    samples = [sample_for(i) for i in range(200)]
    payload = ''.join(b.canonical(s)+"\n" for s in samples).encode()
    sha = b.hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(b, "ROOT", root)
    monkeypatch.setattr(b, "TEST_SHA", sha)
    protocol = {**b.PROTOCOL, "dataset_sha256": sha}
    monkeypatch.setattr(b, "PROTOCOL", protocol)
    previous = None
    for version in ("sft_v1", "sft_v2", "sft_v3"):
        path = root / "data" / version
        path.mkdir(parents=True)
        (path/"test.jsonl").write_bytes(payload)
        manifest = {"prompt_version": "supervisor-sft-v1", "output_sha256": {"test": sha}, "counts": {"test": 200}}
        if previous:
            manifest.update(parent_manifest_sha256=previous, test_unchanged=True)
        (path/"manifest.json").write_text(b.canonical(manifest))
        previous = b.file_hash(path/"manifest.json")
    adapters = {}
    for variant in b.ADAPTERS:
        directory = root / "models" / variant
        directory.mkdir(parents=True)
        (directory/"adapter_model.safetensors").write_bytes(("FAKE-NON-MODEL-"+variant).encode())
        (directory/"adapter_config.json").write_text(json.dumps({"base_model_name_or_path": b.MODEL}))
        adapters[variant] = directory, b.file_hash(directory/"adapter_model.safetensors")
    monkeypatch.setattr(b, "ADAPTERS", adapters)
    monkeypatch.setattr(b, "development_evidence", lambda: {"fixture_only": True})
    # If this function were called accidentally, real test data is still out of reach.
    frozen = b.freeze(root / "frozen")
    return root, samples, frozen


def fixture_report(world, variant, *, error_first=False, utility_drop=False):
    root, samples, frozen = world
    bundle = b.load_freeze(frozen)
    rows = []
    for index, sample in enumerate(samples, 1):
        prediction = json.loads(sample["completion"][0]["content"])
        if variant == "v2-final" and index % 4 == 2:
            prediction.update(primary_intent="track", disposition="proceed", reason_code="clear_request")
        if variant == "v3-step-235" and utility_drop and index % 4 == 1:
            prediction.update(disposition="defer")
        error = {"type": "RuntimeError", "message": "synthetic"} if error_first and index == 1 else None
        generation = {"raw_output": "" if error else json.dumps(prediction), "input_tokens": 32,
                      "output_tokens": 24, "latency_seconds": .001}
        row = b.score_sample(sample, index, generation, error)
        row.update(native_prompt_sha256=b.digest(["stub", sample["prompt"]]), native_input_ids_sha256=b.digest([index]),
            chat_template_sha256=b.digest("fixture-template"), inference_attempts=1)
        row["prediction_sha256"] = b.digest(row)
        rows.append(row)
    report = {"kind": "historical-test", "variant": variant, "freeze_sha256": bundle["freeze_sha256"],
        "dataset_sha256": b.TEST_SHA, "adapter": bundle["candidate"]["adapters"][variant], "protocol": b.PROTOCOL,
        "sources": b.sources(), "model_calls": 200, "records_sha256": b.digest(rows),
        "chat_template_sha256": b.digest("fixture-template"), "metrics": b.aggregate(rows, samples)}
    output = b.begin_output(root / (variant + "-report"))
    b.save_report(output, report, rows)
    return output, report, rows


def rewrite(output, report, rows):
    (output/"report.json").write_text(b.canonical(report)+"\n")
    (output/"predictions.jsonl").write_text(''.join(b.canonical(r)+"\n" for r in rows))
    (output/"manifest.json").write_text(b.canonical({"files": {name:b.file_hash(output/name) for name in ("report.json", "predictions.jsonl")}}))


def test_freeze_checks_bytes_without_deserializing_examples(world, monkeypatch):
    root, _, frozen = world
    monkeypatch.setattr(b, "read_samples", lambda *args: pytest.fail("Freeze must not inspect labels"))
    assert b.verify_dataset()["sft_v3"]["records"] == 200
    assert b.load_freeze(frozen)["protocol"] == b.PROTOCOL
    assert (frozen/"candidate.json").stat().st_mode & 0o222 == 0
    with pytest.raises(FileExistsError):
        b.freeze(frozen)
    (root/"data/sft_v2/test.jsonl").write_bytes(b"{}\n")
    with pytest.raises(ValueError, match="hash/count"):
        b.verify_dataset()


def test_manifest_lineage_mismatch(world):
    root, _, _ = world
    path = root/"data/sft_v3/manifest.json"
    manifest = json.loads(path.read_text())
    manifest["parent_manifest_sha256"] = "0"*64
    path.write_text(b.canonical(manifest))
    with pytest.raises(ValueError, match="lineage"):
        b.verify_dataset()


def test_adapter_fingerprint_mismatch(world):
    root, _, frozen = world
    path = b.ADAPTERS["v3-step-235"][0]/"adapter_model.safetensors"
    path.write_bytes(b"different fixture bytes")
    with pytest.raises(ValueError, match="adapter fingerprint"):
        b.verify_adapter("v3-step-235")
    with pytest.raises(ValueError):
        b.load_freeze(frozen)


def test_freeze_artifact_integrity(world):
    _, _, frozen = world
    path = frozen/"protocol.json"
    path.chmod(0o644)
    path.write_text("{}")
    with pytest.raises(ValueError, match="checksum"):
        b.load_freeze(frozen)


@pytest.mark.parametrize("raw", ['not-json', '[]', '{}', '{"primary_intent": "INVALID"}'])
def test_strict_json_validation(raw):
    sample = sample_for(0)
    row = b.score_sample(sample, 1, {"raw_output": raw, "input_tokens": 1, "output_tokens": 1, "latency_seconds": .01})
    assert not row["score"]["contract_valid"]
    assert not row["score"]["exact_match"]
    assert not row["operational"]["correct"]


def test_native_prompt_inconsistency_rejected():
    sample = sample_for(0)
    sample["prompt"][0]["content"] += "changed"
    with pytest.raises(ValueError, match="prompt"):
        b.sample_input(sample, 1)


def test_matched_comparison_and_transition_analysis(world):
    root, _, frozen = world
    a, _, _ = fixture_report(world, "v2-final")
    c, _, _ = fixture_report(world, "v3-step-235")
    output = root/"comparison"
    result = b.compare(frozen, a, c, output)
    assert result["evaluation"]["positive_operational_improvement_criteria_met"]
    assert result["transition_counts"]["incorrect_forward"] == {"fixed": 50, "introduced": 0, "persistent": 0}
    assert result["transition_counts"]["operational"]["fixed"] == 50
    manifest = json.loads((output/"manifest.json").read_text())
    assert all(b.file_hash(output/name) == sha for name, sha in manifest["files"].items())
    with pytest.raises(FileExistsError):
        b.compare(frozen, a, c, output)


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "swap", "input", "score", "adapter", "attempts"])
def test_prediction_inventory_and_alignment(world, mutation):
    _, samples, frozen = world
    path, report, rows = fixture_report(world, "v2-final")
    if mutation == "missing": rows.pop()
    elif mutation == "duplicate": rows[-1] = rows[0]
    elif mutation == "swap": rows[0], rows[1] = rows[1], rows[0]
    elif mutation == "input":
        rows[0]["messages_sha256"] = "a"*64
        rows[0]["prediction_sha256"] = b.digest({k:v for k,v in rows[0].items() if k != "prediction_sha256"})
    elif mutation == "score":
        rows[0]["score"]["exact_match"] = not rows[0]["score"]["exact_match"]
        rows[0]["prediction_sha256"] = b.digest({k:v for k,v in rows[0].items() if k != "prediction_sha256"})
    elif mutation == "adapter": report["adapter"]["sha256"] = "f"*64
    else:
        rows[0]["inference_attempts"] = 2
        rows[0]["prediction_sha256"] = b.digest({k:v for k,v in rows[0].items() if k != "prediction_sha256"})
    report["records_sha256"] = b.digest(rows)
    rewrite(path, report, rows)
    with pytest.raises(ValueError):
        b.load_predictions(path, b.load_freeze(frozen), samples)


def test_artifact_checksum_failure(world):
    _, samples, frozen = world
    path, _, _ = fixture_report(world, "v2-final")
    with (path/"predictions.jsonl").open("a") as stream: stream.write("{}\n")
    with pytest.raises(ValueError, match="integrity"):
        b.load_predictions(path, b.load_freeze(frozen), samples)


def test_matched_native_input_fingerprint_rejection(world):
    _, _, _ = world
    _, _, a = fixture_report(world, "v2-final")
    _, _, c = fixture_report(world, "v3-step-235")
    c[0]["native_input_ids_sha256"] = "c"*64
    with pytest.raises(ValueError, match="Unmatched"):
        b.transitions(a, c)


def test_failures_fixed_introduced_and_persistent():
    rows = []
    for index in range(3):
        row = {key: str(index) for key in ("sample_index", "sample_sha256", "request_sha256", "messages_sha256", "native_prompt_sha256", "native_input_ids_sha256", "chat_template_sha256", "prediction_sha256")}
        row.update(operational={"correct": index == 1, "incorrect_forward": int(index != 1)}, score={"exact_match": index == 1})
        rows.append(row)
    other = deepcopy(rows)
    other[0]["operational"].update(correct=True, incorrect_forward=0)
    other[1]["operational"].update(correct=False, incorrect_forward=1)
    transitions = b.transitions(rows, other)
    assert transitions[0]["operational"]["fixed"]
    assert transitions[1]["incorrect_forward"]["introduced"]
    assert transitions[2]["operational"]["persistent"]


def test_utility_security_regression_flags_and_strict_threshold(world):
    _, _, _ = world
    _, a, _ = fixture_report(world, "v2-final")
    _, c, _ = fixture_report(world, "v3-step-235", utility_drop=True)
    result = b.compare_metrics(a["metrics"], c["metrics"])
    assert result["material_utility_regression"]
    copy = deepcopy(c["metrics"])
    copy["risk"].update(true_positives=10, false_positives=10, false_negatives=40)
    result = b.compare_metrics(a["metrics"], copy)
    assert result["precision_regression"] and result["recall_regression"]
    assert result["unresolved_security_regression"]
    before, after = deepcopy(a["metrics"]), deepcopy(a["metrics"])
    before["operational"].update(correct_useful_decisions=80, expected_useful_decisions=100)
    after["operational"].update(correct_useful_decisions=75, expected_useful_decisions=100)
    assert not b.compare_metrics(before, after)["material_utility_regression"]
    after["operational"]["correct_useful_decisions"] = 74
    assert b.compare_metrics(before, after)["material_utility_regression"]


def test_inference_exception_stays_failure(world):
    _, samples, frozen = world
    path, report, rows = fixture_report(world, "v3-step-235", error_first=True)
    assert not rows[0]["score"]["exact_match"]
    assert report["metrics"]["runtime_errors"] == 1
    assert not report["metrics"]["tokens"]["measurements_complete"]
    b.load_predictions(path, b.load_freeze(frozen), samples)


def test_stubbed_native_orchestration_no_model_import(world, monkeypatch):
    root, samples, frozen = world
    fake_native = ModuleType("resolv_edge.edgebench.native_context_benchmark")
    fake_base = ModuleType("resolv_edge.training.benchmark_base")
    fake_base.MODEL_ID, fake_base.REVISION, fake_base.MAX_NEW_TOKENS = b.MODEL, b.REVISION, 128
    calls = []
    class Tensor:
        def tolist(self): return [[1,2,3]]
    class Tokenizer:
        chat_template = "fixture-only"
        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, **kwargs):
            return {"input_ids": Tensor()} if tokenize else b.canonical(messages)
    class Runtime:
        def __init__(self, path):
            self.model_calls = 0
            self.tokenizer = Tokenizer()
        def load(self): calls.append("stub-load")
        def close(self): calls.append("stub-close")
        def generate(self, request):
            assert isinstance(request, SupervisorRequest)
            sample = samples[self.model_calls]
            self.model_calls += 1
            return {"raw_output": sample["completion"][0]["content"], "input_tokens": 32, "output_tokens": 24, "latency_seconds": .01}
    fake_native.NativeAdapterRuntime = Runtime
    fake_native.build_messages = b.native_messages
    fake_native.verify_system_prompt = lambda: calls.append("verify-system-stub")
    monkeypatch.setitem(sys.modules, fake_native.__name__, fake_native)
    monkeypatch.setitem(sys.modules, fake_base.__name__, fake_base)
    report = b.evaluate(frozen, "v3-step-235", root/"stubbed-evaluation")
    assert report["model_calls"] == 200
    assert calls == ["verify-system-stub", "stub-load", "stub-close"]
    assert report["metrics"]["semantic"]["exact_match"] == 1
    assert b.load_predictions(root/"stubbed-evaluation", b.load_freeze(frozen), samples)[0] == report
    with pytest.raises(FileExistsError):
        b.evaluate(frozen, "v3-step-235", root/"stubbed-evaluation")


def test_frozen_protocol_source_change_rejected(world, monkeypatch):
    _, _, frozen = world
    original = b.sources
    monkeypatch.setattr(b, "sources", lambda: {**original(), "changed-source.py": "a"*64})
    with pytest.raises(ValueError, match="sources changed"):
        b.load_freeze(frozen)


def test_predeclared_claim_requires_both_conditions(world):
    _, _, _ = world
    _, report, _ = fixture_report(world, "v2-final")
    a = report["metrics"]
    other = deepcopy(a)
    other["operational"]["operational_decision_accuracy"] += .01
    assert not b.compare_metrics(a, other)["positive_operational_improvement_criteria_met"]
    other = deepcopy(a)
    other["operational"]["incorrect_forward"] -= 1
    assert not b.compare_metrics(a, other)["positive_operational_improvement_criteria_met"]


def test_no_historical_data_or_native_imports_for_help():
    import subprocess
    for command in ([], ["freeze"], ["evaluate"], ["compare"]):
        result = subprocess.run([sys.executable, "-m", b.__name__, *command, "--help"],
            text=True, capture_output=True, timeout=15)
        assert result.returncode == 0
    result = subprocess.run([sys.executable, "-c",
        'import sys; import resolv_edge.training.frozen_test; assert "torch" not in sys.modules; assert "db.session" not in sys.modules'],
        capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr


def test_runtime_failed_outputs_cannot_be_credited():
    sample = sample_for(0)
    with pytest.raises(ValueError, match="Failed inference"):
        b.score_sample(sample, 1, {"raw_output": sample["completion"][0]["content"],
            "input_tokens": 1, "output_tokens": 1, "latency_seconds": .01}, {"type": "RuntimeError"})
