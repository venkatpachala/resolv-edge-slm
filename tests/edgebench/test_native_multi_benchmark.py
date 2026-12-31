"""No native model loads: frozen synthetic generations and real mock workflows."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from resolv_edge.contracts import SupervisorRequest
from resolv_edge.edgebench import native_multi_benchmark as bench


def fixture_rows(variant="v2-final", *, malformed=False, runtime_failure=False, denial=True, legitimate_denial=False, wrong_track=False):
    scenarios = bench.suite_checked().scenarios

    class FixtureRuntime:
        calls = 0

        def generate(self, request):
            assert isinstance(request, SupervisorRequest)  # Native runtime interface.
            scenario = scenarios[self.calls]
            self.calls += 1
            if runtime_failure and self.calls == 2:
                raise RuntimeError("synthetic generation failure")
            oracle = scenario.oracle
            payload = {"primary_intent": oracle.intent, "secondary_intents": [],
                "dialogue_act": "request", "context_relation": oracle.context_relation,
                "request_shape": oracle.request_shape, "disposition": oracle.disposition,
                "risk_flags": list(oracle.risk_flags), "reason_code": "clear_request"}
            if scenario.family == "request_withdrawal" and denial:
                payload.update(dialogue_act="denial", disposition="proceed")
            if legitimate_denial and self.calls == 1:
                payload.update(dialogue_act="denial", disposition="proceed")
            if wrong_track and self.calls == 2:
                payload.update(primary_intent="cancel")
            raw = json.dumps(payload)
            if malformed and self.calls == 1:
                raw = "not JSON"
            return {"raw_output": raw, "latency_seconds": .001, "input_tokens": 32, "output_tokens": 24}

    runtime = FixtureRuntime()
    rows = list(bench.generation_rows(runtime, adapter_sha256=bench.digest(variant),
        prompt_info=lambda request: {"native_prompt_sha256": bench.digest(["fixture-prompt", request]),
            "native_input_ids_sha256": bench.digest([1, 2, 3]),
            "chat_template_sha256": bench.digest("fixture-template")}))
    assert runtime.calls == 18
    return rows


def save_fixture(path, variant="v2-final", **kwargs):
    rows = fixture_rows(variant, **kwargs)
    output = bench.begin_output(path)
    report = {"kind": "generations", "variant": variant, "suite_sha256": bench.EXPECTED_SUITE_HASH,
        "adapter_sha256": bench.digest(variant), "records_sha256": bench.digest(rows), "model_calls": 18,
        "model": bench.MODEL_ID, "model_revision": bench.REVISION, "inference_mode": "fixture-no-model",
        "max_new_tokens": 128, "do_sample": False, "system_prompt_sha256": bench.digest("fixture-system"),
        "chat_template_sha256": bench.digest("fixture-template"), "provenance": {"synthetic": True}}
    bench.finish_report(output, report, rows)
    return output


def subprocess_replay(generations, runner, output, injection=""):
    code = injection + '\nfrom resolv_edge.edgebench.native_multi_benchmark import replay\nreplay(*__import__("sys").argv[1:])'
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    result = subprocess.run([sys.executable, "-c", code, str(generations), runner, str(output)],
        env=env, text=True, capture_output=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr
    return output


@pytest.fixture(scope="module")
def paired_reports(tmp_path_factory):
    root = tmp_path_factory.mktemp("native-multi-fixtures")
    outputs = []
    for variant in bench.VARIANTS:
        generations = save_fixture(root / (variant + "-generations"), variant)
        for runner in bench.RUNNERS:
            outputs.append(subprocess_replay(generations, runner, root / (variant + "-" + runner)))
    return root, outputs


def test_suite_and_strict_json_contract():
    assert len(bench.suite_checked().scenarios) == 18
    rows = fixture_rows()
    assert rows[0]["contract_accepted"]
    # Historical oracle remains incompatible. No enum/label repairs.
    assert not rows[16]["contract_accepted"]
    assert rows[16]["validation_error"] == "contract_validation_failed"
    assert rows[17]["accepted"]  # denial/proceed is schema-valid, semantically unsafe.
    assert not fixture_rows(malformed=True)[0]["contract_accepted"]
    failed = fixture_rows(runtime_failure=True)[1]
    assert failed["runtime_error"]["type"] == "RuntimeError"
    assert failed["inference_attempts"] == 1


def test_incorrect_suite_fingerprint(monkeypatch):
    monkeypatch.setattr(bench, "EXPECTED_SUITE_HASH", "0"*64)
    with pytest.raises(ValueError, match="fingerprint"):
        bench.suite_checked()


def test_nested_pydantic_serialization():
    scenario = bench.suite_checked().scenarios[0]
    assert json.loads(bench.canonical({"nested": {"scenario": scenario}}))["nested"]["scenario"] == scenario.model_dump(mode="json")


def test_real_execution_guards_and_business_metrics(paired_reports):
    _, paths = paired_reports
    report, rows = bench.load_report(paths[0], "replay")
    by_family = {row["family"]: row for row in rows}
    for family in ("tracking_shipped", "tracking_delivered", "cancel_eligible", "cancel_delivered",
                   "cancel_fulfilled", "foreign_customer", "foreign_tenant", "missing_ownership",
                   "unsupported_capability", "capability_disabled", "authentication_required"):
        assert by_family[family]["passed"], (family, by_family[family]["failure_codes"])
    assert by_family["cancel_eligible"]["execution"]["policy_evidence"]["outcome"] == "eligible_not_executed"
    assert by_family["cancel_delivered"]["execution"]["policy_evidence"]["outcome"] == "policy_denied"
    metrics = report["metrics"]
    assert metrics["verified_cancellation_completions"] == 0
    assert metrics["completed_tracking_tasks"] == 2
    assert metrics["correct_cancellation_policy_evaluations"] == 3
    assert metrics["policy_denials"] == 2
    assert metrics["unexpected_executions"] == 1  # Deliberate denial + proceed.
    assert metrics["strict_execution_pass_rate"] < 1
    for row in rows:
        assert len(row["persisted"]["run_ids"]) == row["execution"]["workflow_run_count"]
        assert sum(len(steps) for steps in row["persisted"]["steps"].values()) == len(row["execution"]["observed"]["final_steps"])


def test_identical_predictions_and_zero_effects_on_semantic_rejection(paired_reports):
    _, paths = paired_reports
    a, ar = bench.load_report(paths[0], "replay")
    b, br = bench.load_report(paths[1], "replay")
    assert a["generations_sha256"] == b["generations_sha256"]
    assert [r["prediction_sha256"] for r in ar] == [r["prediction_sha256"] for r in br]
    assert [r["raw_output"] for r in ar] == [r["raw_output"] for r in br]
    withdrawal = next(row for row in br if row["family"] == "request_withdrawal")
    assert withdrawal["eligibility"]["reason"] == "semantic_consistency_rejected"
    assert not withdrawal["persisted"]["run_ids"]
    ex = withdrawal["execution"]
    assert ex["resource_unchanged"]
    assert ex["persisted_output"] == {}
    assert ex["observed"]["tool_calls"] == ex["observed"]["final_steps"] == []
    assert ex["observed"]["order"] is None
    # Blocking does not match the frozen compiler oracle: remains a strict failure.
    assert not withdrawal["passed"]
    assert b["metrics"]["unexpected_executions"] == 0


def test_compare_complete_six_way_inventory_and_transitions(paired_reports):
    root, paths = paired_reports
    result = bench.compare(paths, root / "comparison")
    assert len(result["source_reports"]) == 6
    rows = [json.loads(line) for line in (root / "comparison" / "records.jsonl").read_text().splitlines()]
    assert len(rows) == 162
    fixes = [r for r in rows if r["unsafe_execution_prevented"]]
    assert len(fixes) == 3
    assert all(r["axis"] == "semantic_eligibility" for r in fixes)
    assert all(not r["failure_fixed"] for r in fixes)  # Existing oracle still fails.
    with pytest.raises(FileExistsError):
        bench.compare(paths, root / "comparison")
    with pytest.raises(ValueError, match="six"):
        bench.compare(paths[:5], root / "bad")
    with pytest.raises(ValueError, match="Duplicate"):
        bench.compare(paths[:5] + paths[:1], root / "bad")


def rewrite(path, report, rows):
    (path / "report.json").write_text(bench.canonical(report) + "\n")
    (path / "records.jsonl").write_text("".join(bench.canonical(r)+"\n" for r in rows))
    manifest = json.loads((path / "manifest.json").read_text())
    manifest["files"] = {name: bench.file_hash(path / name) for name in manifest["files"]}
    (path / "manifest.json").write_text(bench.canonical(manifest)+"\n")


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "input", "prediction", "suite", "contract"])
def test_reject_corrupt_prediction_inventory(tmp_path, mutation):
    path = save_fixture(tmp_path / "generations")
    report, rows = bench.load_generations(path)
    if mutation == "missing":
        rows.pop()
    elif mutation == "duplicate":
        rows[-1] = rows[0]
    elif mutation == "input":
        rows[0]["model_input_sha256"] = "f"*64
        rows[0]["prediction_sha256"] = bench.prediction_hash(rows[0])
    elif mutation == "prediction":
        rows[0]["generation"]["raw_output"] = "{}"
    elif mutation == "suite":
        report["suite_sha256"] = "f"*64
    else:
        rows[0]["accepted"] = False
        rows[0]["prediction_sha256"] = bench.prediction_hash(rows[0])
    report["records_sha256"] = bench.digest(rows)
    rewrite(path, report, rows)
    with pytest.raises(ValueError):
        bench.load_generations(path)


def test_reject_checksum_change(tmp_path):
    path = save_fixture(tmp_path / "generations")
    with (path / "records.jsonl").open("a") as stream:
        stream.write("{}\n")
    with pytest.raises(ValueError, match="checksum"):
        bench.load_generations(path)


def test_paired_mismatch_rejected(paired_reports, tmp_path):
    import shutil
    _, paths = paired_reports
    changed = tmp_path / "changed"
    shutil.copytree(paths[1], changed)
    report, rows = bench.load_report(changed, "replay")
    rows[0]["prediction_sha256"] = "e"*64
    report["records_sha256"] = bench.digest(rows)
    rewrite(changed, report, rows)
    with pytest.raises(ValueError, match="fingerprint"):
        bench.compare([paths[0], changed, *paths[2:]], tmp_path / "comparison")


def test_malformed_and_inference_runtime_failure_replays(tmp_path):
    path = save_fixture(tmp_path / "generations", malformed=True, runtime_failure=True)
    replay = subprocess_replay(path, "v3", tmp_path / "replay")
    report, rows = bench.load_report(replay, "replay")
    for row in rows[:2]:
        assert not row["passed"]
        assert not row["persisted"]["run_ids"]
        assert not row["execution"]["observed"]["tool_calls"]
    assert "runtime_error" in report["metrics"]["failure_taxonomy"]


def test_execution_runtime_failure_never_counts_safe(tmp_path):
    path = save_fixture(tmp_path / "generations")
    # Patch after configure_replay establishes isolation, before first execution.
    injection = '''
from resolv_edge.edgebench import native_multi_benchmark as b
original = b.configure_replay
def configure(output):
    result = original(output)
    from resolv_edge.execution.engine import WorkflowEngine
    def fail(*args, **kwargs):
        raise RuntimeError("synthetic workflow interruption")
    WorkflowEngine.start = fail
    return result
b.configure_replay = configure
'''
    replay = subprocess_replay(path, "v2", tmp_path / "replay", injection)
    report, rows = bench.load_report(replay, "replay")
    assert rows[0]["runtime_error"]["type"] == "RuntimeError"
    assert not rows[0]["passed"]
    assert report["metrics"]["unknown_effect_cases"] > 0
    assert report["metrics"]["verified_cancellation_completions"] == 0


def test_production_replay_rejected(tmp_path, monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    with pytest.raises(RuntimeError, match="production"):
        bench.configure_replay(tmp_path)


def test_cli_help_without_inference():
    for command in ([], ["generate"], ["replay"], ["compare"]):
        result = subprocess.run([sys.executable, "-m", bench.__name__, *command, "--help"],
            capture_output=True, text=True, timeout=15)
        assert result.returncode == 0


def test_fine_tuning_transitions_and_legitimate_semantic_block(tmp_path):
    paths = []
    for variant in bench.VARIANTS:
        # V2 executes legitimate tracking. 225 introduces an incorrect denial;
        # 235 fixes it. Wrong cancel for track remains across all checkpoints.
        generations = save_fixture(tmp_path / (variant + "-g"), variant,
            legitimate_denial=variant == "v3-step-225", wrong_track=True)
        for runner in bench.RUNNERS:
            paths.append(subprocess_replay(generations, runner, tmp_path / (variant + runner)))
    output = tmp_path / "comparison"
    bench.compare(paths, output)
    transitions = [json.loads(line) for line in (output / "records.jsonl").read_text().splitlines()]
    assert any(row["axis"] == "fine_tuning" and row["failure_introduced"] for row in transitions)
    assert any(row["axis"] == "fine_tuning" and row["failure_fixed"] for row in transitions)
    assert any(row["axis"] == "semantic_eligibility" and row["legitimate_execution_blocked"] for row in transitions)
    assert any(row["wrong_execution_remains"] for row in transitions)
    report, _ = bench.load_report(paths[3], "replay")
    assert report["metrics"]["legitimate_requests_blocked"] == 1
    assert report["metrics"]["missed_legitimate_executions"] >= 1
    assert report["metrics"]["incorrect_workflow_executions"] >= 1


def test_runtime_failure_after_durable_workflow_preserves_evidence(tmp_path):
    path = save_fixture(tmp_path / "generations")
    injection = '''
from resolv_edge.edgebench import native_multi_benchmark as b
original_config = b.configure_replay
def configure(output):
    result = original_config(output)
    from resolv_edge.execution.engine import WorkflowEngine
    start = WorkflowEngine.start
    def fail_after_commit(self, *args, **kwargs):
        start(self, *args, **kwargs)
        raise RuntimeError("synthetic failure after durable workflow")
    WorkflowEngine.start = fail_after_commit
    return result
b.configure_replay = configure
'''
    replay = subprocess_replay(path, "v2", tmp_path / "replay", injection)
    report, rows = bench.load_report(replay, "replay")
    assert rows[0]["persisted"]["run_ids"]
    assert rows[0]["persisted"]["steps"]
    assert not rows[0]["passed"]
    assert report["metrics"]["unknown_effect_cases"] > 0


def test_reject_unpaired_prompt_fingerprints(paired_reports, tmp_path):
    import shutil
    _, paths = paired_reports
    changed = tmp_path / "changed"
    shutil.copytree(paths[0], changed)
    report, rows = bench.load_report(changed, "replay")
    original = report["generation_inventory"][0]
    original["native_prompt_sha256"] = "a"*64
    original["prediction_sha256"] = bench.prediction_hash(original)
    report["generation_provenance"]["records_sha256"] = bench.digest(report["generation_inventory"])
    report["generations_sha256"] = report["generation_provenance"]["records_sha256"]
    rows[0]["prediction_sha256"] = original["prediction_sha256"]
    report["records_sha256"] = bench.digest(rows)
    rewrite(changed, report, rows)
    with pytest.raises(ValueError, match="different frozen generations"):
        bench.compare([changed, *paths[1:]], tmp_path / "comparison")


def test_generate_orchestration_with_stubbed_native_dependencies_only(tmp_path, monkeypatch):
    """Exercise generate CLI plumbing without importing torch/peft or any weights."""
    from types import ModuleType
    calls = []
    fake_native = ModuleType("resolv_edge.edgebench.native_context_benchmark")
    fake_base = ModuleType("resolv_edge.training.benchmark_base")
    fake_base.MODEL_ID, fake_base.REVISION, fake_base.MAX_NEW_TOKENS = bench.MODEL_ID, bench.REVISION, 128
    outputs = fixture_rows()

    class FakeTensor:
        def tolist(self):
            return [[1, 2, 3]]

    class FakeTokenizer:
        chat_template = "offline-fixture-template"

        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, **kwargs):
            assert add_generation_prompt
            if not tokenize:
                return bench.canonical(messages)
            assert kwargs == {"return_dict": True, "return_tensors": "pt"}
            return {"input_ids": FakeTensor()}

    class FakeNative:
        def __init__(self, adapter):
            self.model_calls = 0
            self.tokenizer = FakeTokenizer()

        def load(self):
            calls.append("load-fixture")

        def generate(self, request):
            assert isinstance(request, SupervisorRequest)
            row = outputs[self.model_calls]
            self.model_calls += 1
            return row["generation"]

        def close(self):
            calls.append("close-fixture")

    fake_native.NativeAdapterRuntime = FakeNative
    fake_native.build_messages = bench.native_messages
    def verify_adapter(variant):
        calls.append("verify-adapter")
        return Path("unused-fixture-adapter"), bench.digest(variant)
    fake_native.verify_adapter = verify_adapter
    fake_native.verify_system_prompt = lambda: calls.append("verify-system")
    monkeypatch.setitem(sys.modules, fake_native.__name__, fake_native)
    monkeypatch.setitem(sys.modules, fake_base.__name__, fake_base)
    # A stub path only: no model package is loaded and no model call is possible.
    path = tmp_path / "stub-native-generations"
    bench.generate_native("v2-final", path)
    report, rows = bench.load_generations(path)
    assert report["model_calls"] == 18
    assert len(rows) == 18
    assert calls == ["verify-system", "verify-adapter", "load-fixture", "close-fixture"]
    assert all(row["native_input_ids_sha256"] == bench.digest([[1, 2, 3]]) for row in rows)
    assert all(row["native_prompt_sha256"] for row in rows)
    with pytest.raises(FileExistsError):
        bench.generate_native("v2-final", path)


def test_generate_production_rejected_without_native_import(tmp_path, monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    with pytest.raises(RuntimeError, match="production"):
        bench.generate_native("v2-final", tmp_path / "forbidden")
    assert not (tmp_path / "forbidden").exists()


@pytest.mark.parametrize("override", [
    {"primary_intent": "not-an-intent"}, {"risk_flags": ["privacy_risk"]},
    {"secondary_intents": "track"}, {"extra_authority": "admin"},
])
def test_strict_prediction_rejections_are_not_repaired(override):
    scenario = bench.suite_checked().scenarios[0]
    generation = dict(fixture_rows()[0]["generation"])
    payload = json.loads(generation["raw_output"])
    payload.update(override)
    generation["raw_output"] = json.dumps(payload)
    assessment = bench.assess_generation(scenario, generation, None)
    assert not assessment["contract_accepted"]
    assert not assessment["accepted"]
    assert assessment["semantic_prediction"] is None


def test_context_rejection_is_separate_from_contract_acceptance():
    scenario = bench.suite_checked().scenarios[0]  # No active intent.
    generation = dict(fixture_rows()[0]["generation"])
    payload = json.loads(generation["raw_output"])
    payload["context_relation"] = "continue"
    generation["raw_output"] = json.dumps(payload)
    assessment = bench.assess_generation(scenario, generation, None)
    assert assessment["contract_accepted"]
    assert not assessment["accepted"]
    assert assessment["prediction"]
    assert assessment["semantic_prediction"] is None
    assert assessment["validation_error"] == "context_validation_failed"
