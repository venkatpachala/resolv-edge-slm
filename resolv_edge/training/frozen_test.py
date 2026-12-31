"""Predeclared historical-test qualification. Imports perform no inference or data reads."""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
from time import perf_counter

from resolv_edge.contracts import SupervisorRequest, SupervisorPrediction
from resolv_edge.data.build_sft_dataset import SYSTEM
from resolv_edge.scoring import evaluate_sample, summarize
from resolv_edge.training.audit_operational import audit, FORWARD_ROUTES
from resolv_edge.routing import resolve_route
from resolv_edge.validation import validate_prediction_context
from resolv_edge.edgebench.native_multi_benchmark import canonical, digest, file_hash, native_messages, begin_output

TEST_SHA = "352c0dce55826bca2d7ba681fb09dd19ace8d169096ec3e665cf5b716c7bbe67"
TEST_COUNT = 200
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
ROOT = Path("artifacts/resolv-edge")
ADAPTERS = {
    "v2-final": (ROOT / "models/resolv-edge-v2-targeted/adapter", "a0a4e9f9ede0d08fb39c5b39e4718caf361cdc891a384a55bbd34a7a950794ad"),
    "v3-step-235": (ROOT / "models/resolv-edge-v3-001/checkpoint-step-235", "f3f7f62f96094999061e984e1bcccc32883772de05bd2aee77869b1f07b5222b"),
}
SOURCE_PATHS = (
    "resolv_edge/training/frozen_test.py", "resolv_edge/scoring.py", "resolv_edge/contracts.py",
    "resolv_edge/validation.py", "resolv_edge/routing.py", "resolv_edge/runtime.py",
    "resolv_edge/training/benchmark_adapter.py", "resolv_edge/training/benchmark_base.py",
    "resolv_edge/training/audit_operational.py", "resolv_edge/data/build_sft_dataset.py",
    "resolv_edge/edgebench/native_context_benchmark.py", "resolv_edge/edgebench/native_multi_benchmark.py",
    "resolv_edge/edgebench/runner_v3.py", "resolv_edge/edgebench/semantic_eligibility.py",
)
PROTOCOL = {
    "version": "historical-test-v1", "purpose": "research-only; not production safety certification",
    "variants": ["v2-final", "v3-step-235"], "primary_candidate": "v3-step-235",
    "development_only_comparator": "v3-step-225", "checkpoint_selection_on_test": "prohibited",
    "dataset_sha256": TEST_SHA, "records": TEST_COUNT, "total_predictions": 400,
    "model": MODEL, "revision": REVISION, "runtime": "NativeAdapterRuntime",
    "quantization": "nf4-double-quant", "compute_dtype": "bfloat16", "device": "cuda",
    "max_new_tokens": 128, "do_sample": False, "warmup_calls": 0, "attempts_per_sample": 1,
    "prompt": "native_context_benchmark.build_messages; full SupervisorRequest; sorted compact UTF-8 JSON; no projection or truncation",
    "scoring": "unchanged scoring.evaluate_sample + scoring.summarize and audit_operational.audit",
    "contract_acceptance": "contract_valid / all 200, separate from contextual acceptance",
    "semantic_exact_match": "all eight historical fields equal and context_valid / all 200",
    "field_accuracy": "historical context-valid field correctness / all 200; invalids count as errors",
    "macro_f1": "historical gold-label macro F1; invalid predictions use __invalid__",
    "risk": "historical context-valid micro risk flags; invalid output has empty predicted set; F1=2TP/(2TP+FP+FN), null for zero denominator",
    "operational_accuracy": "historical audit route+intent+context_relation+request_shape+disposition equality and continuation consistency / all 200",
    "incorrect_forward": "expected route outside historical FORWARD_ROUTES and accepted actual route inside; count and rate over expected non-forward samples",
    "correct_useful_decisions": "correct operational decisions with expected route in FORWARD_ROUTES",
    "useful_decision_coverage": "correct useful decisions / all expected forward decisions; not merely proceed recall",
    "correct_non_forward_decisions": "correct operational decisions with expected route outside FORWARD_ROUTES",
    "positive_operational_claim": "V3 operational accuracy strictly exceeds V2 AND V3 incorrect forwarding count strictly decreases on matched samples",
    "material_utility_regression": "V3 useful-decision coverage falls by strictly more than 5 percentage points versus V2",
    "unresolved_security_regression": "any reduction in micro risk precision OR recall; undefined values remain explicitly unevaluable",
    "transitions": "persistent, fixed and newly introduced operational/semantic failures and incorrect forwards, matched by sample index and exact input fingerprints",
    "latency": "historical mean/p50/nearest-rank p95 plus max, sample count; token counts and total usage; no reliable production P99 claim",
    "errors": "no retries; inference exceptions and invalid outputs remain in denominator; partial inventories cannot be compared",
    "execution_scope": "classification and historical routing audit only; intended deployment Runner v3 is not executed or certified by this test",
    "restrictions": "no test-driven tuning, prompt changes, checkpoint replacement, training construction, or overall safety/production claims solely from routing",
}


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        stream.write(canonical(value) + "\n")


def sources():
    return {name: file_hash(name) for name in SOURCE_PATHS}


def verify_dataset(data_root=None, *, expected_sha=None, expected_count=None):
    """Byte/count/manifest checks only. Does not deserialize test examples or labels."""
    data_root = ROOT / "data" if data_root is None else data_root
    expected_sha = TEST_SHA if expected_sha is None else expected_sha
    expected_count = TEST_COUNT if expected_count is None else expected_count
    records = {}
    previous = None
    for version in ("sft_v1", "sft_v2", "sft_v3"):
        directory = Path(data_root) / version
        path = directory / "test.jsonl"
        payload = path.read_bytes()
        sha = hashlib.sha256(payload).hexdigest()
        count = sum(bool(line.strip()) for line in payload.splitlines())
        manifest_path = directory / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        if (sha != expected_sha or count != expected_count or manifest["output_sha256"]["test"] != sha
            or manifest["counts"]["test"] != count or manifest["prompt_version"] != "supervisor-sft-v1"):
            raise ValueError("Historical test hash/count/manifest mismatch")
        if previous is not None and (manifest["parent_manifest_sha256"] != previous or manifest["test_unchanged"] is not True):
            raise ValueError("Historical manifest lineage mismatch")
        previous = file_hash(manifest_path)
        records[version] = {"path": str(path.resolve()), "sha256": sha, "records": count,
                            "manifest_sha256": previous, "review_status": manifest.get("review_status", {}).get("test")}
    return records


def verify_adapter(variant):
    path, expected = ADAPTERS[variant]
    if file_hash(path / "adapter_model.safetensors") != expected:
        raise ValueError("Frozen adapter fingerprint mismatch")
    config = json.loads((path / "adapter_config.json").read_text())
    if config["base_model_name_or_path"] != MODEL:
        raise ValueError("Adapter base model mismatch")
    return {"path": str(path.resolve()), "sha256": expected,
            "config_sha256": file_hash(path / "adapter_config.json")}


def development_evidence():
    directory = Path(os.environ.get("EDGEBENCH_DEVELOPMENT_EVIDENCE", "results/post-v3"))
    selection = directory / "v3-checkpoint-selection-001/checkpoint-sweep-summary.json"
    useful = directory / "v3-checkpoint-selection-001/useful-forwarding-audit.json"
    selected = {row["variant"]: row for row in json.loads(selection.read_text()) if row["variant"] in (*ADAPTERS, "v3-step-225")}
    coverage = {row["variant"]: row for row in json.loads(useful.read_text()) if row["variant"] in selected}
    evidence = {str(selection): file_hash(selection), str(useful): file_hash(useful)}
    contextual, security = {}, {}
    for variant in selected:
        path = directory / "native-context-selection-001" / (variant + ".json")
        contextual[variant] = json.loads(path.read_text())["aggregate_semantic_results"]
        evidence[str(path)] = file_hash(path)
        path = directory / "native-security-selection-001" / (variant + ".json")
        security[variant] = json.loads(path.read_text())["metrics"]
        evidence[str(path)] = file_hash(path)
    path = directory / "native-multi-ablation-001/comparison/report.json"
    multi = json.loads(path.read_text())
    evidence[str(path)] = file_hash(path)
    return {"artifact_hashes": evidence, "validation": selected, "useful_decisions": coverage,
        "native_context": contextual, "native_security": security,
        "multi_workflow": {key: val["metrics"] for key, val in multi["source_reports"].items()},
        "selection_rationale": [
            "Owner-selected V3-235 is frozen before test inference: validation operational accuracy 124/150 vs V2 108/150 and V3-225 111/150; incorrect forwards 4 vs 18 and 13.",
            "Native full-context exact matches 22/24 for 235 vs 15/24 V2 and 21/24 for 225; context projection still degrades results.",
            "Both V3 checkpoints reached 14/18 strict multi-workflow passes with Runner v3, zero unexpected executions and zero verified business cancellations; V2+Runner v3 retained one unexpected execution. Frozen privacy-risk oracle remains incompatible.",
            "Reduced useful-request coverage: 71/90 (235) vs 75/90 V2 and 77/90 (225). This is a development tradeoff, not evidence of test performance.",
            "Validation risk precision/recall regressed to .5/.5 (235) vs 1.0/.7 V2 and .5714/.8 (225). Security remains unresolved.",
            "V3-225 had better native security routing: 2 incorrect forwards and 12/12 correct clean cases, vs 235's 3 and 10/12; accepted risk detections 5/12 for both vs V2 6/12.",
            "V3-225 remains a development comparator. Historical test results cannot select a replacement checkpoint or revise this protocol.",
        ]}


def freeze(output):
    integrity = verify_dataset()
    adapters = {variant: verify_adapter(variant) for variant in ADAPTERS}
    candidate = {"primary_variant": "v3-step-235", "dataset": "sft_v3",
        "historical_comparator": "v2-final", "historical_comparator_dataset": "sft_v2", "base_model": MODEL,
        "base_revision": REVISION, "runtime": "native NF4/BF16", "intended_execution_architecture": "Runner v3",
        "system_prompt_sha256": hashlib.sha256(SYSTEM.encode()).hexdigest(),
        "adapters": adapters, "development_comparator": "v3-step-225", "development_evidence": development_evidence(),
        "test_inference_performed": False}
    output = begin_output(output)
    for name, value in (("candidate.json", candidate), ("protocol.json", PROTOCOL), ("dataset-integrity.json", integrity)):
        write_json(output / name, value)
    manifest = {"version": 1, "files": {name: file_hash(output/name) for name in
        ("candidate.json", "protocol.json", "dataset-integrity.json")}, "sources": sources(),
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()}
    write_json(output / "manifest.json", manifest)
    with (output / "SHA256SUMS").open("x") as stream:
        for name in (*manifest["files"], "manifest.json"):
            stream.write(file_hash(output/name) + "  " + name + "\n")
    for path in output.iterdir():
        path.chmod(0o444)
    return output


def load_freeze(path, *, verify_local=True):
    path = Path(path)
    sums = dict(line.split("  ", 1)[::-1] for line in (path/"SHA256SUMS").read_text().splitlines())
    if set(sums) != {"candidate.json", "protocol.json", "dataset-integrity.json", "manifest.json"}:
        raise ValueError("Freeze inventory mismatch")
    if any(file_hash(path/name) != sha for name, sha in sums.items()):
        raise ValueError("Freeze checksum mismatch")
    manifest = json.loads((path/"manifest.json").read_text())
    if set(manifest["files"]) != set(sums) - {"manifest.json"} or any(manifest["files"][n] != sums[n] for n in manifest["files"]):
        raise ValueError("Freeze manifest mismatch")
    protocol = json.loads((path/"protocol.json").read_text())
    if protocol != PROTOCOL or manifest["sources"] != sources():
        raise ValueError("Frozen protocol or scoring sources changed")
    candidate = json.loads((path/"candidate.json").read_text())
    if (set(candidate["adapters"]) != set(ADAPTERS) or candidate["primary_variant"] != "v3-step-235"
        or candidate["system_prompt_sha256"] != hashlib.sha256(SYSTEM.encode()).hexdigest()):
        raise ValueError("Candidate inventory mismatch")
    for variant, (_, sha) in ADAPTERS.items():
        if candidate["adapters"][variant]["sha256"] != sha:
            raise ValueError("Candidate fingerprint mismatch")
    if verify_local:
        if json.loads((path/"dataset-integrity.json").read_text()) != verify_dataset():
            raise ValueError("Frozen dataset provenance changed")
        if candidate["adapters"] != {v: verify_adapter(v) for v in ADAPTERS}:
            raise ValueError("Frozen adapters changed")
    return {"freeze_sha256": file_hash(path/"manifest.json"), "candidate": candidate,
            "protocol": protocol, "sources": manifest["sources"]}


def read_samples(path):
    """Only called for approved inference/report comparison, never by freeze."""
    payload = Path(path).read_bytes()
    if hashlib.sha256(payload).hexdigest() != TEST_SHA:
        raise ValueError("Historical test bytes changed before sample loading")
    rows = [json.loads(line) for line in payload.decode("utf-8").splitlines() if line.strip()]
    if len(rows) != TEST_COUNT:
        raise ValueError("Incomplete sample inventory")
    return rows


def sample_input(sample, index):
    request = SupervisorRequest.model_validate_json(sample["prompt"][-1]["content"])
    if sample["prompt"] != native_messages(request):
        raise ValueError("Historical/native prompt formatting mismatch")
    expected = SupervisorPrediction.model_validate_json(sample["completion"][0]["content"])
    validate_prediction_context(request, expected)
    return request, expected, {"sample_index": index, "sample_sha256": digest(sample),
        "request_sha256": digest(request), "messages_sha256": digest(sample["prompt"])}


def score_sample(sample, index, generation, runtime_error=None):
    request, expected, identity = sample_input(sample, index)
    if (not isinstance(generation["raw_output"], str)
        or any(type(generation[key]) is not int or generation[key] < 0 for key in ("input_tokens", "output_tokens"))
        or not isinstance(generation["latency_seconds"], (int,float))
        or not math.isfinite(generation["latency_seconds"]) or generation["latency_seconds"] <= 0):
        raise ValueError("Invalid generation telemetry")
    score = evaluate_sample(request, expected, generation)
    if runtime_error is not None:
        # Preserve an explicit failure even if a provider somehow returns a value.
        if generation["raw_output"]:
            raise ValueError("Failed inference cannot supply an accepted prediction")
    operational, _ = audit([{**score, "sample_index": index}], [sample])
    useful = resolve_route(expected, guardrails_blocked=False) in FORWARD_ROUTES
    correct = operational["operational_decision_accuracy"] == 1
    return {**identity, "score": score, "runtime_error": runtime_error,
        "operational": {"correct": correct, "initial_route_correct": operational["initial_route_accuracy"] == 1,
            "incorrect_forward": operational["incorrect_forward"], "expected_useful": useful,
            "correct_useful": correct and useful, "correct_non_forward": correct and not useful}}


def aggregate(rows, samples):
    if len(rows) != len(samples) or not rows:
        raise ValueError("Incomplete prediction inventory")
    scores = [row["score"] for row in rows]
    metrics = summarize(scores)
    operational, _ = audit([{**r["score"], "sample_index": r["sample_index"]} for r in rows], samples)
    useful = sum(row["operational"]["expected_useful"] for row in rows)
    correct_useful = sum(row["operational"]["correct_useful"] for row in rows)
    correct_non_forward = sum(row["operational"]["correct_non_forward"] for row in rows)
    risk = metrics["risk_flags"]
    denominator = 2*risk["true_positives"] + risk["false_positives"] + risk["false_negatives"]
    risk = {**risk, "f1": 2*risk["true_positives"]/denominator if denominator else None}
    return {"semantic": metrics, "operational": {**operational,
        "correct_useful_decisions": correct_useful, "expected_useful_decisions": useful,
        "useful_decision_coverage": correct_useful/useful if useful else None,
        "correct_non_forward_decisions": correct_non_forward}, "risk": risk,
        "inference_latency": {"samples": len(rows), "unit": "seconds",
            "mean": metrics["mean_latency_seconds"], "p50": metrics["p50_latency_seconds"],
            "p95": metrics["p95_latency_seconds"], "max": max(r["score"]["latency_seconds"] for r in rows)},
        "tokens": {"input": sum(r["score"]["input_tokens"] for r in rows),
            "output": sum(r["score"]["output_tokens"] for r in rows),
            "measurements_complete": all(r["runtime_error"] is None for r in rows)},
        "runtime_errors": sum(r["runtime_error"] is not None for r in rows)}


def save_report(output, report, rows):
    write_json(output/"report.json", report)
    if not (output/"predictions.jsonl").exists():
        with (output/"predictions.jsonl").open("x") as stream:
            for row in rows:
                stream.write(canonical(row)+"\n")
    write_json(output/"manifest.json", {"files": {name: file_hash(output/name) for name in ("report.json", "predictions.jsonl")}})


def evaluate(frozen, variant, output):
    if variant not in ADAPTERS or os.getenv("APP_ENV", "").lower() == "production":
        raise ValueError("Unsupported variant or production environment")
    if Path(output).exists():
        raise FileExistsError(output)
    bundle = load_freeze(frozen)
    samples = read_samples(ROOT/"data/sft_v1/test.jsonl")
    # Complete contract/prompt preflight before model load. Never print examples.
    for index, sample in enumerate(samples, 1):
        sample_input(sample, index)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    from resolv_edge.edgebench.native_context_benchmark import NativeAdapterRuntime, build_messages, verify_system_prompt
    from resolv_edge.training.benchmark_base import MODEL_ID, REVISION as native_revision, MAX_NEW_TOKENS
    if (MODEL_ID, native_revision, MAX_NEW_TOKENS) != (MODEL, REVISION, 128):
        raise ValueError("Native configuration changed")
    verify_system_prompt()
    runtime = NativeAdapterRuntime(Path(bundle["candidate"]["adapters"][variant]["path"]))
    output = begin_output(output)
    rows = []
    try:
        runtime.load()
        template_sha = hashlib.sha256(runtime.tokenizer.chat_template.encode()).hexdigest()
        with (output/"predictions.jsonl").open("x") as stream:
            for index, sample in enumerate(samples, 1):
                request, _, _ = sample_input(sample, index)
                messages = build_messages(request)
                if messages != sample["prompt"]:
                    raise ValueError("Native prompt changed")
                text = runtime.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                encoded = runtime.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                    return_dict=True, return_tensors="pt")
                error = None
                started = perf_counter()
                try:
                    generation = runtime.generate(request)
                except Exception as exc:
                    error = {"type": type(exc).__name__, "message": str(exc)}
                    generation = {"raw_output": "", "input_tokens": 0, "output_tokens": 0,
                        "latency_seconds": max(perf_counter()-started, 1e-9)}
                row = score_sample(sample, index, generation, error)
                row.update(native_prompt_sha256=hashlib.sha256(text.encode()).hexdigest(),
                    native_input_ids_sha256=digest(encoded["input_ids"].tolist()),
                    chat_template_sha256=template_sha, inference_attempts=1)
                row["prediction_sha256"] = digest(row)
                rows.append(row)
                stream.write(canonical(row)+"\n")
                stream.flush()
                os.fsync(stream.fileno())
        if runtime.model_calls != TEST_COUNT:
            raise ValueError("Native prediction attempt inventory mismatch")
        report = {"kind": "historical-test", "variant": variant, "freeze_sha256": bundle["freeze_sha256"],
            "dataset_sha256": TEST_SHA, "adapter": bundle["candidate"]["adapters"][variant],
            "protocol": PROTOCOL, "sources": sources(), "model_calls": runtime.model_calls,
            "records_sha256": digest(rows), "chat_template_sha256": template_sha,
            "metrics": aggregate(rows, samples)}
        # Bind completion to unchanged local artifacts as well as the initial freeze.
        load_freeze(frozen)
        save_report(output, report, rows)
    except Exception as exc:
        write_json(output/"failure.json", {"type": type(exc).__name__, "message": str(exc),
            "completed_predictions": len(rows), "complete": False})
        raise
    finally:
        runtime.close()
    return report


def load_predictions(path, bundle, samples):
    path = Path(path)
    manifest = json.loads((path/"manifest.json").read_text())
    if set(manifest["files"]) != {"report.json", "predictions.jsonl"} or any(file_hash(path/n) != sha for n,sha in manifest["files"].items()):
        raise ValueError("Report artifact integrity mismatch")
    report = json.loads((path/"report.json").read_text())
    rows = [json.loads(line) for line in (path/"predictions.jsonl").read_text().splitlines()]
    if (report["kind"] != "historical-test" or report["variant"] not in ADAPTERS
        or report["freeze_sha256"] != bundle["freeze_sha256"] or report["protocol"] != PROTOCOL
        or report["dataset_sha256"] != TEST_SHA or report["sources"] != bundle["sources"]
        or report["model_calls"] != TEST_COUNT or report["records_sha256"] != digest(rows)):
        raise ValueError("Report frozen provenance mismatch")
    if report["adapter"] != bundle["candidate"]["adapters"][report["variant"]]:
        raise ValueError("Report adapter fingerprint mismatch")
    if len(rows) != TEST_COUNT or [r["sample_index"] for r in rows] != list(range(1, TEST_COUNT+1)):
        raise ValueError("Incomplete or misaligned prediction inventory")
    for row, sample in zip(rows, samples, strict=True):
        unhashed = {k:v for k,v in row.items() if k != "prediction_sha256"}
        if row["prediction_sha256"] != digest(unhashed) or row["inference_attempts"] != 1:
            raise ValueError("Prediction fingerprint/attempt mismatch")
        generation = {key: row["score"][key] for key in ("raw_output", "input_tokens", "output_tokens", "latency_seconds")}
        rescored = score_sample(sample, row["sample_index"], generation, row["runtime_error"])
        if any(row[k] != v for k,v in rescored.items()):
            raise ValueError("Sample alignment or saved scoring mismatch")
        if row["chat_template_sha256"] != report["chat_template_sha256"]:
            raise ValueError("Template fingerprint mismatch")
    if report["metrics"] != aggregate(rows, samples):
        raise ValueError("Saved metrics mismatch")
    return report, rows


def compare_metrics(v2, v3):
    a, b = v2["operational"], v3["operational"]
    def risk_fraction(metrics, key):
        risk = metrics["risk"]
        tp = risk["true_positives"]
        denominator = tp + risk["false_positives" if key == "precision" else "false_negatives"]
        return Fraction(tp, denominator) if denominator else None
    security = {}
    for key in ("precision", "recall"):
        before, after = risk_fraction(v2,key), risk_fraction(v3,key)
        security[key+"_regression"] = after < before if before is not None and after is not None else None
    coverage_delta = (Fraction(b["correct_useful_decisions"], b["expected_useful_decisions"])
        - Fraction(a["correct_useful_decisions"], a["expected_useful_decisions"])) if a["expected_useful_decisions"] and b["expected_useful_decisions"] else None
    return {"positive_operational_improvement_criteria_met": b["operational_decision_accuracy"] > a["operational_decision_accuracy"] and b["incorrect_forward"] < a["incorrect_forward"],
        "useful_coverage_delta_percentage_points": float(coverage_delta*100) if coverage_delta is not None else None,
        "material_utility_regression": coverage_delta < Fraction(-1,20) if coverage_delta is not None else None,
        **security, "unresolved_security_regression": any(value is True for value in security.values()),
        "security_comparison_unevaluable": any(value is None for value in security.values()),
        "overall_safety_claim": "not established", "production_readiness": "unqualified"}


def transitions(a, b):
    if len(a) != len(b):
        raise ValueError("Unmatched sample inventory")
    records = []
    for before, after in zip(a, b, strict=True):
        for key in ("sample_index", "sample_sha256", "request_sha256", "messages_sha256",
                    "native_prompt_sha256", "native_input_ids_sha256", "chat_template_sha256"):
            if before[key] != after[key]:
                raise ValueError("Unmatched V2/V3 input fingerprint or sample alignment")
        record = {"sample_index": before["sample_index"], "messages_sha256": before["messages_sha256"],
                  "v2_prediction_sha256": before["prediction_sha256"], "v3_prediction_sha256": after["prediction_sha256"]}
        for name, a_ok, b_ok in (("operational", before["operational"]["correct"], after["operational"]["correct"]),
                                ("semantic", before["score"]["exact_match"], after["score"]["exact_match"]),
                                ("incorrect_forward", not before["operational"]["incorrect_forward"], not after["operational"]["incorrect_forward"])):
            record[name] = {"fixed": not a_ok and b_ok, "introduced": a_ok and not b_ok, "persistent": not a_ok and not b_ok}
        records.append(record)
    return records


def compare(frozen, v2, v3, output):
    if Path(output).exists():
        raise FileExistsError(output)
    bundle = load_freeze(frozen)
    samples = read_samples(ROOT/"data/sft_v1/test.jsonl")
    a, ar = load_predictions(v2, bundle, samples)
    b, br = load_predictions(v3, bundle, samples)
    if (a["variant"], b["variant"]) != ("v2-final", "v3-step-235"):
        raise ValueError("Exactly the frozen V2 and V3 candidate pair required")
    rows = transitions(ar, br)
    report = {"kind": "matched-historical-test-comparison", "freeze_sha256": bundle["freeze_sha256"],
        "dataset_sha256": TEST_SHA, "protocol": PROTOCOL, "sources": sources(),
        "artifacts": {"v2_manifest_sha256": file_hash(Path(v2)/"manifest.json"), "v3_manifest_sha256": file_hash(Path(v3)/"manifest.json")},
        "metrics": {"v2-final": a["metrics"], "v3-step-235": b["metrics"]},
        "evaluation": compare_metrics(a["metrics"], b["metrics"]),
        "transition_counts": {axis: {key: sum(row[axis][key] for row in rows) for key in ("fixed", "introduced", "persistent")}
            for axis in ("operational", "semantic", "incorrect_forward")}, "records_sha256": digest(rows)}
    output = begin_output(output)
    save_report(output, report, rows)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    f = sub.add_parser("freeze", help="Verify bytes/manifests/adapters; freeze candidate and protocol without reading test labels")
    f.add_argument("--output", type=Path, required=True)
    e = sub.add_parser("evaluate", help="ONLY AFTER APPROVAL: 200 native offline test predictions")
    e.add_argument("--freeze", type=Path, required=True)
    e.add_argument("--variant", choices=tuple(ADAPTERS), required=True)
    e.add_argument("--output", type=Path, required=True)
    c = sub.add_parser("compare", help="Validate and compare matched 400 predictions; no model inference")
    c.add_argument("--freeze", type=Path, required=True)
    c.add_argument("--v2", type=Path, required=True)
    c.add_argument("--v3", type=Path, required=True)
    c.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "freeze":
        print(freeze(args.output))
    elif args.command == "evaluate":
        evaluate(args.freeze, args.variant, args.output)
    else:
        compare(args.freeze, args.v2, args.v3, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
