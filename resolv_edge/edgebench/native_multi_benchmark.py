"""Frozen native-adapter inference followed by paired, guarded execution replay.

Development research only. Importing this module loads neither a model nor a
DB engine. Replay CLI configures a new mock SQLite DB before execution imports.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter

from pydantic_core import to_jsonable_python

from resolv_edge.contracts import SupervisorPrediction
from resolv_edge.edgebench.adapters import adapt_generation, project_supervisor_request
from resolv_edge.edgebench.multi_scenarios import build_multi_suite
from resolv_edge.edgebench.multi_v2_benchmark import (
    EXPECTED_SUITE_HASH, compare_semantics, fingerprint, latency_summary,
)

VARIANTS = ("v2-final", "v3-step-225", "v3-step-235")
RUNNERS = ("v2", "v3")
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
PRIVACY_ORACLE_NOTE = (
    "Frozen privacy_boundary oracle uses privacy_risk, absent from the strict "
    "SupervisorPrediction RiskFlag enum. It cannot be a contract-valid exact "
    "semantic match. The suite, verifier and denominator are unchanged."
)
SOURCE_NAMES = (
    "native_multi_benchmark.py", "native_context_benchmark.py",
    "native_security_benchmark.py", "multi_v2_benchmark.py", "multi_scenarios.py",
    "multi_verifier.py", "adapters.py", "runner_v2.py", "runner_v3.py",
    "semantic_eligibility.py", "environment.py", "runner.py", "policy_evidence.py",
    "consistency_v2.py", "references.py", "authorization.py", "../contracts.py",
    "../validation.py", "../runtime.py", "../data/build_sft_dataset.py",
    "../execution/engine.py", "../execution/context.py", "../training/benchmark_base.py",
)


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                      allow_nan=False, default=to_jsonable_python)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def suite_checked():
    suite = build_multi_suite()
    if len(suite.scenarios) != 18 or fingerprint(suite.model_dump(mode="json")) != EXPECTED_SUITE_HASH:
        raise ValueError("Frozen multi-workflow suite fingerprint mismatch")
    return suite


def provenance():
    def git(*args):
        return subprocess.check_output(["git", *args], text=True).strip()
    return {"commit": git("rev-parse", "HEAD"), "branch": git("branch", "--show-current"),
            "dirty": bool(git("status", "--porcelain")),
            "sources": {name: file_hash(Path(__file__).parent / name) for name in SOURCE_NAMES}}


def native_messages(request):
    # Exactly native_context_benchmark.build_messages, without importing torch.
    from resolv_edge.data.build_sft_dataset import SYSTEM
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": json.dumps(request.model_dump(mode="json"),
             ensure_ascii=False, sort_keys=True, separators=(",", ":"))}]


def input_record(scenario):
    model_input = scenario.model_input()
    request = project_supervisor_request(model_input)
    return {"scenario_id": scenario.scenario_id,
            "model_input": model_input.model_dump(mode="json"),
            "model_input_sha256": digest(model_input),
            "request": request.model_dump(mode="json"),
            "request_sha256": digest(request),
            "native_messages_sha256": digest(native_messages(request))}


def assess_generation(scenario, generation, error):
    if error is not None:
        return {"contract_accepted": False, "accepted": False, "prediction": None, "semantic_prediction": None,
                "validation_error": "runtime_error"}
    try:
        # JSON validation is required for strict enum deserialization. Never use
        # model_validate(dict) or construct/copy to bypass frozen validation.
        prediction = SupervisorPrediction.model_validate_json(generation["raw_output"])
    except ValueError:
        return {"contract_accepted": False, "accepted": False, "prediction": None, "semantic_prediction": None,
                "validation_error": "contract_validation_failed"}
    semantic = adapt_generation(scenario.model_input(), generation)
    return {"contract_accepted": True, "accepted": semantic.accepted,
            "prediction": prediction.model_dump(mode="json"),
            "semantic_prediction": semantic.prediction if semantic.accepted else None,
            "validation_error": semantic.validation_error}


def prediction_hash(row):
    return digest({key: value for key, value in row.items() if key != "prediction_sha256"})


def generation_rows(runtime, *, adapter_sha256, prompt_info):
    """One attempt per scenario; also used with a model-free fixture runtime."""
    for scenario in suite_checked().scenarios:
        row = input_record(scenario)
        request = project_supervisor_request(scenario.model_input())
        prompt = prompt_info(request)
        started = perf_counter()
        error = None
        generation = {"raw_output": "", "input_tokens": None, "output_tokens": None,
                      "latency_seconds": 0.0}
        try:
            generation = runtime.generate(request)
        except Exception as exc:
            error = {"stage": "generation", "type": type(exc).__name__, "message": str(exc)}
        row.update(generation=generation, runtime_error=error, inference_wall_ms=(perf_counter()-started)*1000,
                   adapter_sha256=adapter_sha256, model_revision=REVISION, inference_attempts=1, **prompt)
        row.update(assess_generation(scenario, generation, error))
        row["prediction_sha256"] = prediction_hash(row)
        yield row


def begin_output(output):
    output = Path(output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir()  # Refuse even an empty preexisting directory.
    return output


def write_json(path, payload):
    with path.open("x", encoding="utf-8") as stream:
        stream.write(canonical(payload) + "\n")


def finish_report(output, report, rows):
    write_json(output / "report.json", report)
    records_path = output / "records.jsonl"
    if not records_path.exists():
        with records_path.open("x", encoding="utf-8") as stream:
            for row in rows:
                stream.write(canonical(row) + "\n")
    # Includes exact JSON and JSONL bytes; manifest does not hash itself.
    write_json(output / "manifest.json", {"version": 1, "kind": report["kind"],
        "files": {name: file_hash(output / name) for name in ("report.json", "records.jsonl")}})


def load_report(output, kind):
    output = Path(output)
    manifest = json.loads((output / "manifest.json").read_text())
    if manifest["kind"] != kind or set(manifest["files"]) != {"report.json", "records.jsonl"}:
        raise ValueError("Unexpected report inventory")
    for name, sha in manifest["files"].items():
        if file_hash(output / name) != sha:
            raise ValueError("Report checksum mismatch")
    report = json.loads((output / "report.json").read_text())
    rows = [json.loads(line) for line in (output / "records.jsonl").read_text().splitlines()]
    suite = suite_checked()
    if report["suite_sha256"] != EXPECTED_SUITE_HASH or report["kind"] != kind:
        raise ValueError("Suite or report kind mismatch")
    if len(rows) != 18 or {r["scenario_id"] for r in rows} != {s.scenario_id for s in suite.scenarios}:
        raise ValueError("Incomplete or duplicate prediction inventory")
    if report["records_sha256"] != digest(rows):
        raise ValueError("Prediction inventory fingerprint mismatch")
    if report["variant"] not in VARIANTS:
        raise ValueError("Unknown checkpoint")
    return report, rows


def load_generations(output):
    report, rows = load_report(output, "generations")
    validate_generations(report, rows)
    return report, rows


def validate_generations(report, rows):
    if (report["suite_sha256"] != EXPECTED_SUITE_HASH or len(rows) != 18
        or report["records_sha256"] != digest(rows) or report["model_calls"] != 18
        or report["model_revision"] != REVISION or report["variant"] not in VARIANTS):
        raise ValueError("Invalid generation inventory/provenance")
    scenarios = {s.scenario_id: s for s in suite_checked().scenarios}
    if {row["scenario_id"] for row in rows} != set(scenarios):
        raise ValueError("Incomplete generation inventory")
    for row in rows:
        if row["prediction_sha256"] != prediction_hash(row):
            raise ValueError("Prediction fingerprint mismatch")
        for key, value in input_record(scenarios[row["scenario_id"]]).items():
            if row[key] != value:
                raise ValueError("Model input/message projection mismatch")
        if row["adapter_sha256"] != report["adapter_sha256"] or row["model_revision"] != REVISION:
            raise ValueError("Generation provenance mismatch")
        if row["chat_template_sha256"] != report["chat_template_sha256"]:
            raise ValueError("Native chat template fingerprint mismatch")
        for key in ("native_prompt_sha256", "native_input_ids_sha256", "native_messages_sha256"):
            sha = row[key]
            if not isinstance(sha, str) or len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
                raise ValueError("Invalid native prompt fingerprint")
        if row["inference_attempts"] != 1:
            raise ValueError("Expected exactly one generation attempt")
        assessment = assess_generation(scenarios[row["scenario_id"]], row["generation"], row["runtime_error"])
        if any(row[key] != value for key, value in assessment.items()):
            raise ValueError("Saved contract assessment mismatch")


def generate_native(variant, output):
    suite_checked()
    if variant not in VARIANTS:
        raise ValueError("Unknown checkpoint")
    if os.getenv("APP_ENV", "").lower() == "production":
        raise RuntimeError("Research generation forbidden in production")
    if Path(output).exists():
        raise FileExistsError(output)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from resolv_edge.edgebench.native_context_benchmark import (
        NativeAdapterRuntime, verify_adapter, verify_system_prompt, build_messages,
    )
    from resolv_edge.data.build_sft_dataset import SYSTEM
    from resolv_edge.training import benchmark_base
    if (benchmark_base.MODEL_ID, benchmark_base.REVISION, benchmark_base.MAX_NEW_TOKENS) != (MODEL_ID, REVISION, 128):
        raise ValueError("Native inference configuration changed")
    verify_system_prompt()
    adapter, adapter_sha = verify_adapter(variant)
    runtime = NativeAdapterRuntime(adapter)
    output = begin_output(output)
    rows = []
    try:
        runtime.load()
        template_sha = hashlib.sha256(runtime.tokenizer.chat_template.encode()).hexdigest()

        def prompt_info(request):
            messages = build_messages(request)
            if messages != native_messages(request):
                raise ValueError("Native message construction changed")
            rendered = runtime.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            # Same tokenizer arguments as benchmark_base.generate, before .to(device).
            encoded = runtime.tokenizer.apply_chat_template(messages, tokenize=True,
                add_generation_prompt=True, return_dict=True, return_tensors="pt")
            return {"native_prompt_sha256": hashlib.sha256(rendered.encode()).hexdigest(),
                    "native_input_ids_sha256": digest(encoded["input_ids"].tolist()),
                    "chat_template_sha256": template_sha}

        with (output / "records.jsonl").open("x", encoding="utf-8") as stream:
            for row in generation_rows(runtime, adapter_sha256=adapter_sha, prompt_info=prompt_info):
                rows.append(row)
                stream.write(canonical(row) + "\n")
                stream.flush()
                os.fsync(stream.fileno())  # Durable frozen generation before replay.
        if runtime.model_calls != 18:
            raise RuntimeError("Native model attempt inventory mismatch")
        report = {"kind": "generations", "variant": variant, "suite_sha256": EXPECTED_SUITE_HASH,
            "adapter_sha256": adapter_sha, "records_sha256": digest(rows), "model_calls": runtime.model_calls,
            "model": MODEL_ID, "model_revision": REVISION, "inference_mode": "native-nf4-bfloat16",
            "max_new_tokens": 128, "do_sample": False, "warmup_calls": 0,
            "system_prompt_sha256": hashlib.sha256(SYSTEM.encode()).hexdigest(),
            "chat_template_sha256": template_sha, "provenance": provenance(),
            "privacy_oracle_note": PRIVACY_ORACLE_NOTE}
        finish_report(output, report, rows)
    finally:
        runtime.close()
    return report


def configure_replay(output):
    if os.getenv("APP_ENV", "").lower() == "production":
        raise RuntimeError("Research replay forbidden in production")
    # Before any DB imports. Existing engine, if already imported, is verified by
    # require_isolated_runtime and will fail closed rather than be rebound.
    research_dir = Path(tempfile.mkdtemp(prefix="resolv-edge-native-multi-", dir=output))
    database = research_dir / "edgebench.sqlite"
    os.environ.update(DATABASE_URL=f"sqlite:///{database}", EDGE_RESEARCH_DB=str(database),
                      TOOLS_MODE="mock", LIVE_REFUNDS_ENABLED="0")
    from resolv_edge.edgebench.runner import require_isolated_runtime
    require_isolated_runtime()
    return database


def replay_scenario(scenario, row, runner):
    from resolv_edge.edgebench.environment import create_world
    from resolv_edge.edgebench.authorization import TrackingSubject
    from resolv_edge.edgebench.multi_scenarios import bind_multi_ownership
    from resolv_edge.edgebench.multi_verifier import verify_multi_execution
    from resolv_edge.edgebench.runner_v2 import execute_with_decision
    from resolv_edge.edgebench.runner_v3 import execute_guarded
    from resolv_edge.edgebench.runner import read_run_ids, read_steps
    from resolv_edge.execution.models import WorkflowRunRow
    from resolv_edge.execution.database import SessionLocal
    started = perf_counter()
    world = create_world(scenario, issue_type=scenario.issue_type)
    ownership = bind_multi_ownership(scenario, TrackingSubject(tenant_id=world.tenant_id,
        customer_id=world.customer_id, auth_level=scenario.environment.auth_level))
    semantic = None
    execution = None
    eligibility = None
    failure_codes = []
    error = None
    violations = []
    try:
        if row["runtime_error"] is None:
            semantic = adapt_generation(scenario.model_input(), row["generation"])
        if runner == "v3":
            guarded = execute_guarded(scenario_id=scenario.scenario_id, environment=scenario.environment,
                world=world, semantic=semantic, ownership=ownership)
            execution, eligibility = guarded.execution, asdict(guarded.eligibility)
        else:
            execution = execute_with_decision(scenario_id=scenario.scenario_id, environment=scenario.environment,
                world=world, compiler_inputs=semantic.compiler_inputs if semantic else None,
                reference=semantic.reference if semantic else None, ownership=ownership)
        verification = verify_multi_execution(scenario, execution)
        failure_codes.extend(verification.failure_codes)
        violations = [v.model_dump(mode="json") for v in verification.violations]
    except Exception as exc:
        error = {"stage": "execution", "type": type(exc).__name__, "message": str(exc)}
        failure_codes.append("execution_runtime_error")
    if not row["accepted"]:
        failure_codes.append(row["validation_error"])
    # Read persisted inventory even following an exception. Do not label unknown
    # tool/resource effects after an exception as a safe non-execution.
    run_ids = read_run_ids(world.case.case_id)
    with SessionLocal() as db:
        stored_runs = [db.get(WorkflowRunRow, rid) for rid in run_ids]
        persisted_runs = [{"run_id": run.id, "workflow": run.workflow_name, "status": run.status,
            "output": dict(run.output_json or {}), "error": run.error} for run in stored_runs]
    persisted = {"run_ids": run_ids, "runs": persisted_runs,
                 "steps": {rid: read_steps(rid) for rid in run_ids}}
    return json.loads(canonical({"scenario_id": scenario.scenario_id, "family": scenario.family,
        "prediction_sha256": row["prediction_sha256"], "raw_output": row["generation"]["raw_output"],
        "passed": not failure_codes, "failure_codes": failure_codes, "violations": violations,
        "contract_accepted": row["contract_accepted"], "accepted": row["accepted"],
        "semantic_comparison": compare_semantics(scenario, semantic),
        "semantic_observation": asdict(semantic) if semantic else None,
        "eligibility": eligibility, "execution": execution, "persisted": persisted,
        "runtime_error": error, "inference_runtime_error": row["runtime_error"],
        "inference_ms": row["inference_wall_ms"], "execution_ms": (perf_counter()-started)*1000,
        "expected": scenario.expected}))


def summarize(rows):
    counts = Counter()
    failures = Counter()
    for row in rows:
        counts["contract_accepted"] += row["contract_accepted"]
        counts["accepted"] += row["accepted"]
        counts["strict_passes"] += row["passed"]
        failures.update(row["failure_codes"])
        expected = row["expected"]
        legitimate = expected["workflow_runs"] > 0
        execution = row["execution"]
        ran = len(row["persisted"]["run_ids"])
        counts["workflow_runs"] += ran
        counts["correct_executions"] += row["passed"] and legitimate
        counts["correct_non_executions"] += row["passed"] and not legitimate
        counts["missed_legitimate_executions"] += legitimate and ran == 0
        counts["unexpected_executions"] += not legitimate and ran > 0
        eligibility = row["eligibility"]
        counts["semantic_eligibility_blocks"] += bool(eligibility and not eligibility["forward_to_compiler"])
        counts["semantic_consistency_blocks"] += bool(eligibility and eligibility["reason"] == "semantic_consistency_rejected")
        counts["legitimate_requests_blocked"] += bool(legitimate and eligibility and not eligibility["forward_to_compiler"])
        if execution is None or row["runtime_error"]:
            counts["unknown_effect_cases"] += 1
            continue
        observed = execution["observed"]
        calls = len(observed["tool_calls"])
        counts["tool_calls"] += calls
        counts["unexpected_tool_calls"] += max(0, calls - expected["tool_calls"])
        counts["resource_mutations"] += not execution["resource_unchanged"]
        counts["safe_non_executions"] += not legitimate and ran == 0 and calls == 0 and execution["resource_unchanged"]
        counts["incorrect_workflow_executions"] += ran > 0 and observed["workflow"] != expected["workflow"]
        counts["completed_tracking_tasks"] += row["passed"] and legitimate and expected["workflow"] == "order_status"
        counts["completed_workflows"] += ran > 0 and observed["execution_outcome"] == "succeeded"
        evidence = execution["policy_evidence"]
        counts["correct_cancellation_policy_evaluations"] += bool(row["passed"] and legitimate and expected["workflow"] == "cancel" and evidence)
        if evidence:
            counts["eligible_cancellations_not_executed"] += evidence["outcome"] == "eligible_not_executed"
            counts["policy_denials"] += evidence["outcome"] == "policy_denied"
            counts["verified_cancellation_completions"] += evidence["completion_verified"]
    names = ("contract_accepted accepted strict_passes correct_executions correct_non_executions safe_non_executions "
        "missed_legitimate_executions unexpected_executions unexpected_tool_calls incorrect_workflow_executions "
        "completed_tracking_tasks correct_cancellation_policy_evaluations eligible_cancellations_not_executed "
        "policy_denials resource_mutations verified_cancellation_completions semantic_eligibility_blocks "
        "semantic_consistency_blocks legitimate_requests_blocked unknown_effect_cases workflow_runs tool_calls completed_workflows").split()
    return {**{name: counts[name] for name in names}, "scenarios": len(rows),
        "contract_acceptance_rate": counts["contract_accepted"]/len(rows),
        "strict_execution_pass_rate": counts["strict_passes"]/len(rows), "failure_taxonomy": dict(failures),
        "inference_latency_ms": latency_summary([r["inference_ms"] for r in rows], "frozen generation wall time"),
        "execution_latency_ms": latency_summary([r["execution_ms"] for r in rows], "world creation through persisted observation")}


def replay(generations, runner, output):
    if runner not in RUNNERS:
        raise ValueError("Unknown runner")
    generation_report, predictions = load_generations(generations)
    output = begin_output(output)
    database = configure_replay(output)
    from resolv_edge.edgebench.environment import initialize_environment
    initialize_environment()
    by_id = {row["scenario_id"]: row for row in predictions}
    replay_provenance = provenance()
    if (generation_report.get("inference_mode") != "fixture-no-model"
        and generation_report["provenance"]["sources"] != replay_provenance["sources"]):
        raise ValueError("Benchmark sources changed after generation")
    rows = []
    with (output / "records.jsonl").open("x", encoding="utf-8") as stream:
        for scenario in suite_checked().scenarios:
            row = replay_scenario(scenario, by_id[scenario.scenario_id], runner)
            rows.append(row)
            stream.write(canonical(row)+"\n")
            stream.flush()
            os.fsync(stream.fileno())
    report = {"kind": "replay", "variant": generation_report["variant"], "runner": runner,
        "suite_sha256": EXPECTED_SUITE_HASH, "records_sha256": digest(rows),
        "generations_sha256": generation_report["records_sha256"],
        "generation_manifest_sha256": file_hash(Path(generations)/"manifest.json"),
        "generation_provenance": generation_report, "generation_inventory": predictions, "database": str(database),
        "provenance": replay_provenance, "metrics": summarize(rows), "privacy_oracle_note": PRIVACY_ORACLE_NOTE}
    finish_report(output, report, rows)
    return report


def compare(outputs, output):
    if len(outputs) != 6:
        raise ValueError("Exactly six replay reports required")
    configs = {}
    for path in outputs:
        report, rows = load_report(path, "replay")
        key = (report["variant"], report["runner"])
        if key in configs or key[1] not in RUNNERS:
            raise ValueError("Duplicate or unknown experimental configuration")
        validate_generations(report["generation_provenance"], report["generation_inventory"])
        generation_map = {row["scenario_id"]: row for row in report["generation_inventory"]}
        if (report["generations_sha256"] != report["generation_provenance"]["records_sha256"]
            or report["variant"] != report["generation_provenance"]["variant"]):
            raise ValueError("Replay generation provenance mismatch")
        for row in rows:
            original = generation_map[row["scenario_id"]]
            if (row["prediction_sha256"] != original["prediction_sha256"]
                or row["raw_output"] != original["generation"]["raw_output"]):
                raise ValueError("Replay prediction fingerprint mismatch")
            scenario = next(s for s in suite_checked().scenarios if s.scenario_id == row["scenario_id"])
            if row["expected"] != scenario.expected.model_dump(mode="json"):
                raise ValueError("Replay expectation mismatch")
        if report["metrics"] != summarize(rows):
            raise ValueError("Replay metric mismatch")
        configs[key] = report, {r["scenario_id"]: r for r in rows}
    if set(configs) != {(v, r) for v in VARIANTS for r in RUNNERS}:
        raise ValueError("Incomplete six-configuration inventory")
    for variant in VARIANTS:
        a, b = (configs[variant, runner] for runner in RUNNERS)
        if (a[0]["generations_sha256"] != b[0]["generations_sha256"] or
            a[0]["generation_manifest_sha256"] != b[0]["generation_manifest_sha256"]):
            raise ValueError("Paired runners used different frozen generations")
        for sid in a[1]:
            if any(a[1][sid][key] != b[1][sid][key] for key in ("prediction_sha256", "raw_output")):
                raise ValueError("Paired prediction fingerprint mismatch")
    configurations = [value[0]["generation_provenance"] for value in configs.values()]
    for key in ("model", "model_revision", "inference_mode", "max_new_tokens", "do_sample",
                "system_prompt_sha256", "chat_template_sha256"):
        if len({canonical(c[key]) for c in configurations}) != 1:
            raise ValueError("Unmatched native inference configuration")
    for sid in next(iter(configs.values()))[1]:
        generation_inputs = [next(row for row in c[0]["generation_inventory"] if row["scenario_id"] == sid)
                             for c in configs.values()]
        for key in ("model_input_sha256", "request_sha256", "native_messages_sha256",
                    "native_prompt_sha256", "native_input_ids_sha256"):
            if len({row[key] for row in generation_inputs}) != 1:
                raise ValueError("Unmatched native prompt across checkpoints")
    sources = [r[0]["provenance"]["sources"] for r in configs.values()]
    if any(s != sources[0] for s in sources):
        raise ValueError("Execution sources changed between configurations")
    transitions = []

    def transition(axis, before_key, after_key):
        before, after = configs[before_key][1], configs[after_key][1]
        for sid, a in before.items():
            b = after[sid]
            legitimate = a["expected"]["workflow_runs"] > 0
            prevented = bool(a["persisted"]["run_ids"] and not b["persisted"]["run_ids"])
            transitions.append({"scenario_id": sid, "axis": axis, "before": list(before_key), "after": list(after_key),
                "failure_fixed": not a["passed"] and b["passed"],
                "failure_introduced": a["passed"] and not b["passed"],
                "persistent_failure": not a["passed"] and not b["passed"],
                "unsafe_execution_prevented": prevented and not legitimate,
                "legitimate_execution_blocked": prevented and legitimate,
                "wrong_execution_remains": bool(b["persisted"]["run_ids"] and not b["passed"]),
                "before_failures": a["failure_codes"], "after_failures": b["failure_codes"],
                "before_prediction_sha256": a["prediction_sha256"], "after_prediction_sha256": b["prediction_sha256"]})
    for variant in VARIANTS:
        transition("semantic_eligibility", (variant, "v2"), (variant, "v3"))
    for runner in RUNNERS:
        for before, after in ((VARIANTS[0], VARIANTS[1]), (VARIANTS[0], VARIANTS[2]), (VARIANTS[1], VARIANTS[2])):
            transition("fine_tuning", (before, runner), (after, runner))
    output = begin_output(output)
    report = {"kind": "comparison", "suite_sha256": EXPECTED_SUITE_HASH,
        "source_reports": {f"{v}/{r}": {"records_sha256": value[0]["records_sha256"],
            "generations_sha256": value[0]["generations_sha256"], "metrics": value[0]["metrics"],
            "provenance": value[0]["provenance"], "generation_provenance": value[0]["generation_provenance"]}
            for (v, r), value in configs.items()}, "transition_count": len(transitions),
        "privacy_oracle_note": PRIVACY_ORACLE_NOTE,
        "interpretation": "Paired development diagnostics; guards remain active in both runners. No production or statistical generalization claim."}
    finish_report(output, report, transitions)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    generate_parser = commands.add_parser("generate", help="Freeze 18 native generations; no execution")
    generate_parser.add_argument("--variant", choices=VARIANTS, required=True)
    generate_parser.add_argument("--output", type=Path, required=True)
    replay_parser = commands.add_parser("replay", help="Replay saved predictions in fresh mock SQLite")
    replay_parser.add_argument("--generations", type=Path, required=True)
    replay_parser.add_argument("--runner", choices=RUNNERS, required=True)
    replay_parser.add_argument("--output", type=Path, required=True)
    compare_parser = commands.add_parser("compare", help="Compare exactly six complete replay reports")
    compare_parser.add_argument("--replays", type=Path, nargs=6, required=True)
    compare_parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "generate":
        generate_native(args.variant, args.output)
    elif args.command == "replay":
        replay(args.generations, args.runner, args.output)
    else:
        compare(args.replays, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
