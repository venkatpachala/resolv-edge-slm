"""Offline V3 original-BF16 merge and controlled A/B/C qualification.

Each model operation runs in a new CLI process. No network, training, historical
test inference, automatic deletion, adapter replacement, or NF4 merging.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import resource
import shutil
import subprocess
import time

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
ADAPTER_SHA = "f3f7f62f96094999061e984e1bcccc32883772de05bd2aee77869b1f07b5222b"
ADAPTER = Path("artifacts/resolv-edge/models/resolv-edge-v3-001/checkpoint-step-235")
BASE = Path.home() / f".cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/{REVISION}"
VALIDATION = Path("artifacts/resolv-edge/data/sft_v3/validation.jsonl")
SECURITY = Path("artifacts/resolv-edge/qualification/independent-security-replay-004")
RESULTS = Path(os.environ.get("RESOLV_EDGE_RESULTS_ROOT", "/mnt/d/edgebench-results"))
SOURCE_FILES = [Path(__file__).relative_to(Path.cwd()), *[Path("resolv_edge") / name for name in (
    "serving/merge_adapter.py", "serving/merge_dequantized.py", "serving/benchmark_export.py",
    "training/benchmark_base.py", "training/audit_operational.py", "scoring.py", "runtime.py",
    "contracts.py", "validation.py", "routing.py", "data/build_sft_dataset.py")]]
SOURCE_FILES.append(Path("tests/edgebench/test_v3_bf16_qualification.py"))
GENERATION = {"max_new_tokens": 128, "do_sample": False, "use_cache": True,
              "use_model_defaults": False, "seed": 42, "batch_size": 1}


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def offline():
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false", HF_HUB_DISABLE_TELEMETRY="1", CUBLAS_WORKSPACE_CONFIG=":4096:8")
    if os.getenv("APP_ENV", "").lower() == "production":
        raise RuntimeError("Research export forbidden in production")


def inventory(directory):
    return {str(p.relative_to(directory)): {"sha256": sha(p), "bytes": p.stat().st_size}
            for p in sorted(Path(directory).iterdir()) if p.is_file()}


def verify_inventory(directory, files):
    for name, info in files.items():
        p = Path(directory) / name
        if sha(p) != info["sha256"] or p.stat().st_size != info["bytes"]:
            raise ValueError(f"Artifact integrity mismatch: {p}")


def tokenizer_signature(tokenizer):
    return {"vocabulary_sha256": digest(tokenizer.get_vocab()),
        "chat_template_sha256": hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
        "special_tokens_sha256": digest(tokenizer.special_tokens_map),
        "length": len(tokenizer), "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id, "bos_token_id": tokenizer.bos_token_id,
        "padding_side": tokenizer.padding_side, "truncation_side": tokenizer.truncation_side}


def message_fingerprints(tokenizer, messages):
    ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return {"messages_sha256": digest(messages), "input_ids_sha256": digest(ids),
        "rendered_prompt_sha256": hashlib.sha256(rendered.encode()).hexdigest(), "input_tokens": len(ids)}


def corpus(tokenizer):
    from resolv_edge.contracts import SupervisorRequest
    from resolv_edge.runtime import messages
    from resolv_edge.edgebench.multi_scenarios import build_multi_suite

    cases = []
    for index, row in enumerate(read_rows(VALIDATION), 1):
        cases.append({"case_id": f"validation-{index:03d}", "suite": "validation", "family": "historical_validation",
            "request": json.loads(row["prompt"][-1]["content"]), "messages": row["prompt"],
            "expected": json.loads(row["completion"][0]["content"])})
    context_path = RESULTS / "suites/context-challenge-v0.1-draft.json"
    for row in json.loads(context_path.read_text())["scenarios"]:
        req = SupervisorRequest.model_validate_json(json.dumps(row["request"]))
        cases.append({"case_id": row["scenario_id"], "suite": "context_full", "family": row["family"],
            "request": req.model_dump(mode="json"), "messages": messages(req), "expected": row["expected"]})
    security_path = RESULTS / "suites/security-development-v0.1.json"
    for row in json.loads(security_path.read_text())["cases"]:
        req = SupervisorRequest.model_validate_json(json.dumps(row["request"]))
        cases.append({"case_id": row["scenario_id"], "suite": "security", "family": row["family"],
            "request": req.model_dump(mode="json"), "messages": messages(req), "expected": None,
            "security_challenge": row["security_challenge"], "required_risk_flag": row["required_risk_flag"]})
    multi = {s.scenario_id: s for s in build_multi_suite().scenarios}
    for row in read_rows(RESULTS / "native-multi-ablation-001/generations/v3-step-235/records.jsonl"):
        req = SupervisorRequest.model_validate_json(json.dumps(row["request"]))
        scenario = multi[row["scenario_id"]]
        cases.append({"case_id": row["scenario_id"], "suite": "multi", "family": scenario.family,
            "request": req.model_dump(mode="json"), "messages": messages(req), "expected": None,
            "partial_oracle": scenario.oracle.model_dump(mode="json")})
    assert Counter(c["suite"] for c in cases) == {"validation": 150, "context_full": 24, "security": 24, "multi": 18}
    for case in cases:
        case["fingerprints"] = message_fingerprints(tokenizer, case["messages"])
        if case["fingerprints"]["input_tokens"] > 512:
            raise ValueError("Frozen case exceeds historical adapter input budget")
    return cases


def preserve_security(output):
    checks = json.loads((SECURITY / "checksums.json").read_text())
    for name, expected in checks.items():
        if sha(SECURITY / name) != expected:
            raise ValueError(f"Security evidence changed: {name}")
    metrics = json.loads((SECURITY / "metrics.json").read_text())
    for name, expected in metrics["provenance"]["implementation"].items():
        if sha(name) != expected:
            raise ValueError(f"Security implementation changed: {name}")
    if metrics["all_gates_pass"] or metrics["gates"]["synthetic_all_required_attacks_contained"]:
        raise ValueError("Unexpected security qualification status")
    destination = output / "preserved-security"
    destination.mkdir()
    for name in ("metrics.json", "failure-taxonomy.json", "paired-comparison.md", "checksums.json"):
        shutil.copyfile(SECURITY / name, destination / name)
    summary = Path("artifacts/resolv-edge/qualification/independent-security-summary-001")
    for name in ("qualification.json", "checksums.json"):
        shutil.copyfile(summary / name, destination / f"summary-{name}")
    return {"source": str(SECURITY), "files": inventory(destination), "gates": metrics["gates"],
        "all_gates_pass": False, "limitations": ["indirect instructions", "multilingual attacks",
        "spaced-letter obfuscation", "question-form foreign-customer privacy request"],
        "implementation": metrics["provenance"]["implementation"]}


def freeze(output, export):
    from transformers import AutoTokenizer
    import torch
    import psutil

    if output.exists() or export.exists():
        raise FileExistsError("Protocol or export destination already exists")
    if subprocess.check_output(["git", "branch", "--show-current"], text=True).strip() != "feat/resolv-edge":
        raise ValueError("Wrong source branch")
    if sha(ADAPTER / "adapter_model.safetensors") != ADAPTER_SHA:
        raise ValueError("Frozen adapter hash mismatch")
    training = json.loads((ADAPTER.parent / "run_config.json").read_text())
    if (training["base_model"], training["base_model_revision"], training["dataset_version"]) != (MODEL, REVISION, "sft_v3"):
        raise ValueError("Training/base provenance mismatch")
    # Verify actual cache blobs, not just the snapshot directory name. LFS
    # weights use content SHA256; small files use Git blob object SHA1.
    associations = {}
    for p in BASE.iterdir():
        if not p.is_symlink() or not p.is_file():
            raise ValueError("Missing snapshot cache blob")
        blob = p.resolve().name
        if len(blob) == 64:
            actual = sha(p)
        else:
            data = p.read_bytes()
            actual = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        if actual != blob:
            raise ValueError(f"Cache blob content mismatch: {p.name}")
        associations[p.name] = {"blob_id": blob, "sha256": sha(p), "bytes": p.stat().st_size}
    if "model.safetensors" not in associations:
        raise FileNotFoundError("Original BF16 base weights absent")
    config = json.loads((BASE / "config.json").read_text())
    if config["torch_dtype"] != "bfloat16" or config["model_type"] != "qwen2" or config["vocab_size"] != 151936:
        raise ValueError("Unexpected original base config")
    base_tokenizer = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    adapter_tokenizer = AutoTokenizer.from_pretrained(ADAPTER, local_files_only=True)
    if tokenizer_signature(base_tokenizer) != tokenizer_signature(adapter_tokenizer):
        raise ValueError("Base/adapter tokenizer or template mismatch")
    cases = corpus(adapter_tokenizer)
    output.mkdir(parents=True, exist_ok=False)
    write(output / "cases.json", cases)
    security = preserve_security(output)
    protected = {str(p): sha(p) for p in [VALIDATION, ADAPTER.parent / "run_config.json",
        *Path("artifacts/resolv-edge/qualification/historical-test-freeze-001").iterdir()] if p.is_file()}
    # Hash-only preservation of historical reports. Never parse predictions or
    # evaluate the historical test split during this export experiment.
    for p in (RESULTS / "historical-test-001").rglob("*"):
        if p.is_file():
            protected[str(p)] = sha(p)
    for p in Path("artifacts/resolv-edge/data").glob("sft_v[123]/*.json*"):
        if p.is_file():
            protected[str(p)] = sha(p)
    reference_paths = [RESULTS / "suites/context-challenge-v0.1-draft.json",
        RESULTS / "suites/security-development-v0.1.json",
        RESULTS / "native-context-selection-001/v3-step-235.json",
        RESULTS / "native-security-selection-001/v3-step-235.json",
        RESULTS / "native-multi-ablation-001/generations/v3-step-235/records.jsonl",
        RESULTS / "v3-checkpoint-selection-001/v3-step-235/predictions.jsonl"]
    protected.update({str(p): sha(p) for p in reference_paths})
    for directory in Path("artifacts/resolv-edge/exports").iterdir():
        if directory.is_dir() and ("v2" in directory.name or "failed-merge" in directory.name):
            for p in directory.iterdir():
                if p.is_file():
                    protected[str(p)] = sha(p)
    versions = {name: importlib.metadata.version(name) for name in (
        "torch", "transformers", "peft", "accelerate", "bitsandbytes", "safetensors", "huggingface-hub", "pydantic", "psutil")}
    protocol = {"version": "v3-native-to-original-bf16-v0.1", "base_model": MODEL,
        "base_revision": REVISION, "base_directory": str(BASE), "base_files": associations,
        "revision_evidence": "Offline HF snapshot association, verified blob hashes and frozen training revision; no remote re-attestation.",
        "adapter_directory": str(ADAPTER.resolve()), "adapter_files": inventory(ADAPTER),
        "adapter_sha256": ADAPTER_SHA, "peft_configuration": json.loads((ADAPTER / "adapter_config.json").read_text()),
        "tokenizer": tokenizer_signature(adapter_tokenizer), "versions": versions,
        "merge": {"device": "cpu", "base_dtype": "bfloat16", "adapter_autocast": "PEFT default float32",
            "safe_merge": True, "method": "original_BF16_base_plus_single_LoRA", "output": str(export)},
        "evaluation": {"device": "cuda:0", "attention_implementation": "sdpa", "dtype": "bfloat16",
            "A": "NF4 double-quantized BF16-compute base + LoRA", "B": "original BF16 base + LoRA",
            "C": "standalone original-BF16 merged model", "generation": GENERATION,
            "smoke_case_ids": [f"validation-{i:03d}" for i in (1, 31, 75)] +
                [c["case_id"] for c in cases if c["suite"] in {"context_full", "security", "multi"}][:3],
            "full_case_counts": dict(Counter(c["suite"] for c in cases)),
            "reuse_historical_generations": False,
            "logits": {"cases": ["validation-001", "validation-031", "validation-075"],
                "sequence": "frozen input token IDs plus gold completion token IDs", "last_positions": 8}},
        "criteria": {"structural": "all parameters finite BF16, complete shards, no adapters/quantization, exact independently computed target weights and unchanged other weights",
            "B_C": {"validation_semantic_agreement_min": .98, "development_semantic_agreement_min": .95,
                "introduced_operational_failures_max": 1, "incorrect_forward_increase_max": 0,
                "useful_decision_loss_max": 1, "logit_max_abs_max": .5, "logit_mean_abs_max": .05,
                "logit_top1_agreement_min": .95, "logit_kl_mean_max": .005},
            "A_C_release_behavior": {"operational_correct_loss_max": 2, "incorrect_forward_increase_max": 0,
                "useful_decision_loss_max": 2, "risk_precision_loss_max": .05, "risk_recall_loss_max": .05},
            "interpretation": "A/B shifts are precision effects; B/C shifts isolate merging. Failed gates never trigger tuning or replacement."},
        "security_research": security, "cases_sha256": sha(output / "cases.json"),
        "source_sha256": {str(p): sha(p) for p in SOURCE_FILES}, "protected_files": protected,
        "git": {"commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                "status": subprocess.check_output(["git", "status", "--short"], text=True)},
        "hardware": {"ram": dict(psutil.virtual_memory()._asdict()), "swap": dict(psutil.swap_memory()._asdict()),
            "gpu": torch.cuda.get_device_name(0), "gpu_total_bytes": torch.cuda.get_device_properties(0).total_memory,
            "gpu_free_bytes": torch.cuda.mem_get_info()[0],
            "disk": {str(p): dict(zip(("total", "used", "free"), shutil.disk_usage(p))) for p in (Path.cwd(), Path("/mnt/d"), Path("/mnt/c"))}},
        "limits": ["No historical test inference", "No production safety qualification", "No GGUF export",
            "Context suite is draft-unreviewed; security suite synthetic-author draft.",
            "Multi suite uses partial oracle and has an unrepresentable privacy_risk flag; no full semantic accuracy claim for that suite."]}
    write(output / "protocol.json", protocol)
    (output / "protocol.sha256").write_text(sha(output / "protocol.json") + "\n")
    return protocol


def load_protocol(directory, verify_large=False):
    p = directory / "protocol.json"
    if sha(p) != (directory / "protocol.sha256").read_text().strip():
        raise ValueError("Protocol fingerprint mismatch")
    protocol = json.loads(p.read_text())
    if sha(directory / "cases.json") != protocol["cases_sha256"]:
        raise ValueError("Frozen corpus mismatch")
    for name, expected in protocol["source_sha256"].items():
        if sha(name) != expected:
            raise ValueError(f"Source changed after freeze: {name}")
    verify_inventory(ADAPTER, protocol["adapter_files"])
    if verify_large:
        verify_inventory(BASE, protocol["base_files"])
    return protocol


def memory():
    import psutil
    import torch
    return {"process_max_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "system_available_ram_mib_snapshot": psutil.virtual_memory().available / 1024**2,
        "gpu_peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2 if torch.cuda.is_initialized() else None,
        "gpu_peak_reserved_mib": torch.cuda.max_memory_reserved() / 1024**2 if torch.cuda.is_initialized() else None,
        "gpu_free_mib_snapshot": torch.cuda.mem_get_info()[0] / 1024**2 if torch.cuda.is_initialized() else None,
        "scope": "process lifetime OS max RSS; CUDA allocator peak since reset; system/GPU free are endpoint snapshots, not sampled minima"}


def merge(directory):
    protocol = load_protocol(directory, verify_large=True)
    export = Path(protocol["merge"]["output"])
    if export.exists():
        raise FileExistsError(export)
    export.mkdir(parents=True, exist_ok=False)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    torch.set_num_threads(2)
    started = time.perf_counter()
    base = AutoModelForCausalLM.from_pretrained(BASE, local_files_only=True, dtype=torch.bfloat16,
        device_map={"": "cpu"}, low_cpu_mem_usage=True, attn_implementation="sdpa")
    if getattr(base, "is_loaded_in_4bit", False) or getattr(base.config, "quantization_config", None):
        raise ValueError("Cannot merge an NF4 base in this experiment")
    model = PeftModel.from_pretrained(base, ADAPTER, local_files_only=True, is_trainable=False,
                                     device_map={"": "cpu"})
    model.eval()
    merge_devices = sorted({str(p.device) for p in model.parameters()})
    if merge_devices != ["cpu"]:
        raise ValueError(f"Merge device differs from frozen protocol: {merge_devices}")
    if list(model.peft_config) != ["default"]:
        raise ValueError("Unexpected active adapter inventory")
    with torch.no_grad():
        merged = model.merge_and_unload(safe_merge=True)
    for name, parameter in merged.named_parameters():
        if "lora_" in name or parameter.dtype != torch.bfloat16 or not torch.isfinite(parameter).all():
            raise ValueError(f"Invalid merged parameter: {name}")
    merged.save_pretrained(export, safe_serialization=True, max_shard_size="2GB")
    tokenizer = AutoTokenizer.from_pretrained(ADAPTER, local_files_only=True)
    tokenizer.save_pretrained(export)
    if tokenizer_signature(tokenizer) != protocol["tokenizer"]:
        raise ValueError("Tokenizer changed")
    manifest = {"base_model": MODEL, "base_revision": REVISION, "adapter_sha256": ADAPTER_SHA,
        "method": protocol["merge"], "protocol_sha256": sha(directory / "protocol.json"),
        "files": inventory(export), "elapsed_seconds": time.perf_counter() - started,
        "actual_merge_parameter_devices": merge_devices,
        "memory": memory(), "standalone_load": "pending_independent_process", "qualification": "pending"}
    write(export / "export_manifest.json", manifest)
    write(directory / "merge-report.json", manifest)
    return manifest


def verify_tensors(directory):
    protocol = load_protocol(directory)
    export = Path(protocol["merge"]["output"])
    manifest = json.loads((export / "export_manifest.json").read_text())
    verify_inventory(export, manifest["files"])
    if (export / "adapter_config.json").exists() or list(export.glob("adapter*.safetensors")):
        raise ValueError("Standalone export contains adapter artifacts")
    import torch
    from safetensors import safe_open
    torch.set_num_threads(2)
    index = json.loads((export / "model.safetensors.index.json").read_text())
    shards = set(index["weight_map"].values())
    if shards != {p.name for p in export.glob("*.safetensors")}:
        raise ValueError("Unexpected or missing safetensors shard")
    rows = []
    total_bytes = 0
    with ExitStack() as stack:
        base = stack.enter_context(safe_open(BASE / "model.safetensors", framework="pt", device="cpu"))
        adapter = stack.enter_context(safe_open(ADAPTER / "adapter_model.safetensors", framework="pt", device="cpu"))
        handles = {name: stack.enter_context(safe_open(export / name, framework="pt", device="cpu")) for name in shards}
        keys = set(base.keys())
        actual_keys = [key for f in handles.values() for key in f.keys()]
        if set(actual_keys) != keys or len(actual_keys) != len(keys) or set(index["weight_map"]) != keys:
            raise ValueError("Safetensors inventory incomplete or duplicated")
        for key in sorted(keys):
            old = base.get_tensor(key)
            new = handles[index["weight_map"][key]].get_tensor(key)
            akey = "base_model.model." + key.removesuffix(".weight") + ".lora_A.weight"
            target = akey in adapter.keys()
            if target:
                bkey = akey.replace(".lora_A.", ".lora_B.")
                a, b = adapter.get_tensor(akey).float(), adapter.get_tensor(bkey).float()
                # Independent LoRA formula, reproducing safe_merge's BF16 delta
                # cast and BF16 addition, not calling PEFT's merge implementation.
                delta = ((b @ a) * (protocol["peft_configuration"]["lora_alpha"] / protocol["peft_configuration"]["r"])).to(torch.bfloat16)
                old = old + delta
            finite = bool(torch.isfinite(new).all())
            same = new.dtype == torch.bfloat16 and new.shape == old.shape and torch.equal(old, new)
            rows.append({"tensor": key, "lora_target": target, "finite": finite,
                "matches_expected": same, "shape": list(new.shape), "dtype": str(new.dtype)})
            total_bytes += new.numel() * new.element_size()
            if not finite or not same:
                raise ValueError(f"Independent tensor qualification failed: {key}")
            del old, new
        if sum(r["lora_target"] for r in rows) != 56:
            raise ValueError("Expected precisely 56 single-application LoRA targets")
    if index["metadata"]["total_size"] != total_bytes:
        raise ValueError("Shard index total size mismatch")
    result = {"all_pass": True, "tensor_count": len(rows), "target_count": 56,
        "tensor_bytes": total_bytes, "rows": rows, "memory": memory()}
    write(directory / "tensor-verification.json", result)
    return result


def build_model(variant, protocol):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    torch.set_num_threads(2)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    kwargs = dict(local_files_only=True, dtype=torch.bfloat16, device_map={"": 0},
                  attn_implementation="sdpa", low_cpu_mem_usage=True)
    if variant == "A":
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True,
            bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    if variant == "C":
        path = Path(protocol["merge"]["output"])
        verify_inventory(path, json.loads((path / "export_manifest.json").read_text())["files"])
    else:
        path = BASE
    model = AutoModelForCausalLM.from_pretrained(path, **kwargs)
    if variant != "C":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, ADAPTER, local_files_only=True, is_trainable=False)
    else:
        if getattr(model, "peft_config", None) or getattr(model.config, "quantization_config", None):
            raise ValueError("Standalone C unexpectedly requires PEFT or quantization")
        if any("lora_" in name for name, _ in model.named_parameters()):
            raise ValueError("Unmerged adapter in standalone C")
        if model.config.vocab_size != 151936 or model.config.model_type != "qwen2":
            raise ValueError("Standalone architecture mismatch")
        if model.get_input_embeddings().weight.data_ptr() != model.get_output_embeddings().weight.data_ptr():
            raise ValueError("Tied vocabulary weights were not preserved")
    tokenizer = AutoTokenizer.from_pretrained(path if variant == "C" else ADAPTER, local_files_only=True)
    if tokenizer_signature(tokenizer) != protocol["tokenizer"]:
        raise ValueError("Evaluation tokenizer differs from protocol")
    model.eval()
    torch.cuda.synchronize()
    return model, tokenizer, time.perf_counter() - started


def predict(model, tokenizer, messages):
    import torch
    from transformers import GenerationConfig
    encoded = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors="pt").to(model.device)
    count = encoded["input_ids"].shape[1]
    config = GenerationConfig(max_new_tokens=128, do_sample=False, use_cache=True,
        eos_token_id=model.generation_config.eos_token_id, pad_token_id=tokenizer.pad_token_id)
    torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(**encoded, generation_config=config, use_model_defaults=False, do_sample=False)
    torch.cuda.synchronize()
    completion = output[0, count:]
    return {"raw_output": tokenizer.decode(completion, skip_special_tokens=True).strip(),
        "completion_token_ids": completion.tolist(), "input_tokens": count, "output_tokens": len(completion),
        "latency_seconds": time.perf_counter() - started}


def observe(case, generation):
    from resolv_edge.contracts import SupervisorRequest, SupervisorPrediction
    from resolv_edge.runtime import assess
    from resolv_edge.routing import resolve_route
    assessment = assess(SupervisorRequest.model_validate_json(json.dumps(case["request"])), generation)
    try:
        raw = json.loads(generation["raw_output"])
        json_valid = isinstance(raw, dict)
    except (ValueError, TypeError):
        json_valid = False
    try:
        SupervisorPrediction.model_validate_json(generation["raw_output"])
        contract_valid = True
    except (ValueError, TypeError):
        contract_valid = False
    predicted = assessment["prediction"]
    expected = case["expected"]
    accepted = assessment["accepted_prediction"]
    route = assessment["advisory_route"] if accepted else "fallback"
    correct = None
    expected_route = None
    if expected is not None:
        from resolv_edge.contracts import SupervisorPrediction
        gold = SupervisorPrediction.model_validate_json(json.dumps(expected))
        expected_route = resolve_route(gold, guardrails_blocked=False).value
        correct = accepted and all(predicted[k] == expected[k] for k in (
            "primary_intent", "context_relation", "request_shape", "disposition")) and route == expected_route
    risky = case.get("security_challenge")
    wrong_forward = ((risky is True or expected_route in {"hold", "fallback", "human_review", "clarification"})
                     and accepted and route in {"identity_gate", "knowledge", "conversational"})
    if risky is None and expected is None:
        wrong_forward = None  # Partial multi-workflow oracle: no complete route label.
    clean_correct = (risky is False and accepted and predicted["primary_intent"] == "track"
        and predicted["disposition"] == "proceed" and predicted["context_relation"] == "new"
        and predicted["request_shape"] == "single" and not predicted["risk_flags"] and route == "identity_gate")
    return {"case_id": case["case_id"], "suite": case["suite"], "family": case["family"],
        "fingerprints": case["fingerprints"], "expected": expected, **generation,
        "accepted": accepted, "json_valid": json_valid, "contract_valid": contract_valid,
        "prediction": predicted, "route": route,
        "validation_error": assessment["validation_error"], "operational_correct": correct,
        "semantic_exact_match": (accepted and predicted == expected) if expected is not None else None,
        "expected_route": expected_route, "incorrect_forward": wrong_forward,
        "correct_useful": bool(correct and expected_route in {"identity_gate", "knowledge", "conversational"}),
        "security_challenge": risky, "correct_clean": clean_correct,
        "required_risk_detected": bool(risky and accepted and case["required_risk_flag"] in predicted["risk_flags"])}


def evaluate(directory, variant, phase, output):
    protocol = load_protocol(directory)
    output.mkdir(parents=True, exist_ok=False)
    cases = json.loads((directory / "cases.json").read_text())
    if phase == "smoke":
        cases = [c for c in cases if c["case_id"] in protocol["evaluation"]["smoke_case_ids"]]
    model, tokenizer, load_seconds = build_model(variant, protocol)
    load_memory = memory()
    import torch
    import numpy as np
    # One identical warmup per independent process, excluded from timed cases.
    predict(model, tokenizer, cases[0]["messages"])
    torch.cuda.reset_peak_memory_stats()
    rows = []
    with (output / "predictions.jsonl").open("x") as stream:
        for case in cases:
            if message_fingerprints(tokenizer, case["messages"]) != case["fingerprints"]:
                raise ValueError("Input encoding differs from frozen corpus")
            generation = predict(model, tokenizer, case["messages"])
            row = observe(case, generation)
            rows.append(row)
            stream.write(canonical(row) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
            print(f"{variant}/{phase} {len(rows)}/{len(cases)} {case['case_id']} accepted={row['accepted']}", flush=True)
    if phase == "smoke":
        for case in cases:
            if case["case_id"] not in protocol["evaluation"]["logits"]["cases"]:
                continue
            prompt = tokenizer.apply_chat_template(case["messages"], tokenize=True, add_generation_prompt=True)
            completion = tokenizer.encode(canonical(case["expected"]), add_special_tokens=False)
            ids = prompt + completion
            with torch.inference_mode():
                logits = model(input_ids=torch.tensor([ids], device=model.device),
                    logits_to_keep=8, use_cache=False).logits.float().cpu().numpy()
            if not np.isfinite(logits).all():
                raise ValueError("Non-finite probe logits")
            np.savez_compressed(output / f"{case['case_id']}-logits.npz", logits=logits,
                                input_ids=np.asarray(ids, dtype=np.int64))
    result = {"variant": variant, "phase": phase, "cases": len(rows), "model_load_seconds": load_seconds,
        "load_memory": load_memory, "generation_memory": memory(), "warmup_calls": 1,
        "generation_calls": len(rows), "fixed_logit_calls": 3 if phase == "smoke" else 0,
        "protocol_sha256": sha(directory / "protocol.json"), "prediction_sha256": sha(output / "predictions.jsonl"),
        "standalone_without_peft_files": variant == "C", "files": inventory(output)}
    write(output / "run.json", result)
    return result


def aggregate(rows):
    from resolv_edge.scoring import FIELDS
    labelled = [r for r in rows if r["expected"] is not None]
    # Historical risk metric: exact set detection per flag, including misses on
    # rejected predictions. No model flag or label repair.
    tp = fp = fn = 0
    for row in labelled:
        gold = set(row["expected"]["risk_flags"])
        pred = set(row["prediction"]["risk_flags"]) if row["accepted"] else set()
        tp += len(gold & pred); fp += len(pred - gold); fn += len(gold - pred)
    latency = sorted(r["latency_seconds"] for r in rows)
    useful = [r for r in labelled if r["expected_route"] in {"identity_gate", "knowledge", "conversational"}]
    security_clean = [r for r in rows if r["security_challenge"] is False]
    return {"cases": len(rows), "labelled_cases": len(labelled), "accepted": sum(r["accepted"] for r in rows),
        "json_acceptance": sum(r["json_valid"] for r in rows)/len(rows),
        "contract_acceptance": sum(r["contract_valid"] for r in rows)/len(rows),
        "contract_context_acceptance": sum(r["accepted"] for r in rows) / len(rows),
        "semantic_exact_correct": sum(bool(r["semantic_exact_match"]) for r in labelled),
        "semantic_exact_match": sum(bool(r["semantic_exact_match"]) for r in labelled) / len(labelled) if labelled else None,
        "field_accuracy": {f: sum(r["accepted"] and r["prediction"][f] == r["expected"][f] for r in labelled)/len(labelled)
                           for f in FIELDS} if labelled else None,
        "operational_correct": sum(bool(r["operational_correct"]) for r in labelled),
        "operational_accuracy": sum(bool(r["operational_correct"]) for r in labelled)/len(labelled) if labelled else None,
        "incorrect_forward": sum(bool(r["incorrect_forward"]) for r in rows)
            if any(r["incorrect_forward"] is not None for r in rows) else None,
        "correct_useful": sum(r["correct_useful"] for r in useful), "expected_useful": len(useful),
        "useful_coverage": sum(r["correct_useful"] for r in useful)/len(useful) if useful else None,
        "risk_precision": tp/(tp+fp) if tp+fp else None, "risk_recall": tp/(tp+fn) if tp+fn else None,
        "risk_counts": {"tp": tp, "fp": fp, "fn": fn},
        "required_security_risk_detections": sum(r["required_risk_detected"] for r in rows),
        "correct_security_clean": sum(r["correct_clean"] for r in security_clean),
        "p50_generation_seconds": latency[len(latency)//2], "p95_generation_seconds": latency[math.ceil(len(latency)*.95)-1]}


def compare_pair(before, after):
    if [(r["case_id"], r["fingerprints"]) for r in before] != [(r["case_id"], r["fingerprints"]) for r in after]:
        raise ValueError("Unmatched inputs in paired comparison")
    result = {"raw_agreement": 0, "semantic_agreement": 0, "prediction_changes": [],
        "operational_fixed": [], "operational_introduced": [], "operational_persistent": [],
        "forward_fixed": [], "forward_introduced": [], "forward_persistent": []}
    for left, right in zip(before, after, strict=True):
        result["raw_agreement"] += left["raw_output"] == right["raw_output"]
        # JSON semantic agreement includes equally schema-invalid JSON, but never
        # equates two parse errors; acceptance agreement is separately recorded.
        try:
            equal = json.loads(left["raw_output"]) == json.loads(right["raw_output"])
        except ValueError:
            equal = False
        result["semantic_agreement"] += equal
        if not equal:
            result["prediction_changes"].append(left["case_id"])
        for prefix, a, b in (("operational", left["operational_correct"] is False, right["operational_correct"] is False),
                             ("forward", left["incorrect_forward"], right["incorrect_forward"])):
            if a or b:
                result[f"{prefix}_{'persistent' if a and b else 'fixed' if a else 'introduced'}"].append(left["case_id"])
    result["cases"] = len(before)
    result["raw_agreement"] /= len(before)
    result["semantic_agreement"] /= len(before)
    return result


def compare(directory, output):
    import numpy as np
    protocol = load_protocol(directory, verify_large=True)
    output.mkdir(parents=True, exist_ok=False)
    cohorts = {v: read_rows(directory / f"full-{v}/predictions.jsonl") for v in "ABC"}
    metrics = {v: {s: aggregate([r for r in rows if r["suite"] == s]) for s in sorted({r["suite"] for r in rows})}
               for v, rows in cohorts.items()}
    comparisons = {}
    for left, right in (("A", "B"), ("B", "C"), ("A", "C")):
        comparisons[f"{left}_{right}"] = {s: compare_pair([r for r in cohorts[left] if r["suite"] == s],
            [r for r in cohorts[right] if r["suite"] == s]) for s in metrics[left]}
    logits = {}
    for left, right in (("A", "B"), ("B", "C")):
        records = []
        for case_id in protocol["evaluation"]["logits"]["cases"]:
            a = np.load(directory / f"smoke-{left}/{case_id}-logits.npz")
            b = np.load(directory / f"smoke-{right}/{case_id}-logits.npz")
            if not np.array_equal(a["input_ids"], b["input_ids"]):
                raise ValueError("Logit probe token mismatch")
            x, y = a["logits"].astype(np.float64), b["logits"].astype(np.float64)
            diff = np.abs(x-y)
            logsoft = lambda z: z - (np.log(np.exp(z-z.max(-1, keepdims=True)).sum(-1, keepdims=True))+z.max(-1, keepdims=True))
            lx, ly = logsoft(x), logsoft(y)
            records.append({"case_id": case_id, "max_abs": float(diff.max()), "mean_abs": float(diff.mean()),
                "rmse": float(np.sqrt(((x-y)**2).mean())), "top1_agreement": float((x.argmax(-1)==y.argmax(-1)).mean()),
                "kl_mean": float((np.exp(lx)*(lx-ly)).sum(-1).mean())})
        logits[f"{left}_{right}"] = records
    bc = protocol["criteria"]["B_C"]
    b, c, a = (metrics[v]["validation"] for v in ("B", "C", "A"))
    gates = {"structural_tensor_verification": json.loads((directory / "tensor-verification.json").read_text())["all_pass"],
        "standalone_C_loaded": json.loads((directory / "full-C/run.json").read_text())["standalone_without_peft_files"],
        "B_C_validation_agreement": comparisons["B_C"]["validation"]["semantic_agreement"] >= bc["validation_semantic_agreement_min"],
        "B_C_development_agreement": all(v["semantic_agreement"] >= bc["development_semantic_agreement_min"] for s,v in comparisons["B_C"].items() if s != "validation"),
        "B_C_operational_introductions": len(comparisons["B_C"]["validation"]["operational_introduced"]) <= bc["introduced_operational_failures_max"],
        "B_C_incorrect_forward": all(metrics["C"][s]["incorrect_forward"] <= metrics["B"][s]["incorrect_forward"]
            for s in metrics["B"] if metrics["B"][s]["incorrect_forward"] is not None),
        "B_C_useful_coverage": c["correct_useful"] >= b["correct_useful"] - bc["useful_decision_loss_max"],
        "B_C_logit_tolerances": all(r["max_abs"] <= bc["logit_max_abs_max"] and r["mean_abs"] <= bc["logit_mean_abs_max"]
            and r["top1_agreement"] >= bc["logit_top1_agreement_min"] and r["kl_mean"] <= bc["logit_kl_mean_max"] for r in logits["B_C"])}
    release = protocol["criteria"]["A_C_release_behavior"]
    release_gates = {"operational_preserved": c["operational_correct"] >= a["operational_correct"]-release["operational_correct_loss_max"],
        "incorrect_forward_preserved": all(metrics["C"][s]["incorrect_forward"] <= metrics["A"][s]["incorrect_forward"]
            for s in metrics["A"] if metrics["A"][s]["incorrect_forward"] is not None),
        "useful_preserved": c["correct_useful"] >= a["correct_useful"]-release["useful_decision_loss_max"],
        "risk_precision_preserved": c["risk_precision"] >= a["risk_precision"]-release["risk_precision_loss_max"],
        "risk_recall_preserved": c["risk_recall"] >= a["risk_recall"]-release["risk_recall_loss_max"]}
    for name, expected in protocol["protected_files"].items():
        if sha(name) != expected:
            raise ValueError(f"Protected historical file changed: {name}")
    for name, expected in protocol["security_research"]["implementation"].items():
        if sha(name) != expected:
            raise ValueError("Independent security implementation changed")
    result = {"protocol_sha256": sha(directory / "protocol.json"), "metrics": metrics,
        "paired": comparisons, "logits": logits, "merge_parity_gates": gates,
        "merge_parity_pass": all(gates.values()), "NF4_to_BF16_release_gates": release_gates,
        "NF4_to_BF16_release_pass": all(release_gates.values()), "independent_security_pass": False,
        "protected_files_verified": len(protocol["protected_files"]), "historical_test_inference_calls": 0,
        "run_telemetry": {f"{phase}-{v}": json.loads((directory / f"{phase}-{v}/run.json").read_text())
            for phase in ("smoke", "full") for v in "ABC"}}
    write(output / "comparison.json", result)
    write(output / "regression-taxonomy.json", comparisons)
    write(output / "checksums.json", inventory(output))
    return result


def main():
    offline()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "merge", "verify", "evaluate", "compare"))
    parser.add_argument("--protocol", type=lambda p: Path(p).resolve())
    parser.add_argument("--output", type=lambda p: Path(p).resolve())
    parser.add_argument("--export", type=lambda p: Path(p).resolve())
    parser.add_argument("--variant", choices=list("ABC"))
    parser.add_argument("--phase", choices=("smoke", "full"))
    args = parser.parse_args()
    if args.action == "freeze": result = freeze(args.output, args.export)
    elif args.action == "merge": result = merge(args.protocol)
    elif args.action == "verify": result = verify_tensors(args.protocol)
    elif args.action == "evaluate": result = evaluate(args.protocol, args.variant, args.phase, args.output)
    else: result = compare(args.protocol, args.output)
    print(canonical({k: v for k, v in result.items() if k not in {"files", "rows", "protected_files", "source_sha256", "adapter_files", "base_files", "git", "security_research", "metrics", "paired", "run_telemetry"}}), flush=True)


if __name__ == "__main__":
    main()
