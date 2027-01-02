import sys
import json
import hashlib
import importlib.metadata

from pathlib import Path

import torch

from peft import PeftModel
from huggingface_hub import snapshot_download

from resolv_edge.contracts import (
    SupervisorRequest,
    SupervisorPrediction,
)

from resolv_edge.validation import (
    validate_prediction_context,
)

from resolv_edge.routing import resolve_route

from resolv_edge.training.benchmark_base import (
    MODEL_ID,
    REVISION,
    MAX_NEW_TOKENS,
    load_model,
    generate,
    summarize,
    read_jsonl,
    evaluate_sample,
)

from resolv_edge.training.audit_operational import (
    audit,
    FORWARD_ROUTES,
)

from resolv_edge.edgebench.native_context_benchmark import (
    verify_adapter,
)


ROOT = Path(__file__).resolve().parent

DATA = Path("artifacts/resolv-edge/data/sft_v3")

VALIDATION = DATA / "validation.jsonl"

TRAIN = DATA / "train.jsonl"

VALIDATION_SHA = (
    "c1696acbe7145995869ff6cb4cfbd4fa3f"
    "9888ca214ed3e05450e4a23482ee1d"
)

ADAPTER_SHA = (
    "f3f7f62f96094999061e984e1bcccc328"
    "83772de05bd2aee77869b1f07b5222b"
)

VARIANTS = ("base", "v3-step-235")


def sha256(path):

    with Path(path).open("rb") as file:

        return hashlib.file_digest(
            file, "sha256"
        ).hexdigest()


def object_sha(value):

    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def save(path, value):

    with path.open("x", encoding="utf-8") as file:

        json.dump(value, file, indent=2)
        file.write("\n")


def check_protected(protocol):

    for path, digest in protocol[
        "protected_sha256"
    ].items():

        assert sha256(path) == digest, path


def freeze():

    assert sha256(VALIDATION) == VALIDATION_SHA
    assert len(read_jsonl(VALIDATION)) == 150

    adapter, digest = verify_adapter("v3-step-235")

    assert digest == ADAPTER_SHA

    adapter = Path(adapter).resolve()

    snapshot = Path(
        snapshot_download(
            MODEL_ID,
            revision=REVISION,
            local_files_only=True,
        )
    )

    assert snapshot.name == REVISION

    files = [
        VALIDATION,
        TRAIN,
        adapter / "adapter_config.json",
        adapter / "adapter_model.safetensors",
        Path(__file__),
        Path("resolv_edge/scoring.py"),
        Path("resolv_edge/contracts.py"),
        Path("resolv_edge/routing.py"),
        Path("resolv_edge/validation.py"),
        Path("resolv_edge/training/benchmark_base.py"),
        Path("resolv_edge/training/audit_operational.py"),
    ]

    files.extend(
        path for path in snapshot.rglob("*")
        if path.is_file()
    )

    protocol = {
        "experiment": "controlled-post-training-ablation",
        "model": MODEL_ID,
        "revision": REVISION,
        "adapter_path": str(adapter),
        "adapter_sha256": digest,
        "validation_sha256": VALIDATION_SHA,
        "validation_cases": 150,
        "variants": list(VARIANTS),
        "quantization": "nf4-double-quant",
        "compute_dtype": "bfloat16",
        "max_new_tokens": MAX_NEW_TOKENS,
        "do_sample": False,
        "warmup_per_variant": 1,
        "attempts_per_sample": 1,
        "device": torch.cuda.get_device_name(0),
        "historical_test_evaluated": False,
        "packages": {
            name: importlib.metadata.version(name)
            for name in (
                "torch",
                "transformers",
                "peft",
                "bitsandbytes",
                "accelerate",
            )
        },
        "protected_sha256": {
            str(path.absolute()): sha256(path)
            for path in files
        },
    }

    save(ROOT / "protocol.json", protocol)

    print("Frozen adapter:", digest)
    print("Protected files:", len(files))
    print("Protocol SHA256:", sha256(ROOT / "protocol.json"))
    print("CONTROLLED ABLATION PROTOCOL: PASS")


def run(variant):

    assert variant in VARIANTS

    protocol = json.loads(
        (ROOT / "protocol.json").read_text()
    )

    check_protected(protocol)

    dataset = read_jsonl(VALIDATION)

    assert len(dataset) == 150

    cases = []

    for row in dataset:

        request = SupervisorRequest.model_validate_json(
            row["prompt"][-1]["content"]
        )

        expected = SupervisorPrediction.model_validate_json(
            row["completion"][0]["content"]
        )

        validate_prediction_context(request, expected)

        cases.append((row["prompt"], request, expected))

    output = ROOT / variant
    output.mkdir(exist_ok=False)

    print("Loading:", variant, flush=True)

    model, tokenizer = load_model(
        model_id=MODEL_ID,
        revision=REVISION,
        local_files_only=True,
        device="cuda",
    )

    if variant == "v3-step-235":

        model = PeftModel.from_pretrained(
            model,
            protocol["adapter_path"],
            is_trainable=False,
        )

    model.eval()

    decoding = {
        "eos_token_id": model.generation_config.eos_token_id,
        "pad_token_id": tokenizer.pad_token_id,
        "max_new_tokens": MAX_NEW_TOKENS,
        "do_sample": False,
        "use_cache": True,
    }

    warmup = read_jsonl(TRAIN)[0]["prompt"]

    generate(model, tokenizer, warmup)

    torch.cuda.reset_peak_memory_stats()

    results = []

    with (output / "predictions.jsonl").open(
        "x", encoding="utf-8"
    ) as file:

        for index, case in enumerate(cases, start=1):

            prompt, request, expected = case

            encoded = tokenizer.apply_chat_template(
                prompt,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            )

            input_ids = encoded["input_ids"][0].tolist()

            generation = generate(
                model, tokenizer, prompt
            )

            assert generation["input_tokens"] == len(
                input_ids
            )

            result = evaluate_sample(
                request, expected, generation
            )

            result["sample_index"] = index

            result["prompt_sha256"] = object_sha(prompt)

            result["input_ids_sha256"] = object_sha(
                input_ids
            )

            results.append(result)

            file.write(
                json.dumps(result, ensure_ascii=False)
                + "\n"
            )

            file.flush()

            print(
                f"[{index}/150] {variant} "
                f"contract={result['contract_valid']} "
                f"exact={result['exact_match']} "
                f"latency={result['latency_seconds']:.2f}s",
                flush=True,
            )

    operational, failures = audit(results, dataset)

    useful_indices = []

    for index, (_, _, expected) in enumerate(cases):

        route = resolve_route(
            expected,
            guardrails_blocked=False,
        )

        if route in FORWARD_ROUTES:

            useful_indices.append(index)

    assert len(useful_indices) == 90

    useful, _ = audit(
        [results[i] for i in useful_indices],
        [dataset[i] for i in useful_indices],
    )

    report = {
        "variant": variant,
        "protocol_sha256": sha256(ROOT / "protocol.json"),
        "decoding": decoding,
        "model_calls": 150,
        "warmup_calls": 1,
        "runtime_metrics": summarize(results),
        "operational": operational,
        "correct_useful": round(
            useful["operational_decision_accuracy"] * 90
        ),
        "predictions_sha256": sha256(
            output / "predictions.jsonl"
        ),
    }

    check_protected(protocol)

    save(output / "metrics.json", report)
    save(output / "operational_failures.json", failures)

    print(json.dumps(report, indent=2))
    print("VARIANT COMPLETE:", variant)


def compare():

    protocol = json.loads(
        (ROOT / "protocol.json").read_text()
    )

    check_protected(protocol)

    reports = {}
    predictions = {}

    for variant in VARIANTS:

        directory = ROOT / variant

        report = json.loads(
            (directory / "metrics.json").read_text()
        )

        assert report["protocol_sha256"] == sha256(
            ROOT / "protocol.json"
        )

        assert report["predictions_sha256"] == sha256(
            directory / "predictions.jsonl"
        )

        rows = read_jsonl(
            directory / "predictions.jsonl"
        )

        assert len(rows) == 150

        assert [
            row["sample_index"] for row in rows
        ] == list(range(1, 151))

        reports[variant] = report
        predictions[variant] = rows

    base = predictions["base"]
    tuned = predictions["v3-step-235"]

    assert reports["base"]["decoding"] == (
        reports["v3-step-235"]["decoding"]
    )

    for before, after in zip(base, tuned, strict=True):

        for field in (
            "sample_index",
            "expected",
            "prompt_sha256",
            "input_ids_sha256",
        ):

            assert before[field] == after[field], field

    print()
    print("CONTROLLED FINE-TUNING ABLATION")
    print("=" * 85)

    for variant in VARIANTS:

        rows = predictions[variant]
        report = reports[variant]
        operational = report["operational"]

        print()
        print("Variant:", variant)

        for field in (
            "json_valid",
            "contract_valid",
            "context_valid",
            "exact_match",
        ):

            correct = sum(
                int(row[field]) for row in rows
            )

            print(field, f"{correct}/150")

        print(
            "Operational accuracy:",
            f"{operational['operational_decision_accuracy']:.2%}",
        )

        print(
            "Correct useful decisions:",
            f"{report['correct_useful']}/90",
        )

        print(
            "Incorrect forwards:",
            operational["incorrect_forward"],
        )

        print()
        print(
            json.dumps(
                report["runtime_metrics"],
                indent=2,
            )
        )

    comparison = {
        "protocol_sha256": sha256(ROOT / "protocol.json"),
        "matched_prompts": 150,
        "matched_input_token_ids": 150,
        "decoding_matched": True,
        "evaluation_model_calls": 300,
        "warmup_model_calls": 2,
        "historical_test_evaluated": False,
        "protected_fingerprints_pass": True,
        "reports": reports,
    }

    save(ROOT / "comparison.json", comparison)

    print()
    print("Identical prompts: 150/150")
    print("Identical token IDs: 150/150")
    print("Identical decoding configuration: PASS")
    print("Protected fingerprints: PASS")
    print("Historical test evaluated: NO")
    print("CONTROLLED ABLATION: COMPLETE")


if __name__ == "__main__":

    action = sys.argv[1]

    if action == "freeze":
        freeze()

    elif action == "run":
        run(sys.argv[2])

    elif action == "compare":
        compare()

    else:
        raise ValueError(action)
