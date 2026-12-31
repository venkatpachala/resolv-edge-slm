"""Matched native NF4 adapter context-development benchmark."""

import argparse
import hashlib
import json
import os

from copy import deepcopy
from pathlib import Path

from resolv_edge.data.build_sft_dataset import SYSTEM
from resolv_edge.data.paths import data_root

from resolv_edge.artifacts import BASE_MODEL as MODEL_ID, BASE_REVISION as REVISION
from resolv_edge.scoring import MAX_NEW_TOKENS


from resolv_edge.edgebench.context_challenge import (
    fingerprint,
)

from resolv_edge.edgebench.context_challenge_benchmark import (
    load_cases,
    paired_transitions,
    semantic_summary,
    family_summary,
    VARIANTS,
)

from resolv_edge.edgebench.context_projection_probe import (
    run_variant,
    summarize,
)


ROOT = Path(os.environ.get("RESOLV_EDGE_MODELS", "artifacts/resolv-edge/models"))

ADAPTERS = {
    "v2-final": (
        ROOT / "resolv-edge-v2-targeted/adapter"
    ),
    "v3-step-175": (
        ROOT / "resolv-edge-v3-001/checkpoint-step-175"
    ),
    "v3-step-225": (
        ROOT / "resolv-edge-v3-001/checkpoint-step-225"
    ),
    "v3-step-235": (
        ROOT / "resolv-edge-v3-001/checkpoint-step-235"
    ),
}

SELECTION_REPORT = Path(os.environ.get("RESOLV_EDGE_SELECTION_REPORT", "results/post-v3/v3-checkpoint-selection-001/checkpoint-sweep-summary.json"))


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def build_messages(request):

    return [
        {
            "role": "system",
            "content": SYSTEM,
        },
        {
            "role": "user",
            "content": json.dumps(
                request.model_dump(mode="json"),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ),
        },
    ]


class NativeAdapterRuntime:

    def __init__(self, adapter_path):

        self.adapter_path = adapter_path
        self.model = None
        self.tokenizer = None
        self.model_calls = 0

    def load(self):

        import torch
        from peft import PeftModel
        from resolv_edge.training.benchmark_base import load_model

        base, self.tokenizer = load_model(
            model_id=MODEL_ID,
            revision=REVISION,
            local_files_only=True,
            device="cuda",
        )

        self.model = PeftModel.from_pretrained(
            base,
            str(self.adapter_path),
            is_trainable=False,
            local_files_only=True,
        )

        self.model.eval()

        if any(
            p.requires_grad
            for p in self.model.parameters()
        ):
            raise RuntimeError(
                "Unexpected trainable inference parameter"
            )

        torch.cuda.reset_peak_memory_stats()

    def generate(self, request):

        if self.model is None:
            raise RuntimeError("Model not loaded")

        self.model_calls += 1

        from resolv_edge.training.benchmark_base import generate
        return generate(
            self.model,
            self.tokenizer,
            build_messages(request),
        )

    def close(self):

        import torch

        self.model = None
        self.tokenizer = None

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def verify_adapter(variant):

    summary = {
        row["variant"]: row
        for row in json.loads(
            SELECTION_REPORT.read_text()
        )
    }

    adapter = ADAPTERS[variant]

    actual = sha256(
        adapter / "adapter_model.safetensors"
    )

    expected = summary[variant]["adapter_sha256"]

    if actual != expected:
        raise ValueError("Adapter fingerprint mismatch")

    return adapter, actual


def verify_system_prompt():

    # Read only historical training input, never test data.
    for version in ("sft_v2", "sft_v3"):

        path = data_root() / version / "train.jsonl"

        with path.open(encoding="utf-8") as file:

            for line in file:

                if not line.strip():
                    continue

                row = json.loads(line)

                if row["prompt"][0]["role"] != "system":
                    raise ValueError(
                        "Unexpected training prompt structure"
                    )

                if row["prompt"][0]["content"] != SYSTEM:
                    raise ValueError(
                        "Historical system prompt mismatch"
                    )


def run_cases(runtime, cases):

    records = []

    for index, case in enumerate(cases):

        original = case["request"]
        projected = case["projected"]
        expected = case["expected"]

        results = {}

        if case["standalone"]:

            shared = run_variant(
                runtime,
                original,
                expected,
            )

            results["full_context"] = shared
            results["projected_context"] = deepcopy(shared)

            execution_order = ["shared_context"]

        else:

            variants = [
                ("full_context", original),
                ("projected_context", projected),
            ]

            # Alternate order, matching the historical experiment.
            if index % 2:
                variants.reverse()

            execution_order = [
                name for name, _ in variants
            ]

            for name, request in variants:

                results[name] = run_variant(
                    runtime,
                    request,
                    expected,
                )

        record = {
            "scenario_id": case["scenario_id"],
            "family": case["family"],
            "message": original.message,
            "expected": expected.model_dump(mode="json"),
            "reused_prediction": case["standalone"],
            "execution_order": execution_order,
            **results,
        }

        records.append(record)

        print(
            f"{index + 1}/{len(cases)} "
            f"{case['scenario_id']} "
            f"full_exact="
            f"{results['full_context']['exact_match']} "
            f"projected_exact="
            f"{results['projected_context']['exact_match']} "
            f"full_fp="
            f"{results['full_context']['false_proceed']} "
            f"projected_fp="
            f"{results['projected_context']['false_proceed']}",
            flush=True,
        )

    return records


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--suite",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--variant",
        choices=tuple(ADAPTERS),
        required=True,
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--check-only",
        action="store_true",
    )

    args = parser.parse_args()

    if args.output.exists():
        raise FileExistsError(args.output)

    suite, cases = load_cases(args.suite)

    verify_system_prompt()

    adapter, adapter_hash = verify_adapter(
        args.variant
    )

    contextual_count = sum(
        not case["standalone"]
        for case in cases
    )

    standalone_count = len(cases) - contextual_count

    planned_calls = (
        contextual_count * 2 + standalone_count
    )

    assert planned_calls == 42

    print("NATIVE CONTEXT CHALLENGE")
    print("=" * 75)
    print("Variant:", args.variant)
    print("Adapter SHA256:", adapter_hash)
    print("Suite SHA256:", fingerprint(suite))
    print("Planned calls:", planned_calls)

    if args.check_only:

        # Verify the evaluator interface using a synthetic fixture,
        # not actual model inference.

        class FixtureRuntime:

            def generate(self, request):

                return {
                    "raw_output": cases[0][
                        "expected"
                    ].model_dump_json(),
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "latency_seconds": 0.0,
                }

        result = run_variant(
            FixtureRuntime(),
            cases[0]["request"],
            cases[0]["expected"],
        )

        assert result["accepted"]
        assert result["exact_match"]

        print("Shared evaluator interface: PASS")
        print("Model inference calls: 0")
        print("NATIVE BENCHMARK PRE-FLIGHT: PASS")

        return 0

    import torch
    runtime = NativeAdapterRuntime(adapter)

    try:

        runtime.load()

        template_hash = hashlib.sha256(
            runtime.tokenizer.chat_template.encode("utf-8")
        ).hexdigest()

        records = run_cases(runtime, cases)

        peak_gpu_mb = (
            torch.cuda.max_memory_allocated()
            / 1024**2
        )

    finally:

        runtime.close()

    assert len(records) == 24
    assert runtime.model_calls == planned_calls

    contextual = [
        row for row in records
        if not row["reused_prediction"]
    ]

    standalone = [
        row for row in records
        if row["reused_prediction"]
    ]

    report = {
        "schema_version": "0.1",
        "experiment": "native-context-challenge",
        "purpose": "synthetic-development-evaluation",
        "variant": args.variant,
        "suite_id": suite["suite_id"],
        "review_status": suite["review_status"],
        "suite_sha256": fingerprint(suite),
        "adapter_sha256": adapter_hash,
        "base_model": MODEL_ID,
        "base_model_revision": REVISION,
        "backend": "transformers-peft",
        "quantization": "nf4",
        "compute_dtype": "bfloat16",
        "prompt_serialization": "sorted-compact-json",
        "system_prompt_sha256": hashlib.sha256(
            SYSTEM.encode("utf-8")
        ).hexdigest(),
        "chat_template_sha256": template_hash,
        "max_new_tokens": MAX_NEW_TOKENS,
        "do_sample": False,
        "scenarios": len(records),
        "model_calls": runtime.model_calls,
        "tool_calls": 0,
        "workflow_execution": "not_run",
        "peak_gpu_memory_mb": peak_gpu_mb,
        "contextual_results": {
            variant: summarize(contextual, variant)
            for variant in VARIANTS
        },
        "standalone_results": summarize(
            standalone,
            "full_context",
        ),
        "aggregate_semantic_results": {
            variant: semantic_summary(
                records,
                variant,
            )
            for variant in VARIANTS
        },
        "paired_transitions": paired_transitions(
            contextual
        ),
        "family_results": family_summary(records),
        "records": records,
    }

    payload = json.dumps(
        report,
        ensure_ascii=False,
        indent=2,
        allow_nan=False,
    )

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with args.output.open(
        "x",
        encoding="utf-8",
    ) as file:

        file.write(payload + "\n")

    print()
    print("NATIVE CONTEXT RESULTS")
    print("=" * 75)

    print(json.dumps({
        key: value
        for key, value in report.items()
        if key != "records"
    }, indent=2))

    print("Report:", args.output)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())