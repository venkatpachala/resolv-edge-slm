# Evaluation programs

All entry points run with `python -m evaluation.<name>` from the repository root. They write new results to ignored `artifacts/resolv-edge/`; the versioned historical snapshots in `results/` are not overwritten.

| Program | Purpose |
| --- | --- |
| `benchmark_base` | Untuned NF4 baseline on the v1 validation set |
| `benchmark_adapter` | Smoke or validation inference for an adapter; supports `--dataset-version` |
| `benchmark_normalized` | Offline normalization of saved base/tuned outputs |
| `benchmark_openai` | Original API benchmark |
| `benchmark_openai_v2` | Original/improved prompt and optional strict structured-output comparison |
| `benchmark_checkpoints` | Re-evaluate steps 100, 125, 150 against v2 and audit routing |
| `benchmark_export` | NF4 reference versus dequantized merged BF16 export |
| `benchmark_http` | Transformers service HTTP latency and operational metrics |
| `benchmark_llamacpp` | GGUF server latency, quality, tokenizer alignment, export fidelity |
| `analyze_failures` | Offline field/class/confusion and paired comparisons |
| `audit_operational` | Operational decisions, incorrect forwarding, continuation errors |
| `analyze_quantization` | Paired BF16-versus-quantized changes and newly introduced errors |
| `summarize_results` | Regenerate publication tables from the bundled JSONs, without a GPU |

Example GPT runs (paid API requests; export `OPENAI_API_KEY` first):

```bash
python -m evaluation.benchmark_openai_v2 --model gpt-4o-mini-2024-07-18 \
  --run-name openai-validation-v1 --prompt-variant original --temperature 0
python -m evaluation.benchmark_openai_v2 --model gpt-4o-mini-2024-07-18 \
  --run-name openai-improved-validation --prompt-variant improved --temperature 0
python -m evaluation.benchmark_openai_v2 --model gpt-4o-mini-2024-07-18 \
  --run-name openai-structured-validation --prompt-variant improved \
  --structured-output --temperature 0
```

The historical API model may not remain available. A substitute model is a new comparison and must have a distinct run name. Consult the original run configurations for exact parameters, including the explicit 128-token completion cap.

`routing_accuracy` requires valid contract/context output before route equality counts as correct. `exact_match` measures the complete structured target. `accepted_false_proceed_rate` divides accepted proceed errors by 60 gold non-proceed cases, not by 150 total cases. The operational audit additionally evaluates downstream forwarding and field correctness. These are different metrics.

Latency scopes vary: adapter GPU generation, warmed-up export GPU generation, local HTTP requests, and remote API requests. They are not controlled end-to-end hardware comparisons. Native `llama-bench` throughput excludes the full application request path. The reported results use the 150-example validation split; the 200-example test split is not a reported independent final evaluation.

`experimental/benchmark_guardrails.py` preserves an unfinished local script. Its imported `resolv_edge.guardrails` policy is absent from the source branches and checkout. It is not runnable, has no bundled results, and is excluded from the supported reproduction path. The repository does include the existing contract/context validation and deterministic routing code.
