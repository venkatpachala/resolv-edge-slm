> **V2 reproduction toolkit and public artifacts.** Start with [the quick-start and reproduction guide](../resolv_edge/docs/reproduction.md), run `resolv-edge doctor`, and inspect `resolv-edge info` for verified public artifact identities. Install `.[gguf]`, `.[adapter]`, or `.[research]` for separate runtime stacks. The historical results below are preserved; new loading smoke checks are reported separately. Model and dataset downloads are public and require no Hugging Face login or token. Development is authoritative in [Resolv / feat/resolv-edge](https://github.com/venkatpachala/Resolv/tree/feat/resolv-edge).

# Resolv Edge

**A QLoRA-tuned Qwen2.5-1.5B supervisor for structured ecommerce support routing, with reproducible model, export, and quantization evaluations.**

Repository name: `resolv-edge-slm`. This standalone research implementation extracts the Edge experiment from the larger Resolv/D2C application. It includes the task contract, data preparation, training, deterministic routing, Transformers service, BF16/GGUF export, benchmark programs, and recorded results. Raw datasets and model weights are excluded.

**Main result:** on the recorded 150-example validation set, the tuned NF4 model achieved **79.33% routing accuracy** versus **69.33%** for the improved GPT-4o-mini baseline with structured outputs. It also accepted **18/60 false-proceed cases**, compared with **1/60** for that GPT configuration. This is a promising task-specialization result with a material operational reliability gap.

## V2 release and developer access

Start with the [external-engineer handoff](../resolv_edge/docs/handoff.md), [setup guide](../resolv_edge/docs/reproduction.md), and [executed qualification report](../resolv_edge/docs/release-qualification.md).

- Verified **public** model: [Venkatpachala/resolv-edge-v2](https://huggingface.co/Venkatpachala/resolv-edge-v2).
- Verified **public** dataset: [Venkatpachala/resolv-edge-dataset-v2](https://huggingface.co/datasets/Venkatpachala/resolv-edge-dataset-v2).
- Immutable revisions are recorded in `resolv-edge info`. Both repositories are ungated and support anonymous downloads; no account, token or manual owner grant is required. Public visibility did not change the existing revisions or artifact checksums.

Install `.[gguf]` for lightweight CPU inference plus an external `llama-server`; `.[adapter]` for Transformers/PEFT/NF4; `.[research]` for research dependencies. The clean CPU workflow and 45 standalone tests pass. A separate clean GPU installation was interrupted by host disk exhaustion and remains unqualified. Native GPU smoke loading passed in the historical environment. No production-readiness claim is made.

```bash
python -m pip install '.[gguf,test]'
resolv-edge doctor
resolv-edge info
# No Hugging Face login required; install llama.cpp as documented.
resolv-edge download model --component gguf
resolv-edge download dataset
resolv-edge infer --backend gguf --message "I want to return the shoes."
```

## 1. Problem statement

Ecommerce support systems must distinguish a policy question from an action request, interpret short replies using conversation state, detect intent switches and withdrawals, and recognize when to clarify, defer, or escalate. Sending every supervisory decision to a remote general-purpose model adds network dependence and makes local deployment harder.

This experiment asks whether a 1.5B-parameter language model can perform that bounded supervisory task on a laptop GPU, and how training, adapter merging, and deployment quantization affect its behavior. The target is a structured decision, not a customer-facing answer or an executable tool plan.

## 2. What we built

The base is **`Qwen/Qwen2.5-1.5B-Instruct`**, pinned to revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. We fine-tuned it with **QLoRA** using a frozen NF4 base, double quantization, BF16 compute, and completion-only supervision.

| Training property | Recorded v2 configuration |
| --- | --- |
| LoRA targets | `q_proj`, `v_proj` |
| Rank / alpha / dropout | 8 / 16 / 0.05 |
| Trainable parameters | 1,089,536 |
| Optimizer / learning rate | AdamW / 2e-4 |
| Weight decay / gradient clipping | 0.01 / 1.0 |
| Microbatch / accumulation | 1 / 8; effective batch 8 |
| Maximum sequence length | 512 tokens |
| Seed / epochs / updates | 42 / 1 / 175 |
| Train / validation / test size | 1,400 / 150 / 200 |
| Training GPU | NVIDIA GeForce RTX 4050 Laptop GPU, 6 GB |
| Training time | 491.13 seconds |
| Peak allocated / reserved training memory | 2,188.10 / 2,422 MiB |
| Recorded ML environment | PyTorch 2.8.0+cu128; CUDA 12.8; Transformers 4.56.2; PEFT 0.17.1; bitsandbytes 0.47.0 |

Source: [run configuration](../results/models/resolv-edge-v2-targeted/run_config.json), [training metrics](../results/models/resolv-edge-v2-targeted/training_metrics.json), and [dataset manifest](../results/data/sft_v2/manifest.json).

The supervisor predicts eight fields: `primary_intent`, `secondary_intents`, `dialogue_act`, `context_relation`, `request_shape`, `disposition`, `risk_flags`, and `reason_code`. Supported primary intents include policy queries, tracking, returns, refunds, cancellation, damaged returns, general conversation, and unknown requests. Contract and context validation run before advisory routing.

The implementation includes v1 and targeted v2 datasets; public candidate sampling and annotation validation; synthetic contextual, evaluation, and reliability scenarios; completion masking and selective logits; intermediate-checkpoint comparisons; original/improved/structured GPT baselines; field and operational error audits; an NF4 Transformers HTTP service; conventional and dequantization-aware merging; export-integrity checks; llama.cpp benchmarking; and paired quantization analysis.

```text
resolv-edge-slm/
├── README.md
├── pyproject.toml
├── resolv_edge/       # Task contracts, context validation, deterministic routing
├── data/              # Preparation/generation/annotation/build scripts only
├── training/          # QLoRA loop, dataset, collator, model/tokenizer diagnostics
├── serving/           # HTTP service, merging, GGUF conversion and server wrappers
├── evaluation/        # Benchmarks, failure/operational audits, table generator
├── results/           # Benchmark JSONs, configurations, provenance, CSV/Markdown tables
├── tests/             # Contract, context validation, and reproduction regression checks
├── paper/             # Manuscript placeholder
├── assets/            # Editable experiment diagram
└── MIGRATION.md       # Extraction source, module mapping, and corrections
```

The editable pipeline diagram is in [assets/architecture.mmd](../assets/architecture.mmd). Each code directory has its own reproduction notes.

## 3. Key results: Edge vs GPT

All rows below use **150 validation examples**, including **60 gold non-proceed cases**. GPT validation runs requested `gpt-4o-mini-2024-07-18`. The full result snapshots, including smoke runs and intermediate checkpoints, are retained under [results/](../results/README.md).

<!-- BEGIN GENERATED edge_vs_gpt -->

| Model / configuration | N | Contract valid | Exact match | Routing accuracy | Accepted false proceed / 60 | p50 (s) | p95 (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen base (NF4, strict parsing) | 150 | 0.00% | 0.00% | 0.00% | 0/60 | 4.094 | 5.633 |
| Edge v1 (NF4 + adapter) | 150 | 98.67% | 50.00% | 63.33% | 4/60 | 2.272 | 2.613 |
| Edge v2 (NF4 + adapter) | 150 | 99.33% | 69.33% | 79.33% | 18/60 | 2.234 | 2.604 |
| Edge v2 (llama.cpp BF16) | 150 | 99.33% | 69.33% | 78.67% | 18/60 | 0.862 | 0.922 |
| Edge v2 (llama.cpp Q8_0) | 150 | 98.67% | 66.00% | 76.67% | 18/60 | 0.507 | 0.542 |
| GPT-4o-mini (original prompt) | 150 | 100.00% | 27.33% | 42.67% | 0/60 | 1.916 | 2.394 |
| GPT-4o-mini (improved prompt) | 150 | 99.33% | 45.33% | 54.67% | 1/60 | 1.842 | 2.456 |
| GPT-4o-mini (improved + structured) | 150 | 97.33% | 54.67% | 69.33% | 1/60 | 1.576 | 1.977 |

<!-- END GENERATED edge_vs_gpt -->

Source groups: [adapter results](../results/benchmarks/adapter/), [GPT results](../results/benchmarks/openai/), and [llama.cpp results](../results/benchmarks/llamacpp/). The untuned baseline's 0% result reflects strict parsing of its outputs under this prompt/contract; it is not a general capability score.

**Read accuracy and operational errors together.** Edge v2 improves routing accuracy by 10 percentage points and exact match by 14.67 points over the structured GPT baseline, but its accepted false-proceed rate is 30.00% versus 1.67%. Edge v1 has lower accuracy and fewer accepted false proceeds (4/60) than v2. The operational audit and checkpoint comparisons are included so that a higher aggregate score does not hide this tradeoff.

Routing accuracy requires a valid prediction before matching the deterministic route. Exact match compares the complete target object. Accepted false proceed counts valid/context-accepted predictions with `proceed` when gold calls for another disposition; the denominator is the 60 non-proceed cases. It does not mean a payment or other merchant action was executed.

Latency scopes differ: NF4 rows measure GPU generation; llama.cpp rows measure local HTTP requests; GPT rows measure remote API requests. Local versus cloud latency is descriptive of these runs, not a controlled service-level speed comparison. The separate Transformers HTTP run recorded p50 **2.358 s**, p95 **2.734 s**, 78.00% routing accuracy, and 18/60 incorrect forwards; see its [metrics](../results/benchmarks/serving/transformers-http-validation/metrics.json).

## 4. Quantization findings: Q8 vs Q6 vs Q4

The same dequantized-merged export was evaluated through llama.cpp CUDA build **b13678** (`8fc662071`) with context size 1,024, one parallel slot, prompt caching disabled, and a 128-token output limit.

<!-- BEGIN GENERATED quantization -->

| GGUF | Contract valid | Routing accuracy | Exact match | p50 (s) | p95 (s) | Changed vs BF16 | New contract failures | Accepted false proceed / 60 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BF16 | 99.33% | 78.67% | 69.33% | 0.862 | 0.922 | 0/150 | 0 | 18/60 |
| Q8_0 | 98.67% | 76.67% | 66.00% | 0.507 | 0.542 | 13/150 | 1 | 18/60 |
| Q6_K | 98.67% | 72.67% | 60.67% | 0.425 | 0.458 | 25/150 | 1 | 20/60 |
| Q4_K_M | 53.33% | 36.67% | 28.00% | 0.339 | 0.363 | 98/150 | 70 | 14/60 |

<!-- END GENERATED quantization -->

Sources: [paired quantization summary](../results/analysis/quantization-v1/summary.json) and [per-variant metrics](../results/benchmarks/llamacpp/).

- **Q8_0 retained the most behavior among the tested integer formats.** It changed 13/150 predictions relative to BF16, reduced routing accuracy by 2 percentage points, and lowered local p50 latency from 0.862 s to 0.507 s. Its false-proceed count remained 18/60, although individual unsafe cases changed.
- **Q6_K traded additional quality for latency.** It changed 25/150 predictions, reached 72.67% routing accuracy, and accepted 20/60 false proceeds.
- **Q4_K_M caused substantial semantic and contract degradation.** It changed 98/150 predictions, introduced 70 new contract failures relative to BF16, and reduced contract validity to 53.33%, despite 100% JSON parse validity. Its lower accepted false-proceed count must be interpreted alongside the large rejection rate and 36.67% routing accuracy.

The native Q8 benchmark measured **99.86 ± 0.89 tokens/s** for `tg48`; this is a decode microbenchmark, distinct from complete request throughput. Original [native throughput tables](../results/benchmarks/llamacpp-native/) are retained for all four formats.

These findings support Q8 as the strongest tested integer-format candidate for further qualification in this experiment. They do not establish production readiness or a universal quantization ranking.

## 5. Dequantization-aware merging insight

QLoRA learns an adapter against the **quantized** base. Merging that adapter into a fresh unquantized base changes the effective model:

```text
Training/inference reference:  dequantize(NF4(W)) + ΔW
Conventional merge:            W + ΔW
Dequantization-aware merge:    dequantize(NF4(W)) + ΔW, stored as BF16
```

The export experiment therefore reconstructs the NF4 base, dequantizes it, and then merges the adapter. Preserving that effective base matters independently of the later GGUF quantization step.

<!-- BEGIN GENERATED merging -->

| Three-case diagnostic | N | Raw output agreement with NF4 reference | Contract valid | Exact match |
| --- | --- | --- | --- | --- |
| NF4 reference + adapter | 3 | 100.00% | 100.00% | 66.67% |
| Original BF16 base + adapter merged | 3 | 0.00% | 66.67% | 33.33% |
| Dequantized NF4 + adapter merged | 3 | 100.00% | 100.00% | 66.67% |

<!-- END GENERATED merging -->

Sources: the latest [NF4 reference diagnostic](../results/analysis/export-fidelity/reference-1798134655351136415.json), [conventional merge diagnostic](../results/analysis/export-fidelity/standard-1798134675476539012.json), and [dequantized merge diagnostic](../results/analysis/export-fidelity/dequantized-1798134742537793464.json). Earlier diagnostic runs are retained, including a conventional-merge run with a different routing score.

**Scope of evidence:** the direct conventional-versus-dequantized diagnostic used only sample indices 1, 31, and 75. The dequantized merge matched all three original raw outputs; this is preliminary evidence, not proof of numerical or full-dataset identity. In the subsequent [150-case BF16 export benchmark](../results/benchmarks/export-fidelity/greedy-v1/merged/metrics.json), raw and semantic output agreement with the NF4 reference were **92.67%**, routing accuracy was **79.33%**, and exact match was **68.67%**. llama.cpp BF16 then produced 78.67% routing accuracy. Export and runtime changes must each be evaluated rather than assumed behavior-preserving.

## 6. Limitations

1. **Small, synthetic-heavy evaluation.** Validation has 150 authored examples and test has 200; historical validation/test manifests mark labels as synthetic drafts. No independent adjudication or statistically supported generalization claim is established. The 200-example test set is not a reported final held-out result.
2. **Validation was reused during development.** Targeted data, checkpoint comparisons, export diagnostics, and quantization decisions were assessed against this validation set. Reported gains may overfit its scenario distribution.
3. **Operational reliability remains inadequate for autonomous actions.** The v2 model's 18/60 accepted false proceeds remain a substantive failure mode. Contract validity and JSON validity alone do not guarantee correct decisions.
4. **Annotation status needs care.** Historical generators could mark generated examples as human-reviewed. This extraction fixes new generation defaults; it preserves historical manifests as evidence and does not independently certify the recorded review statuses.
5. **Hardware and measurement limits.** Results come from one 6 GB laptop GPU, one main training seed, and sequential requests. No sustained concurrency, multi-device, thermal, confidence-interval, or production traffic study is included. Local generation and remote API latency scopes differ.
6. **Limited merge qualification.** The direct merge-method diagnostic has three cases, and full-set export agreement is below 100%. Quantization findings apply to this task/model/export/runtime combination.
7. **Artifact availability.** The public Hugging Face release provides the V2 adapter/Q8 GGUF, V1/V2 training data and shared validation as a notice-bearing derivative. Historical original hashes are preserved, but derivative file hashes differ. Raw review records and the held-out test remain excluded. GitHub contains source, manifests and metrics rather than model binaries or raw datasets. Historical package freezes are not a portable lockfile, and remote API snapshot availability can change.
8. **Integration scope.** Routes are advisory; the full Resolv application supplies authorization and action execution. The unfinished guardrail benchmark is excluded from this release because its policy dependency and qualification results are unavailable.

## 7. How to reproduce

### A. Inspect results and validate the standalone code

Python 3.12+ is required; use Python 3.12 for the historical CUDA/ML environment. From the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m pytest
python -m evaluation.summarize_results --check
# Regenerate CSV/Markdown tables and the marked README tables:
python -m evaluation.summarize_results
```

The table generator uses only the standard library and verifies SHA-256 hashes for all 77 bundled historical JSON artifacts. These steps do not download a model, require private data, or make API requests.

### B. Prepare an experiment environment and authorized inputs

Install a CUDA-compatible PyTorch 2.8.0 build appropriate to your machine; the recorded experiment used CUDA 12.8. Then install the experiment dependencies:

```bash
python -m pip install -e '.[experiment,test]'
```

Follow [data/README.md](../data/README.md) to sample public candidates, generate synthetic scenarios, review annotations, and build versioned splits. For exact historical reproduction, supply the authorized original files under `artifacts/resolv-edge/data/` and compare them with the bundled [v1](../results/data/sft_v1/manifest.json) and [v2](../results/data/sft_v2/manifest.json) hashes. Do not relabel unreviewed records simply to satisfy a builder.

The v2 validation SHA-256 is `c1696acbe7145995869ff6cb4cfbd4fa3f9888ca214ed3e05450e4a23482ee1d`; the v2 training SHA-256 is `ade9b3d9c6f4bd6682f0e652cda5f5c450d7f8c9488f76588dfc7ebf5dcb2ea2`. Regenerated annotations or corrected review statuses define a new dataset version if hashes differ.

### C. Train and benchmark the adapter

```bash
python -m training.train --mode smoke --dataset-version sft_v2 --run-name smoke-targeted-v2
python -m training.train --mode full --epochs 1 --dataset-version sft_v2 --run-name resolv-edge-v2-targeted
python -m evaluation.benchmark_adapter --run resolv-edge-v2-targeted --split validation --dataset-version sft_v2
python -m evaluation.benchmark_checkpoints --steps 100 125 150
```

See [training/README.md](../training/README.md) for settings and memory requirements. The recorded run names are used as default paths by later stages. Keep both v1 and v2 datasets available for the historical comparison scripts.

### D. Merge, export to GGUF, and evaluate serving

```bash
python -m serving.merge_adapter
python -m serving.merge_dequantized --variant reference
python -m serving.merge_dequantized --variant standard
python -m serving.merge_dequantized --variant dequantized --export
python -m evaluation.benchmark_export --variant reference
python -m evaluation.benchmark_export --variant merged
export LLAMA_CPP_DIR=/absolute/path/to/llama.cpp
bash serving/export_gguf.sh
bash serving/run_llamacpp.sh q8_0
# In another terminal with the same environment and working directory:
python -m evaluation.benchmark_llamacpp --variant q8_0
```

Repeat the server and benchmark steps for BF16, Q6_K, and Q4_K_M, stopping the previous server each time. [serving/README.md](../serving/README.md) documents llama.cpp build provenance, the Transformers service, and native throughput commands. Several scripts reject existing output directories; use a clean runtime artifact directory or archive prior runs before repeating them.

### E. Reproduce GPT comparisons and operational analysis

Export `OPENAI_API_KEY` and run the optional paid API commands in [evaluation/README.md](../evaluation/README.md). Those commands specify the tested snapshot, prompt variant, temperature, and structured-output mode. After generating all referenced model/API predictions:

```bash
python -m evaluation.analyze_failures
python -m evaluation.audit_operational
python -m evaluation.analyze_quantization
```

All new run outputs go to ignored `artifacts/resolv-edge/`; historical published snapshots remain under `results/`. To publish a new experiment, review/redact its per-example content, record hashes and methodology, and add a distinct result version before updating tables.

## Provenance and paper

This extraction preserves all discovered benchmark/analysis JSON files and training/export/data metadata, with source text removed from embedded per-example diagnostics. [results/provenance.json](../results/provenance.json) records source and bundled hashes; [MIGRATION.md](../MIGRATION.md) records source commits, module moves, fixes, and unavailable components. D2C remains the authoritative development workspace; this repository receives reviewed research releases.

[paper/](../paper/README.md) is reserved for the manuscript. Code/adapter distribution uses Apache-2.0; released data uses CDLA-Sharing-1.0, with upstream notices retained. Public availability does not imply a paper publication or establish independent annotation review.
