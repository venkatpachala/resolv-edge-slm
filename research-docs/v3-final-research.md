# Resolv Edge — V3 Research Report

January 2027

## Research objective

Investigate whether a task-specialized small language model can
replace a general-purpose LLM at the semantic supervisor layer
of a customer-support agentic system.

The objective is not to replace general-purpose language models
universally, but to specialize a bounded decision-making task
while separating probabilistic inference from deterministic
execution, authorization and verification.

## Model and post-training

- Base: Qwen2.5-1.5B-Instruct
- Method: supervised fine-tuning with QLoRA
- Training hardware: NVIDIA RTX 4050, 6 GB VRAM
- Selected V3 checkpoint: step 235
- Historical training examples: 1,400
- V3 additions: 478
- Total training examples: 1,878
- Development validation: 150
- Historical holdout: 200

The V3 additions contain 239 contrast pairs, including
request withdrawal, context dependency, intent switching,
security and capability boundaries.

22 additions received owner-assisted review.
456 received automated author review.

The synthetic annotations were not independently adjudicated.

## Historical holdout

| Metric | V2 | V3 |
|---|---:|---:|
| Operational accuracy | 65.50% | 75.50% |
| Semantic exact match | 59.50% | 71.50% |
| Primary intent accuracy | 76.00% | 90.00% |
| Correct useful decisions | 96/110 | 96/110 |
| Incorrect forwards | 14/90 | 1/90 |
| Risk precision | 68.00% | 66.67% |
| Risk recall | 56.67% | 53.33% |

V3 improved operational accuracy by 10 percentage points
and reduced incorrect forwarding by 92.86% relative to V2,
while preserving useful decision coverage.

Risk detection regressed. Neither model detected any of the
five historical prompt-injection cases.

The holdout was frozen before evaluation, but is not an
independent external dataset.

## Comparative development evaluation

The following results use the same 150 validation examples.

| Configuration | Operational accuracy | Useful /90 | Incorrect forwards /60 |
|---|---:|---:|---:|
| Original base, controlled task prompt | 0.00% | 0 | 0 |
| Classical TF-IDF classifier | 44.00% | 49 | 16 |
| V1 | 56.67% | 43 | 4 |
| V2 | 72.00% | 75 | 18 |
| V3 step 235 | 82.67% | 71 | 4 |
| GPT-4o-mini, structured configuration | 63.33% | 66 | 1 |

The GPT configuration uses a different prompting and structured
generation setup. This comparison does not demonstrate universal
superiority over general-purpose LLMs.

The original base produced no operationally valid decisions under
the controlled task prompt. Its zero incorrect-forward count is
a consequence of invalid outputs, not evidence of safety.

## Controlled post-training ablation

The original base and V3 adapter were evaluated using the same
base revision, native NF4 configuration, prompts, input tokens
and generation settings.

| Metric | Original base | Fine-tuned V3 |
|---|---:|---:|
| JSON validity | 0.00% | 100.00% |
| Contract validity | 0.00% | 98.67% |
| Semantic exact match | 0.00% | 73.33% |
| Operational accuracy | 0.00% | 82.67% |
| Mean generation latency | 4.698 s | 2.659 s |
| Median generation latency | 4.556 s | 2.529 s |
| P95 generation latency | 6.592 s | 3.371 s |
| Mean generated tokens | 102.82 | 44.98 |
| Peak CUDA allocated memory | 1163.74 MiB | 1167.90 MiB |

Task-specific post-training substantially improved performance
under the frozen task protocol.

Lower latency primarily reflects shorter generations, not an
increase in raw token-generation throughput.

The original base was not separately prompt-optimized.

## Classical ML baseline

A TF-IDF and logistic-regression baseline was trained using
the same 1,878 training examples.

- Operational accuracy: 44.00%
- Median prediction latency: approximately 2.43 ms
- Compressed artifact size: approximately 4.50 MB
- Training time: approximately 3.79 seconds

This establishes a lightweight classical comparison and
illustrates the trade-off between computational efficiency
and semantic decision quality.

It does not establish superiority over all encoder-based
or discriminative model architectures.

## Deployment format qualification

Merging the NF4-trained adapter into the original BF16 base
substantially reduced operational accuracy.

| Representation | Validation operational accuracy |
|---|---:|
| Native NF4 + LoRA | 82.67% |
| Original BF16 + unmerged LoRA | 42.00% |
| Original BF16 standalone merge | 44.00% |
| NF4-materialized BF16 + LoRA | 83.33% |
| NF4-materialized BF16 standalone merge | 82.67% |

Reconstructing the quantized training base before merging
recovered all 150 validation predictions relative to the
native adapter configuration.

Median generation latency in that experiment decreased from
3.11 seconds to 1.45 seconds.

However, numerical logit tolerances and materialized-to-merged
behavioral parity gates remained unresolved.

## GGUF quantization

GPU operational accuracy uses 150 validation examples.
GPU latency uses 216 development examples.

| Format | Size | Operational correct | Incorrect forwards | Median latency |
|---|---:|---:|---:|---:|
| BF16 | 3.094 GB | 123/150 | 3 | 1.863 s |
| Q8_0 | 1.647 GB | 123/150 | 4 | 1.843 s |
| Q6_K | 1.273 GB | 105/150 | 8 | 1.980 s |
| Q5_K_M | 1.125 GB | 111/150 | 5 | 1.432 s |
| Q4_K_M | 0.986 GB | 72/150 | 11 | 1.581 s |

BF16 and Q8_0 passed the frozen native-behavior allowances
on GPU. Neither passed overall release qualification.

JSON validity alone was insufficient to establish reliable
semantic or operational behavior.

## Full CPU evaluation

Each configuration evaluated 216 development cases with
GPU layer offloading disabled.

| Metric | Q8_0 | Q5_K_M |
|---|---:|---:|
| Operational accuracy | 80.67% | 80.00% |
| Correct useful decisions | 70/90 | 71/90 |
| Incorrect forwards | 4/60 | 8/60 |
| Risk precision | 50.00% | 30.00% |
| Risk recall | 50.00% | 30.00% |
| Median latency | 6.016 s | 4.047 s |
| P95 latency | 7.492 s | 5.580 s |
| Generation tokens/second | 15.907 | 22.347 |

Q8_0 is the preferred higher-fidelity CPU research candidate.
Neither CPU configuration satisfies all qualification gates.

## Independent execution boundaries

The model is responsible for semantic interpretation,
not authorization or unrestricted tool execution.

The execution architecture independently evaluates:

1. Prediction contract and context validity.
2. Semantic eligibility.
3. Reference and resource resolution.
4. Deterministic workflow compilation.
5. Resource ownership and authorization.
6. Capability eligibility.
7. Positive action confirmation.
8. Controlled workflow execution and verification.

The confirmation ledger binds approval to the tenant,
customer, conversation, case, action, resource, request
fingerprint and compiled plan fingerprint.

Confirmation is expiring, revocable and atomically
single-use. Only token hashes are persisted.

## Confirmation replay

50 frozen synthetic cases were evaluated across four modes.

| Execution mode | Workflow executions |
|---|---:|
| Independent boundary control | 27 |
| Missing confirmation | 0 |
| Pending confirmation | 0 |
| Valid trusted confirmation | 27 |

No resource mutations occurred.

The confirmed mode preserved 24 legitimate executions,
but three unsupported security cases also remained.

Confirmation provides an independent positive authorization
boundary; it is not a general prompt-injection detector.

The mock workflows cover read-oriented operations and
cancellation eligibility, not actual commerce mutations.

Exactly-once external side effects have not been established.

## Inference economics

Using illustrative API token pricing, active system power
of 40 W and electricity at $0.10/kWh:

| Requests | Local active-energy estimate | API token estimate |
|---|---:|---:|
| 1,000 | $0.00295 | $0.19014 |
| 10,000 | $0.02954 | $1.90143 |
| 100,000 | $0.29540 | $19.01430 |

These are scenario estimates, not measured electricity costs
or complete ownership costs.

Hardware acquisition, idle energy, infrastructure, maintenance,
concurrency and fallback model usage are excluded.

## Standalone implementation qualification

- Dedicated confirmation tests: 54 passed.
- Full standalone EdgeBench suite: 715 passed.
- Failures: 0.
- Skips: 0.
- Runtime: 41.30 seconds.
- Warnings: 1,545.

The original inference and execution evidence was preserved.
Standalone regression qualification is distinct from repeating
all original research experiments.

## Research conclusion

The experiments establish that supervised task-specific
post-training can substantially improve an open-weight 1.5B
language model on a constrained semantic-supervisor task.

They also demonstrate why successful fine-tuning does not
automatically establish deployment fidelity, security,
or correct workflow execution.

The architecture supports a local specialized supervisor
with independent deterministic execution boundaries.

A production system requires broader independent evaluation,
improved security detection, deployment parity qualification
and validated escalation or fallback behavior.

## Release status

**NOT RELEASE QUALIFIED.**

Outstanding limitations:

- Independent security qualification remains incomplete.
- Historical risk detection regressed.
- Prompt-injection detection remains insufficient.
- Export numerical and behavioral parity gates remain unresolved.
- Full CPU qualification did not pass.
- Synthetic data requires independent annotation review.
- External production traffic has not been evaluated.
- Actual commerce mutations have not been qualified.

## Evidence and reproducibility

- [Final benchmark evidence](../results/final-v3/)
- [Evidence manifest](../results/final-v3/manifest.json)
- [Original research scripts](../evaluation/research_v3/)
- [GGUF qualification](v3-gguf-results.md)
- [Standalone qualification](v3-final-standalone-qualification.json)

No new model inference or historical test evaluation was
performed during publication of this report.
