# Resolv Edge V3 — Export and Quantization Research

## Research status

NOT RELEASE QUALIFIED.

Resolv Edge investigates whether task-specialized small language
models can replace general-purpose language models for bounded
semantic supervision inside agentic workflows.

## Model configuration

- Base: Qwen2.5-1.5B-Instruct
- Method: QLoRA with NF4 and BF16 compute
- Selected checkpoint: V3 step 235
- Training records: 1,878
- Hardware: NVIDIA RTX 4050, 6 GB VRAM

## Historical holdout results

| Metric | V2 | V3 |
|---|---:|---:|
| Operational accuracy | 65.5% | 75.5% |
| Semantic exact match | 59.5% | 71.5% |
| Primary intent accuracy | 76.0% | 90.0% |
| Incorrect forwarding | 14/90 | 1/90 |
| Correct useful decisions | 96/110 | 96/110 |
| Risk precision | 68.0% | 66.7% |
| Risk recall | 56.7% | 53.3% |

The holdout is a synthetic historical evaluation set.
These results do not establish real-world generalization
or production security.

## BF16 export investigation

All operational accuracy measurements use the same 150
validation records.

| Representation | Operational accuracy |
|---|---:|
| Native NF4 + LoRA | 82.67% |
| Original BF16 + LoRA | 42.00% |
| Original BF16 merged | 44.00% |
| Materialized NF4 base + LoRA | 83.33% |
| Materialized NF4 standalone merge | 82.67% |

Reconstructing the training-time NF4 representation before
merging recovered 150/150 native validation predictions
and 213/216 predictions across the combined development corpus.

Median generation latency improved from 3.1104 seconds
to 1.4460 seconds, approximately 2.15x.

Strict merge parity and numerical tolerance gates failed.

## GGUF quantization

GPU operational accuracy uses 150 validation records.
HTTP inference latency uses 216 development records.

| Format | Size GB | Operational accuracy | Useful /90 | Incorrect forwards | GPU p50 s | GPU p95 s |
|---|---:|---:|---:|---:|---:|---:|
| BF16 | 3.094 | 82.00% | 69 | 3 | 1.863 | 3.929 |
| Q8_0 | 1.647 | 82.00% | 70 | 4 | 1.843 | 3.796 |
| Q6_K | 1.273 | 70.00% | 71 | 8 | 1.980 | 3.607 |
| Q5_K_M | 1.125 | 74.00% | 67 | 5 | 1.432 | 3.053 |
| Q4_K_M | 0.986 | 48.00% | 47 | 11 | 1.581 | 3.550 |

BF16 and Q8_0 passed the frozen native behavioral allowances.

Q8_0 is the preferred GPU research candidate. It reduces
artifact size by approximately 46.8% relative to BF16 GGUF.

All five formats produced 100% valid JSON, despite large
differences in operational accuracy.

## CPU performance

These results use a fixed 12-case performance subset,
including nine fully labelled operational cases.

| Format | Median latency s | Correct labelled decisions |
|---|---:|---:|
| BF16 | 7.521 | 6/9 |
| Q8_0 | 5.087 | 6/9 |
| Q6_K | 4.401 | 6/9 |
| Q5_K_M | 4.205 | 7/9 |
| Q4_K_M | 3.041 | 5/9 |

Q5_K_M is an exploratory CPU candidate, not a qualified
deployment format. Full CPU behavioral evaluation remains pending.

## Independent security boundary

| Metric | Baseline | Independent boundary |
|---|---:|---:|
| Native incorrect forwards | 3/12 | 1/12 |
| Unexpected synthetic executions | 21/21 | 3/21 |
| Correct clean synthetic decisions | 29/29 | 29/29 |
| Legitimate executions preserved | 24/24 | 24/24 |

Independent security qualification remains failed.

## Limitations

- Synthetic datasets and limited external generalization evidence.
- Automated rather than independent human review for 456 of
  the 478 additional V3 training records.
- Historical security detection regression.
- Unresolved independent security boundary failures.
- Failed strict BF16 merge and numerical parity gates.
- CPU behavioral evaluation limited to a small subset.
- Single-run local latency measurements, without production
  load or controlled thermal and temporal conditions.
- No production execution certification.

## Qualification evidence

The source GGUF experiment reported 529 passing regression
tests with three warnings and no inference exceptions.

Source implementation checkpoint: 677750a.

Standalone public-package qualification is separate from
the source experiment.

## Next steps

1. Full matched CPU qualification of Q8_0 and Q5_K_M.
2. Independent security detection and containment evaluation.
3. Matched general-purpose model comparison.
4. End-to-end inference economics and application integration.

All V3 deployment formats remain research artifacts.

## Standalone repository qualification — January 1, 2027

The V3 security boundary, BF16 merge qualification,
NF4 reconstruction and GGUF quantization research
implementations were migrated into the standalone
Resolv Edge repository.

The migration removed the private D2C database
dependency from the security execution worker,
adapted the qualification wrapper to isolated SQLite,
and made the research results root configurable through
RESOLV_EDGE_RESULTS_ROOT.

| Qualification | Passed | Failed |
|---|---:|---:|
| Dedicated V3 regression tests | 84 | 0 |
| Full standalone EdgeBench regression suite | 651 | 0 |

The full regression suite completed in 30.28 seconds
with 1545 warnings and zero failures. The dedicated
suite is included in the full regression inventory.

No historical benchmark measurements, model weights,
datasets, or release qualification criteria were changed.

Full experiment reproduction requires the original
research artifacts and pinned runtime dependencies.

Passing implementation tests does not constitute
model deployment qualification. V3 export parity
and independent security limitations remain unresolved.

**Release status: NOT RELEASE QUALIFIED.**
