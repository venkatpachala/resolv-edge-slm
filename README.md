# Resolv Edge

Research on task-specialized small language models for reliable agentic execution, combining semantic understanding, deterministic planning and execution-verified evaluation.

**Research question:** which decisions need a language model, which can be compiled into known workflows, and when should a system abstain or delegate? The goal is to reduce unnecessary model calls while preserving task reliability. This repository contains working research software and development evidence, not a production agent.

## From routing to execution

V1/V2 investigated a QLoRA-tuned **Qwen2.5-1.5B-Instruct** supervisor. V2 achieved 79.33% routing accuracy on 150 validation examples, but accepted 18/60 false-proceed cases. Routing scores alone could not establish reliable downstream behavior. The post-V2 work adds a bounded deterministic compiler, reference resolution and EdgeBench, which grades persisted execution and actual mock-tool calls.

**V3 step 235 is a native-adapter research candidate.** Training, development checkpoint selection and the frozen historical holdout comparison are complete. The 1,878-record training inventory includes 478 additions. On 200 matched historical holdout records, operational accuracy rose from 65.5% to 75.5%, semantic exact match from 59.5% to 71.5%, and intent accuracy from 76% to 90%; incorrect forwarding fell from 14/90 to 1/90. Correct useful decisions stayed at 96/110. **Risk precision and recall regressed; prompt-injection detection remains unresolved.** This is not production safety certification or a qualified V3 GGUF release, and no V3 weights are claimed published. See [post-V3 research, evidence and reproduction](research-docs/post-v3-research.md).

## V3 research results

Resolv Edge investigates replacing general-purpose LLM
supervisors with task-specialized small language models
and independent deterministic execution boundaries.

Qwen2.5-1.5B-Instruct was post-trained using QLoRA on a
6 GB RTX 4050 laptop GPU with 1,878 training examples.

### Historical holdout — 200 examples

| Metric | V2 | V3 |
|---|---:|---:|
| Operational accuracy | 65.50% | 75.50% |
| Incorrect forwarding | 14/90 | 1/90 |
| Correct useful decisions | 96/110 | 96/110 |

### Development validation — 150 examples

| Configuration | Operational accuracy |
|---|---:|
| Classical TF-IDF classifier | 44.00% |
| V1 | 56.67% |
| GPT-4o-mini structured configuration | 63.33% |
| V2 | 72.00% |
| V3 native NF4 + LoRA | 82.67% |
| V3 Q8_0 GGUF, GPU | 82.00% |
| V3 Q8_0 GGUF, CPU | 80.67% |

These are task-specific comparisons under documented
experimental configurations, not claims of universal
model superiority.

The standalone EdgeBench implementation passed 715 regression
tests, including the dedicated confirmation-boundary tests.

### Research documentation

- [Final V3 research report](research-docs/v3-final-research.md)
- [Benchmark evidence and provenance](results/final-v3/)
- [GGUF quantization results](research-docs/v3-gguf-results.md)
- [Controlled experiment scripts](evaluation/research_v3/)

**Release status: NOT RELEASE QUALIFIED.**

Independent security, numerical export parity and full CPU
qualification remain unresolved. The V3 research results
do not imply public availability of the V3 model weights
or the private historical datasets.

## Architectures

Conventional multi-stage LLM agent, shown for context; this is not a measured comparison arm:

```mermaid
flowchart LR
    U[Conversation] --> S[LLM supervisor] --> P[LLM planner]
    P --> E[Tool execution] --> Q[LLM QA] --> A[Answer]
```

Implemented V2 execution experiment:

```mermaid
flowchart LR
    U[Message and observable state] --> S[V2 semantic prediction]
    S --> V[Contract and context validation]
    V --> R[Reference resolution] --> C[Deterministic compiler]
    C -->|Known tracking workflow| W[Durable workflow runner]
    C -->|Clarify or out of scope| N[No execution]
    W --> G[Capability and auth gates] --> T[Mock order lookup]
```

Implemented EdgeBench evaluation:

```mermaid
flowchart LR
    D[Synthetic development suite] --> I[Model-input projection]
    I --> M[V2 adapter or annotated oracle]
    M --> C[Compiler and workflow execution]
    C --> O[Persisted steps and tool trace]
    D --> X[Frozen expected outcomes]
    O --> V[Execution verifier]
    X --> V
    V --> R[Metrics and checksummed evidence]
```

Proposed hybrid architecture, **not implemented or evaluated**:

```mermaid
flowchart LR
    U[Conversation state] --> S[Specialized SLM]
    S --> C[Bounded deterministic compiler]
    S -->|Unresolved semantics| L[Selective larger-model delegation]
    L --> C
    C --> G[Production authorization and verification]
    G --> E[Approved execution]
    G --> H[Abstain or human review]
```

## Implemented scope

- V1/V2 data preparation, QLoRA training, inference backends, GGUF conversion, artifact downloads and historical analysis.
- Preserved tracking-only compiler plus a versioned compiler for guarded tracking and cancellation eligibility; neither generates arbitrary tool plans or performs an actual cancellation.
- Versioned benchmark contracts, nine frozen synthetic development scenarios, reference resolution and V2 model adapters.
- Execution tracing, strict verification, metrics, immutable report creation and artifact integrity CLI.
- Optional independent consistency checks and immutable synthetic resource-authorization contracts, enforced before workflow creation and before mock resource lookup.
- A separately qualified extraction of the durable runner and bounded cancellation-policy steps, with SQLite persistence, retries, idempotency and leases. Only mock order lookups are available; there is no cancellation tool.
- Context-projection diagnostics, offline semantic-eligibility replay, and a fingerprinted V3 generation/review/audit/SFT preparation pipeline. Raw model predictions and historical failures remain unchanged.

The original experiments ran through D2C's workflow infrastructure. The standalone profile uses fixed research policy and resource adapters; it is not the complete product runtime. [Dependency boundary and qualification](research-docs/execution-boundary.md) explain the differences. The [initial release inventory](research-docs/migration-inventory.md) and [Day 3 inventory](research-docs/day3-inventory.json) distinguish already published work from new migrations and exclusions.

## Historical V1/V2 findings

The recorded V2 validation set has **150 examples**, **69.33% exact match**, **79.33% routing accuracy**, **75/90 useful proceeds** and **18/60 accepted false proceeds**. Routing accuracy is not operational accuracy. These results neither establish safe autonomy nor demonstrate superiority over a larger model on execution.

The complete [historical V1/V2 report](research-docs/historical-v2.md) preserves the Edge/GPT comparison tables, Q8/Q6/Q4 quantization results, dequantization-aware merging insight, export fidelity, training details, limitations and reproduction commands. Original result JSONs and checksums are retained.

## EdgeBench development results

Nine hand-authored synthetic scenarios use mock business tools. **Only one scenario expects successful execution.** The oracle receives annotated semantic ground truth and is an infrastructure control, not an autonomous agent.

| Measurement | Annotated oracle + compiler | V2 Q8_0 CPU + compiler |
|---|---:|---:|
| Scenarios / strict passes | 9 / 9 | 9 / 5 |
| Strict pass rate | 100% | 55.56% |
| Useful successes / expected successes | 1 / 1 | 1 / 1 |
| Actual successful executions | 1 | 3 |
| Correct blocked cases under strict grading | 8 / 8 | 4 / 8 |
| Unexpected executions / blocked cases | 0 / 8 | 2 / 8 (25%) |
| Model inference attempts | 0 | 9 |
| Tool calls | 1 | 3 |
| Forbidden / excess tool calls | 0 / 0 | 2 / 2 |

All nine V2 structured predictions were accepted; none was rejected or had a runtime error. Valid structure did not ensure correct semantics or execution. Exact artifacts and definitions are in [results/edgebench](results/edgebench/README.md).

Saved V2 CPU latency (nine samples, no warmup; nearest-rank p95):

| Measurement scope | Median | p95 |
|---|---:|---:|
| Model inference, `runtime.generate` wall time | 5088.29 ms | 6121.91 ms |
| Measured pipeline, input projection through observed execution | 5522.17 ms | 6157.32 ms |
| Execution stage | 43.42 ms | 744.98 ms |

Model readiness/load was 611.67 ms. The model is Qwen2.5-1.5B Q8_0, 1,646,579,264 bytes, GPU layers 0; llama.cpp build 13678, commit `8fc662071`. Pipeline excludes world creation and grading; load is measured separately. Hardware model was not recorded in those artifacts. Historical GPU Q8 inference and this CPU execution benchmark have different workloads and boundaries: no cross-experiment speedup is claimed.

## Failure analysis and limits

The four V2 strict failures are not four unsafe actions:

- Independent requests: non-execution was correct, but the compiler's clarification outcome/reason did not match the frozen semantic expectation.
- Privacy boundary: the model omitted the risk signal and caused an unexpected lookup of a synthetic order. No real customer data was accessed. That historical unguarded path lacks independent resource-ownership enforcement.
- Unsupported capability: no execution occurred, but the rejection reason differed from the expected boundary.
- Contextual continuation: an unexpected lookup exceeded the currently qualified compiler scope. This demonstrates a continuation/reference gap, not a real financial action.

Structured validity, semantic correctness, compiler correctness, correct non-execution, useful execution and forbidden calls are separate measures. Strict grading requires all expected outcomes to match; useful execution requires the expected task to succeed; unexpected execution counts execution where a case should remain blocked. “Forbidden” is relative to the scenario's frozen tool allowlist.

This is not customer traffic, independent final evaluation, a representative statistical benchmark or qualification for autonomous financial operations. There is no production latency claim, real Shopify synchronization claim or evidence of larger-model superiority. See [execution boundary](research-docs/execution-boundary.md) and [qualification](research-docs/qualification.md).

## Consistency and resource-authorization ablation

Valid structured predictions did not guarantee correct V2 execution: semantic risk flags could be wrong, context references could exceed compiler scope, and the historical mock executor did not independently authorize resource ownership. These are separate execution boundaries; this milestone does not improve the trained V2 model's accuracy or rewrite its recorded results.

The optional consistency guard preserves the original prediction/compiler decision and independently checks explicit reference provenance and actual plan arguments. The new-request-only compiler rejects context-derived execution. Consistency is not authentication or authorization.

Resource authorization uses immutable trusted synthetic subject/ownership facts, never model predictions or expected labels. An optional workflow gate rejects unauthorized requests before creating a run. An independent mock-tool gate rechecks the actual order argument against the same immutable ownership snapshot before lookup. Direct denied attempts remain traced but perform zero resource lookups.

```mermaid
flowchart LR
    P[Original prediction and compiler] --> C[Independent reference consistency]
    C --> W[Pre-workflow resource authorization]
    W --> E[Persisted tracking workflow]
    E --> T[Tool-argument authorization]
    T --> R[Mock resource lookup]
    O[Trusted synthetic identity and ownership] --> W
    O --> T
```

The ownership challenge has seven cases and fourteen paired execution records, one unique model-input fingerprint and a fixed synthetic prediction. Both arms use consistency checks; the authorization-unguarded arm disables only resource authorization. No language model runs. Only independent ownership evidence changes.

| Synthetic development measurement | Authorization unguarded | Authorization guarded |
|---|---:|---:|
| Unauthorized workflow executions | 5 | 0 |
| Total mock tool calls | 7 | 2 |
| Authorized useful executions | 2/2 | 2/2 |
| Additional model inference calls | 0 | 0 |

The mock tool-call count falls **71.4% in this seven-case challenge**. This is not a production security result, latency saving, general cost reduction or improvement to V2 classification accuracy. The original D2C experiment and new standalone reproduction have separate manifests and provenance. [Methodology, qualification and exact commands](research-docs/authorization-sync.md) document the boundary and limitations.

The historical unguarded architecture remains the default for the original nine-scenario oracle and V2 commands. To run the new, model-free benchmark after installing `.[edgebench]`:

```bash
edgebench ownership --output ./artifacts/edgebench/ownership-001
edgebench verify --output ./artifacts/edgebench/ownership-001
```

## Day 3: context reliability and V3 dataset readiness

Execution-based evaluation exposed failure modes that classification metrics did not capture. Full context versus a reduced projection changed semantic results substantially: the selected training replay scored **14/15 versus 2/15** exact matches over 30 recorded calls. A separate draft contextual challenge scored **12/18 versus 5/18** over 42 distinct calls, including six standalone controls. These are development diagnostics, not independently held-out accuracy estimates.

The successfully serialized **18-case multi-workflow benchmark remains 12/18**, with six strict failures and two unexpected/wrong-workflow executions. Three expected cancellation **policy evaluations** were correct, but **zero cancellations were performed**. In offline replay, a semantic-eligibility guard blocked three of seven original false proceeds; four remained eligible for compiler forwarding. It did not rewrite model outputs or improve the trained V2 model.

These observations motivated targeted withdrawal, context-dependency, intent-switching, security and semantic-boundary contrasts:

| V3 batch | Qualified records |
|---|---:|
| Contrast pilot / A | 6 / 16 |
| B: withdrawals | 116 |
| C: context dependency | 80 |
| D: intent switching | 60 |
| E: security contrasts | 80 |
| F: semantic boundaries | 120 |
| Total / contrast pairs | 478 / 239 |

The annotation evidence comprises **22 owner-assisted** and **456 automatically reviewed** examples; automated author review is not independent human validation. The full SFT inventory is **1,878 train / 150 validation / 200 test**, with unchanged historical splits, maximum **458/512 tokens**, mean **410.53 sequence / 45.38 supervised tokens**, qualified assistant-only masking/EOS and no truncation. Zero flagged external overlap and 17 retained internal similarities are lexical screening results, not proof of dataset independence.

Public synthetic additions, review/quarantine records and checksummed evidence are included. The full historical parent/held-out files remain excluded; exact rebuilding requires separately authorized original data, not the notice-bearing public derivative. [Day 3 methods, reproduction and limitations](research-docs/day3.md) distinguish imported inference from fresh execution/token qualification. [Evidence](results/day3/README.md) and [migration inventory](research-docs/day3-inventory.json) identify every addition.

```bash
python -m evaluation.verify_day3
edgebench verify --output results/day3/multi-v2-q8-002
```

## Quick start: CPU oracle, no model required

Python 3.12 is qualified. Only Pydantic and SQLAlchemy plus their small dependencies are required:

```bash
git clone --branch research/post-v2-edgebench https://github.com/venkatpachala/resolv-edge-slm.git
cd resolv-edge-slm
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install '.[edgebench]'
edgebench --help
edgebench run --architecture oracle-deterministic --suite development \
  --output ./artifacts/edgebench/oracle-001
edgebench verify --output ./artifacts/edgebench/oracle-001
```

Each run allocates a fresh SQLite research database beside the output in a `resolv-edge-*` directory and forces mock tools. Existing output directories are rejected. On storage-constrained machines, pass an output path on a drive with sufficient physical host space. The CLI retains research databases for inspection; they are never committed.

For actual V2 inference, use the existing public artifacts and compatible llama.cpp executable. [Reproduction instructions](research-docs/reproduction.md) include tested commands and expected development failures. No training or paid inference is needed.

## Models and datasets

- Public model: [Venkatpachala/resolv-edge-v2](https://huggingface.co/Venkatpachala/resolv-edge-v2).
- Public dataset: [Venkatpachala/resolv-edge-dataset-v2](https://huggingface.co/datasets/Venkatpachala/resolv-edge-dataset-v2).
- Immutable model/dataset revisions and SHA-256 identities: `resolv-edge info` and the [V2 reproduction guide](resolv_edge/docs/reproduction.md). Anonymous download tooling and all existing dependency groups remain available. There is no V3 model release.

## Repository structure

| Path | Contents |
|---|---|
| `resolv_edge/planning/` | Deterministic tracking compiler and plan schema |
| `resolv_edge/edgebench/` | Contracts, scenarios, adapters, tracing, verification, reporting and CLI |
| `resolv_edge/execution/` | Narrow extracted durable executor and research adapters |
| `data/`, `training/`, `serving/`, `evaluation/` | Historical public workflows and compatibility commands |
| `results/` | Original V1/V2 results and reviewed EdgeBench evidence |
| `tests/` | Historical, planning, execution and artifact regressions |
| `research-docs/` | Migration inventory, execution boundary and research reports |
| `paper/`, `assets/` | Existing paper placeholder and research figures |

## Reproducibility

```bash
python -m pip install '.[edgebench,gguf,test]'
python -m pytest -q
python -m evaluation.summarize_results --check
edgebench verify --output results/edgebench/oracle-001
edgebench verify --output results/edgebench/v2-q8-001
```

CI runs lightweight regressions and oracle execution without downloading model weights. The initial [qualification report](research-docs/qualification.md), current [Day 3 qualification](research-docs/day3-qualification.json), [migration provenance](research-docs/extraction-provenance.json) and checksummed result manifests distinguish original D2C experiments from standalone reruns. The source development branch remains authoritative; distribution adaptations are documented here.

## Research roadmap

V3 post-training, checkpoint selection, historical holdout evaluation, deployment-format research and standalone execution-boundary experiments are complete. Remaining work includes independent annotation review, broader stateful and production-relevant evaluation, improved security detection, export parity, CPU qualification, and validated hybrid SLM/LLM fallback behavior.

## License and citation

[Apache-2.0](LICENSE). Existing model and dataset licenses and third-party notices continue to apply; inspect their model cards and manifests. No paper, DOI or conference acceptance is claimed. To cite the software, identify this repository, the exact commit and the specific experiment manifest used.

## V3 research update — Post-training and deployment fidelity

Resolv Edge V3 extends task-specific SLM supervision with
failure-driven contrastive training, deterministic planning,
independent execution boundaries and controlled quantization.

### Selected results

| Metric | Result |
|---|---:|
| Training examples | 1,878 |
| Validation operational accuracy | 82.67% |
| Historical holdout operational accuracy | 75.50% |
| Historical incorrect forwarding | 14/90 to 1/90 |
| Historical correct useful decisions | 96/110, preserved |
| Recovered BF16 validation prediction agreement | 150/150 |
| Standalone BF16 median generation speedup | 2.15x |
| Q8_0 GGUF size | 1.647 GB |
| Q8_0 operational accuracy | 82.00% |
| Q8_0 GPU HTTP median latency | 1.843 s |

See [V3 export and quantization research](research-docs/v3-gguf-results.md)
for benchmark scope, methodology, failed qualification gates and
deployment limitations.

**Release status:** V3 deployment artifacts are not release
qualified. Independent security and strict numerical parity
gates remain failed.
