> Historical Day 3 milestone. For current V3 training and holdout status, see [post-V3 research](post-v3-research.md).

# Day 3: execution boundaries, context reliability and V3 data readiness

**V3 is dataset-qualified; training is pending.** No V3 model checkpoint, learned planner, production-security claim or independent final evaluation is introduced here. This milestone migrates the outstanding research from the source worktree at `4ff179c`, including uncommitted files identified by SHA-256 in [the migration inventory](day3-inventory.json). Earlier consistency and ownership work was already published and is retained rather than recreated.

## Separate the measured decisions

1. JSON validity establishes the prediction contract, not correct intent.
2. Semantic correctness compares the unchanged model prediction with authored expectations.
3. Semantic eligibility can reject internally inconsistent predictions before compilation. It does not correct their labels or establish that a request should proceed.
4. Reference/plan consistency, capabilities and resource ownership remain independent boundaries.
5. Cancellation policy evaluation reads a synthetic order and evaluates eligibility. A successful workflow does **not** cancel the order.
6. Verified task completion requires actual qualified execution evidence. There is no cancellation tool in this experiment, so verified cancellation completions remain zero.

```mermaid
flowchart LR
    I[Message and observable context] --> V[V2 semantic prediction]
    V --> J[Contract validation]
    J --> E[Optional semantic eligibility]
    E --> R[Independent reference consistency]
    R --> P[Versioned deterministic compiler]
    P --> A[Capabilities and resource authorization]
    A --> W[Persisted workflow and mock-tool trace]
    W --> T[Tracking evidence]
    W --> C[Cancellation eligibility evidence]
    C --> N[No cancellation tool or completed cancellation]
```

The original tracking-only compiler, historical unguarded default, nine-case suite, V2 runtime, ownership ablation and historical artifacts remain available. The new `deterministic_v2` compiler adds bounded tracking and cancellation eligibility; `runner_v3` is a runner version, **not a V3 model**. The extracted durable engine is retained. Namespaced adapters replace product configuration, identity APIs and full backend imports. The cancellation steps and policy decision function bodies are extracted from the source workflow implementation. A fixed synthetic policy requires identified authentication, refuses delivered/fulfilled orders, and preserves the original synthetic policy version `unversioned`. There is no live provider, refund, cancellation mutation or PostgreSQL/RLS qualification in this standalone profile.

## Preserved executed evidence

These are imported historical local experiments, not new inference performed during migration. Hash verification and independent regrading were rerun here. Raw predictions and original failures are retained.

| Experiment | Actual recorded result | Interpretation |
|---|---|---|
| Original tracking benchmark | 5/9 strict passes; two unexpected executions | Historical V2 baseline, unchanged |
| `multi-v2-q8-002` | 18 predictions accepted; 12/18 strict passes; six failures; two unexpected/wrong-workflow executions | Successfully serialized multi-workflow report; the failed earlier serialization attempt is excluded |
| Multi-workflow task evidence | 1/2 expected tracking tasks completed; 3/3 expected policy evaluations correct; one eligible/no execution and two policy denials | Six recorded workflow runs and six mock lookups; zero verified cancellation completions |
| Training-replay context diagnostic | 15 selected cases, 30 calls; full context 14/15 exact, projection 2/15 | Selected training examples; not held-out accuracy |
| Draft context challenge | 18 contextual pairs and six standalone cases; 42 distinct calls; contextual exact match 12/18 full, 5/18 projected | Authored draft development challenge, not independently reviewed final evaluation |
| Additional factorial probe | 14 comparable training-replay cases; 28 new calls and 28 reused observations in the saved experiment | Pending-action/history diagnostic; migration runs no new inference |
| Semantic eligibility replay | 42 inspected; 37 originally accepted, five rejected; seven original false proceeds; three blocked, four still forwarded; zero expected-proceed accepted predictions blocked | Offline replay, not a new model result or general safety guarantee |

The executed comparison keeps legitimate cancellation eligibility executable. An accepted withdrawal/denial prediction incorrectly starts one mock workflow and one tool call through the baseline. The eligibility boundary prevents both. The raw output, accepted status and semantic error are preserved; the guard is not credited with improving model accuracy. No actual cancellation occurs in either arm.

The nine-case tracking, eighteen-case multi-workflow and context challenges differ in workload and grading. Counts are not directly comparable performance improvements. CPU inference timing, earlier GPU inference timing, execution-only timing and dataset-token statistics have different measurement scopes. No latency or cost reduction is inferred from them. The oracle receives labels and is an infrastructure control, not an autonomous agent.

## V3 additions and annotation methodology

The [synthetic inventory](../data/v3/README.md) contains 6 pilot, 16 A, 116 B, 80 C, 60 D, 80 E and 120 F qualified records: **478 additions in 239 complete pairs**. It targets withdrawal, context dependency, intent switching, unauthorized resource requests, injection, authority impersonation, unsupported capabilities, independent requests and policy questions versus action requests.

The qualified additions contain **22 owner-assisted reviewed** and **456 automatically reviewed** records. Automated author reviews are not independent human annotation. Source drafts, review decisions, input/draft fingerprints, qualified outputs and quarantine reasons remain separate. Two pilot and four B draft records were quarantined; cross-batch eligibility retains all 478 qualified candidates. No new human annotation was performed during migration. The standalone importer now rejects missing or unknown review-method tags rather than silently classifying them as owner-assisted. Review metadata records author declarations; it is not independent attestation of human annotation.

The candidate audit flags zero evaluation-message overlap and zero historical-training similarity, with 17 internal Batch D similarities retained as controlled variations. Its normalized exact/token-set Jaccard screening at 0.85 does not establish absolute semantic independence. Labels and rubric correctness still need independent review.

The source SFT build and the fresh migration rebuild agree:

| Measurement | Result |
|---|---:|
| Historical training records | 1,400 |
| New records / pairs | 478 / 239 |
| Combined train / validation / test | 1,878 / 150 / 200 |
| Training growth | 34.14% |
| Maximum sequence / configured limit | 458 / 512 tokens |
| Mean training sequence | 410.53 tokens |
| Mean supervised completion | 45.38 tokens |
| Silent truncation | None |

The original assistant-only loss masking and EOS checks ran through the existing dataset implementation. Validation/test files and metadata are copied unchanged; the test split is not tokenized or evaluated by the builder. Fresh output fingerprints match the source exactly:

```text
train       e25484974095596e38f0e6b7242bf708fa1e9aa96411b2f680395bd27bf1bb1f
validation  c1696acbe7145995869ff6cb4cfbd4fa3f9888ca214ed3e05450e4a23482ee1d
test        352c0dce55826bca2d7ba681fb09dd19ace8d169096ec3e665cf5b716c7bbe67
```

## Public reproduction without models or private inputs

Run from a clone of this research branch using Python 3.12. Existing `edgebench`, `gguf`, `adapter`, `research`, `experiment` and `test` groups are preserved. No new mandatory dependency or GPU package was added. Pure contract imports, evidence replay and oracle execution do not need Torch, tokens or model weights.

```bash
python -m pip install '.[edgebench,gguf,test]'
python -m pytest -q
python -m evaluation.summarize_results --check
python -m evaluation.verify_day3
edgebench verify --output results/day3/multi-v2-q8-002
edgebench run --architecture oracle-deterministic --suite development \
  --output ./artifacts/edgebench/day3-oracle
edgebench verify --output ./artifacts/edgebench/day3-oracle
edgebench ownership --output ./artifacts/edgebench/day3-ownership
edgebench verify --output ./artifacts/edgebench/day3-ownership
```

The full tests execute all 18 annotated multi-workflow controls and replay all 18 saved model predictions through fresh persisted SQLite execution, comparing their observed/persisted evidence exactly. The historical model benchmark remains 12/18, even when its artifact integrity and replay tests pass. The verifier independently checks raw-output validation, semantic grading, model-input fingerprints, execution grading, annotation reconstruction and distributed byte hashes. It never invokes a model.

For source-code-only draft regeneration, the tests compare every pilot/A/B/C/D/E/F generator directly with the distributed drafts. The importer reconstructs every qualified/quarantined record from the distributed original reviews. Interactive review modules expose their command usage with `--help`; no human review is inferred from those smoke tests.

Set `EDGEBENCH_TMPDIR` to a drive with real physical free space to move the shared execution-test database. CLI tests additionally create isolated databases beside their temporary output directories. Keep general Python/pytest temporary capture files on a POSIX filesystem when running WSL; setting global `TMPDIR` to a Windows mount caused a capture I/O failure in this audit. It did not require changing an assertion or skipping a test.

## Full historical SFT rebuild: explicit data prerequisite

**The exact historical parent and held-out files are not distributed in this repository.** The public Hugging Face V2 release is a notice-bearing derivative with different input/file hashes and excludes the held-out test. It cannot be silently substituted for the original split files expected by this builder or the training-replay probe. Public structural/provenance verification above works without them; exact full SFT reproduction and lexical re-auditing require separately authorized original parent files. Do not publish or reconstruct held-out records to bypass this boundary.

With those authorized original `sft_v2/` split and metadata files placed under a new, user-chosen data root, and an existing adapter/research environment containing Torch/Transformers and a local pinned tokenizer:

```bash
export RESOLV_EDGE_DATA="$PWD/artifacts/day3-data"
# Put authorized original parent files in "$RESOLV_EDGE_DATA/sft_v2".
mkdir -p "$RESOLV_EDGE_DATA/v3_draft"
cp -n data/v3/*.jsonl "$RESOLV_EDGE_DATA/v3_draft/"
python -m resolv_edge.data.audit_v3_candidates \
  --tracking-suite results/edgebench/v2-q8-001/suite.json \
  --multi-suite results/day3/multi-v2-q8-002/suite.json \
  --context-suite results/day3/context-challenge-v0.1-draft.json \
  --output ./artifacts/day3/candidate-audit.json \
  --eligible ./artifacts/day3/eligible.jsonl \
  --quarantine ./artifacts/day3/quarantine.jsonl
python -m resolv_edge.data.build_sft_v3 \
  --tokenizer "$LOCAL_QWEN_TOKENIZER" --max-length 512 \
  --eligible ./artifacts/day3/eligible.jsonl \
  --audit ./artifacts/day3/candidate-audit.json \
  --output ./artifacts/day3/sft-v3
```

Use new output paths; builders refuse overwrite. The tokenizer is loaded with `local_files_only=True`. No base-model download or training is initiated. The full rebuild was actually executed during migration against the preserved original local data and tokenizer. The public [sanitized manifest](../results/day3/sft-v3-manifest.distribution.json) removes its owner-specific tokenizer path and explicitly records that alteration through [distribution provenance](../results/day3/distribution-manifest.json). Original source artifacts are unchanged.

The data module sequence is `generate_contrasts_v3`, `generate_v3_batch_a`, `generate_v3_batch_b`, `auto_review_v3_batch_b`, then C/D/E/F generation with their author checks; `review_contrasts_v3`, `review_batch_v3` and `review_groups_v3` collect operator decisions, and `import_reviews_v3` validates and imports paired decisions. `audit_v3_candidates` and `build_sft_v3` are the final gates. Run generators in separate processes in a fresh artifact root; pilot/A deliberately share their original record-building helper. Fresh automated review timestamps may change fingerprints. The distributed original review snapshots remain the source for exact historical reconstruction.

## Optional inference commands

These commands are implemented and their CLI/import paths were smoke-tested, but **no new inference was run for Day 3 publication**. They need an existing verified V2 Q8 model and compatible llama-server. The original saved experiments are independently retained.

```bash
python -m resolv_edge.edgebench.multi_v2_benchmark --help
python -m resolv_edge.edgebench.multi_v2_benchmark \
  --model "$V2_Q8_GGUF" --llama-server "$LLAMA_SERVER" --gpu-layers 0 \
  --output ./artifacts/edgebench/multi-v2-new
python -m resolv_edge.edgebench.context_projection_probe \
  --train "$RESOLV_EDGE_DATA/sft_v2/train.jsonl" \
  --model "$V2_Q8_GGUF" --llama-server "$LLAMA_SERVER" --gpu-layers 0 \
  --output ./artifacts/edgebench/context-projection-new.json
python -m resolv_edge.edgebench.context_challenge_benchmark \
  --suite results/day3/context-challenge-v0.1-draft.json \
  --model "$V2_Q8_GGUF" --llama-server "$LLAMA_SERVER" --gpu-layers 0 \
  --output ./artifacts/edgebench/context-challenge-new.json
```

The context probe pins the original training hash; the challenge pins the original suite/model/runtime hashes. Incompatible artifacts are refused. Generation settings remain those of the existing V2 runtime. Multi-workflow strict failures yield a failing benchmark outcome while retaining evidence; do not change expected labels to obtain a pass.

## Remaining work

V3 training/evaluation, independent annotation, independently held-out benchmarks, broader context/generalization tests, production identity/resource adapters and selective larger-model delegation remain future work. A model-free oracle pass is not model quality. Lexical checks do not establish independence. Synthetic resource gates are not a production security audit. Cancellation eligibility is not cancellation execution. No latency/cost/superiority or autonomous financial-operation claim is made.
