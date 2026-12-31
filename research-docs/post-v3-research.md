# Post-V2 research synchronization

V3 step 235 is a **research candidate**, not a qualified public GGUF release. V2 release behavior and existing evidence are preserved. The original held-out evaluation is now complete; this publication regrades saved predictions without new inference.

## Verified historical holdout (200 matched records)

| Metric | V2 final | V3 step 235 |
|---|---:|---:|
| Operational accuracy | 65.5% | 75.5% |
| Full semantic exact match | 59.5% | 71.5% |
| Intent accuracy | 76% | 90% |
| Incorrect forwarding | 14/90 | 1/90 |
| Correct useful decisions | 96/110 | 96/110 |

The predeclared operational improvement condition was met: operational accuracy increased and incorrect forwarding decreased. Useful-decision coverage was unchanged at 96/110. **Risk precision and recall regressed**, so no improved overall safety or production readiness claim follows. See the complete metrics, immutable source protocol and paired transitions in [the evidence directory](../results/post-v3/historical-test-001/). The manifest classifies the historical holdout as synthetic drafts, not independently reviewed production cases.

The primary candidate remains V3-235, adapter SHA256 `f3f7f62f96094999061e984e1bcccc32883772de05bd2aee77869b1f07b5222b`, Qwen/Qwen2.5-1.5B-Instruct revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, existing native NF4/BF16 inference. V2 comparator adapter SHA256 is `a0a4e9f9ede0d08fb39c5b39e4718caf361cdc891a384a55bbd34a7a950794ad`. V3-225 remains a development comparator, never a checkpoint selected using holdout outcomes.

## Development evidence and interpretation

The V3 training set contains **1,878 records**, including **478 additions**. Historical validation and test hashes were preserved. Annotation provenance remains mixed: human review, synthetic drafts, owner-assisted review and automated review. Dataset qualification does not make every annotation independently validated.

Validation favored V3-235 in operational accuracy and incorrect-forward reduction, at the cost of reduced useful-request coverage and worse risk precision/recall. V3-225 had better native security-routing results. Prompt-injection detection remains an unresolved weakness. The native context experiments also show substantial loss under historical context projection.

The six native execution configurations use **54 model generations and 108 execution replays**: V2 final, V3-225 and V3-235, each through Runner v2 and v3. Both runners retain consistency, capability, resource ownership and tool-boundary guards; Runner v2 is not unguarded. Runner v3 adds semantic eligibility. V3 checkpoints reached 14/18 strict passes with Runner v3; zero unexpected execution in this small suite does not establish general safety. Historical privacy-risk oracle incompatibility is preserved rather than relabeled. A completed cancellation workflow evaluates policy eligibility; it does **not** perform a business cancellation. Verified business cancellation completions remain zero.

Native-adapter results are not GGUF results. Day 3 context and multi-workflow GGUF evidence remains under `results/day3/` with its original labels. The new native evidence is under `results/post-v3/`. Fixture qualification is separately labeled and is not model evaluation.

## Offline reproduction and public evidence verification

From a clone of this repository (no personal checkout paths):

```bash
python -m pip install '.[edgebench,gguf,test]'
python -m pytest -q
python -m evaluation.verify_day3
python -m evaluation.verify_post_v3
```

Installation resolves ordinary package dependencies; verification requires no model downloads, GPU, paid API or training. The saved native replay parity tests execute only isolated SQLite and mock tools. Dataset pipeline tests likewise use fixtures or existing public synthetic records.

`results/post-v3/distribution-manifest.json` records original and distribution hashes for every copied artifact. Original manifests were verified **before** copying. Machine-local provenance paths were replaced with `<SOURCE_CHECKOUT>` or `<SOURCE_RESULTS>`, with those transformations explicitly flagged. Metrics, predictions, scenarios, prompt fingerprints and original checksums are unchanged. The source manifests retain original hashes and therefore are not rewritten to validate redacted report bytes. Use `evaluation.verify_post_v3` and the distribution manifest for packaged evidence. Original candidate protocol bytes remain checksummed; the archived source freeze is historical provenance, not a new runnable freeze for migrated source hashes.

The additional `security-failure-attribution.json` is an explicitly labeled **posthoc analysis of saved predictions**, with zero new inference. It verifies native security metrics and pairs V2 with both V3 candidates by scenario. No separate completed, qualified independent security-eligibility experiment was located in the supplied artifact roots; none is presented as completed. This distinction avoids turning a migration-derived diagnostic into an independent research result.

## Re-running inference (optional, not performed for migration)

The repository includes the native context/security/multi CLIs and frozen-test CLI. Use `python -m MODULE --help`. Place independently verified model artifacts under `artifacts/resolv-edge/models` and historical SFT files under `artifacts/resolv-edge/data`; model weights are deliberately excluded from Git. `RESOLV_EDGE_MODELS`, `RESOLV_EDGE_SELECTION_REPORT`, `RESOLV_EDGE_DATA` and `EDGEBENCH_DEVELOPMENT_EVIDENCE` provide explicit portable roots for the relevant tools. Default selection evidence is `results/post-v3/v3-checkpoint-selection-001/checkpoint-sweep-summary.json`.

A new historical evaluation requires a separately reviewed new freeze matching the portable source and existing locally supplied artifacts, e.g. `python -m resolv_edge.training.frozen_test freeze --output artifacts/reviewed-test-freeze`. Do not overwrite or reinterpret the archived pre-inference freeze. The frozen-test CLI supports exactly V2 final and V3-235, common strict scoring, no test-driven selection of V3-225, and the original research claim criteria. Its offline model loader fails when verified local artifacts are missing. These research commands do not expose production authority or invoke live commerce tools.

## Remaining V3 release requirements

No V3 model weights are claimed published to Hugging Face. This synchronization publishes code and lightweight evidence only; it does not verify a V3 public model repository. Before a V3 model release: verify weight ownership/licensing and checksums, package a reproducible native artifact, qualify export fidelity and every proposed GGUF quantization, benchmark latency/memory on supported hardware, resolve or explicitly bound risk-detection failures, expand independently reviewed security/context suites, document annotation limitations, and qualify installation/serving behavior. Production security, financial authorization, operational rollout and safety certification remain outside these experiments.

## Migration scope

See [the file inventory](post-v3-migration-inventory.json). Previously published portable planner v0.2, execution consistency, ownership/tool authorization, cancellation evidence, semantic eligibility, context diagnostics, V3 contrast review and builder modules were retained. New work adds native benchmark tooling, V3 training/evaluation selectors, frozen-test qualification and evidence, tests and offline regrading. No D2C backend directory, tenant settings, customer data, secrets, databases, weights, caches, accidental terminal files or unrelated paper changes are included.
