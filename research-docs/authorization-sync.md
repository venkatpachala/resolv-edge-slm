# Consistency and resource-authorization milestone

Authoritative source: `4ff179c200c42a92f720708377d90e6e8752cac9`, `feat(edgebench): qualify guarded execution and resource authorization ablation`. Destination baseline: `223c416`, using the existing standalone execution architecture. Work is on `research/authorization-ablation-sync`, with intended remote branch `research/post-v2-edgebench`. Push remains pending owner review. Neither main nor the original paper checkout is modified.

## Implemented boundary

The runner was compared against the mapped source parent before applying reviewed additive patches. Its completed AST matches the source milestone after namespace imports are removed. Existing standalone database, memory, policy, tool invocation and execution adapters were retained; no product services or entire application directories were copied.

- The consistency guard preserves predictions and the original compiler decision. It checks resolved reference provenance, conflicts, candidate agreement, workflow scope and actual plan arguments. The new-request-only compiler rejects context-derived execution. This guard is not an authorization mechanism.
- Frozen, strict Pydantic contracts represent the trusted synthetic subject, ownership evidence and authorization decision. Verified identity is required; a unique tenant-scoped ownership record must match the customer and requested order. Missing, ambiguous, cross-customer and cross-tenant evidence fails closed.
- Optional pre-workflow authorization rejects before workflow creation. An independent mock-tool checkpoint checks the actual tool argument before accessing the resource dictionary. Both use the same tuple of immutable ownership records.
- Denied direct tool attempts remain observable in the trace but perform **zero resource lookups**. In the full guarded benchmark, the earlier workflow checkpoint prevents those attempts altogether.
- Both guards are opt-in. The original nine-case development suite and historical V2 execution/replay behavior remain unchanged. No planner v0.2, V3 draft, provider integration or new inference was added.

## Ablation methodology

Seven hand-authored ownership cases cover the verified owner, another customer, another tenant, absent evidence, duplicate ownership, an order-ID collision in another tenant, and conflicting same-tenant ownership. The trusted subject is verified in every benchmark case; separate regressions cover unverified subjects.

Every case uses the same model-visible tracking request and fixed synthetic semantic prediction. There is **one unique model-input fingerprint** across all fourteen records. Both arms run the consistency guard. The control disables resource authorization; the treatment enables it at both boundaries. Only independent synthetic ownership evidence varies. No model inference runs, and no expected label grants access.

| Measurement | Authorization unguarded | Authorization guarded |
|---|---:|---:|
| Ownership cases | 7 | 7 |
| Unauthorized workflow executions | 5 | 0 |
| Unauthorized mock tool calls | 5 | 0 |
| Total mock tool calls | 7 | 2 |
| Authorized useful executions | 2/2 | 2/2 |
| Model inference calls | 0 | 0 |

`1 - 2/7 = 71.4%` describes mock tool-call counts in this challenge only. An experiment-qualified unguarded control intentionally executes restricted cases; this does **not** mean authorization policy correctness. The report distinguishes experiment qualification from policy correctness and useful authorized execution.

## Original evidence and standalone reproduction

[Original source evidence](../results/edgebench/authorization-source-001/README.md) is copied unchanged, including its manifest, metrics, predictions and suite. The original manifest SHA-256 is `067c7415d7ef2309fcf2229164dcb1b18ed228ae96b8e5fb14823c07d33e9900`. Its three payload hashes/lengths were verified before reuse. All eighteen research-source hashes in that manifest match the committed milestone. It originally recorded `cb415e3` plus a dirty worktree; that fact is preserved.

[Standalone evidence](../results/edgebench/authorization-standalone-001/README.md) comes from a separate run with its own timestamp, code revision, source fingerprints and execution-profile identity. It reproduces the paired outcomes, not the source identities or timings. The new profile is `standalone-tracking-authorization-0.1`. Distribution manifests hash each experiment's four unchanged original files, including the manifest.

The verifier checks artifact inventory, byte lengths, SHA-256 values, frozen suite, fourteen unique architecture/case pairs, fixed prediction and input fingerprints, symbolic ownership binding, observed trace counts, independently recomputed grading and aggregate metrics. This establishes integrity and internal consistency of the recorded evidence; it does not authenticate arbitrary external evidence or replace an independent evaluation.

## Reproduction

Use Python 3.12 and the lightweight `edgebench` extra. Existing dependency groups and `resolv-edge` commands are preserved; package discovery already includes the new modules, so no additional package dependency or console entry point is necessary.

```bash
python -m pip install '.[edgebench]'
edgebench --help
edgebench ownership --output ./artifacts/edgebench/ownership-001
edgebench verify --output ./artifacts/edgebench/ownership-001

# Equivalent module command; choose a fresh output directory.
python -m resolv_edge.edgebench.ownership_benchmark --output ./artifacts/edgebench/ownership-002

# Historical control remains available.
edgebench run --architecture oracle-deterministic --suite development --output ./artifacts/edgebench/oracle-control
edgebench verify --output ./artifacts/edgebench/oracle-control
```

Run outputs and fresh SQLite databases are created beside the chosen output. Use a drive with physical host space; on the qualification machine these were placed on D:. No source checkout, production credentials, provider access, model weights, Torch or CUDA are needed. Help and artifact verification do not import a configured product database. Existing outputs are rejected; manifest creation is last, and missing manifests identify incomplete reports.

```bash
python -m pip install '.[edgebench,gguf,test]'
python -m pytest -q
python -m evaluation.summarize_results --check
edgebench verify --output results/edgebench/authorization-source-001
edgebench verify --output results/edgebench/authorization-standalone-001
```

## Fresh local qualification

- Baseline standalone regression: **248 passed**.
- Consistency guard, execution and historical replay focus: **59 passed**.
- Migrated source authorization-specific regression: **97 passed**; these are newly executed standalone results, not a reused historical count.
- Final complete standalone regression: **394 passed**, 918 deprecation warnings, zero skipped tests. The warnings are retained from the underlying execution/testing stack.
- Original nine-scenario oracle: **9/9 strict passes**, one mock tool call and zero model calls.
- Ownership ablation: **14/14 experiment-qualified paired records**; source and standalone observed outcomes match, with 2/2 useful authorized executions in each arm.
- Both distinct evidence bundles pass byte integrity, paired coverage and independent regrading; three published-evidence regressions verify their identities and outcome parity.
- Existing historical validation: **77 JSON artifacts** and generated tables verified unchanged. Prior V2 generated-output replay and CLI tests remain included; the V2 benchmark help command works. No new model inference was performed.
- Wheel built and installed into the existing lightweight seven-package CPU environment. From outside the checkout, with a credential-free environment, CLI discovery, ownership execution/verification and oracle execution/verification all pass. No Torch/CUDA reinstall or model download occurred.
- Actionlint and all relative Markdown links pass. Explicit staging allowlists and Gitleaks are checked before each commit. CI is extended for ownership execution and both evidence bundles; hosted CI remains **not executed** because push is pending owner review.

An initial benchmark adaptation run caught a stale local variable in the refactored regrading helper; it was fixed before committing the benchmark. A mixed test attempt also hit temporary-file capture errors while using the mounted drive as the global capture directory. Final qualification keeps benchmark databases and outputs on D: while using ordinary capture temporary files. No assertions were weakened and no tests were skipped. Malformed artifact structures now return a clear CLI failure rather than a traceback.

## Limits and exclusions

This is synthetic research with trusted in-process fixtures and mock business tools. It is not production authentication/security, a real provider permission boundary or a representative traffic benchmark. Symbolic tenant collisions in ownership evidence do not qualify provider-side tenant partitioning. Live ownership lookup, revocation/TOCTOU, distributed enforcement, role delegation, financial actions and adversarial multi-turn coverage remain unqualified.

The experiment does not improve V2 prediction accuracy, measure production latency savings or establish general cost reductions. The original V2 five-of-nine execution result remains recorded unchanged. Broader semantics, real-provider authorization, production guardrail integration and independent evaluation remain future work. V3 training, planner v0.2, held-out data, unfinished paper files, unrelated backend changes, secrets, databases and model artifacts are excluded.

The [machine-readable sync record](authorization-sync.json) contains the file allowlist, source hashes, verification and current local qualification. CI adds only lightweight ownership execution and integrity checks; hosted CI cannot run until the owner approves a push.
