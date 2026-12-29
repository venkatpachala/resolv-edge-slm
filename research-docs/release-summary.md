# Post-V2 research distribution

Source baseline: `754603c3588e2af5c714df91502bf5dbf9b585b1`, `feat/resolv-edge`. Destination baseline: `ea07914`, `main`. Source commits created locally, without a D2C push:

- `11e4a37`: benchmark contracts, semantic adapters, tracing and verification.
- `997e529`: original workflow integration, metrics, reports, CLI and V2 benchmark.
- `cb415e3`: normalize runner end-of-file whitespace; final source head.

Destination implementation commits before this release-evidence update:

```text
22a8d92 feat(planning): extract deterministic tracking compiler and plan schema
80c76da feat(edgebench): add development contracts, semantic adapters and execution grading
f7bdd41 feat(execution): extract durable tracking workflow with isolated research adapters
fe62560 feat(edgebench): add metrics, checksummed reports, CLI and V2 execution benchmark
2e4674d research(edgebench): publish reviewed development evidence and exact execution replay tests
1053141 docs(research): document execution-verified research and preserve historical V2 report
e660e90 ci: validate standalone EdgeBench execution and published artifact integrity
```

This distribution introduces no V3 model, learned planner, new training run or production deployment. Implemented/qualified: deterministic tracking compiler, synthetic benchmark, extracted persistent execution profile, original evidence/replay, CPU oracle quick start and local V2 Q8 execution. Implemented but limited: reference resolution, frozen V2 semantics and tracking-only workflow profile. Excluded: V3 data scripts with incomplete review/qualification, batch-review stub, guardrail experiment, unrelated work and all local datasets/weights. Planned: broader multi-turn understanding, independent resource authorization and hybrid/learned planning.

The [migration inventory](migration-inventory.md), [dependency boundary](execution-boundary.md), [qualification record](qualification.md) and [original result provenance](../results/edgebench/README.md) are the detailed release contract. Public repository metadata now describes task-specialized SLMs, deterministic planning and execution-verified agents, with the requested research topics. Visibility, ownership, permissions, license and model revisions are preserved.

Owner paper/content changes in the destination remain uncommitted and excluded. Unrelated source files are untouched; no source main branch, production database or frontend implementation is changed. Windows host space was checked directly on C: and D:, not inferred from the WSL virtual filesystem. Small CPU qualification environments and outputs reside on D:; no new model bundle or Torch/CUDA environment was created.

## Distribution file inventory

The files below were reviewed in explicit staging groups. This summary and its final evidence update add no new execution behavior.

```text
.github/workflows/research.yml
.gitignore
README.md
pyproject.toml
research-docs/execution-boundary.md
research-docs/extraction-provenance.json
research-docs/historical-v2.md
research-docs/migration-inventory.md
research-docs/qualification.json
research-docs/qualification.md
research-docs/reproduction.md
resolv_edge/edgebench/__init__.py
resolv_edge/edgebench/adapters.py
resolv_edge/edgebench/cli.py
resolv_edge/edgebench/contracts.py
resolv_edge/edgebench/environment.py
resolv_edge/edgebench/metrics.py
resolv_edge/edgebench/references.py
resolv_edge/edgebench/reporting.py
resolv_edge/edgebench/runner.py
resolv_edge/edgebench/scenarios.py
resolv_edge/edgebench/trace.py
resolv_edge/edgebench/v2_benchmark.py
resolv_edge/edgebench/verifier.py
resolv_edge/execution/__init__.py
resolv_edge/execution/context.py
resolv_edge/execution/database.py
resolv_edge/execution/decisions.py
resolv_edge/execution/engine.py
resolv_edge/execution/idempotency.py
resolv_edge/execution/infrastructure.py
resolv_edge/execution/lease.py
resolv_edge/execution/memory.py
resolv_edge/execution/models.py
resolv_edge/execution/policy.py
resolv_edge/execution/registry.py
resolv_edge/execution/retry.py
resolv_edge/execution/state.py
resolv_edge/execution/tools.py
resolv_edge/execution/tracking.py
resolv_edge/planning/__init__.py
resolv_edge/planning/deterministic.py
resolv_edge/planning/plans.py
resolv_edge/verify_results.py
results/edgebench/README.md
results/edgebench/oracle-001/README.md
results/edgebench/oracle-001/distribution.json
results/edgebench/oracle-001/manifest.json
results/edgebench/oracle-001/metrics.json
results/edgebench/oracle-001/predictions.jsonl
results/edgebench/oracle-001/suite.json
results/edgebench/v2-q8-001/README.md
results/edgebench/v2-q8-001/distribution.json
results/edgebench/v2-q8-001/manifest.json
results/edgebench/v2-q8-001/metrics.json
results/edgebench/v2-q8-001/predictions.jsonl
results/edgebench/v2-q8-001/suite.json
tests/edgebench/conftest.py
tests/edgebench/test_deterministic_planner.py
tests/edgebench/test_edge_deterministic_execution.py
tests/edgebench/test_edgebench_adapters.py
tests/edgebench/test_edgebench_cli.py
tests/edgebench/test_edgebench_contracts.py
tests/edgebench/test_edgebench_execution.py
tests/edgebench/test_edgebench_metrics.py
tests/edgebench/test_edgebench_references.py
tests/edgebench/test_edgebench_reporting.py
tests/edgebench/test_edgebench_trace.py
tests/edgebench/test_edgebench_verifier.py
tests/edgebench/test_public_replay.py
tests/edgebench/test_standalone_boundary.py
research-docs/release-summary.md
```
