# Post-V2 migration inventory

> Historical initial post-V2 inventory. The [Day 3 migration](day3.md) now qualifies the formerly excluded V3 pipeline and adds multi-workflow/context research; see its [current file inventory](day3-inventory.json). The original release record below is retained.
Source baseline: `754603c3588e2af5c714df91502bf5dbf9b585b1` on `feat/resolv-edge`; destination baseline: `ea07914` on `main`. Source had untracked research implementations; destination had modified paper documentation and untracked paper/content assets. Owner files are excluded from staging and preserved by local hash checks. Complete private audit snapshots are retained outside Git. No product main branch is changed.

This is an explicit allowlist, not a directory mirror. Core source qualification: **177 passed** in a fresh isolated SQLite database with mock business tools. Publication qualification of adapted files is recorded separately.

| Source | Destination | Dependencies / purpose | Qualification / exclusion reason | Publish | Adaptation | Private / local |
|---|---|---|---|---|---|---|
| resolv_edge/planning/__init__.py | resolv_edge/planning/__init__.py | Pydantic / standard library; optional runtime/execution imports as described below | 177 combined source tests passed | yes | false | no |
| resolv_edge/planning/deterministic.py | resolv_edge/planning/deterministic.py | ExecutionPlan schema | 177 combined source tests passed | yes | true | no |
| resolv_edge/edgebench/__init__.py | resolv_edge/edgebench/__init__.py | Pydantic / standard library; optional runtime/execution imports as described below | 177 combined source tests passed | yes | false | no |
| resolv_edge/edgebench/adapters.py | resolv_edge/edgebench/adapters.py | Pydantic / standard library; optional runtime/execution imports as described below | 177 combined source tests passed | yes | false | no |
| resolv_edge/edgebench/cli.py | resolv_edge/edgebench/cli.py | Pydantic / standard library; optional runtime/execution imports as described below | 177 combined source tests passed | yes | false | no |
| resolv_edge/edgebench/contracts.py | resolv_edge/edgebench/contracts.py | Pydantic / standard library; optional runtime/execution imports as described below | 177 combined source tests passed | yes | false | no |
| resolv_edge/edgebench/environment.py | resolv_edge/edgebench/environment.py | SQLAlchemy, isolated execution extraction | 177 combined source tests passed | yes | true | no |
| resolv_edge/edgebench/metrics.py | resolv_edge/edgebench/metrics.py | Pydantic / standard library; optional runtime/execution imports as described below | 177 combined source tests passed | yes | false | no |
| resolv_edge/edgebench/references.py | resolv_edge/edgebench/references.py | Pydantic / standard library; optional runtime/execution imports as described below | 177 combined source tests passed | yes | false | no |
| resolv_edge/edgebench/reporting.py | resolv_edge/edgebench/reporting.py | Pydantic / standard library; optional runtime/execution imports as described below | 177 combined source tests passed | yes | false | no |
| resolv_edge/edgebench/runner.py | resolv_edge/edgebench/runner.py | SQLAlchemy, isolated execution extraction | 177 combined source tests passed | yes | true | no |
| resolv_edge/edgebench/scenarios.py | resolv_edge/edgebench/scenarios.py | Pydantic / standard library; optional runtime/execution imports as described below | 177 combined source tests passed | yes | false | no |
| resolv_edge/edgebench/trace.py | resolv_edge/edgebench/trace.py | Pydantic / standard library; optional runtime/execution imports as described below | 177 combined source tests passed | yes | false | no |
| resolv_edge/edgebench/v2_benchmark.py | resolv_edge/edgebench/v2_benchmark.py | Pydantic / standard library; optional runtime/execution imports as described below | 177 combined source tests passed | yes | false | no |
| resolv_edge/edgebench/verifier.py | resolv_edge/edgebench/verifier.py | Pydantic / standard library; optional runtime/execution imports as described below | 177 combined source tests passed | yes | false | no |
| tests/resolv_edge/test_edgebench_adapters.py | tests/edgebench/test_edgebench_adapters.py | pytest; isolated execution fixtures where applicable | 177 combined source tests passed | yes | workflow tests: namespace and fixture adaptation | no |
| tests/resolv_edge/test_edgebench_cli.py | tests/edgebench/test_edgebench_cli.py | pytest; isolated execution fixtures where applicable | 177 combined source tests passed | yes | workflow tests: namespace and fixture adaptation | no |
| tests/resolv_edge/test_edgebench_contracts.py | tests/edgebench/test_edgebench_contracts.py | pytest; isolated execution fixtures where applicable | 177 combined source tests passed | yes | workflow tests: namespace and fixture adaptation | no |
| tests/resolv_edge/test_edgebench_metrics.py | tests/edgebench/test_edgebench_metrics.py | pytest; isolated execution fixtures where applicable | 177 combined source tests passed | yes | workflow tests: namespace and fixture adaptation | no |
| tests/resolv_edge/test_edgebench_references.py | tests/edgebench/test_edgebench_references.py | pytest; isolated execution fixtures where applicable | 177 combined source tests passed | yes | workflow tests: namespace and fixture adaptation | no |
| tests/resolv_edge/test_edgebench_reporting.py | tests/edgebench/test_edgebench_reporting.py | pytest; isolated execution fixtures where applicable | 177 combined source tests passed | yes | workflow tests: namespace and fixture adaptation | no |
| tests/resolv_edge/test_edgebench_trace.py | tests/edgebench/test_edgebench_trace.py | pytest; isolated execution fixtures where applicable | 177 combined source tests passed | yes | workflow tests: namespace and fixture adaptation | no |
| tests/resolv_edge/test_edgebench_verifier.py | tests/edgebench/test_edgebench_verifier.py | pytest; isolated execution fixtures where applicable | 177 combined source tests passed | yes | workflow tests: namespace and fixture adaptation | no |
| tests/resolv_edge/test_deterministic_planner.py | tests/edgebench/test_deterministic_planner.py | pytest; isolated execution fixtures where applicable | 177 combined source tests passed | yes | workflow tests: namespace and fixture adaptation | no |
| tests/workflows/test_edge_deterministic_execution.py | tests/edgebench/test_edge_deterministic_execution.py | pytest; isolated execution fixtures where applicable | 177 combined source tests passed | yes | workflow tests: namespace and fixture adaptation | no |
| tests/workflows/test_edgebench_execution.py | tests/edgebench/test_edgebench_execution.py | pytest; isolated execution fixtures where applicable | 177 combined source tests passed | yes | workflow tests: namespace and fixture adaptation | no |
| resolv_edge/data/generate_contrasts_v3.py | excluded | local draft datasets / human review | No dedicated regressions; relies on local historical split/review files; semantic and leakage qualification pending | no | not migrated | retain locally; raw split/review data excluded |
| resolv_edge/data/generate_v3_batch_a.py | excluded | local draft datasets / human review | No dedicated regressions; relies on local historical split/review files; semantic and leakage qualification pending | no | not migrated | retain locally; raw split/review data excluded |
| resolv_edge/data/import_reviews_v3.py | excluded | local draft datasets / human review | No dedicated regressions; relies on local historical split/review files; semantic and leakage qualification pending | no | not migrated | retain locally; raw split/review data excluded |
| resolv_edge/data/review_batch_v3.py | excluded | local draft datasets / human review | Incomplete: imports only, no review command or implementation | no | not migrated | retain locally; raw split/review data excluded |
| resolv_edge/data/review_contrasts_v3.py | excluded | local draft datasets / human review | No dedicated regressions; relies on local historical split/review files; semantic and leakage qualification pending | no | not migrated | retain locally; raw split/review data excluded |
| resolv_edge/data/validate_contrasts_v3.py | excluded | local draft datasets / human review | No dedicated regressions; relies on local historical split/review files; semantic and leakage qualification pending | no | not migrated | retain locally; raw split/review data excluded |
| edgebench-results/oracle-001/manifest.json | results/edgebench/oracle-001/manifest.json | synthetic development artifacts | original SHA-256 and byte sizes verified | reviewed; original bytes unchanged | added distribution manifest; originals unmodified | no held-out records allowed |
| edgebench-results/oracle-001/metrics.json | results/edgebench/oracle-001/metrics.json | synthetic development artifacts | original SHA-256 and byte sizes verified | reviewed; original bytes unchanged | added distribution manifest; originals unmodified | no held-out records allowed |
| edgebench-results/oracle-001/predictions.jsonl | results/edgebench/oracle-001/predictions.jsonl | synthetic development artifacts | original SHA-256 and byte sizes verified | reviewed; original bytes unchanged | added distribution manifest; originals unmodified | no held-out records allowed |
| edgebench-results/oracle-001/suite.json | results/edgebench/oracle-001/suite.json | synthetic development artifacts | original SHA-256 and byte sizes verified | reviewed; original bytes unchanged | added distribution manifest; originals unmodified | no held-out records allowed |
| edgebench-results/v2-q8-001/manifest.json | results/edgebench/v2-q8-001/manifest.json | synthetic development artifacts | original SHA-256 and byte sizes verified | reviewed; original bytes unchanged | added distribution manifest; originals unmodified | no held-out records allowed |
| edgebench-results/v2-q8-001/metrics.json | results/edgebench/v2-q8-001/metrics.json | synthetic development artifacts | original SHA-256 and byte sizes verified | reviewed; original bytes unchanged | added distribution manifest; originals unmodified | no held-out records allowed |
| edgebench-results/v2-q8-001/predictions.jsonl | results/edgebench/v2-q8-001/predictions.jsonl | synthetic development artifacts | original SHA-256 and byte sizes verified | reviewed; original bytes unchanged | added distribution manifest; originals unmodified | no held-out records allowed |
| edgebench-results/v2-q8-001/suite.json | results/edgebench/v2-q8-001/suite.json | synthetic development artifacts | original SHA-256 and byte sizes verified | reviewed; original bytes unchanged | added distribution manifest; originals unmodified | no held-out records allowed |

## Dependency boundary

The compiler needs only the original ExecutionPlan schema. The original EdgeBench runner reaches the product workflow engine, database/session models, memory service, capabilities, policy loader, tool registry, outbox and execution leases. The distribution extracts the durable runner, leases, idempotency, retry/state and order-status step functions under `resolv_edge.execution`. It supplies an isolated SQLite schema, synthetic world factory, fixed identified-auth tracking policy and persisted capability adapter. Only order-status is registered; no commerce client, production credentials, product authentication API, PostgreSQL RLS, YAML tenant contract loader, background outbox delivery or refund/cancellation implementation is distributed. This is a separately qualified research execution profile, not the entire product runtime. Exact extraction provenance and differences are recorded in `execution-boundary.md`.

## Other exclusions

- Unrelated backend release documentation, accidental shell-named files, untracked legacy test fragments and `benchmark_guardrails.py`: outside the reviewed release scope; no supporting qualification for that benchmark.
- All customer documents, local datasets/splits, human review files, held-out records, database files, cached weights, virtual environments and logs.
- Destination paper drafts, plots, document exports, `content/` and existing untracked `docs/`: owner work, not part of this migration.
- Learned planning, hybrid delegation, independent resource-ownership enforcement and V3 training: future work, no implementation claim.

## Extracted support files and new distribution files

| Source | Destination | Purpose / dependency | Publication and qualification |
|---|---|---|---|
| `orchestration/plans.py` | `resolv_edge/planning/plans.py` | unchanged ExecutionPlan and nested schemas | Allowlisted, adapted, standalone regression and replay qualified |
| `workflows/engine.py` | `resolv_edge/execution/engine.py` | whole module; namespace adaptation | Allowlisted, adapted, standalone regression and replay qualified |
| `workflows/context.py` | `resolv_edge/execution/context.py` | whole module; namespace adaptation | Allowlisted, adapted, standalone regression and replay qualified |
| `workflows/idempotency.py` | `resolv_edge/execution/idempotency.py` | whole module; namespace adaptation | Allowlisted, adapted, standalone regression and replay qualified |
| `workflows/retry.py` | `resolv_edge/execution/retry.py` | whole module; namespace adaptation | Allowlisted, adapted, standalone regression and replay qualified |
| `workflows/state.py` | `resolv_edge/execution/state.py` | whole module; namespace adaptation | Allowlisted, adapted, standalone regression and replay qualified |
| `workflows/lease.py` | `resolv_edge/execution/lease.py` | whole module; namespace adaptation | Allowlisted, adapted, standalone regression and replay qualified |
| `db/models.py` | `resolv_edge/execution/models.py` | exact named ORM class extraction: SessionRow, CaseRow, MessageRow, PlatformTenantRow, WorkflowRunRow, WorkflowStepRow, HumanTaskRow, ExecutionLeaseRow, OutboxRow | Allowlisted, adapted, standalone regression and replay qualified |
| `workflows/definitions/common.py` | `resolv_edge/execution/tracking.py` | exact extraction of decision_payload, _auth_for_step, assert_auth, fetch_order; import adaptation only | Allowlisted, adapted, standalone regression and replay qualified |
| `policy/evaluator.py` | `resolv_edge/execution/policy.py` | _Draft and _order_status unchanged; fixed ActionPolicy fixture replaces product YAML loader; rank helpers from policy/rules.py | Allowlisted, adapted, standalone regression and replay qualified |
| `policy/decisions.py` | `resolv_edge/execution/decisions.py` | unchanged policy decision schema | Allowlisted, adapted, standalone regression and replay qualified |
| `workflows/tools.py` | `resolv_edge/execution/tools.py` | original classification/normalization helpers; invocation narrowed to explicit callable tracking mock, no provider fallback or product audit service | Allowlisted, adapted, standalone regression and replay qualified |
| `policy/rules.py` | `resolv_edge/execution/policy.py` | normalize_token, auth_rank, required_auth_rank, auth_satisfies | Allowlisted, adapted, standalone regression and replay qualified |
| `identity/ownership.py` | `resolv_edge/execution/infrastructure.py` | case_auth; namespace adaptation | Allowlisted, adapted, standalone regression and replay qualified |
| `controlplane/outbox.py` | `resolv_edge/execution/infrastructure.py` | enqueue unchanged | Allowlisted, adapted, standalone regression and replay qualified |
| `workflows/definitions/order_status.py` | `resolv_edge/execution/registry.py` | same assert_auth/fetch_order sequence, narrowed registry | Allowlisted, adapted, standalone regression and replay qualified |

New research adapters (`execution/database.py`, `memory.py`, `infrastructure.py`, `registry.py`, fixed policy configuration and mock invocation) replace product infrastructure as described in the boundary document. New boundary/replay tests qualify them. Documentation, CI, ignore exceptions and packaging changes are distribution-only. Historical README content is retained in `historical-v2.md`; `verify_results.py` changes only its generated-table target. The source branch received only qualified research files and remains unpublished remotely.

## Module responsibilities

- `contracts.py`: versioned strict schema and validation of observation, expectation and execution records.
- `scenarios.py`: frozen nine-case synthetic development suite; no held-out data.
- `references.py`: bounded explicit/contextual order reference resolution; standard library and contracts.
- `adapters.py`: V2 input projection, validation and compiler adaptation; uses the existing lazy semantic runtime, no model import at discovery.
- `trace.py`, `verifier.py`: observed tool evidence and independent comparison against frozen expectations.
- `metrics.py`, `reporting.py`: aggregate/regrade evidence and immutable checksummed reports.
- `runner.py`, `environment.py`: SQLAlchemy plus the extracted execution profile and synthetic memory/capability adapters.
- `cli.py`: discovery and byte verification use the standard library; running imports the lightweight execution group.
- `v2_benchmark.py`: optional local GGUF inference using the existing V2 runtime and external llama-server; never requires Torch.

A later untracked `edgebench/references.p` file appeared during the audit. It is outside the Python/module allowlist, was not migrated or altered, and remains local owner work.
