# Standalone execution boundary

## What was extracted

The original `workflows/engine.py`, context, idempotency, lease, retry and state implementations are namespaced under `resolv_edge.execution`. Engine method ASTs match the source after removing imports. The plan schema is unchanged. Exact `assert_auth`, `fetch_order`, `_auth_for_step` and policy decision helpers are extracted. Original selected ORM class definitions retain workflow/step persistence, unique idempotency keys, case relationships, outbox records and execution leases. [Source hashes and extraction scopes](extraction-provenance.json) identify each dependency.

The source owner authorized publication into this Apache-2.0 research distribution. No unrelated application, frontend, provider client, customer record or third-party model weight is included. Source provenance is retained rather than attributing the engine to a new author.

## Deliberate adaptations

| Product dependency | Standalone profile | Qualification limit |
|---|---|---|
| Product DB configuration, migrations, PostgreSQL/RLS | Selected original ORM tables in a new SQLite database | No production migration, RLS or multi-process PostgreSQL qualification claim |
| Memory/conversation service | Synthetic persisted session/case factory | No production session/authentication API or conversational memory service |
| Tenant YAML policy loader | Fixed identified-auth tracking policy and bounded cancellation-eligibility policy; original rank/decision functions | No configurable merchant policy packs; synthetic resource authorization remains an independent boundary |
| Capability resolution | Explicit per-tenant SQLite tracking and cancellation-eligibility booleans; all other workflows denied | No product fallback, real cancellation capability or legacy headers |
| Workflow registry | Original tracking steps; versioned cancellation-eligibility profile now adds the original fetch/evaluate/finish steps | No actual cancellation or financial tool is registered; other workflows remain denied |
| Tool invocation/audit service | Explicit callable tracking mock, original error classification/result normalization; EdgeBench trace | No provider fallback, credentials, product audit service or financial operations |
| Outbox | Original enqueue and ORM persistence retained | No background delivery/drain worker; experiments execute synchronously |
| Tools mode | Mock only; live rejected independently | No production/live mode support |

The runner algorithm is not replaced by an in-memory fake engine. It writes actual run and step rows, uses database-backed leases and retry/idempotency logic, and reads execution evidence back from storage. However, the surrounding fixed adapters define a narrower research environment. It must not be presented as complete reproduction of every product runtime guarantee.

## Qualification

The original source combined suite ran 177 tests in a fresh research database. The adapted combined suite, original tracking integration assertions, nine oracle scenarios and replay of all nine saved V2 outputs run separately in this repository. Replay requires exact equality of observed compiler outcomes/reasons, workflow status, step snapshots, tool arguments and order evidence with the original saved D2C observations. It does not compare latency or establish equivalence outside those cases.

The oracle gets annotated semantic ground truth. The V2 adapter gets observable state and generated predictions, not expected labels. Reference resolution is deterministic and deliberately bounded. No frozen scenario expectation is modified for this release.

## Isolation and safety

A new canonical absolute path inside a fresh `resolv-edge-*` directory must match `DATABASE_URL`; an existing database is refused on first import. CLI setup overrides inherited database configuration and tools mode before importing database modules. PostgreSQL and live tools are unsupported. Explicit mock tools contain only synthetic order fields. Credentials, authentication keys, remote model calls and company infrastructure are unnecessary for oracle execution.

The fixed auth ladder is not an independent order-ownership check. The privacy scenario exposes this limitation: an incorrect semantic prediction can cause an unexpected synthetic lookup. An already authenticated synthetic case is not proof of authorization to access a requested resource. An optional independently evaluated synthetic ownership boundary is now available at workflow and mock-tool invocation; it does not alter the historical default. Production identity/resource adapters and broader multi-turn safety remain future work. See [the authorization milestone](authorization-sync.md).

## Day 3 extension

The optional multi-workflow runner namespaces the existing source runner dependencies and separates pure evidence contracts from database imports. Cancellation eligibility uses the extracted `evaluate_action`, `gate_on_policy`, `_finish`, `_cancel` and auth-decision helpers with a fixed synthetic policy adapter. It reproduces all 18 saved model-prediction executions exactly, including policy metadata and original failures. The historical compiler and baseline suite are unchanged. Model-free oracle qualification passes all 18 authored cases; this is infrastructure correctness, not model accuracy or a completed cancellation. [Day 3 inventory and qualification](day3.md) records context diagnostics, semantic eligibility, data provenance and remaining gaps.
