# Original source experiment

Suite: `edgebench-ownership-development-v0.1`. Seven synthetic cases, fourteen paired records, one unique model-input fingerprint and a fixed synthetic semantic prediction. Both arms enable consistency checking; only resource authorization varies. No model artifact or inference call is involved.

Authorization-unguarded: five unauthorized workflow executions, seven mock calls, 2/2 useful authorized successes. Authorization-guarded: zero unauthorized workflow executions, two mock calls, 2/2 useful authorized successes. The mock call-count reduction is 71.4% for these fixtures.

The manifest records the earlier source commit with a dirty worktree. All eighteen recorded research-source fingerprints match the completed `4ff179c` milestone. That original provenance is retained rather than rewritten.

Recorded code revision: `cb415e31f5a75e65fe8713a0aa514cc410c4374c`. Python: `3.12.16`. Timing scope is `execute_with_decision`, not end-to-end inference. Hardware/traffic representativeness and production latency/cost reductions are not qualified.

The four experiment files are unchanged copies of this experiment's originals. `distribution.json` additionally hashes the manifest itself. Only synthetic resource identifiers are present; there are no real customer records, held-out datasets, credentials or owner filesystem paths.

```bash
edgebench verify --output results/edgebench/authorization-source-001
```

See [methodology and limitations](../../../research-docs/authorization-sync.md).
