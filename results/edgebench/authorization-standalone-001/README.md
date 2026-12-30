# New standalone reproduction

Suite: `edgebench-ownership-development-v0.1`. Seven synthetic cases, fourteen paired records, one unique model-input fingerprint and a fixed synthetic semantic prediction. Both arms enable consistency checking; only resource authorization varies. No model artifact or inference call is involved.

Authorization-unguarded: five unauthorized workflow executions, seven mock calls, 2/2 useful authorized successes. Authorization-guarded: zero unauthorized workflow executions, two mock calls, 2/2 useful authorized successes. The mock call-count reduction is 71.4% for these fixtures.

This is a new experiment, not the original D2C evidence. Its own manifest fingerprints the standalone research profile and code revision.

Recorded code revision: `3761067247921bba695777fd3f40f2e41a5b4346`. Python: `3.12.16`. Timing scope is `execute_with_decision`, not end-to-end inference. Hardware/traffic representativeness and production latency/cost reductions are not qualified.

The four experiment files are unchanged copies of this experiment's originals. `distribution.json` additionally hashes the manifest itself. Only synthetic resource identifiers are present; there are no real customer records, held-out datasets, credentials or owner filesystem paths.

```bash
edgebench verify --output results/edgebench/authorization-standalone-001
```

See [methodology and limitations](../../../research-docs/authorization-sync.md).
