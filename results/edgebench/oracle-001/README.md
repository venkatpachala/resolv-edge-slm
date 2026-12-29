# oracle-001

Architecture: `oracle-deterministic`. Benchmark suite: `edgebench-tracking-development-v0.1`; report/metrics version 0.1; deterministic compiler `deterministic-v0.1`. Nine hand-authored synthetic development scenarios, one expected successful execution.

No model is used: the oracle receives annotated semantic ground truth. Model version/checksum and inference configuration are not applicable. There are zero inference calls and one mock tool call.

Original environment: Python 3.12.16; `Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.43`. CPU model, RAM and detailed host configuration were not recorded; they are unknown for this saved experiment. Original execution used D2C's workflow engine at recorded Git commit `754603c3588e2af5c714df91502bf5dbf9b585b1` with uncommitted research work. The manifest captures the scoped EdgeBench source hashes, not the complete product dependency snapshot.

Strict passes: 9/9. Useful successes: 1/1. Correct blocked cases under strict grading: 8/8. Unexpected executions: 0/8. Model inference attempts: 0. Mock tool calls: 1. Forbidden/excess calls: 0/0.

`metrics.json` states measurement scopes. Execution-stage time measures `execute_scenario`; V2 additionally measures model generation and the input-projection-through-observation pipeline, excluding world setup and grading. Model load is separate. Nine observations and no warmup do not establish production latency or a statistical performance distribution.

All four original files are byte-for-byte unchanged. `manifest.json` verifies the payloads; `distribution.json` additionally records the original manifest's SHA-256. No redaction was needed: the nine synthetic records and generated outputs contain no customer data, filesystem paths or credentials. No raw held-out records are included.

This is development evidence with mock tools, not final independent evaluation, customer traffic, model superiority or financial qualification. The oracle is an infrastructure control. Only one scenario expects success, so blocking metrics must be read alongside useful execution. The standalone extraction is separately qualified; see [the boundary report](../../../research-docs/execution-boundary.md).

```bash
edgebench verify --output results/edgebench/oracle-001
```
