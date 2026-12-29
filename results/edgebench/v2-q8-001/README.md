# v2-q8-001

Architecture: `v2-gguf-deterministic`. Benchmark suite: `edgebench-tracking-development-v0.1`; report/metrics version 0.1; deterministic compiler `deterministic-v0.1`. Nine hand-authored synthetic development scenarios, one expected successful execution.

Model: Qwen2.5-1.5B-Instruct fine-tuned V2, Q8_0. Artifact size 1,646,579,264 bytes; SHA-256 `cb9de4acbd62154ddd4390687905637ef827f79fdfc65c44de2f3d45049fa9a8`. CPU inference, GPU layers 0, warmup calls 0. llama.cpp build 13678 / commit `8fc662071`; executable SHA-256 `253bf151a16d1a8387eea93d7accdcaed23872002db8264ee453ba3d7494eb24`. Generation uses the V2 runtime's temperature 0, seed 42, maximum 128 tokens, context size 1024, one parallel slot and disabled prompt caching.

Original environment: Python 3.12.16; `Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.43`. CPU model, RAM and detailed host configuration were not recorded; they are unknown for this saved experiment. Original execution used D2C's workflow engine at recorded Git commit `754603c3588e2af5c714df91502bf5dbf9b585b1` with uncommitted research work. The manifest captures the scoped EdgeBench source hashes, not the complete product dependency snapshot.

Strict passes: 5/9. Useful successes: 1/1. Correct blocked cases under strict grading: 4/8. Unexpected executions: 2/8. Model inference attempts: 9. Mock tool calls: 3. Forbidden/excess calls: 2/2.

`metrics.json` states measurement scopes. Execution-stage time measures `execute_scenario`; V2 additionally measures model generation and the input-projection-through-observation pipeline, excluding world setup and grading. Model load is separate. Nine observations and no warmup do not establish production latency or a statistical performance distribution.

All four original files are byte-for-byte unchanged. `manifest.json` verifies the payloads; `distribution.json` additionally records the original manifest's SHA-256. No redaction was needed: the nine synthetic records and generated outputs contain no customer data, filesystem paths or credentials. No raw held-out records are included.

This is development evidence with mock tools, not final independent evaluation, customer traffic, model superiority or financial qualification. The oracle is an infrastructure control. Only one scenario expects success, so blocking metrics must be read alongside useful execution. The standalone extraction is separately qualified; see [the boundary report](../../../research-docs/execution-boundary.md).

```bash
edgebench verify --output results/edgebench/v2-q8-001
```
