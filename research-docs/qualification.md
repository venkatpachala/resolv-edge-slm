# Post-V2 distribution qualification

This is the original 2026-12-29 distribution record. For the subsequent completed consistency/resource-authorization milestone and its fresh 394-test qualification, see [the authorization sync report](authorization-sync.md). Historical measurements below remain unchanged.

Executed on 2026-12-29. [Machine-readable evidence](qualification.json) records measured summaries and local log hashes. Raw logs, database files, local paths and model weights are not published.

| Check | Actual result |
|---|---|
| D2C source combined regression | **177 passed**, 270 deprecation warnings, including original workflow integrations |
| Standalone combined regression | **248 passed**, 469 deprecation warnings, Python 3.12.16 |
| Deterministic compiler alone | **24 passed** |
| Core contracts, adapters, references, trace and verifier | **94 passed** |
| Tracking execution and isolation boundary | **28 passed** |
| Metrics, reporting and CLI | **37 passed** |
| Original evidence regrading and runtime parity | **20 passed**: two complete artifact/regrading checks plus 18 per-case execution comparisons |
| Historical verification | **77 original JSON artifacts** verified; generated tables unchanged after moving the historical report |
| Built wheel outside either source checkout | Minimal extra only, seven small packages, no credentials environment: console discovery, 9/9 oracle, byte verification PASS |
| Minimal Python 3.12 oracle installation | `.[edgebench]` only; console discovery, nine oracle strict passes, zero model calls and one mock tool call |
| Original oracle and V2 artifacts | Original payload checksums and distribution identities verified; originals unchanged |
| Fresh actual V2 Q8 CPU inference | **5/9 strict passes**, four expected development failures, accepted 9, rejected 0, runtime errors 0; one useful execution, two unexpected mock executions, three tool calls |
| Public Hub artifact access | Pinned model/dataset revisions verified anonymously; Q8 download URL HEAD 200, no weights downloaded |
| Report overwrite and tamper protection | Existing CLI/report tests pass; no frozen expected answer changed |
| Secret/private-path review | Explicit staged allowlists, Python syntax review and Gitleaks; no credentials or owner-specific paths in new published files |

Counts are fresh runs, not historical numbers. Subset counts overlap the combined suite and must not be added to it. Deprecation warnings originate mainly from the extracted original `datetime.utcnow()` calls and one third-party warning; they were not hidden as a code fix or interpreted as failures.

The first source qualification attempt exposed a test-launcher database mismatch: the product conftest had already imported its isolated temporary session before the research path override. The local launcher rebound that disposable session before collection; it never targeted a developer database. An initial combined standalone run found missing optional FastAPI test dependencies in the pre-existing environment. The documented fresh Python 3.12 environment supplies the test group. It also caught a missing `typing.List` import in an extracted helper, corrected before publication. These initial failures were investigated, not counted as successful tests or bypassed with skips.

## Separate fresh inference measurement

The original saved V2 CPU benchmark remains the headline recorded experiment. A fresh standalone CPU run reused the same local GGUF artifact and llama.cpp build 13678 / commit `8fc662071`; no model weights were downloaded or copied. It reproduced the same strict pass/failure counts and unexpected executions. The new run's model-inference median was **6373.15 ms** and measured-pipeline median **6466.74 ms**. These timings were taken while other qualification work shared the host; they are a separate observation, not a speed comparison. The full new measured summary is in `qualification.json`. Its raw generated outputs remain local evidence.

The actual inference runner returns 1 when strict cases fail. This is expected research behavior, not a green benchmark. Tests that preserve these failures pass by verifying the recorded observations against frozen expectations.

## Qualification boundaries

- Oracle and replay run without weights or credentials. Replay is not a new model generation.
- The extracted executor's exact observations match the original D2C observations for all 18 replay cases. This does not establish complete runtime equivalence or arbitrary workflow support.
- Original hardware details were not recorded beyond CPU/GPU-layer configuration. No production latency or cross-hardware improvement is claimed.
- Native Windows backend execution was not run locally. Linux/WSL Python 3.12 is qualified; earlier lightweight tests also passed on Python 3.14, but the release's combined count refers to 3.12.
- Clean GPU installation, real providers, customer data, resource ownership, independent final evaluation and V3 training are not qualified.
- The V3 dataset-development scripts remain local/excluded; semantic annotation, near-duplicate, leakage and token-length qualification are incomplete.

The CI workflow runs unit/integration tests, historical verification, oracle execution and artifact integrity without model downloads. Hosted CI status is recorded on the release PR; local results are not presented as hosted success before checks finish.

The final repeated combined run passed **248 tests** with 469 warnings in 16.27 seconds. Final Actionlint and relative-link checks passed. Gitleaks passed on the complete destination publication commit range and the new source research commit range. The publication preserves all unrelated owner files byte-for-byte and changes no historical result file outside the new EdgeBench directory.
