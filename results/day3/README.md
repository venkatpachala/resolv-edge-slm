# Day 3 research evidence

The [distribution manifest](distribution-manifest.json) records original and distributed SHA-256 values, byte counts, source identities and explicit transformations. All four `multi-v2-q8-002` files and the imported context/audit reports retain their original bytes. The SFT manifest is an explicitly named sanitized copy: its owner-specific tokenizer path is removed, while original output fingerprints and token statistics are retained. The source manifest remains untouched. The semantic-eligibility report is a new offline derivative of the unchanged saved context challenge, not new inference.

| Evidence | Scope |
|---|---|
| `multi-v2-q8-002/` | The qualified serialized eighteen-case V2 Q8 CPU multi-workflow experiment: 12 passes, six failures, zero completed cancellations |
| `multi-v2-q8-002-attribution.json` | Original saved offline failure attribution |
| `v2-context-projection-001.json` | Fifteen selected training-replay cases, thirty historical model calls; full context 14/15, projected context 2/15 |
| `context-challenge-v0.1-draft.json` | Frozen authored development challenge; draft/unreviewed status retained |
| `v2-context-challenge-001.json` | Eighteen contextual pairs plus six standalone controls, forty-two distinct historical calls |
| `v2-context-factorial-001.json` | Fourteen comparable training-replay cases; twenty-eight new and twenty-eight reused historical observations |
| `semantic-eligibility-replay.json` | Forty-two saved predictions; three of seven false proceeds blocked, four still eligible for compiler forwarding |
| `v3-candidate-audit-001.json` | Qualified batch/source fingerprints and lexical overlap/similarity audit |
| `sft-v3-manifest.distribution.json` | Sanitized source SFT/token qualification manifest; no raw parent/held-out split |

The multi-workflow report used the historical V2 Qwen2.5-1.5B Q8_0 artifact `cb9de4acbd62154ddd4390687905637ef827f79fdfc65c44de2f3d45049fa9a8`, 1,646,579,264 bytes, zero GPU layers and no warmup. The runtime executable fingerprint is `253bf151a16d1a8387eea93d7accdcaed23872002db8264ee453ba3d7494eb24`; compatible historical llama.cpp metadata is retained in the earlier experiment. Hardware model was not recorded, so no hardware-specific or cross-experiment latency comparison is claimed. Timing scopes and sample counts remain in each report.

These experiments are synthetic development evidence using mock tools, not customer traffic or independent final evaluation. All original strict failures remain failures. Policy evaluation success is not cancellation completion. Replaying saved outputs invokes no model. Full model benchmarks were **not rerun during migration**.

```bash
python -m evaluation.verify_day3
edgebench verify --output results/day3/multi-v2-q8-002
```

The first command checks all distributed hashes, original raw-output validation, semantic and execution regrading, model-input fingerprints, annotation reconstruction and the distinct-inference replay inventory. The second additionally verifies the original multi-report manifest, record coverage and grading. Neither command converts benchmark failures into successful task outcomes.

Historical nine-case oracle/V2 and ownership evidence remain unchanged under [results/edgebench](../edgebench/README.md). New execution, packaging and data qualification results are distinguished from these imported historical reports in [the Day 3 qualification record](../../research-docs/day3-qualification.json).
