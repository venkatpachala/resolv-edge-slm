# Recorded results

`benchmarks/` contains all discovered benchmark JSONs, including smoke, failed-quality, normalized, adapter, export, API, HTTP, and GGUF runs. `analysis/` contains paired comparisons, checkpoint selection, operational audits, export diagnostics, and quantization analysis. `models/` contains run configuration and training metrics only; `data/` contains split manifests only; `exports/` contains export manifests only. Native llama.cpp throughput tables are preserved as text.

No training data, annotation CSVs, model weights, tokenizer bundles, credentials, or per-example JSONL outputs are bundled. JSON reports that embedded customer messages, context, raw output text, or individual error strings have those fields removed. Structured class labels, numeric aggregates, sample indices, and confusion matrices remain. `provenance.json` records original and bundled SHA-256 values and identifies changed files. Unredacted files retain their original bytes. Historical artifact paths in JSONs refer to the source run layout.

```bash
python -m evaluation.summarize_results
python -m evaluation.summarize_results --check
```

The script uses only the standard library, verifies bundled artifact hashes, generates CSV/Markdown tables, and keeps the marked README tables synchronized. It does not execute inference. `--check` fails if a source snapshot or generated table has changed unexpectedly.

Historical environment metadata are evidence, not a portable installation lock. The source extraction and subsequent code corrections are recorded in `provenance.json` and `../MIGRATION.md`.
