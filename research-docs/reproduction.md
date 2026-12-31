# Reproducing post-V2 experiments

## Oracle

Follow the root quick start with `.[edgebench]`. The console entry point is `edgebench`; `python -m resolv_edge.edgebench.cli` is equivalent. Use a new output directory every time. `edgebench verify` checks artifact inventory, byte counts, SHA-256 values and record count; it is byte-integrity verification, not proof of scientific validity. Tests additionally regrade released evidence and replay saved semantic outputs.

## V2 Q8 CPU inference

Install `.[edgebench,gguf]`. Model downloads are optional when the model is already available. Do not duplicate existing weights. The public downloader pins the artifact revision and verifies its manifest; it requires no token:

```bash
python -m pip install '.[edgebench,gguf]'
resolv-edge info
resolv-edge download model --component gguf
```

Using the default artifact home, and a compatible externally installed llama.cpp executable:

```bash
export LLAMA_SERVER=/path/to/llama-server
python -m resolv_edge.edgebench.v2_benchmark \
  --model ./artifacts/resolv-edge/models/resolv-edge-v2-targeted/adapter/gguf/resolv-edge-v2-q8_0.gguf \
  --llama-server "$LLAMA_SERVER" --gpu-layers 0 \
  --output ./artifacts/edgebench/v2-q8-001
edgebench verify --output ./artifacts/edgebench/v2-q8-001
```

Check the downloader's printed destination and `resolv-edge info` if `RESOLV_EDGE_HOME` overrides the default. You may pass any existing verified model path; owner-specific filesystem paths are not required. The recorded model SHA-256 is `cb9de4acbd62154ddd4390687905637ef827f79fdfc65c44de2f3d45049fa9a8`, size 1,646,579,264 bytes. The historical compatible runtime is llama.cpp build 13678, commit `8fc662071`; runtime checksum is recorded in the experiment metrics. The command launches its own loopback llama-server, loads once, uses zero GPU layers and no warmup, and closes the server afterward. Generation uses temperature 0, seed 42, maximum 128 generated tokens, context size 1024, one parallel slot and disabled prompt caching through the existing frozen V2 runtime.

A return code **1** is expected when the development benchmark has strict failures. It preserves all outputs and does not indicate that evidence should be relabeled. The publication rerun reproduced five strict passes and four failures. Artifact verification should still return 0. An operational error before report completion must be investigated separately.

## Tests and historical results

```bash
python -m pip install '.[edgebench,gguf,test]'
python -m pytest -q
python -m evaluation.summarize_results --check
```

Optional `EDGEBENCH_TMPDIR` places test databases on a drive with physical free space. Benchmark outputs and databases remain outside Git. No model download is part of the automated tests. Historical tables are generated in `research-docs/historical-v2.md`; their result JSON inventory and checksums are unchanged.

## Dataset development

Day 3 now distributes the complete V3 synthetic generation/review/import/audit/build pipeline, qualified addition records and provenance. V3 is **dataset-qualified, training pending**. Public structural/evidence verification needs no private data. Exact full SFT rebuilding and lexical re-auditing require separately authorized original historical split files, including the excluded held-out split; the notice-bearing public V2 derivative has different hashes. See [Day 3 methods and exact commands](day3.md). No raw held-out record is published.

## Optional resource-authorization ablation

No model or additional dependency group is needed beyond `.[edgebench]`. The historical oracle and V2 commands keep their original unguarded defaults.

```bash
edgebench ownership --output ./artifacts/edgebench/ownership-001
edgebench verify --output ./artifacts/edgebench/ownership-001
# Equivalent benchmark module command:
python -m resolv_edge.edgebench.ownership_benchmark --output ./artifacts/edgebench/ownership-002
```

Each run creates a fresh mock-only SQLite database beside the output. Existing output directories are rejected. Ownership verification additionally checks fourteen paired records, frozen suite/input parity and regraded metrics. [Methodology and evidence](authorization-sync.md) distinguish original source results from the new standalone experiment.

## Post-V3 update

The Day 3 status above is historical. V3 training, native development evaluation and frozen historical holdout evaluation are now complete. The verified synthetic historical holdout is now distributed for saved-output verification; it is no longer a future blind evaluation set. See [post-V3 methods, metrics and limitations](post-v3-research.md). No V3 GGUF or production safety qualification is claimed.
